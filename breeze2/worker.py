"""
breeze2 — worker.py
Runs the model in a child process so the HTTP server never holds a CUDA context.

The worker starts on the first job, serves jobs one at a time, and is stopped
after `idle_timeout` seconds without work. Stopping the process frees all VRAM
and the CUDA context itself — nothing is left on the GPU while idle (or across
a suspend), and a GPU fault only costs a fresh worker on the next job.
"""

import multiprocessing as mp
import threading
import time
import traceback

from ._log import log


class WorkerError(Exception):
    """A job failed. kind: "value" (bad input), "oom", "fatal" (GPU fault), "load", "error"."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _is_fatal_cuda_error(exc: BaseException) -> bool:
    # A CUDA error (e.g. "unspecified launch failure" after a GPU MMU fault) poisons
    # the process's CUDA context: every later GPU call fails. OOM is recoverable.
    import torch
    if isinstance(exc, torch.OutOfMemoryError):
        return False
    if type(exc).__name__ == "AcceleratorError":
        return True
    return isinstance(exc, RuntimeError) and "CUDA error" in str(exc)


def _first_line(exc: BaseException) -> str:
    return (str(exc).splitlines() or [type(exc).__name__])[0]


_ERROR_STATUS = {"value": 400, "oom": 503, "fatal": 503, "load": 503, "error": 500}


def describe(e: WorkerError) -> tuple[int, str]:
    """(HTTP status, user-facing detail) for a failed job."""
    if e.kind == "fatal":
        detail = (f"GPU fault ({e}); the next request starts a fresh model worker. "
                  "If it keeps failing, the host GPU may need a reboot.")
    elif e.kind == "load":
        detail = f"could not load the model: {e}"
    elif e.kind == "error":
        log(f"[breeze2] worker error:\n{e}")  # full traceback stays in the server log
        detail = f"internal error: {str(e).strip().splitlines()[-1]}"
    else:
        detail = str(e)
    return _ERROR_STATUS.get(e.kind, 500), detail


def _steer_offset(bundle, spec: dict, text: str, cache: dict):
    """Sum of coord * direction over the axes; None when every coord is 0."""
    from . import steering
    offset = None
    for coord, (a, b) in zip(spec["coords"], spec["axes"]):
        if coord:
            key = (a, b, text)
            if key not in cache:
                cache[key] = steering.direction(bundle, a, b, text)
            offset = coord * cache[key] if offset is None else offset + coord * cache[key]
    return offset


def _worker_main(conn, load_kwargs: dict) -> None:
    import torch
    from . import steering
    from .inference import synthesize
    from .loader import load_bundle

    try:
        bundle = load_bundle(**load_kwargs)
    except Exception as e:
        conn.send(("load", _first_line(e)))
        return
    conn.send(("ready", {
        "checkpoint": bundle["checkpoint"],
        "device": str(bundle["device"]),
        "dtype": bundle["dtype"],
    }))

    direction_cache: dict = {}
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            return
        try:
            if job == "probe":
                if bundle["device"].type == "cuda":
                    torch.ones(1, device=bundle["device"]).add_(1).item()
                    torch.cuda.synchronize(bundle["device"])
                conn.send(("ok", None))
            else:
                # Optional explorer steering: {"axes": [[a, b], ...], "coords": [x, ...], "mode": "raw"|"norm"}
                spec = job.pop("steer", None)
                offset = _steer_offset(bundle, spec, job["text"], direction_cache) if spec else None
                preserve = bool(spec) and spec.get("mode") == "norm"
                with steering.steer(bundle, offset, preserve_norm=preserve):
                    result = synthesize(bundle, **job)
                conn.send(("ok", result))
        except ValueError as e:
            conn.send(("value", str(e)))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            conn.send(("oom", "GPU out of memory — try shorter text, or free VRAM used by other apps"))
        except Exception as e:
            if _is_fatal_cuda_error(e):
                conn.send(("fatal", _first_line(e)))
                return  # this CUDA context is dead; the parent starts a new worker next time
            conn.send(("error", traceback.format_exc()))


class ModelWorker:
    def __init__(self, load_kwargs: dict, idle_timeout: float):
        self._load_kwargs = load_kwargs
        self.idle_timeout = idle_timeout
        self._ctx = mp.get_context("spawn")  # never fork a process that may touch CUDA
        self._proc = None
        self._conn = None
        self._lock = threading.Lock()  # one job at a time on the GPU
        self._last_used = time.monotonic()
        self.info: dict | None = None
        self.last_error: str | None = None
        if idle_timeout > 0:
            threading.Thread(target=self._idle_watch, daemon=True).start()

    # ── state ────────────────────────────────────────────────────────────────
    @property
    def loaded(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    @property
    def idle_for(self) -> float:
        return time.monotonic() - self._last_used

    # ── lifecycle ────────────────────────────────────────────────────────────
    def _start(self) -> None:
        log("[breeze2] Starting model worker...")
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(target=_worker_main, args=(child, self._load_kwargs), daemon=True)
        proc.start()
        child.close()
        try:
            status, payload = parent.recv()
        except EOFError:
            proc.join(5)
            raise WorkerError("load", f"model worker died while loading (exit code {proc.exitcode})")
        if status != "ready":
            proc.join(5)
            raise WorkerError("load", payload)
        self._proc, self._conn, self.info = proc, parent, payload
        log(f"[breeze2] Model worker ready — {payload['dtype']} on {payload['device']}")

    def _stop(self) -> None:
        proc, conn = self._proc, self._conn
        self._proc = self._conn = None
        if conn is not None:
            conn.close()  # the worker's recv() sees EOF and exits cleanly
        if proc is not None:
            proc.join(10)
            if proc.is_alive():
                proc.kill()
                proc.join(5)

    def shutdown(self) -> None:
        with self._lock:
            self._stop()

    def _idle_watch(self) -> None:
        while True:
            time.sleep(min(15.0, max(1.0, self.idle_timeout / 6)))  # unload within ~1/6 of the timeout
            if self.loaded and self.idle_for >= self.idle_timeout and self._lock.acquire(blocking=False):
                try:
                    if self.loaded and self.idle_for >= self.idle_timeout:
                        log(f"[breeze2] Idle for {self.idle_for / 60:.0f} min — unloading model (VRAM freed).")
                        self._stop()
                finally:
                    self._lock.release()

    # ── jobs ─────────────────────────────────────────────────────────────────
    def _call(self, job):
        if not self.loaded:
            self._stop()  # reap a worker that died on its own
            self._start()
        try:
            self._conn.send(job)
            status, payload = self._conn.recv()
        except (EOFError, OSError, BrokenPipeError):
            code = self._proc.exitcode if self._proc else None
            self._stop()
            raise WorkerError("fatal", f"model worker crashed (exit code {code})")
        if status == "ok":
            return payload
        if status == "fatal":
            self._stop()
        raise WorkerError(status, payload)

    def run(self, **job):
        """Run synthesize(**job) in the worker; returns (wav, seed, mode)."""
        with self._lock:
            try:
                result = self._call(job)
                self.last_error = None
                return result
            except WorkerError as e:
                if e.kind in ("fatal", "load"):
                    self.last_error = str(e)
                raise
            finally:
                # Only real jobs count as activity — health probes must not keep it loaded.
                self._last_used = time.monotonic()

    def load(self) -> dict:
        """Load the model now if it is not loaded (waits for a running job). Returns its info."""
        with self._lock:
            try:
                if not self.loaded:
                    self._stop()
                    self._start()
                self.last_error = None
                return dict(self.info or {})
            except WorkerError as e:
                self.last_error = str(e)
                raise
            finally:
                self._last_used = time.monotonic()  # loading counts as use: the idle clock starts now

    def unload(self) -> bool:
        """Unload now and free the GPU. False (and nothing changes) if a job is running."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self.loaded:
                log("[breeze2] Unloading model on request (VRAM freed).")
                self._stop()
            return True
        finally:
            self._lock.release()

    def probe(self) -> bool:
        """Check the loaded worker's GPU is alive. False if busy/unloaded (not probed)."""
        if not self.loaded or not self._lock.acquire(blocking=False):
            return False
        try:
            self._call("probe")
            return True
        finally:
            self._lock.release()
