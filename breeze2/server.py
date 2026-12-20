"""
breeze2 — server.py
HTTP API. The model runs in a worker process that loads on the first request and
unloads after BREEZE2_IDLE_TIMEOUT seconds idle (default 900; 0 = never), so the
GPU is left completely free — no VRAM, no CUDA context — between bursts of use.

  GET  /health    -> {"status": "ok", "loaded": ..., "busy": ..., "idle_for": ..., ...}
  POST /generate  -> audio/wav, with headers X-Seed, X-Mode, X-Duration

/generate accepts either
  application/json      {"text": ..., "description": ..., "seed": 42, ...}
  multipart/form-data   same fields, plus a "ref_audio" file for clone/direction

Fields: text (required), description, ref_text, ref_audio (multipart only),
seed (-1 = random), cfg, temperature, top_k, max_new_tokens, stitch.

Voice explorer UI at /explorer (see explorer.py); maps are stored under BREEZE2_DATA_DIR.
MCP endpoint for models at /mcp (see mcp_server.py).

Config via env: BREEZE2_CHECKPOINT, BREEZE2_DTYPE, BREEZE2_ATTENTION, BREEZE2_MODEL_DIR,
BREEZE2_DEVICE (default "cuda": fail rather than crawl on CPU), BREEZE2_IDLE_TIMEOUT.
Run: uvicorn breeze2.server:app --host 0.0.0.0 --port 8000
"""

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from ._log import log
from .audio import SAMPLE_RATE, load_audio, stitch_audio, wav_bytes
from .explorer import router as explorer_router
from .jobs import Jobs
from .inference import validate_request
from .maps import MapStore
from .worker import ModelWorker, WorkerError, describe

try:  # the MCP endpoint is optional: without the mcp package the server runs as before
    from . import mcp_server
except ImportError:
    mcp_server = None

_STITCH_MODES = {"generated_only", "ref_then_generated", "generated_then_ref"}
_state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = ModelWorker(
        load_kwargs=dict(
            checkpoint=os.environ.get("BREEZE2_CHECKPOINT", "int8-hybrid"),
            dtype=os.environ.get("BREEZE2_DTYPE", "auto"),
            attention=os.environ.get("BREEZE2_ATTENTION", "auto"),
            model_dir=os.environ.get("BREEZE2_MODEL_DIR") or None,
            device=os.environ.get("BREEZE2_DEVICE", "cuda"),
        ),
        idle_timeout=float(os.environ.get("BREEZE2_IDLE_TIMEOUT", "900")),
    )
    _state["worker"] = worker
    app.state.worker = worker
    app.state.maps = MapStore()
    app.state.jobs = Jobs()
    log(f"[breeze2] Server up; model loads on first request"
        + (f", unloads after {worker.idle_timeout:.0f}s idle." if worker.idle_timeout > 0 else "."))
    try:
        if _mcp_app is not None:
            async with mcp_server.mcp.session_manager.run():
                log("[breeze2] MCP endpoint at /mcp")
                yield
        else:
            yield
    finally:
        app.state.jobs.close()  # before the worker: a queued job must not reload the model on the way out
        worker.shutdown()
        _state.clear()


app = FastAPI(title="breeze2", lifespan=lifespan)
app.include_router(explorer_router)
_mcp_app = mcp_server.http_app(app) if mcp_server is not None else None
if _mcp_app is not None:
    app.router.routes.extend(_mcp_app.routes)  # POST /mcp (stateless MCP; see mcp_server.py)


@app.get("/health")
def health():
    worker: ModelWorker = _state["worker"]
    # Probe the GPU only when a model is loaded and idle; never load one just for a health check.
    try:
        worker.probe()
    except WorkerError as e:
        raise HTTPException(503, f"GPU fault: {e} — the next request starts a fresh worker")
    body = {
        "status": "ok",
        "loaded": worker.loaded,
        "busy": worker.busy,
        "idle_for": round(worker.idle_for),
        "idle_timeout": worker.idle_timeout,
        "last_error": worker.last_error,
    }
    if worker.loaded and worker.info:
        body.update(worker.info)
    return body


def _num(fields: dict, name: str, cast, default):
    value = fields.get(name)
    if value is None or value == "":
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{name} must be a {cast.__name__}")


async def _read_fields(request: Request) -> tuple[dict, bytes | None]:
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("application/json"):
        try:
            fields = await request.json()
        except ValueError:
            raise HTTPException(400, "invalid JSON body")
        if not isinstance(fields, dict):
            raise HTTPException(400, "JSON body must be an object")
        if "ref_audio" in fields:
            raise HTTPException(400, "send ref_audio as a multipart/form-data file upload")
        return fields, None
    if ctype.startswith("multipart/form-data") or ctype.startswith("application/x-www-form-urlencoded"):
        form = await request.form()
        fields = {k: v for k, v in form.items() if isinstance(v, str)}
        upload = form.get("ref_audio")
        ref_bytes = await upload.read() if upload is not None and not isinstance(upload, str) else None
        return fields, ref_bytes
    raise HTTPException(415, "use application/json or multipart/form-data")


@app.post("/generate")
async def generate(request: Request):
    fields, ref_bytes = await _read_fields(request)
    stitch = fields.get("stitch") or "generated_only"
    if stitch not in _STITCH_MODES:
        raise HTTPException(400, f"stitch must be one of {sorted(_STITCH_MODES)}")

    ref_np = None
    if ref_bytes:
        try:
            ref_np = load_audio(io.BytesIO(ref_bytes))
        except Exception as e:
            raise HTTPException(400, f"could not decode ref_audio: {e}")

    kwargs = dict(
        text=fields.get("text"),
        description=fields.get("description"),
        ref_audio=ref_np,
        ref_text=fields.get("ref_text"),
        seed=_num(fields, "seed", int, -1),
        cfg_scale=_num(fields, "cfg", float, 4.0),
        temperature=_num(fields, "temperature", float, 0.8),
        top_k=_num(fields, "top_k", int, 50),
        max_new_tokens=_num(fields, "max_new_tokens", int, 2048),
    )

    # Reject bad input here, before it can trigger a model load in the worker.
    try:
        validate_request(kwargs["text"], kwargs["description"], ref_np, kwargs["ref_text"])
    except ValueError as e:
        raise HTTPException(400, str(e))

    worker: ModelWorker = _state["worker"]
    try:
        wav, seed, mode = await run_in_threadpool(lambda: worker.run(**kwargs))
    except WorkerError as e:
        status, detail = describe(e)
        log(f"[breeze2] request failed ({e.kind}): {str(e).strip().splitlines()[-1]}")
        raise HTTPException(status, detail)

    if ref_np is not None:
        wav = stitch_audio(ref_np, wav, stitch)
    duration = len(wav) / SAMPLE_RATE
    log(f"[breeze2] served {mode} | {duration:.2f}s | seed={seed}")
    return Response(
        content=wav_bytes(wav),
        media_type="audio/wav",
        headers={"X-Seed": str(seed), "X-Mode": mode, "X-Duration": f"{duration:.2f}"},
    )


def main():
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
