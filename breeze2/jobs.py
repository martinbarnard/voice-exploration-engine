"""
breeze2 — jobs.py
A small first-come-first-served job queue for the one GPU worker.

Starting a job returns its id at once; callers poll for the result. That keeps HTTP requests and
MCP tool calls short however long the speech is, and lets the page and a model share one queue.

  queued -> running -> done | failed

Jobs live in memory: a restart forgets them (saved audio stays on disk). Finished jobs are kept
for a while so whoever started them can collect the result.
"""

import queue
import threading
import time
import uuid

ACTIVE = ("queued", "running")


class JobError(Exception):
    """A failure with a message fit to show the user."""


class Jobs:
    def __init__(self, keep_finished: int = 200):
        self._cond = threading.Condition()
        self._jobs: dict[str, dict] = {}  # insertion order = submission order
        self._queue: queue.Queue = queue.Queue()
        self._keep = keep_finished
        self._closed = False
        threading.Thread(target=self._loop, daemon=True, name="breeze2-jobs").start()

    def submit(self, fn, **info) -> dict:
        """Queue fn() (run later on the job thread; returns the result record) and return the job."""
        jid = uuid.uuid4().hex[:10]
        with self._cond:  # queued under the lock, so run order always matches `ahead`
            if self._closed:
                raise JobError("the server is shutting down")
            self._jobs[jid] = {"id": jid, "status": "queued", "created": time.time(), **info}
            self._queue.put((jid, fn))
        return self.get(jid)

    def close(self) -> None:
        """Stop taking work and fail whatever has not started (call before stopping the worker)."""
        with self._cond:
            self._closed = True
            for job in self._jobs.values():
                if job["status"] == "queued":
                    job.update(status="failed", error="the server shut down before this started",
                               finished=time.time())
            self._cond.notify_all()

    def _loop(self) -> None:
        while True:
            jid, fn = self._queue.get()
            with self._cond:
                if self._closed or self._jobs.get(jid, {}).get("status") != "queued":
                    continue
            self._set(jid, status="running", started=time.time())
            try:
                result = fn()
            except JobError as e:
                self._set(jid, status="failed", error=str(e)[:500], finished=time.time())
            except BaseException as e:  # a bug, not a user error: never leave the job running or lose this thread
                self._set(jid, status="failed", error=f"{type(e).__name__}: {e}"[:500], finished=time.time())
            else:
                self._set(jid, status="done", result=result, finished=time.time())

    def _set(self, jid: str, **changes) -> None:
        with self._cond:
            if jid in self._jobs:
                self._jobs[jid].update(changes)
            finished = [j["id"] for j in self._jobs.values() if j["status"] not in ACTIVE]
            for old in finished[:-self._keep]:
                del self._jobs[old]
            self._cond.notify_all()

    def _view(self, job: dict) -> dict:
        out = dict(job)
        if job["status"] == "queued":  # how many jobs are ahead, counting the one running
            out["ahead"] = sum(1 for j in self._jobs.values()
                               if j["status"] in ACTIVE and j["created"] < job["created"])
        return out

    def get(self, jid: str, wait: float = 0) -> dict:
        """The job, after waiting up to `wait` seconds for it to finish. KeyError if unknown."""
        with self._cond:
            if jid not in self._jobs:
                raise KeyError(jid)
            if wait > 0:
                self._cond.wait_for(lambda: jid not in self._jobs or self._jobs[jid]["status"] not in ACTIVE,
                                    timeout=wait)
                if jid not in self._jobs:
                    raise KeyError(jid)
            return self._view(self._jobs[jid])

    def dismiss(self, jid: str) -> bool:
        """Forget a finished job (its saved audio stays). False if unknown or still active."""
        with self._cond:
            if jid not in self._jobs or self._jobs[jid]["status"] in ACTIVE:
                return False
            del self._jobs[jid]
            return True

    def list(self, statuses=("queued", "running", "failed")) -> list[dict]:
        with self._cond:
            return [self._view(j) for j in self._jobs.values() if j["status"] in statuses]
