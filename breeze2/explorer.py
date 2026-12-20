"""
breeze2 — explorer.py
Voice explorer: a 2D plane of steering offsets around an origin voice.

  GET   /explorer                                  the page
  GET   /api/tags                                  feedback tags
  GET   /api/maps                 POST /api/maps   list / create maps
  GET   /api/maps/{id}                             map + renders
  GET   /api/maps/{id}/audio/{render}.wav
  PATCH /api/maps/{id}/renders/{render}  {tags, note, reviewed}
  POST  /api/maps/{id}/renders/{render}/bake       save as a clone reference
  GET   /api/baked                                 baked references       GET /api/baked/{stem}.wav
  GET   /api/baked/{stem}.json                     one as a voice-card/1  GET /api/baked?cards=1 for all

Anything that needs the GPU starts a job and answers at once (202) with the job; poll it:

  POST  /api/maps/{id}/render     {x, y}           render the next take at (x, y)
  POST  /api/maps/{id}/renders/{render}/clone  {text}   say new text in this take's voice; saved
  POST  /api/speak   {text, description, seed}     speech from a description, no map; saved
  GET   /api/jobs/{job}?wait=30                    the job; `result` once status is "done"
  DELETE /api/jobs/{job}                           forget a finished job (saved audio stays)
  GET   /api/queue                                 jobs queued/running/failed + saved speech
  GET   /api/saved/{clone|speech}/{id}.wav
  POST  /api/model/load                            load the model ahead of time (a job, like the others)
  POST  /api/model/unload                          free the GPU now; refused while jobs are waiting or running

Each of the three POSTs takes "check": true to add a transcript check to the result (see check.py).
"""

import asyncio
import os
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ._log import log
from .audio import SAMPLE_RATE, load_audio, wav_bytes
from .check import transcript_check
from .inference import validate_request
from .jobs import ACTIVE, JobError, Jobs
from .maps import TAGS, take_seed
from .worker import WorkerError, describe

router = APIRouter()
_PAGE = os.path.join(os.path.dirname(__file__), "static", "explorer.html")
MAX_WAIT = 50.0  # seconds a poll may hold the connection


class AxisIn(BaseModel):
    a: str = Field(min_length=1, max_length=200)
    b: str = Field(min_length=1, max_length=200)


class MapIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=1000)
    seed: int = Field(ge=1, le=2**31 - 1)
    axes: list[AxisIn] = Field(min_length=2, max_length=2)
    probe: str = Field(default="Hello love, how are you today?", min_length=1, max_length=300)
    temperature: float = Field(default=0.8, gt=0, le=2)
    cfg: float = Field(default=4.0, ge=1, le=10)
    mode: str = Field(default="raw", pattern="^(raw|norm)$")
    range: float = Field(default=2.5, gt=0, le=5)


class RenderIn(BaseModel):
    x: float
    y: float
    check: bool = False


class RenderPatch(BaseModel):
    tags: list[str] | None = None
    note: str | None = None
    reviewed: bool | None = None


class CloneIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    check: bool = False


class SpeakIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    description: str = Field(min_length=1, max_length=1000)
    seed: int = Field(default=-1, ge=-1, le=2**31 - 1)  # -1 = pick one; it is reported back
    temperature: float = Field(default=0.8, gt=0, le=2)
    cfg: float = Field(default=4.0, ge=1, le=10)
    check: bool = False


def _store(request: Request):
    return request.app.state.maps


def _jobs(request: Request) -> Jobs:
    return request.app.state.jobs


def _get_map(request: Request, map_id: str) -> dict:
    try:
        return _store(request).get(map_id)
    except KeyError:
        raise HTTPException(404, f"no map {map_id}")


def _run(worker, **job):
    """worker.run with failures turned into a message fit for the queue."""
    try:
        return worker.run(**job)
    except WorkerError as e:
        raise JobError(describe(e)[1])


@router.get("/explorer", include_in_schema=False)
def page():
    return FileResponse(_PAGE, media_type="text/html")


@router.get("/api/tags")
def tags():
    return TAGS


@router.get("/api/maps")
def list_maps(request: Request):
    return _store(request).list_maps()


@router.post("/api/maps")
def create_map(request: Request, body: MapIn):
    return _store(request).create(
        name=body.name, description=body.description, seed=body.seed,
        axes=[a.model_dump() for a in body.axes], probe=body.probe, temperature=body.temperature,
        cfg=body.cfg, mode=body.mode, range_=body.range,
    )


@router.get("/api/maps/{map_id}")
def get_map(request: Request, map_id: str):
    return _get_map(request, map_id)


@router.post("/api/maps/{map_id}/render", status_code=202)
def render(request: Request, map_id: str, body: RenderIn):
    m = _get_map(request, map_id)
    lim = m["range"]
    if not (-lim <= body.x <= lim and -lim <= body.y <= lim):
        raise HTTPException(400, f"point outside the map (±{lim})")
    x, y = round(body.x, 2) + 0.0, round(body.y, 2) + 0.0  # +0.0 folds -0.0 into 0.0
    store, worker = _store(request), request.app.state.worker

    def work():
        m = store.get(map_id)  # read again: takes queued before this one may have landed
        take = store.next_take(m, x, y)
        wav, used_seed, _mode = _run(
            worker, text=m["probe"], description=m["origin"]["description"],
            seed=take_seed(m["origin"]["seed"], take), cfg_scale=m["cfg"], temperature=m["temperature"],
            max_new_tokens=400,
            steer={"axes": [[ax["a"], ax["b"]] for ax in m["axes"]], "coords": [x, y], "mode": m["mode"]})
        rec = store.add_render(map_id, x=x, y=y, take=take, seed=used_seed,
                               wav_bytes=wav_bytes(wav), duration=len(wav) / SAMPLE_RATE)
        log(f"[breeze2] explorer {map_id} ({x:+.2f}, {y:+.2f}) take {take} seed {used_seed}")
        out = {**rec, "kind": "render", "map_id": map_id, "text": m["probe"],
               "path": os.path.join(store.display_root, "maps", map_id, f"{rec['id']}.wav")}
        if body.check:
            out["check"] = transcript_check(store.audio_path(map_id, rec["id"]), m["probe"])
        return out

    return _jobs(request).submit(work, kind="render", map_id=map_id, map_name=m["name"], x=x, y=y)


@router.get("/api/maps/{map_id}/audio/{render_id}.wav")
def audio(request: Request, map_id: str, render_id: str):
    try:
        path = _store(request).audio_path(map_id, render_id)
    except KeyError:
        raise HTTPException(404, "no such render")
    if not os.path.isfile(path):
        raise HTTPException(404, "no such render")
    return FileResponse(path, media_type="audio/wav")


@router.patch("/api/maps/{map_id}/renders/{render_id}")
def update_render(request: Request, map_id: str, render_id: str, body: RenderPatch):
    try:
        return _store(request).update_render(map_id, render_id, tags=body.tags, note=body.note,
                                             reviewed=body.reviewed)
    except KeyError:
        raise HTTPException(404, "no such render")


@router.post("/api/maps/{map_id}/renders/{render_id}/bake")
def bake(request: Request, map_id: str, render_id: str):
    try:
        return _store(request).bake(map_id, render_id)
    except KeyError:
        raise HTTPException(404, "no such render")


def _base_url(request: Request) -> str:
    """Where a client should fetch audio from: the configured public address, else the one it called."""
    return (os.environ.get("BREEZE2_PUBLIC_URL") or str(request.base_url)).rstrip("/")


@router.get("/api/baked")
def list_baked(request: Request, cards: bool = False):
    if cards:
        return _store(request).baked_cards(_base_url(request))
    return _store(request).list_baked()


@router.get("/api/baked/{stem}.json")
def baked_card(request: Request, stem: str):
    try:
        return _store(request).baked_card(stem, _base_url(request))
    except KeyError:
        raise HTTPException(404, "no such baked voice")


@router.get("/api/baked/{stem}.wav")
def baked_audio(request: Request, stem: str):
    try:
        path = _store(request).baked_path(stem)
    except KeyError:
        raise HTTPException(404, "no such baked voice")
    if not os.path.isfile(path):
        raise HTTPException(404, "no such baked voice")
    return FileResponse(path, media_type="audio/wav")


@router.post("/api/maps/{map_id}/renders/{render_id}/clone", status_code=202)
def clone(request: Request, map_id: str, render_id: str, body: CloneIn):
    """Say new text in a take's voice (the take + the map's probe are the reference) and save it."""
    m = _get_map(request, map_id)
    store, worker = _store(request), request.app.state.worker
    rec = next((r for r in m["renders"] if r["id"] == render_id), None)
    if rec is None or not os.path.isfile(store.audio_path(map_id, render_id)):
        raise HTTPException(404, "no such render")
    try:
        ref = load_audio(store.audio_path(map_id, render_id))
        validate_request(body.text, None, ref, m["probe"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    text = body.text.strip()

    def work():
        wav, seed, _mode = _run(worker, text=text, description=None, ref_audio=ref, ref_text=m["probe"],
                                seed=-1, cfg_scale=4.0, temperature=0.8, top_k=50, max_new_tokens=2048)
        out = store.add_clone(m, rec, text=text, seed=seed, wav_bytes=wav_bytes(wav),
                              duration=len(wav) / SAMPLE_RATE)
        log(f"[breeze2] explorer clone {out['id']} | {out['duration']:.2f}s | seed={seed}")
        if body.check:
            out = store.set_check(out, transcript_check(store.saved_path("clone", out["id"]), text))
        return out

    return _jobs(request).submit(work, kind="clone", map_id=map_id, map_name=m["name"],
                                 render_id=render_id, x=rec["x"], y=rec["y"], text=text)


@router.post("/api/speak", status_code=202)
def speak(request: Request, body: SpeakIn):
    """Speech from a description and seed, with no map. Saved under generated/."""
    try:
        text, description, _ref_text, _mode = validate_request(body.text, body.description)
    except ValueError as e:
        raise HTTPException(400, str(e))
    store, worker = _store(request), request.app.state.worker

    def work():
        wav, seed, _mode = _run(worker, text=text, description=description, seed=body.seed,
                                cfg_scale=body.cfg, temperature=body.temperature, top_k=50,
                                max_new_tokens=2048)
        out = store.add_speech(text=text, description=description, seed=seed, wav_bytes=wav_bytes(wav),
                               duration=len(wav) / SAMPLE_RATE)
        log(f"[breeze2] explorer speech {out['id']} | {out['duration']:.2f}s | seed={seed}")
        if body.check:
            out = store.set_check(out, transcript_check(store.saved_path("speech", out["id"]), text))
        return out

    return _jobs(request).submit(work, kind="speech", description=description, text=text)


@router.post("/api/model/load", status_code=202)
def load_model(request: Request):
    """Load the model ahead of the first request. It still unloads after the idle timeout."""
    worker = request.app.state.worker

    def work():
        try:
            info = worker.load()
        except WorkerError as e:
            raise JobError(describe(e)[1])
        return {"kind": "load", "loaded": True, "unloads_after_idle_s": worker.idle_timeout, **info}

    return _jobs(request).submit(work, kind="load")


@router.post("/api/model/unload")
def unload_model(request: Request):
    """Unload the model now. Never interrupts work: with jobs waiting or running it does nothing."""
    worker = request.app.state.worker
    active = _jobs(request).list(statuses=ACTIVE)
    if active or not worker.unload():
        n = max(len(active), 1)
        return {"unloaded": False, "loaded": worker.loaded,
                "reason": f"{n} job{'s are' if n > 1 else ' is'} waiting or running; the model unloads by itself "
                          f"{worker.idle_timeout:.0f}s after the last one finishes"}
    return {"unloaded": True, "loaded": False}


@router.get("/api/jobs/{job_id}")
async def get_job(request: Request, job_id: str, wait: float = 0):
    """The job; with ?wait=N, hold up to N seconds (max 50) for it to finish."""
    jobs, deadline = _jobs(request), time.monotonic() + max(0.0, min(wait, MAX_WAIT))
    while True:  # async, so a waiting poll holds no thread, and stops when the caller goes away
        try:
            job = jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, "no such job: ids are forgotten when the server restarts and after about "
                                     "200 newer jobs have finished (saved audio stays; see the queue)")
        if job["status"] not in ACTIVE or time.monotonic() >= deadline or await request.is_disconnected():
            return job
        await asyncio.sleep(0.25)


@router.delete("/api/jobs/{job_id}")
def dismiss_job(request: Request, job_id: str):
    if not _jobs(request).dismiss(job_id):
        raise HTTPException(404, "no such finished job")
    return {"ok": True}


@router.get("/api/queue")
def queue(request: Request):
    store = _store(request)
    return {"jobs": _jobs(request).list(), "saved": store.list_saved(), "folder": store.display_root}


@router.get("/api/saved/{kind}/{item_id}.wav")
def saved_audio(request: Request, kind: str, item_id: str):
    try:
        path = _store(request).saved_path(kind, item_id)
    except KeyError:
        raise HTTPException(404, "no such file")
    if not os.path.isfile(path):
        raise HTTPException(404, "no such file")
    return FileResponse(path, media_type="audio/wav")
