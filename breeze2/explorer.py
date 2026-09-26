"""
breeze2 — explorer.py
Voice explorer: a 2D plane of steering offsets around an origin voice.

  GET   /explorer                                  the page
  GET   /api/tags                                  feedback tags
  GET   /api/maps                 POST /api/maps   list / create maps
  GET   /api/maps/{id}                             map + renders
  POST  /api/maps/{id}/render     {x, y}           render the next take at (x, y)
  GET   /api/maps/{id}/audio/{render}.wav
  PATCH /api/maps/{id}/renders/{render}  {tags, note, reviewed}
  POST  /api/maps/{id}/renders/{render}/bake       save as a clone reference
"""

import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ._log import log
from .audio import SAMPLE_RATE, wav_bytes
from .maps import TAGS, take_seed
from .worker import WorkerError, describe

router = APIRouter()
_PAGE = os.path.join(os.path.dirname(__file__), "static", "explorer.html")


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


class RenderPatch(BaseModel):
    tags: list[str] | None = None
    note: str | None = None
    reviewed: bool | None = None


def _store(request: Request):
    return request.app.state.maps


def _get_map(request: Request, map_id: str) -> dict:
    try:
        return _store(request).get(map_id)
    except KeyError:
        raise HTTPException(404, f"no map {map_id}")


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


@router.post("/api/maps/{map_id}/render")
async def render(request: Request, map_id: str, body: RenderIn):
    m = _get_map(request, map_id)
    lim = m["range"]
    if not (-lim <= body.x <= lim and -lim <= body.y <= lim):
        raise HTTPException(400, f"point outside the map (±{lim})")
    x, y = round(body.x, 2) + 0.0, round(body.y, 2) + 0.0  # +0.0 folds -0.0 into 0.0
    store = _store(request)
    take = store.next_take(m, x, y)
    seed = take_seed(m["origin"]["seed"], take)
    job = dict(
        text=m["probe"], description=m["origin"]["description"], seed=seed,
        cfg_scale=m["cfg"], temperature=m["temperature"], max_new_tokens=400,
        steer={"axes": [[ax["a"], ax["b"]] for ax in m["axes"]], "coords": [x, y], "mode": m["mode"]},
    )
    worker = request.app.state.worker
    try:
        wav, used_seed, _mode = await run_in_threadpool(lambda: worker.run(**job))
    except WorkerError as e:
        status, detail = describe(e)
        raise HTTPException(status, detail)
    rec = store.add_render(map_id, x=x, y=y, take=take, seed=used_seed,
                           wav_bytes=wav_bytes(wav), duration=len(wav) / SAMPLE_RATE)
    log(f"[breeze2] explorer {map_id} ({x:+.2f}, {y:+.2f}) take {take} seed {used_seed}")
    return rec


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
