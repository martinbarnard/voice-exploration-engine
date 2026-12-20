"""
breeze2 — mcp_server.py
MCP server for the voice explorer, so a model can use the same voices, maps and queue as the page.

It is a thin client of the breeze2 HTTP server and holds no state of its own (MCP 2026-07-28,
stateless): every tool call is one or two HTTP requests. Two ways to reach it:

  http   served by the breeze2 server itself at  http://<host>:8000/mcp
  stdio  python -m breeze2.mcp_server            (talks to $BREEZE2_SERVER, default http://127.0.0.1:8000)

Speech takes about a second per second of audio, plus a minute to load the model after a break,
so the tools that make audio start a job and hand back a job id. They wait a little in case it is
quick; otherwise call `wait` with the id. (The MCP Tasks extension would do this in the protocol;
the Python SDK does not ship it yet, and a server-made handle passed back as an argument is what
the stateless spec recommends.)
"""

import os
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

BASE = os.environ.get("BREEZE2_SERVER", "http://127.0.0.1:8000").rstrip("/")
# What a client that is not on this machine should use in place of BASE to fetch audio.
PUBLIC = os.environ.get("BREEZE2_PUBLIC_URL", BASE).rstrip("/")
MAX_WAIT = 45  # seconds one tool call may block; clients commonly time out at 60
_app = None  # set by http_app(): the breeze2 server this endpoint is part of, called in-process

mcp = MCPServer(
    "breeze2-voices",
    title="Breeze voice explorer",
    log_level="WARNING",
    instructions=(
        "Text-to-speech with designed voices (Breeze TTS 2, local GPU). A voice is a text description plus "
        "a seed. A map explores voices around one origin voice along two axes; each point on it holds "
        "takes (renders) that all say the map's probe sentence. Typical uses: `speak` for a line in a "
        "described voice; `list_baked_voices` for the voices a person has chosen to keep, or "
        "`list_maps`/`get_map` for takes tagged as keepers, then `clone` to make that exact voice say "
        "something new; `render_point` to explore a map.\n"
        "Audio jobs run one at a time and take roughly a second per second of speech (the first after a "
        "break also loads the model, about a minute). speak/clone/render_point wait briefly and otherwise "
        "return a job_id: pass it to `wait` until status is done or failed.\n"
        "The GPU is shared: the model loads by itself on the first job and unloads by itself shortly after "
        "the last one (see `engine` for whether it is loaded and how long that is). You rarely need "
        "`load_model`/`unload_model`: unload when you are done and want the GPU free at once; load only to "
        "warm up just before a batch. Batch your jobs together so the model is not reloaded between them.\n"
        "You cannot hear the audio. Results give the file `path` on the server's machine and a `url`; pass "
        "check=true to have a speech recogniser report what it heard and a word-match score. That check is "
        "a hint, not a verdict: accents, names and non-English text lower it.\n"
        "Send text exactly as the user wrote it; do not correct spelling or punctuation, odd spellings "
        "steer pronunciation. Inline events such as (laugh), (cough), (sigh) are performed, not spoken."
    ),
)


async def _api(method: str, path: str, *, timeout: float = 30, **kw) -> Any:
    # Served from inside the breeze2 server, call it in-process: no port to guess, no network hop.
    where = dict(transport=httpx.ASGITransport(app=_app), base_url="http://breeze2") if _app is not None \
        else dict(base_url=BASE)
    try:
        async with httpx.AsyncClient(timeout=timeout, **where) as client:
            res = await client.request(method, path, **kw)
    except httpx.HTTPError as e:
        raise ToolError(f"breeze2 server not reachable at {BASE} ({type(e).__name__}). "
                           "Start it with `docker compose up -d` in the breeze2 repo.") from None
    if res.status_code >= 400:
        try:
            detail = res.json().get("detail", res.text)
        except ValueError:
            detail = res.text
        raise ToolError(f"{detail} (HTTP {res.status_code})")
    return res.json()


def _audio_url(rec: dict) -> str | None:
    if rec.get("kind") == "render":
        return f"{PUBLIC}/api/maps/{rec['map_id']}/audio/{rec['id']}.wav"
    if rec.get("kind") in ("clone", "speech"):
        return f"{PUBLIC}/api/saved/{rec['kind']}/{rec['id']}.wav"
    return None


def _job(job: dict) -> dict:
    """A job as a model should see it."""
    out = {"job_id": job["id"], "status": job["status"], "kind": job.get("kind")}
    if job["status"] == "queued":
        out["ahead"] = job.get("ahead", 0)
    if job["status"] in ("queued", "running"):
        out["next"] = f"call wait(job_id=\"{job['id']}\") until status is done or failed"
    elif job["status"] == "failed":
        out["error"] = job.get("error")
    elif job["status"] == "done":
        rec = dict(job["result"])
        if _audio_url(rec):
            rec["url"] = _audio_url(rec)
        if rec.get("kind") == "render":
            rec["render_id"] = rec.pop("id")
        out["result"] = rec
    return out


async def _start(path: str, body: dict, wait_seconds: int) -> dict:
    job = await _api("POST", path, json=body)
    if wait_seconds <= 0:
        return _job(job)
    try:
        return await _wait(job["id"], wait_seconds)
    except ToolError as e:  # the job is queued: never lose its id, or the model would start it again
        return _job(job) | {"note": f"started, but checking on it failed ({e}); do not start it again"}


async def _wait(job_id: str, seconds: int) -> dict:
    seconds = max(0, min(int(seconds), MAX_WAIT))
    return _job(await _api("GET", f"/api/jobs/{job_id}", params={"wait": seconds}, timeout=seconds + 15))


Check = Annotated[bool, Field(description="Also report what a speech recogniser heard and a word-match score (a hint, English only).")]
WaitS = Annotated[int, Field(ge=0, le=MAX_WAIT, description="Seconds to wait for the audio before returning a job_id instead (0 = return at once).")]


@mcp.tool()
async def engine() -> dict:
    """Is the voice server up, is the model loaded on the GPU right now, and what is in the queue?"""
    health = await _api("GET", "/health")
    q = await _api("GET", "/api/queue")
    return {"server": PUBLIC, "page": f"{PUBLIC}/explorer", "model_loaded": health["loaded"], "busy": health["busy"],
            "last_error": health.get("last_error"), "unloads_after_idle_s": health.get("idle_timeout"),
            "jobs_waiting_or_running": sum(j["status"] != "failed" for j in q["jobs"]),
            "data_folder": q["folder"]}


@mcp.tool()
async def load_model(wait_seconds: WaitS = MAX_WAIT) -> dict:
    """Load the TTS model onto the GPU now (about a minute, ~8 GB of VRAM), ahead of a batch of jobs.

    Optional: any audio job loads it anyway. It unloads by itself after the idle time `engine` reports.
    """
    return await _start("/api/model/load", {}, wait_seconds)


@mcp.tool()
async def unload_model() -> dict:
    """Unload the TTS model and free the GPU now, instead of waiting for the idle timeout.

    Never interrupts work: if jobs are waiting or running nothing happens and the reason is returned.
    """
    return await _api("POST", "/api/model/unload")


@mcp.tool()
async def list_maps() -> list[dict]:
    """List the voice maps: id, name and how many takes each holds."""
    return await _api("GET", "/api/maps")


@mcp.tool()
async def get_map(map_id: str, keepers_only: bool = False) -> dict:
    """A map: its origin voice, axes, probe sentence, and every take with tags and notes.

    Coordinates run from -range to +range. x moves along axes[0] (a at the left, b at the right),
    y along axes[1] (a at the bottom, b at the top). Takes a person liked carry the tag "keeper".
    """
    m = await _api("GET", f"/api/maps/{map_id}")
    tags = await _api("GET", "/api/tags")
    takes = [{"render_id": r["id"], "x": r["x"], "y": r["y"], "take": r["take"], "seed": r["seed"],
              "duration": r["duration"], "tags": r["tags"], "note": r.get("note", ""), "reviewed": r["reviewed"],
              "url": f"{PUBLIC}/api/maps/{map_id}/audio/{r['id']}.wav"}
             for r in m["renders"] if not keepers_only or "keeper" in r["tags"]]
    return {"id": m["id"], "name": m["name"], "origin": m["origin"], "axes": m["axes"], "probe": m["probe"],
            "range": m["range"], "steering": m["mode"], "temperature": m["temperature"],
            "tag_meanings": {t["id"]: t["label"] for t in tags}, "takes": takes}


@mcp.tool()
async def list_baked_voices() -> list[dict]:
    """The voices a person has baked: takes they picked out and saved as clone references. Start here
    when asked to use "one of my voices".

    Each has the origin description, where on its map it sits, the transcript its reference clip
    speaks, and file paths. When map_id and render_id are present, pass them to `clone` to say new
    text in that voice; without render_id the take is gone from its map and only the files remain.
    To hand a voice to another service (the singing-engine's `sing`, say), pass its stem to
    `export_voice` and give that service the card.
    """
    baked = await _api("GET", "/api/baked")
    return [{**b, "url": f"{PUBLIC}/api/baked/{quote(b['stem'])}.wav"} for b in baked]


@mcp.tool()
async def export_voice(
    stem: Annotated[str, Field(description="A baked voice's `stem`, from list_baked_voices.")],
) -> dict:
    """A baked voice as a voice card ("voice-card/1"): one object another service can use the voice from.

    It carries the reference clip (url, path on the server's machine, sha256, length), the exact
    transcript the clip speaks, the voice's name and description, and where it came from. The sha256
    changes when the voice is baked again, so a service that caches per voice knows to start over.
    name, description and source.render_id are null when the map or the take has since been removed.
    """
    card = await _api("GET", f"/api/baked/{quote(stem, safe='')}.json")
    card["audio"]["url"] = f"{PUBLIC}/api/baked/{quote(card['id'])}.wav"
    return card


@mcp.tool()
async def create_map(
    name: str,
    description: Annotated[str, Field(description="The origin voice, in plain words.")],
    seed: Annotated[int, Field(ge=1, le=2**31 - 1)],
    across_from: Annotated[str, Field(description="Phrase for the left end of the x axis, e.g. 'posh RP'.")],
    across_to: Annotated[str, Field(description="Phrase for the right end, e.g. 'broad Leeds'.")],
    up_from: Annotated[str, Field(description="Phrase for the bottom of the y axis, e.g. 'twenties'.")],
    up_to: Annotated[str, Field(description="Phrase for the top, e.g. 'eighties'.")],
    probe: Annotated[str, Field(max_length=300, description="The sentence every point speaks.")] = "Hello love, how are you today?",
    reach: Annotated[float, Field(gt=0, le=5, description="Map runs from -reach to +reach; past about 1.5 voices drift.")] = 2.5,
) -> dict:
    """Create a new map around an origin voice. Nothing is rendered until render_point is called."""
    m = await _api("POST", "/api/maps", json={
        "name": name, "description": description, "seed": seed, "probe": probe, "range": reach,
        "axes": [{"a": across_from, "b": across_to}, {"a": up_from, "b": up_to}]})
    return {"map_id": m["id"], "name": m["name"], "range": m["range"], "page": f"{PUBLIC}/explorer"}


@mcp.tool()
async def render_point(map_id: str, x: float, y: float, check: Check = False, wait_seconds: WaitS = 30) -> dict:
    """Render a take at (x, y) on a map: the origin voice nudged along the axes, saying the probe.

    Rendering the same point again gives another take with a different seed.
    """
    return await _start(f"/api/maps/{map_id}/render", {"x": x, "y": y, "check": check}, wait_seconds)


@mcp.tool()
async def clone(
    map_id: str, render_id: str,
    text: Annotated[str, Field(max_length=5000, description="What to say, exactly as it should be spoken.")],
    check: Check = False, wait_seconds: WaitS = 30,
) -> dict:
    """Say new text in the voice of one take (find takes with get_map). The audio is saved."""
    return await _start(f"/api/maps/{map_id}/renders/{render_id}/clone", {"text": text, "check": check}, wait_seconds)


@mcp.tool()
async def speak(
    text: Annotated[str, Field(max_length=5000, description="What to say, exactly as it should be spoken.")],
    description: Annotated[str, Field(max_length=1000, description="The voice, in plain words: who, accent, age, mood, delivery.")],
    seed: Annotated[int, Field(ge=-1, le=2**31 - 1, description="Same description + seed = same voice. -1 picks one and reports it.")] = -1,
    check: Check = False, wait_seconds: WaitS = 30,
) -> dict:
    """Say text in a voice made from a description, with no map. The audio is saved."""
    return await _start("/api/speak", {"text": text, "description": description, "seed": seed, "check": check},
                        wait_seconds)


@mcp.tool()
async def wait(job_id: str, seconds: Annotated[int, Field(ge=0, le=MAX_WAIT)] = MAX_WAIT) -> dict:
    """Wait for a job. Returns its result when done, the error when failed, or its status if still going."""
    return await _wait(job_id, seconds)


@mcp.tool()
async def queue(saved_limit: Annotated[int, Field(ge=0, le=100)] = 10) -> dict:
    """Jobs waiting, running or failed, and the most recent saved clones and speech."""
    q = await _api("GET", "/api/queue")
    saved = [{**c, "url": _audio_url(c)} for c in q["saved"][:saved_limit]]
    return {"jobs": [_job(j) | {k: j[k] for k in ("text", "map_id", "x", "y") if k in j} for j in q["jobs"]],
            "saved": saved, "data_folder": q["folder"]}


@mcp.tool()
async def annotate(
    map_id: str, render_id: str,
    tags: Annotated[list[str] | None, Field(description="Replaces the take's tags. Ids are listed by get_map under tag_meanings.")] = None,
    note: Annotated[str | None, Field(max_length=500)] = None,
    reviewed: bool | None = None,
) -> dict:
    """Set tags, a note or the reviewed flag on a take. Tags describe how it sounds, so only set
    them from what a person said they heard (or say in the note that it is a guess)."""
    body = {k: v for k, v in (("tags", tags), ("note", note), ("reviewed", reviewed)) if v is not None}
    if not body:
        raise ToolError("give at least one of tags, note, reviewed")
    return await _api("PATCH", f"/api/maps/{map_id}/renders/{render_id}", json=body)


@mcp.tool()
async def bake(map_id: str, render_id: str) -> dict:
    """Copy a take and its transcript into the baked/ folder as a voice-clone reference pair."""
    return await _api("POST", f"/api/maps/{map_id}/renders/{render_id}/bake")


def http_app(app=None):
    """The stateless HTTP endpoint (/mcp), for mounting in the breeze2 server `app`."""
    global _app
    _app = app
    from mcp.server.transport_security import TransportSecuritySettings
    hosts = ["localhost:*", "127.0.0.1:*", "[::1]:*"]
    hosts += [h.strip() for h in os.environ.get("BREEZE2_MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    return mcp.streamable_http_app(
        streamable_http_path="/mcp", stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(allowed_hosts=hosts))


if __name__ == "__main__":
    mcp.run("stdio")
