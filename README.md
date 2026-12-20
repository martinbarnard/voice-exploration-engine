# breeze2

Standalone **Breeze TTS 2** (by BreezeBlue AI) voice generation: a CLI and an HTTP server, no ComfyUI.

A non-ComfyUI fork of [dragonDiffusionUK/Boyo-Breeze2](https://github.com/dragonDiffusionUK/Boyo-Breeze2). The ComfyUI node layer is gone; the model runtime is unchanged — output is bit-identical to the original node pack for the same seed and settings.

- **Voice Design** — describe a voice in plain English; no reference audio needed.
- **Voice Clone** — reference clip + its exact transcript; speaks new text in that voice.
- **Voice Direction** — clone a voice *and* steer the delivery with a description.

---

## Quick start: HTTP server (Docker)

Needs an NVIDIA GPU (8 GB+ VRAM, 12 GB recommended), the NVIDIA driver and `nvidia-container-toolkit`.

```sh
docker compose up -d --build        # first start downloads the model (~5.2 GB) to ~/.cache/breezetts2
curl -s localhost:8000/health
```

The model runs in a worker process that loads on the first request (~1 min) and stays warm while
you use it. After a minute idle (nothing running or queued) it is unloaded — the worker exits, so the GPU gets back all its
VRAM *and* its CUDA context (safe to suspend, free for games). The next request loads it again.
If a GPU fault kills the worker, the next request simply starts a fresh one.

Generate from the shell with the bundled client (standard-library Python, no venv needed):

```sh
./voicegen.py --server http://localhost:8000 \
    --description-file description.txt --text-file script.txt
# stdout:  seed=1390851128 duration=25.04 file=voicegen_20260924_150102.wav
```

Set `VOICEGEN_SERVER=http://localhost:8000` to skip `--server`. Reuse a voice with `--seed <n>`.

### API

`POST /generate` returns `audio/wav` (24 kHz mono) with headers `X-Seed`, `X-Mode`, `X-Duration`.

JSON (design):

```sh
curl -s -X POST localhost:8000/generate -H 'content-type: application/json' \
    -d '{"text": "Heyho luv, do you want to go for a ride?",
         "description": "Yorkshire lass in her 50s, forty a day", "seed": 42}' \
    -D - -o out.wav
```

Multipart (clone / direction — upload the reference clip):

```sh
curl -s -X POST localhost:8000/generate \
    -F ref_audio=@baked_voice.wav -F "ref_text=How vexingly quick daft zebras jump." \
    -F "text=Same voice, new line." -F seed=7 -o out.wav
```

| Field | Default | Notes |
|---|---|---|
| `text` | — | Required. Inline events like `(laugh)` work. |
| `description` | — | Voice/delivery description. |
| `ref_audio` / `ref_text` | — | Clone reference clip (multipart only) and its exact transcript. |
| `seed` | `-1` | `-1` = random; the seed used comes back in `X-Seed`. |
| `cfg` | `4.0` | Higher follows the description more strictly. Clone mode always uses 1.0. |
| `temperature` / `top_k` | `0.8` / `50` | Sampling. |
| `max_new_tokens` | `2048` | Upper bound on output length. |
| `stitch` | `generated_only` | `ref_then_generated` / `generated_then_ref` to join the reference clip on. |

Requests are processed one at a time on the GPU. `GET /health` reports `loaded`, `busy`,
`idle_for` and the last load/GPU error; it never loads the model itself.

Server settings (env, see `docker-compose.yml`):

| Variable | Default | |
|---|---|---|
| `BREEZE2_IDLE_TIMEOUT` | `60` | Seconds idle before unloading, short by default so a shared GPU is freed quickly; raise it to skip reloads between requests, `0` keeps the model loaded. |
| `BREEZE2_DEVICE` | `cuda` | `cuda` fails clearly without a GPU; `auto` allows (very slow) CPU fallback. |
| `BREEZE2_CHECKPOINT` | `int8-hybrid` | See [Checkpoints](#checkpoints). |
| `BREEZE2_DTYPE` / `BREEZE2_ATTENTION` | `auto` | |
| `BREEZE2_PORT` / `BREEZE2_MODEL_DIR` | `8000` / `~/.cache/breezetts2` | |

Suspending within a minute of a request still has a model on the GPU. To cover that too, install
the optional sleep hook, which stops the container before suspend and restarts it after resume:
`sudo install -m 755 contrib/breeze2-sleep-hook /usr/lib/systemd/system-sleep/breeze2`

---

## Voice explorer

Open **http://localhost:8000/explorer** for a map of voices around one you like. A map is an origin
(description + seed), two axes named as phrase pairs (e.g. *posh RP ↔ broad Leeds*, *twenties ↔
eighties*), and a probe sentence every point speaks. Click anywhere to render that point: the
description is nudged in the text encoder's embedding space by x·(axis 1) + y·(axis 2), seed fixed.
Click a mark to hear its takes, tag what you hear (⭐ keeper, 🎯 on-axis, 🌀 off-axis, ⚥ gender flip,
👥 different person, 🤖 glitch, 🗣 wrong words, ✓ reviewed) and **Bake** a take into a Voice Clone
reference.

Hatched ground has no reviewed takes yet; shading shows how often the chosen tag was heard nearby.
Every point is a fresh take (tiny nudges still change the audio from the first frame), but further
out means a more different voice. Past about ±1–1.5 the description gets swamped and traits you
didn't steer, like gender, can flip — that edge is what the shading maps.

**Clone this voice** on a take says a new line in that voice. The **Queue** lists what is waiting
and in progress (jobs run one at a time, first come first served), anything that failed, and every
saved clone and piece of speech with Play and Download; it survives a page reload.

Maps live in `BREEZE2_DATA_DIR` (`~/.local/share/breeze2`, mounted at `/data`); baked references in
its `baked/` folder, clones in `clones/` and description-only speech in `generated/` (each a WAV
plus a `.json` with the text and where it came from). `GET /api/baked/{stem}.json` gives a baked
voice as a "voice card" (`voice-card/1`: clip URL, path, sha256, transcript, description, origin)
for other services to consume; `GET /api/baked?cards=1` gives all of them. Research tools: `tools/steer_sweep.py` (1-D sweeps with speaker-similarity
scores and a listenable report) and `tools/import_sweep.py` (load a sweep into a map).

---

## MCP: voices for a model

The server speaks [MCP](https://modelcontextprotocol.io) at **http://localhost:8000/mcp** (revision
2026-07-28, stateless; older clients are answered too), so a model can use the same maps, queue and
files as the page. [Setting it up in a client](#connect-a-client) is below.

| Tool | |
|---|---|
| `engine` | Is the server up, is the model loaded, how much is queued. |
| `load_model`, `unload_model` | Warm the model up before a batch; free the GPU at once when done. Unload never interrupts a job. |
| `list_maps`, `get_map` | Maps, their axes and probe, and every take with tags and notes. |
| `list_baked_voices` | The voices you have baked, each with what `clone` needs to use it. |
| `export_voice` | One baked voice as a voice card, to hand to another service. |
| `create_map` | A new map around an origin voice. |
| `render_point` | Render a take at (x, y). |
| `clone` | Say new text in a take's voice. |
| `speak` | Say text in a voice made from a description and seed. |
| `wait` | Wait for a job; returns the result, the error, or "still going". |
| `queue` | Jobs waiting, running or failed, and recent saved audio. |
| `annotate`, `bake` | Tag or note a take; save it as a clone reference. |

Audio takes minutes, so `render_point`, `clone` and `speak` start a job, wait up to
`wait_seconds` and otherwise return a `job_id` for `wait`. Results give the WAV's `path` on this
machine and a `url`. A model can't hear, so `check=true` adds what a small speech recogniser
(faster-whisper `base.en`, on the CPU) heard and a word-match score. That is a hint and never blocks
or discards audio; accents, names and non-English text lower it.

The same jobs are plain HTTP: `POST /api/speak`, `POST /api/maps/{id}/render` and
`POST /api/maps/{id}/renders/{render}/clone` answer `202` with a job, and
`GET /api/jobs/{job}?wait=30` returns it with `result` once done. Jobs are forgotten on restart;
saved audio is not.

Tests: `python -m unittest discover tests`, and `tools/mcp_smoke.py <server-url>` (it writes a test
map, so aim it at a throwaway server).

### Connect a client

Two ways in; every client below takes one or both.

- **HTTP** — `http://localhost:8000/mcp`, served by the container. Nothing to install on the client.
- **stdio** — the client launches `python -m breeze2.mcp_server`, which talks to the running server.
  Needs this repo and a Python with `mcp` and `httpx` (`./setup.sh` makes `.venv`, or
  `python -m venv .venv && .venv/bin/pip install mcp==2.4.0`). Use it where a client can't reach
  `localhost` over HTTP.

Either way the server must be running (`docker compose up -d`; check with
`curl -s localhost:8000/health`). In the snippets, `REPO` stands for the absolute path of this folder.
A tool call can take up to about 45 s, so raise any client timeout that defaults to 60 s.

**Claude Code.** In this folder it reads `.mcp.json` and asks once to approve the server. Anywhere else:

```sh
claude mcp add --transport http --scope user breeze2-voices http://localhost:8000/mcp
# or stdio (keep --transport between the --env flags and the name):
claude mcp add --env BREEZE2_SERVER=http://localhost:8000 --env PYTHONPATH=REPO \
    --transport stdio --scope user breeze2-voices -- REPO/.venv/bin/python -m breeze2.mcp_server
```

Check with `claude mcp list`, or `/mcp` inside a session. HTTP servers get 60 s per request unless
the entry sets `"timeout"` (milliseconds), as the `.mcp.json` here does.

**Claude Desktop.** Settings → Developer → Edit Config (`claude_desktop_config.json`), stdio only,
then quit and reopen the app:

```json
{ "mcpServers": { "breeze2-voices": {
    "command": "REPO/.venv/bin/python", "args": ["-m", "breeze2.mcp_server"],
    "env": { "BREEZE2_SERVER": "http://localhost:8000", "PYTHONPATH": "REPO" } } } }
```

**claude.ai in a browser** connects from Anthropic's servers, so it cannot reach `localhost`. It
needs a public HTTPS address on port 443 in front of this server, and this server has no login: put
your own authentication in front before doing that.

**Codex CLI** (`~/.codex/config.toml`; check with `codex mcp list`):

```toml
[mcp_servers.breeze2_voices]
url = "http://localhost:8000/mcp"
tool_timeout_sec = 120        # default is 60
```

For stdio use `command = "REPO/.venv/bin/python"`, `args = ["-m", "breeze2.mcp_server"]` and an
`[mcp_servers.breeze2_voices.env]` table with `BREEZE2_SERVER` and `PYTHONPATH`.

**Gemini CLI** (`~/.gemini/settings.json`; check with `gemini mcp list` or `/mcp`). The key is
`httpUrl`; plain `url` means the older SSE transport and will not work:

```json
{ "mcpServers": { "breeze2-voices": { "httpUrl": "http://localhost:8000/mcp" } } }
```

**Cursor** (`~/.cursor/mcp.json` or `.cursor/mcp.json`) and **LM Studio** (`~/.lmstudio/mcp.json`,
from the Program tab → Install → Edit mcp.json; this is how a local model gets the tools) share one
format:

```json
{ "mcpServers": { "breeze2-voices": { "url": "http://localhost:8000/mcp" } } }
```

If the `url` form is refused, use the stdio entry from the Claude Desktop snippet (add
`"type": "stdio"` for Cursor). LM Studio asks before each tool call until you allow the tool.

**VS Code (Copilot).** A workspace-root `.mcp.json` in the same shape as this repo's, with
`"type": "http"` and the `url`; start it from "MCP: List Servers".

**Open WebUI.** Admin Settings → Integrations → add an MCP (Streamable HTTP) connection. From a
Docker install the address is `http://host.docker.internal:8000/mcp`, and that host name must be
listed in `BREEZE2_MCP_ALLOWED_HOSTS`.

**Anything else** that speaks MCP over Streamable HTTP or stdio works the same way; clients on the
2025 revisions are answered too. Only Claude Code and the Python SDK client have been run against
this server; the other entries follow each client's documentation as of December 2026.

**From another machine.** `/mcp` has no login, like the rest of the server, and only answers
requests addressed to `localhost`. To use it across your network, set in the environment before
`docker compose up -d`:

```sh
export BREEZE2_MCP_ALLOWED_HOSTS=voicebox.lan:8000     # the host:port clients will type
export BREEZE2_PUBLIC_URL=http://voicebox.lan:8000     # so audio links point at this machine
```

Results then carry a `url` the client can fetch; `path` is only meaningful on this machine.

---

## Local CLI (no Docker)

```sh
./setup.sh --download               # .venv with tested versions + model
.venv/bin/python voicegen.py --description "Drunk Eastender" --text "Alright darlin'"
```

Or a one-shot container run (loads the model each time): `./docker-voicegen.sh --description ... --text ...`

Mode is picked from the arguments: `--description` alone is Voice Design; `--ref-audio` + `--ref-text` is Voice Clone; all three is Voice Direction. Every text argument has a `-file` variant (`--text-file`, `--description-file`, `--ref-text-file`; `-` reads stdin). See `voicegen.py --help`.

Logs go to stderr; stdout is a single `seed=… duration=… file=…` line, so scripts can grab the seed:

```sh
seed=$(./voicegen.py --server http://localhost:8000 --description-file d.txt --text-file s.txt | sed 's/^seed=\([0-9]*\).*/\1/')
```

### Python

```python
import breeze2
bundle = breeze2.load_bundle("int8-hybrid")
wav, seed, mode = breeze2.synthesize(bundle, "Hello there.", description="A booming baritone")
breeze2.save_wav(wav, "out.wav")
```

---

## Checkpoints

Downloaded automatically from [drbaph/Breeze-TTS-2-comfyui](https://huggingface.co/drbaph/Breeze-TTS-2-comfyui).

| `--checkpoint` | VRAM | Notes |
|---|---|---|
| `int8-hybrid` | ~7.5 GB | Default. bf16-level quality at ~27% less VRAM. |
| `bf16` | ~10 GB | Fastest, most VRAM. Doesn't need the INT8 kernels. |
| `int8-convrot` | ~5.5 GB | Smallest. |
| `int8-text-encoder` | ~8 GB | Conservative INT8. |

The INT8 checkpoints run on [comfy-kitchen](https://pypi.org/project/comfy-kitchen/) kernels — a standalone PyPI package, not ComfyUI. Triton compiles them on first use, which is why the image includes `gcc`.

---

## Vocal events

Inline in the text:

| English | Effect |
|---|---|
| `(laugh)` | Laughter |
| `(cough)` | Cough |
| `(clears throat)` | Throat clear |
| `(sigh)` | Sigh |

Chinese equivalents: `[笑]` `[咳嗽]` `[清嗓子]` `[叹气]`

The real expressive power is in the description — describe the emotional delivery in plain English rather than relying on the short event list.

---

## Tips

**Baking a voice** — Voice Design changes accent with every seed. Find a seed you like, generate a pangram with it, then use that clip as the Voice Clone reference for consistent results:

```
How vexingly quick daft zebras jump. Pack my box with five dozen liquor jugs. The five boxing wizards jump quickly.
```

**Non-American accents** — be explicit: region, age, class markers, speech characteristics. "A Yorkshire woman in her forties from Leeds, flat northern vowels, direct delivery, calls everyone love" works far better than "British woman".

---

## Layout

```
breeze2/            package: loader, inference (synthesize), audio I/O, HTTP server
breeze2/vendor/     vendored Breeze TTS 2 model + codec (from breezeblue-ai/breeze-tts via
                    Saganaki22/ComfyUI-Breeze-TTS-2) — check their licences before redistributing
voicegen.py         CLI (local model or --server client)
Dockerfile, docker-compose.yml, docker-voicegen.sh, setup.sh
```
