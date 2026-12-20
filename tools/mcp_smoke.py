#!/usr/bin/env python3
"""Smoke test for the MCP server: drive every tool over HTTP and over stdio.

  .venv/bin/python tools/mcp_smoke.py http://localhost:8011

It creates a map called "mcp smoke test", renders one point on it, clones it and makes one line
of speech, so the server URL is required: point it at a throwaway server unless you want those on
your real data.
"""

import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters

if len(sys.argv) != 2:
    sys.exit(__doc__)
SERVER = sys.argv[1].rstrip("/")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


async def call(client, tool, /, **args):
    res = await client.call_tool(tool, args)
    if res.is_error:
        raise RuntimeError(f"{tool} failed: {res.content[0].text}")
    data = res.structured_content
    if data is None:
        data = json.loads(res.content[0].text)
    return data["result"] if set(data) == {"result"} else data


async def finish(client, job):
    while job["status"] in ("queued", "running"):
        job = await call(client, "wait", job_id=job["job_id"], seconds=20)
    assert job["status"] == "done", job
    return job["result"]


async def drive(client, label):
    tools = sorted(t.name for t in (await client.list_tools()).tools)
    print(f"[{label}] protocol {client.protocol_version}, {len(tools)} tools: {', '.join(tools)}")
    eng = await call(client, "engine")
    print(f"[{label}] engine: loaded={eng['model_loaded']} busy={eng['busy']} data={eng['data_folder']}")
    m = await call(client, "create_map", name="mcp smoke test", description="A calm Yorkshire woman in her fifties.",
                   seed=1234, across_from="quiet", across_to="loud", up_from="young", up_to="old",
                   probe="Testing, one two three.")
    assert any(x["id"] == m["map_id"] for x in await call(client, "list_maps"))
    take = await finish(client, await call(client, "render_point", map_id=m["map_id"], x=0, y=0, wait_seconds=0))
    print(f"[{label}] render: {take['render_id']} {take['duration']}s {take['path']}")
    await call(client, "annotate", map_id=m["map_id"], render_id=take["render_id"], note="made by mcp_smoke", reviewed=True)
    got = await call(client, "get_map", map_id=m["map_id"])
    assert got["takes"][0]["note"] == "made by mcp_smoke" and got["takes"][0]["reviewed"], got["takes"]
    spoken, cloned = await asyncio.gather(  # two jobs at once: one waits behind the other
        call(client, "speak", text="Hello from the model.", description="A calm man.", check=True, wait_seconds=0),
        call(client, "clone", map_id=m["map_id"], render_id=take["render_id"], text="A new line.", check=True, wait_seconds=0))
    spoken, cloned = await finish(client, spoken), await finish(client, cloned)
    for rec in (spoken, cloned):
        assert os.path.basename(rec["path"]).endswith(".wav") and rec["url"].startswith("http"), rec
        print(f"[{label}] {rec['kind']}: {rec['duration']}s seed {rec['seed']} check={rec.get('check')}")
    baked = await call(client, "bake", map_id=m["map_id"], render_id=take["render_id"])
    voice = next(v for v in await call(client, "list_baked_voices") if v.get("render_id") == take["render_id"])
    card = await call(client, "export_voice", stem=voice["stem"])
    assert card["format"] == "voice-card/1" and card["audio"]["url"] == voice["url"], card
    assert len(card["audio"]["sha256"]) == 64 and card["transcript"] == "Testing, one two three.", card
    q = await call(client, "queue", saved_limit=5)
    assert any(s["id"] == cloned["id"] for s in q["saved"]), q["saved"]
    res = await client.call_tool("wait", {"job_id": "nosuchjob0"})
    assert res.is_error, "an unknown job must be an error"
    print(f"[{label}] bake: {baked['wav']}; unknown job -> {res.content[0].text[:60]!r}")


async def main():
    async with Client(SERVER + "/mcp") as client:
        await drive(client, "http")
    stdio = StdioServerParameters(command=sys.executable, args=["-m", "breeze2.mcp_server"], cwd=ROOT,
                                  env={**os.environ, "BREEZE2_SERVER": SERVER})
    async with Client(stdio) as client:
        await drive(client, "stdio")
    print("OK")


asyncio.run(main())
