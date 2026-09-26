#!/usr/bin/env python3
"""
voicegen.py — Breeze TTS 2 voice generation from the command line.

Mode is picked from the arguments you give:
  --description only                        -> Voice Design
  --ref-audio + --ref-text                  -> Voice Clone
  --ref-audio + --ref-text + --description  -> Voice Direction

Runs the model locally, or with --server (or $VOICEGEN_SERVER) sends the job to a
running breeze2 server instead, which needs only the Python standard library.

Logs go to stderr. stdout gets one line, easy to parse:
  seed=<seed> duration=<seconds> file=<path>

Examples:
  voicegen.py --description-file description.txt --text-file script.txt
  voicegen.py --description-file description.txt --words kettle ducks bridge
  voicegen.py --description "Drunk Eastender" --text "Alright darlin'" --seed 42
  voicegen.py --server http://localhost:8000 --description-file d.txt --text-file s.txt
"""

import argparse
import json
import os
import sys
import time
import uuid
import urllib.error
import urllib.request

template = """
I nearly didn't go out that morning. The sky was its usual grey, the
kettle had just boiled, and the sofa was making a very good argument.

But halfway down the lane, I heard it: a low, steady hum, just beyond
the old bridge. "Hello?" I called. "Is anyone there?"

Nothing. Only the river, and three unimpressed ducks. So I shook my
head, chuckled, and kept on walking.

That's me. Today's words are: {}, {}, {}.
"""

PACK_ROOT = os.path.dirname(os.path.abspath(__file__))
if PACK_ROOT not in sys.path:
    sys.path.insert(0, PACK_ROOT)

CHECKPOINT_NAMES = ["int8-hybrid", "bf16", "int8-convrot", "int8-text-encoder"]
STITCH_MODES = ["generated_only", "ref_then_generated", "generated_then_ref"]


def _log(*args):
    print(*args, file=sys.stderr, flush=True)


def _read_text_arg(value, path, what, parser):
    if path:
        if path == "-":
            return sys.stdin.read()
        try:
            with open(path, encoding="utf-8") as f:
                return f.read()
        except OSError as e:
            parser.error(f"cannot read {what} file: {e}")
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Breeze TTS 2 voice generation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    text = p.add_mutually_exclusive_group(required=True)
    text.add_argument(
        "--text", help="Text to speak. Inline events like (laugh) (sigh) (cough) work."
    )
    text.add_argument(
        "--text-file", help="Read the text to speak from a file ('-' for stdin)."
    )
    text.add_argument(
        "--words",
        nargs=3,
        metavar=("WORD1", "WORD2", "WORD3"),
        help="Speak the built-in murmurmill template with these three words filled in.",
    )

    desc = p.add_mutually_exclusive_group()
    desc.add_argument(
        "--description",
        "--instruction",
        dest="description",
        help="Voice/delivery description (Voice Design, or Voice Direction with --ref-audio).",
    )
    desc.add_argument(
        "--description-file", help="Read the description from a file ('-' for stdin)."
    )

    p.add_argument(
        "--ref-audio",
        help="Reference audio clip to clone (5-15s of clean speech works best).",
    )
    p.add_argument("--ref-text", help="Exact transcript of --ref-audio.")
    p.add_argument("--ref-text-file", help="Read the reference transcript from a file.")
    p.add_argument(
        "--stitch",
        default="generated_only",
        choices=STITCH_MODES,
        help="Join the reference clip onto the output (clone/direction only).",
    )

    p.add_argument(
        "-o",
        "--out",
        help="Output WAV path; {seed} is replaced with the seed used "
        "(default: voicegen_<timestamp>_seed<seed>.wav).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="-1 (or 0) picks a random seed (printed so you can reuse it).",
    )
    p.add_argument(
        "--cfg",
        type=float,
        default=4.0,
        help="CFG scale for design/direction; higher follows the description more strictly. "
        "Clone mode always uses 1.0.",
    )
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=2048)

    p.add_argument(
        "--server",
        default=os.environ.get("VOICEGEN_SERVER"),
        help="URL of a breeze2 server to send the job to instead of running locally "
        "(env: VOICEGEN_SERVER).",
    )

    local = p.add_argument_group("local model options (ignored with --server)")
    local.add_argument("--checkpoint", default="int8-hybrid", choices=CHECKPOINT_NAMES)
    local.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    local.add_argument(
        "--attention",
        default="auto",
        choices=["auto", "sdpa", "eager", "flash_attention", "sageattention"],
    )
    local.add_argument(
        "--model-dir",
        default=None,
        help="Where model files live / get downloaded to "
        "(default: $BREEZE2_MODEL_DIR or ~/.cache/breezetts2).",
    )
    local.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading missing model files.",
    )

    args = p.parse_args(argv)

    if args.words:
        args.text = template.format(*args.words)
    args.text = (_read_text_arg(args.text, args.text_file, "text", p) or "").strip()
    args.description = (
        _read_text_arg(args.description, args.description_file, "description", p) or ""
    ).strip() or None
    args.ref_text = (
        _read_text_arg(args.ref_text, args.ref_text_file, "ref-text", p) or ""
    ).strip() or None

    if not args.text:
        p.error("text is empty")
    if args.ref_audio and not args.ref_text:
        p.error("--ref-audio needs --ref-text (the exact transcript of the clip)")
    if args.ref_text and not args.ref_audio:
        p.error("--ref-text given without --ref-audio")
    if not args.ref_audio and not args.description:
        p.error(
            "give --description (Voice Design) and/or --ref-audio + --ref-text (Voice Clone)"
        )
    if args.ref_audio and not os.path.isfile(args.ref_audio):
        p.error(f"reference audio not found: {args.ref_audio}")

    return args


def _job_fields(args) -> dict:
    fields = {
        "text": args.text,
        "description": args.description,
        "ref_text": args.ref_text,
        "seed": args.seed,
        "cfg": args.cfg,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "stitch": args.stitch,
    }
    return {k: v for k, v in fields.items() if v is not None}


def _multipart(fields: dict, file_field: str, file_path: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    with open(file_path, "rb") as f:
        data = f.read()
    filename = os.path.basename(file_path)
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n".encode()
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def generate_remote(args) -> tuple[bytes, int, float]:
    url = args.server.rstrip("/") + "/generate"
    fields = _job_fields(args)
    if args.ref_audio:
        body, ctype = _multipart(fields, "ref_audio", args.ref_audio)
    else:
        body, ctype = json.dumps(fields).encode(), "application/json"

    _log(f"[voicegen] POST {url}")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": ctype}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            wav = resp.read()
            seed = int(resp.headers["X-Seed"])
            duration = float(resp.headers["X-Duration"])
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except ValueError:
            pass
        sys.exit(f"[voicegen] server error {e.code}: {detail}")
    except urllib.error.URLError as e:
        sys.exit(f"[voicegen] cannot reach server {args.server}: {e.reason}")
    return wav, seed, duration


def generate_local(args) -> tuple[bytes, int, float]:
    from breeze2 import (
        SAMPLE_RATE,
        load_audio,
        load_bundle,
        stitch_audio,
        synthesize,
        wav_bytes,
    )

    ref_np = load_audio(args.ref_audio) if args.ref_audio else None
    bundle = load_bundle(
        args.checkpoint,
        dtype=args.dtype,
        attention=args.attention,
        download_if_missing=not args.no_download,
        model_dir=args.model_dir,
    )
    try:
        wav, seed, _mode = synthesize(
            bundle,
            text=args.text,
            description=args.description,
            ref_audio=ref_np,
            ref_text=args.ref_text,
            seed=args.seed,
            cfg_scale=args.cfg,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
        )
    except ValueError as e:
        sys.exit(f"[voicegen] {e}")
    if ref_np is not None:
        wav = stitch_audio(ref_np, wav, args.stitch)
    return wav_bytes(wav), seed, len(wav) / SAMPLE_RATE


def main(argv=None):
    args = parse_args(argv)
    started = time.strftime("%Y%m%d_%H%M%S")

    if args.server:
        wav, seed, duration = generate_remote(args)
    else:
        wav, seed, duration = generate_local(args)

    # The seed is only known after generation (random unless --seed is given).
    out_template = args.out or f"voicegen_{started}_seed{{seed}}.wav"
    out_path = out_template.replace("{seed}", str(seed))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(wav)

    _log(f"[voicegen] Saved {duration:.2f}s -> {out_path}")
    print(f"seed={seed} duration={duration:.2f} file={out_path}", flush=True)


if __name__ == "__main__":
    main()
