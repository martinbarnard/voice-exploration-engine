#!/usr/bin/env python3
"""
Steering sweep: does moving a description in embedding space move the voice smoothly?

For each axis ("phrase A|phrase B") and temperature, renders the probe text at
x = -1.5 .. +1.5 phrase-gaps from the origin (description + seed), and measures
  - speaker similarity to the origin (WavLM x-vector cosine; ~0.86+ = same speaker)
  - the first audio frame whose tokens differ from the origin render
    (a flat stretch keeps the origin's tokens for longer; a jump diverges at once)
Controls: x=0 bit-exactness, other seeds at x=0 ("a different take" baseline), and
rewording the description in plain text instead of steering.

Writes WAVs, results.json and a listenable report.html into --out.
"""

import argparse
import html
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import breeze2  # noqa: E402
from breeze2 import steering  # noqa: E402
from breeze2.vendor import runtime  # noqa: E402

DEFAULT_AXES = [
    "a posh Southern English accent, Received Pronunciation|a broad Northern Yorkshire accent from Leeds",
    "a young woman in her twenties|an old woman in her eighties",
]


# ── measurement ──────────────────────────────────────────────────────────────
class SpeakerSim:
    """WavLM speaker-verification embeddings; cosine similarity between clips."""

    def __init__(self, device):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        name = "microsoft/wavlm-base-plus-sv"
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.model = WavLMForXVector.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def embed(self, wav24k: np.ndarray) -> torch.Tensor:
        import torchaudio.functional as AF
        wav16 = AF.resample(torch.from_numpy(wav24k).float(), 24000, 16000).numpy()
        inputs = self.fe(wav16, sampling_rate=16000, return_tensors="pt").to(self.device)
        return torch.nn.functional.normalize(self.model(**inputs).embeddings, dim=-1)[0]

    @staticmethod
    def sim(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a * b).sum())


_captured = {}
_orig_decode = runtime.decode_codes


def _capturing_decode(codec, codes):
    _captured["codes"] = codes.detach().cpu()
    return _orig_decode(codec, codes)


runtime.decode_codes = _capturing_decode  # run_inference imports it at call time


def first_divergence(codes: torch.Tensor, ref: torch.Tensor) -> int | None:
    """Index of the first frame that differs from ref; None if identical."""
    n = min(len(codes), len(ref))
    diff = (codes[:n] != ref[:n]).any(dim=-1).nonzero()
    if len(diff):
        return int(diff[0])
    return None if len(codes) == len(ref) else n


# ── rendering ────────────────────────────────────────────────────────────────
def render(bundle, description, seed, temperature, probe, cfg, offset=None, preserve_norm=False):
    with steering.steer(bundle, offset, preserve_norm=preserve_norm):
        wav, _seed, _mode = breeze2.synthesize(
            bundle, probe, description=description, seed=seed,
            cfg_scale=cfg, temperature=temperature, max_new_tokens=400,
        )
    return wav, _captured["codes"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--description-file", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probe", default="Hello love, how are you today?")
    ap.add_argument("--axis", action="append", help='"phrase A|phrase B" (repeatable)')
    ap.add_argument("--steps", default="-1.5,-1,-0.5,0,0.5,1,1.5")
    ap.add_argument("--temps", default="0.8,0.4")
    ap.add_argument("--control-seeds", type=int, default=6)
    ap.add_argument("--reword", default="{desc} With a broad Northern Yorkshire accent from Leeds.",
                    help="plain-text rewrite control; {desc} = original description")
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--variants", default="raw",
                    help="comma list of raw, lock (gender component removed), norm (length-preserving), lock+norm")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    axes = [a.split("|", 1) for a in (args.axis or DEFAULT_AXES)]
    steps = [float(s) for s in args.steps.split(",")]
    temps = [float(t) for t in args.temps.split(",")]
    variants = args.variants.split(",")
    description = open(args.description_file, encoding="utf-8").read().strip()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    bundle = breeze2.load_bundle("int8-hybrid", device="cuda")
    spk = SpeakerSim(bundle["device"])
    rng = np.random.default_rng(12345)
    control_seeds = [int(s) for s in rng.integers(1, 2**31 - 1, size=args.control_seeds)]
    results = {"description": description, "seed": args.seed, "probe": args.probe, "cfg": args.cfg,
               "axes": [], "controls": [], "steps": steps, "temps": temps, "variants": variants}

    def save(name, wav):
        path = os.path.join(args.out, name)
        breeze2.save_wav(wav, path)
        return name

    for temp in temps:
        origin_wav, origin_codes = render(bundle, description, args.seed, temp, args.probe, args.cfg)
        origin_emb = spk.embed(origin_wav)
        frame_s = len(origin_wav) / 24000 / max(1, len(origin_codes))

        # x=0 through the steering path must reproduce the origin exactly.
        zero_wav, _ = render(bundle, description, args.seed, temp, args.probe, args.cfg,
                             offset=torch.zeros(bundle["model"].config.hidden_size))
        exact = bool(np.array_equal(zero_wav, origin_wav))
        print(f"[sweep] temp={temp} origin {len(origin_wav)/24000:.2f}s, x=0 bit-identical: {exact}", flush=True)
        results.setdefault("x0_exact", {})[str(temp)] = exact
        save(f"origin_t{temp}.wav", origin_wav)

        gender = steering.gender_direction(bundle, args.probe)
        base = steering.instruction_mean(bundle, description, args.probe)
        for ai, (pa, pb), variant in ((ai, ab, v) for ai, ab in enumerate(axes) for v in variants):
            d = steering.direction(bundle, pa, pb, args.probe)
            if "lock" in variant:
                d = steering.lock_out(d, gender)
            preserve = "norm" in variant
            row = {"axis": ai, "a": pa, "b": pb, "temp": temp, "variant": variant,
                   "dir_norm_vs_desc": float(d.norm() / base.norm()), "points": []}
            for x in steps:
                if x == 0:
                    wav, codes = origin_wav, origin_codes
                else:
                    wav, codes = render(bundle, description, args.seed, temp, args.probe, args.cfg,
                                        offset=x * d, preserve_norm=preserve)
                div = first_divergence(codes, origin_codes)
                pt = {
                    "x": x,
                    "file": save(f"axis{ai}_{variant}_t{temp}_x{x:+.1f}.wav", wav),
                    "sim": spk.sim(spk.embed(wav), origin_emb),
                    "diverge_s": None if div is None else round(div * frame_s, 2),
                    "dur": round(len(wav) / 24000, 2),
                }
                row["points"].append(pt)
                print(f"[sweep]   axis{ai} {variant:9s} t={temp} x={x:+.1f}  sim={pt['sim']:.3f}  "
                      f"diverges@{pt['diverge_s']}s  dur={pt['dur']}s", flush=True)
            results["axes"].append(row)

        for s in control_seeds:
            wav, _ = render(bundle, description, s, temp, args.probe, args.cfg)
            results["controls"].append({"kind": "other seed", "seed": s, "temp": temp,
                                        "file": save(f"ctrl_seed{s}_t{temp}.wav", wav),
                                        "sim": spk.sim(spk.embed(wav), origin_emb)})
        reworded = args.reword.format(desc=description)
        wav, codes = render(bundle, reworded, args.seed, temp, args.probe, args.cfg)
        div = first_divergence(codes, origin_codes)
        results["controls"].append({"kind": "reworded description", "seed": args.seed, "temp": temp,
                                    "text": reworded, "file": save(f"ctrl_reword_t{temp}.wav", wav),
                                    "sim": spk.sim(spk.embed(wav), origin_emb),
                                    "diverge_s": None if div is None else round(div * frame_s, 2)})
        other = [c["sim"] for c in results["controls"] if c["temp"] == temp and c["kind"] == "other seed"]
        if other:
            print(f"[sweep] temp={temp} other-seed sim: mean {np.mean(other):.3f}, "
                  f"range {min(other):.3f}..{max(other):.3f}", flush=True)

    results["elapsed_s"] = round(time.time() - t0)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    write_report(results, os.path.join(args.out, "report.html"))
    print(f"[sweep] done in {results['elapsed_s']}s -> {args.out}/report.html", flush=True)


# ── report ───────────────────────────────────────────────────────────────────
def _cell_colour(sim: float) -> str:
    # 1.0 → green, 0.86 (same-speaker threshold) → amber, ≤0.6 → red
    t = max(0.0, min(1.0, (sim - 0.6) / 0.4))
    hue = 0 + 120 * t
    return f"hsl({hue:.0f} 55% 88%)"


def write_report(r: dict, path: str) -> None:
    e = html.escape
    out = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Steering sweep</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px;max-width:1200px;color:#222;background:#fafafa}}
table{{border-collapse:collapse;margin:8px 0 24px}} td,th{{border:1px solid #ddd;padding:6px;text-align:center;vertical-align:top}}
th{{background:#eee}} audio{{width:150px;height:30px}} .m{{font-size:12px;color:#444}} code{{background:#eee;padding:1px 4px}}
</style></head><body>
<h1>Steering sweep</h1>
<p><b>Origin:</b> {e(r['description'])} — seed <code>{r['seed']}</code>, cfg {r['cfg']}<br>
<b>Probe text:</b> “{e(r['probe'])}”<br>
<b>x</b> = how many “phrase gaps” the description was pushed towards phrase B.
<b>sim</b> = speaker similarity to the origin (1 = same clip, ≳0.86 same speaker).
<b>diverges</b> = first moment the audio tokens differ from the origin (— = identical).</p>
<p>x=0 through the steering hook bit-identical to unsteered: {e(json.dumps(r.get('x0_exact')))}</p>"""]
    for row in r["axes"]:
        out.append(f"<h2>Axis {row['axis']} [{e(row.get('variant', 'raw'))}]: “{e(row['a'])}” ← → “{e(row['b'])}” (temp {row['temp']})</h2>"
                   f"<p class=m>|direction| = {row['dir_norm_vs_desc']:.2f} × |description vector|</p><table><tr>")
        out += [f"<th>x = {p['x']:+.1f}</th>" for p in row["points"]]
        out.append("</tr><tr>")
        for p in row["points"]:
            div = "—" if p["diverge_s"] is None else f"{p['diverge_s']}s"
            out.append(f"<td style='background:{_cell_colour(p['sim'])}'><audio controls preload=none "
                       f"src='{e(p['file'])}'></audio><div class=m>sim {p['sim']:.3f}<br>diverges {div}"
                       f"<br>{p['dur']}s</div></td>")
        out.append("</tr></table>")
    out.append("<h2>Controls</h2><table><tr><th>kind</th><th>temp</th><th>seed / text</th><th>listen</th><th>sim</th></tr>")
    for c in r["controls"]:
        label = e(c.get("text", str(c["seed"])))
        out.append(f"<tr><td>{e(c['kind'])}</td><td>{c['temp']}</td><td style='text-align:left'>{label}</td>"
                   f"<td><audio controls preload=none src='{e(c['file'])}'></audio></td>"
                   f"<td style='background:{_cell_colour(c['sim'])}'>{c['sim']:.3f}</td></tr>")
    out.append("</table>")
    out += [f"<p>Origin renders: " + " ".join(
        f"t={t}: <audio controls preload=none src='origin_t{t}.wav'></audio>" for t in r["temps"]) + "</p>"]
    out.append(f"<p class=m>Rendered in {r.get('elapsed_s', '?')}s.</p></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    main()
