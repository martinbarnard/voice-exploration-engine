#!/usr/bin/env python3
"""
Import steer_sweep.py results into an explorer map.

Axis 0 points land at (x, 0), axis 1 at (0, x), the origin at (0, 0). Only one
variant and temperature are imported (they must match the map's settings for the
points to belong on it). Points already on the map are skipped, so several sweeps
can be merged into one map with --into.

  tools/import_sweep.py sweeps/run/results.json --name "Thatcher: accent and age"
  tools/import_sweep.py sweeps/run2/results.json --into <map-id>
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from breeze2.maps import DEFAULT_DATA_DIR, MapStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--name", help="create a new map with this name")
    ap.add_argument("--into", help="add to this existing map id")
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--range", type=float, default=2.5)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    if bool(args.name) == bool(args.into):
        ap.error("give exactly one of --name or --into")

    r = json.load(open(args.results, encoding="utf-8"))
    sweep_dir = os.path.dirname(os.path.abspath(args.results))
    rows = [row for row in r["axes"]
            if row.get("variant", "raw") == args.variant and row["temp"] == args.temp]
    if not rows:
        sys.exit(f"no axis rows for variant={args.variant} temp={args.temp} in {args.results}")
    store = MapStore(args.data_dir)

    if args.name:
        axes = {row["axis"]: {"a": row["a"], "b": row["b"]} for row in rows}
        m = store.create(name=args.name, description=r["description"], seed=r["seed"],
                         axes=[axes[0], axes[1]], probe=r["probe"], temperature=args.temp,
                         cfg=r["cfg"], mode="norm" if "norm" in args.variant else "raw", range_=args.range)
    else:
        m = store.get(args.into)
        if (m["origin"]["seed"], m["origin"]["description"], m["probe"]) != (r["seed"], r["description"], r["probe"]):
            sys.exit("sweep origin/probe differs from the map's; its points don't belong on this map")

    have = {(p["x"], p["y"]) for p in m["renders"]}
    added = 0
    for row in rows:
        for pt in row["points"]:
            x, y = (pt["x"], 0.0) if row["axis"] == 0 else (0.0, pt["x"])
            x, y = x + 0.0, y + 0.0
            if (x, y) in have or abs(x) > m["range"] or abs(y) > m["range"]:
                continue
            with open(os.path.join(sweep_dir, pt["file"]), "rb") as f:
                data = f.read()
            store.add_render(m["id"], x=x, y=y, take=0, seed=r["seed"], wav_bytes=data,
                             duration=pt["dur"], source="sweep")
            have.add((x, y))
            added += 1
    print(f"{m['id']}: imported {added} points")


if __name__ == "__main__":
    main()
