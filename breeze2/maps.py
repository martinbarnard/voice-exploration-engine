"""
breeze2 — maps.py
Storage for explorer maps: one JSON file per map plus its rendered WAVs.

  <data_dir>/maps/<map_id>.json
  <data_dir>/maps/<map_id>/<render_id>.wav
  <data_dir>/baked/<map_id>_<render_id>.wav + .txt   (clone references)

A map is an origin voice (description + seed), two steering axes (phrase pairs),
the probe text every point speaks, and the renders made so far with their tags.
"""

import json
import os
import re
import shutil
import threading
import time
import uuid

DEFAULT_DATA_DIR = os.environ.get(
    "BREEZE2_DATA_DIR", os.path.join(os.path.expanduser("~"), ".local", "share", "breeze2")
)

TAGS = [
    {"id": "keeper", "icon": "⭐", "label": "Keeper — worth baking"},
    {"id": "on_axis", "icon": "🎯", "label": "Moved the way the axes say"},
    {"id": "off_axis", "icon": "🌀", "label": "Changed, but not along the axes"},
    {"id": "gender_flip", "icon": "⚥", "label": "Gender flip"},
    {"id": "different_person", "icon": "👥", "label": "Different person"},
    {"id": "glitch", "icon": "🤖", "label": "Glitch / artefacts"},
    {"id": "wrong_words", "icon": "🗣", "label": "Wrong / missing words"},
]
TAG_IDS = {t["id"] for t in TAGS}


def take_seed(origin_seed: int, take: int) -> int:
    """Take 0 uses the origin seed; later takes get distinct, reproducible seeds."""
    if take == 0:
        return origin_seed
    return (origin_seed + 1_000_003 * take) % (2**31 - 1) + 1


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "map"


class MapStore:
    def __init__(self, data_dir: str = DEFAULT_DATA_DIR):
        self.root = os.path.join(data_dir, "maps")
        # Where the data dir lives as the user sees it (differs inside a container).
        self.display_root = os.environ.get("BREEZE2_HOST_DATA_DIR") or os.path.abspath(data_dir)
        self.baked_dir = os.path.join(data_dir, "baked")
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()

    # ── files ────────────────────────────────────────────────────────────────
    def _json_path(self, map_id: str) -> str:
        if not re.fullmatch(r"[a-z0-9-]+", map_id):
            raise KeyError(map_id)
        return os.path.join(self.root, f"{map_id}.json")

    def audio_path(self, map_id: str, render_id: str) -> str:
        if not re.fullmatch(r"[a-z0-9]+", render_id):
            raise KeyError(render_id)
        return os.path.join(self.root, map_id, f"{render_id}.wav")

    def _write(self, m: dict) -> None:
        path = self._json_path(m["id"])
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)

    # ── maps ─────────────────────────────────────────────────────────────────
    def list_maps(self) -> list[dict]:
        out = []
        for name in sorted(os.listdir(self.root)):
            if name.endswith(".json"):
                with open(os.path.join(self.root, name), encoding="utf-8") as f:
                    m = json.load(f)
                out.append({"id": m["id"], "name": m["name"], "renders": len(m["renders"]),
                            "created": m["created"]})
        return out

    def get(self, map_id: str) -> dict:
        path = self._json_path(map_id)
        if not os.path.isfile(path):
            raise KeyError(map_id)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def create(self, *, name: str, description: str, seed: int, axes: list[dict], probe: str,
               temperature: float = 0.8, cfg: float = 4.0, mode: str = "raw", range_: float = 2.5) -> dict:
        m = {
            "id": f"{_slug(name)}-{uuid.uuid4().hex[:6]}",
            "name": name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "origin": {"description": description, "seed": int(seed)},
            "axes": [{"a": a["a"], "b": a["b"]} for a in axes],
            "probe": probe,
            "temperature": float(temperature),
            "cfg": float(cfg),
            "mode": mode,
            "range": float(range_),
            "renders": [],
        }
        os.makedirs(os.path.join(self.root, m["id"]), exist_ok=True)
        with self._lock:
            self._write(m)
        return m

    # ── renders ──────────────────────────────────────────────────────────────
    def next_take(self, m: dict, x: float, y: float) -> int:
        takes = [r["take"] for r in m["renders"] if r["x"] == x and r["y"] == y]
        return max(takes) + 1 if takes else 0

    def add_render(self, map_id: str, *, x: float, y: float, take: int, seed: int, wav_bytes: bytes,
                   duration: float, source: str = "explorer", tags=None, reviewed=False, note="") -> dict:
        rid = uuid.uuid4().hex[:10]
        with open(self.audio_path(map_id, rid), "wb") as f:
            f.write(wav_bytes)
        rec = {"id": rid, "x": x, "y": y, "take": take, "seed": seed, "duration": round(duration, 2),
               "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source,
               "tags": sorted(set(tags or []) & TAG_IDS), "reviewed": bool(reviewed or tags), "note": note}
        with self._lock:
            m = self.get(map_id)
            m["renders"].append(rec)
            self._write(m)
        return rec

    def update_render(self, map_id: str, render_id: str, *, tags=None, note=None, reviewed=None) -> dict:
        with self._lock:
            m = self.get(map_id)
            rec = next((r for r in m["renders"] if r["id"] == render_id), None)
            if rec is None:
                raise KeyError(render_id)
            if tags is not None:
                rec["tags"] = sorted(set(tags) & TAG_IDS)
                if rec["tags"]:
                    rec["reviewed"] = True
            if note is not None:
                rec["note"] = str(note)[:500]
            if reviewed is not None:
                rec["reviewed"] = bool(reviewed) or bool(rec["tags"])
            self._write(m)
            return rec

    def bake(self, map_id: str, render_id: str) -> dict:
        """Copy a take + its transcript out as a Voice Clone reference."""
        m = self.get(map_id)
        rec = next((r for r in m["renders"] if r["id"] == render_id), None)
        if rec is None:
            raise KeyError(render_id)
        os.makedirs(self.baked_dir, exist_ok=True)
        stem = f"{m['id']}_x{rec['x']:+.2f}_y{rec['y']:+.2f}_seed{rec['seed']}"
        wav = os.path.join(self.baked_dir, stem + ".wav")
        txt = os.path.join(self.baked_dir, stem + ".txt")
        shutil.copyfile(self.audio_path(map_id, render_id), wav)
        with open(txt, "w", encoding="utf-8") as f:
            f.write(m["probe"])
        folder = os.path.join(self.display_root, "baked")
        return {"wav": os.path.join(folder, stem + ".wav"), "txt": os.path.join(folder, stem + ".txt"),
                "folder": folder, "stem": stem}
