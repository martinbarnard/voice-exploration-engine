"""
breeze2 — maps.py
Storage for explorer maps: one JSON file per map plus its rendered WAVs.

  <data_dir>/maps/<map_id>.json
  <data_dir>/maps/<map_id>/<render_id>.wav
  <data_dir>/baked/<map_id>_<render_id>.wav + .txt   (clone references)
  <data_dir>/clones/<clone_id>.wav + .json           (new lines spoken by a cloned take)
  <data_dir>/generated/<id>.wav + .json              (speech from a description, no map)

A map is an origin voice (description + seed), two steering axes (phrase pairs),
the probe text every point speaks, and the renders made so far with their tags.
"""

import hashlib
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


_SAVED_KEYS = {"id", "text", "seed", "duration", "created", "filename"}


def take_seed(origin_seed: int, take: int) -> int:
    """Take 0 uses the origin seed; later takes get distinct, reproducible seeds."""
    if take == 0:
        return origin_seed
    return (origin_seed + 1_000_003 * take) % (2**31 - 1) + 1


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "map"


class MapStore:
    def __init__(self, data_dir: str | None = None):
        data_dir = data_dir or os.environ.get("BREEZE2_DATA_DIR") or DEFAULT_DATA_DIR
        self.root = os.path.join(data_dir, "maps")
        # Where the data dir lives as the user sees it (differs inside a container).
        self.display_root = os.environ.get("BREEZE2_HOST_DATA_DIR") or os.path.abspath(data_dir)
        self.baked_dir = os.path.join(data_dir, "baked")
        self.clones_dir = os.path.join(data_dir, "clones")
        self.generated_dir = os.path.join(data_dir, "generated")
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
        shutil.copyfile(self.audio_path(map_id, render_id), wav + ".tmp")
        os.replace(wav + ".tmp", wav)  # whole or not at all: a voice card hashes this file
        with open(txt, "w", encoding="utf-8") as f:
            f.write(m["probe"])
        folder = os.path.join(self.display_root, "baked")
        return {"wav": os.path.join(folder, stem + ".wav"), "txt": os.path.join(folder, stem + ".txt"),
                "folder": folder, "stem": stem}

    _BAKED = re.compile(r"(?P<map_id>[a-z0-9-]+)_x(?P<x>[+-]\d+\.\d+)_y(?P<y>[+-]\d+\.\d+)_seed(?P<seed>\d+)")

    def baked_path(self, stem: str) -> str:
        if not self._BAKED.fullmatch(stem):
            raise KeyError(stem)
        return os.path.join(self.baked_dir, stem + ".wav")

    def _baked(self, stem: str, maps: dict) -> dict | None:
        """One baked voice, tied back to its take if that still exists; None if it is not a usable reference."""
        m = self._BAKED.fullmatch(stem)
        wav = os.path.join(self.baked_dir, stem + ".wav")
        if not m or not os.path.isfile(wav):
            return None
        try:
            with open(os.path.join(self.baked_dir, stem + ".txt"), encoding="utf-8") as f:
                transcript = f.read().strip()
            mtime = os.path.getmtime(wav)
        except OSError:
            return None  # a reference needs its transcript
        folder = os.path.join(self.display_root, "baked")
        rec = {"stem": stem, "map_id": m["map_id"], "x": float(m["x"]), "y": float(m["y"]), "seed": int(m["seed"]),
               "transcript": transcript, "wav": os.path.join(folder, stem + ".wav"),
               "txt": os.path.join(folder, stem + ".txt"),
               "baked": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(mtime))}
        if m["map_id"] not in maps:
            try:
                maps[m["map_id"]] = self.get(m["map_id"])
            except (KeyError, OSError, ValueError):
                maps[m["map_id"]] = None
        src = maps[m["map_id"]]
        try:  # a half-written or hand-edited map counts as a missing one
            found = {"map_name": src["name"], "description": src["origin"]["description"]}
            take = next((r for r in src["renders"]
                         if r["seed"] == rec["seed"] and r["x"] == rec["x"] and r["y"] == rec["y"]), None)
            if take:
                found.update(render_id=take["id"], tags=take["tags"], note=take.get("note", ""))
            rec.update(found)
        except (KeyError, TypeError):
            pass
        return rec

    def list_baked(self) -> list[dict]:
        """Baked voices (reference WAV + transcript), newest first, each tied back to its take if it still exists."""
        if not os.path.isdir(self.baked_dir):
            return []
        maps: dict = {}
        out = [self._baked(name[:-4], maps) for name in os.listdir(self.baked_dir) if name.endswith(".wav")]
        return sorted((r for r in out if r), key=lambda r: r["baked"], reverse=True)

    def _card(self, rec: dict, base_url: str) -> dict:
        """A baked voice as a voice-card/1: what another service needs to use the voice, in one object.

        sha256 is of the WAV as it is now: baking the same take again keeps the stem, so the hash is
        how a consumer that caches per voice learns the clip changed.
        """
        from urllib.parse import quote

        import soundfile as sf

        with open(os.path.join(self.baked_dir, rec["stem"] + ".wav"), "rb") as f:
            data = f.read()
        audio = {"url": f"{base_url.rstrip('/')}/api/baked/{quote(rec['stem'])}.wav", "path": rec["wav"],
                 "sha256": hashlib.sha256(data).hexdigest(), "seconds": None, "sample_rate": None}
        try:
            info = sf.info(os.path.join(self.baked_dir, rec["stem"] + ".wav"))
            audio.update(seconds=round(info.frames / info.samplerate, 2), sample_rate=info.samplerate)
        except Exception:  # noqa: BLE001 - an unreadable WAV still has a card; the consumer decides
            pass
        return {"format": "voice-card/1", "id": rec["stem"], "name": rec.get("map_name"),
                "description": rec.get("description"), "transcript": rec["transcript"], "audio": audio,
                "kind": "speech",
                "source": {"engine": "breeze2", "map_id": rec["map_id"], "render_id": rec.get("render_id"),
                           "x": rec["x"], "y": rec["y"], "seed": rec["seed"]},
                "tags": rec.get("tags", []), "note": rec.get("note", ""), "created": rec["baked"]}

    def baked_card(self, stem: str, base_url: str) -> dict:
        rec = self._baked(stem, {})
        if rec is None:
            raise KeyError(stem)
        try:
            return self._card(rec, base_url)
        except OSError:  # removed while we were reading it
            raise KeyError(stem) from None

    def baked_cards(self, base_url: str) -> list[dict]:
        out = []
        for rec in self.list_baked():
            try:
                out.append(self._card(rec, base_url))
            except OSError:
                pass
        return out

    # ── saved speech: clones of a take, and speech from a description ───────
    _SAVED = {"clone": "clones_dir", "speech": "generated_dir"}

    def saved_path(self, kind: str, item_id: str, ext: str = "wav") -> str:
        if kind not in self._SAVED or not re.fullmatch(r"[a-z0-9-]+", item_id):
            raise KeyError(item_id)
        return os.path.join(getattr(self, self._SAVED[kind]), f"{item_id}.{ext}")

    def saved_display_path(self, kind: str, item_id: str) -> str:
        """The WAV's path as the user sees it (outside any container)."""
        return os.path.join(self.display_root, os.path.basename(getattr(self, self._SAVED[kind])), f"{item_id}.wav")

    def _save(self, kind: str, rec: dict, wav_bytes: bytes) -> dict:
        os.makedirs(getattr(self, self._SAVED[kind]), exist_ok=True)
        rec = {**rec, "kind": kind, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "path": self.saved_display_path(kind, rec["id"])}
        with open(self.saved_path(kind, rec["id"]), "wb") as f:
            f.write(wav_bytes)
        self._write_saved(rec)
        return rec

    def _write_saved(self, rec: dict) -> None:
        path = self.saved_path(rec["kind"], rec["id"], "json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
        os.replace(path + ".tmp", path)  # the sidecar lands last: listed means complete

    def add_clone(self, m: dict, rec: dict, *, text: str, seed: int, wav_bytes: bytes, duration: float) -> dict:
        """Save a line spoken by a cloned take, with a sidecar saying what it is."""
        return self._save("clone", {
            "id": f"{m['id']}-{uuid.uuid4().hex[:8]}", "map_id": m["id"], "map_name": m["name"],
            "render_id": rec["id"], "x": rec["x"], "y": rec["y"], "take_seed": rec["seed"], "text": text,
            "seed": seed, "duration": round(duration, 2),
            "filename": f"{m['id']}_seed{rec['seed']}_clone_seed{seed}.wav"}, wav_bytes)

    def add_speech(self, *, text: str, description: str, seed: int, wav_bytes: bytes, duration: float) -> dict:
        """Save speech made from a description alone."""
        stem = re.sub(r"[^a-z0-9]+", "-", description.lower()).strip("-")[:24].strip("-") or "speech"
        sid = f"{stem}-{uuid.uuid4().hex[:8]}"
        return self._save("speech", {
            "id": sid, "description": description, "text": text, "seed": seed,
            "duration": round(duration, 2), "filename": f"{sid}_seed{seed}.wav"}, wav_bytes)

    def set_check(self, rec: dict, check: dict) -> dict:
        """Attach a transcript check to a saved item."""
        rec = {**rec, "check": check}
        self._write_saved(rec)
        return rec

    def list_saved(self, limit: int = 100) -> list[dict]:
        """Saved clones and speech, newest first."""
        out = []
        for kind, attr in self._SAVED.items():
            folder = getattr(self, attr)
            if not os.path.isdir(folder):
                continue
            for name in os.listdir(folder):
                if not name.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(folder, name), encoding="utf-8") as f:
                        c = json.load(f)
                except (OSError, ValueError):
                    continue
                if isinstance(c, dict) and _SAVED_KEYS <= c.keys():  # skip files this app didn't write
                    out.append({"kind": kind, **c})
        out.sort(key=lambda c: c.get("created", ""), reverse=True)
        return out[:limit]
