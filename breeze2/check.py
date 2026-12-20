"""
breeze2 — check.py
Optional transcript check: listen to a finished WAV with a small speech recogniser and say how
closely the words match the text that was asked for.

It is a flag for whoever reads the result (a model can't hear the audio), never a gate: the audio
is saved whatever the score. Needs the optional `faster-whisper` package; without it the check
reports itself unavailable. Runs on the CPU so it never competes with the TTS model for VRAM.

  BREEZE2_ASR_MODEL   faster-whisper model name (default "base.en" — English only)
"""

import difflib
import os
import re
import threading
import time

_lock = threading.Lock()
_model = None
_load_failed: tuple[float, str] | None = None  # (when, why): don't retry a failed load on every job

# Inline events such as (laugh) or [笑] are performed, not spoken: leave them out of the comparison.
_EVENT = re.compile(r"\([a-z_ ]{1,20}\)|\[[^\]]{1,12}\]", re.IGNORECASE)


def words(text: str) -> list[str]:
    text = _EVENT.sub(" ", text.lower()).replace("’", "'")
    return re.findall(r"[a-z0-9']+", text.replace("-", " "))


def match(expected: str, heard: str) -> float:
    """Share of words in common, in order (1.0 = same words)."""
    a, b = words(expected), words(heard)
    if not a and not b:
        return 1.0
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 3)


def _load():
    global _model, _load_failed
    if _model is None and _load_failed and time.monotonic() - _load_failed[0] < 600:
        raise RuntimeError(_load_failed[1])
    if _model is None:
        from faster_whisper import WhisperModel  # optional dependency
        root = os.path.join(os.environ.get("BREEZE2_MODEL_DIR")
                            or os.path.join(os.path.expanduser("~"), ".cache", "breezetts2"), "asr")
        _model = WhisperModel(os.environ.get("BREEZE2_ASR_MODEL", "base.en"), device="cpu",
                              compute_type="int8", download_root=root)
    return _model


def transcript_check(wav_path: str, expected: str) -> dict:
    """{"available", "heard", "match", "note"} — never raises."""
    global _load_failed
    if not words(expected):
        return {"available": False, "note": "transcript check only covers English text"}
    try:
        with _lock:
            model = _load()
            # Decode here (soundfile) and hand over 16 kHz samples, so nothing depends on PyAV.
            from .audio import load_audio, resample_if_needed, SAMPLE_RATE
            samples = resample_if_needed(load_audio(wav_path), SAMPLE_RATE, 16000)
            segments, _info = model.transcribe(samples, beam_size=5, condition_on_previous_text=False)
            heard = " ".join(s.text.strip() for s in segments).strip()
    except ImportError:
        return {"available": False, "note": "transcript check needs the faster-whisper package"}
    except Exception as e:
        note = f"transcript check failed: {type(e).__name__}: {e}"[:300]
        if _model is None and not _load_failed or (_model is None and time.monotonic() - _load_failed[0] >= 600):
            _load_failed = (time.monotonic(), note)  # the recogniser would not load (e.g. no download)
        return {"available": False, "note": note}
    score = match(expected, heard)
    note = ("words match" if score >= 0.9 else "some words differ" if score >= 0.7
            else "many words differ or are missing")
    return {"available": True, "heard": heard, "match": score,
            "note": f"{note} (a recogniser's guess, English only; accents and names lower the score)"}
