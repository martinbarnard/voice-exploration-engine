"""
breeze2 — audio.py
Audio I/O helpers. Format throughout: 24 kHz mono float32 numpy array.
"""

import io

import numpy as np
import torch

SAMPLE_RATE = 24000


def _to_mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]


def resample_if_needed(audio_np: np.ndarray, src_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    if src_sr == target_sr:
        return audio_np
    import torchaudio
    waveform = torch.from_numpy(audio_np).float().unsqueeze(0)
    resampler = torchaudio.transforms.Resample(orig_freq=src_sr, new_freq=target_sr)
    return resampler(waveform).squeeze(0).numpy()


def load_audio(source) -> np.ndarray:
    """Load a path or file-like object (anything soundfile reads) as mono 24 kHz float32."""
    import soundfile as sf
    audio, sr = sf.read(source, dtype="float32", always_2d=True)
    return resample_if_needed(_to_mono(audio), sr, SAMPLE_RATE)


def save_wav(audio_np: np.ndarray, path: str, sample_rate: int = SAMPLE_RATE) -> None:
    import soundfile as sf
    sf.write(path, audio_np, sample_rate, subtype="PCM_16")


def wav_bytes(audio_np: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, audio_np, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def stitch_audio(ref_np: np.ndarray, gen_np: np.ndarray, mode: str) -> np.ndarray:
    """mode: "generated_only" | "ref_then_generated" | "generated_then_ref" """
    if mode == "ref_then_generated":
        return np.concatenate([ref_np, gen_np])
    if mode == "generated_then_ref":
        return np.concatenate([gen_np, ref_np])
    return gen_np
