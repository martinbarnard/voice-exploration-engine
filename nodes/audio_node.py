"""
Boyo-Breeze2 — audio_node.py
Audio utility nodes: load, save, preview.
Also contains shared audio helper functions used by inference nodes.

Audio format throughout: 24 kHz mono float32 numpy array.
ComfyUI AUDIO type: {"waveform": torch.Tensor [1, 1, samples], "sample_rate": int}
"""

import os
import numpy as np
import torch
import folder_paths


# ── Shared audio helpers (imported by inference nodes) ───────────────────────

def numpy_to_comfy_audio(audio_np: np.ndarray, sample_rate: int = 24000) -> dict:
    """
    Convert a float32 numpy array (samples,) to ComfyUI AUDIO dict.
    ComfyUI expects: {"waveform": Tensor[1, 1, samples], "sample_rate": int}
    """
    if audio_np.ndim > 1:
        audio_np = audio_np.squeeze()
    waveform = torch.from_numpy(audio_np).float().unsqueeze(0).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": sample_rate}


def comfy_audio_to_numpy(audio_dict: dict) -> tuple[np.ndarray, int]:
    """
    Convert ComfyUI AUDIO dict back to float32 numpy array.
    Returns (audio_np, sample_rate).
    """
    waveform = audio_dict["waveform"]
    sample_rate = audio_dict.get("sample_rate", 24000)
    # waveform is [batch, channels, samples] — take first batch, first channel
    audio_np = waveform[0, 0].cpu().numpy().astype(np.float32)
    return audio_np, sample_rate


def load_audio_file(path: str) -> tuple[np.ndarray, int]:
    """
    Load any audio file soundfile can read.
    Returns (float32 numpy array, sample_rate).
    Resamples to mono if stereo.
    """
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    # Mix to mono if multi-channel
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0]
    return audio, sr


def resample_if_needed(audio_np: np.ndarray, src_sr: int, target_sr: int = 24000) -> np.ndarray:
    """
    Resample audio to target_sr if needed.
    Uses torchaudio — already present in ComfyUI — rather than librosa/resampy.
    """
    if src_sr == target_sr:
        return audio_np
    import torchaudio
    waveform = torch.from_numpy(audio_np).float().unsqueeze(0)
    resampler = torchaudio.transforms.Resample(orig_freq=src_sr, new_freq=target_sr)
    resampled = resampler(waveform).squeeze(0).numpy()
    return resampled


def save_audio_file(audio_np: np.ndarray, path: str, sample_rate: int = 24000) -> None:
    """Save a float32 numpy array as a WAV file."""
    import soundfile as sf
    sf.write(path, audio_np, sample_rate, subtype="PCM_16")


def stitch_audio(ref_np: np.ndarray, gen_np: np.ndarray, mode: str) -> np.ndarray:
    """
    Concatenate reference and generated audio.
    mode: "generated_only" | "ref_then_generated" | "generated_then_ref"
    """
    if mode == "ref_then_generated":
        return np.concatenate([ref_np, gen_np])
    elif mode == "generated_then_ref":
        return np.concatenate([gen_np, ref_np])
    return gen_np  # "generated_only"


# ── ComfyUI Nodes ─────────────────────────────────────────────────────────────

class BoyoBreeze2LoadAudio:
    """
    Load an audio file for use as a voice clone reference.
    Automatically resamples to 24 kHz mono — no manual conversion needed.
    Accepts WAV, FLAC, OGG, MP3 (anything soundfile can read).
    """

    CATEGORY = "Boyo-Breeze2"
    FUNCTION = "load_audio"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "info")

    @classmethod
    def INPUT_TYPES(cls):
        # Collect audio files from ComfyUI's input directory
        input_dir = folder_paths.get_input_directory()
        audio_extensions = {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}
        audio_files = []
        if os.path.isdir(input_dir):
            for f in sorted(os.listdir(input_dir)):
                if os.path.splitext(f)[1].lower() in audio_extensions:
                    audio_files.append(f)

        if not audio_files:
            audio_files = ["-- no audio files found in input/ --"]

        return {
            "required": {
                "audio_file": (audio_files, {
                    "tooltip": "Place audio files in ComfyUI/input/ to find them here.",
                }),
            }
        }

    def load_audio(self, audio_file: str):
        input_dir = folder_paths.get_input_directory()
        path = os.path.join(input_dir, audio_file)

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"[Boyo-Breeze2] Audio file not found: {path}. "
                f"Place your reference audio in ComfyUI/input/"
            )

        audio_np, sr = load_audio_file(path)

        # Resample to 24 kHz if needed (model's native rate)
        if sr != 24000:
            print(f"[Boyo-Breeze2] Resampling {audio_file} from {sr} Hz to 24000 Hz")
            audio_np = resample_if_needed(audio_np, sr, 24000)
            sr = 24000

        duration = len(audio_np) / sr
        info = f"{audio_file} | {sr} Hz | {duration:.2f}s | mono"

        return (numpy_to_comfy_audio(audio_np, sr), info)


class BoyoBreeze2SaveAudio:
    """
    Save generated audio to ComfyUI's output directory.
    Filename prefix and format are configurable.
    """

    CATEGORY = "Boyo-Breeze2"
    FUNCTION = "save_audio"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {}),
                "filename_prefix": ("STRING", {
                    "default": "boyo_breeze2",
                    "tooltip": "Output filename prefix. A counter is appended automatically.",
                }),
            }
        }

    def save_audio(self, audio: dict, filename_prefix: str):
        output_dir = folder_paths.get_output_directory()
        os.makedirs(output_dir, exist_ok=True)

        # Find next available filename
        counter = 1
        while True:
            filename = f"{filename_prefix}_{counter:04d}.wav"
            out_path = os.path.join(output_dir, filename)
            if not os.path.exists(out_path):
                break
            counter += 1

        audio_np, sr = comfy_audio_to_numpy(audio)
        save_audio_file(audio_np, out_path, sr)
        print(f"[Boyo-Breeze2] Saved audio: {out_path}")

        return (out_path,)


class BoyoBreeze2PreviewAudio:
    """
    Pass audio through for preview — connects to ComfyUI's built-in audio player.
    Use this at the end of any generation chain to hear the result immediately.
    """

    CATEGORY = "Boyo-Breeze2"
    FUNCTION = "preview_audio"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {}),
            }
        }

    def preview_audio(self, audio: dict):
        # ComfyUI handles preview natively when OUTPUT_NODE is True
        # and the return type is AUDIO — just pass through
        return (audio,)


NODE_CLASS_MAPPINGS = {
    "BoyoBreeze2LoadAudio":    BoyoBreeze2LoadAudio,
    "BoyoBreeze2SaveAudio":    BoyoBreeze2SaveAudio,
    "BoyoBreeze2PreviewAudio": BoyoBreeze2PreviewAudio,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BoyoBreeze2LoadAudio":    "Boyo Breeze2 🔊 Load Audio",
    "BoyoBreeze2SaveAudio":    "Boyo Breeze2 💾 Save Audio",
    "BoyoBreeze2PreviewAudio": "Boyo Breeze2 👂 Preview Audio",
}
