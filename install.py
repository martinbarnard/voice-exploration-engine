"""
Boyo-Breeze2 install.py
Runs at ComfyUI startup via ComfyUI-Manager.

Rules:
  - Never installs or upgrades torch, torchaudio, transformers, diffusers,
    or huggingface_hub beyond the minimum floor. Your existing environment
    is respected — we install only what is genuinely missing.
  - Warns clearly if transformers is too old to run the model.
  - Never touches qwen-tts — we vendor the codec directly.
  - Works on transformers 4.52+ and 5.x.
"""

import importlib
import subprocess
import sys
import os

# ── Packages we will install if missing ─────────────────────────────────────
REQUIRED = [
    ("soundfile",        "soundfile>=0.12"),
    ("numpy",            "numpy>=1.24"),
    ("huggingface_hub",  "huggingface_hub>=0.20"),
    ("accelerate",       "accelerate>=0.26"),
    ("einops",           "einops>=0.6"),
    ("tqdm",             "tqdm"),
]

# ── Minimum transformers version we can work with ───────────────────────────
TRANSFORMERS_MIN = (4, 52)


def _pip_install(package_spec: str) -> bool:
    """Install a package into the current Python environment."""
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", package_spec],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"[Boyo-Breeze2] WARNING: Failed to install {package_spec}: {e}")
        return False


def _check_transformers() -> None:
    """
    Check transformers version and warn — never upgrade.
    The user has pinned their transformers version deliberately to keep
    their other nodes alive. We respect that and work with what is there.
    """
    try:
        import transformers
        raw = transformers.__version__.split(".")
        major, minor = int(raw[0]), int(raw[1])
        tv = (major, minor)

        if tv < TRANSFORMERS_MIN:
            print(
                f"[Boyo-Breeze2] WARNING: transformers {transformers.__version__} is "
                f"below the minimum supported version "
                f"{'.'.join(str(x) for x in TRANSFORMERS_MIN)}. "
                f"The node will likely fail at inference time. "
                f"Upgrade transformers when your other nodes support it."
            )
        elif (4, 57, 0) <= _full_tv(transformers.__version__) <= (4, 57, 1):
            # Known bad range — masking_utils issue in the vendor codec
            print(
                f"[Boyo-Breeze2] WARNING: transformers {transformers.__version__} "
                f"has a known issue with masking_utils used by the Breeze codec. "
                f"Version 4.57.2+ or 4.57.3+ is recommended."
            )
        else:
            print(
                f"[Boyo-Breeze2] transformers {transformers.__version__} — OK"
            )
    except ImportError:
        print(
            "[Boyo-Breeze2] WARNING: transformers not found. "
            "Install it via your ComfyUI environment before using this node."
        )


def _full_tv(version_str: str) -> tuple:
    """Parse a version string into a comparable tuple, up to 3 parts."""
    parts = version_str.split(".")[:3]
    result = []
    for p in parts:
        # strip any trailing non-numeric (e.g. "4.57.3.dev0")
        numeric = ""
        for ch in p:
            if ch.isdigit():
                numeric += ch
            else:
                break
        result.append(int(numeric) if numeric else 0)
    while len(result) < 3:
        result.append(0)
    return tuple(result)


def _check_torch() -> None:
    """Report torch version — we never touch it."""
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        print(
            f"[Boyo-Breeze2] torch {torch.__version__} — "
            f"{'CUDA available' if cuda_ok else 'CUDA NOT available — CPU only'}"
        )
        if not cuda_ok:
            print(
                "[Boyo-Breeze2] WARNING: No CUDA detected. "
                "Breeze TTS 2 will run on CPU which will be extremely slow."
            )
    except ImportError:
        print("[Boyo-Breeze2] WARNING: torch not found.")


def main():
    print("[Boyo-Breeze2] Running install checks...")

    _check_torch()
    _check_transformers()

    for import_name, package_spec in REQUIRED:
        try:
            importlib.import_module(import_name)
        except ImportError:
            print(f"[Boyo-Breeze2] Installing missing dependency: {package_spec}")
            ok = _pip_install(package_spec)
            if ok:
                print(f"[Boyo-Breeze2] Installed: {package_spec}")
            else:
                print(f"[Boyo-Breeze2] FAILED to install: {package_spec} — node may not work")

    print("[Boyo-Breeze2] Install checks complete.")


if __name__ == "__main__":
    main()
