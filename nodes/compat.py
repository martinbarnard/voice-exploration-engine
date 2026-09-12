"""
Boyo-Breeze2 compat.py
Detects the installed transformers version and routes imports accordingly.

Supported:
  4.52 – 4.57.x  →  vendored t5gemma2_compat path
  5.3+            →  native T5Gemma2TextEncoder path

Never imported at module level in nodes — always called inside functions
so a missing or incompatible transformers version fails at inference time
with a clear message rather than at ComfyUI startup.
"""

import transformers as _transformers

_raw = _transformers.__version__.split(".")
_MAJOR = int(_raw[0])
_MINOR = int(_raw[1])
_PATCH = int(_raw[2].split(".")[0].rstrip("abcdefghijklmnopqrstuvwxyz")) if len(_raw) > 2 else 0

TRANSFORMERS_VERSION = (_MAJOR, _MINOR, _PATCH)
TRANSFORMERS_MAJOR = _MAJOR

# Which path we'll use
USE_NATIVE_T5GEMMA2 = TRANSFORMERS_VERSION >= (5, 3, 0)

# Known bad range — masking_utils instability in codec_model.py
_KNOWN_BAD = (4, 57, 0) <= TRANSFORMERS_VERSION <= (4, 57, 1)

if _KNOWN_BAD:
    import warnings
    warnings.warn(
        f"[Boyo-Breeze2] transformers {_transformers.__version__} has a known "
        f"masking_utils issue. Upgrade to 4.57.2+ for stability.",
        RuntimeWarning,
        stacklevel=2,
    )


def get_transformers_info() -> str:
    """Human-readable version string for node display."""
    path = "native (5.x)" if USE_NATIVE_T5GEMMA2 else "compat (4.x)"
    return f"transformers {_transformers.__version__} [{path}]"


def load_text_encoder(checkpoint_path: str, dtype, device):
    """
    Load the T5Gemma2 text encoder using whichever path is available.
    Returns the encoder model ready for inference.
    """
    import torch
    import os

    if USE_NATIVE_T5GEMMA2:
        # 5.3+ native path
        try:
            from transformers import T5Gemma2TextEncoder
            encoder = T5Gemma2TextEncoder.from_pretrained(
                checkpoint_path,
                torch_dtype=dtype,
                device_map=device,
            )
            return encoder
        except ImportError:
            raise RuntimeError(
                "[Boyo-Breeze2] transformers 5.3+ detected but T5Gemma2TextEncoder "
                "not found. Your transformers install may be incomplete."
            )
    else:
        # 4.x vendored compat path
        try:
            import sys
            import os
            # Make sure vendor is on the path
            pack_root = os.path.dirname(os.path.dirname(__file__))
            if pack_root not in sys.path:
                sys.path.insert(0, pack_root)
            from vendor.t5gemma2_compat import T5Gemma2TextEncoderCompat
            encoder = T5Gemma2TextEncoderCompat.from_pretrained(
                checkpoint_path,
                torch_dtype=dtype,
                device_map=device,
            )
            return encoder
        except ImportError as e:
            raise RuntimeError(
                f"[Boyo-Breeze2] Failed to load vendored T5Gemma2 compat for "
                f"transformers {_transformers.__version__}: {e}. "
                f"Check that the vendor folder is intact."
            )


def get_attention_mode(requested: str) -> str:
    """
    Resolve the requested attention mode against what's actually available.
    Falls back gracefully to sdpa then eager — never crashes.

    requested: "auto" | "eager" | "sdpa" | "flash_attention" | "sageattention"
    """
    import torch

    if requested == "auto":
        # Best available on this system
        if _has_flash_attn():
            return "flash_attention"
        # sdpa is in torch >= 2.0, which we can safely assume
        return "sdpa"

    if requested == "flash_attention":
        if _has_flash_attn():
            return "flash_attention"
        print("[Boyo-Breeze2] flash_attn not installed, falling back to sdpa")
        return "sdpa"

    if requested == "sageattention":
        if _has_sage_attn():
            return "sageattention"
        print("[Boyo-Breeze2] sageattention not installed, falling back to sdpa")
        return "sdpa"

    # eager or sdpa — take as given
    return requested


def _has_flash_attn() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


def _has_sage_attn() -> bool:
    try:
        import sageattention  # noqa: F401
        return True
    except ImportError:
        return False
