"""
breeze2 — compat.py
Resolves the requested attention backend against what is actually installed.
"""

from ._log import log


def get_attention_mode(requested: str) -> str:
    """
    requested: "auto" | "eager" | "sdpa" | "flash_attention" | "sageattention"
    Falls back to sdpa when an optional backend is missing — never crashes.
    """
    if requested == "auto":
        return "flash_attention" if _has_module("flash_attn") else "sdpa"

    if requested == "flash_attention":
        if _has_module("flash_attn"):
            return "flash_attention"
        log("[breeze2] flash_attn not installed, falling back to sdpa")
        return "sdpa"

    if requested == "sageattention":
        if _has_module("sageattention"):
            return "sageattention"
        log("[breeze2] sageattention not installed, falling back to sdpa")
        return "sdpa"

    # eager or sdpa — take as given
    return requested


def _has_module(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None
