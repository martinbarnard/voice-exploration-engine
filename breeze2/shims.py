"""
breeze2 — shims.py
Compatibility shims for transformers 4.x.

The vendor codec_model.py was written for transformers 5.3+.
Several modules and symbols it imports don't exist in 4.57.x.

Strategy: inject fake modules into sys.modules BEFORE codec_model is imported.
Python's import system checks sys.modules first, so our shims win.
We never modify transformers itself — we only inject missing pieces.

Call install_shims() once before any vendor import.
"""

import sys
import types
import torch
from typing import Optional, TypedDict

from ._log import log


def _needs_shim(module_name: str, attr: str) -> bool:
    """Return True if attr is missing from the named module."""
    try:
        mod = sys.modules.get(module_name)
        if mod is None:
            import importlib
            mod = importlib.import_module(module_name)
        return not hasattr(mod, attr)
    except (ImportError, ModuleNotFoundError):
        return True


def _get_or_create_module(name: str) -> types.ModuleType:
    """Get existing module from sys.modules or create a stub."""
    if name not in sys.modules:
        # Prefer the real module if it exists but hasn't been imported yet —
        # a stub would shadow it and break later imports (e.g. masking_utils on 4.53+).
        try:
            import importlib
            return importlib.import_module(name)
        except ImportError:
            pass
        parent = name.rsplit(".", 1)[0] if "." in name else None
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        if parent and parent in sys.modules:
            setattr(sys.modules[parent], name.rsplit(".", 1)[1], mod)
    return sys.modules[name]


def _shim_masking_utils():
    """
    transformers.masking_utils — added in 5.x.
    Provides causal mask creation functions.
    In 4.x these lived inside modeling_attn_mask_utils.
    """
    mod = _get_or_create_module("transformers.masking_utils")

    if not hasattr(mod, "create_causal_mask"):
        # Try to pull from the 4.x location first
        try:
            from transformers.modeling_attn_mask_utils import (
                AttentionMaskConverter,
            )
            def create_causal_mask(
                input_ids=None,
                attention_mask=None,
                inputs_embeds=None,
                past_key_values_length: int = 0,
                sliding_window: Optional[int] = None,
                **kwargs,
            ):
                """Shim: build a causal mask compatible with 4.x attention."""
                seq_len = (
                    input_ids.shape[-1]
                    if input_ids is not None
                    else inputs_embeds.shape[1]
                )
                bsz = (
                    input_ids.shape[0]
                    if input_ids is not None
                    else inputs_embeds.shape[0]
                )
                device = (
                    input_ids.device
                    if input_ids is not None
                    else inputs_embeds.device
                )
                dtype = torch.float32

                # Build a simple causal mask [bsz, 1, seq_len, seq_len + past]
                total_len = seq_len + past_key_values_length
                mask = torch.full((seq_len, total_len), float("-inf"), device=device, dtype=dtype)
                mask = torch.triu(mask, diagonal=past_key_values_length + 1)
                mask = mask.unsqueeze(0).unsqueeze(0).expand(bsz, 1, -1, -1)
                return mask

        except ImportError:
            def create_causal_mask(*args, **kwargs):
                return None

        mod.create_causal_mask = create_causal_mask

    if not hasattr(mod, "create_sliding_window_causal_mask"):
        def create_sliding_window_causal_mask(
            input_ids=None,
            attention_mask=None,
            inputs_embeds=None,
            past_key_values_length: int = 0,
            sliding_window: int = 72,
            **kwargs,
        ):
            """Shim: sliding window causal mask — falls back to full causal mask."""
            return mod.create_causal_mask(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                past_key_values_length=past_key_values_length,
            )

        mod.create_sliding_window_causal_mask = create_sliding_window_causal_mask


def _shim_flash_attention_kwargs():
    """
    transformers.modeling_flash_attention_utils.FlashAttentionKwargs
    — TypedDict added in 5.x, used as a type hint only in the codec.
    """
    try:
        import transformers.modeling_flash_attention_utils as fa_mod
        if not hasattr(fa_mod, "FlashAttentionKwargs"):
            class FlashAttentionKwargs(TypedDict, total=False):
                cu_seqlens_q: Optional[torch.Tensor]
                cu_seqlens_k: Optional[torch.Tensor]
                max_length_q: Optional[int]
                max_length_k: Optional[int]
            fa_mod.FlashAttentionKwargs = FlashAttentionKwargs
    except ImportError:
        mod = _get_or_create_module("transformers.modeling_flash_attention_utils")
        class FlashAttentionKwargs(TypedDict, total=False):
            cu_seqlens_q: Optional[torch.Tensor]
            cu_seqlens_k: Optional[torch.Tensor]
        mod.FlashAttentionKwargs = FlashAttentionKwargs


def _shim_modeling_utils():
    """
    transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS
    — dict mapping attention backend names, added in 5.x.
    """
    try:
        import transformers.modeling_utils as mu
        if not hasattr(mu, "ALL_ATTENTION_FUNCTIONS"):
            mu.ALL_ATTENTION_FUNCTIONS = {}
    except ImportError:
        pass


def _shim_rope_utils():
    """
    transformers.modeling_rope_utils.dynamic_rope_update
    — decorator added in 5.x, used as @dynamic_rope_update in the codec.
    No-op shim is safe: it's a performance decorator, not functional.
    """
    try:
        import transformers.modeling_rope_utils as ru
        if not hasattr(ru, "dynamic_rope_update"):
            def dynamic_rope_update(fn):
                return fn
            ru.dynamic_rope_update = dynamic_rope_update
    except ImportError:
        pass


def _shim_processing_utils():
    """
    transformers.processing_utils.Unpack
    — typing construct added in 5.x, used as a type hint only.
    """
    try:
        import transformers.processing_utils as pu
        if not hasattr(pu, "Unpack"):
            # In Python 3.11+ Unpack is in typing, earlier in typing_extensions
            try:
                from typing import Unpack
            except ImportError:
                from typing_extensions import Unpack
            pu.Unpack = Unpack
    except ImportError:
        pass


def _shim_auto_docstring():
    """
    transformers.utils.auto_docstring
    — decorator added in 5.x, used as @auto_docstring in the codec.
    No-op shim: it's documentation only.
    """
    try:
        import transformers.utils as tu
        if not hasattr(tu, "auto_docstring"):
            def auto_docstring(*args, **kwargs):
                """No-op shim for transformers 5.x auto_docstring decorator."""
                def decorator(fn):
                    return fn
                if args and callable(args[0]) and not kwargs:
                    return args[0]
                return decorator
            tu.auto_docstring = auto_docstring
    except ImportError:
        pass



def _shim_modeling_layers():
    """
    transformers.modeling_layers — added in 5.x.
    GradientCheckpointingLayer is a base class for gradient checkpointing.
    In 4.x this functionality was inline — shim with a plain nn.Module base.
    """
    mod = _get_or_create_module("transformers.modeling_layers")
    if not hasattr(mod, "GradientCheckpointingLayer"):
        import torch.nn as nn
        class GradientCheckpointingLayer(nn.Module):
            """Shim: plain nn.Module, gradient checkpointing not active."""
            pass
        mod.GradientCheckpointingLayer = GradientCheckpointingLayer
        # Also inject into transformers namespace so the vendor relative import works
        import transformers
        if not hasattr(transformers, "modeling_layers"):
            transformers.modeling_layers = mod


def _shim_use_kernel_forward():
    """
    transformers.integrations.use_kernel_forward_from_hub
    — decorator added in 5.x, no-op shim safe.
    """
    try:
        import transformers.integrations as ti
        if not hasattr(ti, "use_kernel_forward_from_hub"):
            def use_kernel_forward_from_hub(*args, **kwargs):
                def decorator(fn):
                    return fn
                if args and callable(args[0]) and not kwargs:
                    return args[0]
                return decorator
            ti.use_kernel_forward_from_hub = use_kernel_forward_from_hub
    except ImportError:
        mod = _get_or_create_module("transformers.integrations")
        def use_kernel_forward_from_hub(*args, **kwargs):
            def decorator(fn): return fn
            if args and callable(args[0]) and not kwargs: return args[0]
            return decorator
        mod.use_kernel_forward_from_hub = use_kernel_forward_from_hub


def _shim_deprecate_kwarg():
    """transformers.utils.deprecation.deprecate_kwarg — may be missing in 4.x."""
    try:
        from transformers.utils.deprecation import deprecate_kwarg  # noqa
    except ImportError:
        mod = _get_or_create_module("transformers.utils.deprecation")
        if not hasattr(mod, "deprecate_kwarg"):
            def deprecate_kwarg(*args, **kwargs):
                def decorator(fn): return fn
                if args and callable(args[0]) and not kwargs: return args[0]
                return decorator
            mod.deprecate_kwarg = deprecate_kwarg


def _shim_all_attention_functions():
    """
    Ensure ALL_ATTENTION_FUNCTIONS exists and contains sdpa at minimum.
    In 5.x this is a registry dict. In 4.x attention is dispatched differently.
    We populate it with a minimal sdpa entry so lookups don't KeyError.
    """
    try:
        import transformers.modeling_utils as mu
        if not hasattr(mu, "ALL_ATTENTION_FUNCTIONS") or not mu.ALL_ATTENTION_FUNCTIONS:
            import torch.nn.functional as F
            def _sdpa_attention(query, key, value, attention_mask=None, **kwargs):
                return F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask), None
            mu.ALL_ATTENTION_FUNCTIONS = {"sdpa": _sdpa_attention, "eager": _sdpa_attention}
    except Exception:
        pass

def install_shims():
    """
    Install all compatibility shims for transformers 4.x.
    Safe to call multiple times — each shim checks before patching.
    Must be called before any vendor/ import.
    """
    import transformers
    major = int(transformers.__version__.split(".")[0])

    if major >= 5:
        # 5.x has everything natively — nothing to do
        return

    log(f"[breeze2] Installing transformers 4.x shims for {transformers.__version__}")

    _shim_masking_utils()
    _shim_flash_attention_kwargs()
    _shim_modeling_utils()
    _shim_rope_utils()
    _shim_processing_utils()
    _shim_auto_docstring()
    _shim_modeling_layers()
    _shim_use_kernel_forward()
    _shim_deprecate_kwarg()
    _shim_all_attention_functions()

    log("[breeze2] Shims installed.")
