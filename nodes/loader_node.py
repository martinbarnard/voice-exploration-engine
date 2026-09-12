"""
Boyo-Breeze2 — loader_node.py
Loads the Breeze TTS 2 model using the vendored native.py build/load functions.
Model files live flat in ComfyUI/models/breezetts2/ (no subfolder).
"""

import os
import sys
import gc
import torch
import folder_paths

def _patch_comfy_linear_dtype(model):
    """
    Patch _ComfyLinear.forward to cast input to match weight dtype.
    Needed because INT8 hybrid weights cannot be cast to float32,
    but the runtime passes float32 input to lm_head and codebooks_head.
    This is safe — we cast only when dtypes mismatch, no-op otherwise.
    """
    import torch.nn.functional as F

    def _dtype_safe_forward(self, x):
        if not hasattr(self, "_v") and self.weight.device == x.device:
            if x.dtype != self.weight.dtype:
                x = x.to(self.weight.dtype)
            return F.linear(x, self.weight, self.bias)
        from vendor.native import _cast_bias_weight, _uncast_bias_weight
        weight, bias, stream = _cast_bias_weight(self, x, offloadable=True)
        try:
            return F.linear(x, weight, bias)
        finally:
            _uncast_bias_weight(self, weight, bias, stream)

    import types
    from vendor.native import _ComfyLinear, BreezeCodebooksHead
    import torch.nn as nn

    # Patch for BreezeCodebooksHead — same issue, plain nn.Parameter weight
    def _dtype_safe_codebooks_forward(self, hidden_states, cache_position=None):
        if hidden_states.dtype != self.weight.dtype:
            hidden_states = hidden_states.to(self.weight.dtype)
        if cache_position is None:
            seq_length = hidden_states.shape[1]
            codebook_weight = self.weight[torch.arange(seq_length)]
        else:
            codebook_idxs = cache_position - 1
            codebook_weight = self.weight[codebook_idxs]
        result = [
            nn.functional.linear(
                hidden_states[:, codebook_idx, :], codebook_weight[codebook_idx].T
            )
            for codebook_idx in range(codebook_weight.shape[0])
        ]
        return torch.stack(result, dim=1)

    # Apply to all _ComfyLinear and BreezeCodebooksHead instances
    patched = 0
    for module in model.modules():
        if isinstance(module, _ComfyLinear):
            module.forward = types.MethodType(_dtype_safe_forward, module)
            patched += 1
        elif isinstance(module, BreezeCodebooksHead):
            module.forward = types.MethodType(_dtype_safe_codebooks_forward, module)
            patched += 1
    print(f"[Boyo-Breeze2] Patched {patched} modules for dtype safety.")


# ── Model cache ──────────────────────────────────────────────────────────────
_BUNDLE = None
_BUNDLE_KEY = None


def _get_model_dir() -> str:
    base = folder_paths.models_dir
    model_dir = os.path.join(base, "breezetts2")
    os.makedirs(model_dir, exist_ok=True)
    return model_dir


def _ensure_pack_root_on_path():
    """Add Boyo-Breeze2 root to sys.path so vendor/ is importable."""
    pack_root = os.path.dirname(os.path.dirname(__file__))
    if pack_root not in sys.path:
        sys.path.insert(0, pack_root)


def _has_model_files(model_dir: str, weights_name: str) -> bool:
    return (
        os.path.isfile(os.path.join(model_dir, "config.json")) and
        os.path.isfile(os.path.join(model_dir, "audio_tokenizer", "model.safetensors")) and
        os.path.isfile(os.path.join(model_dir, weights_name))
    )


def _download_model(model_dir: str, weights_name: str) -> None:
    from huggingface_hub import snapshot_download
    repo_id = "drbaph/Breeze-TTS-2-comfyui"
    allow = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "audio_tokenizer/*",
        weights_name,
    ]
    print(f"[Boyo-Breeze2] Downloading {weights_name} from {repo_id} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=model_dir,
        allow_patterns=allow,
        endpoint="https://huggingface.co",
    )
    print(f"[Boyo-Breeze2] Download complete.")


CHECKPOINT_CHOICES = [
    "Breeze-TTS-2-int8-hybrid.safetensors",
    "Breeze-TTS-2-bf16.safetensors",
    "Breeze-TTS-2-int8-convrot.safetensors",
    "Breeze-TTS-2-int8-text-encoder.safetensors",
]


class BoyoBreeze2LoadModel:
    """
    Load the Breeze TTS 2 model.
    Pass the MODEL output into any Boyo Breeze2 inference node.
    """

    CATEGORY = "Boyo-Breeze2"
    FUNCTION = "load_model"
    RETURN_TYPES = ("BREEZE2_MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (CHECKPOINT_CHOICES, {
                    "default": CHECKPOINT_CHOICES[0],
                    "tooltip": "int8-hybrid recommended — bf16 quality at 27% less VRAM.",
                }),
                "dtype": (["auto", "bf16", "fp32"], {"default": "auto"}),
                "attention": (["auto", "sdpa", "eager", "flash_attention", "sageattention"], {
                    "default": "auto",
                    "tooltip": "auto picks best available. sdpa works on all torch 2.x installs.",
                }),
                "download_if_missing": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Auto-download from HuggingFace if not found locally.",
                }),
            }
        }

    def load_model(self, checkpoint, dtype, attention, download_if_missing):
        global _BUNDLE, _BUNDLE_KEY

        _ensure_pack_root_on_path()

        # Install 4.x shims before any vendor import
        from .shims import install_shims
        install_shims()

        from .compat import get_attention_mode
        from vendor import native, int8
        from vendor.codec_config import Qwen3TTSTokenizerV2Config
        from vendor.codec_model import Qwen3TTSTokenizerV2Model
        from transformers import AutoTokenizer
        from pathlib import Path

        model_dir = _get_model_dir()

        if not _has_model_files(model_dir, checkpoint):
            if download_if_missing:
                _download_model(model_dir, checkpoint)
            else:
                raise FileNotFoundError(
                    f"[Boyo-Breeze2] Model files not found in {model_dir}. "
                    f"Enable download_if_missing or place files manually."
                )

        # Resolve attention
        resolved_attn = get_attention_mode(attention)
        # Map our names to what native.py expects
        attn_impl_map = {
            "sdpa": "sdpa",
            "eager": "eager",
            "flash_attention": "flash_attention_2",
            "sageattention": "sdpa",  # sageattention patches sdpa at runtime
        }
        attn_impl = attn_impl_map.get(resolved_attn, "sdpa")

        # Resolve dtype
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            dtype_mode = "bf16" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"
        else:
            dtype_mode = dtype

        cache_key = (model_dir, checkpoint, dtype_mode, attn_impl)
        if _BUNDLE_KEY == cache_key and _BUNDLE is not None:
            print("[Boyo-Breeze2] Using cached model.")
            return (_BUNDLE,)

        # Unload previous
        if _BUNDLE is not None:
            print("[Boyo-Breeze2] Settings changed — unloading previous model.")
            _BUNDLE = None
            _BUNDLE_KEY = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"[Boyo-Breeze2] Loading model from {model_dir}")
        print(f"[Boyo-Breeze2] dtype={dtype_mode}, attention={attn_impl}, device={device}")

        # ── Build model from config ───────────────────────────────────────────
        config_dict = native.read_config(Path(model_dir))
        model = native.build_breeze_model(config_dict, attn_impl)

        # ── Handle INT8 quantisation if present ───────────────────────────────
        weights_path = Path(model_dir) / checkpoint
        quant_map = int8.scan_checkpoint_quantization(weights_path)
        if quant_map:
            int8.replace_quantized_linears(model, quant_map)

        # ── Load weights ──────────────────────────────────────────────────────
        def _dtype_policy(name):
            if dtype_mode == "bf16":
                return torch.bfloat16
            return torch.float32

        native.load_breeze_weights(model, weights_path, dtype_policy=_dtype_policy)
        native.convert_modules_for_comfy(model)
        # Move to device first, then set per-module dtypes
        model = model.to(device)
        if dtype_mode == "bf16":
            native.set_runtime_dtype(model.text_encoder, torch.bfloat16)
            native.set_runtime_dtype(model.backbone_model, torch.bfloat16)
            native.set_runtime_dtype(model.embed_text_tokens, torch.bfloat16)
            native.set_runtime_dtype(model.text_encoder_proj, torch.bfloat16)
            native.set_runtime_dtype(model.depth_decoder.model, torch.bfloat16)
            native.set_runtime_dtype(model.depth_decoder.codebooks_head, torch.float32)
            native.set_runtime_dtype(model.lm_head, torch.float32)
            # INT8 weights cannot be cast directly.
            # Instead patch _ComfyLinear forward to cast input to weight dtype.
            print(f"[Boyo-Breeze2] lm_head weight dtype: {model.lm_head.weight.dtype}")
            _patch_comfy_linear_dtype(model)
        else:
            native.set_runtime_dtype(model, torch.float32)
        model.eval()

        # ── Load codec (Qwen3TTS tokenizer) ──────────────────────────────────
        codec_path = os.path.join(model_dir, "audio_tokenizer")
        codec_config = Qwen3TTSTokenizerV2Config.from_pretrained(codec_path)
        # Register config class before from_pretrained so transformers finds it
        Qwen3TTSTokenizerV2Model.config_class = Qwen3TTSTokenizerV2Config
        codec = Qwen3TTSTokenizerV2Model(codec_config)
        # Load weights manually from safetensors
        codec_weights = os.path.join(codec_path, "model.safetensors")
        from safetensors.torch import load_file as _st_load
        codec_state = _st_load(codec_weights, device="cpu")
        codec.load_state_dict(codec_state, strict=False)
        native.convert_modules_for_comfy(codec)
        native.set_runtime_dtype(codec, torch.float32)
        codec = codec.to(device)
        codec.eval()

        # ── Tokenizer ─────────────────────────────────────────────────────────
        tokenizer = AutoTokenizer.from_pretrained(model_dir)

        bundle = {
            "model":       model,
            "codec":       codec,
            "tokenizer":   tokenizer,
            "device":      device,
            "dtype":       dtype_mode,
            "attention":   resolved_attn,
            "model_dir":   model_dir,
            "checkpoint":  checkpoint,
        }

        _BUNDLE = bundle
        _BUNDLE_KEY = cache_key

        print(f"[Boyo-Breeze2] Model ready — {dtype_mode} on {device}")
        return (bundle,)


NODE_CLASS_MAPPINGS = {
    "BoyoBreeze2LoadModel": BoyoBreeze2LoadModel,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BoyoBreeze2LoadModel": "Boyo Breeze2 🌬️ Load Model",
}
