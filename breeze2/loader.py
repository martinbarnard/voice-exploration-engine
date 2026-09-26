"""
breeze2 — loader.py
Loads the Breeze TTS 2 model using the vendored native.py build/load functions.
Model files live flat in one directory (config.json, tokenizer, audio_tokenizer/, *.safetensors).
"""

import gc
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._log import log

HF_REPO = "drbaph/Breeze-TTS-2-comfyui"

CHECKPOINTS = {
    "int8-hybrid":       "Breeze-TTS-2-int8-hybrid.safetensors",
    "bf16":              "Breeze-TTS-2-bf16.safetensors",
    "int8-convrot":      "Breeze-TTS-2-int8-convrot.safetensors",
    "int8-text-encoder": "Breeze-TTS-2-int8-text-encoder.safetensors",
}

DEFAULT_MODEL_DIR = os.environ.get(
    "BREEZE2_MODEL_DIR", os.path.join(os.path.expanduser("~"), ".cache", "breezetts2")
)


class _DtypeSafeLinear(nn.Linear):
    """nn.Linear that casts its input to the weight dtype.

    In bf16 mode the runtime still feeds fp32 activations into lm_head and the
    depth decoder; casting on mismatch keeps those matmuls valid. No-op otherwise.
    """

    def forward(self, x):
        if x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)
        return F.linear(x, self.weight, self.bias)


def _dtype_safe_codebooks_forward(self, hidden_states, cache_position=None):
    # BreezeCodebooksHead.forward with the same input cast as _DtypeSafeLinear.
    if hidden_states.dtype != self.weight.dtype:
        hidden_states = hidden_states.to(self.weight.dtype)
    if cache_position is None:
        seq_length = hidden_states.shape[1]
        codebook_weight = self.weight[torch.arange(seq_length)]
    else:
        codebook_weight = self.weight[cache_position - 1]
    result = [
        F.linear(hidden_states[:, codebook_idx, :], codebook_weight[codebook_idx].T)
        for codebook_idx in range(codebook_weight.shape[0])
    ]
    return torch.stack(result, dim=1)


def _make_dtype_safe(model: nn.Module) -> None:
    from .vendor.native import BreezeCodebooksHead

    patched = 0
    for module in model.modules():
        if isinstance(module, nn.Linear) and not isinstance(module, _DtypeSafeLinear):
            module.__class__ = _DtypeSafeLinear
            patched += 1
        elif isinstance(module, BreezeCodebooksHead):
            module.forward = _dtype_safe_codebooks_forward.__get__(module, module.__class__)
            patched += 1
    log(f"[breeze2] Patched {patched} modules for dtype safety.")


# ── Model cache ──────────────────────────────────────────────────────────────
_BUNDLE = None
_BUNDLE_KEY = None


def _has_model_files(model_dir: str, weights_name: str) -> bool:
    return (
        os.path.isfile(os.path.join(model_dir, "config.json")) and
        os.path.isfile(os.path.join(model_dir, "audio_tokenizer", "model.safetensors")) and
        os.path.isfile(os.path.join(model_dir, weights_name))
    )


def download_model(model_dir: str, weights_name: str) -> None:
    from huggingface_hub import snapshot_download
    allow = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "audio_tokenizer/*",
        weights_name,
    ]
    log(f"[breeze2] Downloading {weights_name} from {HF_REPO} ...")
    snapshot_download(repo_id=HF_REPO, local_dir=model_dir, allow_patterns=allow)
    log("[breeze2] Download complete.")


def load_bundle(checkpoint="int8-hybrid", dtype="auto", attention="auto",
                download_if_missing=True, model_dir=None, device="auto") -> dict:
    """Load (or reuse the cached) Breeze TTS 2 bundle.

    checkpoint: a key of CHECKPOINTS or a .safetensors filename in model_dir.
    device: "auto" (CUDA if available, else CPU), "cuda" (fail without a GPU) or "cpu".
    """
    global _BUNDLE, _BUNDLE_KEY

    # Install 4.x shims before any vendor import
    from .shims import install_shims
    install_shims()

    from .compat import get_attention_mode
    from .vendor import native, int8
    from .vendor.codec_config import Qwen3TTSTokenizerV2Config
    from .vendor.codec_model import Qwen3TTSTokenizerV2Model
    from transformers import AutoTokenizer

    checkpoint = CHECKPOINTS.get(checkpoint, checkpoint)
    model_dir = model_dir or DEFAULT_MODEL_DIR
    os.makedirs(model_dir, exist_ok=True)

    if not _has_model_files(model_dir, checkpoint):
        if download_if_missing:
            download_model(model_dir, checkpoint)
        else:
            raise FileNotFoundError(
                f"[breeze2] Model files not found in {model_dir}. "
                f"Allow downloading or place files manually."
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

    # Resolve device + dtype
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "[breeze2] CUDA requested but not available (driver fault? after suspend/resume "
            "the host GPU may need a reboot — check `nvidia-smi -q | grep -i recovery`)."
        )
    device = torch.device(device)
    if dtype == "auto":
        dtype_mode = "bf16" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"
    else:
        dtype_mode = dtype

    cache_key = (model_dir, checkpoint, dtype_mode, attn_impl)
    if _BUNDLE_KEY == cache_key and _BUNDLE is not None:
        log("[breeze2] Using cached model.")
        return _BUNDLE

    # Unload previous
    if _BUNDLE is not None:
        log("[breeze2] Settings changed — unloading previous model.")
        _BUNDLE = None
        _BUNDLE_KEY = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    log(f"[breeze2] Loading {checkpoint} from {model_dir}")
    log(f"[breeze2] dtype={dtype_mode}, attention={attn_impl}, device={device}")

    # ── Build model from config ───────────────────────────────────────────
    config_dict = native.read_config(Path(model_dir))
    model = native.build_breeze_model(config_dict, attn_impl)

    # ── Handle INT8 quantisation if present ───────────────────────────────
    weights_path = Path(model_dir) / checkpoint
    quant_map = int8.scan_checkpoint_quantization(weights_path)
    if quant_map:
        int8.replace_quantized_linears(model, quant_map)

    # ── Load weights ──────────────────────────────────────────────────────
    weight_dtype = torch.bfloat16 if dtype_mode == "bf16" else torch.float32
    native.load_breeze_weights(model, weights_path, dtype_policy=lambda name: weight_dtype)
    model = model.to(device)
    if dtype_mode == "bf16":
        _make_dtype_safe(model)
    model.eval()

    # ── Load codec (Qwen3TTS tokenizer) ──────────────────────────────────
    codec_path = os.path.join(model_dir, "audio_tokenizer")
    codec_config = Qwen3TTSTokenizerV2Config.from_pretrained(codec_path)
    Qwen3TTSTokenizerV2Model.config_class = Qwen3TTSTokenizerV2Config
    codec = Qwen3TTSTokenizerV2Model(codec_config)
    from safetensors.torch import load_file as _st_load
    codec_state = _st_load(os.path.join(codec_path, "model.safetensors"), device="cpu")
    codec.load_state_dict(codec_state, strict=False)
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

    log(f"[breeze2] Model ready — {dtype_mode} on {device}")
    return bundle
