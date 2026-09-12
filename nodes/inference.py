"""
Boyo-Breeze2 — inference.py
Thin wrapper around the vendored runtime.py generation functions.
Includes a fixed build_generation_batch that correctly passes ref_codes=None
to the negative (unconditioned) branch when CFG is active with reference audio.
"""

import sys
import os
import torch
import numpy as np
from typing import Optional


def _ensure_vendor_on_path():
    pack_root = os.path.dirname(os.path.dirname(__file__))
    if pack_root not in sys.path:
        sys.path.insert(0, pack_root)


def _build_generation_batch_fixed(
    model, tokenizer, *, cond_segments, negative_segments, ref_codes, cfg_scale, device
):
    """
    Fixed version of build_generation_batch that passes ref_codes=None to the
    negative branch. The upstream version passes ref_codes to both branches,
    doubling audio_embeds_flat and causing a shape mismatch in merge_prompt.
    """
    from vendor.runtime import _to_branch, _left_pad, BranchInputs

    model_config = model.config

    cond = _to_branch(tokenizer, model_config, device, cond_segments, ref_codes)
    branches = [cond]

    if cfg_scale != 1.0 and negative_segments is not None:
        # Negative branch gets ref_codes=None — it's text-only conditioning
        neg = _to_branch(tokenizer, model_config, device, negative_segments, None)
        branches.append(neg)

    max_len = max(branch.input_ids.shape[1] for branch in branches)

    input_ids = torch.cat(
        [_left_pad(branch.input_ids, max_len, tokenizer.pad_token_id) for branch in branches], dim=0
    )
    attention_mask = torch.cat(
        [_left_pad(branch.attention_mask, max_len, 0) for branch in branches], dim=0
    )
    text_ids_mask = torch.cat(
        [_left_pad(branch.text_ids_mask, max_len, False) for branch in branches], dim=0
    )
    text_ids_len = torch.cat([branch.text_ids_len for branch in branches], dim=0)

    # Call merge_prompt per-branch to avoid audio token count mismatch.
    # The negative branch has no audio tokens in its prompt so passing
    # input_values=None for it is correct — text-only conditioning.
    embeds_list = []
    for i, branch in enumerate(branches):
        branch_input_ids = _left_pad(branch.input_ids, max_len, tokenizer.pad_token_id)
        branch_text_mask = _left_pad(branch.text_ids_mask, max_len, False)
        branch_text_len = branch.text_ids_len
        branch_values = branch.input_values  # None for negative branch
        branch_embeds = model.merge_prompt(
            branch_input_ids, branch_text_mask, branch_text_len, branch_values
        )
        embeds_list.append(branch_embeds)

    inputs_embeds = torch.cat(embeds_list, dim=0)
    base_positions = attention_mask.sum(dim=1).long()
    return inputs_embeds.contiguous(), attention_mask.contiguous(), base_positions, max_len


def run_inference(
    bundle: dict,
    text: str,
    ref_audio: Optional[np.ndarray],
    ref_text: Optional[str],
    instruction: Optional[str],
    cfg_scale: float = 1.0,
    temperature: float = 0.8,
    top_k: int = 50,
    max_new_tokens: int = 2048,
    seed: int = -1,
) -> np.ndarray:
    """
    Run Breeze TTS 2 inference via the vendored runtime.
    Returns: Generated audio as float32 numpy array at 24 kHz.
    """
    _ensure_vendor_on_path()

    from vendor.runtime import (
        GenerationParams,
        generate_codes,
        decode_codes,
        encode_reference_audio,
        fix_seed,
        design_segments,
        design_negative_segments,
        ref_segments,
    )
    from vendor.native import attention_runtime

    model     = bundle["model"]
    tokenizer = bundle["tokenizer"]
    codec     = bundle["codec"]
    device    = bundle["device"]
    attention = bundle["attention"]

    if seed != -1:
        fix_seed(seed)

    # Encode reference audio if provided
    ref_codes = None
    if ref_audio is not None:
        print(f"[Boyo-Breeze2] Encoding reference audio — {len(ref_audio)/24000:.2f}s")
        wav_tensor = torch.from_numpy(ref_audio).float()
        ref_codes = encode_reference_audio(codec, wav_tensor, sample_rate=24000)
        print(f"[Boyo-Breeze2] Reference encoded: {ref_codes.shape} frames")

    # Build prompt segments based on mode
    speaker = "S0"

    if ref_audio is not None and ref_text:
        if instruction:
            cond_segments = ref_segments(ref_text, text, instruction, speaker)
        else:
            cond_segments = ref_segments(ref_text, text, "Speak clearly and naturally.", speaker, with_instruction=False)
    elif instruction:
        cond_segments = design_segments(text, instruction, speaker)
    else:
        cond_segments = design_segments(text, "Speak clearly and naturally.", speaker)

    # Negative branch for CFG
    negative_segments = None
    if cfg_scale != 1.0:
        negative_segments = design_negative_segments(text=text, speaker=speaker)

    # Build generation batch — use fixed version to handle ref_codes correctly
    print("[Boyo-Breeze2] Building generation batch...")
    inputs_embeds, attention_mask, base_positions, prefill_len = _build_generation_batch_fixed(
        model,
        tokenizer,
        cond_segments=cond_segments,
        negative_segments=negative_segments,
        ref_codes=ref_codes,
        cfg_scale=cfg_scale,
        device=device,
    )

    params = GenerationParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=1.0,
        repetition_penalty=1.1,
        depth_temperature=temperature,
        depth_top_k=top_k,
        depth_top_p=1.0,
    )

    print(f"[Boyo-Breeze2] Generating... (temp={temperature}, top_k={top_k}, cfg={cfg_scale})")

    with attention_runtime(attention):
        codes = generate_codes(
            model,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            base_positions=base_positions,
            prefill_len=prefill_len,
            cfg_scale=cfg_scale,
            params=params,
            decode_mode="eager",
        )

    print("[Boyo-Breeze2] Decoding audio...")
    waveform = decode_codes(codec, codes)

    duration = len(waveform) / 24000
    print(f"[Boyo-Breeze2] Generated {duration:.2f}s of audio.")

    return waveform.numpy()
