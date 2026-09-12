"""
Boyo-Breeze2 — clone_node.py
Voice Clone: clone a speaker from reference audio + exact transcript.
CFG 1.0 — no instruction steering, pure identity preservation.

Vocal events work inline in the text:
  English: (laugh) (cough) (clears throat) (sigh)
  Chinese: [笑] [咳嗽] [清嗓子] [叹气]
"""

import torch
import numpy as np
from .audio_node import (
    comfy_audio_to_numpy,
    numpy_to_comfy_audio,
    resample_if_needed,
    stitch_audio,
)
from .inference import run_inference


class BoyoBreeze2VoiceClone:
    """
    Clone a voice from a reference audio clip and its exact transcript.

    For best results:
    - Reference audio should be 5–15 seconds of clean speech
    - ref_text must match what is actually spoken in the reference audio exactly
    - Vocal events like (laugh) or (sigh) go inline in the text field
    """

    CATEGORY = "Boyo-Breeze2"
    FUNCTION = "voice_clone"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "info")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model":    ("BREEZE2_MODEL", {}),
                "audio":    ("AUDIO", {
                    "tooltip": "Reference audio. Use Boyo Breeze2 Load Audio node.",
                }),
                "ref_text": ("STRING", {
                    "multiline": True,
                    "default": "This is the exact transcript of the reference audio.",
                    "tooltip": "Exact transcript of the reference audio. "
                               "Must match what is spoken — do not paraphrase.",
                }),
                "text": ("STRING", {
                    "multiline": True,
                    "default": "(sigh) It is good to hear your voice again.",
                    "tooltip": "The text to speak. "
                               "Inline vocal events: (laugh) (cough) (clears throat) (sigh)",
                }),
            },
            "optional": {
                "seed": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2**31 - 1,
                    "tooltip": "-1 for random. Fix the seed to reproduce a generation.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.1,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Sampling temperature. Lower = more consistent, higher = more varied.",
                }),
                "top_k": ("INT", {
                    "default": 50,
                    "min": 1,
                    "max": 200,
                    "tooltip": "Top-k sampling. 50 is a solid default.",
                }),
                "max_new_tokens": ("INT", {
                    "default": 2048,
                    "min": 256,
                    "max": 8192,
                    "step": 256,
                    "tooltip": "Maximum tokens to generate. "
                               "Longer text needs more tokens.",
                }),
                "stitch_reference": (["generated_only", "ref_then_generated", "generated_then_ref"], {
                    "default": "generated_only",
                    "tooltip": "Optionally prepend or append the reference clip to the output. "
                               "Useful for checking clone quality or lip-sync workflows.",
                }),
            },
        }

    def voice_clone(
        self,
        model: dict,
        audio: dict,
        ref_text: str,
        text: str,
        seed: int = -1,
        temperature: float = 0.8,
        top_k: int = 50,
        max_new_tokens: int = 2048,
        stitch_reference: str = "generated_only",
    ):
        if not text.strip():
            raise ValueError("[Boyo-Breeze2] Text cannot be empty.")
        if not ref_text.strip():
            raise ValueError("[Boyo-Breeze2] ref_text cannot be empty for voice cloning.")

        ref_np, ref_sr = comfy_audio_to_numpy(audio)
        if ref_sr != 24000:
            ref_np = resample_if_needed(ref_np, ref_sr, 24000)

        gen_np = run_inference(
            bundle=model,
            text=text,
            ref_audio=ref_np,
            ref_text=ref_text,
            instruction=None,
            cfg_scale=1.0,
            temperature=temperature,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )

        output_np = stitch_audio(ref_np, gen_np, stitch_reference)
        duration = len(gen_np) / 24000
        info = f"Voice Clone | {duration:.2f}s | seed={seed} | temp={temperature}"

        return (numpy_to_comfy_audio(output_np, 24000), info)


NODE_CLASS_MAPPINGS = {
    "BoyoBreeze2VoiceClone": BoyoBreeze2VoiceClone,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BoyoBreeze2VoiceClone": "Boyo Breeze2 🎙️ Voice Clone",
}
