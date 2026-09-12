"""
Boyo-Breeze2 — direction_node.py
Voice Direction: clone a voice from reference audio while steering
the delivery via a natural language instruction.

Identity comes from the reference audio.
Tone, emotion, pace, and style come from the instruction.

This is the power node — clone someone's voice but tell it
how to perform. Angry reading. Whispering. Excited delivery.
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


class BoyoBreeze2VoiceDirection:
    """
    Clone a voice AND direct its performance.

    Voice identity → from reference audio + ref_text
    Delivery style → from instruction (tone, emotion, pace, energy)

    Examples of instructions:
      "Speak slowly with a restrained, serious tone."
      "Read this with barely contained excitement."
      "Whisper as if sharing a secret."
      "Perform this with theatrical Welsh drama."
    """

    CATEGORY = "Boyo-Breeze2"
    FUNCTION = "voice_direction"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "info")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model":       ("BREEZE2_MODEL", {}),
                "audio":       ("AUDIO", {
                    "tooltip": "Reference audio for voice identity.",
                }),
                "ref_text":    ("STRING", {
                    "multiline": True,
                    "default": "This is the exact transcript of the reference audio.",
                    "tooltip": "Exact transcript of the reference audio.",
                }),
                "text":        ("STRING", {
                    "multiline": True,
                    "default": "(clears throat) We need to discuss what happened.",
                    "tooltip": "The text to speak. "
                               "Inline vocal events: (laugh) (cough) (clears throat) (sigh)",
                }),
                "instruction": ("STRING", {
                    "multiline": True,
                    "default": "Speak slowly with a restrained, serious tone.",
                    "tooltip": "How to deliver the speech. "
                               "Describe tone, emotion, pace, energy, style. "
                               "Match language to the text language.",
                }),
            },
            "optional": {
                "cfg_scale": ("FLOAT", {
                    "default": 4.0,
                    "min": 1.0,
                    "max": 10.0,
                    "step": 0.5,
                    "tooltip": "Higher = follows instruction more strictly. 4.0 recommended.",
                }),
                "seed": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2**31 - 1,
                }),
                "temperature": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.1,
                    "max": 2.0,
                    "step": 0.05,
                }),
                "top_k": ("INT", {
                    "default": 50,
                    "min": 1,
                    "max": 200,
                }),
                "max_new_tokens": ("INT", {
                    "default": 2048,
                    "min": 256,
                    "max": 8192,
                    "step": 256,
                }),
                "stitch_reference": (
                    ["generated_only", "ref_then_generated", "generated_then_ref"],
                    {
                        "default": "generated_only",
                        "tooltip": "Optionally attach the reference clip to the output.",
                    },
                ),
            },
        }

    def voice_direction(
        self,
        model: dict,
        audio: dict,
        ref_text: str,
        text: str,
        instruction: str,
        cfg_scale: float = 4.0,
        seed: int = -1,
        temperature: float = 0.8,
        top_k: int = 50,
        max_new_tokens: int = 2048,
        stitch_reference: str = "generated_only",
    ):
        if not text.strip():
            raise ValueError("[Boyo-Breeze2] Text cannot be empty.")
        if not ref_text.strip():
            raise ValueError("[Boyo-Breeze2] ref_text cannot be empty.")
        if not instruction.strip():
            raise ValueError(
                "[Boyo-Breeze2] Instruction cannot be empty for voice direction. "
                "Describe how to deliver the speech."
            )

        ref_np, ref_sr = comfy_audio_to_numpy(audio)
        if ref_sr != 24000:
            ref_np = resample_if_needed(ref_np, ref_sr, 24000)

        gen_np = run_inference(
            bundle=model,
            text=text,
            ref_audio=ref_np,
            ref_text=ref_text,
            instruction=instruction,
            cfg_scale=cfg_scale,
            temperature=temperature,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )

        output_np = stitch_audio(ref_np, gen_np, stitch_reference)
        duration = len(gen_np) / 24000
        info = (
            f"Voice Direction | {duration:.2f}s | "
            f"cfg={cfg_scale} | seed={seed}"
        )

        return (numpy_to_comfy_audio(output_np, 24000), info)


NODE_CLASS_MAPPINGS = {
    "BoyoBreeze2VoiceDirection": BoyoBreeze2VoiceDirection,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BoyoBreeze2VoiceDirection": "Boyo Breeze2 🎛️ Voice Direction",
}
