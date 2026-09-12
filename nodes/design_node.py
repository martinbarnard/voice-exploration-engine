"""
Boyo-Breeze2 — design_node.py
Voice Design: create a voice from a natural language description.
No reference audio required — the model synthesises a voice matching
your instruction from scratch.

Match the instruction language to the text language.
Use cfg_scale 4.0 for stronger instruction following.

Examples:
  "A warm, thoughtful young woman with a clear voice and calm delivery."
  "A gruff older man with a slight Welsh accent and dry wit."
  "An excited child describing their favourite toy."
"""

import torch
import numpy as np
from .audio_node import numpy_to_comfy_audio
from .inference import run_inference


class BoyoBreeze2VoiceDesign:
    """
    Generate speech from a text description of the voice you want.
    No reference audio needed — describe the voice in plain English.

    The instruction shapes timbre, age, accent, energy, and delivery.
    Higher cfg_scale makes the model follow the instruction more strictly.
    """

    CATEGORY = "Boyo-Breeze2"
    FUNCTION = "voice_design"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "info")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("BREEZE2_MODEL", {}),
                "text": ("STRING", {
                    "multiline": True,
                    "default": "(sigh) Welcome aboard. Your journey begins now.",
                    "tooltip": "The text to speak. "
                               "Inline vocal events: (laugh) (cough) (clears throat) (sigh)",
                }),
                "instruction": ("STRING", {
                    "multiline": True,
                    "default": "A warm, thoughtful voice with a calm and measured delivery.",
                    "tooltip": "Natural language description of the voice. "
                               "Describe timbre, age, accent, energy, emotion, pace. "
                               "Match the language of this instruction to the language of the text.",
                }),
            },
            "optional": {
                "cfg_scale": ("FLOAT", {
                    "default": 4.0,
                    "min": 1.0,
                    "max": 10.0,
                    "step": 0.5,
                    "tooltip": "Classifier-free guidance scale. "
                               "Higher = follows instruction more strictly. "
                               "4.0 is recommended for voice design.",
                }),
                "seed": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2**31 - 1,
                    "tooltip": "-1 for random. Fix to reproduce a voice.",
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
            },
        }

    def voice_design(
        self,
        model: dict,
        text: str,
        instruction: str,
        cfg_scale: float = 4.0,
        seed: int = -1,
        temperature: float = 0.8,
        top_k: int = 50,
        max_new_tokens: int = 2048,
    ):
        if not text.strip():
            raise ValueError("[Boyo-Breeze2] Text cannot be empty.")
        if not instruction.strip():
            raise ValueError(
                "[Boyo-Breeze2] Instruction cannot be empty for voice design. "
                "Describe the voice you want."
            )

        gen_np = run_inference(
            bundle=model,
            text=text,
            ref_audio=None,
            ref_text=None,
            instruction=instruction,
            cfg_scale=cfg_scale,
            temperature=temperature,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )

        duration = len(gen_np) / 24000
        info = (
            f"Voice Design | {duration:.2f}s | cfg={cfg_scale} | seed={seed}"
        )

        return (numpy_to_comfy_audio(gen_np, 24000), info)


NODE_CLASS_MAPPINGS = {
    "BoyoBreeze2VoiceDesign": BoyoBreeze2VoiceDesign,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BoyoBreeze2VoiceDesign": "Boyo Breeze2 🎨 Voice Design",
}
