# Boyo-Breeze2

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/E1E01W3X6E)

A ComfyUI custom node pack for **Breeze TTS 2** by BreezeBlue AI — the open-weight TTS model that actually does accents properly.

Voice Clone, Voice Design, and Voice Direction. Welsh, Geordie, Yorkshire, drunk Eastenders, Brian Blessed-adjacent booming baritones. All working. No malware, no PowerShell scripts, no ZIP files from dodgy links. Just a clean node pack from a contributor you can trust.

---

## Why this exists

When Breeze TTS 2 dropped, the ComfyUI node space immediately filled up with malware-laden repos pointing at ZIP downloads with BAT and PowerShell installers. This is the safe alternative — open source, no surprises, vendor-audited dependencies.

---

## What it does

**Voice Design** — describe a voice in plain English and the model synthesises it from scratch. No reference audio needed. A Yorkshire woman in her forties. A booming theatrical baritone. A drunk Eastender. Whatever you describe, it attempts.

**Voice Clone** — provide a reference audio clip and its transcript, and the model speaks new text in that voice. Works best with 5–15 seconds of clean reference audio.

**Voice Direction** — clone a voice from reference audio AND steer the delivery via instruction. Same voice, different performance. Exhausted resignation. Barely contained excitement. Trying very hard to sound sober.

---

## Vocal events

Inline in your text field:

| English | Effect |
|---|---|
| `(laugh)` | Laughter |
| `(cough)` | Cough |
| `(clears throat)` | Throat clear |
| `(sigh)` | Sigh |

Chinese equivalents: `[笑]` `[咳嗽]` `[清嗓子]` `[叹气]`

The real expressive power is in the **instruction field** — describe the emotional delivery in plain English rather than relying on the short event list.

---

## Requirements

- ComfyUI on Windows
- Python 3.10+
- PyTorch 2.9+ with CUDA (CPU works but is extremely slow)
- **transformers 4.51+** — must be at least 4.51 for Qwen3 support. Stay below 5.x if you have nodes that depend on 4.x.
- 8GB VRAM minimum, 12GB recommended for the int8-hybrid checkpoint

The node pack installs its own minimal dependencies and will not touch your torch, torchaudio, transformers, or diffusers versions.

---

## Installation

Clone into your ComfyUI custom_nodes directory:

```
git clone https://github.com/dragonDiffusionUK/Boyo-Breeze2 custom_nodes/Boyo-Breeze2
```

Copy the three vendor files from [Saganaki22/ComfyUI-Breeze-TTS-2](https://github.com/Saganaki22/ComfyUI-Breeze-TTS-2) into `vendor/`:

```
vendor/native.py
vendor/runtime.py
vendor/int8.py
```

Restart ComfyUI. The Load Model node will download the checkpoint automatically on first run (~5.2 GB) into `ComfyUI/models/breezetts2/`.

---

## Model

The default checkpoint is `Breeze-TTS-2-int8-hybrid.safetensors` — INT8 quantised with bf16-level quality at roughly 27% less VRAM than the full bf16 weights. Downloaded automatically from [drbaph/Breeze-TTS-2-comfyui](https://huggingface.co/drbaph/Breeze-TTS-2-comfyui) on HuggingFace.

Available checkpoints in the loader dropdown:

| Checkpoint | VRAM | Notes |
|---|---|---|
| int8-hybrid | ~7.5 GB | Recommended |
| bf16 | ~10 GB | Fastest, most VRAM |
| int8-convrot | ~5.5 GB | Smallest |
| int8-text-encoder | ~8 GB | Conservative INT8 |

---

## Workflow tips

**Baking a voice** — Voice Design output changes accent with every seed. Fix your seed, use a pangram as the text, save that audio. Then use Voice Clone with the saved pangram as reference for consistent results in subsequent generations.

Good pangram for voice baking:
```
How vexingly quick daft zebras jump. Pack my box with five dozen liquor jugs. The five boxing wizards jump quickly.
```

**Getting non-American accents** — be explicit and specific in the instruction. Include region, age, class markers, speech characteristics. "A Yorkshire woman in her forties from Leeds, flat northern vowels, direct delivery, calls everyone love" works better than "British woman".

**Voice Direction** — the instruction steers delivery, the reference audio provides identity. Use cfg_scale 4.0–6.0 for stronger instruction following.

**Whisper integration** — connect BoyoWhisper nodes to auto-transcribe reference audio rather than typing the transcript manually.

---

## Nodes

| Node | Inputs | Output |
|---|---|---|
| 🌬️ Load Model | checkpoint, dtype, attention, download | BREEZE2_MODEL |
| 🎙️ Voice Clone | model, audio, ref_text, text | AUDIO, info |
| 🎨 Voice Design | model, text, instruction | AUDIO, info |
| 🎛️ Voice Direction | model, audio, ref_text, text, instruction | AUDIO, info |
| 🔊 Load Audio | audio_file | AUDIO, info |
| 💾 Save Audio | audio, filename_prefix | saved_path |
| 👂 Preview Audio | audio | AUDIO |

---

## Credits

- **BreezeBlue AI** — Breeze TTS 2 model and inference code ([Apache-2.0](https://github.com/breezeblue-ai/breeze-tts))
- **Saganaki22** — ComfyUI integration architecture, vendor codec and runtime ([Apache-2.0](https://github.com/Saganaki22/ComfyUI-Breeze-TTS-2))
- **Alibaba Qwen Team** — Qwen3-TTS audio tokeniser ([Apache-2.0](https://github.com/Qwen/Qwen3-TTS))
- **drbaph** — INT8 quantised ComfyUI-ready weights on HuggingFace
- **Dragon Diffusion UK / Andrew Baines** — this node pack

Model weights are non-commercial use only. See [BreezeBlue AI](https://github.com/breezeblue-ai/breeze-tts) for licence details.

---

## Support

If this saves you from downloading malware, consider buying me a coffee.

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/E1E01W3X6E)
