#!/usr/bin/env bash
# Boyo-Breeze2 — standalone setup for voicegen.py (no ComfyUI).
# Creates .venv, installs tested deps, and optionally pre-downloads the model.
#
#   ./setup.sh                 # venv + deps
#   ./setup.sh --download      # ...and fetch the int8-hybrid checkpoint (~5.2 GB)
#   CHECKPOINT=Breeze-TTS-2-bf16.safetensors ./setup.sh --download
set -euo pipefail

cd "$(dirname "$0")"
VENV=.venv
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
MODEL_DIR=${BREEZE2_MODEL_DIR:-$HOME/.cache/breezetts2}
CHECKPOINT=${CHECKPOINT:-Breeze-TTS-2-int8-hybrid.safetensors}
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}   # CUDA wheels are big

if command -v uv >/dev/null; then
    [ -d "$VENV" ] || uv venv "$VENV" -p 3.12
    PIP=(uv pip install -p "$VENV/bin/python")
else
    [ -d "$VENV" ] || python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    PIP=("$VENV/bin/pip" install)
fi

echo "==> Installing torch from $TORCH_INDEX"
"${PIP[@]}" torch==2.9.1 torchaudio==2.9.1 --index-url "$TORCH_INDEX"
echo "==> Installing remaining deps"
"${PIP[@]}" -r requirements.txt

"$VENV/bin/python" - <<'EOF'
import torch, transformers
ok = torch.cuda.is_available()
print(f"torch {torch.__version__} | transformers {transformers.__version__} | CUDA: {ok}")
if ok:
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: CUDA not available — generation will run on CPU (minutes per sentence).")
EOF

if [[ "${1:-}" == "--download" ]]; then
    echo "==> Downloading $CHECKPOINT to $MODEL_DIR"
    MODEL_DIR="$MODEL_DIR" CHECKPOINT="$CHECKPOINT" "$VENV/bin/python" - <<'EOF'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="drbaph/Breeze-TTS-2-comfyui",
    local_dir=os.environ["MODEL_DIR"],
    allow_patterns=["config.json", "generation_config.json", "tokenizer.json",
                    "tokenizer_config.json", "special_tokens_map.json",
                    "audio_tokenizer/*", os.environ["CHECKPOINT"]],
)
EOF
fi

echo
echo "Done. Try:"
echo "  $VENV/bin/python voicegen.py --description \"Yorkshire lass in her 50s, forty a day\" --text \"Heyho luv.\""
