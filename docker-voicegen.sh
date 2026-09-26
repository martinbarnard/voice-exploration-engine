#!/usr/bin/env bash
# One-shot voicegen.py run in the boyo-breeze2 container (loads the model each run).
# For repeated use, run the server instead (docker compose up -d) and use
# voicegen.py --server http://localhost:8000 ...
# Models are cached in $BREEZE2_MODEL_DIR (default ~/.cache/breezetts2), output
# lands in the current directory. Paths given to --ref-audio / -o must be
# relative to the current directory (it is mounted at /out).
#
#   ./docker-voicegen.sh --description "Drunk Eastender" --text "Alright darlin'"
#   NO_GPU=1 ./docker-voicegen.sh ...     # CPU only
set -euo pipefail

IMAGE=${IMAGE:-boyo-breeze2}
MODEL_DIR=${BREEZE2_MODEL_DIR:-$HOME/.cache/breezetts2}
CACHE_DIR=${BREEZE2_CACHE_DIR:-$HOME/.cache/boyo-breeze2-docker}   # triton kernel cache
mkdir -p "$MODEL_DIR" "$CACHE_DIR"

GPU_ARGS=(--gpus all)
[[ -n "${NO_GPU:-}" ]] && GPU_ARGS=()
TTY_ARGS=()
[[ -t 0 && -t 1 ]] && TTY_ARGS=(-it)

exec docker run --rm "${TTY_ARGS[@]}" "${GPU_ARGS[@]}" \
    --user "$(id -u):$(id -g)" \
    -v /etc/localtime:/etc/localtime:ro \
    -v "$MODEL_DIR:/models" \
    -v "$CACHE_DIR:/tmp/.triton" \
    -v "$PWD:/out" \
    --entrypoint python \
    "$IMAGE" /app/voicegen.py "$@"
