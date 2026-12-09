#!/usr/bin/env bash
set -euo pipefail

model_path="${LLAMA_CPP_MODEL:-${HOME}/AI-Models/NepRAG/nepaligpt-2.0-q4_k_m.gguf}"
port="${LLAMA_CPP_PORT:-9931}"
gpu_layers="${LLAMA_CPP_GPU_LAYERS:-12}"
threads="${LLAMA_CPP_THREADS:-6}"

if ! command -v llama-server >/dev/null 2>&1; then
  echo "llama-server was not found in PATH." >&2
  exit 1
fi
if [[ ! -r "$model_path" ]]; then
  echo "NepaliGPT GGUF is not readable: $model_path" >&2
  exit 1
fi
if command -v ss >/dev/null 2>&1 && ss -ltnH "sport = :$port" | grep -q .; then
  echo "Port $port is already in use; refusing to start a duplicate llama-server." >&2
  exit 1
fi

exec llama-server \
  -m "$model_path" \
  --host 127.0.0.1 \
  --port "$port" \
  --ctx-size 2048 \
  --parallel 1 \
  --gpu-layers "$gpu_layers" \
  --batch-size 64 \
  --ubatch-size 16 \
  --threads "$threads"
