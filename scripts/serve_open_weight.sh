#!/usr/bin/env bash
# Serve one open-weight model on the OpenAI-compatible endpoint the configs
# expect, with the flags the reported runs used.
#
#   scripts/serve_open_weight.sh qwen3_32b
#   scripts/serve_open_weight.sh gemma4_31b
#
# Both models are served at bf16 under eight-way tensor parallelism with a
# 32,768-token context, and both are left in their family's default thinking
# mode, which is what the paper reports. The two need different vLLM versions;
# see the open-weight section of the README for the environments.
set -euo pipefail

# Prefixed names, because the configs point at a fixed port and a stray PORT
# in the environment would silently serve somewhere the runs cannot reach.
MODEL="${1:?usage: serve_open_weight.sh <qwen3_32b|gemma4_31b>}"
VLLM_MODEL_DIR="${VLLM_MODEL_DIR:-/tmp/models}"
VLLM_BIN="${VLLM_BIN:-vllm}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_TP="${VLLM_TP:-8}"

case "$MODEL" in
  qwen3_32b)
    WEIGHTS="$VLLM_MODEL_DIR/Qwen3-32B"
    SERVED="Qwen3-32B"
    # Qwen3 emits Hermes-style tool calls; its chat template enables thinking
    # unless told otherwise, so no template override is passed.
    EXTRA=(--tool-call-parser hermes)
    ;;
  gemma4_31b)
    WEIGHTS="$VLLM_MODEL_DIR/Gemma-4-31B-it"
    SERVED="Gemma-4-31B-it"
    # Gemma 4 is multimodal, and vLLM derives the encoder cache budget from
    # --max-num-batched-tokens; the default overruns device memory at TP=8
    # before the server finishes starting.
    EXTRA=(
      --tool-call-parser gemma4
      --reasoning-parser gemma4
      --max-num-batched-tokens 4096
      --default-chat-template-kwargs '{"enable_thinking":true}'
    )
    ;;
  *)
    echo "unknown model: $MODEL (expected qwen3_32b or gemma4_31b)" >&2
    exit 2
    ;;
esac

exec "$VLLM_BIN" serve "$WEIGHTS" \
  --served-model-name "$SERVED" \
  --host 127.0.0.1 \
  --port "$VLLM_PORT" \
  --tensor-parallel-size "$VLLM_TP" \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  "${EXTRA[@]}"
