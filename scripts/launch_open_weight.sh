#!/usr/bin/env bash
# Launch the three diagnostic cells for one open-weight model against the local
# vLLM server, each sharded across processes.
#
#   scripts/launch_open_weight.sh qwen3_32b            # books
#   scripts/launch_open_weight.sh gemma4_31b amazon    # products
#
# The shards only write prediction caches. Score a cell after its shards exit
# by running the same config once without --num-shards; that pass reads the
# merged caches and issues no further model calls.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=".:../AgentRecBench"
# The local server ignores the key, but the OpenAI client requires one.
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
mkdir -p logs

MODEL="${1:?usage: launch_open_weight.sh <qwen3_32b|gemma4_31b> [goodreads|amazon]}"
CATALOG="${2:-goodreads}"
SHARDS="${SHARDS:-8}"

case "$CATALOG" in
  goodreads) PREFIX="" ;;
  amazon) PREFIX="amazon_" ;;
  *)
    echo "unknown catalog: $CATALOG (expected goodreads or amazon)" >&2
    exit 2
    ;;
esac

JOBS=(
  "hybrid:configs/${PREFIX}${MODEL}_test900.json"
  "e2e:configs/${PREFIX}${MODEL}_e2e_test900.json"
  "goldspec:configs/${PREFIX}${MODEL}_goldspec_test900.json"
)

for job in "${JOBS[@]}"; do
  IFS=: read -r tag config <<<"$job"
  for ((i = 0; i < SHARDS; i++)); do
    nohup python3 -u -m mosaicrec.experiments.run_suite \
      --config "$config" --num-shards "$SHARDS" --shard "$i" \
      > "logs/${PREFIX}${MODEL}_${tag}.shard${i}.log" 2>&1 &
  done
  echo "launched ${PREFIX}${MODEL}/${tag}: ${SHARDS} shards"
done
