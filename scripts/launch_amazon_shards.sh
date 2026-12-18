#!/usr/bin/env bash
# Launch the Amazon LLM sweeps as sharded workers.
#
# Every task is an API round trip, so the sweep is latency-bound rather than
# CPU-bound and splitting a run across workers buys close to linear speedup.
# Shard counts are proportional to each run's measured seconds-per-task so all
# runs land at roughly the same time.
#
#   OPENAI_API_KEY=... scripts/launch_amazon_shards.sh [4o|mini|sol ...]
#
# OPENAI_API_KEY_4O and OPENAI_API_KEY_SOL optionally give the GPT-4o and the
# reasoning-model runs separate keys, so their rate limits do not compete.
#
# Once every shard has finished, score each suite with an unsharded pass, which
# reads the merged shard caches and issues no further model calls:
#
#   python -m mosaicrec.experiments.run_suite --config configs/amazon_<...>.json
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=".:../AgentRecBench"
mkdir -p logs

KEY_4O="${OPENAI_API_KEY_4O:-${OPENAI_API_KEY:-}}"
KEY_SOL="${OPENAI_API_KEY_SOL:-${OPENAI_API_KEY:-}}"
: "${KEY_4O:?set OPENAI_API_KEY (or OPENAI_API_KEY_4O)}"
: "${KEY_SOL:?set OPENAI_API_KEY (or OPENAI_API_KEY_SOL)}"

# suite_tag:config_suffix:shards:key
#
# With two keys, the mini runs share the GPT-4o key so the reasoning-model key
# keeps its full rate limit.
JOBS=(
  "4o:hybrid:2:$KEY_4O"
  "4o:goldspec:3:$KEY_4O"
  "4o:e2e:4:$KEY_4O"
  "sol:hybrid:4:$KEY_SOL"
  "sol:goldspec:5:$KEY_SOL"
  "sol:e2e:6:$KEY_SOL"
  "mini:hybrid:3:$KEY_4O"
  "mini:goldspec:3:$KEY_4O"
  "mini:e2e:4:$KEY_4O"
)

# Optional arguments restrict the launch to those model tags, so a tag can be
# added to an already-running sweep without relaunching the rest.
WANTED=("$@")

want() {
  [ ${#WANTED[@]} -eq 0 ] && return 0
  for w in "${WANTED[@]}"; do [ "$w" = "$1" ] && return 0; done
  return 1
}

total=0
for job in "${JOBS[@]}"; do
  IFS=: read -r tag suffix shards key <<<"$job"
  want "$tag" || continue
  case "$tag" in
    4o)   config="configs/amazon_main_test900_${suffix}.json" ;;
    sol)  config="configs/amazon_sol_test900_${suffix}.json" ;;
    mini) config="configs/amazon_mini_test900_${suffix}.json" ;;
  esac
  for ((i = 0; i < shards; i++)); do
    OPENAI_API_KEY="$key" nohup python3 -u -m mosaicrec.experiments.run_suite \
      --config "$config" --num-shards "$shards" --shard "$i" \
      > "logs/amazon_${tag}_${suffix}.shard${i}.log" 2>&1 &
    total=$((total + 1))
    sleep 1
  done
  echo "launched ${tag}/${suffix}: ${shards} shards"
done
echo "total workers: ${total}"
