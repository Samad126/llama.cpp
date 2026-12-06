#!/usr/bin/env bash
# Benchmark and stress-test every shipped preset exactly as scripts/run-tuned.sh launches it.
#   bench/verify_presets.sh <results.csv> <model.gguf>...      (each model in MODE=code and MODE=chat)
set -uo pipefail
cd "$(dirname "$0")/.."
CSV="$1"; shift
for m in "$@"; do
  for mode in code chat; do
    label="preset_$(basename "$m" .gguf | cut -c1-28)_$mode"
    suite=full; [[ $mode == chat ]] && suite=quick
    MODE=$mode python3 bench/session_bench.py --preset --label "$label" --model "$m" --suite $suite --csv "$CSV" || echo "$label: bench exit $?"
    MODE=$mode python3 bench/stress.py --preset "stress_$label" "$m" | tail -1
  done
done
echo VERIFY_DONE
