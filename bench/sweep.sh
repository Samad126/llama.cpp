#!/usr/bin/env bash
# Run bench/session_bench.py for each line of a config file, in order.
#   bench/sweep.sh <configs.txt> <results.csv> [quick|full]
# Config line: label | model path | server flags | optional env (K=V K=V)   ('#' lines are skipped)
set -uo pipefail
cd "$(dirname "$0")/.."
CFG="$1"; CSV="$2"; SUITE="${3:-quick}"
while IFS='|' read -r label model flags envs; do
  label="$(echo "$label" | xargs)"; [[ -z "$label" || "$label" == \#* ]] && continue
  model="$(eval echo "$(echo "$model" | xargs)")"; flags="${flags//\~/$HOME}"
  envargs=()
  for kv in $envs; do envargs+=(--env "$kv"); done
  # shellcheck disable=SC2086
  timeout 1800 python3 bench/session_bench.py --label "$label" --model "$model" --suite "$SUITE" --csv "$CSV" "${envargs[@]}" -- $flags \
    || echo "$label: exit $?"
done < "$CFG"
echo SWEEP_DONE
