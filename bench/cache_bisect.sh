#!/usr/bin/env bash
# Find the largest --moe-cache-mib that passes bench/stress.py for a launch preset.
#   bench/cache_bisect.sh <label> <model> <lo_mib> <hi_mib> <step_mib> -- <server flags without --moe-cache-mib>
# lo must pass; prints every probe with its peak VRAM, then "MAX_PASS <mib>".
set -uo pipefail
cd "$(dirname "$0")/.."
label="$1"; model="$2"; lo="$3"; hi="$4"; step="$5"; shift 5; [[ "${1:-}" == "--" ]] && shift
probe() {
  local c="$1" out; shift
  out=$(timeout 1500 python3 bench/stress.py --launch "${label}_c$c" "$model" -- "$@" --moe-cache-mib "$c" 2>&1 | tail -1)
  echo "  cache=$c -> $out" >&2
  [[ "$out" == *": PASS "* ]]
}
if ! probe "$lo" "$@"; then echo "MAX_PASS none (lo=$lo fails)"; exit 1; fi
while (( hi - lo > step )); do
  mid=$(( (lo + hi) / 2 / step * step ))
  (( mid <= lo )) && mid=$(( lo + step ))
  if probe "$mid" "$@"; then lo=$mid; else hi=$mid; fi
done
echo "MAX_PASS $lo"
