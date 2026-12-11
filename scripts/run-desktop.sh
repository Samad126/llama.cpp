#!/usr/bin/env bash
# run-tuned.sh for daily use with a browser and an IDE open (about 6 GB of RAM available instead of 10+).
#   scripts/run-desktop.sh <model.gguf> [extra llama-server flags...]   (same env overrides as run-tuned.sh)
# Qwen4 MoE: the experts cannot be pinned, so they are mmap'd (LOAD=mmap) and the RAM check is skipped.
#   The kernel moves idle browser/IDE pages to swap to keep the experts cached; switching back to them can lag for a moment.
#   MODE defaults to chat (16k context): the larger GPU expert cache cuts disk reads from ~160 to ~13 per token.
#   Measured with Firefox + VSCodium open: chat 16k 62.6 tok/s, code 32k 47.0 tok/s (bench/results/desktop.csv).
#   A memory cap (systemd MemoryHigh) that keeps the apps out of swap was measured and rejected: 17-23 tok/s.
# Other models (9B, 4B) need little RAM: run-tuned.sh already sizes them from what is free, so nothing changes.
set -euo pipefail
if [[ $# -eq 0 || "$1" == -h || "$1" == --help ]]; then sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p}' "$0"; exit 0; fi
case "$(basename "$1")" in
  *Qwen4*A3B*)
    export LOAD="${LOAD:-mmap}" MODE="${MODE:-chat}" RAM_GUARD="${RAM_GUARD:-off}"
    case "$1" in *IQ2_XXS*) echo "note: IQ2_XXS has larger experts than IQ1_S, so in mmap mode it reads more from disk and runs slower" >&2 ;; esac ;;
esac
exec "$(dirname "$(readlink -f "$0")")/run-tuned.sh" "$@"
