#!/usr/bin/env bash
# Launch llama-server with the settings that benchmarked best on i7-12650H + RTX 3060 Mobile (6 GB, 70 W cap, 16 GB RAM).
#   scripts/run-tuned.sh <model-with-MTP.gguf> [extra llama-server flags...]
# Env: PROFILE=auto|moe35|dense9|small  (auto picks from the file name)
#      MODE=speed (default) | lowmem    (lowmem = quantized KV cache, ~2x context per GB, tiny quality cost; small profile only)
#      CTX=32768 (small) / 16384 (moe35, dense9: VRAM is the limit there)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?usage: run-tuned.sh <model.gguf> [flags]}"; shift
PROFILE="${PROFILE:-auto}"
if [[ "$PROFILE" == auto ]]; then
  case "$(basename "$MODEL")" in
    *35B-A3B*) PROFILE=moe35 ;;
    *9B*)      PROFILE=dense9 ;;
    *)         PROFILE=small ;;
  esac
fi

# Common: flash attention, MTP drafting of 2 tokens (3 is slower: acceptance falls), one slot (each extra slot costs VRAM).
COMMON=(-m "$MODEL" -fa on --parallel 1 --spec-draft-n-max 2)
case "$PROFILE" in
  moe35)   # 35B-A3B MoE: all experts in host RAM, ~2 GB of VRAM used as an expert cache, CPU computes half of the misses.
           # Measured ~47-55 tok/s vs ~32 for the best plain upstream setup. 2300 benchmarks ~3% faster but CRASHES on a 3k-token prompt (CUDA OOM at runtime);
           # 2000 passes bench/stress.py (3k and 10k prompts) with ~650 MiB VRAM headroom.
    CTX="${CTX:-16384}"
    FLAGS=("${COMMON[@]}" --spec-type draft-mtp -ngl 99 -ncmoe 40 -ub 1024 -c "$CTX" -t 8 -tb 8
           --moe-cache-mib "${MOE_CACHE_MIB:-2000}" --moe-cache-cpu-share 0.5) ;;
  dense9)  # 9B dense Q4_K_M (5.5 GiB): full offload does not fit in 6 GB with context + MTP head, 31 of the layers fit.
    CTX="${CTX:-8192}"
    FLAGS=("${COMMON[@]}" --spec-type draft-mtp -ngl 31 -ub 512 -c "$CTX" -t 8 -tb 8) ;;
  small)   # models that fit fully on the GPU (e.g. 4B). Adds ngram-mod (free for code/prose, large gain on copy-heavy edits).
    CTX="${CTX:-32768}"
    FLAGS=("${COMMON[@]}" -ngl 99 -ub 1024 -c "$CTX" --spec-type draft-mtp,ngram-mod)
    if [[ "${MODE:-speed}" == "lowmem" ]]; then
      KV=q8_0; (( CTX > 65536 )) && KV=q4_0
      FLAGS+=(-ctk "$KV" -ctv "$KV")     # ~-8% tg, perplexity +0.015% (q8_0) / +0.24% (q4_0)
    fi ;;
  *) echo "unknown PROFILE=$PROFILE" >&2; exit 1 ;;
esac

# RAM guard: refuse to start if the CPU-resident part of the model would push the box into swap.
need_mb=$(( $(stat -c %s "$MODEL") / 1048576 ))
[[ "$PROFILE" == dense9 ]] && need_mb=$(( need_mb / 8 ))
[[ "$PROFILE" == small  ]] && need_mb=1500
avail_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
if (( avail_mb < need_mb * 70 / 100 + 1500 )) && [[ "$PROFILE" != small ]]; then
  echo "Only ${avail_mb} MiB RAM available; $PROFILE needs about $((need_mb*70/100+1500)) MiB. Close apps (browsers/IDE) or use a smaller quant." >&2
  exit 1
fi
export LD_LIBRARY_PATH="$PWD/build/bin"
echo "profile=$PROFILE ctx=$CTX" >&2
exec build/bin/llama-server "${FLAGS[@]}" "$@"
