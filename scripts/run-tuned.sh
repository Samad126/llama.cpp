#!/usr/bin/env bash
# Launch llama-server with the settings that benchmarked best on i7-12650H + RTX 3060 Laptop (6 GB, 70 W cap, 16 GB RAM).
#   scripts/run-tuned.sh <model.gguf> [extra llama-server flags...]   (from any directory; split models: any shard)
# Env: PROFILE=auto|moe4|moe35|dense9|small  (auto picks from the file name)
#      MODE=code (default) | chat   code: long context for coding agents; chat: shorter context, more VRAM for speed
#      CTX=<tokens>   UB=<n>         context size / physical batch size overrides
#      MOE_CACHE_MIB=<MiB>           moe4/moe35 expert cache override (moe4 default: the largest that fits the free VRAM)
#      LOAD=auto|pinned|mmap         moe4: experts in pinned RAM (faster) or mmap (less RAM); auto picks by free RAM
#      NGL=<n>                       dense9: GPU layers
#      D2T=auto|off|<file>           trimmed-vocabulary MTP draft made by scripts/make-mtp-d2t.py: same output, cheaper drafts
#                                    (auto: ${D2T_DIR:-~/models/d2t}/<model file name>.d2t48k.gguf if it exists)
#      RAM_GUARD=off                 start even if the RAM check fails (mmap pages are reclaimable; other apps may go to swap)
#      PRINT_ONLY=1                  print the command and exit (sized for the VRAM and RAM free right now)
set -euo pipefail
if [[ $# -eq 0 || "$1" == -h || "$1" == --help ]]; then sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p}' "$0"; exit 0; fi
# relative paths are taken from the caller's directory, so resolve them before the cd below
MODEL="$1"; shift
[[ "$MODEL" == /* ]] || MODEL="$PWD/$MODEL"
D2T="${D2T:-auto}"; [[ "$D2T" == auto || "$D2T" == off || "$D2T" == /* ]] || D2T="$PWD/$D2T"
# split GGUF: llama.cpp must be given the first shard
if [[ "$MODEL" =~ ^(.*-)([0-9]{5})(-of-[0-9]{5}\.gguf)$ && "${BASH_REMATCH[2]}" != 00001 ]]; then
  MODEL="${BASH_REMATCH[1]}00001${BASH_REMATCH[3]}"; echo "split model: using the first shard, $MODEL" >&2
fi
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }
cd "$(dirname "$(readlink -f "$0")")/.."
PROFILE="${PROFILE:-auto}"; MODE="${MODE:-code}"; LOAD="${LOAD:-auto}"
case "$MODE" in code|chat) ;; *) echo "unknown MODE=$MODE (code|chat)" >&2; exit 1 ;; esac
name="$(basename "$MODEL")"
if [[ "$PROFILE" == auto ]]; then
  case "$name" in
    *Qwen4*A3B*) PROFILE=moe4 ;;
    *35B-A3B*)   PROFILE=moe35 ;;
    *9B*)        PROFILE=dense9 ;;
    *)           PROFILE=small ;;
  esac
fi

if [[ "$D2T" == auto ]]; then
  D2T="${D2T_DIR:-$HOME/models/d2t}/${name%.gguf}.d2t48k.gguf"
  [[ -f "$D2T" ]] || D2T=off
elif [[ "$D2T" != off && ! -f "$D2T" ]]; then
  echo "D2T file not found: $D2T" >&2; exit 1
fi
DRAFT=()
[[ "$D2T" != off ]] && DRAFT=(-md "$D2T" -ngld 99)
# MTP head in the model: qwen35/qwen4exp write <arch>.nextn_predict_layers near the start of the file
HAS_MTP=0
LC_ALL=C grep -a -q -m1 nextn_predict_layers < <(head -c 33554432 "$MODEL") && HAS_MTP=1

avail_ram_mib() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
free_vram_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

# Common: flash attention, one slot (each extra slot costs VRAM), speculative drafting (the profiles set the draft length)
# with the trimmed draft if there is one, else the model's own MTP head, else n-gram lookup (no MTP head)
# -bs: the target samples on the GPU, so a verify step reads back token ids instead of n_draft+1 rows of 248k logits
#      (Qwen4: 0.96 ms -> 0.01 ms of host time per step); requests with a grammar or n_probs fall back to CPU sampling
BASE=(-m "$MODEL" -fa on --parallel 1 -bs)
if [[ ${#DRAFT[@]} -gt 0 ]]; then SPEC=(--spec-type draft-mtp "${DRAFT[@]}"); SPEC_INFO=$(basename "$D2T")
elif (( HAS_MTP )); then SPEC=(--spec-type draft-mtp); SPEC_INFO=in-file-mtp
else SPEC=(--spec-type ngram-mod); SPEC_INFO=ngram-mod-no-mtp-head; fi
COMMON=("${BASE[@]}" "${SPEC[@]}")
NEED_RAM_MIB=1500; RAM_CACHE=; INFO=
case "$PROFILE" in
  moe4)    # Qwen4-35B-A3B MoE: all experts in host RAM, the largest GPU expert cache that fits, CPU computes half of the misses.
    if [[ "$MODE" == code ]]; then CTX="${CTX:-32768}"; UB="${UB:-1024}"; else CTX="${CTX:-16384}"; UB="${UB:-512}"; fi
    KV=(); KV_KIB=28                     # VRAM per context token: KV + indexer keys + draft KV, f16
    if (( CTX > 32768 )); then KV=(-ctk q8_0 -ctv q8_0); KV_KIB=18; fi   # q8_0 KV: same perplexity, about 4% slower
    pinned_mib=$(( $(stat -L -c %s "$MODEL") / 1048576 - 1500 ))   # experts + token_embd; the rest of shard 1 goes to the GPU
    if [[ "$LOAD" == auto ]]; then
      if (( $(avail_ram_mib) - pinned_mib >= 2048 )); then LOAD=pinned; else LOAD=mmap
        echo "warning: $(avail_ram_mib) MiB RAM available is too little to pin the ${pinned_mib} MiB of experts; mmap mode reads them from disk and is slower. Close apps (browser, IDE) for full speed." >&2
      fi
    fi
    # VRAM besides the cache and the context (weights, compute, draft, CUDA context, pool peak), measured with bench/cache_bisect.sh
    case "$name" in
      *IQ1_S*)   S0=2918 ;;
      *IQ2_XXS*) S0=3134 ;;
      *)         S0=$(( 3134 + 512 )) ;;   # other quants: unmeasured, keep a wider margin
    esac
    case "$UB" in 512) ;; 1024) S0=$(( S0 + 152 )) ;; 2048) S0=$(( S0 + 542 )) ;; *) S0=$(( S0 + UB / 2 )) ;; esac
    CACHE="${MOE_CACHE_MIB:-$(( $(free_vram_mib) - S0 - CTX * KV_KIB / 1024 ))}"
    if (( CACHE < 512 )); then
      echo "only $(free_vram_mib) MiB VRAM free, the MoE cache would be ${CACHE} MiB: close GPU apps, lower CTX or set MOE_CACHE_MIB" >&2; exit 1
    fi
    RAM_CACHE=$(( $(avail_ram_mib) - pinned_mib - 2048 )); (( RAM_CACHE > 2048 )) && RAM_CACHE=2048; (( RAM_CACHE < 256 )) && RAM_CACHE=256
    # n_max 2: longer drafts make bigger verify batches, which touch more experts and miss the cache more often
    FLAGS=("${COMMON[@]}" --spec-draft-n-max 2 -ngl 99 -ncmoe 40 -ub "$UB" -c "$CTX" "${KV[@]}" -t 8 -tb 8 --spec-draft-n-ubatch 256
           --moe-cache-mib "$CACHE" --moe-cache-cpu-share 0.5)
    if [[ "$LOAD" == pinned ]]; then FLAGS+=(--load-mode none); NEED_RAM_MIB=$(( pinned_mib + 1536 ))
    else NEED_RAM_MIB=$(( pinned_mib * 70 / 100 + 1500 )); fi
    INFO=" moe-cache=${CACHE}MiB load=$LOAD" ;;
  moe35)   # Qwen3.5-35B-A3B MoE (tuned before Qwen4; not re-measured since): ~2 GB of VRAM as expert cache.
    CTX="${CTX:-16384}"
    FLAGS=("${COMMON[@]}" --spec-draft-n-max 2 -ngl 99 -ncmoe 40 -ub "${UB:-1024}" -c "$CTX" -t 8 -tb 8 --moe-cache-mib "${MOE_CACHE_MIB:-2000}" --moe-cache-cpu-share 0.5)
    NEED_RAM_MIB=$(( $(stat -L -c %s "$MODEL") / 1048576 * 70 / 100 + 1500 )) ;;
  dense9)  # 9B dense Q4_K_M (5.5 GiB) does not fit in 6 GB with context, so the first layers run on the CPU.
    if [[ "$MODE" == code ]]; then
      CTX="${CTX:-16384}"; KV=(-ctk q8_0 -ctv q8_0)   # q8_0 KV: 16k costs the VRAM of 8k f16
      NEED31=$(( 5681 + (CTX - 16384) * 17 / 1024 ))    # VRAM peak under bench/stress.py with 31 GPU layers (trimmed draft)
    else
      CTX="${CTX:-8192}"; KV=()
      NEED31=$(( 5549 + (CTX - 8192) * 32 / 1024 ))
    fi
    if [[ ${#DRAFT[@]} -gt 0 ]]; then
      # the trimmed draft frees the target's MTP block and makes drafts cheap: more layers fit and n_max 4 pays off
      # GPU layers: as many as keep 150 MiB free at the stress peak, about 158 MiB per layer
      ngl_auto=$(( 31 - ( NEED31 + 150 - $(free_vram_mib) + 157 ) / 158 ))
      (( ngl_auto > 31 )) && ngl_auto=31
      NMAX=4
    else
      ngl_auto=29; NMAX=2
    fi
    FLAGS=("${COMMON[@]}" -ngl "${NGL:-$ngl_auto}" -ub "${UB:-512}" -c "$CTX" "${KV[@]}" -t 8 -tb 8 --spec-draft-n-max "$NMAX")
    NEED_RAM_MIB=$(( $(stat -L -c %s "$MODEL") / 1048576 / 8 + 1500 ))
    INFO=" ngl=${NGL:-$ngl_auto}" ;;
  small)   # models that fit fully on the GPU (e.g. 4B).
    if [[ ${#DRAFT[@]} -gt 0 ]]; then
      # cheap trimmed drafts: long drafts win (n_max 5: 183 tok/s vs 130 at n_max 2); ngram-mod no longer helps
      FLAGS=("${COMMON[@]}" -ngl 99 -ub "${UB:-1024}" --spec-draft-n-max 5)
    elif (( HAS_MTP )); then
      # in-file MTP: n_max 2, ngram-mod is free for code/prose and a large gain on copy-heavy edits
      FLAGS=("${BASE[@]}" --spec-type draft-mtp,ngram-mod -ngl 99 -ub "${UB:-1024}" --spec-draft-n-max 2)
    else
      FLAGS=("${COMMON[@]}" -ngl 99 -ub "${UB:-1024}")
    fi
    if [[ "$MODE" == code ]]; then
      CTX="${CTX:-65536}"; FLAGS+=(-c "$CTX" -ctk q8_0 -ctv q8_0)   # 2x the context for about 7% speed
    else
      CTX="${CTX:-32768}"; FLAGS+=(-c "$CTX")
    fi ;;
  *) echo "unknown PROFILE=$PROFILE" >&2; exit 1 ;;
esac

# RAM guard: refuse to start if the CPU-resident part of the model would push the box into swap.
avail_mb=$(avail_ram_mib)
# host-memory prompt cache (default 8 GiB): keep it within the RAM that is left
if [[ -z "$RAM_CACHE" ]]; then
  RAM_CACHE=$(( (avail_mb - NEED_RAM_MIB) / 2 )); (( RAM_CACHE > 4096 )) && RAM_CACHE=4096; (( RAM_CACHE < 256 )) && RAM_CACHE=256
fi
FLAGS+=(--cache-ram "$RAM_CACHE")
if (( avail_mb < NEED_RAM_MIB )) && [[ "${RAM_GUARD:-on}" != off ]]; then
  echo "Only ${avail_mb} MiB RAM available; $PROFILE needs about ${NEED_RAM_MIB} MiB. Close apps (browsers/IDE), use LOAD=mmap or a smaller quant." >&2
  exit 1
fi
echo "profile=$PROFILE mode=$MODE ctx=$CTX draft=$SPEC_INFO$INFO ram-cache=${RAM_CACHE}MiB" >&2
BIN="$PWD/build/bin/llama-server"
if [[ -n "${PRINT_ONLY:-}" ]]; then
  printf '%q ' "$BIN" "${FLAGS[@]}" "$@"; echo
  exit 0
fi
[[ -x "$BIN" ]] || { echo "$BIN not found: build it with scripts/build-tuned.sh" >&2; exit 1; }
export LD_LIBRARY_PATH="$PWD/build/bin"
exec "$BIN" "${FLAGS[@]}" "$@"
