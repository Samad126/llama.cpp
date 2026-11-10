#!/usr/bin/env bash
# Launch llama-server with the settings that benchmarked best on i7-12650H + RTX 3060 Mobile (6 GB, 70 W cap).
#   scripts/run-tuned.sh <model-with-MTP.gguf> [extra llama-server flags...]
# Env: MODE=speed (default) | lowmem   (lowmem = quantized KV cache, ~2x context per GB, tiny quality cost)
#      CTX=32768
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?usage: run-tuned.sh <model.gguf> [flags]}"; shift
CTX="${CTX:-32768}"
FLAGS=(-m "$MODEL" -ngl 99 -fa on -ub 1024 -c "$CTX"
       --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2)   # lossless: output identical to spec-off in our tests
if [[ "${MODE:-speed}" == "lowmem" ]]; then
  KV=q8_0; (( CTX > 65536 )) && KV=q4_0
  FLAGS+=(-ctk "$KV" -ctv "$KV")     # ~-8% tg, perplexity +0.015% (q8_0) / +0.24% (q4_0)
fi
export LD_LIBRARY_PATH="$PWD/build/bin"
exec build/bin/llama-server "${FLAGS[@]}" "$@"
