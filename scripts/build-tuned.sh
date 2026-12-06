#!/usr/bin/env bash
# Hardware-tuned build: i7-12650H (Alder Lake) + RTX 3060 Mobile (sm_86)
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
cd "$(dirname "$0")/.."
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=ON \
  -DGGML_LTO=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DCMAKE_C_FLAGS="-O3 -march=alderlake" \
  -DCMAKE_CXX_FLAGS="-O3 -march=alderlake"
cmake --build build -j12 --target llama-bench llama-cli llama-server llama-perplexity \
  llama-quantize llama-tokenize llama-gguf-split test-backend-ops
