# Tuned llama.cpp vs upstream: results

**Machine:** i7-12650H, 16 GB RAM, RTX 3060 Mobile 6 GB (70 W board cap), CUDA 13.0, Ubuntu 24.04, AC power, "balanced" profile.
**Upstream:** `7c2653a` (2026-11-10), built with the documented `-DGGML_CUDA=ON`.
**Fork:** same commit + `scripts/build-tuned.sh` + `scripts/run-tuned.sh`. No source changes.
**Model:** Qwen3.5-4B Q4_K_M (standard and MTP GGUF from unsloth). Greedy decoding, 256 new tokens.

## Headline

| Generation speed (tok/s) | code | prose | edit/copy task |
|---|---:|---:|---:|
| Upstream defaults | 61.5 | 61.5 | 61.5 |
| **Fork preset** (`run-tuned.sh`) | **97.4** | **94.5** | **123.9** |
| Gain | **+58%** | **+54%** | **+101%** |

Reproduced in two independent rounds (spread <0.3 tok/s). The fork's output is **byte-identical** to the same model with speculative decoding off (CRC match on all three prompts), so the speedup is lossless.

Prompt processing: **no meaningful change** (pp512 2335 vs 2332; pp2048 2313 vs 2366 = +2.3%).

## Where the gain comes from (and where it does not)

| Change | Effect |
|---|---|
| Tuned build flags (`-march=alderlake`, LTO, arch 86) | **None** (tg +0.3%, within noise). Upstream already detects this CPU and GPU. |
| `-ub 1024` + flash attention | pp +2 to 5%; tg unchanged |
| **MTP speculative decoding** (`--spec-type draft-mtp`) | **+45 to 66%** tg. Needs an MTP-enabled GGUF. |
| MTP draft length 2 instead of the default 3 | further +6%, and output becomes identical to spec-off (acceptance 86% vs 77%) |
| `ngram-mod` added alongside MTP | free for code/prose, +25% extra on copy-heavy edits |
| `draft-simple` with a 0.8B draft model | **Slower** (-30%): the drafter shares the power-capped GPU |
| Draft length 4 | slower (acceptance falls to 59%) |

**Honest framing:** speculative decoding is an upstream feature that is off by default. The fork's value is the measured preset for this hardware, not new engine code. Running upstream with the same flags gives the same result (upstream `draft-mtp` n=3: 91.0 / 88.8 / 101.9 vs fork 90.9 / 88.4 / 102.3).

## Why 62 tok/s was the ceiling
During generation the GPU sits at 100% utilization, ~1300 MHz (max 2100) at 70 W, with throttle reason `SW Power Cap` active. Memory clock is at full speed; there is no thermal throttling. The limit is the laptop's power budget, so no kernel or build change can lift it. Only doing less work per generated token (speculation) helps.

## Memory (Qwen3.5-4B Q4_K_M, steady-state VRAM after a request)

| Context | KV cache | VRAM |
|---|---|---:|
| 8k | f16 | 3130 MiB |
| 32k | f16 | 3922 MiB |
| 32k | q8_0 | 3560 MiB |
| 32k | q4_0 | 3304 MiB |
| 64k | f16 | 4978 MiB |
| 64k | q8_0 | 4264 MiB |
| 128k | q4_0 | 4648 MiB |
| 128k | f16 / q8_0 | does not fit |
| 32k + MTP head | f16 | 4406 MiB (+484 MiB) |

Quality cost of a quantized KV cache (wikitext-2, 40 chunks x 2048): f16 8.1775, q8_0 8.1787 (+0.015%), q4_0 8.1968 (+0.24%), all within the +/-0.107 error bar.
Quantized KV costs speed with MTP (~-8% tg, lower acceptance), so it is a memory option: `MODE=lowmem scripts/run-tuned.sh ...`.
RAM (RSS) stays about 1.1 to 1.3 GB in every configuration.

## Caveats
- One model, one machine. The MTP gain depends on the MTP head's acceptance rate; other models and workloads will differ.
- `draft-mtp` n=3 is not bit-exact with spec-off (batched verification differs numerically); n=2 was bit-exact on these three prompts. Diverging outputs were inspected and not degraded.
- Three short prompts, one timed run each (a fresh server per run, because n-gram pools persist across requests and inflate repeated prompts; an earlier version of the bench had that flaw and was fixed).
- Bigger models (e.g. 30B MoE with CPU expert offload) were not tested.

## Reproduce
```
scripts/build-tuned.sh
python3 bench/spec_bench.py "label" build/bin ~/models/Qwen3.5-4B-MTP-Q4_K_M.gguf -fa on -ub 1024 --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2
python3 bench/mem_bench.py  "label" build/bin <model> -c 32768 -fa on
```

---
# Large models (35B-A3B MoE and 9B dense)

Same machine. 35B = Qwen3.5-35B-A3B UD-IQ3_XXS with MTP head (13.1 GiB; 6 GB VRAM + host RAM). 9B = Qwen3.5-9B Q4_K_M MTP. Server tg, greedy, 256 tokens, raw data in `bench/big-model-results.txt`. Launch with `scripts/run-tuned.sh <model>` (profile auto-detected).

| Generation (tok/s) | upstream best plain | fork preset |
|---|---:|---:|
| 35B-A3B (code / prose / edit) | 30.6 / 30.1 / 29.9 | **~45 / 46 / 45** at the safe 2000 MiB cache (+50%); 46/47/47 at the unsafe 2300 |
| 9B (code / prose / edit) | 27.8 / 27.4 / 27.5 | **49 / 43 / 52** (+57%) |

Upstream defaults do not even start: plain `-ngl 99` runs out of VRAM on the 9B, and on the 35B below about 30 of 40 expert layers on the CPU.

| 35B step | Effect |
|---|---|
| Best plain upstream (`-ncmoe 32`) | 30 tok/s |
| MoE expert cache in VRAM (`--moe-cache-mib`, all experts on CPU, CPU computes half the misses) | +20% (about 36) |
| Cache size 1024 -> 2300 MiB | still gaining, but **2300 crashes on a 3k-token prompt** (runtime CUDA OOM; short benchmarks did not show it). Shipped default is 2000 MiB (about 3% slower than 2300), which passes `bench/stress.py` with 3k and 10k-token prompts. 2150 also passes. |
| MTP, draft length 2 | +25-30% on top (acceptance 84%); n=3 is slower |
| Threads 6-16, P-core pinning | nothing (within +-2 tok/s) |
| Smaller `-ub`/`-c` to fit a bigger cache | nothing measurable |

The 9B gain is MTP (+65% over its own no-MTP run) plus 31 GPU layers (32 does not fit with the MTP head).

**Quality:** wikitext-2 perplexity on the 35B 5.634 vs 5.626 upstream (+0.15%, error bar +-0.13). Outputs are deterministic across rounds. They are not byte-identical to upstream because the CPU share of cache misses and MTP verification change the numerics slightly.

**Caveats:** this is still engine-unchanged. The gain is a measured preset built on features that already exist upstream or in this tree, not new kernels. A cold server is slower for its first requests until the cache fills (first request measured 35 tok/s). One machine, three short prompts, +-4 tok/s run-to-run noise on individual cells. GPU runs at 45-63% utilization with no throttling during 35B generation, so there is probably more headroom in CPU/PCIe overlap, but my nsys capture was incomplete, so no engine patch was attempted. Also: `llama-bench` has no MoE-cache option (the sweep used the server).

## Engine investigation: where the 35B time goes (and why no kernel/cache patch was made)

Profiled the shipped 35B preset with `nsys` (CUDA graphs traced per node, 6 s of warm generation, about 50 tok/s):

| Measurement | Result |
|---|---|
| GPU kernels | about 40% of wall time (matches nvidia-smi 45-63% util, no power/thermal throttle) |
| Host-to-device copies | **51,587 copies, 16.2 GB in 6 s**, avg 0.31 MiB (one expert tensor each), 1.36 s of GPU time = 11.9 GB/s |
| PCIe link under load | Gen4 **x8** (about 13 GB/s practical), so uploads already run at about 90% of the link |
| CPU CUDA API time | 53% in `cudaStreamSynchronize` (per-layer: read the routing ids, plan, upload, continue; serial by design) |
| Biggest GPU kernels | Q6_K mat-vec of the non-expert weights 28%, cached MoE mat-vec 27%, lm_head |

Offline cache simulation (`bench/moe_cache_sim.py` on a `LLAMA_MOE_CACHE_TRACE` recording, 592k expert accesses, 1706 slots):

| Policy | Hit rate |
|---|---:|
| LRU (current) | 55.9% |
| Segmented LRU 50% | 56.9% (+1.0) |
| LRU-2 | 55.8% |
| LFU with decay | 38.7% |
| Belady oracle (needs the future, unattainable) | 77.3% |

Conclusions: uploads are PCIe-bound and the practical replacement-policy headroom is about 1 point (under 1% tg), so I did **not** change `llama-moe-cache.cpp` or the CUDA kernels. CPU share 0.75 equals 0.5 within noise and 1.0 is worse. The one remaining structural idea is overlapping the per-layer upload/sync with compute (speculative prefetch), which is a large and risky scheduler change with unproven payoff.

**Workload caveat:** the headline numbers use one topic per fresh server. In a mixed session of 6 unrelated prompts repeated twice, a fresh topic ran at about **31 tok/s** and returned to about 48 once the cache had seen it, so expect 30-48 tok/s depending on how much the topic changes.

**Robustness found while testing:** cache 2300 MiB crashed on a 3k-token prompt (runtime CUDA OOM). The shipped 2000 MiB passes `bench/stress.py`.
