# Tuned llama.cpp: results

**Machine:** ASUS TUF Dash F15 (FX517ZM): i7-12650H, 16 GB RAM, RTX 3060 Laptop 6 GB (70 W cap), PCIe Gen4 x8, CUDA 13, Linux Mint (Ubuntu 24.04 base), AC power. PRIME on-demand, so the desktop runs on the iGPU and 5758 MiB of VRAM is free.

## December 2026, engine round 2: small-K kernels, cache fusion, GPU sampling

Same harness and presets (`bench/verify_presets.sh`, balanced power profile, 2026-12-11). Every preset passes `bench/stress.py` (24k-token prompts) with the same VRAM peak as before.

| model | before (re-tune below) | now, code / chat | gain |
|---|---:|---:|---:|
| Qwen4-35B-A3B IQ1_S | 73.7 / 80.6 | **82.1 / 88.3** | +10-11% |
| Qwen4-35B-A3B IQ2_XXS | 65.3 / 69.7 | **71.0 / 74.8** | +7-9% |
| Qwen3.5-9B | 65.6 / 72.2 | 66.0 / 72.8 | 0 |
| Qwen3.5-4B-MTP | 181.6 / 184.2 | **189.1 / 191.6** | +4% |

Measured interleaved against a build of the previous commit in the same thermal state (6 prompts, greedy): Qwen4 IQ1_S chat 73.7 -> 82.2 and 73.4 -> 82.3, IQ2_XXS chat 68.3 -> 76.1, IQ1_S code 75.1 -> 82.1, IQ2_XXS code 65.5 -> 71.8. Draft acceptance and prompt speed are unchanged; IQ1_S outputs are byte-identical.

What changed (profile and details in `bench/results/overnight-log.md`):

| change | why | effect |
|---|---|---|
| Lane groups in mmvq (`ggml/src/ggml-cuda/mmvq.cu`) | rows with K 256/512 have 1-2 quant blocks, so most threads idled: Qwen4's hyper-connection up ran at 41 GB/s, the routed expert down at ~66 GB/s | those kernels 1.6-2.1x faster; Qwen4 +9..13% |
| MoE cache experts as tensors, not views (`src/llama-moe-cache.cpp`) | the view node sat between the gate and up matmuls and blocked the CUDA gate+up+SwiGLU fusion for every cached layer | +1..5% |
| No blocking sync after host-input copies (`ggml/src/ggml-backend.cpp`) | the host waited for the GPU before launching the next graph after each CPU-part copy | ~+2% (noisy) |
| `-bs` in the launcher | the target read back n_draft+1 rows of 248k logits and sampled them on the CPU | Qwen4 host time per step 0.96 -> 0.01 ms; 4B +4%; grammar and n_probs requests fall back to CPU sampling |

Measured and rejected: next-layer expert prefetch (layer L+1's router on layer L's input, 59% recall, uploads on a second stream) lost 8-10% even when limited to its best predictions; `--moe-cache-cpu-share 0.35` lost 9%.

## December 2026 re-tune: trimmed MTP drafts, pinned MoE experts, VRAM-sized cache

Generation speed in tok/s: 6 prompts x 256 new tokens (code, prose, copy-heavy edit, C code, reasoning, refactor), greedy, one server per config, warm-up first. Raw data: `bench/results/*.csv`; history: `bench/results/overnight-log.md`.

| model | previous preset | `scripts/run-tuned.sh` now | gain |
|---|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 109.9 | **184.2** chat (32k) / 181.6 code (64k) | **+68%** |
| Qwen3.5-9B Q4_K_M | 49.0 (8k) | **72.2** chat (8k) / 65.6 code (16k) | **+47%** |
| Qwen4-35B-A3B IQ1_S | 69.4 | **80.3** chat (16k) / 73.7 code (32k) | **+16%** |
| Qwen4-35B-A3B IQ2_XXS | 58.5 (55.5-61.4) | **69.9** chat (16k) / 65.3 code (32k) | **+19%** |

- **What "previous" means:** the previous `run-tuned.sh` on the same harness. For Qwen4 that is the old `moe35` profile, which its `*35B-A3B*` filename pattern selected.
- **Qwen4 comparison:** measured interleaved (old, new, old, new) in the same thermal state. After hours of load, Qwen4 loses up to ~9% to heat soak; cool-start runs reach 78-81 (IQ1_S chat).
- **The separate-MTP-file setup used before** (`-md mtp-Qwen4-35B-A3B-Q8_0.gguf`) runs out of VRAM at 16k context. Its logs at 8k context showed ~42-50 (IQ1_S) and ~35-41 (IQ2_XXS) tok/s.
- **The old IQ2_XXS range** comes from mmap'd experts paged back in from disk after other runs used the RAM (90 major page faults per token). The pinned preset does not have that problem.
- **Stress test:** every preset passed, through the launcher, with 24k-token prompts where the context allows.

How the gains split up:

| change | what it does | measured effect |
|---|---|---|
| **Trimmed-vocabulary MTP draft** (`scripts/make-mtp-d2t.py`, `D2T=auto`) | The MTP draft head only scores the 48k most frequent tokens instead of all 248k. A draft step reads 66-157 MiB instead of 273-796 MiB. The target still checks every token, so output does not change. | 4B +13%, 9B +8%, Qwen4 +6.4% at the same draft length |
| **Longer drafts** (only with the trimmed draft) | Cheap draft steps make longer drafts pay off on dense models | 4B n_max 2 -> 5: 131.6 -> 183.2; 9B n_max 2 -> 4: 65.0 -> 72.7 |
| **More 9B layers on the GPU** | The separate draft frees the target's MTP block (engine change E0); NGL is chosen from free VRAM at start | 9B 8k: NGL 29 -> 31 |
| **Pinned MoE experts** (`--load-mode none`) | Expert uploads go straight from pinned RAM instead of staging through pageable mmap memory. The 10.7 GiB per-layer embedding table of Qwen4 stays lazily mapped, so it still fits in 16 GB. | Qwen4 IQ1_S +8.6%, IQ2_XXS +14% |
| **In-file MTP head instead of unsloth's separate Q8_0 MTP file** | The separate file costs about 1.8 GiB of VRAM (its own 515 MiB lm_head, its experts, and the target's unused MTP block). At 16k context it ran out of memory even with a 1200 MiB cache. | Qwen4: from not starting at 16k to 67.5 tok/s |
| **VRAM-sized MoE cache** (`moe4`) | cache = free VRAM - measured base - context term, calibrated so the stress test (24k-token prompts) passes | no more hand-picked cache sizes that crash on long prompts |
| **Coding mode** (`MODE=code`, default) | Qwen4: 32k context, ub 1024 (+33% prompt speed over ub 512). 9B: 16k with q8_0 KV (same VRAM as 8k f16). 4B: 64k with q8_0 KV. Host prompt cache capped by free RAM. | multi-turn: follow-up turns re-process only the new tokens |

### Qwen4-35B-A3B step by step (cache 2000 MiB, 16k context; tok/s, accept)

| step | IQ1_S | IQ2_XXS |
|---|---:|---:|
| your setup: separate Q8_0 MTP file (`-md`), cache 1200 MiB | out of memory | out of memory |
| old `moe35` flags with in-file MTP (mmap) | 67.5 | 55.0 |
| + pinned experts (`--load-mode none`) | 72.7 | 64.1 |
| + trimmed draft (E0 + E1); the in-file baseline measured in the same interleaved batch was 73.6 / 65.2 | 78.4 (0.76) | 69.5 (0.75) |

Settings that did not move from their current values (IQ1_S, trimmed draft): cpu-share 0.5, n_max 2, ub 512 in chat mode (the ub only changes prompt speed, not generation).

### Qwen4 coding mode: physical batch and KV type (IQ1_S, 32k context, cache 1600 MiB, coding session + long prompts)

| config | tg | prompt tok/s at 2k / 8k / 16k | first 4.5k-token turn | follow-up turns | VRAM |
|---|---:|---|---:|---:|---:|
| ub 512 | 73.7 | 629 / 619 / 623 | 7.3 s | 20 / 14 new tokens, 0.2 s | 5210 MiB |
| **ub 1024** (code mode) | 74.2 | 840 / 835 / 819 | 5.7 s | 0.2 s | 5362 MiB |
| ub 2048 | 74.4 | 1018 / 1002 / 992 | 4.8 s | 0.2 s | 5752 MiB |
| ub 1024, q8_0 KV | 71.1 | 748 / 751 / 750 | 6.3 s | 0.2 s | 5043 MiB |

At 1600 MiB the expert cache serves 73% of expert lookups during generation. At 32k context the KV takes 640 MiB plus a 160 MiB key cache for the sparse-attention indexer.

### Largest MoE cache that survives `bench/stress.py` (24k / 10k / 3k prompts, back-to-back cached requests, 1024-token sampled run)

| | code (32k, ub 1024) | chat (16k, ub 512) | launcher picks (5758 MiB free) |
|---|---:|---:|---|
| IQ1_S | 1920 MiB | 2560 MiB | 1792 / 2392 MiB |
| IQ2_XXS | 1792 MiB | 2304 MiB | 1576 / 2176 MiB |

### Dense models: draft length with the trimmed draft (tok/s, accept)

| | n_max 2 | 3 | 4 | 5 | 8 |
|---|---:|---:|---:|---:|---:|
| 4B (32k f16) | 131.6 (0.83) | 163.8 (0.74) | 177.8 (0.69) | **183.2** (0.63) | 172.6 (0.46) |
| 9B chat (NGL 31, 8k) | 65.0 (0.82) | 70.3 (0.75) | **72.7** (0.66) | | |
| 9B code (NGL 30, 16k q8_0 KV) | 59.3 (0.83) | 65.8 (0.76) | **66.3** (0.67) | | |

The trimmed draft at n_max 2 matched in-file MTP byte for byte on all 6 prompts. It was 13% faster on the 4B (124.0 vs 109.7) and 8% faster on the 9B in the same batch.

Models without an MTP head (`Qwen3.5-4B-Q4_K_M.gguf`, `Qwen3.5-0.8B-Q8_0.gguf`) cannot use `draft-mtp`: the server exits at load. The launcher gives them `--spec-type ngram-mod` instead (`bench/results/nomtp.csv`, 32k f16):

| | no speculation | ngram-mod | edit prompt |
|---|---:|---:|---:|
| 4B without MTP | 70.0 | 73.1 | 69.6 -> 97.5 |
| 0.8B | 198.9 | 230.3 | 199.3 -> 427.0 |

The other five prompts lose 2-4%. The 4B-MTP file with its trimmed draft (184 tok/s) is the better choice.


### Where the Qwen4 time goes now (nsys, shipped IQ1_S chat preset, 12 s of warm generation)

| | share of wall time |
|---|---:|
| GPU kernels | 61% |
| host-to-device expert uploads (80k copies, avg 16.5 us, pinned) | 11% |
| GPU idle (per-layer routing round-trip, graph launches) | ~26% |

- The biggest kernel is the dense Q4_K mat-vec for the 3-token verify batch: 29% of kernel time. It reads the ~1.5 GiB of non-expert weights per step and is memory-bound.
- The routed-expert kernels take about 23%.
- 82% of the CPU's CUDA API time is `cudaStreamSynchronize`: each MoE layer has to read its selected expert ids back before the cache can upload the misses.
- The scheduler already computes the CPU's share of the misses while the GPU works (`ggml_backend_sched_prefetch_inputs`).
- Major page faults stay at ~0 per generated token, so the lazily-read 10.7 GiB embedding table does not stall generation.
- What is left is the serial per-layer round-trip. Only predictive expert prefetch (guessing layer L+1's experts from layer L and uploading them on a second stream) could hide it: a large scheduler change for at most ~10-15%, not attempted.

### Engine changes (small, both in this branch)

- **E0** `common/common.cpp`: with a separate draft model (`-md`), the target no longer loads its own MTP block, which nothing uses. This saves its VRAM/RAM and is what lets the trimmed draft fit.
- **E1** `src/models/qwen4exp.cpp`: d2t draft-vocabulary trim for qwen4exp MTP-only files, ported from the existing qwen35/qwen35moe code (commit 04b24aa5). It is inactive unless the draft GGUF has a `d2t` tensor.

### Tried and rejected (all measured)

- **Qwen4 settings that lost:**
  - `--moe-cache-cpu-share` other than 0.5: 0 -> 75.5, 0.25 -> 73.6, 0.75 -> 76.9 (vs 78.6).
  - `--spec-draft-n-max 3`: 75.5; longer drafts mean bigger verify batches and more expert misses.
  - `--spec-draft-p-min 0.5-0.6`: 10-20% slower on every model.
  - ngram-mod: Qwen4 75.6 vs 78.6, and the edit prompt drops 78.9 -> 62.8 (n-gram drafts make large verify batches that miss the expert cache). With the trimmed draft it no longer helps the 4B either.
  - q8_0 KV at 32k: -4% tg, -10% pp; it only buys ~2-3% back via a bigger cache. Same perplexity (6.5541 vs 6.5543), so it is used automatically beyond 32k.
  - `-ub 2048`: +20% prompt speed over ub 1024 but -390 MiB of cache. Available as `UB=2048`.
- **Other knobs:** `GGML_CUDA_GRAPH_OPT=1` (none), `--poll 0` (none).
- **Power:** the tray Performance profile (tested by the owner), and NVIDIA Dynamic Boost (`nvidia-powerd` 2.0 starts, but its controller fails with `SysPwrLimitGetInfo` on this laptop; the limit stays at 70 W).

### Caveats

- One machine, raw `/completion` prompts (no chat template), greedy decoding.
- After a stricter cooldown (GPU < 58 C, CPU < 70 C before each run), repeat runs agree within ~1%. The 9B, which runs layers on the CPU, still varies +/-4 tok/s between batches because its CPU sits near 90 C.
- Lossless only at n_max 2: with longer drafts, output can differ from non-speculative decoding at near-ties ("Cache" vs "cache"). Batched verification changes the numerics slightly, as noted below for n=3. Checked: the flips go both ways and are not degradations.
- The trimmed draft covers 98.4% of held-out wiki + C tokens. A token outside the set cannot be drafted, so acceptance drops 0.5-2 points; output is unaffected.
- The MoE expert cache needs warm-up: a fresh topic is slower for its first few hundred tokens.
- Cache sizes and 9B layer counts are calibrated for this GPU with the desktop on the iGPU. If another app holds VRAM, the launcher shrinks the cache or the layer count automatically.

### Reproduce

```
scripts/build-tuned.sh
python3 scripts/make-mtp-d2t.py count <model.gguf> counts.tsv <text files...>      # e.g. wikitext-2 train + source code
python3 scripts/make-mtp-d2t.py build <model.gguf> counts.tsv 49152 ~/models/d2t/<model file name>.d2t48k.gguf
scripts/run-tuned.sh <model.gguf>                                  # MODE=code (default) or MODE=chat
bench/verify_presets.sh bench/results/final.csv <model.gguf>...    # full bench + stress per preset
bench/cache_bisect.sh <label> <model> <lo> <hi> <step> -- <flags>  # largest --moe-cache-mib that passes bench/stress.py
```

---

## November 2026, first round: Qwen3.5-4B vs upstream

**Machine:** i7-12650H, 16 GB RAM, RTX 3060 Mobile 6 GB (70 W board cap), CUDA 13.0, Ubuntu 24.04, AC power, "balanced" profile.
**Upstream:** `7c2653a` (2026-11-10), built with the documented `-DGGML_CUDA=ON`.
**Fork:** same commit + `scripts/build-tuned.sh` + `scripts/run-tuned.sh`. No source changes.
**Model:** Qwen3.5-4B Q4_K_M (standard and MTP GGUF from unsloth). Greedy decoding, 256 new tokens.

### Headline

| Generation speed (tok/s) | code | prose | edit/copy task |
|---|---:|---:|---:|
| Upstream defaults | 61.5 | 61.5 | 61.5 |
| **Fork preset** (`run-tuned.sh`) | **97.4** | **94.5** | **123.9** |
| Gain | **+58%** | **+54%** | **+101%** |

Reproduced in two independent rounds (spread <0.3 tok/s). The fork's output is **byte-identical** to the same model with speculative decoding off (CRC match on all three prompts), so the speedup is lossless.

Prompt processing: **no meaningful change** (pp512 2335 vs 2332; pp2048 2313 vs 2366 = +2.3%).

### Where the gain comes from (and where it does not)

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

### Why 62 tok/s was the ceiling
During generation the GPU sits at 100% utilization, ~1300 MHz (max 2100) at 70 W, with throttle reason `SW Power Cap` active. Memory clock is at full speed; there is no thermal throttling. The limit is the laptop's power budget, so no kernel or build change can lift it. Only doing less work per generated token (speculation) helps.

### Memory (Qwen3.5-4B Q4_K_M, steady-state VRAM after a request)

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

### Caveats
- One model, one machine. The MTP gain depends on the MTP head's acceptance rate; other models and workloads will differ.
- `draft-mtp` n=3 is not bit-exact with spec-off (batched verification differs numerically); n=2 was bit-exact on these three prompts. Diverging outputs were inspected and not degraded.
- Three short prompts, one timed run each (a fresh server per run, because n-gram pools persist across requests and inflate repeated prompts; an earlier version of the bench had that flaw and was fixed).
- Bigger models (e.g. 30B MoE with CPU expert offload) were not tested.

### Reproduce
```
scripts/build-tuned.sh
python3 bench/spec_bench.py "label" build/bin ~/models/Qwen3.5-4B-MTP-Q4_K_M.gguf -fa on -ub 1024 --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2
python3 bench/mem_bench.py  "label" build/bin <model> -c 32768 -fa on
```

---
## November 2026: Qwen3.5-35B-A3B MoE and 9B dense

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

### Engine investigation: where the 35B time goes (and why no kernel/cache patch was made)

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
