# Overnight tuning log (2026-12-06)

Plan: /home/samad/.claude/plans/check-this-project-and-glistening-fox.md

## Dynamic Boost (nvidia-powerd): tested at 02:47, unsupported, reverted

nvidia-powerd 2.0 starts and DBus works, but `JpacCore::startUp() failed: Failed to get SysPwrLimitGetInfo` (and `DC power limits table is not supported`). The GPU limit stays at 70 W. You reverted it at 02:50, and I checked: the service is not found, both files are gone, and current/requested/default limits are 70 W.

If you ever need to undo it again (for example, after re-enabling it to test):

```bash
sudo systemctl disable --now nvidia-powerd
sudo rm /etc/systemd/system/nvidia-powerd.service /etc/dbus-1/system.d/nvidia-dbus.conf
sudo systemctl daemon-reload
sudo systemctl reload dbus
```

## Progress

--- start state
- 2026-12-06 02:50:09
- AC online: 1
- RAM avail MiB: 12473
- Swap used MiB: 3022
- 68 MiB, 6144 MiB, 51.47

### 03:00-03:40 Phase 0: harness + first baselines

- Built the extra tools (`llama-quantize`, `llama-tokenize`, `llama-gguf-split`, `test-backend-ops`) in 31 s.
- New bench files: `bench/guard.py` (thermal/AC guard + 5 Hz GPU/CPU monitor), `bench/session_bench.py` (one server, 6 prompts, optional coding session + long-prompt pp), `bench/sweep.sh`, and a rewritten `bench/stress.py` (adds 24k prompt, back-to-back cached requests, 1024-token sampled run, `--launch` mode).
- Thermal: this CPU idles at 58-62 C and averages 81-88 C during GPU-bound runs, with single-sample turbo spikes to 97-100 C (0.2 s). The guard now aborts on GPU >= 87 C, CPU pinned at 100 C for 2 s, or CPU >= 97 C for 10 s. `--poll 0` (CPU threads sleep instead of spin) did not cool the CPU or help speed: 108.8 vs 109.9 tok/s.
- First numbers (quick suite: 6 prompts x 256 tokens, greedy; tg = generation tok/s):

| config | tg mean | accept | server VRAM peak |
|---|---:|---:|---:|
| 4B `small` preset | 109.9 | 0.77 | 4.4 GiB |
| Qwen4 IQ1_S, in-file MTP, cache 2000 MiB | **67.5** | 0.77 | 5.2 GiB |
| Qwen4 IQ2_XXS, in-file MTP, cache 2000 MiB | **55.0** | 0.70 | 5.4 GiB |

  Your logs with the separate Q8_0 MTP file showed about 42-50 (IQ1_S) and 35-41 (IQ2_XXS).
- Harness bug: `~` in flags was not expanded, so the `-md` runs never loaded. Fixed; re-running the `-md` baselines on the unchanged binary.
- Re-run results:
  - 9B `dense9` (NGL=29): **49.0 tok/s**, accept 0.84, VRAM 5.0 GiB, GPU peak 81 C.
  - Your separate-MTP setup (`-md mtp-Qwen4-35B-A3B-Q8_0.gguf`, cache 1200 MiB, 16k ctx, ub 1024) fails on both quants with **CUDA out of memory**. IQ1_S crashed mid-run allocating the 64 MiB h_nextn buffer; IQ2_XXS failed at load allocating the MTP context's compute buffer. That setup only fits with a small cache and 8k context, which explains the ~42-50 / ~35-41 tok/s in your logs.

### 03:04 Engine changes compiled (E0, E1)

- E0 `common/common.cpp`: when a separate draft model is given (`-md`), the target no longer loads its own MTP block, saving its VRAM/RAM.
- E1 `src/models/qwen4exp.cpp`: d2t draft-vocabulary trim for qwen4exp MTP-only files, ported from qwen35. It is inactive unless the draft GGUF has a `d2t` tensor.
- New `scripts/make-mtp-d2t.py` (count/build/cover) to make trimmed MTP draft files.

### 03:05-03:35 Phase 1 step A/B (Qwen4) and Phase 3 (trimmed MTP heads)

Qwen4, cache 2000 MiB, 16k ctx, ub 1024, in-file MTP unless noted:

| config | tg | accept | server VRAM |
|---|---:|---:|---:|
| IQ1_S mmap | 66.9 | 0.77 | 5357 |
| **IQ1_S pinned** (`--load-mode none`) | **72.7** | 0.77 | 5371 |
| IQ1_S pinned + `--spec-draft-n-ubatch 256` | 72.0 | 0.77 | 5207 |
| IQ1_S pinned + `-ub 512` | 72.5 | 0.77 | 5111 |
| IQ2_XXS mmap | 56.1 | 0.75 | 5557 |
| **IQ2_XXS pinned** | **64.1** | 0.75 | 5575 |
| IQ1_S `-md` Q8_0 MTP + E0, cache 1200 | 54.7 | 0.78 | 5483 |

- Pinned experts: +8.6% (IQ1_S) and +14% (IQ2_XXS), with no swap growth.
- MTP source: the Q8_0 head has slightly better acceptance but needs ~0.9 GiB more VRAM, so in-file MTP wins.

Trimmed draft vocab (d2t). `scripts/make-mtp-d2t.py` counts tokens over 6.9M tokens of wiki + code + docs (58k distinct ids out of 248k). Held-out coverage: 32k 97.3%, 48k 98.4%.

| model | config | tg | accept |
|---|---|---:|---:|
| 4B | in-file MTP (current preset) | 109.7 | 0.77 |
| 4B | `-md` d2t 32k | 124.2 | 0.73 |
| 4B | **`-md` d2t 48k** | **124.0 (+13%)** | 0.75 |
| 9B | in-file NGL=29 (same batch) | 45.1 | 0.84 |
| 9B | `-md` d2t 48k NGL=29 | 48.6 (+8%) | 0.82 |
| 9B | **`-md` d2t 48k NGL=30** | **54.6 (+21%)** | 0.83 |

- Output checksums are identical to the in-file MTP runs on all 6 prompts (lossless).
- 9B absolute numbers swing +/-4 tok/s between batches: its CPU layers run at ~90 C average.
- Files are in `~/models/d2t/` (`<model>.d2t48k.gguf`; 32k variants kept for reference). The "heretic" 9B finetune got its own 48k file.

### 03:35-03:53 Qwen4 trimmed MTP head (E0 + E1)

- The first Qwen4 d2t files failed to load: they copied the per-layer-embedding (PLE) metadata, so the loader wanted the 10.7 GiB table. The builder now drops those trunk-only keys, as unsloth's MTP-only file does.
- Pre-run cooldown tightened to GPU < 55 C and CPU < 70 C. MoE runs were drifting +/-8% with heat soak (the CPU computes half the expert misses); repeats now agree within 0.5%.

| Qwen4 (pinned, cache 2000, 16k, ub 1024) | in-file MTP | `-md <model>.d2t48k.gguf` | gain |
|---|---:|---:|---:|
| IQ1_S (two interleaved runs each) | 73.5 / 73.7 | 78.5 / 78.2 | **+6.4%** |
| IQ2_XXS | 65.2 | 69.5 | **+6.7%** |

Acceptance drops 0.5 points; VRAM grows 56-68 MiB. Decision: Qwen4 uses the trimmed draft.

### 03:53-04:12 Qwen4 IQ1_S decode settings (trimmed draft, pinned, cache 2000)

| change | tg | accept |
|---|---:|---:|
| reference: cpu-share 0.5, n_max 2 | **78.6** | 0.76 |
| cpu-share 0.25 | 73.6 | 0.74 |
| cpu-share 0.75 | 76.9 | 0.75 |
| cpu-share 0 (all misses uploaded) | 75.5 | 0.78 |
| n_max 3 | 75.5 | 0.59 |
| n_max 3, p_min 0.6 | 66.6 | 0.83 |
| n_max 4, p_min 0.6 | 65.9 | 0.79 |
| + ngram-mod | 75.6 | 0.69 |

- Keep cpu-share 0.5, n_max 2, no p_min, no ngram-mod.
- On the MoE, ngram-mod makes the copy-heavy edit prompt slower (78.9 -> 62.8). Long n-gram drafts turn into big verify batches that touch many experts and miss the cache. On the 4B it is still a win.

### 04:12-04:35 Qwen4 ubatch for coding; 4B and 9B with trimmed heads

Qwen4 IQ1_S, 32k ctx, cache 1600, full suite (coding session + long prompts):

| ub | tg | pp tok/s at 2k/8k/16k | 4.5k-token first turn | VRAM |
|---|---:|---|---:|---:|
| 512 | 73.7 | 629/619/623 | 7.3 s | 5210 |
| **1024** | 74.2 | 840/835/819 | 5.7 s | 5362 |
| 2048 | 74.4 | 1018/1002/992 | 4.8 s | 5752 |

- Turns 2 and 3 of the coding session reuse the prompt cache: they process only 20 and 14 new tokens (~0.2 s).
- The expert cache hit rate is 73.4% at 1600 MiB.
- Code mode gets ub 1024; ub 2048 is an option (`UB=2048`) at the cost of 390 MiB of cache.
- VRAM at 32k: KV is 640 MiB plus a 160 MiB indexer key cache.

4B, trimmed draft (d2t48k):

| config | tg | accept |
|---|---:|---:|
| n_max 2 + ngram-mod | 130.2 | 0.75 |
| n_max 2 | 131.6 | 0.83 |
| n_max 3 + ngram-mod | 161.1 | 0.68 |
| **n_max 3** | **163.8** | 0.74 |
| n_max 2 + ngram-mod + GGML_CUDA_GRAPH_OPT=1 | 129.8 | 0.75 |

- Cheap draft steps make longer drafts pay off: +49% over the old preset (109.9).
- ngram-mod no longer helps, even on the edit prompt.

9B, trimmed draft (d2t48k):

| config | tg |
|---|---:|
| NGL 31, 8k ctx | **65.0** (baseline 49.0) |
| NGL 30, 16k ctx, q8_0 KV | **59.3** |
| NGL 28, 16k ctx, f16 KV | 51.0 |

### 04:35-04:50 Draft length with trimmed heads

| model | config | tg | accept |
|---|---|---:|---:|
| 4B | n_max 3 | 163.8 | 0.74 |
| 4B | n_max 4 | 177.8 | 0.69 |
| 4B | **n_max 5** | **183.2** | 0.63 |
| 4B | n_max 4, p_min 0.5 | 157.8 | 0.83 |
| 9B | chat (NGL 31, 8k), n_max 3 | **70.3** (n_max 2: 65.0) | 0.75 |
| 9B | code (NGL 30, 16k, q8_0 KV), n_max 3 | **65.8** (n_max 2: 59.3) | 0.76 |

Correctness check: with longer drafts, output checksums change on some prompts. I compared actual outputs against no-speculation greedy:
- The differences are near-tie word choices: "LRU Cache" vs "LRU cache", `understand` vs `"understand"`, `// Trim key` vs `// Trim key trailing spaces`.
- They flip both ways: on the edit prompt n_max 5 equals no-speculation exactly while n_max 2 does not.
- The cause is batched-verification numerics (RESULTS.md already noted this for n=3), not the trimmed head; at n_max 2 the d2t outputs matched in-file MTP on all 6 prompts. No quality loss.

### 04:50-05:12 Longest drafts; harness hiccups

- 4B n_max 8: 172.6 (accept 0.46), worse than n_max 5 except on the copy-heavy edit prompt. **4B: n_max 5.**
- 9B n_max 4: chat 72.7, code 66.3. n_max 3 is slightly better on pure code generation and n_max 4 on edit/refactor; the means favor n_max 4. **9B: n_max 4.**
- Two harness problems cost about 20 minutes of idle GPU:
  - The GPU cooldown threshold (55 C) was below this laptop's heat-soaked idle temperature (56.6 C), so a run waited 15 min and was skipped. The threshold is now 58 C.
  - A chained watcher waited for a marker that my own output filter had removed. Fixed by running the next jobs directly.

### 05:12-05:23 Qwen4 KV cache type for code mode (IQ1_S, 32k, cache 1600, full suite)

| KV | tg | pp tok/s at 2k/8k/16k | VRAM |
|---|---:|---|---:|
| **f16** | **74.2** | 840/835/819 | 5362 |
| q8_0 | 71.1 | 748/751/750 | 5043 |

q8_0 frees 319 MiB, which would buy back only about 2-3% through a bigger cache, so the code mode keeps f16. Use q8_0 (`-ctk q8_0 -ctv q8_0` as extra flags) only to fit 64k context. Perplexity (wikitext-2, 20 x 2048): f16 6.554 +/- 0.110.
- Perplexity with q8_0 KV: 6.5541 +/- 0.110, the same as f16. Quality-neutral, so the launcher switches Qwen4 to q8_0 KV automatically when CTX > 32k; it stays f16 at 32k for speed.

### 05:25-05:56 Dense presets checked under stress

| config | result | server VRAM peak |
|---|---|---:|
| 9B chat: NGL 31, 8k, trimmed draft, n_max 4 | PASS | 5549 MiB |
| 9B code: NGL 30, 16k q8_0 KV | PASS | 5523 MiB |
| 9B code: NGL 31, 16k q8_0 KV | PASS | 5681 MiB (only 77 MiB of free VRAM left, too tight) |
| 4B code: 64k q8_0 KV, n_max 5 | PASS, tg 171.2 | 5139 MiB |

- VRAM: total 6144 = 319 reserved by the driver + 68 desktop + **5758 free** at idle.
- The launcher picks the 9B's GPU layer count from free VRAM at start: as many as keep 150 MiB free at the stress peak, about 158 MiB per layer. At today's idle that is 31 (chat) and 30 (code), and fewer if other apps hold VRAM.
- 4B code mode: 64k context with q8_0 KV (171 tok/s); chat mode: 32k f16 (183 tok/s).
- The Qwen4 cache bisection started at 05:55: 4 bisections, each probe a full stress run (24k-token prompt included).

### 05:55-06:15 Qwen4 IQ1_S: largest cache that survives the stress test

Each probe is a full `bench/stress.py` run: 24k/10k/3k-token prompts, back-to-back cached requests, a 1024-token sampled generation.

| mode | max passing cache | server VRAM peak at max (5758 MiB free at launch) |
|---|---:|---:|
| code (32k ctx, ub 1024, f16 KV) | 1920 MiB (2048 fails) | 5677 MiB |
| chat (16k ctx, ub 512) | 2560 MiB (2688 fails) | 5689 MiB |

- Sizing model: cache = free VRAM - S0 - ctx x 28 KiB (f16) - ub term (+152 MiB at ub 1024).
- Solving for S0 gives 2790 (code) and 2750 (chat), consistent. The launcher uses S0 = 2790 + 128 MiB safety margin, giving 1792 MiB (code) and 2392 MiB (chat) at today's 5758 MiB free.
- Long-prompt stress needs more VRAM than plain generation, which is why the code-mode limit sits below the 2000 MiB used in the speed sweeps.

### 06:15-06:32 Qwen4 IQ2_XXS bisection; launcher finalized

| mode | max passing cache | server VRAM peak at max |
|---|---:|---:|
| code (32k, ub 1024) | 1792 MiB (1920 fails) | 5733 MiB |
| chat (16k, ub 512) | 2304 MiB (2432 fails) | 5669 MiB |

- Base VRAM besides the cache: IQ1_S 2918 MiB, IQ2_XXS 3134 MiB. Each is the larger of its code/chat estimates plus a 128 MiB margin.
- Auto-sized at today's 5758 MiB free, each 128-216 MiB below its stress limit:
  - IQ1_S: 1792 (code) / 2392 (chat)
  - IQ2_XXS: 1576 (code) / 2176 (chat)
- `scripts/run-tuned.sh` is rewritten:
  - new `moe4` profile and `MODE=code|chat`
  - auto MoE cache and pinned/mmap choice; auto 9B GPU layers from free VRAM
  - trimmed-draft auto-detection (`D2T=auto`), `--cache-ram` capped by free RAM, `PRINT_ONLY=1`

### 06:33-06:42 Phase 4: nsys profile of the shipped Qwen4 IQ1_S chat preset (12 s of warm generation)

- GPU busy: kernels 61% of wall time, host-to-device copies 11% (80k expert-slice uploads, avg 16.5 us, from pinned memory now), about 26% idle.
- Kernels:
  - The top kernel is the dense Q4_K mat-vec for the 3-token verify batches: 29% of kernel time. It reads the ~1.5 GiB of non-expert weights per verify step, so it is memory-bound.
  - The routed-expert kernels (IQ2_XXS, IQ1_S, IQ1_M, IQ2_XS) take ~23%; Q5_K few-row MMQ 6%; activation quantization 3%.
- CPU: 82% of CUDA API time is cudaStreamSynchronize (52k calls). This is the per-layer read of the selected expert ids that the cache needs before it can upload misses. Graph launches take 13% (inflated by node-level tracing).
- The scheduler already overlaps the CPU-computed misses with the GPU (`ggml_backend_sched_prefetch_inputs`).
- Conclusion: no cheap engine win left. The kernels are memory-bound and the idle time is the serial per-layer routing round-trip. Hiding it would need predictive expert prefetch (layer L+1's router on layer L's state, uploads on a separate stream): a large scheduler change for at most ~10-15%. Not attempted overnight.

### 06:43-07:16 Final verification: every preset launched through `scripts/run-tuned.sh`

| preset | tg | accept | pp tok/s at 2k/8k/16k | 4.5k-token first turn | stress |
|---|---:|---:|---|---:|---|
| Qwen4 IQ1_S code (32k, cache 1792 auto) | 73.7 | 0.75 | 842/830/827 | 5.7 s | PASS (5549 MiB) |
| Qwen4 IQ1_S chat (16k, cache 2392 auto) | 80.6 | 0.77 | - | - | PASS (5521 MiB) |
| Qwen4 IQ2_XXS code (32k, cache 1576 auto) | 65.3 | 0.74 | 811/805/786 | 6.0 s | PASS (5517 MiB) |
| Qwen4 IQ2_XXS chat (16k, cache 2176 auto) | 69.7 | 0.75 | - | - | PASS (5509 MiB) |
| 9B code (16k q8_0, NGL 30 auto) | 65.6 | 0.67 | 1165/1169/- | 3.9 s | PASS (5523 MiB) |
| 9B chat (8k, NGL 31 auto) | 72.2 | 0.66 | - | - | PASS (5549 MiB) |
| 4B code (64k q8_0) | 181.6 | 0.63 | 2388/2319/2170 | 1.9 s | PASS (5139 MiB) |
| 4B chat (32k) | 184.2 | 0.63 | - | - | PASS (4601 MiB) |

- Coding-session follow-up turns re-process only 14-20 new tokens (0.1-0.3 s).
- Major page faults stay at ~0 per generated token, so Qwen4's lazily-read 10.7 GiB embedding table causes no disk stalls during generation. That Phase 4 idea is ruled out.

### 07:16-07:30 CPU threads (Qwen4 IQ1_S chat preset): no effect

- `-t 6`: 73.5, `-t 12`: 73.3, `-t 8` (default): 73.7.
- The same config gave 80.6 in the verification run 30 minutes earlier. After 4.5 hours of continuous load the chassis is heat-soaked, and Qwen4 (whose CPU computes half the expert misses) loses up to ~9%.
- So the old-vs-new Qwen4 comparison has to be interleaved in the same thermal state. Running that now with a stricter cooldown (CPU < 65 C, GPU < 57 C).

### 07:30-07:46 Old vs new Qwen4 preset, interleaved, same thermal state (cooldown to CPU < 65 C, GPU < 57 C)

| Qwen4 | old `moe35` flags (mmap, in-file MTP, cache 2000) | new `moe4` chat preset | gain |
|---|---:|---:|---:|
| IQ1_S | 69.4 / 69.4 | 80.6 / 80.1 | +15.7% |
| IQ2_XXS | 55.5 / 61.4 | 70.1 / 69.8 | +14% to +26% |

The old IQ2_XXS run at 55.5 had 90 major page faults per token: its mmap'd experts had been evicted and were re-read from disk. The pinned preset holds steady.

## Summary (07:50)

Final numbers (tok/s, previous preset -> new preset; all 8 presets pass the stress test):

| model | previous | new | gain |
|---|---:|---:|---:|
| 4B | 109.9 | 184.2 chat / 181.6 code (64k) | +68% |
| 9B | 49.0 | 72.2 chat / 65.6 code (16k) | +47% |
| Qwen4 IQ1_S | 69.4 | 80.3 chat / 73.7 code (32k) | +16% |
| Qwen4 IQ2_XXS | 58.5 | 69.9 chat / 65.3 code (32k) | +19% |

Versus your logged separate-MTP-file setup (42-50 / 35-41 at 8k context), Qwen4 is now about +60-95%.

Nothing is committed. Proposed commits, one logical change each, waiting for your OK:
1. `common : skip the target MTP block when a separate draft model is used` (`common/common.cpp`)
2. `qwen4exp : support d2t draft-vocabulary trim for the MTP head` (`src/models/qwen4exp.cpp`)
3. `scripts : add make-mtp-d2t.py to build trimmed-vocabulary MTP drafts` (`scripts/make-mtp-d2t.py`)
4. `bench : session and stress harness with thermal guard, cache bisection, preset verification` (`bench/*.py`, `bench/*.sh`, `bench/results/.gitignore`)
5. `run-tuned : moe4 profile, code/chat modes, trimmed drafts, VRAM- and RAM-sized settings` (`scripts/run-tuned.sh`, `scripts/build-tuned.sh`)
6. `bench : December 2026 re-tune results` (`bench/RESULTS.md`, `bench/results/*.csv`, `bench/results/overnight-log.md`)

New files outside the repo: `~/models/d2t/` with the trimmed drafts per model (48k; 32k variants for 4B/9B kept for reference) and `token-counts-qwen.tsv` (needed to build more). About 5.4 GB in total; delete the folder to undo, and the launcher falls back to in-file MTP.

## Follow-up (11:30): launcher fixes for "give me a launch script"

Goal: any Claude Code session asked for a launch script hands out a command that works. Per-model commands and traps went into the repo's `CLAUDE.md` (section "Launching the local models"), plus a project memory note to keep it in sync.

Checking every model file in `~/models` through `scripts/run-tuned.sh` found these launcher bugs, all fixed:
- `Qwen3.5-4B-Q4_K_M.gguf` and `Qwen3.5-0.8B-Q8_0.gguf` have no MTP head. The server exited at load ("context type MTP requested but model doesn't contain MTP layers").
  - The launcher now reads `nextn_predict_layers` from the GGUF header and uses `--spec-type ngram-mod` for such models.
  - Measured result: 4B 70.0 -> 73.1, 0.8B 198.9 -> 230.3 (`bench/results/nomtp.csv`).
- Before these fixes:
  - A relative model path from another directory printed a command without the model, because the script did `cd` before resolving the path.
  - Shard 2 of a split model gave the wrong RAM math, and llama.cpp refuses to load it. The launcher now switches to shard 1.
  - Calling the script through a symlink failed to find `build/bin`.
  - `--help` was taken as a model path.
- Added: a missing-model check, a missing-`D2T`-file check, and a warning when Qwen4 falls back to mmap because RAM is short. With an IDE open, the IQ2_XXS quant had 11.8 GB available and needs 11.9 GB.
- `PRINT_ONLY` now prints the absolute binary path. The binary's RUNPATH finds the libraries, so the printed command runs from any directory.

Re-checked:
- The printed commands for the 8 shipped presets are unchanged, except for RAM sizes computed at launch.
- Real launches with one request each all worked:
  - 0.8B via the launcher
  - 4B-MTP via a symlink with a relative path from `~`
  - heretic 9B in chat mode (70.6 tok/s) and code mode (62.4 tok/s)

These changes belong to proposed commits 5 (`scripts/run-tuned.sh`, `CLAUDE.md`) and 6 (`bench/results/nomtp.csv`, `RESULTS.md`).

## 2026-12-06 to 12-11: engine round 2 (profiling-driven)

### Profile of the Qwen4 IQ1_S chat preset (nsys)

- One verify step (3 tokens) is ~3250 kernels. GPU busy 75%: kernels 59%, expert uploads 13.6%; idle 25%.
- One MoE layer: routing round-trip ~33 us, expert uploads 0-350 us (serial on the compute stream), cached-expert graph ~130 us, main graph ~310 us.
- Kernel time per step: dense mat-vec 8.7 ms, MoE mat-vec 5.4 ms. Large-K matrices run at 200-222 GB/s, small-K ones far lower:

| matrix | K -> rows | per call (3 tokens) | bandwidth |
|---|---|---:|---:|
| hyper-connection up, Q4_K | 256 -> 8192 | 28.7 us, 83 per step | 41 GB/s |
| routed expert down, IQ2_XXS, 8 of 256 | 512 -> 2048 | 68.5 us, 32 per step | ~66 GB/s |
| shared expert down, Q5_K | 512 -> 2048 | 8.7 us, 40 per step | 83 GB/s |

### Lane groups in mmvq

With 1-2 quant blocks per row, most threads of a block idle. Now groups of 4-32 threads each take their own rows (dense mat-vec with 1-4 columns, and the MoE multi-token kernel), only when a row needs at most one warp. `test-backend-ops perf`, old -> new (us):

| case | 1 token | 2 | 3 | 4 |
|---|---|---|---|---|
| Q4_K 8192 x K256 | 12.6 -> 7.2 | 20.7 -> 9.8 | 25.8 -> 12.3 | 31.9 -> 15.8 |
| Q5_K 2048 x K512 | 5.6 -> 5.3 | 7.7 -> 6.7 | 9.1 -> 8.3 | 11.0 -> 10.4 |
| MoE IQ2_XXS down 2048 x K512 | 41.7 -> 19.7 | 64.8 -> 41.3 | 95.3 -> 59.7 | 125.9 -> 77.9 |
| MoE IQ2_XS down 2048 x K512 | 43.5 -> 20.6 | 66.8 -> 43.8 | 98.0 -> 63.3 | 129.6 -> 82.7 |

A first version also took K 2048 rows (64 threads) and was 19% slower on IQ1_S single-token gate/up; limiting it to rows that fit one warp fixed that. `test-backend-ops`: MUL_MAT 2984, MUL_MAT_ID 1211, MUL_MAT_FUSION 1620 cases pass (small-K cases added to eval and perf). End to end, interleaved: IQ1_S chat 76.2 -> 83.0 and 72.6 -> 81.9; output checksums identical.

### MoE cache: tensors instead of views

The cache bound each layer's experts as `ggml_view_3d` of its bank. The VIEW node landed between the gate and up MUL_MAT_ID, so the CUDA gate+up+GLU fusion never matched a cached layer (it did for the MTP layer). Now each layer's experts are a plain tensor at the bank address (`ggml_backend_tensor_alloc`); all 40 layers fuse. Interleaved: 79.3 -> 83.2, 78.8 -> 79.9. `test-llama-archs` MoE-cache config passes.

### Scheduler: no blocking sync after host-input copies

After the async copy of a CPU split's result, the scheduler synchronized the backend, so the next graph launched only after the GPU finished (~25 us idle per layer). It now records an event, and waits before a split on another backend, on errors and at the end of the graph. Three pairs: -0.5%, +5.5%, +0.9%.

### GPU sampling (`-bs`)

Host timers per verify step: target sample+accept 964 us (3 rows of 248k logits read back and sampled on the CPU), draft generation 1743 us, draft catch-up 422 us. With `-bs` sample+accept is 12 us. Inactive default samplers become empty samplers that also run on the GPU; a JSON-schema request falls back to CPU sampling and returns valid output. 9B code, same binary: with -bs 46.7/46.9 vs 43.9 without (power-saver profile, relative only).

### Rejected

- Next-layer expert prefetch: layer L+1's router on layer L's FFN input predicts its experts (recall 58.7%, precision 59.4%, 44.5% of misses predictable); the copy callback reads the prediction with the routing ids and uploads predicted misses on a second stream. Bit-exact at cpu-share 0, but -8..-10% end to end even with rank-0 predictions only (60% of uploads used, 4.6% of misses avoided): the per-layer prediction graph costs more than it hides.
- `--moe-cache-cpu-share 0.35`: 79.2 vs 86.8 at 0.5.

### Not done

- The draft context rebuilds its graph twice per step (catch-up 3 tokens, draft steps 1 token; 180-300 us each).
- IQ1_S gate/up at ~120 GB/s is bound by IQ1_S unpacking; sharing it across tokens that pick the same expert needs per-type dot products.
- Power: on 2026-12-11 the profile had switched to power-saver after a reboot (9B ~45 instead of ~66 tok/s); the owner set it back to balanced.

### Final verification (balanced profile, `bench/verify_presets.sh`)

All 8 presets pass the stress test. IQ1_S 82.1 code / 88.3 chat, IQ2_XXS 71.0 / 74.8, 9B 66.0 / 72.8, 4B 189.1 / 191.6 tok/s.
