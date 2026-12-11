IMPORTANT: Ensure you’ve thoroughly reviewed the [AGENTS.md](AGENTS.md) file before beginning any work.

## Launching the local models

When I ask for a launch script or command for a local model (Qwen4, Qwen3.5, llama-server), answer with the tuned launcher `scripts/run-tuned.sh`. Do not hand-write llama-server flags. The launcher sizes the MoE expert cache, GPU layers and RAM caches from the VRAM and RAM free at launch, and picks the trimmed MTP draft from ~/models/d2t. It refuses settings that would run out of memory. It works from any directory and accepts either shard of a split model. Give the commands with absolute paths so they run from any terminal:

```bash
L=~/Desktop/Projects/llama.cpp-tuned/scripts/run-tuned.sh
$L ~/models/q4moe/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf           # main model: Qwen4-35B-A3B IQ1_S
$L ~/models/q4moe-iq2xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf  # Qwen4 IQ2_XXS: better quality, slower, more RAM
$L ~/models/q35-9b/Qwen3.5-9B-Q4_K_M.gguf
$L ~/models/q35-9b-heretic/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf
$L ~/models/Qwen3.5-4B-MTP-Q4_K_M.gguf
```

Measured on this laptop (December 2026, balanced power profile; power-saver cuts the 9B to ~45 and slows Qwen4):

| model | MODE=code (default) | MODE=chat |
|---|---|---|
| Qwen4 IQ1_S (PPL 6.36) | 32k context, ~82 tok/s | 16k, ~88 tok/s |
| Qwen4 IQ2_XXS (PPL 6.08) | 32k, ~71 | 16k, ~75 |
| 9B, heretic 9B | 16k, ~66 | 8k, ~73 |
| 4B-MTP | 64k, ~189 | 32k, ~192 |

- **Browser and IDE open:** use `scripts/run-desktop.sh` (same arguments). For Qwen4 it forces mmap, MODE=chat and skips the RAM check: 62.6 tok/s at 16k with Firefox + VSCodium open, but idle app pages go to swap. A MemoryHigh cgroup cap to protect the apps was measured at 17-23 tok/s and rejected. Other models are unchanged.
- **Faster variant:** `MODE=chat $L <model>` trades context for speed.
- **Server flags:** extra llama-server flags go after the model path, e.g. `--port 8081` or `--alias qwen4`.
- **Address:** the server listens on http://127.0.0.1:8080: web UI there, OpenAI-compatible API at `/v1`.
- **Overrides:** `CTX`, `UB`, `MOE_CACHE_MIB`, `LOAD=pinned|mmap`, `NGL`, `D2T=off`; `$L --help` lists them all.
  - Only the contexts above were stress-tested. Say so when suggesting a larger `CTX` for Qwen4 or the 9B.
- **Expanded command:** if I want the full llama-server command, run `PRINT_ONLY=1 $L <model>` and give me its output. Tell me it is sized for the VRAM and RAM free at that moment.
- **RAM for Qwen4:** it pins its experts in RAM. IQ1_S needs about 9.8 GB available and IQ2_XXS about 11.9 GB. With less, the launcher warns and falls back to a slower mode that reads the experts from disk. Suggest closing the browser first.
- **Never suggest:**
  - `~/models/q4moe/mtp-Qwen4-35B-A3B-Q8_0.gguf` as `-md`: it runs out of VRAM at 16k.
  - A fixed `--moe-cache-mib`: 2000 crashed on long prompts.
  - The IQ2_M quant: it does not fit in 16 GB of RAM, and its PPL is worse than IQ2_XXS.
  - Binaries from ~/Desktop/Projects/llama.cpp-upstream: no MoE cache, no trimmed drafts.
- **Models without an MTP head:** `Qwen3.5-4B-Q4_K_M.gguf` (without -MTP) and `Qwen3.5-0.8B-Q8_0.gguf`. The launcher uses n-gram drafting for them, but the 4B-MTP file is about 2.5x faster.
- **Missing re-tune:** if `scripts/run-tuned.sh --help` does not mention MODE, the December 2026 re-tune is missing from this checkout. Say so instead of improvising flags.
- **Details:** [bench/RESULTS.md](bench/RESULTS.md).
