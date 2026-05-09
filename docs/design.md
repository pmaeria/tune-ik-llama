# tune-ik-llama — Design Doc

Date: 2026-05-08

## Purpose

Guide an agent through discovering optimal `ik_llama.cpp` settings for any GGUF model on a VRAM-constrained NVIDIA GPU. Output is a working `llama-server` command line. Optionally also a `llama-swap` config entry, but never assume llama-swap is in use.

## Why this skill exists

Tuning `ik_llama.cpp` for a model that doesn't quite fit on the GPU is non-obvious and full of traps:

- The runtime silently auto-spills MoE experts to CPU when the requested config can't fit, but those auto-spilled experts run *slow* (~25 tok/s on a 35B-A3B model on a 16 GB 4060 Ti) until you pair `-rtr` with explicit `--n-cpu-moe`, at which point speed jumps to 75-100+ tok/s.
- The `_R4` suffix on a GGUF file does NOT substitute for the runtime `-rtr` flag.
- `-rtr` is *net-negative* on models that already fit fully on GPU.
- Tight VRAM headroom does not necessarily mean auto-spill is active — speed is the real signal.
- Once you've found the right MoE/`-rtr` combo, raising context to the model's native max (e.g. 256k for Qwen3) is essentially free up to the VRAM ceiling.

A naïve agent without this knowledge will pick generic flags, accept slow speeds as "just how it is", and never push context.

## Hardware scope

NVIDIA only (CUDA). Windows, Linux, WSL all in. AMD/Apple are out of scope: the auto-spill behavior we're targeting is CUDA-runtime-specific. If `nvidia-smi` is unavailable, the skill aborts with a clear error.

## Activation triggers

The skill's `description` should fire on:

- "tune", "optimize", "set up" + ik_llama.cpp / llama.cpp / a GGUF model
- "fit X model on Y GB GPU"
- "what `--n-cpu-moe` should I use"
- "model is slow"
- "auto-spill", "rtr"
- First-time-getting-a-local-model questions

Triggers should NOT fire on stock llama.cpp questions — the skill must verify ik_llama.cpp specifically (R4/`-rtr` are ik-only).

## Procedure (six phases)

**Phase 1 — Pre-flight.** Verify ik_llama.cpp build (run `llama-server --version` and look for ik-specific output, or accept user assertion). Get GGUF model path. Run `nvidia-smi` to read total VRAM and free VRAM. If the user is choosing a quant, recommend imatrix-IQ_K family (best quality-per-byte; explained in references/quant-guide.md).

**Phase 2 — Predict regime.** Compare model file size vs available VRAM (account for ~1-2 GB Windows desktop overhead, mmproj if vision):
- If `model_size + estimated_KV_at_target_ctx < ~90% of VRAM` → "fits" regime
- Otherwise → "spill-risk" regime

**Phase 3 — Baseline measurement.** Start `llama-server` with conservative starting params (matching predicted regime). Issue a small chat completion via `curl`/`Invoke-WebRequest`. Capture `predicted_per_second` (from `timings`) and current `nvidia-smi` VRAM usage.

**Phase 4 — Diagnose by speed.** This is the critical step. Three regimes:
- **Fast (60-100+ tok/s for 26-35B-A3B class):** model is happy. Skip to Phase 6 ctx push.
- **Auto-spill (20-30 tok/s):** add `-rtr` and start sweeping `--n-cpu-moe` upward in steps of 2. Watch for the threshold jump from ~25 to ~75 tok/s.
- **OOM at startup:** raise `--n-cpu-moe` or lower ctx until it loads.

**Phase 5 — Sweep MoE.** With the regime known, sweep `--n-cpu-moe` 2 at a time around the current value. For "fits" models, lower until VRAM headroom is tight (still ≥500 MiB free); for "spill-risk", find the value just past the threshold jump, then bump up 2 more for headroom.

**Phase 6 — Push ctx and lock.** Raise `-c` toward model's native max (256k for Qwen3, etc.). Speed at idle prompt is roughly flat across the ctx range, so push aggressively. Stress-test with a 5k-token prompt to confirm prefill doesn't OOM. Lock in the highest ctx with ≥500 MiB free.

## Output

The skill produces **one of two output forms**, asked at the end:

1. **Bare `llama-server` command** (default): a multi-line invocation the user can run directly.
2. **`llama-swap` config entry** (opt-in): YAML block to paste into an existing config.yaml, with `127.0.0.1:${PORT}` upstream.

## Repo structure

```
tune-ik-llama/                       # GitHub-publishable Claude Code / Codex plugin
  .claude-plugin/plugin.json         # Claude Code manifest
  .codex-plugin/plugin.json          # Codex manifest
  skills/
    tune-ik-llama/
      SKILL.md                       # <500 words, the procedure
      references/
        quant-guide.md               # IQ vs Q vs K vs R4, why imatrix-IQ_K, model recommendations
        auto-spill.md                # The auto-spill phenomenon, -rtr rule, detection by speed
        empirical-data.md            # Measured numbers from Qwen3.6-35B/Gemma-4-26B on 16 GB
        output-formats.md            # Command vs llama-swap config templates
  docs/
    design.md                        # This doc
    test-scenarios.md                # RED-phase pressure scenarios + baseline gaps
  README.md
  LICENSE
```

References are loaded only when the agent reaches into them (progressive disclosure). SKILL.md links to them by relative path.

## What the skill explicitly does NOT assume

- llama-swap installation or use
- A particular folder layout (no hardcoded paths)
- 16 GB VRAM (always reads from `nvidia-smi`)
- Any specific model
- Windows specifically (Linux/WSL also supported via the same nvidia-smi path)

## Test scenarios for RED phase

1. **Spill-risk model on small GPU:** RTX 3060 12 GB, model is `Qwen3-30B-A3B-IQ4_K_R4.gguf` (~17 GB). Naive agent likely picks generic flags, won't add `-rtr`, won't sweep MoE, will accept ~25 tok/s.
2. **Fits-cleanly model on small GPU:** RTX 3060 12 GB, model is `gemma-3-12b-it-Q4_K_M.gguf` (~7 GB). Naive agent might enable `-rtr` "for safety", or use n-cpu-moe > 0 and lose speed.
3. **Borderline-fits with mmproj:** RTX 4070 12 GB, vision model with mmproj pushing total to ~14 GB. Naive agent probably can't reason about mmproj overhead and picks too low/high a `--n-cpu-moe`.

## Success criteria

For each test scenario, an agent loaded with the skill must:
- Identify the correct regime (fits / spill-risk / OOM).
- Apply the correct levers (`-rtr` on/off, MoE sweep direction).
- Reach a working command line that maximizes speed within VRAM.
- Push ctx beyond the user's stated minimum.

## Out of scope

- AMD / Apple Silicon
- Tensor parallelism across multiple GPUs (skill assumes single-GPU)
- Building ik_llama.cpp from source (assumed already built)
- Choosing between Q-quants and IQ-quants for users who already have a specific GGUF (we recommend IQ for new downloads but don't refuse Q-quants)
