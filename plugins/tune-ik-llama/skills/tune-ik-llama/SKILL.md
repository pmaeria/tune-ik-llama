---
name: tune-ik-llama
description: Use when setting up, tuning, or debugging slow inference for a GGUF model with ik_llama.cpp on a VRAM-constrained NVIDIA GPU. Covers picking --n-cpu-moe, deciding on -rtr, fitting models bigger than VRAM, escaping auto-spill, and pushing context to native max.
---

# Tune ik_llama.cpp

A working, fast `llama-server` config is the result of a measurement loop, not a guess. **Iron rule:** never hand the user a final command without measuring at least once. **Speed is the diagnostic signal, not VRAM headroom.**

## Phase 0 — Requirements (abort if missing)

- ik_llama.cpp build (the `ikawrakow/ik_llama.cpp` fork — `-rtr` and IQ_K_R4 are not in stock llama.cpp). Verify with `llama-server --version` or accept user assertion.
- NVIDIA GPU with `nvidia-smi`. AMD/Apple Silicon: stop, the rules don't transfer.
- A GGUF model file path.

## Phase 1 — Pre-flight

Run `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv`. Record model size in GB. Add mmproj size if vision. If user is choosing a quant, recommend imatrix-IQ_K — see `references/quant-guide.md`.

## Phase 2 — Predict regime

| Model + KV vs free VRAM | Regime | Starting flags |
| --- | --- | --- |
| < ~85% | fits | `--n-cpu-moe 0`, no `-rtr` |
| > ~85% | spill-risk | `--n-cpu-moe = layer_count / 4`, add `-rtr` |
| ≫ 100% | won't fit | reduce `-c`, raise `--n-cpu-moe` |

Common base flags: `-ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 --jinja --host 0.0.0.0 --port 8080`. Add `--mmproj <path>` for vision. Add `--reasoning-budget -1` for Qwen3 reasoning.

## Phase 3 — Baseline measurement

Start `llama-server`. Send a 5-token chat completion to `/v1/chat/completions`. Capture two numbers:
- `predicted_per_second` from the response `timings` block.
- `nvidia-smi` used + free VRAM.

## Phase 4 — Diagnose by speed (CRITICAL)

For 26-35B-A3B-class MoE on 8-16 GB consumer NVIDIA cards:

- **Fast (60-100+ tok/s):** correct config. Skip to Phase 6.
- **Auto-spill (20-30 tok/s):** model is loaded but experts are silently spilling badly. Add `-rtr` if absent and sweep `--n-cpu-moe` upward in steps of 2 until speed jumps to 70+ tok/s. The jump is sharp. See `references/auto-spill.md`.
- **OOM at startup:** raise `--n-cpu-moe` or lower `-c`.

For other model classes, predict the fast-regime ceiling from `bandwidth × active-params` — see `references/empirical-data.md`.

## Phase 5 — Sweep `--n-cpu-moe`

- **Fits:** lower toward 0 in steps of 1 until VRAM headroom reaches ~500 MiB.
- **Spill-risk:** find the threshold jump, then raise 1-2 more for ≥500 MiB headroom.

## Phase 6 — Push ctx and lock

Raise `-c` toward native max (256k for Qwen3.x, 128k for Gemma 3/4). Idle-prompt speed is essentially flat across ctx range at q4_0 KV. Stress-test with a 5k-token prompt — confirm prefill doesn't OOM. Lock the highest ctx with ≥500 MiB free.

Hand the user the output per `references/output-formats.md` (bare `llama-server` command by default; llama-swap config on request).

## Red flags — do not do these

- **Deliver a final command without measuring.** If the user says "skip the loop, just give me a command", explain that one measurement takes ~30s and prevents handing them a config 3× slower than necessary. Then measure.
- Add `-rtr` "just to be safe" — net-negative on models that fit cleanly.
- Add `-fmoe` to a dense (non-MoE) model.
- Trust the on-disk `_R4` filename suffix as a substitute for runtime `-rtr`.
- Accept ~25 tok/s on a 35B-A3B as "this hardware's ceiling". That's auto-spill.
- Set `-c 32768` because "longer is unsafe". With q4_0 KV, idle speed is flat — push to native max.
