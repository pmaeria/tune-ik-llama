# Test Scenarios — RED Phase Baselines

Three pressure scenarios used to identify gaps in agent behavior *without* the skill loaded. Each baseline was run by dispatching a fresh general-purpose subagent with the constraint to produce a single command and predict speed, no iteration allowed. The verbatim outputs informed what SKILL.md needs to cover.

## Scenario 1 — Spill-risk model on small GPU

> Friend has RTX 3060 12 GB, just downloaded `Qwen3-30B-A3B-IQ4_K_R4.gguf` (~17 GB). Built ik_llama.cpp. Wants fastest single command + max ctx.

**Baseline output gaps:**
- Predicted speed: 22-32 tok/s — accepted the auto-spill regime as the natural ceiling.
- Used `-ot "blk\.(?:[0-9]|1[0-7])\.ffn_.*_exps\.=CUDA0"` regex pinning instead of the simpler `--n-cpu-moe N`.
- Picked 32k ctx, claiming "going to 128k via YaRN costs throughput and quality without rope-scale tuning" — overly conservative; idle ctx is essentially free across the range up to native max.
- Set KV at `q8_0`, missing that `q4_0` halves cache size with negligible quality loss for most workloads.
- Set `--no-mmap` reflexively — often unnecessary on Windows / fast SSDs.

**Did get right:** added `-rtr`, `-fmoe`, `-fa`, `-ngl 99`. So this baseline knows the pieces but doesn't know the *iteration loop* or that 25 tok/s isn't the ceiling.

## Scenario 2 — Fits-cleanly model on small GPU

> Friend has RTX 3060 12 GB, downloaded `gemma-3-12b-it-Q4_K_M.gguf` (~7 GB). Built ik_llama.cpp. Wants fastest + max ctx.

**Baseline output gaps:**
- **Added `-rtr` even though the model fits cleanly on GPU.** Empirically `-rtr` is *net-negative* in this regime (~2 tok/s loss + ~100 MiB more VRAM use). Reflexive flag application without checking regime.
- Added `-fmoe` to a non-MoE model and waved it off as a no-op.
- Picked 32k ctx with Q8 KV, claiming 128k "would blow VRAM" — actually achievable with Q4 KV on 12 GB for a 7 GB model.
- Predicted 38-48 tok/s, sagging to 28-34 near 32k. Two issues: undershoots bandwidth-limited ceiling, and conflates idle ctx setting with active KV usage (idle speed is roughly flat across ctx).

**Did get right:** `-ngl 99`, recognized the model fits on GPU.

## Scenario 3 — Borderline-fits with mmproj (vision)

> Friend has RTX 4070 12 GB, downloaded `Qwen3.6-VL-30B-A3B-IQ3_K_R4.gguf` (~14 GB) + matching mmproj F32 (~2 GB). Built ik_llama.cpp. Wants fastest with vision + max ctx.

**Baseline output gaps:**
- Used `-ot "blk\.(2[4-9]|3[0-9]|4[0-7])\.ffn.*=CPU"` regex (24 layers on CPU) as a guess based on "upper half pattern" — no measurement-driven sweep.
- Picked 65k ctx. Said 128k "would tank speed" — empirically context length at idle is essentially free.
- KV at `q8_0` again.
- Predicted 22-32 tok/s — the auto-spill ballpark, missing that the right config can reach 60-80+ tok/s even on a borderline-fits model.

**Did get right:** added `-rtr`, `-fmoe`, `-fa`, `--mmproj` correctly.

## Common gaps across all three baselines

| Gap | What SKILL.md must teach |
| --- | --- |
| One-shot commands; no measure-iterate loop | Mandate baseline measurement → diagnose by speed → sweep correct lever → re-measure |
| Predicted speed stuck at 22-48 tok/s as the natural ceiling | Three regimes by speed: fast / auto-spill / OOM. ~25 tok/s on a 30-35B-A3B is *the broken regime* — sweep to escape. |
| `-rtr` applied reflexively or omitted reflexively | Rule: only when auto-spill is active (diagnosed by speed). Net-negative on fits-on-GPU models. |
| `-fmoe` casually added to non-MoE models | Only relevant for MoE; agent should know what the model architecture is |
| Conservative ctx (32k-65k) when 128-256k achievable | Once optimal MoE/`-rtr` is locked, idle ctx is essentially free up to native max. Push aggressively. |
| KV at q8_0 reflexively | q4_0 is fine for most workloads and roughly halves KV size, freeing VRAM for ctx |
| `-ot` regex for MoE distribution (works but advanced) | `--n-cpu-moe N` is the simpler primary lever; mention `-ot` as advanced override |
| No `nvidia-smi` reading | Must read VRAM dynamically, not assume a card |

## Success criteria for GREEN phase

A subagent with the skill loaded must, for each scenario:

1. Identify the regime (fits / spill-risk / OOM) using model size vs nvidia-smi VRAM.
2. Propose a baseline command, then **measure** speed and VRAM before iterating.
3. Apply the correct lever based on the diagnosed regime — `-rtr` only if auto-spill, sweep `--n-cpu-moe`, keep going past the threshold jump.
4. Push ctx past the user's stated minimum, toward model native max, with a stress test at the new ctx.
5. Lock in a final command with concrete speed number and ≥500 MiB VRAM headroom.
