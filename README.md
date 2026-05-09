# tune-ik-llama

A Claude Code / Codex plugin that gives your agent a procedure for tuning [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) on a VRAM-constrained NVIDIA GPU.

When you ask an agent to "set up this GGUF model on my GPU as fast as possible", the agent loads this skill and walks through a concrete six-phase workflow: detect hardware, predict whether the model will fit, measure baseline speed, diagnose the regime, sweep `--n-cpu-moe`, and push context to the model's native max — instead of guessing flags.

## Why this exists

`ik_llama.cpp` has two interacting features that are easy to get wrong:

- **Auto-spill:** when a model doesn't quite fit on the GPU, the runtime silently pushes more MoE layers to CPU than you asked. This drops generation throughput from ~80 tok/s to ~25 tok/s on 35B-A3B-class MoE models. Speed alone is the symptom — VRAM looks normal.
- **`-rtr` (run-time repack):** repacks tensors to a SIMD-friendly layout. *Required* to escape auto-spill. *Net-negative* on models that already fit. The on-disk `_R4` filename suffix does **not** substitute for `-rtr`.

A typical agent without this skill will pick generic flags, accept the slow regime, and never push context past the user's stated minimum. With this skill loaded, the agent diagnoses by speed, applies `-rtr` only when needed, sweeps `--n-cpu-moe` correctly, and lands on a working command.

## Hardware scope

NVIDIA only (CUDA), Windows / Linux / WSL. Runs `nvidia-smi` to read VRAM dynamically — works on 8 GB, 12 GB, 16 GB, 24 GB cards. AMD ROCm and Apple Silicon are out of scope; the auto-spill rule was derived from CUDA and may not transfer.

## Requirements

- An ik_llama.cpp build (specifically [ikawrakow's fork](https://github.com/ikawrakow/ik_llama.cpp) — `-rtr` and IQ_K_R4 quants are not in stock llama.cpp)
- One or more GGUF model files (the skill recommends imatrix-IQ_K_M / IQ_K_R4 / IQ4_XS quants for best quality-per-byte)
- An NVIDIA GPU with `nvidia-smi` accessible
- Optional: [llama-swap](https://github.com/mostlygeek/llama-swap) if you want a model-switching proxy (the skill outputs llama-swap config on request)

## Installation

### Claude Code

Once published to a marketplace:

```bash
/plugin install tune-ik-llama@<marketplace>
```

Or install directly from this repo:

```bash
/plugin install tune-ik-llama@https://github.com/pmaeria/tune-ik-llama
```

### Codex CLI

```bash
codex plugin install https://github.com/pmaeria/tune-ik-llama
```

### Manual install (any agent)

Copy `skills/tune-ik-llama/` into the agent's skills directory:

- Claude Code: `~/.claude/skills/`
- Codex: `~/.agents/skills/`

The skill auto-loads on next session.

## Usage

Once installed, just describe what you want:

```
"I have an RTX 3060 12 GB and just downloaded Qwen3-30B-A3B-IQ4_K_R4.gguf.
Help me get it running fast with ik_llama.cpp."
```

The agent loads the skill, runs `nvidia-smi`, predicts the regime, runs a baseline, sweeps the right levers, stress-tests, and produces a working `llama-server` command.

## What's included

- `skills/tune-ik-llama/SKILL.md` — the six-phase procedure (loaded into agent context on activation)
- `skills/tune-ik-llama/references/` — progressive-disclosure reference docs:
  - `quant-guide.md` — IQ vs Q vs K vs R4 quants, why imatrix-IQ_K is recommended, where to find them
  - `auto-spill.md` — the auto-spill phenomenon, when `-rtr` helps, detection by speed
  - `empirical-data.md` — measured numbers from Qwen3.6-35B and Gemma-4-26B on a 16 GB 4060 Ti, plus how to scale predictions to 8/12/24 GB cards
  - `output-formats.md` — command-line and llama-swap config templates
- `docs/design.md` — design rationale
- `docs/test-scenarios.md` — TDD pressure scenarios used to verify the skill works

## Development

This skill was developed using [Test-Driven Development for skills](https://github.com/obra/superpowers/blob/main/skills/writing-skills/SKILL.md): adversarial pressure scenarios first (subagents without the skill), measured baseline gaps, wrote SKILL.md to address them, verified compliance, refactored against new rationalizations.

Test scenarios live in `docs/test-scenarios.md`.

## License

MIT — see [LICENSE](LICENSE).
