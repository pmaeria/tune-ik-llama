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

Add this repo as a marketplace, then install the plugin:

```
/plugin marketplace add pmaeria/tune-ik-llama
/plugin install tune-ik-llama@tune-ik-llama
```

The first line registers `https://github.com/pmaeria/tune-ik-llama` as a marketplace named `tune-ik-llama`. The second installs the plugin from that marketplace. After install, run `/reload-plugins` (or restart Claude Code) so the skill becomes available.

### Codex CLI

The repo also ships a Codex plugin manifest at `plugins/tune-ik-llama/.codex-plugin/plugin.json`. Install with:

```bash
codex plugin install https://github.com/pmaeria/tune-ik-llama
```

(Codex install path may vary by version — see Codex docs.)

### Manual install (any agent)

Clone the repo and copy the skill into your agent's skills directory:

```bash
git clone https://github.com/pmaeria/tune-ik-llama
cp -r tune-ik-llama/plugins/tune-ik-llama/skills/tune-ik-llama ~/.claude/skills/
# or for Codex: ~/.agents/skills/
```

The skill auto-loads on next session.

## Usage

Once installed, just describe what you want:

```
"I have an RTX 3060 12 GB and just downloaded Qwen3-30B-A3B-IQ4_K_R4.gguf.
Help me get it running fast with ik_llama.cpp."
```

The agent loads the skill, runs `nvidia-smi`, predicts the regime, runs a baseline, sweeps the right levers, stress-tests, and produces a working `llama-server` command.

## What's included

```
.claude-plugin/marketplace.json       # Marketplace manifest (so /plugin marketplace add works)
plugins/tune-ik-llama/
  .claude-plugin/plugin.json          # Claude Code plugin manifest
  .codex-plugin/plugin.json           # Codex plugin manifest
  skills/tune-ik-llama/
    SKILL.md                          # Six-phase procedure (loaded into agent context on activation)
    references/
      quant-guide.md                  # IQ vs Q vs K vs R4, recommendations
      auto-spill.md                   # The phenomenon, -rtr rule, threshold-jump data
      empirical-data.md               # Measured configs on 16 GB 4060 Ti + GPU bandwidth scaling
      output-formats.md               # Bare command vs llama-swap config templates
docs/
  design.md                           # Design rationale
  test-scenarios.md                   # RED-phase pressure scenarios + baseline gaps
```

## Development

This skill was developed using [Test-Driven Development for skills](https://github.com/obra/superpowers/blob/main/skills/writing-skills/SKILL.md): adversarial pressure scenarios first (subagents without the skill), measured baseline gaps, wrote SKILL.md to address them, verified compliance, refactored against new rationalizations.

Test scenarios live in `docs/test-scenarios.md`.

## License

MIT — see [LICENSE](LICENSE).
