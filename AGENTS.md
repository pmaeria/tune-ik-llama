# Agent context for this repo

This is a Claude Code / Codex plugin that ships one skill: `tune-ik-llama`.

- **End users** installing the plugin: see [README.md](README.md) for install + getting started.
- **Agents working in this repo** (fixing the skill, adding references, etc.): see [docs/design.md](docs/design.md) for the design rationale and [docs/test-scenarios.md](docs/test-scenarios.md) for the RED-phase pressure scenarios used to verify skill changes. Skill edits should follow the TDD discipline in [superpowers `writing-skills`](https://github.com/obra/superpowers/tree/main/skills/writing-skills) — RED (baseline scenario without the skill change) → GREEN (verify the change makes the agent comply) → REFACTOR (close new rationalizations).
- **Skill content** lives at [plugins/tune-ik-llama/skills/tune-ik-llama/SKILL.md](plugins/tune-ik-llama/skills/tune-ik-llama/SKILL.md) with reference docs in the adjacent `references/` directory.
