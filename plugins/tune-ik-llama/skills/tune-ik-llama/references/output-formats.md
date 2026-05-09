# Output formats

After tuning, hand the user one of these. Default is the bare command. Offer the llama-swap config only if the user has llama-swap or asks about model switching.

## 1. Bare `llama-server` command (default)

Multi-line invocation the user can paste into a terminal or save to a script.

**Linux / macOS / WSL:**

```bash
~/ik_llama.cpp/build/bin/llama-server \
  -m ~/models/MODEL.gguf \
  -ngl 99 \
  --n-cpu-moe N \
  -rtr \                      # only if auto-spill diagnosed
  -fa 1 \
  -ctk q4_0 -ctv q4_0 \
  -c CTX \
  -t 8 \
  --jinja \
  --host 0.0.0.0 --port 8080
```

**Windows PowerShell:**

```powershell
& "C:\path\to\llama-server.exe" `
  -m "C:\path\to\MODEL.gguf" `
  -ngl 99 `
  --n-cpu-moe N `
  -rtr `                     # only if auto-spill diagnosed
  -fa 1 `
  -ctk q4_0 -ctv q4_0 `
  -c CTX `
  -t 8 `
  --jinja `
  --host 0.0.0.0 --port 8080
```

**Vision models** also need `--mmproj /path/to/mmproj.gguf`.

**Qwen3 reasoning** also needs `--reasoning-budget -1` to allow unbounded `<think>` blocks.

Drop flags that don't apply:
- No `-rtr` if model fits cleanly on GPU.
- No `--mmproj` for text-only.
- No `--reasoning-budget` for non-reasoning models.

## 2. `llama-swap` config entry (opt-in)

For users running llama-swap so multiple models share one OpenAI-compatible endpoint and swap on demand.

```yaml
models:
  MODEL_ID:
    name: "Display Name"
    description: "Quant — N ctx — flags summary"
    cmd: |
      /path/to/llama-server
      -m /path/to/MODEL.gguf
      -ngl 99
      --n-cpu-moe N
      -rtr
      -fa 1
      -ctk q4_0 -ctv q4_0
      -c CTX
      -t 8
      --jinja
      --host 127.0.0.1 --port ${PORT}
```

Notes:

- `${PORT}` is auto-assigned by llama-swap. Do not hardcode a port for the upstream server.
- Bind upstream to `127.0.0.1` (only llama-swap reaches it). Llama-swap itself binds publicly.
- `proxy:` line is optional — defaults to `http://localhost:${PORT}` which matches the cmd above.
- For startup time on big models, set `healthCheckTimeout: 600` at the top of `config.yaml`.

## 3. Brief tuning summary to give the user

Include in the final response:

```
Final settings:
  Quant:        <e.g. IQ4_XS>
  --n-cpu-moe:  <N>
  -rtr:         <yes/no>
  -c (ctx):     <CTX>
  -ctk/-ctv:    q4_0
  Measured:     ~<X> tok/s, <Y> MiB VRAM headroom
  Stress test:  <pass/fail at 5k-token prompt>
```

Plus a one-line explanation of the regime ("model fits cleanly" / "auto-spill escaped via -rtr + n-cpu-moe=N") so the user knows *why* these flags.
