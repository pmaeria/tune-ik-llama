# Auto-spill — the single most important phenomenon to understand

## What it is

When ik_llama.cpp can't fit the model + KV cache + compute buffers in your requested config (e.g. `-ngl 99 --n-cpu-moe 0` on a model that's bigger than your VRAM), the runtime **silently pushes more MoE expert layers to CPU than you asked**. The model loads — it doesn't OOM. But CPU-resident experts run dramatically slower than GPU-resident ones, so generation throughput craters.

**On a 16 GB 4060 Ti, a 35B-A3B IQ4_XS in this state runs at ~25-30 tok/s. The same model with the right flags runs at ~80 tok/s.** Same VRAM usage in both cases — only speed gives it away.

## Detection: by speed, not VRAM

VRAM headroom is **not** a reliable signal. Both regimes show "model used ~99% of VRAM":

- A model that *fits* with tight headroom: 90+ tok/s, 150 MiB free.
- A model that's *auto-spilling*: 25 tok/s, 150 MiB free.

**The reliable signal is generation throughput.** For 26-35B-A3B class MoE models on consumer NVIDIA cards (8-16 GB), expect:

| Regime | Symptom |
| --- | --- |
| Fast | 60-100+ tok/s |
| Auto-spill | 20-30 tok/s |
| OOM | server fails to start |

If you're seeing the auto-spill range, applying `-rtr` plus *enough* `--n-cpu-moe` will jump you to the fast regime. Empirically the jump is sharp — you'll go from ~25 tok/s to ~75 tok/s by raising `--n-cpu-moe` past a model-specific threshold while `-rtr` is set.

## The `-rtr` flag

`-rtr` (run-time repack) tells ik_llama.cpp to repack tensors into a row-interleaved (R4) layout at load time. The repacked layout is SIMD-friendly on CPU and matters specifically for the experts that end up CPU-resident.

**Crucial: the on-disk `_R4` filename suffix does NOT substitute for `-rtr`.** The runtime layout is what matters. We tested `Qwen3.6-35B-A3B-IQ4_K_R4.gguf` (which is R4 on disk) and it still auto-spilled at ~25 tok/s without `-rtr`; with `-rtr` + `--n-cpu-moe 13` it hit 75 tok/s.

**Equally crucial: never apply `-rtr` preemptively.** When the model fits cleanly on GPU, `-rtr` is *net-negative* (~2 tok/s loss + slightly more VRAM use). Diagnosis matters.

## Decision rule

```
After baseline measurement, look at predicted_per_second:

  Fast (60-100+ tok/s for 26-35B-A3B class)
    → No -rtr. Just optimize -c (context).

  Auto-spill (20-30 tok/s)
    → Add -rtr.
    → Sweep --n-cpu-moe upward in steps of 2.
    → Watch for the threshold jump (sharp 25 → 75+ tok/s).
    → Past threshold, raise 1-2 more for headroom.

  OOM at startup
    → Raise --n-cpu-moe (more on CPU) or lower -c (less KV).
```

## The threshold-jump pattern (real data, 16 GB 4060 Ti)

`Qwopus3.6-35B-A3B-v1-IQ4_XS.gguf` (17.6 GB), `-rtr`, ctx 98k:

| `--n-cpu-moe` | tok/s | VRAM free |
| --- | --- | --- |
| 6  | 30  | 166 MiB |
| 8  | 84.6 | 264 MiB |  ← threshold jump |
| 10 | 83.2 | 1097 MiB |
| 12 | 79.4 | 1902 MiB |
| 18 | 72.1 | 4346 MiB |

`Qwen3.6-35B-A3B-IQ4_K_R4.gguf` (18.5 GB), same setup:

| `--n-cpu-moe` | tok/s | VRAM free |
| --- | --- | --- |
| 10 | 34  | 132 MiB |
| 11 | 75  | 159 MiB |  ← threshold jump
| 13 | 74.5 | 662 MiB |
| 14 | 70  | 1027 MiB |

Pattern: threshold jumps where the explicit offload becomes *enough* that the runtime stops auto-spilling on top. After that, more offload just trades 1-3 tok/s for safer VRAM headroom.

## Why VRAM headroom isn't the diagnosis

When auto-spill is active, the runtime is carefully filling VRAM right up to the wall — that's why headroom is always tight. The same is true for a "fits cleanly with all the headroom we have" config that's pushed ctx hard. You can't tell them apart by `nvidia-smi` alone. Read the speed.
