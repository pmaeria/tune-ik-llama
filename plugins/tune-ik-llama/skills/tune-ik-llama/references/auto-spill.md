# Auto-spill — the single most important phenomenon to understand

## What it is

When ik_llama.cpp can't fit the model + KV cache + compute buffers in your requested config (e.g. `-ngl 99 --n-cpu-moe 0` on a model that's bigger than your VRAM), the runtime **silently pushes more MoE expert layers to CPU than you asked**. The model loads — it doesn't OOM. But CPU-resident experts run dramatically slower than GPU-resident ones, so generation throughput craters.

**On a 16 GB 4060 Ti, a 35B-A3B IQ4_XS in this state runs at ~25-30 tok/s. The same model with the right flags runs at ~80 tok/s.** Same VRAM usage in both cases — only speed gives it away.

## Detection: by speed, not VRAM

VRAM headroom is **not** a reliable signal. Both regimes show "model used ~99% of VRAM":

- A model that *fits* with tight headroom: 90+ tok/s, 150 MiB free.
- A model that's *auto-spilling*: 25 tok/s, 150 MiB free.

**The reliable signal is generation throughput.** Auto-spill is consistently **3-5× slower** than the fast regime *on the same card*. Use this relative rule rather than absolute tok/s numbers — fast-regime speed depends on memory bandwidth and FP4/INT4 hardware support, not on VRAM size:

- A 3070 Ti 8 GB (608 GB/s) is actually faster than a 4060 Ti 16 GB (288 GB/s) for inference workloads.
- RTX 50-series Blackwell cards have native FP4 / INT4 multiply-accumulate, which can roughly double throughput on 4-bit quants vs the same bandwidth on Ada (40-series) or Ampere (30-series).

So the diagnosis is: predict the card's fast-regime ceiling from bandwidth (see `empirical-data.md`), measure, and if you're getting 3-5× less than that, you're auto-spilling. Applying `-rtr` plus *enough* `--n-cpu-moe` jumps you up — the jump is sharp, you'll see it immediately.

## The `-rtr` flag

`-rtr` (run-time repack) tells ik_llama.cpp to repack tensors into a row-interleaved (R4) layout at load time. The repacked layout is SIMD-friendly on CPU and matters specifically for the experts that end up CPU-resident.

**Crucial: the on-disk `_R4` filename suffix does NOT substitute for `-rtr`.** The runtime layout is what matters. We tested `Qwen3.6-35B-A3B-IQ4_K_R4.gguf` (which is R4 on disk) and it still auto-spilled at ~25 tok/s without `-rtr`; with `-rtr` + `--n-cpu-moe 13` it hit 75 tok/s.

**Equally crucial: never apply `-rtr` preemptively.** When the model fits cleanly on GPU, `-rtr` is *net-negative* (~2 tok/s loss + slightly more VRAM use). Diagnosis matters.

## Decision rule

```
After baseline measurement, compare predicted_per_second to the
expected fast band for your VRAM tier (table above):

  In the fast band
    → No -rtr. Just optimize -c (context).

  Far below the fast band (auto-spilling)
    → Add -rtr.
    → Sweep --n-cpu-moe upward in steps of 2.
    → Watch for the threshold jump (sharp 3-5x speedup).
    → Past threshold, raise enough to leave ≥1 GB free VRAM.

  OOM at startup
    → Raise --n-cpu-moe (more on CPU) or lower -c (less KV).
```

## On 8 GB cards (community-reported data)

A 3070 Ti 8 GB user published these numbers for **Qwen3.6 35B-A3B** at 64k ctx with q8_0 KV (less aggressive KV than the skill's q4_0 default). The pattern matches our 16 GB measurements — same auto-spill regime, same threshold-jump, just shifted because more layers must be CPU-resident:

| `--n-cpu-moe` | tok/s | VRAM used |
| --- | --- | --- |
| (no flag) | 8.7 | 7.8 GB (auto-spill) |
| 35 | 27.5 | 4.3 GB |
| 30 | 32.5 | 5.6 GB |
| 25 | **40.9** | 6.9 GB (~1.1 GB free) |

Each `--n-cpu-moe` step ≈ +1.3 tok/s and ~260 MB more VRAM used. The user settled on `--n-cpu-moe 25` with ~1 GB free; pushing to 24 or lower would have OOM'd. This is the empirical source of the skill's "**≥1 GB headroom**" rule. 800 MB is the absolute floor — below that, vision encode spikes, large-prompt prefill buffers, or background VRAM consumption will OOM.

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
