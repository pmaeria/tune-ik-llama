# Empirical data — measured on a 16 GB RTX 4060 Ti

All numbers below were captured on the same Windows desktop with a 16 GB 4060 Ti, using ik_llama.cpp's `llama-server` and reading `predicted_per_second` from the `timings` block in the chat-completion response. VRAM read from `nvidia-smi`.

These are the "speed ceiling" reference points an agent can use to predict what's reasonable for a given GPU/model class, and to detect when something has gone wrong.

## Final locked configurations on 16 GB

| Model file | Quant | Active params | Ctx | `--n-cpu-moe` | `-rtr` | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B IQ3_K_R4 | IQ3 K-row-interleaved | 3B | 256k | 3 | no | ~95 |
| Qwen3.6-35B-A3B IQ3_K_R4 + mmproj F32 | IQ3 + vision | 3B | 256k | 6 | no | ~85 |
| Qwen3.6-35B-A3B IQ4_K_R4 | IQ4 K-row-interleaved | 3B | 256k | 13 | yes | ~75 |
| Qwopus3.6-35B-A3B IQ3_S | plain IQ3 | 3B | 139k | 0 | no | ~103 |
| Qwopus3.6-35B-A3B IQ4_XS | plain IQ4 | 3B | 256k | 10 | yes | ~82 |
| Gemma 4 26B-A4B IQ4_XS | plain IQ4 | 4B | 256k | 0 | no | ~80 |

## Community data — 8 GB RTX 3070 Ti

Numbers reported by an 8 GB user for **Qwen3.6 35B-A3B** at 64k ctx with q8_0 KV (heavier KV than the q4_0 the skill recommends, kept here for fidelity to the source):

| `--n-cpu-moe` | tok/s | VRAM used | RAM used |
| --- | --- | --- | --- |
| (no flag) | 8.7 | 7.8 GB | 13.6 GB |
| 35 | 27.5 | 4.3 GB | 12.1 GB |
| 30 | 32.5 | 5.6 GB | 12 GB |
| 25 | **40.9** | 6.9 GB (~1.1 GB free) | 12 GB |

Same threshold-jump pattern we measured on 16 GB, just shifted: each `--n-cpu-moe` step ≈ +1.3 tok/s and ~260 MB more VRAM used. Sweet spot at `--n-cpu-moe 25` with ~1 GB free. This is the empirical anchor for the skill's "≥1 GB headroom" rule.

## Patterns to extrapolate to other GPUs

### Speed ceiling scales with bandwidth × active params (NOT VRAM size)

Generation is bandwidth-bound. **tok/s ≈ (effective bandwidth) / (active param bytes per token)**. VRAM determines whether the model *fits*, not how fast it *runs* once it does.

| GPU | VRAM | Memory bandwidth | Native FP4? | Expected ceiling, 3B-active IQ4 |
| --- | --- | --- | --- | --- |
| RTX 3060 12 GB | 12 | 360 GB/s | no | ~95-110 |
| RTX 3070 Ti 8 GB | 8 | 608 GB/s | no | ~140-170 (if it fits) |
| RTX 4060 Ti 16 GB | 16 | 288 GB/s | no | ~80-95 |
| RTX 4070 12 GB | 12 | 504 GB/s | no | ~120-140 |
| RTX 4090 24 GB | 24 | 1008 GB/s | no | ~250-300 |
| RTX 5070 12 GB | 12 | ~672 GB/s | **yes** | ~150-180 (FP4 path), ~165 baseline |
| RTX 5080 16 GB | 16 | ~960 GB/s | **yes** | ~210-260 (FP4 path) |
| RTX 5090 32 GB | 32 | ~1792 GB/s | **yes** | ~400+ (FP4 path) |

Two important caveats:

1. **VRAM ≠ speed.** A 3070 Ti 8 GB (608 GB/s) outpaces a 4060 Ti 16 GB (288 GB/s) for any model that fits on both — even though "16 > 8". Speed scales with bandwidth.
2. **RTX 50-series (Blackwell) has native FP4 / INT4 multiply-accumulate**, which can roughly double throughput on 4-bit quants compared to a same-bandwidth 30/40-series card. The skill's auto-spill rule still holds; the absolute tok/s ceiling is just higher.

These are rough fast-regime ceilings *when the model is fully on GPU*. Pushing weights to CPU drops you toward CPU memory bandwidth (~50-90 GB/s for DDR5 dual-channel desktop, ~60-110 GB/s for DDR5 server), which is why CPU-resident experts dominate latency once you're spilling.

### Total params govern fit, not speed

A 35B-A3B and a 26B-A4B both use ~3-4 GB-of-experts per token at IQ4. The 35B's *file size* is bigger and harder to fit, but once fitted, gen speed is determined by active params, not total. This is why Qwopus 35B IQ3_S at 103 tok/s and Gemma 4 26B IQ4 at 80 tok/s coexist: 35B has fewer active params (3B vs 4B), even though the file is bigger.

### Context length is essentially free at idle

Across measurements at 98k / 128k / 192k / 256k, generation throughput at idle prompt varied by less than 5%. The KV cache only slows generation when it's *filled*, not when it's *allocated*. A prompt with 5k tokens of context will see ~30% slower generation than empty prompt; but setting `-c 256000` versus `-c 32000` makes negligible difference if your prompts are short.

**Implication:** don't be conservative about `-c`. Push it to the model's native max (256k for Qwen3.x, 128k for Gemma 3/4, etc.) once the speed-vs-MoE config is locked.

### KV quantization

`-ctk q4_0 -ctv q4_0` halves KV size compared to `-ctk f16 -ctv f16`. Quality cost is negligible for typical chat workloads. Only fall back to `q8_0` if you observe accuracy degradation in your specific use case.

For 256k ctx on a 35B-A3B Qwen3 at q4_0 KV, the KV cache occupies roughly 5-7 GB. At q8_0 that doubles, which is what eats your VRAM headroom on a 12-16 GB card.

## Use these numbers as expectation anchors

When tuning a new model on a new GPU:

1. Predict the fast-regime ceiling from active-params × bandwidth.
2. If your measured speed is < 50% of that, you're likely in auto-spill — apply the rules in `auto-spill.md`.
3. If measured speed is ≥ 80% of the ceiling, you're likely already in the fast regime — focus on context push.

The numbers above are not lower bounds for "any GPU" — they're the configuration we measured. Your card may be faster (4070 family) or slower (3060 / 4060). The *patterns* (threshold-jump, ctx-is-free, R4-suffix-isn't-runtime, etc.) are what transfer.
