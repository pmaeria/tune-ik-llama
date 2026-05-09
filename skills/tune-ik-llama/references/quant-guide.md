# Quant guide for ik_llama.cpp

## Recommendation hierarchy (best first)

For a model you don't already have, recommend in this order:

1. **`IQ4_K_R4`** (or `IQ3_K_R4` for tighter VRAM) — ik_llama.cpp's row-interleaved K-quants. Small file, good quality. The `_R4` layout is friendly for hybrid GPU/CPU inference where some experts spill to CPU.
2. **`IQ4_XS` / `IQ3_S`** — plain (non-interleaved) IQ quants. Slightly smaller files than `_K_R4`. Best when the model fits fully on GPU; if it doesn't fit, pair with `-rtr` at runtime to get the row-interleaved layout in memory.
3. **`Q4_K_M` / `Q5_K_M`** — older K-quant family, well-tested but heavier per byte than IQ.
4. **`IQ2_M` / `IQ2_XS`** — only when the model otherwise wouldn't fit at all. Quality drops noticeably.

**Always prefer `imatrix`-calibrated variants** when available (filenames usually contain `imatrix` or `Imatrix`). Imatrix calibration uses statistical analysis of activations to keep important weights at higher precision — significant quality bump for the same file size.

## Suffix decoder

| Suffix | Meaning |
| --- | --- |
| `_K` | K-quants — non-uniform per-block scales, better than legacy `_0` / `_1` |
| `_K_M` | "Medium" K-quant — balanced size/quality |
| `_K_S` | "Small" K-quant — smaller, slightly worse quality |
| `_K_R4` | Row-interleaved K-quant — laid out in 4-row blocks for SIMD-friendly hybrid inference. **Does NOT mean you can skip `-rtr`** at runtime when the model triggers auto-spill. |
| `_XS` | Extra-small variant of an IQ family |
| `IQ` | Importance-weighted quant family — uses imatrix to keep critical weights at higher precision |
| `imatrix` / `Imatrix` | Built with imatrix calibration data |

## Where to find good GGUFs

| Source | Notes |
| --- | --- |
| `bartowski` (HuggingFace) | High-quality imatrix-IQ_K builds for most popular models |
| `unsloth` (HuggingFace) | IQ4_XS, IQ4_NL, dynamic quants |
| `mradermacher` (HuggingFace) | Wide model coverage including newer/MoE models |
| Original model repos | Often have official Q4_K_M / Q8_0 |

For ik-specific quants like `IQ4_K_R4`, look for builds explicitly labeled for ik_llama.cpp. They're not always available; for a plain IQ_K model, you can simulate the R4 benefit at runtime with `-rtr` (run-time repack).

## Active-params sanity check

For MoE models like Qwen3-A3B (3B active), Qwen3-A4B (4B active), Mixtral-8x7B-A14B etc., **generation speed is bounded by active params, not total params**. A 30B-A3B at IQ4 reads ~1.6 GB per token from VRAM/RAM, so on a card with ~360 GB/s effective bandwidth (RTX 3060/4060), the *theoretical* idle ceiling is ~225 tok/s. In practice you'll see 70-100+ tok/s when fully on GPU.

If your prediction is well below that, something is wrong (likely auto-spill — see `auto-spill.md`).
