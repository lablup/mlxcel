# Technical Report: PR #4603 - MIR block diffusion and self-speculation

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4601)
**Languages**: Rust, C++, documentation
**Risk Level**: Medium (the numbers of every DeepSeek-V4 checkpoint change, toward the full forward pass)

## Executive Summary

MIR-11B is a model trained from scratch, and its one set of weights decodes in three ways. The preview checkpoint uses the DeepSeek-V4 architecture. mlxcel could only run the autoregressive one. `--generation-mode diffusion` and `linear_speculative` now run the other two in `mlxcel generate`, `mlxcel serve` and `mlxcel-server`, and `diffusing: true` streams their intermediate text. The work also found and fixed two defects of the DeepSeek-V4 path itself: compressed rows that depended on how tokens were batched, and a cache barrier that halved decode speed.

## 1. Problem Statement

Self-speculation promises the same output as greedy decoding. That only holds when reading 16 tokens at once and reading them one by one give the same logits, and in mlxcel they did not. DeepSeek-V4's overlapping compressor joins each window with the one before it. mlxcel filled that previous window with zeros at the start of every forward call, so in single-token decoding it was always missing. DeepSeek-V4 itself had the same error.

The checkpoint also gives no sign that it is a diffusion model. Its config is a plain `deepseek_v4` config, and the server applied the DeepSeek-V4 prompt encoder, whose role tokens are ordinary text to MIR's vocabulary.

## 2. Measurements

Mac Studio, M3 Ultra, 512 GB, Metal, `test-fast` build.

Single-token decode against one full forward pass of the same build:

| Checkpoint | Top-1 disagreement, before | After | At decided positions, before and after |
|---|---|---|---|
| MIR-11B, 4800 positions | 23.062% | 0.083% | 67, 0 |
| DeepSeek-V4-Flash 4-bit, 2048 positions | 26.709% | 4.248% | 60, 0 |

Autoregressive decode, three interleaved runs per build:

| Checkpoint | Merge base | This PR |
|---|---|---|
| DeepSeek-V4-Flash 4-bit | 8.39 to 8.54 tok/s | 18.89 to 18.97 tok/s |
| MIR-11B | 8.33 to 8.40 tok/s | 14.28 to 14.29 tok/s |

The barrier change behind this speedup leaves the logits byte-identical.

MIR's modes, one run per cell, in tok/s:

| Prompt | `ar` | `linear_speculative` | `diffusion` |
|---|---|---|---|
| English chat | 14.20 | 15.19 | 7.84 |
| Korean chat | 14.16 | 10.90 | 16.79 (repetition loop) |
| Python code | 14.18 | 22.20 | 7.72 |
| 5615-token document | 13.85 | 13.53 | 13.95 |

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Write the draft block to the caches and trim it on rejection | Rejected: compressed pools fold rows together and cannot be rewound |
| **Adopted: passes that only read the caches** | A pass returns the rows it would have written, and only an accepted prefix is appended |
| Keep the zero window and accept the mismatch | Rejected: 23% of the tokens differed, so self-speculation could not be exact |
| A new `model_type` or a config edit to mark MIR | Rejected: published checkpoints would need changing. MIR is recognized by its vocabulary size together with `[MASK]` in the tokenizer |
| A new mode name for self-speculation | Rejected: `linear_speculative` already means this for Nemotron-Labs-Diffusion |
| A separate preview path for MIR | Rejected: four block decoders now share one streaming helper |
| Queue every preview | Rejected: each holds the whole text, so a slow client made memory grow with the square of the length. One preview waits, and a newer one replaces it |
| Evaluate each cache tensor alone | Replaced: about a hundred GPU round trips per token. All go into one evaluation, and a single-token step does not wait for it |

## 4. Implementation

| File | Change |
|---|---|
| `src/models/deepseek_v4_compress.rs`, `deepseek_v4_layer_state.rs` | Compressor window carried in the cache |
| `src/models/deepseek_v4.rs` | One cache evaluation per forward. It includes the sliding window's values, which were never evaluated and kept every step's row alive |
| `src/models/deepseek_v4_canvas.rs` | Read-only block pass, causal pass and commit |
| `src/models/mir/` | Recognition of the checkpoint and both decode loops |
| `src/server/diffusion_worker_mir.rs`, `diffusion_worker_stream.rs`, `model_provider_preview.rs` | Server worker, shared streaming, the single waiting preview |
| `src/server/nld_serve.rs` | Mode validation, and `supports_previews` for the WebUI work in #4602 |

## 5. Verification

- With the carried window disabled, three batching tests fail. The canvas passes leave every cache component unchanged in unit tests.
- On the real checkpoint, `linear_speculative` returned the same ids as greedy `ar` for English, Korean and code. On the 5615-token document it first differs at token 353, where the two best logits are 0.0031 apart.
- Previews, stop strings, tool calls, disconnects and the context limit were checked over HTTP on the real checkpoint.
- The security and performance pass found the slow barrier, the ignored context limit, the unbounded preview queue and failed evaluations that would have aborted the process. All are fixed.

## 6. Limits and Open Points

- `diffusion` is clearly weaker than `ar`: it drops and doubles words, and both Korean runs looped. A search over visibility, position and mask rules found no port error that explains it, and the model card reports loops for this mode. The reference was not run because it needs vLLM on CUDA, so the cause is not proven.
- Not run: CUDA, ROCm and the OpenXLA tests.
- The `nvfp4/` export does not load yet. The model card's recommended numbers are for that export.
- DiffusionGemma, LLaDA-2 MoE and Nemotron-Labs-Diffusion still ignore `--ctx-size` in their own decode loops, and DeepSeek-V4.1 still evaluates its cache one tensor at a time. Both predate this PR.

## 7. Learning Points

- Test a cached decoder at more than one width. A model with a wrong cache can still write fluent text, and only a trace against the full forward pass showed the 23%.
- A speedup claim needs a fair baseline. Self-speculation looked 1.2 to 2.5 times faster than `ar` until the barrier was fixed. It now wins on code and slightly on English.
