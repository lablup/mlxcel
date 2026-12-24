# Technical Report: PR #4364 - Settle three OpenXLA decode choices by measurement

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4255)
**Languages**: Rust (OpenXLA crate, comments only), Markdown
**Risk Level**: Low (no runtime or default change)

## Executive Summary

Three conservative OpenXLA decode choices from #4202 and #4234 were measured on a GB10, and all three stay. Aggressive IREE fusion does not compile for GLM-4.5-Air within 600 s, and it fails outright for the Gemma 3n and Gemma 4 E2B / E4B decodes. A lockstep decode graph for per-layer attention tables gives the same tokens as the ragged graph at the same speed.

## 1. Problem Statement

| Choice | Why it was made | Open question |
|---|---|---|
| A multi-row decode with MoE top-k above 6 uses the IREE default flags | With aggressive fusion, a cut-down GLM graph did not compile in 170 s | Does it finish in 600 s, and is it faster? |
| Decodes with per-layer input embeddings use the default flags | Aggressive fusion failed to compile (#3363, #4234) | Is this still so on the pinned IREE 3.14.0? |
| The uniform batched decode refuses per-layer attention tables | It has one head shape for every layer | Would a lockstep graph be faster than the ragged one? |

## 2. Technical Decisions

A choice changes only when the alternative is correct and faster by more than the run-to-run spread.

| Choice | Decision | Reason |
|---|---|---|
| Top-k above 6 | Kept | The alternative does not compile at batch 4 or 8 |
| Per-layer input embeddings | Kept | The alternative does not compile, single-row or ragged |
| Uniform decode refusal | Kept | Differences are 0.6% or less, inside the spread, and the graph could serve only rows of equal length |

No environment override was added, because no default changed. The flag switch, the lockstep prototype and the timing driver were temporary and are not in the PR.

## 3. Implementation Details

| File | Change |
|---|---|
| `README.md` | New section with the choices, the results and the rates |
| `src/iree.rs` | The flag comment records the IREE 3.14.0 recheck and the 600 s bound |
| `src/emitter/model.rs` | The refusal comment points to the measurement |

The files are in `src/lib/mlxcel-xla/`. The prototype changed about 45 lines of the ragged emitter. It used row 0's position for every row, one shared key mask, and one KV write per layer instead of one per row.

## 4. Verification

GB10, IREE 3.14.0, CUDA, greedy, 512-token prompts. Each run held its own `gpu-lock` with no other GPU process. Each compile time is a single measurement.

### Top-k above 6: GLM-4.5-Air 4-bit, ragged

| Batch | Flags | Decode compile | Decode tok/s (one 16-token run) |
|---|---|---|---|
| 4 | default | 40 s | 1.069 |
| 4 | aggressive fusion | not finished in 600 s | none |
| 8 | default | 50 s | 1.116 |
| 8 | aggressive fusion | not finished in 600 s | none |

### Per-layer input embeddings: ragged, batch 4

| Checkpoint | Flags | Decode compile | Decode tok/s (one 16-token run) |
|---|---|---|---|
| gemma-4-e2b-it-4bit | default | 11 s | 28.95 |
| gemma-4-e2b-it-4bit | aggressive fusion | `'func.func' op failed to distribute` | none |
| gemma-4-e4b-it-4bit | default | 20 s | 11.63 |
| gemma-4-e4b-it-4bit | aggressive fusion | same failure | none |

The single-row E2B decode and the Gemma 3n E2B decode fail the same way.

### Per-layer attention tables

Three alternating runs per graph. Each cell gives the median, then the runs in order.

| Checkpoint | Batch | Ragged tok/s | Lockstep tok/s | Decode compile, ragged / lockstep |
|---|---|---|---|---|
| gemma-4-31b-it-4bit | 4 | 2.473 (2.463, 2.473, 2.484) | 2.458 (2.454, 2.458, 2.497) | 19 s / 15 s |
| gemma-4-31b-it-4bit | 8 | 5.051 (5.021, 5.186, 5.051) | 5.031 (5.031, 5.196, 5.024) | 31 s / 18 s |
| llama-4-scout-17b-16e-instruct-4bit | 4 | 1.004 (1.004, 1.002, 1.004) | 1.008 (0.998, 1.008, 1.037) | 20 s / 19 s |
| llama-4-scout-17b-16e-instruct-4bit | 8 | 1.151 (1.162, 1.151, 1.139) | 1.150 (1.146, 1.152, 1.150) | 39 s / 22 s |

- Lockstep and ragged tokens are identical in every run, so no near-tie had to be judged.
- Gemma 4 31B generated 128 tokens. Scout generated 48, not the 128 the issue asks for, because one step takes 4 to 7 s.
- The context capacity was 640, except 1024 for E2B and E4B.
- `mlxcel-xla` clippy with `iree` and the eight `decode_flags` tests pass. No test expectation changed.

## 5. Caveats and Follow-ups

- The speed cost of the default flags on top-8 and per-layer-embedding decodes is unknown, because the fused graphs do not compile.
- With GLM's top-k lowered to 6, both flag sets compile. Aggressive fusion then gave identical tokens and 1.473 against 1.381 tok/s at batch 4, the median of three 16-token runs each. A top-k selection that does not unroll one argmax-and-mask step per expert might bring that 7% to top-8 models. This was not tried and no issue was filed.
- Prefill is slow: about 71 s per 512-token prompt on GLM, 86 s on Scout and 21 s on Gemma 4 31B. It was not part of this issue.
- The numbers describe the GB10 only. Metal and HIP were not run.
