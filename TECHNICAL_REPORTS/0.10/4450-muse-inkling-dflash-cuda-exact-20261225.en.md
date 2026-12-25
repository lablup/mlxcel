# PR #4450 - Muse Glimmer and Inkling 2 DFlash verify exact on CUDA

**Date**: 2026-12-25
**Status**: Partial (implements #4419; Glimmer byte identity past 256 cached positions holds only with `MLXCEL_SDPA_DETERMINISTIC=1`)
**Languages**: Rust, Markdown
**Risk Level**: Medium (verify kernels and probed widths change on a CUDA default device; Metal, ROCm and CPU take the previous code and were not measured)

## Executive Summary

On GB10 the block-versus-chain probe declined every DFlash-family drafter for Muse Glimmer 1.0 and Inkling 2 Mini, so both families decoded classically. A CUDA verify block now runs the kernels a one-token decode step runs, the probe passes for every pairing in the issue, and a server with each drafter drafts. Glimmer is 20 to 46% faster than classic decode on code and 7 to 29% on prose on the 4-bit target, 31 to 62% on OptiQ 4-bit and 2 to 3.4 times as fast on bf16. Inkling 2 Mini is byte-identical to classic decode but not faster.

## 1. Problem

After #4400 (PR #4438) a server dropped the DFlash dispatch for these two families at startup, because a multi-row verify block did not reproduce the bytes of the single-token chain. The row-invariant kernels both families relied on are Metal only. The goal of #4419 is drafting that is both exact and fast on GB10.

## 2. Root cause per family

`verify_block_vs_chain_per_op` (one in `models::muse_glimmer::exactness_diag_tests`, one in `models::inkling2::exactness_diag_tests`) records each projection, norm, attention output, activation and layer output of a verify block and of the single-token chain, and names the first stage whose bytes differ. On main at `40c3dc4c7`:

| Checkpoint | Width, prompt | First differing stage | Differing bytes |
|---|---|---|---|
| `muse-glimmer-30b-4bit` | 2 and 4 rows, 8 tokens | none (every one of 940 stages equal) | 0 |
| `muse-glimmer-30b-4bit` | 8 rows, 8 tokens | layer 0 `q_proj`, row 0 | 2622 of 8192 |
| `muse-glimmer-30b-4bit` | 4 rows, 300 tokens | layer 0 attention (`sdpa`), row 0 | 881 of 8192 |
| `muse-glimmer-30b-4bit` | 4 rows, 2080 tokens (past the 2048 window) | layer 0 attention (`sdpa`), row 0 | 813 of 8192 |
| `muse-glimmer-30b` (bf16) | 4 rows, 8 tokens | layer 0 `q_proj`, row 0 | 6 of 8192 |
| `inkling-2-mini-4bit` | 8 rows, 32 tokens | visit 0 attention (`sdpa`), row 6 | 1 of 6144 |
| `inkling-2-mini-4bit` | 2 rows, 32 tokens | visit 6 (global layer) attention, row 0 | 72 of 6144 |
| `inkling-2-mini` | 8 rows, 32 tokens | visit 0 attention, row 3; then visit 11 `attention_input` mix (three queries), every row | 1 of 6144; 2779 to 4868 of 27648 |
| `inkling-2-mini`, `inkling-2-mini-4bit`, with the attention fixed | 8 rows, 32 tokens | visit 42 `mlp_input` mix (one query, five states), every row | 607 and 599 of 9216 |

**Muse Glimmer**

- Quantized products: CUDA's `QuantizedMatmul` runs `qmv` below 8 rows, bit-identical per row to the one-row `qmv`, and `qmm_sm80` from 8. The verify ran groups of 8.
- Dense products (bf16 target): one row is MLX's `gemv`; 2 to 8 rows against a 16-bit weight take the tensor-core skinny GEMM and more take cuBLAS.
- Attention past 256 cached positions: not a property of the verify block. MLX sends a one-row decode attention to cuDNN when its keys are a leading slice of a 256-step cache buffer and to `sdpa_vector` otherwise, and the cuDNN engine does not round the same way on every call (#2128, #3898). A burst's sliding caches are laid out differently from classic decode's.

**Inkling 2**

- Attention: a decode step is one masked query on `sdpa_vector`; a masked block of 2 to 32 queries takes cuDNN or MLX's ops fallback.
- Residual mixes: `[B, L, S, H] @ [H, Q]` and the batch of `L` products after it reach cuBLAS with a shape that depends on the block length.

RMSNorm, RoPE, SwiGLU, the softcap, Inkling 2's convolutions and its quantized expert gather match the chain wherever their inputs do.

## 3. Fix and CUDA-only gating

| Change | Detail |
|---|---|
| `mlxcel_core::row_invariant::decode_step_linear` / `decode_step_dense` | Quantized products in groups of at most 7 rows (multirow `qmv`), dense ones through `gemv_rows` (2 to 16 rows, one weight read). A quantized layer with an active runtime LoRA runs one row at a time; a dense block over 16 rows runs as 16-row groups. |
| Glimmer verify products | Use the helpers inside a CUDA verify scope. |
| Inkling 2 (`rows.rs`, `attention.rs`, `residual.rs`) | Projections, router, message controllers and head use the helpers; attention runs one query at a time over the keys its decode step holds; residual mixes run one position at a time. |
| Probed widths | An Inkling 2 burst hands the round loop 2, 4 and 8; a Glimmer burst with a DFlash2 drafter 4 and 8. A narrower width is listed only if its own probe passes. |
| Glimmer probe | Leaves out its past-window draw on CUDA unless `MLXCEL_SDPA_DETERMINISTIC=1`, and logs that. |

Gating: every new route checks `row_invariant::on_cuda()`, which requires the CUDA backend and a GPU default device, so `MLXCEL_DEVICE=cpu` on a CUDA build keeps the previous routes. Inkling 2 additionally requires a verify block; one-row decode takes no new route. Metal, ROCm and CPU build the same ops as before. Metal behavior is unchanged by construction and was not run.

An 8-row Inkling 2 block used to multiply one row at a time (eight weight reads). It now reads each weight once or twice.

### 3.1 Rejected or deferred

| Option | Reason |
|---|---|
| Turn `MLXCEL_SDPA_DETERMINISTIC=1` on when a Glimmer drafter arms | Would make the default exact against a switched classic server, but changes every forward of the process. Left to the maintainer (section 9). |
| DFlash2 at 8 rows only | 13.1 to 13.5 tok/s on 4-bit code, against 14.9 to 17.1 with widths 4 and 8 and 11.5 to 12.6 classic. |

## 4. Probe results

GB10 (sm_121), driver 580.196.07, `--features cuda`, `MLX_CUDA_ARCHITECTURES=121`.

| Checkpoint | Widths probed | Before (main `40c3dc4c7`) | Now | Now, with `MLXCEL_SDPA_DETERMINISTIC=1` |
|---|---|---|---|---|
| `muse-glimmer-30b-4bit` | 4 and 16 (assistant), 8 (DFlash2) | declined: position 0 differs in 110250 of 404096 logit bytes at 4, 209239 at 8 and 16; widths 2, 3, 5, 6, 7 and 12 differ too | equal at 4, 16 and 8 | equal at 4, 16 and 8, the 2080-token draw included |
| `muse-glimmer-30b-optiq-4bit` | 4, 16, 8 | declined (#4400) | equal at 4, 16 and 8 | not run |
| `muse-glimmer-30b` (bf16) | 4, 16, 8 | declined (#4400) | equal at 4, 16 and 8 | not run |
| `inkling-2-mini` | 8, 4, 2 | declined at 8: 561789 of 800232 bytes (#4400) | equal at 8, 4 and 2; all 1227 recorded stages of an 8-row block equal | not needed: its masked attention never takes cuDNN |
| `inkling-2-mini-4bit` | 8, 4, 2 | declined at 8: position 0 differs in 91165 of 400116 bytes | equal at 8, 4 and 2; all 1227 stages equal | not needed |

With the two new call sites disabled the probes fail again: Glimmer 4-bit and OptiQ 4-bit at 16 and 8 rows (209239 and 194108 of 404096 bytes), bf16 at 4, 16 and 8 (140626 bytes), both Inkling 2 checkpoints at 8, 4 and 2. The synthetic-model tests `wide_quantized_verify_matches_the_decode_chain_on_cuda` and `the_verify_block_matches_the_chain_on_cuda` fail with the call sites disabled too. At 2048 wide, `dense_verify_matches_the_decode_chain_on_cuda` fails at widths 8 and 16 with the `gemv_rows` call site disabled (implementation review finding).

## 5. Throughput against classic decode (null arm)

`mlxcel-server --no-cache-prompt`, no `--ctx-size`, `temperature: 0`, `max_tokens: 256` (bf16: 128), fresh server per arm, classic A, drafter arms and classic B interleaved, three rounds. tok/s is completion tokens over request wall time. Delta is paired against the mean of the round's two classic arms; null is (B - A) over that mean. Benchmarks ran on `ac6621fcc`.

| Target | Prompt | Classic A | Classic B | Null % | Drafter | Drafter tok/s | Delta % | Drafted rounds / classic steps | Acceptance |
|---|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | code | 12.61 / 11.50 / 12.51 | 12.36 / 12.07 / 12.35 | -2.0 / +4.8 / -1.2 | assistant | 17.28 / 17.15 / 17.37 | +38.4 / +45.5 / +39.7 | 86/4, 86/4, 86/4 | 0.59 / 0.59 / 0.59 |
| muse-glimmer-30b-4bit | code | 12.61 / 11.50 / 12.51 | 12.36 / 12.07 / 12.35 | -2.0 / +4.8 / -1.2 | dflash2 | 17.14 / 15.51 / 14.89 | +37.2 / +31.6 / +19.8 | 77/4, 73/12, 56/76 | 0.73 / 0.75 / 0.70 |
| muse-glimmer-30b-4bit | prose | 12.59 / 11.89 / 12.53 | 12.45 / 12.15 / 12.44 | -1.1 / +2.1 / -0.7 | assistant | 15.49 / 15.45 / 15.53 | +23.7 / +28.5 / +24.4 | 88/36, 91/28, 88/36 | 0.50 / 0.50 / 0.50 |
| muse-glimmer-30b-4bit | prose | 12.59 / 11.89 / 12.53 | 12.45 / 12.15 / 12.44 | -1.1 / +2.1 / -0.7 | dflash2 | 13.50 / 13.36 / 13.42 | +7.8 / +11.2 / +7.5 | 21/185, 58/85, 20/188 | 0.59 / 0.58 / 0.59 |
| muse-glimmer-30b-optiq-4bit | code | 10.46 / 10.06 / 10.27 | 10.58 / 10.24 / 10.29 | +1.2 / +1.7 / +0.2 | assistant | 16.86 / 16.36 / 15.04 | +60.2 / +61.2 / +46.3 | 87/3, 87/3, 86/3 | 0.58 / 0.58 / 0.59 |
| muse-glimmer-30b-optiq-4bit | code | 10.46 / 10.06 / 10.27 | 10.58 / 10.24 / 10.29 | +1.2 / +1.7 / +0.2 | dflash2 | 17.01 / 14.77 / 15.75 | +61.7 / +45.5 / +53.2 | 70/3, 68/11, 70/3 | 0.73 / 0.73 / 0.73 |
| muse-glimmer-30b-optiq-4bit | prose | 10.60 / 10.05 / 10.31 | 10.57 / 10.37 / 10.37 | -0.3 / +3.1 / +0.6 | assistant | 14.73 / 14.17 / 14.34 | +39.1 / +38.8 / +38.6 | 105/5, 105/5, 105/5 | 0.46 / 0.46 / 0.46 |
| muse-glimmer-30b-optiq-4bit | prose | 10.60 / 10.05 / 10.31 | 10.57 / 10.37 / 10.37 | -0.3 / +3.1 / +0.6 | dflash2 | 14.72 / 13.42 / 14.07 | +39.0 / +31.5 / +36.0 | 90/5, 86/11, 90/5 | 0.55 / 0.57 / 0.55 |
| muse-glimmer-30b | code | 4.20 / 4.13 / 4.18 | 4.19 / 4.21 / 4.06 | -0.3 / +1.9 / -3.0 | assistant | 12.60 / 12.86 / 12.57 | +200.5 / +208.7 / +205.0 | 24/4, 24/4, 24/4 | 0.36 / 0.36 / 0.36 |
| muse-glimmer-30b | code | 4.20 / 4.13 / 4.18 | 4.19 / 4.21 / 4.06 | -0.3 / +1.9 / -3.0 | dflash2 | 13.41 / 14.27 / 13.72 | +219.6 / +242.4 / +232.9 | 23/4, 23/4, 23/4 | 0.65 / 0.65 / 0.65 |
| muse-glimmer-30b | prose | 4.19 / 4.14 / 4.22 | 4.15 / 4.21 / 4.06 | -0.9 / +1.6 / -3.9 | assistant | 8.30 / 8.46 / 8.25 | +99.1 / +102.6 / +99.4 | 45/4, 45/4, 45/4 | 0.29 / 0.29 / 0.29 |
| muse-glimmer-30b | prose | 4.19 / 4.14 / 4.22 | 4.15 / 4.21 / 4.06 | -0.9 / +1.6 / -3.9 | dflash2 | 9.59 / 10.04 / 9.24 | +130.2 / +140.2 / +123.3 | 36/5, 36/5, 36/5 | 0.35 / 0.35 / 0.36 |
| inkling-2-mini | code | 12.84 / 11.77 / 11.91 | 12.06 / 10.96 / 12.65 | -6.2 / -7.1 / +6.0 | dspark | 13.11 / 13.01 / 13.29 | +5.4 / +14.4 / +8.1 | 82/45, 90/19, 90/19 | 0.50 / 0.53 / 0.53 |
| inkling-2-mini | prose | 12.25 / 11.92 / 11.88 | 12.75 / 10.65 / 12.38 | +4.0 / -11.3 / +4.1 | dspark | 13.14 / 11.43 / 12.31 | +5.1 / +1.3 / +1.5 | 25/198, 26/189, 24/194 | 0.43 / 0.44 / 0.39 |
| inkling-2-mini-4bit | code | 14.29 / 13.54 / 14.80 | 13.29 / 14.79 / 14.32 | -7.2 / +8.9 / -3.3 | dspark | 14.52 / 13.95 / 13.94 | +5.3 / -1.5 / -4.3 | 45/115, 114/3, 45/116 | 0.57 / 0.57 / 0.55 |
| inkling-2-mini-4bit | prose | 14.87 / 13.43 / 14.59 | 14.08 / 15.35 / 14.28 | -5.5 / +13.3 / -2.2 | dspark | 14.39 / 12.86 / 12.68 | -0.6 / -10.6 / -12.1 | 26/198, 145/3, 82/106 | 0.41 / 0.47 / 0.47 |

Second prompt pass on the same server processes (Inkling 2 and 4-bit Glimmer):

| Target | Prompt | Classic A | Classic B | Null % | Drafter | Drafter tok/s | Delta % | Drafted rounds / classic steps | Acceptance |
|---|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | code, again | 12.53 / 12.00 / 12.65 | 12.49 / 12.07 / 12.40 | -0.3 / +0.6 / -1.9 | assistant | 17.52 / 17.38 / 17.57 | +40.1 / +44.4 / +40.3 | 86/4, 86/4, 86/4 | 0.59 / 0.59 / 0.59 |
| muse-glimmer-30b-4bit | code, again | 12.53 / 12.00 / 12.65 | 12.49 / 12.07 / 12.40 | -0.3 / +0.6 / -1.9 | dflash2 | 19.27 / 18.78 / 17.69 | +54.1 / +56.1 / +41.2 | 76/4, 76/4, 68/28 | 0.72 / 0.72 / 0.72 |
| muse-glimmer-30b-4bit | prose, again | 12.39 / 12.06 / 12.42 | 12.50 / 12.24 / 12.44 | +0.9 / +1.5 / +0.1 | assistant | 15.63 / 15.52 / 15.29 | +25.6 / +27.8 / +23.0 | 91/28, 91/28, 85/46 | 0.50 / 0.50 / 0.49 |
| muse-glimmer-30b-4bit | prose, again | 12.39 / 12.06 / 12.42 | 12.50 / 12.24 / 12.44 | +0.9 / +1.5 / +0.1 | dflash2 | 14.64 / 14.68 / 14.46 | +17.7 / +20.8 / +16.4 | 37/132, 70/53, 37/132 | 0.66 / 0.57 / 0.66 |
| inkling-2-mini | code, again | 12.57 / 12.53 / 11.60 | 12.06 / 10.68 / 12.01 | -4.1 / -15.9 / +3.4 | dspark | 14.56 / 12.82 / 14.29 | +18.2 / +10.5 / +21.1 | 87/39, 95/3, 85/39 | 0.51 / 0.54 / 0.53 |
| inkling-2-mini | prose, again | 12.27 / 12.04 / 12.31 | 11.99 / 9.94 / 11.92 | -2.4 / -19.2 / -3.3 | dspark | 12.24 / 10.36 / 12.10 | +0.9 / -5.7 / -0.2 | 28/197, 141/3, 31/185 | 0.38 / 0.38 / 0.45 |
| inkling-2-mini-4bit | code, again | 14.10 / 14.26 / 15.04 | 14.57 / 13.86 / 13.97 | +3.3 / -2.9 / -7.4 | dspark | 14.49 / 16.86 / 15.47 | +1.1 / +19.9 / +6.7 | 58/105, 120/3, 56/105 | 0.61 / 0.63 / 0.55 |
| inkling-2-mini-4bit | prose, again | 13.72 / 15.08 / 14.13 | 16.02 / 13.64 / 14.02 | +15.5 / -10.0 / -0.8 | dspark | 12.94 / 13.80 / 14.49 | -13.0 / -3.9 / +2.9 | 56/150, 89/100, 86/102 | 0.49 / 0.47 / 0.48 |

- Glimmer drafts faster than classic on every target, drafter and prompt in every round.
- Inkling 2 Mini: a drafted round costs 2.3 to 3.1 classic steps (estimate from one 4-bit server's diagnostics) and emits 2.2 to 3.1 tokens. Over the first pass the native target is +1 to +14% and the 4-bit target -12 to +5%, with classic A and B up to 11% apart on native. The third 4-bit prose round (-12.1% against a null of -2.2%) is a loss.
- The width policy falls back (189 to 198 classic steps of 215 to 224 rounds on Inkling 2 prose in four of six cells), but the fallback compares against the burst's own classic step, not the scheduler's (#4421).

## 6. Byte identity with a classic server

`choices[0].message` of each drafter arm against classic A of the same round.

| Target | Mode | Drafter | code | prose | short reply (under 256 positions) | code, second pass | prose, second pass | classic A == classic B |
|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | default | assistant | 0/3 | 3/3 | 3/3 | 0/3 | 3/3 | code 3/3, prose 3/3, short 3/3, code again 3/3, prose again 3/3 |
| muse-glimmer-30b-4bit | default | dflash2 | 3/3 | 1/3 | 3/3 | 3/3 | 1/3 | code 3/3, prose 3/3, short 3/3, code again 3/3, prose again 3/3 |
| muse-glimmer-30b-optiq-4bit | default | assistant | 3/3 | 0/3 | 3/3 | not run | not run | code 3/3, prose 3/3, short 3/3 |
| muse-glimmer-30b-optiq-4bit | default | dflash2 | 3/3 | 1/3 | 3/3 | not run | not run | code 3/3, prose 3/3, short 3/3 |
| muse-glimmer-30b | default | assistant | 3/3 | 3/3 | 3/3 | not run | not run | code 3/3, prose 3/3, short 3/3 |
| muse-glimmer-30b | default | dflash2 | 3/3 | 3/3 | 3/3 | not run | not run | code 3/3, prose 3/3, short 3/3 |
| inkling-2-mini | default | dspark | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | code 3/3, prose 3/3, short 3/3, code again 3/3, prose again 3/3 |
| inkling-2-mini-4bit | default | dspark | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | code 3/3, prose 3/3, short 3/3, code again 3/3, prose again 3/3 |
| muse-glimmer-30b-4bit | MLXCEL_SDPA_DETERMINISTIC=1 | assistant | 2/2 | 2/2 | 2/2 | not run | not run | code 2/2, prose 2/2, short 2/2 |
| muse-glimmer-30b-4bit | MLXCEL_SDPA_DETERMINISTIC=1 | dflash2 | 2/2 | 2/2 | 2/2 | not run | not run | code 2/2, prose 2/2, short 2/2 |

- Inkling 2 Mini, native and 4-bit: 30 of 30 replies identical.
- Glimmer, replies under 256 cached positions: 30 of 30 identical.
- Glimmer, 256-token replies, default settings, 4-bit and OptiQ 4-bit: 14 of 24 identical. The two classic servers of a round agreed every time.
- Glimmer 4-bit with `MLXCEL_SDPA_DETERMINISTIC=1` on every server: 12 of 12 identical at the same speedups. This is the conditional result past 256 cached positions; OptiQ 4-bit and bf16 were not run with the switch.
- Compare with `--no-cache-prompt`. With the prompt cache on, a classic server continues from the warm-up's cached prefix and the texts part earlier.

## 7. Batched windows

The passing probe also opens Glimmer's batched windows on CUDA. `muse-glimmer-30b-4bit` with the assistant at `7f5dcb6ac`, four identical 256-token requests released at once, three rounds; tok/s is the four replies' tokens over the wall time to the last reply.

| Prompt | Classic A | Classic B | Null % | Assistant | Delta % | Drafted rounds / shared classic steps | Window rows == classic A |
|---|---|---|---|---|---|---|---|
| code | 14.73 / 14.25 / 13.46 | 15.01 / 14.35 / 12.91 | +1.9 / +0.7 / -4.1 | 29.23 / 29.83 / 29.64 | +96.6 / +108.6 / +124.7 | 8/237, 7/237, 7/236 | 2/4, 4/4, 2/4 |
| prose | 14.76 / 14.45 / 13.80 | 14.81 / 13.78 / 14.24 | +0.3 / -4.6 / +3.2 | 30.57 / 29.79 / 29.59 | +106.7 / +111.0 / +111.1 | 7/238, 7/239, 7/238 | 0/4, 0/4, 0/4 |
| code, `MLXCEL_SDPA_DETERMINISTIC=1` | 14.08 | 13.78 | -2.1 | 29.98 | +115.2 | 7/237 | 4/4 |
| prose, `MLXCEL_SDPA_DETERMINISTIC=1` | 14.15 | 13.89 | -1.8 | 29.34 | +109.3 | 7/239 | 4/4 |

A 4-row window is +97 to +125% over classic with a null arm of -4.6 to +3.2%, and drafts in about 3% of its rounds: the window's shared classic step outruns the scheduler's 4-row decode step (3.2 to 3.8 tok/s per request against 11.5 to 12.6 alone; the cause was not investigated). By default rows leave classic text past 256 positions, and two rows of one window can differ from each other; with the switch on every server 8 of 8 rows are identical.

## 8. Review cycle

Implementation review ([comment](https://github.com/lablup/mlxcel/pull/4450#issuecomment-8059133461)) and security and performance review ([comment](https://github.com/lablup/mlxcel/pull/4450#issuecomment-8061273144)):

| Finding | Severity | Resolution |
|---|---|---|
| LoRA arm of `decode_step_linear` had no test | MEDIUM | Core test added (`7f5dcb6ac`) |
| Dense verify test passed without the `gemv_rows` route | MEDIUM | Test widened to 2048 (`7f5dcb6ac`) |
| Dense block over 16 rows ran one row at a time | LOW | 16-row groups, tested at 17 and 20 rows (`7f5dcb6ac`) |
| Width-list tests in an oversized inline module; missing `Used by:`; stale probe docs | LOW | Fixed (`7f5dcb6ac`) |
| `on_cuda()` read only the compiled backend | LOW | Also requires a GPU default device (`b4afba4f2`) |
| Glimmer head stages repeated the stage kind literal | LOW | Reuse `KIND` (`b4afba4f2`) |
| Batched windows unmeasured | MEDIUM | Measured and documented (`8f3ca2f93`) |

No security finding: no network, file, auth or parsing surface changed. Finalization corrected the `MLXCEL_DFLASH_ADAPTIVE_WIDTH` entry in `docs/environment-variables.md`, which still said Inkling 2 adapts its width only on Metal and did not list the CUDA DFlash2 width of 4.

## 9. Open items

- **Glimmer determinism default** (maintainer decision): enable `MLXCEL_SDPA_DETERMINISTIC=1` when a Glimmer drafter arms, or keep the documented condition. Classic decode with the switch measured 12.8 tok/s on code against 11.5 to 12.6 without.
- **Inkling 2 Mini drafting is not faster than classic on GB10**, and can lose to it. Related to #4421.
- **`qwen4_exp_linear::decode_equivalent_projection`** duplicates `decode_step_linear` and still groups LoRA-carrying quantized rows by 7. Qwen4 was out of scope and needs its own re-measurement.

## 10. Verification

GB10 at `8f3ca2f93`, release test binaries, `--test-threads=1`, `MLX_ENABLE_TF32=0`, `--skip honest`, under `gpu-lock`: `mlxcel-core` `row_invariant` 21 and `gemv_rows` 7; root `models::muse_glimmer` 65, `models::inkling2` 53, `models::inkling::` 36, `models::speculative_exactness` 29, `server::batch::dflash` 32, `server::batch::speculative` 109; 0 failed. Real-checkpoint probes passed on `muse-glimmer-30b-4bit` (4, 16, 8) and `inkling-2-mini-4bit` (8, 4, 2) at that commit, and on `muse-glimmer-30b` (bf16) at `7f5dcb6ac`. Finalization (documentation-only changes, GPU tests not repeated): `cargo fmt --check`, `cargo clippy --release --features cuda --lib --tests -- -D warnings` on the root crate and on `-p mlxcel-core`, `make verify-used-by`, `verify-env-var-docs`, `verify-kernel-dtype-keys` and `scripts/ci/check_cross_repo_refs.py` pass.

**Not run**: Metal, ROCm, the full `make verify-test-cuda` suite, Inkling 2 Small, Muse Glimmer 1.5, batched windows other than 4 rows on the 4-bit target with the assistant, sampled requests.

## 11. Change summary

32 files, +1663 / -80 at `8f3ca2f93`, before the finalization doc fix and this report.

| Hash | Type | Message |
|---|---|---|
| `ac6621fcc` | perf | make Muse Glimmer and Inkling 2 verify exact on CUDA |
| `5b3e64939` | fix | run LoRA-carrying quantized rows singly on CUDA |
| `e30b9da16` | docs | record the CUDA verify routes for Glimmer and Inkling 2 |
| `7f5dcb6ac` | perf | group wide dense verify rows, pin the CUDA routes |
| `b4afba4f2` | fix | gate the CUDA verify routes on the default device |
| `8f3ca2f93` | docs | measure Muse Glimmer batched windows on GB10 |

Details: [`muse-inkling2-dflash-verify-gb10-2026-12-25.md`](../../docs/benchmark_results/muse-inkling2-dflash-verify-gb10-2026-12-25.md). Related: #4419, #4400 and PR #4438, #4420, #4421.
