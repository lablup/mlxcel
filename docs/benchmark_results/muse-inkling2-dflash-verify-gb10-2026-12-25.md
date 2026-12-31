# Muse Glimmer and Inkling 2 DFlash verify on the decode step's kernels, GB10 CUDA (2026-12-25)

> **Follow-up for #4471.** These measurements predate the change to Glimmer's CUDA verify layout. The new path preserves the capacity left by prefill, grows it in decode steps and splits a block at each allocation boundary. The default gate now includes the past-window draw. Repeat `real_checkpoint_probe_passes_at_the_drafter_widths` on the 4-bit target with the deterministic switch unset, then repeat the interleaved server runs below. Record both classic arms because stream-K can vary across calls with the same layout. No new GB10 timings or parity counts are claimed here.

Issue #4419. On GB10 the block-versus-chain exactness probe declined every DFlash-family drafter for Muse Glimmer 1.0 and Inkling 2 Mini, so those servers decoded classically. This page names the ops that made a verify block differ from its single-token decode steps, records the change that removes the difference, and measures drafting against classic decode with a null arm.

## Host

NVIDIA GB10 (sm_121), driver 580.196.07, `--features cuda`, `MLX_CUDA_ARCHITECTURES=121`. Every GPU command ran under `gpu-lock`; another unit shared the GPU and the CPU (builds, a CI runner) during the run. Metal and ROCm were not run; the new routes are taken only on a CUDA default device.

## Where a block parted from its decode steps

`models::muse_glimmer::exactness_diag_tests::verify_block_vs_chain_per_op` and `models::inkling2::exactness_diag_tests::verify_block_vs_chain_per_op` record every projection, norm, attention output, activation and layer output of one verify block and of the single-token chain, and name the first stage whose bytes differ. On main at `40c3dc4c7`:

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

The causes, one per op:

- **Quantized products, 8 rows and more.** CUDA's `QuantizedMatmul` runs `qmv` below 8 rows, bit-identical per row to the one-row `qmv`, and `qmm_sm80` from 8. Glimmer's verify ran its projections in groups of 8.
- **Dense products, 2 rows and more.** One row is MLX's `gemv`; 2 to 8 rows against a 16-bit weight take the tensor-core skinny GEMM and more take cuBLAS.
- **Inkling 2 attention.** A decode step is one masked query, which takes `sdpa_vector`; a masked block of 2 to 32 queries takes cuDNN or MLX's ops fallback.
- **Inkling 2 residual mixes.** `[B, L, S, H] @ [H, Q]` and the batch of `L` products that follows reach cuBLAS with a shape that depends on the block length `L`: with three queries (a global layer's attention mix) from the first one, with one query once five states are stacked.
- **Glimmer attention past 256 cached positions.** This one is not a property of the verify block. MLX's CUDA backend sends a one-row decode attention to cuDNN when its keys are a leading slice of a 256-step cache buffer and to `sdpa_vector` otherwise, and the cuDNN engine does not round the same way on every call (issues #2128 and #3898). A burst's armed sliding caches are laid out differently from classic decode's, so past 256 positions the two arms take different kernels. With `MLXCEL_SDPA_DETERMINISTIC=1` every one-row attention is `sdpa_vector` and the same comparison is equal at every stage at 300 and at 2080 tokens.

RMSNorm, RoPE, SwiGLU, the softcap, Inkling 2's convolutions and its quantized expert gather are not involved: their outputs match the chain wherever their inputs do.

## The change

Inside a CUDA verify block:

- Quantized projections run in groups of at most 7 rows and dense ones through `mlxcel_core::gemv_rows`, which gives 2 to 16 rows the one-row `gemv`'s arithmetic in one weight read (`mlxcel_core::row_invariant::decode_step_linear`, `decode_step_dense`). Glimmer used groups of 8 and a plain `matmul`; Inkling 2 multiplied one row at a time, eight weight reads for an 8-row block.
- Inkling 2 attends one query at a time over the keys its decode step holds. The mask's relative-logit product is formed per row, the rest of the mask once, and while every row's window starts at the first held key the sink row and the per-head copies of K and V are built once for the block.
- Inkling 2's residual mixes run one position at a time.
- The Glimmer gate compares its short draws only unless `MLXCEL_SDPA_DETERMINISTIC=1`, and says so in the log.
- An Inkling 2 burst hands the round loop the probed widths 2, 4 and 8, and a Glimmer burst with a DFlash2 drafter 4 and 8, so the width policy can step down. Before, both verified at the requested width or took a classic step.

Classic decode is untouched, and so is every forward on Metal, ROCm and CPU.

## Probe results

`real_checkpoint_probe_passes_at_the_drafter_widths` (Glimmer) and `real_checkpoint_probe_passes_at_the_dspark_width` (Inkling 2) run the gate's own probe.

| Checkpoint | Widths probed | Before (main `40c3dc4c7`) | Now | Now, with `MLXCEL_SDPA_DETERMINISTIC=1` |
|---|---|---|---|---|
| `muse-glimmer-30b-4bit` | 4 and 16 (assistant), 8 (DFlash2) | declined: position 0 differs in 110250 of 404096 logit bytes at 4, 209239 at 8 and 16; widths 2, 3, 5, 6, 7 and 12 differ too | equal at 4, 16 and 8 | equal at 4, 16 and 8, the 2080-token draw included |
| `muse-glimmer-30b-optiq-4bit` | 4, 16, 8 | declined (#4400) | equal at 4, 16 and 8 | not run |
| `muse-glimmer-30b` (bf16) | 4, 16, 8 | declined (#4400) | equal at 4, 16 and 8 | not run |
| `inkling-2-mini` | 8, 4, 2 | declined at 8: 561789 of 800232 bytes (#4400) | equal at 8, 4 and 2; all 1227 recorded stages of an 8-row block equal | not needed: its masked attention never takes cuDNN |
| `inkling-2-mini-4bit` | 8, 4, 2 | declined at 8: position 0 differs in 91165 of 400116 bytes | equal at 8, 4 and 2; all 1227 stages equal | not needed |

"Before" for the Glimmer rows is the gate's draw plan of that commit, two 8-token draws and the past-window draw; the per-op table above separates what each draw found. "Now" is the gate as it runs: on CUDA without the switch, the short draws.

The same tests with the two new call sites disabled (the Glimmer verify products and the Inkling 2 verify-block routes) fail again: the 4-bit and OptiQ 4-bit targets at 16 and 8 rows (209239 and 194108 of 404096 bytes; 4 rows pass, since their short draws were already equal at that width), the bf16 target at 4, 16 and 8 (140626 bytes), and both Inkling 2 checkpoints at 8, 4 and 2.

The synthetic models hold the same contracts without a checkpoint: `wide_quantized_verify_matches_the_decode_chain_on_cuda` (a Glimmer decoder with the 30B attention geometry, widths 8 to 16, before and past its window) and `the_verify_block_matches_the_chain_on_cuda` (the tiny Inkling 2 model, looped and not, widths 2 to 16) fail with the call sites disabled too. `dense_verify_matches_the_decode_chain_on_cuda` does not: at that model's 64-wide products the dense kernels round alike, so the dense route is pinned by the bf16 checkpoint and by `decode_step_linear_rows_match_one_row_forwards_on_cuda` in `mlxcel-core`, which asserts that a plain block forward differs from the one-row forwards for the quantized, bf16 and f32 layers it checks and that the new helper does not.

## Throughput against classic decode

`mlxcel-server --no-cache-prompt`, no `--ctx-size`, `temperature: 0`, one 32-token warm-up request, then a code and a prose prompt (85 and 74 prompt tokens on Glimmer, 47 and 35 on Inkling 2), `max_tokens: 256`, then the code prompt again with `max_tokens: 120`, a reply that stays under 256 cached positions. The Glimmer drafters are `muse-glimmer-30b-assistant` (default width 16, probed at 4 and 16) and `muse-glimmer-30b-dflash2` (default width 8, probed at 8 and 4); both Inkling 2 targets take the DSpark drafter bundled in `inkling-2-mini` (width 8, probed at 8, 4 and 2). A fresh server per arm, arms interleaved classic A, drafter arms, classic B, three rounds. tok/s is completion tokens over request wall time. Delta is paired against the mean of that round's two classic arms; null is (B - A) over that mean. "Drafted rounds / classic steps" and the acceptance rate come from the request's `DFlash diagnostics` line.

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

`muse-glimmer-30b` (bf16) ran with `max_tokens: 128`, the others with 256.

The Inkling 2 and 4-bit Glimmer servers answered the same two prompts a second time in the same process:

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

Reading the table:

- **Glimmer drafts faster than classic decode on every target, drafter and prompt, in every round.** The 4-bit target gains 38 to 46% on code and 24 to 29% on prose with the assistant, and 20 to 37% and 7 to 11% with DFlash2. OptiQ 4-bit gains 45 to 62% on code and 31 to 39% on prose. The bf16 target, whose classic step reads 60 GB of dense weights, goes from 4.2 tok/s to 12.6 to 14.3 on code and 8.3 to 10.0 on prose, since `gemv_rows` gives a block's rows one weight read. The null arm stays within 4.8%.
- **Inkling 2 Mini is exact but not faster.** Native: +5 to +14% on code and +1 to +5% on prose, with classic A and B of one round up to 11% apart, so three of the six cells are inside the null arm. 4-bit: -4 to +5% on code and -12 to -1% on prose; the third round's prose (-12.1% against a null of -2.2%) is a loss. Estimated from one 4-bit server's `DFlash diagnostics`, a drafted round costs 2.3 to 3.1 classic steps (an 8-row block sends each row to its own eight experts and attends one row at a time) and emits 2.2 to 3.1 tokens, so it roughly breaks even, and the classic steps inside a burst are not the scheduler's decode step (issue #4421).
- **The width policy does fall back.** On prose the Inkling 2 bursts ran 189 to 198 of their 215 to 224 rounds as classic steps in four of six cells, and a Glimmer DFlash2 burst 185 and 188 of 206 and 208 on 4-bit prose in two of three rounds. Falling back does not make a burst free: in the round where an Inkling 2 4-bit burst kept drafting instead (145 drafted rounds, 3 classic) it lost 10.6%, and the policy compares a drafted round with the burst's own classic step, not with the scheduler's (issue #4421).
- A burst's choices follow measured round times, so the drafted and classic counts differ between rounds for the same text (DFlash2 on 4-bit code: 77, 73 and 56 drafted rounds).

## Byte identity with a classic server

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

- **Inkling 2 Mini, native and 4-bit: 30 of 30 replies are byte-identical to classic decode**, 256-token replies included. Its attention is masked at every step, which never takes cuDNN.
- **Glimmer, replies that stay under 256 cached positions: 30 of 30 identical** (the short reply on every target and drafter, and all of bf16, whose replies were capped at 128 tokens).
- **Glimmer, 256-token replies, default settings: 14 of 24 identical on the 4-bit and OptiQ 4-bit targets** (7 of 12 each; the 4-bit second pass repeats its first, 7 of 12). These cross 256 cached positions after 171 and 182 generated tokens, after which MLX's CUDA backend picks the one-row decode attention's kernel from the cache layout (see the per-op table). The two classic servers of a round agreed with each other every time.
- **Glimmer 4-bit with `MLXCEL_SDPA_DETERMINISTIC=1` on every server: 12 of 12 identical**, the 256-token replies included, at the same speedups (code +38 to +40% for both drafters, prose +26% with the assistant and +7% with DFlash2, two rounds). OptiQ 4-bit and bf16 were not run with the switch.
- Run both servers with `--no-cache-prompt`. Without it a classic server continues from the cached prefix of the warm-up request and a burst prefills cold, and on the 4-bit target the texts then parted earlier: 0 of 12 identical 256-token replies over three rounds by default, and 0 of 4 in one round with the switch (both on an earlier build of this branch).

So the acceptance criterion "temperature-0 output is byte-identical to a classic server" holds for Inkling 2 as measured, and for Glimmer below 256 cached positions or with `MLXCEL_SDPA_DETERMINISTIC=1` on both servers. It does not hold for Glimmer by default past that length, and no drafter-less configuration reproduces a default burst there: a burst's global layers still take cuDNN and its sliding layers `sdpa_vector`. Turning the switch on for a Glimmer process that arms a drafter would make the default exact against a server started with the switch; classic decode with it measured 12.8 tok/s on code in both rounds against 11.5 to 12.6 without. That is a behavior change for every forward of the process and is left as a decision.

## Concurrent requests (batched windows)

The probe passing also opens Glimmer's batched windows on CUDA, which no Glimmer drafter reached on GB10 before: the window gates warm at startup and 2, 3 and 4 rows draft at widths 4, 3 and 2 with the assistant. Measured on `muse-glimmer-30b-4bit` with the assistant at `7f5dcb6ac`: `mlxcel-server --no-cache-prompt` at its default four rows, four identical temperature-0 requests of 256 tokens released at once (code, then prose), fresh server per arm, classic A / assistant / classic B, three rounds. The tok/s figures are the four replies' tokens over the wall time from release to the last reply. Every assistant request ran as one 4-row window (`DFlash row window diagnostics rows=4`).

| Prompt | Classic A | Classic B | Null % | Assistant | Delta % | Drafted rounds / shared classic steps | Window rows == classic A |
|---|---|---|---|---|---|---|---|
| code | 14.73 / 14.25 / 13.46 | 15.01 / 14.35 / 12.91 | +1.9 / +0.7 / -4.1 | 29.23 / 29.83 / 29.64 | +96.6 / +108.6 / +124.7 | 8/237, 7/237, 7/236 | 2/4, 4/4, 2/4 |
| prose | 14.76 / 14.45 / 13.80 | 14.81 / 13.78 / 14.24 | +0.3 / -4.6 / +3.2 | 30.57 / 29.79 / 29.59 | +106.7 / +111.0 / +111.1 | 7/238, 7/239, 7/238 | 0/4, 0/4, 0/4 |
| code, `MLXCEL_SDPA_DETERMINISTIC=1` | 14.08 | 13.78 | -2.1 | 29.98 | +115.2 | 7/237 | 4/4 |
| prose, `MLXCEL_SDPA_DETERMINISTIC=1` | 14.15 | 13.89 | -1.8 | 29.34 | +109.3 | 7/239 | 4/4 |

- **A 4-row window is about twice as fast as classic decode of the same four requests**, and the policy drafts in about 3% of its rounds: the window's shared classic step alone outruns the scheduler's 4-row decode step, which gave 3.2 to 3.8 tok/s per request against 11.5 to 12.6 for one request alone (the B = 1 table above). Why that step is slow was not investigated here.
- **Byte identity follows the B = 1 rule.** By default the replies leave classic decode's text past 256 cached positions (first difference at character 837 to 979 of the reasoning), and two rows of one window can part from each other, since each row's cache layout picks its one-row attention kernel. With the switch on every server all 8 rows are identical, at the same speed. The four classic replies of each arm were identical to each other and classic A matched classic B in every round.

## Not measured

Metal, ROCm, Inkling 2 Small, Muse Glimmer 1.5, batched windows on the OptiQ 4-bit and bf16 targets or at 2 and 3 rows, and sampled requests were not run.
