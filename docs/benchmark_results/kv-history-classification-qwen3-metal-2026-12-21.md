# Plain versus block-built KV history on Qwen3-0.6B, Apple M3 Ultra Metal (2026-12-21)

Issue #4143, the Metal follow-up of #4121. The GB10 record, [kv-history-classification-qwen3-gb10-2026-12-19.md](kv-history-classification-qwen3-gb10-2026-12-19.md), classified the plain and block-built histories on CUDA and left the Metal step between `W = 8` and `W = 16` unexplained. This record runs the same harness, `examples/kv_history_divergence.rs`, and the same block-versus-chain survey on Metal, classifies every run with the comparator of `docs/kv-contents-reproducer-spec.md` ("Per-element classification"), and names the Metal kernels that change with the block width.

The host is an M3 Ultra, not the M1 Pro of #4121. The M1 Pro boundary between `W = 8` and `W = 16` was not re-measured on M1 hardware. What this record shows about it comes from the M3 Ultra runs with the `qmv_wide` switch turned off (which reproduce the M1 Pro pattern) and from reading MLX's Metal dispatch (see "What carries over to M1").

## Host and inputs

- Apple M3 Ultra (80-core GPU, `applegpu_g15d`), 512 GB, macOS 27.2.1 (build 26B131), Metal 4. Build `--features metal,accelerate`, MLX pin `6371f1ce724c2b48928fe5e2c32d5d16266d8c45` (`scripts/ci/mlx_pinned_commit.sh`) with the repository's Metal overlays, branch `fix/issue-4143-metal-kv-history`.
- Checkpoint `qwen3-0.6b-4bit` (mlx-community/Qwen3-0.6B-4bit: bf16 activations and KV, affine 4-bit, group 64; 28 layers, 16 query and 8 KV heads, head_dim 128). Qwen3 loads its Q, K and V projections as one fused quantized matmul with 4096 outputs (`FusedQKVLinear`).
- Corpus: the repository's `LICENSE`, sha256 `e781d55fc4cee1c4f46b4db44ba4cd4e55188524fe94c133423b5a283fe77536`. Context 64 tokens.
- No environment variables in the default runs. `MLX_ENABLE_TF32` and `MLXCEL_SDPA_DETERMINISTIC` act on CUDA only and were not set. The `qmv_wide` control runs set `MLXCEL_QMV_WIDE=0` (the off-switch in `src/lib/mlxcelverse/overlays/metal/mlx/backend/metal/quantized.cpp`).
- Every GPU command ran under `/usr/bin/lockf -k <host GPU lock>`.

```bash
cargo build --release --features metal,accelerate --example kv_history_divergence
# 64-token span (W = 33 uses MAX_N = 66)
target/release/examples/kv_history_divergence models/qwen3-0.6b-4bit LICENSE <W> 64 64
# 448-token span
target/release/examples/kv_history_divergence models/qwen3-0.6b-4bit LICENSE <W> 64 448
# qmv_wide control: the same with MLXCEL_QMV_WIDE=0
```

## Classification, 64-token span

Columns as in the GB10 record: `span` is the comparator's `ulp_span` at the channel scale (`ULP_BOUND = 256`, `ORIGIN_ULP_BOUND = 8`), `row span` the same at the row scale. Every flip was at a top-two margin of zero in the plain arm and one or two bf16 logit steps (0.125 or 0.25) in the block arm.

| `W` | layer 0 K / V differing elements | max span (layer 0) | row span | growth tau / ratio | flips | class |
|---|---|---|---|---|---|---|
| 1 | 0 / 0 | 0 (0) | 0 | 0 / 1 | 0 | equal |
| 2, 4, 8 | 0 / 13 | 79.812 (0.125) | 116.875 | 0.060 / 1.35 | 1 (pos 48) | rounding-equivalent |
| 3 | 0 / 13 | 79.812 (0.125) | 116.875 | 0.035 / 1.31 | 2 (pos 9, 48) | rounding-equivalent |
| 5 | 0 / 13 | 79.812 (0.125) | 116.875 | 0.071 / 1.39 | 0 | rounding-equivalent |
| 7 | 0 / 13 | 79.812 (0.125) | 116.875 | 0.035 / 1.31 | 0 | rounding-equivalent |
| 9 | 0 / 13 | 147.0 (0.125) | 174.5 | 0.154 / 1.69 | 1 (pos 9) | rounding-equivalent |
| 16 | 0 / 13 | 147.0 (0.125) | 174.5 | 0.180 / 1.71 | 0 | rounding-equivalent |
| 17 | 0 / 11 | 147.0 (0.031) | 174.5 | 0.089 / 1.64 | 0 | rounding-equivalent |
| 18, 19, 20, 28, 31 | 18012 to 20654 / 25625 to 29496 | 58.375 (4.0) | 80.0 | -0.04 to 0.06 / 1.06 to 1.12 | 0 | rounding-equivalent |
| 24 | 16054 / 22598 | 29.5 (4.0) | 21.0 | -0.070 / 0.91 | 0 | rounding-equivalent |
| 32 | 21296 / 30354 | 69.125 (4.0) | 104.0 | 0.100 / 1.13 | 0 | rounding-equivalent |
| 33 (`MAX_N = 66`) | 22027 / 31504 | 48.125 (4.0) | 96.0 | -0.100 / 0.95 | 0 | rounding-equivalent |
| 2, `MLXCEL_QMV_WIDE=0` | 0 / 0 | 0 (0) | 0 | 0 / 1 | 0 | equal |
| 8, `MLXCEL_QMV_WIDE=0` | 0 / 0 | 0 (0) | 0 | 0 / 1 | 0 | equal |
| 9, `MLXCEL_QMV_WIDE=0` | 0 / 0 | 87.844 (0) | 124.25 | 0.164 / 1.44 | 1 (pos 9) | rounding-equivalent |
| 16, `MLXCEL_QMV_WIDE=0` | 0 / 0 | 87.844 (0) | 124.25 | 0.184 / 1.45 | 1 (pos 48) | rounding-equivalent |
| 32, `MLXCEL_QMV_WIDE=0` | 21296 / 30354 | 69.125 (4.0) | 104.0 | 0.100 / 1.13 | 0 | rounding-equivalent |

No run had a clipped element, a row written in one arm only, or a differing element at the 64 context positions, and the plain arm reproduced its own logits and KV bytes in every run.

## Classification, 448-token span

| `W` | positions traced | max span (layer 0) | row span | growth tau / ratio | flips | worst logit delta | class |
|---|---|---|---|---|---|---|---|
| 2 | 224 | 77.5 (0.5) | 116.875 | 0.016 / 0.96 | 4 (pos 48, 110, 136, 336) | 0.89 at pos 168 | rounding-equivalent |
| 4 | 112 | 77.5 (0.5) | 116.875 | 0.016 / 0.96 | 3 (pos 48, 136, 336) | 0.89 at pos 168 | rounding-equivalent |
| 8 | 56 | 77.5 (0.5) | 116.875 | 0.016 / 0.96 | 3 (pos 48, 136, 336) | 0.89 at pos 168 | rounding-equivalent |
| 16 | 28 | 121.25 (0.5) | 174.5 | 0.020 / 0.90 | 0 | 0.75 at pos 400 | rounding-equivalent |
| 32 | 14 | 60.188 (4.0) | 104.0 | 0.057 / 1.12 | 1 (pos 320) | 0.75 at pos 352 | rounding-equivalent |
| 16, `MLXCEL_QMV_WIDE=0` | 28 | 71.5 (0) | 124.25 | -0.045 / 0.90 | 2 (pos 48, 336) | 0.96 at pos 400 | rounding-equivalent |
| 32, `MLXCEL_QMV_WIDE=0` | 14 | 60.188 (4.0) | 104.0 | 0.057 / 1.12 | 1 (pos 320) | 0.75 at pos 352 | rounding-equivalent |

Unlike GB10, the plain arm reproduced itself past 256 positions without any setting: the `plain-vs-plain-repeat` control is `equal` in every 448-token run, so no Metal run is `unreliable`. Every flip is again at a plain-arm margin of 0 or 0.125 and a block-arm margin of 0 to 0.25.

Every `W >= 16` run is `rounding-equivalent`. The classification lines, verbatim (tab-separated):

```text
# 64 tokens, W = 16
# classification	width	16	backend	Apple GPU (Metal)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	147.000	origin_ulp_bound	8	layer0_max_ulp_span	0.125	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.1800	growth_ratio	1.7118	reasons	-
# 64 tokens, W = 32
# classification	width	32	backend	Apple GPU (Metal)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	69.125	origin_ulp_bound	8	layer0_max_ulp_span	4.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.1000	growth_ratio	1.1324	reasons	-
# 448 tokens, W = 16
# classification	width	16	backend	Apple GPU (Metal)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	121.250	origin_ulp_bound	8	layer0_max_ulp_span	0.500	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.0197	growth_ratio	0.8987	reasons	-
# 448 tokens, W = 32
# classification	width	32	backend	Apple GPU (Metal)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	60.188	origin_ulp_bound	8	layer0_max_ulp_span	4.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.0569	growth_ratio	1.1163	reasons	-
# 448 tokens, MLXCEL_QMV_WIDE=0, W = 16
# classification	width	16	backend	Apple GPU (Metal)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	71.500	origin_ulp_bound	8	layer0_max_ulp_span	0.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	-0.0453	growth_ratio	0.9042	reasons	-
```

## Controls

- `plain-vs-plain-repeat`: `equal` in every run.
- `plain-vs-block-shifted` (every history row one position late): `corrupted` in every run, span 466 to 497.
- `plain-vs-block-shifted-layers1+` (the shift in layers 1 to 27 only): `corrupted` in every run on `ULP_BOUND` alone, span 464 to 497.

## Calibration on Metal

The spec's rule takes the runs with `W < 16` and sets each bound to the smallest power of two at least twice their largest span, checked to stay below the row-shift control's smallest span. On Metal those runs give a largest span of 147.0 (`W = 9`) and a largest layer 0 span of 0.5 (448 tokens). The rule then has no admissible `ULP_BOUND`: twice 147 is 294, the next power of two is 512, and 512 is above the shift control's smallest span, 464. For `ORIGIN_ULP_BOUND` it would give 1, but no Metal run below 16 rows reaches the quantized-matmul tile switch (it starts at 18 rows on this chip, next section), and that switch puts 4.0 steps into layer 0, the same amount the CUDA `qmv` to `qmm_sm80` switch put there when GB10 set the bound to 8.

So the bounds were not recalibrated, and the shared values stay. `ULP_BOUND = 256` sits 1.74 times above the Metal calibration span and 1.81 times below the smallest shift span; `ORIGIN_ULP_BOUND = 8` is twice the 4.0 of a quantized tile switch on either backend. No verdict here depends on that choice: the largest classified span is 147.0 (`W = 16`, 64 tokens), the same verdict under 256 or 512, and the largest classified layer 0 span is 4.0, the same under 8 or anything above 4.

## Kernels that switch with the block width on Metal (M3 Ultra)

Three switches reach layer 0, at 2, 9 and 18 rows. The one between `W = 8` and `W = 16` is the attention kernel.

1. **`W = 1` to `W = 2`: the fused QKV projection leaves `qmv` for `qmv_wide`.** `dispatch_qmv` in the overlaid `backend/metal/quantized.cpp` sends `M >= 2` affine products to `affine_qmv_wide` on GPU generation 15 and later (`use_qmv_wide`). Its reduction order differs from `qmv`: 13 layer 0 V elements differ by at most 0.125 steps from `W = 2`, and the survey's `wide` arm differs at width 2 while its `narrow` arm (the `qmv_wide` retry) is `equal`. With `MLXCEL_QMV_WIDE=0`, `W = 2` and `W = 8` are byte-`equal`.
2. **`W = 8` to `W = 9`: attention leaves the vector kernel.** `ScaledDotProductAttention::eval_gpu` in MLX's `backend/metal/scaled_dot_product_attention.cpp` runs `sdpa_vector` (or `sdpa_vector_2pass`) while the query length is at most 8 (`q_pre.shape(2) <= 8`; the `sdpa_split` path needs the query rows times the GQA factor to exceed 32 on generation 15, so with Qwen3's factor of 2 it never applies here) and the steel full-attention kernel, `sdpa_full_self_attention_metal`, from 9 query rows. Evidence: the span jumps from 79.812 at `W = 8` to 147.0 at `W = 9` and stays there through 17; with `MLXCEL_QMV_WIDE=0` the history goes from byte-`equal` at `W = 8` to differing at `W = 9` while layer 0 K and V stay byte-identical; and the survey's stage capture names `first divergence: layer 0 (qwen3) sdpa at position 0` at widths 9 and 16, with layer 0 `keys` and `values` equal.
3. **`W = 17` to `W = 18`: the fused QKV projection becomes a matrix product.** `dispatch_qmm_t` switches to `qmm_splitk` at `M >= get_qmv_batch_limit(K, N)`, which on an Ultra (`'d'`) of generation 13 or later is 18 for `K <= 4096, N <= 4096`; the fused projection is `K = 1024, N = 4096`. Evidence: layer 0 K and V go from at most 0.125 steps at `W = 17` to 4.0 and 1.0 steps at `W = 18`, unchanged with `MLXCEL_QMV_WIDE=0`, and the stage capture names `first divergence: layer 0 (qwen3) keys at position 0` at width 32. The MLP projections (`K = 1024, N = 3072` and `K = 3072, N = 1024`) have the same limit of 18 and switch with it.

Two more quantized switches fall inside the measured widths but leave layer 0 alone. `o_proj` (`K = 2048, N = 1024`) has a limit of 32, so it becomes `qmm_splitk` at `W = 32`, which changes layers 1 to 27 only (the span moves from 58.375 at `W = 31` to 69.125 at `W = 32`, layer 0 unchanged at 4.0). The tied-embedding LM head (`N = 151936`) has a limit of 12. The harness reads its logits from a one-token step after the history, so that switch never reaches them, but it does enter the survey's block logits at widths 16 and 32.

The plain arm's one-token step is a different kernel again (the fused QKV, norm and RoPE decode launcher of `qwen3.rs`), and the `MLXCEL_QMV_WIDE=0` runs at `W = 2` and `W = 8` show that it writes the same bytes as `qmv` would.

## What carries over to M1

The attention switch in (2) does not depend on the GPU: the vector kernels serve at most 8 query rows on every Metal device, so on M1 Pro too the attention kernel changes between `W = 8` and `W = 16`, at 9 rows. (Below generation 15, `use_split` lowers its row threshold to 8, so on M1 Pro a block of 5 to 8 rows over at least 128 keys may take `sdpa_split` instead of `sdpa_vector`; that is still below the 9-row switch.) That matches #4121's M1 Pro observation (no differing bytes through `W = 8`, differing bytes from `W = 16`), and the M3 Ultra runs with `MLXCEL_QMV_WIDE=0` reproduce exactly that pattern with layer 0 untouched. The quantized-matmul switches do depend on the GPU. `qmv_wide` is not used for affine weights below generation 15. At this pin `dispatch_qmm_t` tries `qmv_mma` before the batch limit for any product of at most 16 rows, and on a non-Ultra generation 13 GPU `use_qmv_mma` admits affine 4-bit products from 3 rows once `N * K >= 2^21`, which all four Qwen3-0.6B projections meet. So on M1 Pro the projections would take `qmv_mma` from 3 through 16 rows and `qmm_splitk` from 17; the batch limit of 10 for the fused projection and mlxcel's 5-to-8-row `mlxcel_affine_qmm_t_rows` route are both shadowed by `qmv_mma`, and no quantized switch falls between 8 and 16 rows. The affine `qmv_mma` route arrived with the MLX pin bump of #3517 (2026-11-29), after the 2026-11-08 M1 Pro measurement, so that measurement ran on a different quantized dispatch. Whether those kernels change bytes at the M1 Pro widths was not measured, here or on M1 hardware; the measured M1 Pro record of #4121 predates the per-element comparator.

## Block-versus-chain survey

`models::speculative_exactness_survey_tests::survey_block_vs_chain` on the `engine` route. Cells are the share of the first block row's logit bytes that differ from the single-token chain, `wide` / `narrow` (the `qmv_wide` retry).

| width | prompt 8 | prompt 600 | prompt 2100 |
|---|---|---|---|
| 2, 4, 8 | 51.1% / equal | 47.5% / equal | 40.1% / equal |
| 9 | 51.2% / 44.1% | not run | not run |
| 16 | 51.2% / 44.2% | 45.0% / 51.9% | 40.0% / 41.1% |
| 32 | 53.5% / 44.7% | not run | not run |

Through width 8 the only difference from the chain is `qmv_wide`: turning it off makes the verify block byte-equal to the chain at every prompt length. From width 9 the attention kernel differs whatever the quantized kernel.

```bash
RUST_MIN_STACK=16777216 EXACTNESS_SURVEY_MODEL=models/qwen3-0.6b-4bit EXACTNESS_SURVEY_WIDTHS=2,4,8,16 \
  cargo test --features metal,accelerate --profile test-fast --lib \
  models::speculative_exactness_survey_tests::survey_block_vs_chain -- --ignored --nocapture
# localization
EXACTNESS_SURVEY_DIAG=1 EXACTNESS_SURVEY_WIDTHS=2,8,9,16,32 EXACTNESS_SURVEY_PROMPTS= ... (same command)
```

## What this does not show

- M1 hardware. The M1 Pro boundary between `W = 8` and `W = 16` was not re-measured on an M1, and the M1 Ultra conditions of #2778 were not reproduced.
- The #2778 Qwen3 `copy` swing at position 197 (2.0 against about 35), item 3 of #4143. The original prompt is still unavailable, so it was not attempted; every flip here is at a margin of one or two logit steps.
- Other KV modes, fp16 KV, other checkpoints, other corpora. One checkpoint, one corpus, one host.
