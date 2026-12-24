# Plain versus block-built KV history on Qwen3-0.6B, GB10 CUDA (2026-12-19)

Issue #4121, the follow-up of #2778. `examples/kv_history_divergence.rs` builds the same token history twice, one token per forward (plain) and `W` tokens per forward (block), and compares the stored K and V element by element. This record classifies every run with the comparator of `docs/notes/kv-contents-reproducer-spec.md` ("Per-element classification"), names the kernels that change with the block width on CUDA, and runs Qwen3 dense through the block-versus-chain survey.

Everything here was measured on CUDA. The M1 Pro Metal observations in #4121 (zero differing KV bytes through `W = 8`, differing bytes from `W = 16`) were not rerun, and nothing below answers them: the Metal kernel that switches between `W = 8` and `W = 16` was identified afterwards in [kv-history-classification-qwen3-metal-2026-12-21.md](kv-history-classification-qwen3-metal-2026-12-21.md) (#4143).

## Host and inputs

- NVIDIA GB10 (sm_121), driver 580.178.04, kernel 7.0.0-1019-nvidia, CUDA 13.0, cuDNN 9.27.0. Build `--features cuda` with `MLX_CUDA_ARCHITECTURES=121`, MLX pin `6371f1ce`, branch `fix/issue-4121-kv-history-classify`.
- Checkpoint `qwen3-0.6b-4bit` (bf16 activations and KV, affine 4-bit, group 64; 28 layers, 16 query and 8 KV heads, head_dim 128).
- Corpus: the repository's `LICENSE`, sha256 `e781d55fc4cee1c4f46b4db44ba4cd4e55188524fe94c133423b5a283fe77536`. Context 64 tokens.
- `MLX_ENABLE_TF32=0` on every run. The 448-token runs also set `MLXCEL_SDPA_DETERMINISTIC=1`; the reason is in "The 256-key decode switch".
- Every GPU command ran under `gpu-lock run --tag issue-4121`.

```bash
cargo build --release --features cuda --example kv_history_divergence
# 64-token span, default environment
MLX_ENABLE_TF32=0 target/release/examples/kv_history_divergence models/qwen3-0.6b-4bit LICENSE <W> 64 64
# 448-token span
MLX_ENABLE_TF32=0 MLXCEL_SDPA_DETERMINISTIC=1 target/release/examples/kv_history_divergence models/qwen3-0.6b-4bit LICENSE <W> 64 448
```

## Classification, 64-token span

`span` is the comparator's `ulp_span` at the channel scale (`ULP_BOUND = 256`, `ORIGIN_ULP_BOUND = 8`). `row span` is the same comparison at the row scale, printed as a control. Flips are argmax disagreements on the following one-token step; every one was at a top-two margin of one or two bf16 logit steps.

| `W` | layer 0 K / V | max span (layer 0) | row span | growth tau / ratio | flips | class |
|---|---|---|---|---|---|---|
| 1, 2, 3 | identical | 0 | 0 | 0 / 1 | 0 | equal |
| 4 | identical | 29.0 (0) | 55.0 | 0.163 / 1.36 | 1 (pos 48, margin 0.125) | rounding-equivalent |
| 5 | identical | 48.75 (0) | 87.5 | 0.105 / 1.40 | 0 | rounding-equivalent |
| 7 | identical | 26.0 (0) | 54.0 | 0.170 / 1.35 | 0 | rounding-equivalent |
| 8 | differ | 27.75 (4.0) | 44.375 | 0.178 / 1.23 | 1 (pos 48, margin 0.125) | rounding-equivalent |
| 9 | differ | 26.07 (4.0) | 41.0 | 0.156 / 1.22 | 0 | rounding-equivalent |
| 16 | differ | 24.875 (4.0) | 34.125 | 0.205 / 1.35 | 1 (pos 48, margin 0.125) | rounding-equivalent |
| 32 | differ | 24.875 (4.0) | 34.125 | 0.205 / 1.35 | 0 | rounding-equivalent |
| 33 (`MAX_N = 66`) | differ | 111.0 (4.0) | 112.0 | 0.188 / 1.31 | 0 | rounding-equivalent |
| 4, `MLXCEL_SDPA_FALLBACK_MAX_QUERIES=0` | identical | 115.0 (0) | 113.5 | 0.148 / 1.28 | 0 | rounding-equivalent |
| 8, `MLXCEL_SDPA_FALLBACK_MAX_QUERIES=0` | differ | 111.0 (4.0) | 112.0 | 0.229 / 1.39 | 0 | rounding-equivalent |

No run had a clipped element, a row written in one arm only, or a differing element at the 64 context positions, and the plain arm reproduced its own logits and KV bytes at every traced position.

## Classification, 448-token span (`MLXCEL_SDPA_DETERMINISTIC=1`)

| `W` | positions traced | max span (layer 0) | row span | growth tau / ratio | flips | worst logit delta | class |
|---|---|---|---|---|---|---|---|
| 2 | 224 | 0 (0) | 0 | 0 / 1 | 0 | 0 | equal |
| 3 | 149 | 0 (0) | 0 | 0 / 1 | 0 | 0 | equal |
| 4 | 112 | 50.5 (0) | 93.0 | -0.009 / 0.97 | 3 (pos 48, 272, 284; margins 0.125) | 1.08 at pos 48 | rounding-equivalent |
| 8 | 56 | 62.28 (4.0) | 64.22 | 0.065 / 1.10 | 3 (pos 48, 168, 280; margins 0.125, 0.25, 0.125) | 1.5 at pos 264 | rounding-equivalent |
| 16 | 28 | 24.625 (4.0) | 44.22 | 0.073 / 1.08 | 1 (pos 48, margin 0.125) | 1.22 at pos 48 | rounding-equivalent |
| 32 | 14 | 24.625 (4.0) | 44.22 | 0.073 / 1.08 | 0 | 0.81 at pos 352 | rounding-equivalent |

The reproducible classified runs, every `W >= 16`, are `rounding-equivalent`; the two default-environment 448-token runs are `unreliable` (see "The 256-key decode switch"). `W = 16` and `W = 32` give the same KV statistics at both spans; their flips differ because they probe different positions. The classification line of every `W >= 16` run, verbatim (tab-separated):

```text
# 64 tokens, W = 16
# classification	width	16	backend	NVIDIA GPU (CUDA)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	24.875	origin_ulp_bound	8	layer0_max_ulp_span	4.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.2045	growth_ratio	1.3546	reasons	-
# 64 tokens, W = 32
# classification	width	32	backend	NVIDIA GPU (CUDA)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	24.875	origin_ulp_bound	8	layer0_max_ulp_span	4.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.2045	growth_ratio	1.3546	reasons	-
# 64 tokens, W = 33
# classification	width	33	backend	NVIDIA GPU (CUDA)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	111.000	origin_ulp_bound	8	layer0_max_ulp_span	4.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.1880	growth_ratio	1.3065	reasons	-
# 448 tokens, deterministic, W = 16
# classification	width	16	backend	NVIDIA GPU (CUDA)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	24.625	origin_ulp_bound	8	layer0_max_ulp_span	4.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.0725	growth_ratio	1.0798	reasons	-
# 448 tokens, deterministic, W = 32
# classification	width	32	backend	NVIDIA GPU (CUDA)	kv_dtype	bfloat16	class	rounding-equivalent	scale	channel	ulp_bound	256	max_ulp_span	24.625	origin_ulp_bound	8	layer0_max_ulp_span	4.000	n_clipped	0	holes	0	context_diff_elems	0	growth_tau	0.0725	growth_ratio	1.0798	reasons	-
# 448 tokens, default, W = 16
# classification	width	16	backend	NVIDIA GPU (CUDA)	kv_dtype	bfloat16	class	unreliable	reasons	the plain arm did not reproduce its own logits; see the plain-vs-plain-repeat control
# 448 tokens, default, W = 32
# classification	width	32	backend	NVIDIA GPU (CUDA)	kv_dtype	bfloat16	class	unreliable	reasons	the plain arm did not reproduce its own logits; see the plain-vs-plain-repeat control
```

## Controls

Each run also prints four `# control` lines.

- `plain-vs-plain-repeat`: the plain arm against its own repeat. `equal` in every run above except the two default-environment runs in "The 256-key decode switch".
- `plain-vs-block-row`: the main comparison at the row scale; the `row span` column above.
- `plain-vs-block-shifted`: the block arm with every history row written one position late. `corrupted` in every run, span 466 to 479, layer 0 span 464 to 475.
- `plain-vs-block-shifted-layers1+`: the same shift in layers 1 to 27 only, so the layer 0 rule cannot fire. `corrupted` in every run on `ULP_BOUND` alone, span 466 to 479.

## Calibration of `ULP_BOUND` and `ORIGIN_ULP_BOUND`

The calibration runs are every run above with `W < 16`, at both spans and both SDPA routings. Their origins are identified (next section): an SDPA kernel change from 4 query rows and a quantized-matmul kernel change from 8 rows, both reductions accumulated in f32 in a different order. Their largest span is 115.0 (`W = 4` with the cuDNN routing), and the row-shift control's smallest is 466. `ULP_BOUND = 256` is the smallest power of two at least twice the first (230), and it stays 1.8 times below the second. Layer 0 is computed from the token embeddings alone, so it isolates the write path's own arithmetic: 0 below 8 rows and at most 4.0 steps from 8 rows. `ORIGIN_ULP_BOUND = 8` is twice that, by the same rule.

The bounds depend only on the `W < 16` runs and the shift control, not on the `W >= 16` runs they classify; an earlier draft used `ULP_BOUND = 128`, and no verdict in this record changes between 128 and 256 (largest classified span 111, largest calibration span 115). The span is measured at the channel scale (the largest magnitude of that head and head_dim index over every position) because Qwen3's K carries outlier channels up to 494: at the row scale one step of a row holding such a channel is 2.0 for all 128 of its elements, so the row scale under-reports every other channel of that row.

## Kernels that switch with the block width on CUDA

There is no discontinuity between `W = 8` and `W = 16` on GB10. Two kernel switches happen at narrower widths, and a third, unrelated to the width, at 256 cache positions.

1. **`W = 3` to `W = 4`: attention.** `supports_sdpa_vector` in MLX's `backend/cuda/scaled_dot_product_attention.cu` accepts `query_sequence_length < 4`. A causal block of 4 to 32 rows over a longer cache is refused by cuDNN under `MLXCEL_SDPA_FALLBACK_MAX_QUERIES` (default 32) and runs MLX's unfused ops fallback; with that variable at 0, or above 32 rows, it runs cuDNN. Evidence: at `W = 4` to `W = 7` layer 0 K and V are byte-identical while every later layer differs, and the survey's stage capture names `first divergence: layer 0 (qwen3) sdpa at position 0` at `W = 4` and `W = 7` with layer 0 `keys` and `values` equal on every row.
2. **`W = 7` to `W = 8`: the quantized projections.** `QuantizedMatmul::eval_gpu` in `backend/cuda/quantized/quantized.cpp` runs `qmv` while `M * B < qmv_below`, which is 8 for `M > 1`, and `qmm_sm80` from 8 rows on compute capability 12.1 (`affine_qmv_tc` needs 10.x and `qmm_sm90` 9.x). Evidence: layer 0 K and V first differ at `W = 8` (up to 4.0 steps), and the stage capture names `first divergence: layer 0 (qwen3) keys at position 0` at `W = 8`.
3. **256 cache positions: one-row decode attention.** From 256 positions the one-token step's SDPA runs cuDNN, whose stream-K engine is not reproducible run to run on GB10 (`MLXCEL_SDPA_DETERMINISTIC`, #3898). This changes the plain arm only.

## The 256-key decode switch

At the default environment the 448-token runs at `W = 16` and `W = 32` stop with `negative control failed`, and their classification line reads `unreliable`. Their `plain-vs-plain-repeat` control is `corrupted` on the growth rule alone (tau 0.59 and 0.63, ratio infinite: the first quarter of the history is byte-identical and the differences start past 256 positions, span 16.5 and 35.0). Their flips also change between repeats: an earlier pair of runs gave 1 and 0 flips, the final pair 3 (positions 48, 272, 320, one of them at a margin of 0) and 1 (position 320). `MLXCEL_SDPA_DETERMINISTIC=1` sends that step to the vector kernel, and with it the repeat control is `equal` in every 448-token run. The 64-token runs stay below 256 positions and need no switch.

## Block-versus-chain survey

`models::speculative_exactness_survey_tests::survey_block_vs_chain` takes Qwen3 dense through its `engine` route (the plain `LanguageModel` forward that prompt lookup verifies with) without changes; Qwen3 has no family probe, so there are no `family` rows. The Qwen3 stage captures added for this issue make `EXACTNESS_SURVEY_DIAG=1` localize a divergence. Cells are the share of the first block row's logit bytes that differ from the single-token chain; `narrow` (the `qmv_wide` retry) gave the same verdict in every row.

| width | prompt 8 | prompt 600, default | prompt 600, deterministic | prompt 2100, default | prompt 2100, deterministic |
|---|---|---|---|---|---|
| 2 | equal | differs (46.8%) | equal | differs (46.6%) | equal |
| 4 | differs (44.9%) | differs (45.0%) | differs (46.0%) | differs (42.3%) | differs (47.1%) |
| 8 | differs (48.8%) | differs (45.7%) | differs (45.1%) | differs (42.9%) | differs (46.9%) |
| 16 | differs (48.8%) | differs (45.7%) | differs (45.1%) | differs (46.8%) | differs (51.3%) |

Since #4370 the deterministic columns no longer hold on main: with `MLXCEL_SDPA_DETERMINISTIC=1` the CUDA verify forward gives every row its decode-step kernels, and `qwen3-0.6b-4bit` is equal at every surveyed width from 2 to 16 ([verify-block-rows-gb10-2026-12-24.md](verify-block-rows-gb10-2026-12-24.md)). The history classification above is unaffected, because the harness appends blocks with a plain forward and not through that verify path.

The width-2 differences at 600 and 2100 tokens are the 256-key decode switch, not the width: they disappear with `MLXCEL_SDPA_DETERMINISTIC=1`. The survey measures one verify forward against its chain at equal history; the harness above measures the history each one leaves, so the two tables answer different questions.

```bash
EXACTNESS_SURVEY_MODEL=models/qwen3-0.6b-4bit EXACTNESS_SURVEY_WIDTHS=2,4,8,16 MLX_ENABLE_TF32=0 \
  cargo test --release --features cuda --lib survey_block_vs_chain -- --ignored --nocapture --test-threads=1
# the same with MLXCEL_SDPA_DETERMINISTIC=1, and the localization:
EXACTNESS_SURVEY_DIAG=1 EXACTNESS_SURVEY_WIDTHS=3,4,7,8 EXACTNESS_SURVEY_PROMPTS= ...
```

## What this does not show

- Metal. The M1 Pro step between `W = 8` and `W = 16` and the M1 Ultra conditions of #2778 were not measured here, and the CUDA thresholds above are not evidence for them. An M3 Ultra Metal run followed in [kv-history-classification-qwen3-metal-2026-12-21.md](kv-history-classification-qwen3-metal-2026-12-21.md) (#4143).
- The #2778 Qwen3 `copy` swing at position 197 (2.0 against about 35). The flips here are all at margins of one or two logit steps; the original prompt is still unavailable.
- Other KV modes. Qwen3 does not own its caches, so the int8 and Turbo arms cannot be installed through this harness.
- One checkpoint, one corpus, one host.
