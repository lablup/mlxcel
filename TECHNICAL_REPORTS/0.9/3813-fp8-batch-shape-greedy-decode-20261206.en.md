# Technical Report: PR #3813 - FP8 greedy decode independent of batch shape

**Date**: 2026-12-06
**Status**: Completed
**Languages**: Rust, C++, Python
**Risk Level**: Low

## Summary

With an FP8 E4M3 paged KV pool on CUDA, a greedy request's tokens depended on how many other requests shared its decode step. The f16 pool in the same runs held every token. The cause was not the FP8 read path. MLX's CUDA RoPE rounded a row rotated alone (`rope_single*`, batch of one) and the same row in the array-offset batched launch (`rope*`, from #3665) differently in about 1 in 100,000 elements. The CUDA rope overlay now sends every kernel's angle and rotation through one helper with explicitly rounded products and sums, and the two launches are bit-identical (0 of 6.1M bf16 elements differ). `paged_fp8.rs` and the FP8 kernel port are unchanged. Metal is untouched.

## Problem

Since #3714 the FP8 pool is the CUDA default for any checkpoint that declares FP8 KV, including the epic's target model `nvidia/Gemma-4-31B-IT-NVFP4`. The padding tests of #3695 therefore compared only the first 32 tokens on the FP8 arm (`FP8_PREFIX`) against all 114 on f16, and FP8 parity could not serve as a gate until the divergence was explained. The issue stated a rule: if the plan is fully pinned and FP8 still diverges while f16 holds, it is a defect, otherwise it is quantization noise. The pinned plan still diverged at 3 of 4 prompt lengths on FP8 only, so it is a defect.

Two effects were mixed together in the original reproduction:

- Plan shape. At 600 filler words the lone request gathers (615 tokens, below the 4096 floor) while the batch of 3 takes the fused V2 read (1843 tokens, above 1536). That alone changes tokens on both pools. Pinning the plan is needed for token equality across batch shapes. The tests run under `MLXCEL_PAGED_ATTENTION_NATIVE=1 MLXCEL_PAGED_DECODE_V2_TARGET_CTAS=1`. Lowering only `MLXCEL_PAGED_V2_MIN_KV_TOKENS` is not enough, because it lowers just the single-request floor, so a 3-row batch at 300 words and the 4-row padded bucket at 600 still gather.
- RoPE rounding. With the plan fully pinned, FP8 still diverged. Setting `MLXCEL_BATCHED_DECODE_LAUNCHES=0`, or switching only the RoPE to the per-row route, made both pools bit-exact (top-1 logprob drift 0 over 114 tokens). That isolated RoPE.

## Mechanism

`rope_single_impl` and `rope_impl` in upstream MLX wrote the same expressions, but nvcc contracted the multiply-add chains into FMAs differently in each kernel. One ulp of difference in K or Q does not move a token on f16. E4M3 storage has 3 mantissa bits, so a K value near a rounding boundary lands on a neighbour 6 to 12% away, and the flip follows at the next near-tie in the logits.

Hypotheses ruled out: KV scale handling (this checkpoint has no scales, all 1.0), and dequant precision (E4M3 decodes exactly to bf16 and f32, and with both arms gathering at 600 filler words FP8 holds all tokens).

## Change summary

- `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/rope.cu`: new `rope_angle` and `rope_rotate<forward>` device helpers built from `__fmul_rn`, `__fadd_rn` and `__fsub_rn`. Every kernel computes the position scale (`__fmul_rn(scale, offset)`), the angle and the rotation through them, so the result no longer depends on which kernel the code was inlined into. The overlay README records the modification.
- `src/lib/mlxcel-core/src/ffi_tests.rs`: new CUDA test `test_fast_rope_single_row_matches_offsets_batch_bitwise_on_cuda`, comparing the single-row and offsets-batch launches bitwise.
- `src/server/batch/scheduler_step_inputs_tests.rs`: new `fp8_greedy_tokens_do_not_depend_on_batch_shape`, request 0 alone against a batch of 3 on FP8 and f16 pools in one process at 300, 600, 1400 and 2000 filler words, asserting the fused read served every step. It runs its body in a child test process, because the plan pin is read once per process and would otherwise leak into the gather-path tests. `FP8_PREFIX` is removed, and the fused-path padding tests now compare all 114 tokens on both pools under the pinned plan.
- `scripts/ci/check_env_var_docs.py`: allowlists the test-only `MLXCEL_STEP_INPUTS_PINNED_CHILD` marker.
- `docs/turbo-kv-cache.md`: states only the measured coverage and that the pin's speed cost was not measured.

## Attribution data

GB10, Llama 3.2 1B 4bit, `MLXCEL_STEP_INPUTS=0`, no padding, page 32, 114 tokens, main `b2cf2a567`. First divergence token, FP8 / f16:

| filler words | unpinned | full pin, main | full pin, this PR |
|---|---|---|---|
| 300 | 27 / 68 | 79 / none | none / none |
| 600 | 45 / none | none / none | none / none |
| 1400 | 29 / none | 29 / none | none / none |
| 2000 | not run | 52 / none | none / none |

At the 600 flip (token 45) the alone gap of 0.156 is about one bf16 step (the top logit is near 22.9, so a step is 0.125) plus log-softmax rounding. Every other flip is below one step, which is why a tie-gap rule alone could not separate defect from noise there.

## Technical decisions

- Fix the rounding at the source instead of loosening the tests. A tolerance on FP8 would hide the defect and keep FP8 unusable as a parity gate.
- Explicit round-to-nearest intrinsics instead of `-fmad=false` on the whole overlay. The compile flag would change every kernel in the translation unit and its throughput, while the intrinsics pin only the RoPE arithmetic. The cost is that the compiler can no longer fuse these operations, which could slow decode. That was not measured.
- Pin the plan in the tests instead of making the plan batch-invariant. The plan choice (gather against fused, chunk counts) is a performance decision. Chunk count flips both pools, so exact equality across plans is not a goal here.
- Child process for the pinned test. The env var is cached per process, so isolation in-process is not possible.

## Verification

- On GB10: `scheduler_step_inputs` 9/9 in f16 and FP8 modes; `scheduler_decode_graphs` 29/29 with and without `MLXCEL_DECODE_GRAPHS_FP8=1`; mlxcel-core `rope` 58 passed and `paged` 300 passed; clippy (`-p mlxcel-core -p mlxcel --features cuda --lib --tests -D warnings`) and fmt clean.
- On the tree merged with main, `check_env_var_docs.py` and `check_used_by.py` pass. Real-model CUDA tests on GB10 passed: `causal_prefill_greedy_parity` 7/7, `deepseek_v2_greedy_parity` 2/2, `paged_decode_v2_greedy_parity` 3/3, `mlx_test_guard_coverage` 6/6.
- On main the new batch-shape test fails on FP8 at 300, 1400 and 2000 filler words (tokens 79, 29, 52).

## Not verified

- Decode throughput impact of the RoPE change. Nothing measured it.
- The 31B NVFP4 default path (`kv_pool_dtype fp8_e4m3`, one prompt alone against 4 concurrent, 128 tokens). It needs the B200 and runs with #3725.
- Coverage is the four measured filler lengths on one 1B checkpoint. Other head dimensions, RoPE variants (frequency table against base) beyond the two measured, and unpinned plans are not covered.
- Unpinned f16 request 0 now parts at token 42 in the padding test at a bf16 tie. That is the padded-gathers/unpadded-fuses effect, not the RoPE, and is why the padding tests pin the plan.

## Learning points

- When a quantized cache diverges and the unquantized one does not, the quantizer amplifies a small upstream difference. Look upstream of the quantizer for a bit-level difference before blaming the quantized read.
- Two kernels written with identical source expressions are not guaranteed to round identically, because FMA contraction is a per-kernel compiler decision. A bitwise ffi test between launch variants is the cheap guard.
- A tie-gap rule needs the logit scale. A 0.125 gap at a top logit near 23 is one bf16 step, so it is rounding, not signal.
