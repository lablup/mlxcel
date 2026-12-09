// Mid-size prefill projections (`match_prefill_projection`, issue #3763).
//
// gfx11 only. The config uses the RDNA3 WMMA intrinsic
// (`WMMAR3_F32_16x16x16_F16`), which gfx12 (RDNA4) cannot select and CDNA
// (gfx9) does not have, and it was measured only on gfx1151. `tuning.rs`
// splices this sequence into `bigk_vecmat_tuning.mlir` and wires it from the
// entrypoint only when the resolved `--iree-rocm-target` is a gfx11 part;
// every other target gets the base spec unchanged.
//
// The batched engine's prefill graph multiplies an [M, K] f16 activation by an [N, K]
// f16 weight (checkpoint layout, contraction on both operands' last axis)
// into an f32 result, with M the context capacity. For 128 <= M <= 512 the
// compiler default is `workgroup = [64, 128]`, `subgroup = [2, 4]`,
// `reduction = [0, 0, 8]` on 128 threads, which needs more than the 256
// VGPRs a wave can hold. IREE 3.12 kept its spills out of the main loop;
// the LLVM AMDGPU backend in IREE 3.14 spills and reloads 128-bit scratch
// slots inside it (the LLVM IR IREE emits is the same on both), so the
// llama-3.2-1b gate/up dispatch at M = 256 went from about 0.6 ms to 1.4 ms
// and the down projection from 0.57 ms to 1.7 ms, a 17% batched throughput
// loss (issue #3763). The config below keeps the K step and the WMMA
// intrinsic but splits the tile over eight 2 x 2 subgroups of 256 threads
// (`workgroup = [128, 64]`), which needs no scratch at all and runs those
// dispatches at about 0.48 and 0.38 ms. The K step and the per-subgroup
// accumulation order are unchanged, so the results are the same as with
// the default config. The predicates keep the measured range: M a multiple
// of 128 between 128 and 512 (from M = 768 up the default already switches
// to a 128 x 128 tile without spills), N a multiple of 64 and K a multiple
// of 128 so the tile divides the problem.

  transform.named_sequence @match_prefill_projection(%arg0: !transform.any_op {transform.readonly}) -> (!transform.any_op, !transform.any_param) {
    %batch_dims, %m_dims, %n_dims, %k_dims = transform.iree.match.contraction %arg0,
      lhs_type = f16, rhs_type = f16, output_type = f32,
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>]
      : !transform.any_op -> !transform.param<i64>
    transform.iree.match.dims_equal %batch_dims, [] : !transform.param<i64>
    %lhs = transform.get_operand %arg0[0] : (!transform.any_op) -> !transform.any_value
    %rhs = transform.get_operand %arg0[1] : (!transform.any_op) -> !transform.any_value
    transform.iree.match.dim_bounds %lhs[0], umin = 128, umax = 512 : !transform.any_value
    transform.iree.match.dim_is_multiple_of %lhs[0], 128 : !transform.any_value
    transform.iree.match.dim_is_multiple_of %rhs[0], 64 : !transform.any_value
    transform.iree.match.dim_is_multiple_of %rhs[1], 128 : !transform.any_value
    %0 = transform.param.constant #iree_codegen.compilation_info<lowering_config = #iree_gpu.lowering_config<{mma_kind = #iree_gpu.mma_layout<WMMAR3_F32_16x16x16_F16>, promote_operands = [0, 1], reduction = [0, 0, 8], subgroup = [2, 2, 0], workgroup = [128, 64, 0]}>, translation_info = <pipeline = #iree_gpu.pipeline<TileAndFuse> workgroup_size = [256, 1, 1] subgroup_size = 32, {gpu_pipeline_options = #iree_gpu.pipeline_options<prefetch_num_stages = 2, no_reduce_shared_memory_bank_conflicts = false, use_igemm_convolution = false>}>> -> !transform.any_param
    transform.yield %arg0, %0 : !transform.any_op, !transform.any_param
  }
