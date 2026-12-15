// Copyright 2025 mlx-lm-rs authors
// Native safetensors loading and Metal 4 / turbo / paged fused-attention
// launchers for the mlx_cxx bridge. Split out of mlx_cxx_bridge.cpp.

#include "mlx_cxx_internal.h"
#include "sparse_v_sdpa.h"          // fused Sparse-V SDPA kernel.
#include "turbo4_delegated_sdpa.h"  // fused Turbo4Delegated SDPA kernel.
#include "turbo_packed_attention.h"
#include "paged_attention.h"        // fused paged-attention decode kernel (#123).
#include "paged_attention_v2.h"     // paged decode v2 + merge kernels (#898).
#include "paged_decode_split.h"     // CUDA single-query paged decode.
#include "fused_norm.h"
#include "head_norm_rope.h"        // per-head norm + RoPE for batched decode (CUDA).
#include "kernel_tactics.h"        // per-row-bucket launch tactics.
#include "gemma_norm.h"            // fused Gemma sandwich norms (CUDA).             // fused residual-add + RMSNorm kernel (#905).
#include "fused_rope_append.h"      // fused q/k RoPE + KV-append layout (#905).
#include "kv_inplace_write.h"       // in-place decode KV row write (#1959).
#include "kv_inplace_scatter.h"     // in-place batched decode KV row write (#3665).
#include "step_inputs.h"            // persistent decode step inputs (#3667).
#include "step_graph.h"             // whole-step graph capture and replay (#3668).
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include "mlx/backend/cuda/load_staging.h"  // weight upload counters (#1564).
#if !defined(_WIN32)
// PTX cache trusted group (#3503). Not on Windows, where the header brings in
// <windows.h> and the cache is judged by ACLs.
#include "mlx/backend/cuda/ptx_cache_dir.h"
#endif
#elif defined(MLXCEL_BRIDGE_ROCM_BACKEND)
#include "mlx/backend/rocm/rocm.h"
#include "mlx/backend/rocm/load_staging.h"  // weight upload counters (#1564).
#if !defined(_WIN32)
// hsaco cache trusted group (#3527). POSIX only, as for CUDA.
#include "mlx/backend/rocm/hsaco_cache_dir_trust.h"
#endif
#endif

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include "mlx/backend/cuda/cuda.h"  // cu::is_available

namespace mlx::core::cu {
// Defined in the device.cpp overlay (lablup/mlxcel#3387).
uint64_t graph_launch_count();
void default_graph_limits(int* max_ops, int* max_mb);
uint64_t counted_input_elements(
    uint64_t data_size, uint64_t rows_read, uint64_t rows);
// Defined in the allocator.cpp overlay (lablup/mlxcel#3667).
void mlxcel_unified_alloc_stats(uint64_t* out);
} // namespace mlx::core::cu
// Defined in the mlxcel overlay of MLX's CUDA qmm/qmv.cu.
namespace mlx::core {
int affine_qmv_tc_max_rows();
int affine_qmv_tc_rule(uint32_t N, uint32_t K);
int affine_qmv_tc_config(uint32_t N, uint32_t K);
int affine_qmv_tc_geometry(uint32_t N, uint32_t K);
}  // namespace mlx::core
#endif

namespace mlx_cxx {

// ── Native safetensors loading ────────────────────────────────────────

// ── Metal 4 fused attention kernel scaffolding ────────────────────────────────
//
// BACKGROUND: Metal 4 (available on M5 and later) introduces TensorOps —
// first-class tensor primitives built into the Metal Shading Language (MSL).
// Key capabilities relevant to attention fusion:
//
//   - MTLTensor: Native GPU tensor resource type with explicit layout control.
//     Allows keeping intermediate Q, K, V, scores, and context vectors
//     on-chip in registers between shader stages.
//
//   - Tensor matmul / reduction: MSL built-in operators for fusing QKV
//     projection, RoPE, score computation, softmax, and output projection
//     into a SINGLE GPU dispatch, eliminating all intermediate memory writes.
//
//   - MTL4MachineLearningCommandEncoder: Encodes full ML subgraphs onto the
//     GPU command timeline, enabling the Neural Accelerator to execute an
//     entire attention layer without returning to the CPU scheduler.
//
// CURRENT STATUS:
//   - For standard SDPA, this bridge delegates to upstream MLX
//     `fast::scaled_dot_product_attention()`, which can dispatch to the
//     backend Metal/NAX fused kernels when eligible.
//   - For softcap attention (Gemma family), this bridge currently keeps the
//     existing compiled softcap fallback.
//   - window_size metadata is currently represented by explicit masks from
//     Rust model code (no dedicated on-chip band-mask kernel here yet).
//
// WHEN TO IMPLEMENT THE FULL KERNEL:
//   Requirements:
//     - macOS 26.2 or later (first macOS release supporting Metal 4)
//     - Xcode with Metal 4 SDK (WWDC25 release cycle)
//     - M5 hardware for compilation and testing
//   Reference material:
//     - WWDC25 "Metal 4 TensorOps" session
//     - WWDC25 "Accelerate ML inference with Metal 4" session
//     - https://github.com/liuliu/example_matmul_metal4  (open-source matmul example)
//     - mlx/backend/metal/steel_attention.metal  (MLX baseline for reference)
//
std::unique_ptr<MlxArray> fused_metal4_attention(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray* mask,
    float softcap,
    int32_t window_size,
    bool use_metal4
) {
    // window_size is currently represented by an explicit mask from Rust.
    (void)window_size;

    std::optional<mlx::core::array> mask_opt = std::nullopt;
    std::string mask_mode = "";
    if (mask) {
        // Float masks are additive and take the attention dtype; bool/int
        // masks keep their select semantics (see `sdpa_mask_for_inputs`).
        mask_opt = sdpa_mask_for_inputs(mask->inner, q.inner, k.inner, v.inner);
        mask_mode = "array";
    }

    // Keep existing softcap semantics (including GQA) on the Metal4 bridge path
    // until upstream MLX provides a native fused softcap SDPA variant.
    if (softcap > 0.0f) {
        auto q_heads = q.inner.shape(1);
        auto kv_heads = k.inner.shape(1);
        std::unique_ptr<MlxArray> mask_holder = nullptr;
        if (mask_opt.has_value()) {
            mask_holder = std::make_unique<MlxArray>(mask_opt.value());
        }
        const MlxArray* mask_ptr = mask_holder ? mask_holder.get() : nullptr;

        if (q_heads > kv_heads && q_heads % kv_heads == 0) {
            int32_t n_rep = static_cast<int32_t>(q_heads / kv_heads);
            return compiled_softcap_sdpa_gqa(q, k, v, scale, softcap, n_rep, mask_ptr);
        }
        return compiled_softcap_sdpa(q, k, v, scale, softcap, mask_ptr);
    }

    // Standard path: delegate to upstream MLX fast SDPA so backend kernel
    // selection (including M5 NAX full/vector kernels) remains active.
    (void)use_metal4;
    return std::make_unique<MlxArray>(mlx::core::fast::scaled_dot_product_attention(
        q.inner, k.inner, v.inner, scale, /*window_size=*/-1, mask_mode, mask_opt
    ));
}

// Fused Sparse-V SDPA Metal kernel launcher. Implementation in
// `src/lib/mlxcelverse/kernels/sparse_v_sdpa.cpp`; we forward the call here so the
// new symbol shows up in the cxx-bridge ABI without bloating the bridge .cpp.
std::unique_ptr<MlxArray> turbo_sparse_v_weighted_sum(
    const MlxArray& attn_weights,
    const MlxArray& v_packed,
    const MlxArray& v_rescale,
    const MlxArray& codebook,
    int32_t dim,
    int32_t n_rep,
    float threshold) {
    auto out = mlxcel::turbo::sparse_v_weighted_sum(
        attn_weights.inner,
        v_packed.inner,
        v_rescale.inner,
        codebook.inner,
        dim,
        n_rep,
        threshold);
    return std::make_unique<MlxArray>(std::move(out));
}

// Fused Turbo4Delegated cold-V weighted-sum kernel launcher.
// Implementation in `src/lib/mlxcelverse/kernels/turbo4_delegated_sdpa.cpp`; we
// forward the call here so the new symbol shows up in the cxx-bridge ABI
// without bloating the bridge .cpp. The unrotated cold weighted sum returned
// here is paired with a host-side hot V matmul; the dequantised cold V never
// materialises in global memory (the whole point).
std::unique_ptr<MlxArray> turbo4_delegated_cold_weighted_sum(
    const MlxArray& attn_weights_cold,
    const MlxArray& v_packed_cold,
    const MlxArray& v_rescale_cold,
    const MlxArray& codebook,
    int32_t dim,
    int32_t n_rep,
    float threshold) {
    auto out = mlxcel::turbo::turbo4_delegated_cold_weighted_sum(
        attn_weights_cold.inner,
        v_packed_cold.inner,
        v_rescale_cold.inner,
        codebook.inner,
        dim,
        n_rep,
        threshold);
    return std::make_unique<MlxArray>(std::move(out));
}

std::unique_ptr<MlxArray> turbo4_delegated_bulk_dequant_rotated(
    const MlxArray& v_packed,
    const MlxArray& v_rescale,
    const MlxArray& codebook,
    int32_t dim) {
    auto out = mlxcel::turbo::turbo4_delegated_bulk_dequant_rotated(
        v_packed.inner,
        v_rescale.inner,
        codebook.inner,
        dim);
    return std::make_unique<MlxArray>(std::move(out));
}

// Steel-attention-envelope fused Turbo4Delegated SDPA bridge.
// Wraps the launcher in `src/lib/mlxcelverse/kernels/turbo4_delegated_sdpa.cpp` and
// repackages the std::vector<mlx::core::array> return into the `cxx`-friendly
// `Turbo4DelegatedSteelOutputs` struct (cxx does not directly model multiple
// return values, but it does model unique_ptr<struct>).
std::unique_ptr<Turbo4DelegatedSteelOutputs> turbo4_delegated_steel_sdpa(
    const MlxArray& scores,
    const MlxArray& cold_packed,
    const MlxArray& cold_rescale,
    const MlxArray& hot_v,
    const MlxArray& codebook,
    int32_t dim,
    int32_t n_rep,
    int32_t cold_offset,
    int32_t hot_offset,
    float threshold) {
    auto outs = mlxcel::turbo::turbo4_delegated_steel_sdpa(
        scores.inner,
        cold_packed.inner,
        cold_rescale.inner,
        hot_v.inner,
        codebook.inner,
        dim,
        n_rep,
        cold_offset,
        hot_offset,
        threshold);
    auto wrapper = std::make_unique<Turbo4DelegatedSteelOutputs>();
    wrapper->out_cold_pre = std::make_unique<MlxArray>(std::move(outs[0]));
    wrapper->out_hot      = std::make_unique<MlxArray>(std::move(outs[1]));
    return wrapper;
}

// Fused paged-attention decode kernel launcher (epic #116 Phase 6, #123).
std::unique_ptr<MlxArray> turbo_packed_attention(
    const MlxArray& q, const MlxArray& k, const MlxArray& kn,
    const MlxArray& vp, const MlxArray& vr, const MlxArray& hot,
    const MlxArray& cb, float scale, bool packed_k) {
    return std::make_unique<MlxArray>(mlxcel::turbo::turbo_packed_attention(
        q.inner, k.inner, kn.inner, vp.inner, vr.inner, hot.inner, cb.inner, scale, packed_k));
}

bool turbo_packed_attention_available() {
    return mlxcel::turbo::turbo_packed_attention_available();
}

// Implementation in `src/lib/mlxcelverse/kernels/paged_attention.cpp`; forwarded here
// so the new symbol shows up in the cxx-bridge ABI. Reads scattered KV blocks
// out of the global pool via the block table with no separate gather copy.
std::unique_ptr<MlxArray> paged_attention_decode(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool,
    const MlxArray& rows,
    const MlxArray& row_offsets,
    const MlxArray& logical_starts,
    const MlxArray& visible_lens,
    float scale,
    int32_t num_splits_override) {
    auto out = mlxcel::turbo::paged_attention_decode(
        q.inner,
        k_pool.inner,
        v_pool.inner,
        rows.inner,
        row_offsets.inner,
        logical_starts.inner,
        visible_lens.inner,
        scale,
        static_cast<int>(num_splits_override));
    return std::make_unique<MlxArray>(std::move(out));
}

int32_t paged_attention_num_splits_cap(int32_t dim) {
    return static_cast<int32_t>(
        mlxcel::turbo::paged_attention_num_splits_cap(static_cast<int>(dim)));
}

// Paged-attention decode v2 (issue #898). Implementation in
// `src/lib/mlxcelverse/kernels/paged_attention_v2.cpp` (partial kernel) and
// `paged_attention_v2_merge.cpp` (merge kernel); forwarded here so the symbols
// show up in the cxx-bridge ABI. Two outputs each, so both use out-params.
void paged_attention_decode_v2_partial(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool,
    const MlxArray& indices,
    const MlxArray& indptr,
    const MlxArray& last_page_len,
    const MlxArray& first_page_offset,
    const MlxArray& request_indices,
    const MlxArray& kv_tile_indices,
    const MlxArray& params,
    float scale,
    std::unique_ptr<MlxArray>& partial_v_out,
    std::unique_ptr<MlxArray>& lse_out) {
    auto outs = mlxcel::turbo::paged_attention_decode_v2_partial(
        q.inner,
        k_pool.inner,
        v_pool.inner,
        indices.inner,
        indptr.inner,
        last_page_len.inner,
        first_page_offset.inner,
        request_indices.inner,
        kv_tile_indices.inner,
        params.inner,
        scale);
    partial_v_out = std::make_unique<MlxArray>(std::move(outs[0]));
    lse_out = std::make_unique<MlxArray>(std::move(outs[1]));
}

void paged_attention_merge_states(
    const MlxArray& v_in,
    const MlxArray& lse_in,
    const MlxArray& o_indptr,
    std::unique_ptr<MlxArray>& v_out,
    std::unique_ptr<MlxArray>& lse_out) {
    auto outs = mlxcel::turbo::paged_attention_merge_states(
        v_in.inner, lse_in.inner, o_indptr.inner);
    v_out = std::make_unique<MlxArray>(std::move(outs[0]));
    lse_out = std::make_unique<MlxArray>(std::move(outs[1]));
}

bool paged_decode_split_eligible(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool) {
    return mlxcel::turbo::paged_decode_split_eligible(q.inner, k_pool.inner, v_pool.inner);
}

std::unique_ptr<MlxArray> paged_decode_split(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool,
    const MlxArray& indices,
    const MlxArray& indptr,
    const MlxArray& last_page_len,
    const MlxArray& first_page_offset,
    float scale) {
    return std::make_unique<MlxArray>(mlxcel::turbo::paged_decode_split(
        q.inner,
        k_pool.inner,
        v_pool.inner,
        indices.inner,
        indptr.inner,
        last_page_len.inner,
        first_page_offset.inner,
        scale));
}

bool paged_attention_kernels_available() {
    return mlxcel::turbo::paged_attention_decode_available() &&
        mlxcel::turbo::paged_attention_v2_partial_available() &&
        mlxcel::turbo::paged_attention_merge_states_available();
}

bool paged_attention_merge_available() {
    return mlxcel::turbo::paged_attention_merge_states_available();
}

bool paged_attention_decode_available() {
    return mlxcel::turbo::paged_attention_decode_available();
}

bool paged_attention_v2_available() {
    return mlxcel::turbo::paged_attention_v2_partial_available() &&
        mlxcel::turbo::paged_attention_merge_states_available();
}

int32_t paged_attention_v2_q_heads_per_cta(int32_t dim, int32_t n_rep) {
    return static_cast<int32_t>(mlxcel::turbo::paged_attention_v2_q_heads_per_cta(
        static_cast<int>(dim), static_cast<int>(n_rep)));
}

int32_t paged_attention_v2_num_warps(int32_t dim, int32_t q_heads_per_cta) {
    return static_cast<int32_t>(mlxcel::turbo::paged_attention_v2_num_warps(
        static_cast<int>(dim), static_cast<int>(q_heads_per_cta)));
}

// Fused residual-add + RMSNorm kernel launcher (issue #905). Implementation in
// `src/lib/mlxcelverse/kernels/fused_norm.cpp`; forwarded here so the symbol shows up
// in the cxx-bridge ABI. Two outputs because MLX arrays are immutable from the
// graph's perspective, so the in-place residual update has to be expressed as a
// value rather than a mutation.
void fused_add_rms_norm(
    const MlxArray& x,
    const MlxArray& residual,
    const MlxArray& weight,
    float eps,
    float weight_bias,
    std::unique_ptr<MlxArray>& normed_out,
    std::unique_ptr<MlxArray>& new_residual_out) {
    auto outs = mlxcel::turbo::fused_add_rms_norm(
        x.inner, residual.inner, weight.inner, eps, weight_bias);
    normed_out = std::make_unique<MlxArray>(std::move(outs[0]));
    new_residual_out = std::make_unique<MlxArray>(std::move(outs[1]));
}

bool fused_add_rms_norm_available() {
    return mlxcel::turbo::fused_add_rms_norm_available();
}

bool gemma_norm_add_norm(
    const MlxArray& h,
    const MlxArray& residual,
    const MlxArray& w1,
    float eps1,
    const MlxArray& w2,
    float eps2,
    std::unique_ptr<MlxArray>& new_residual_out,
    std::unique_ptr<MlxArray>& normed_out) {
    auto outs = mlxcel::turbo::gemma_norm_add_norm(
        h.inner, residual.inner, w1.inner, eps1, w2.inner, eps2);
    if (outs.size() != 2) {
        return false;
    }
    new_residual_out = std::make_unique<MlxArray>(std::move(outs[0]));
    normed_out = std::make_unique<MlxArray>(std::move(outs[1]));
    return true;
}

bool gemma_norm_add_scale(
    const MlxArray& h,
    const MlxArray& residual,
    const MlxArray& w,
    float eps,
    const MlxArray& scale,
    std::unique_ptr<MlxArray>& out) {
    auto outs = mlxcel::turbo::gemma_norm_add_scale(
        h.inner, residual.inner, w.inner, eps, scale.inner);
    if (outs.size() != 1) {
        return false;
    }
    out = std::make_unique<MlxArray>(std::move(outs[0]));
    return true;
}

bool gemma_norm_add_scale_norm(
    const MlxArray& h,
    const MlxArray& residual,
    const MlxArray& w,
    float eps,
    const MlxArray& scale,
    const MlxArray& w2,
    float eps2,
    std::unique_ptr<MlxArray>& out,
    std::unique_ptr<MlxArray>& normed_out) {
    auto outs = mlxcel::turbo::gemma_norm_add_scale_norm(
        h.inner, residual.inner, w.inner, eps, scale.inner, w2.inner, eps2);
    if (outs.size() != 2) {
        return false;
    }
    out = std::make_unique<MlxArray>(std::move(outs[0]));
    normed_out = std::make_unique<MlxArray>(std::move(outs[1]));
    return true;
}

bool gemma_norm_fused_available() {
    return mlxcel::turbo::gemma_norm_fused_available();
}

uint64_t rocm_qmm_caps() {
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    try {
        return mlx::core::rocm::qmm_tactic_caps();
    } catch (...) {
        return 0;
    }
#else
    return 0;
#endif
}

bool rocm_qmm_set(int32_t m, int32_t n, int32_t k, int32_t group, int32_t route) {
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    return mlx::core::rocm::qmm_tactic_set(m, n, k, group, route);
#else
    (void)m; (void)n; (void)k; (void)group; (void)route;
    return false;
#endif
}

bool kernel_tactic_set(int32_t op, int32_t geometry, int64_t rows, int32_t value) {
    return mlxcel::tactics::kernel_tactic_set(op, geometry, rows, value);
}

int32_t kernel_tactic_get(int32_t op, int32_t geometry, int64_t rows) {
    if (op < 0 || op >= static_cast<int>(mlxcel::tactics::Op::Count)) {
        return -1;
    }
    return mlxcel::tactics::kernel_tactic(
        static_cast<mlxcel::tactics::Op>(op), geometry, rows);
}

void kernel_tactic_clear() {
    mlxcel::tactics::kernel_tactic_clear();
}

int32_t paged_split_sm_count() {
    return mlxcel::turbo::paged_split_sm_count();
}


bool affine_qmv_tc_layouts(uint32_t n, uint32_t k, rust::Slice<int32_t> out) {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    if (out.size() < 4 || n == 0 || k == 0) {
        return false;
    }
    out[0] = ::mlx::core::affine_qmv_tc_rule(n, k);
    out[1] = ::mlx::core::affine_qmv_tc_config(n, k);
    out[2] = ::mlx::core::affine_qmv_tc_geometry(n, k);
    out[3] = ::mlx::core::affine_qmv_tc_max_rows();
    return true;
#else
    (void)n;
    (void)k;
    (void)out;
    return false;
#endif
}

bool paged_ring_plan(int32_t n_rep, int32_t hq, int32_t d, int32_t b, rust::Slice<int32_t> out) {
    if (out.size() < 5 || n_rep < 1 || hq < 1 || b < 1) {
        return false;
    }
    int plan[5];
    mlxcel::turbo::paged_ring_plan(n_rep, hq, d, b, plan);
    for (int i = 0; i < 5; ++i) {
        out[i] = plan[i];
    }
    return true;
}

bool head_norm_rope_available() {
    return mlxcel::turbo::head_norm_rope_available();
}

bool head_norm_rope_batched(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& q_w,
    const MlxArray& k_w,
    float eps,
    float eps_v,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float base,
    float scale,
    const MlxArray& offsets,
    const MlxArray& freqs,
    bool use_freqs,
    bool v_norm,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out) {
    auto outs = mlxcel::turbo::head_norm_rope_batched(
        q.inner, k.inner, v.inner, q_w.inner, k_w.inner, eps, eps_v, n_heads,
        n_kv_heads, head_dim, rope_dims, base, scale, offsets.inner, freqs.inner,
        use_freqs, v_norm);
    if (outs.size() != 3) {
        return false;
    }
    q_out = std::make_unique<MlxArray>(std::move(outs[0]));
    k_out = std::make_unique<MlxArray>(std::move(outs[1]));
    v_out = std::make_unique<MlxArray>(std::move(outs[2]));
    return true;
}

bool head_norm_rope_padded(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& q_w,
    const MlxArray& k_w,
    float eps,
    float eps_v,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float base,
    float scale,
    const MlxArray& offsets,
    const MlxArray& freqs,
    bool use_freqs,
    bool v_norm,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out,
    std::unique_ptr<MlxArray>& q_buf,
    std::unique_ptr<MlxArray>& k_buf,
    std::unique_ptr<MlxArray>& v_buf) {
    auto outs = mlxcel::turbo::head_norm_rope_batched(
        q.inner, k.inner, v.inner, q_w.inner, k_w.inner, eps, eps_v, n_heads,
        n_kv_heads, head_dim, rope_dims, base, scale, offsets.inner, freqs.inner,
        use_freqs, v_norm, /* padded */ true);
    if (outs.size() != 6) {
        return false;
    }
    q_out = std::make_unique<MlxArray>(std::move(outs[0]));
    k_out = std::make_unique<MlxArray>(std::move(outs[1]));
    v_out = std::make_unique<MlxArray>(std::move(outs[2]));
    q_buf = std::make_unique<MlxArray>(std::move(outs[3]));
    k_buf = std::make_unique<MlxArray>(std::move(outs[4]));
    v_buf = std::make_unique<MlxArray>(std::move(outs[5]));
    return true;
}

// Fused q/k RoPE + KV-append-layout kernel launcher (issue #905).
// Implementation in `src/lib/mlxcelverse/kernels/fused_rope_append.cpp`.
void fused_rope_qk_append(
    const MlxArray& qkv,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    bool traditional,
    int32_t positions_base,
    int32_t dest_layout,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out) {
    auto outs = mlxcel::turbo::fused_rope_qk_append(
        qkv.inner,
        static_cast<int>(num_heads),
        static_cast<int>(num_kv_heads),
        static_cast<int>(head_dim),
        static_cast<int>(rope_dims),
        rope_base,
        rope_scale,
        traditional,
        static_cast<int>(positions_base),
        static_cast<int>(dest_layout));
    q_out = std::make_unique<MlxArray>(std::move(outs[0]));
    k_out = std::make_unique<MlxArray>(std::move(outs[1]));
    v_out = std::make_unique<MlxArray>(std::move(outs[2]));
}

bool fused_rope_qk_append_available() {
    return mlxcel::turbo::fused_rope_qk_append_available();
}

std::unique_ptr<MlxArray> array_handle_clone(const MlxArray& a) {
    return std::make_unique<MlxArray>(a.inner);
}

bool array_same_handle(const MlxArray& a, const MlxArray& b) {
    return a.inner.id() == b.inner.id();
}

// `mlx::core::array` keeps its node in a private `std::shared_ptr<ArrayDesc>`
// and exposes no weak reference. The weight materialization scope (#1564)
// needs one: it must see which checkpoint tensors the model kept (directly, or
// as the input of a lazy repack) without itself keeping any tensor alive,
// because a loader that evaluates a repack and drops its sources during the
// load (`fp8_block.rs`, `kimi_k3_sanitize.rs`) relies on those sources' buffers
// being freed right away. A strong handle in the scope would hold every such
// buffer until the end of the load and double that loader's peak. The member is
// reached through a pointer to it: explicit instantiation is exempt from access
// checking, which makes naming the private member here well-formed C++, and
// the MLX headers are not modified. A rename or a type change of the member
// breaks this translation unit at compile time rather than at run time.
namespace mlxcel_array_desc {
auto& desc_of(mlx::core::array& a);
template <auto Member>
struct Access {
    friend auto& desc_of(mlx::core::array& a) { return a.*Member; }
};
template struct Access<&mlx::core::array::array_desc_>;

using DescPtr = std::remove_reference_t<
    decltype(desc_of(std::declval<mlx::core::array&>()))>;
} // namespace mlxcel_array_desc

std::unique_ptr<MlxWeakArray> array_weak_ref(const MlxArray& a) {
    // Read-only: the node's shared pointer is copied into a weak pointer.
    auto& desc = mlxcel_array_desc::desc_of(const_cast<mlx::core::array&>(a.inner));
    return std::make_unique<MlxWeakArray>(MlxWeakArray{std::weak_ptr<void>(desc)});
}

std::unique_ptr<MlxArray> array_weak_upgrade(const MlxWeakArray& w) {
    auto locked = w.desc.lock();
    if (!locked) {
        return nullptr;
    }
    // A handle to the live node: copy a placeholder (no allocation) and point
    // its descriptor at the node. The placeholder is a scalar with no siblings,
    // so dropping its reference needs none of `array::release`'s cycle
    // breaking. Leaked so no array outlives MLX's allocator at exit.
    static auto* placeholder = new mlx::core::array(0.0f);
    mlx::core::array out = *placeholder;
    mlxcel_array_desc::desc_of(out) =
        std::static_pointer_cast<mlxcel_array_desc::DescPtr::element_type>(
            std::move(locked));
    return std::make_unique<MlxArray>(std::move(out));
}

void set_ptx_cache_trusted_group(int64_t gid) {
#if defined(MLXCEL_BRIDGE_CUDA_BACKEND) && !defined(_WIN32)
    mlx::core::cu::set_ptx_cache_trusted_group(gid);
#else
    (void)gid;
#endif
}

void set_hsaco_cache_trusted_group(int64_t gid) {
#if defined(MLXCEL_BRIDGE_ROCM_BACKEND) && !defined(_WIN32)
    mlx::core::rocm::set_hsaco_cache_trusted_group(gid);
#else
    (void)gid;
#endif
}

bool weight_load_transfer_stats(rust::Slice<uint64_t> out) {
#if defined(MLXCEL_BRIDGE_CUDA_BACKEND) || defined(MLXCEL_BRIDGE_ROCM_BACKEND)
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    const auto s = mlx::core::cu::load_transfer_stats();
#else
    const auto s = mlx::core::rocm::load_transfer_stats();
#endif
    const uint64_t fields[] = {
        s.tensors,
        s.bytes,
        s.pinned_tensors,
        s.pageable_tensors,
        s.memcpy_calls,
        s.read_ns,
        s.wait_ns,
        s.total_ns,
    };
    const size_t n = std::min(out.size(), sizeof(fields) / sizeof(fields[0]));
    for (size_t i = 0; i < n; ++i) {
        out[i] = fields[i];
    }
    return true;
#else
    (void)out;
    return false;
#endif
}

// CUDA graph commits (lablup/mlxcel#3387): `out` receives the graphs launched
// by this process so far, then the op budget and the byte budget
// `CommandEncoder::needs_commit` applies on the default GPU device. The
// counter lives in the `device.cpp` overlay.
bool cuda_graph_commit_stats(rust::Slice<uint64_t> out) {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    if (!mlx::core::cu::is_available()) {
        return false;
    }
    int max_ops = 0;
    int max_mb = 0;
    mlx::core::cu::default_graph_limits(&max_ops, &max_mb);
    const uint64_t fields[] = {
        mlx::core::cu::graph_launch_count(),
        static_cast<uint64_t>(std::max(max_ops, 0)),
        static_cast<uint64_t>(std::max(max_mb, 0)),
    };
    const size_t n = std::min(out.size(), sizeof(fields) / sizeof(fields[0]));
    for (size_t i = 0; i < n; ++i) {
        out[i] = fields[i];
    }
    return true;
#else
    (void)out;
    return false;
#endif
}

// Unified (host-visible) buffer counters of the CUDA allocator overlay
// (lablup/mlxcel#3667): requests, moves to unified memory, driver allocations,
// and cached unified buffers dropped instead of serving a GPU output.
bool cuda_unified_alloc_stats(rust::Slice<uint64_t> out) {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    if (!mlx::core::cu::is_available()) {
        return false;
    }
    uint64_t fields[4] = {0, 0, 0, 0};
    mlx::core::cu::mlxcel_unified_alloc_stats(fields);
    const size_t n = std::min(out.size(), sizeof(fields) / sizeof(fields[0]));
    for (size_t i = 0; i < n; ++i) {
        out[i] = fields[i];
    }
    return true;
#else
    (void)out;
    return false;
#endif
}

// The encoder's own byte-budget arithmetic for a partly read input, so a test
// can hold it to its boundaries without a GPU launch (lablup/mlxcel#3387).
uint64_t cuda_graph_counted_input_elements(
    uint64_t data_size, uint64_t rows_read, uint64_t rows) {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    return mlx::core::cu::counted_input_elements(data_size, rows_read, rows);
#else
    (void)rows_read;
    (void)rows;
    return data_size;
#endif
}

// In-place KV row write (#1959). Implementation in
// `src/lib/mlxcelverse/kernels/kv_inplace_write.cpp`.
std::unique_ptr<MlxArray> inplace_slice_write(
    const MlxArray& dst,
    const MlxArray& rows,
    rust::Slice<const int32_t> start) {
    std::vector<int> s(start.begin(), start.end());
    return std::make_unique<MlxArray>(
        mlxcel::turbo::inplace_slice_write(dst.inner, rows.inner, s));
}

// In-place indexed KV row write for a batched decode step (#3665).
// Implementation in `src/lib/mlxcelverse/kernels/kv_inplace_scatter.cpp`.
bool inplace_scatter_rows_available() {
    return mlxcel::turbo::inplace_scatter_rows_available();
}

std::unique_ptr<MlxArray> inplace_scatter_rows(
    const MlxArray& dst,
    const MlxArray& src,
    const MlxArray& pairs) {
    return std::make_unique<MlxArray>(
        mlxcel::turbo::inplace_scatter_rows(dst.inner, src.inner, pairs.inner));
}

std::unique_ptr<MlxArray> scatter_rows(
    const MlxArray& dst,
    const MlxArray& src,
    const MlxArray& pairs) {
    return std::make_unique<MlxArray>(
        mlxcel::turbo::scatter_rows(dst.inner, src.inner, pairs.inner));
}

void inplace_scatter_rows_pair(
    const MlxArray& dst_k,
    const MlxArray& dst_v,
    const MlxArray& k_rows,
    const MlxArray& v_rows,
    const MlxArray& pairs,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out) {
    auto fused = mlxcel::turbo::kv_norm_rope_scatter(
        dst_k.inner, dst_v.inner, k_rows.inner, v_rows.inner, pairs.inner);
    if (fused.size() == 2) {
        k_out = std::make_unique<MlxArray>(std::move(fused[0]));
        v_out = std::make_unique<MlxArray>(std::move(fused[1]));
        return;
    }
    k_out = std::make_unique<MlxArray>(
        mlxcel::turbo::inplace_scatter_rows(dst_k.inner, k_rows.inner, pairs.inner));
    v_out = std::make_unique<MlxArray>(
        mlxcel::turbo::inplace_scatter_rows(dst_v.inner, v_rows.inner, pairs.inner));
}

// Persistent decode step inputs (#3667).
// Implementation in `src/lib/mlxcelverse/kernels/step_inputs.cpp`.
bool step_inputs_available() {
    return mlxcel::step_inputs::available();
}

std::unique_ptr<MlxStepInputs> step_inputs_create(size_t capacity_bytes) {
    return std::make_unique<MlxStepInputs>(
        mlxcel::step_inputs::create(capacity_bytes));
}

void step_inputs_begin_step(const MlxStepInputs& s) {
    mlxcel::step_inputs::begin_step(*s.state);
}

namespace {
std::unique_ptr<MlxArray> step_inputs_stage(
    const MlxStepInputs& s,
    const void* data,
    size_t bytes,
    size_t reserve_bytes,
    bool tail,
    mlx::core::Dtype dtype,
    rust::Slice<const int32_t> shape) {
    mlx::core::Shape sh(shape.begin(), shape.end());
    auto out = mlxcel::step_inputs::stage(
        s.state, data, bytes, reserve_bytes, tail, dtype, sh);
    if (!out) {
        return nullptr;
    }
    return std::make_unique<MlxArray>(std::move(*out));
}
} // namespace

std::unique_ptr<MlxArray> step_inputs_stage_i32(
    const MlxStepInputs& s,
    rust::Slice<const int32_t> values,
    rust::Slice<const int32_t> shape,
    bool tail,
    size_t reserve_elems) {
    return step_inputs_stage(
        s,
        values.data(),
        values.size() * sizeof(int32_t),
        reserve_elems * sizeof(int32_t),
        tail,
        mlx::core::int32,
        shape);
}

std::unique_ptr<MlxArray> step_inputs_stage_i32_from_device(
    const MlxStepInputs& s,
    const MlxArray& src,
    rust::Slice<const int32_t> shape) {
    mlx::core::Shape sh(shape.begin(), shape.end());
    auto out = mlxcel::step_inputs::stage_from_device(
        s.state, src.inner, mlx::core::int32, sh);
    if (!out) {
        return nullptr;
    }
    return std::make_unique<MlxArray>(std::move(*out));
}

std::unique_ptr<MlxArray> step_inputs_stage_f32(
    const MlxStepInputs& s,
    rust::Slice<const float> values,
    rust::Slice<const int32_t> shape) {
    return step_inputs_stage(
        s,
        values.data(),
        values.size() * sizeof(float),
        0,
        false,
        mlx::core::float32,
        shape);
}

void step_inputs_stats(const MlxStepInputs& s, rust::Slice<uint64_t> out) {
    const auto st = mlxcel::step_inputs::stats(*s.state);
    const uint64_t fields[] = {
        st.steps,
        st.uploads,
        st.upload_copies,
        st.upload_bytes,
        st.staged_arrays,
        st.rejected,
        st.slot_waits,
        st.unevaluated,
    };
    const size_t n = std::min(out.size(), sizeof(fields) / sizeof(fields[0]));
    for (size_t i = 0; i < n; ++i) {
        out[i] = fields[i];
    }
}

size_t step_inputs_device_address(const MlxStepInputs& s) {
    return static_cast<size_t>(mlxcel::step_inputs::device_address(*s.state));
}

size_t step_inputs_capacity(const MlxStepInputs& s) {
    return mlxcel::step_inputs::capacity(*s.state);
}

void step_inputs_flush(const MlxStepInputs& s) {
    mlxcel::step_inputs::flush(*s.state);
}

void step_inputs_mark_consumed(const MlxStepInputs& s) {
    mlxcel::step_inputs::mark_consumed(*s.state);
}

uint64_t step_inputs_layout_hash(const MlxStepInputs& s) {
    return mlxcel::step_inputs::layout_hash(*s.state);
}

void step_inputs_pin_layout(const MlxStepInputs& s) {
    mlxcel::step_inputs::pin_layout(*s.state);
}

// Whole-step CUDA graph capture and replay (#3668).
// Implementation in `src/lib/mlxcelverse/kernels/step_graph.cpp`.
bool step_graph_available() {
    return mlxcel::step_graph::available();
}

std::unique_ptr<MlxStepWalk> step_graph_walk(const MlxArray& output) {
    return std::make_unique<MlxStepWalk>(
        std::make_shared<mlxcel::step_graph::Walk>(
            mlxcel::step_graph::walk({output.inner})));
}

rust::String step_graph_describe(const MlxArray& output) {
    return rust::String(mlxcel::step_graph::describe({output.inner}));
}

uint64_t step_graph_walk_signature(const MlxStepWalk& walk) {
    return walk.walk->signature;
}

size_t step_graph_walk_arrays(const MlxStepWalk& walk) {
    return walk.walk->nodes.size();
}

void step_graph_walk_set_signature(const MlxStepWalk& walk, uint64_t signature) {
    walk.walk->signature = signature;
}

std::unique_ptr<MlxStepGraph> step_graph_capture(
    const MlxArray& output,
    const MlxStepWalk& walk) {
    // The graph takes the walk's arrays: they are the captured step's nodes.
    return std::make_unique<MlxStepGraph>(mlxcel::step_graph::capture(
        {output.inner}, std::move(*walk.walk)));
}

rust::String step_graph_mismatch(
    const MlxStepGraph& graph,
    const MlxStepWalk& walk) {
    return rust::String(mlxcel::step_graph::mismatch(*graph.graph, *walk.walk));
}

void step_graph_launch(const MlxStepGraph& graph) {
    mlxcel::step_graph::launch(*graph.graph);
}

void step_graph_read(const MlxStepGraph& graph, rust::Slice<uint8_t> out) {
    mlxcel::step_graph::read_output(*graph.graph, 0, out.data(), out.size());
}

std::unique_ptr<MlxStepGraphRead> step_graph_launch_async(
    const MlxStepGraph& graph, bool fail_record_for_test) {
    auto pending = std::make_unique<MlxStepGraphRead>(graph.graph, 0, 0);
    const auto read = mlxcel::step_graph::launch_async(*graph.graph, fail_record_for_test);
    pending->slot = read.slot;
    pending->seq = read.seq;
    return pending;
}

void step_graph_read_wait(
    const MlxStepGraphRead& read, size_t bytes, rust::Slice<int32_t> out) {
    mlxcel::step_graph::wait_read(
        *read.graph,
        mlxcel::step_graph::AsyncRead{read.slot, read.seq},
        out.data(),
        bytes,
        out.size() * sizeof(int32_t));
}

void step_graph_adopt(const MlxStepGraph& graph, const MlxStepWalk& walk) {
    mlxcel::step_graph::adopt(*graph.graph, *walk.walk);
}

size_t step_graph_array_address(const MlxArray& array) {
    return static_cast<size_t>(mlxcel::step_graph::array_address(array.inner));
}

void step_graph_info(const MlxStepGraph& graph, rust::Slice<uint64_t> out) {
    const auto i = mlxcel::step_graph::info(*graph.graph);
    const uint64_t fields[] = {
        i.signature,
        i.nodes,
        i.arrays,
        i.held_bytes,
        i.outputs == 0
            ? 0
            : mlxcel::step_graph::output_address(*graph.graph, 0),
        i.outputs == 0 ? 0 : mlxcel::step_graph::output_bytes(*graph.graph, 0),
    };
    const size_t n = std::min(out.size(), sizeof(fields) / sizeof(fields[0]));
    for (size_t k = 0; k < n; ++k) {
        out[k] = fields[k];
    }
}

std::unique_ptr<MlxLoadedWeights> mlx_load_safetensors(rust::Str path) {
    std::string path_str(path.data(), path.size());
    auto [weights_map, metadata] = mlx::core::load_safetensors(path_str);

    auto result = std::make_unique<MlxLoadedWeights>();
    result->names.reserve(weights_map.size());
    result->arrays.reserve(weights_map.size());

    for (auto& [name, arr] : weights_map) {
        result->names.push_back(std::move(name));
        result->arrays.push_back(std::make_unique<MlxArray>(std::move(arr)));
    }

    return result;
}

size_t loaded_weights_len(const MlxLoadedWeights& w) {
    return w.names.size();
}

rust::String loaded_weights_name(const MlxLoadedWeights& w, size_t index) {
    return rust::String(w.names.at(index));
}

std::unique_ptr<MlxArray> loaded_weights_take(MlxLoadedWeights& w, size_t index) {
    return std::move(w.arrays.at(index));
}

// steel SDPA output takers. The cxx bridge does not directly
// model destructuring a struct returned over the FFI boundary; we expose two
// simple `move-out` accessors that the Rust caller invokes once each. After
// both calls the struct's `unique_ptr` slots are empty (a second call would
// return a null `unique_ptr`, which is harmless because the Rust side drops
// the struct after the second take).
std::unique_ptr<MlxArray> steel_outputs_take_cold(Turbo4DelegatedSteelOutputs& o) {
    return std::move(o.out_cold_pre);
}

std::unique_ptr<MlxArray> steel_outputs_take_hot(Turbo4DelegatedSteelOutputs& o) {
    return std::move(o.out_hot);
}

}  // namespace mlx_cxx
