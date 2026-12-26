// Copyright © 2025-2026 Apple Inc.
//
// Patched by mlxcel. The cuDNN execution plan is cached by an LRU keyed on the
// exact q/k/v/mask shapes and strides (build_sdpa_cache_key), and a speculative
// verify round appends new keys every round, so every round of every attention
// layer class missed the cache and rebuilt a plan on the host (about 22 ms per
// build on GB10, 67 to 76 ms per round on the Laguna DFlash pairing, the whole
// fixed floor of that round), and the LRU's lifetime miss counter then aborted
// the process after 2 * MLX_CUDA_SDPA_CACHE_SIZE misses (lablup/mlxcel#1799).
//
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/scaled_dot_product_attention.cpp
//
// Four mlxcel changes sit on top of upstream:
//
// 1. #1820, the general fix: a small multi-row call carrying an array mask over
//    a fixed-size KV cache is canonicalized the way upstream already
//    canonicalizes calls over a cache slice. k/v are unsliced to the whole cache
//    buffer of extent T_kv, the mask is widened to the
//    same T_kv columns with the new columns blocked, and the true lengths reach
//    cuDNN through set_padding_mask / set_seq_len_{q,kv}. One plan then serves
//    every round inside a 256-position bucket.
//    MLXCEL_SDPA_PLAN_BUCKET_MAX_QUERIES=0 disables it without a rebuild, and
//    MLXCEL_SDPA_PLAN_DEBUG=1 traces the key fields and plan builds per call.
//
// 2. #1799, the contained fix, now scoped to what bucketing cannot canonicalize
//    (a causal-mode block with no array mask): at most
//    MLXCEL_SDPA_FALLBACK_MAX_QUERIES query rows over a longer key sequence
//    bypasses cuDNN and takes MLX's own ops fallback, which has no per-shape
//    build cost. MLXCEL_SDPA_FALLBACK_MAX_QUERIES=0 restores upstream dispatch.
//
// 3. #2128, opt-in determinism: MLXCEL_SDPA_DETERMINISTIC=1 keeps the one-row
//    decode step off cuDNN and bars stream-K engines on the other forward
//    graphs (see sdpa_deterministic()). #3928 added two measurement aids that
//    only act with the switch on: MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1
//    keeps decode on cuDNN with stream-K barred, and MLXCEL_SDPA_PLAN_SKIP=N
//    walks the stream-K-off candidates.
//
// Neither 1 nor 2 touches the one-row decode step: below 256 cache positions it
// takes the vector kernel, and from 256 positions, k and v being slices of a
// larger cache buffer, upstream's own canonicalization sends it to cuDNN
// (use_cudnn_for_decoding) unless 3 is on. Since ml-explore/mlx#5061 upstream
// applies the same canonicalization to multi-row calls without an array mask
// (use_padded_kv); a prefill whose keys are only its own rows takes mlxcel's
// length bucketing (sdpa_prefill_bucket) first.
//
// 4. #3824: allow the measured GB10 bf16 multi-row prefill shapes at head
//    widths 256 and 512. Unfused wide prefill uses f32 scores in fast.cpp.

#include "mlx/backend/cuda/cudnn_utils.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/lru_cache.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/slicing.h"
#include "mlx/fast_primitives.h"

#include <nvtx3/nvtx3.hpp>

#include <limits>
#include <mutex>

namespace mlx::core {

namespace {

array prepare_sdpa_input(const array& x, Stream s) {
  // SDPA kernel's requirements on inputs:
  // 1. last dim's stride be 1;
  // 2. pointer be aligned.
  if (x.strides(-1) != 1 || get_alignment(x) < 16) {
    array x_copy = contiguous_copy_gpu(x, s);
    auto& encoder = cu::get_command_encoder(s);
    encoder.add_temporary(x_copy);
    return x_copy;
  }
  return x;
}

array prepare_sdpa_sinks(const array& sinks, Stream s) {
  // cuDNN requires a packed float32 sink for each head.
  bool packed = sinks.flags().row_contiguous;
  if (packed && sinks.dtype() == float32) {
    return sinks;
  }
  array sinks_f32(sinks.shape(), float32, nullptr, {});
  copy_gpu(sinks, sinks_f32, packed ? CopyType::Vector : CopyType::General, s);
  auto& encoder = cu::get_command_encoder(s);
  encoder.add_temporary(sinks_f32);
  return sinks_f32;
}

void malloc_with_same_layout(
    cu::CommandEncoder& encoder,
    array& o,
    const array& q) {
  if (q.flags().row_contiguous) {
    o.set_data(cu::malloc_async(o.nbytes(), encoder));
    return;
  }
  // Keep the embedding axis contiguous, even when q has broadcast strides.
  Shape fill_order(q.ndim() - 1);
  std::iota(fill_order.begin(), fill_order.end(), 0);
  std::stable_sort(
      fill_order.begin(), fill_order.end(), [&q](int idx1, int idx2) {
        auto s1 = q.strides(idx1) > 0 ? q.strides(idx1) : 1;
        auto s2 = q.strides(idx2) > 0 ? q.strides(idx2) : 1;
        return s1 < s2;
      });
  // Generate o_strides with fill_order
  Strides o_strides(q.ndim(), 1);
  int64_t stride = o.shape(-1);
  for (int i : fill_order) {
    o_strides[i] = stride;
    stride *= o.shape(i);
  }
  // o is a transposed contiguous array
  o.set_data(
      cu::malloc_async(o.nbytes(), encoder),
      o.size(),
      o_strides,
      {true, false, false});
}

// The cuDNN SDPA is faster than the vector kernel but for a short sequence the
// overhead would kill the advantage. Both MLX's decode canonicalization and
// mlxcel's own KV cache (src/lib/mlxcel-core/src/cache.rs) step by this.
constexpr int kv_cache_step = 256; // number is from mlx-lm

// Allocated sequence extent of the buffer |kv| is a prefix slice of.
inline int64_t kv_buffer_extent(const array& kv) {
  return kv.strides(1) / kv.strides(2);
}

// Allocated extent when |kv| is a leading slice of one contiguous
// [B, H, T_kv, D] buffer, else 0. mlxcel's bucketing paths use this instead of
// upstream's `kv_cache_capacity` below because they also take a full buffer
// (T_kv equal to the slice length), which unslices to itself for free.
inline int64_t kv_cache_slice_extent(const array& kv) {
  if (kv.ndim() != 4 || kv.shape(2) <= 0 || kv.strides(3) != 1 ||
      kv.strides(2) != kv.shape(3)) {
    return 0;
  }
  // The slice has to start at the allocation's base. The element-count
  // identity below proves the widened view is the same SIZE as the
  // allocation, not that it BEGINS at it: a mid-buffer window
  // `cache[..., a:b, :]` leaves every stride untouched and passes it, and
  // `unslice_kv` would then subtract a non-zero offset from the base pointer
  // and address memory before the allocation. The chunked cache's decode
  // window (`ChunkedKVCache`, Llama 4's chunk-local layers) is such a slice,
  // so the check is load-bearing (Llama 4 Scout decoded garbage after a prompt
  // past 8192 tokens without it, #3133). Upstream's `kv_cache_capacity` has
  // carried the same check since ml-explore/mlx#5061.
  if (kv.offset() != 0) {
    return 0;
  }
  int64_t T_kv = kv_buffer_extent(kv);
  if (T_kv < kv.shape(2)) {
    return 0;
  }
  if (kv.size() / kv.shape(2) * T_kv != kv.buffer_size() / kv.itemsize()) {
    return 0;
  }
  return T_kv;
}

// mlxcel (#2128): MLXCEL_SDPA_DETERMINISTIC=1 makes the one-row decode SDPA
// bitwise reproducible, at some decode cost. By default that call goes to
// cuDNN from 256 KV positions, and on GB10 (cuDNN 9.27) the heuristics' first
// engine for the head_dim 128 graph, `..._k38=1_...` (knob 38 is
// CUDNN_KNOB_TYPE_STREAM_K), rounds differently in about 1 call in 100.
// A contributor's analysis on #2128 locates the order dependence in an
// unordered cross-warp reduction of the softmax denominator. The candidate
// with stream-K off was bit-identical over 4000 calls of the same shape, but it
// also differs in its tile and kernel-config knobs, so knob 38 is the measured
// correlate rather than an isolated cause. cuDNN does not tag the engine
// NONDETERMINISTIC. Qwen3 temp-0 output changed from run to
// run as a result. Off by default because that engine is also the fast path at
// long context: barring stream-K on cuDNN cost 0.67x to 0.94x decode at 3K to
// 16K keys, while `sdpa_vector`, whose KV split reduces in a fixed order, cost
// 0.87x to 1.01x. So with the switch on, decode takes `sdpa_vector`, and every
// other forward cuDNN SDPA graph bars stream-K engines where a stream-K-off
// one builds (a precaution: those graphs were not separately measured).
//
// #3928 re-measured this on the decode loop with a null arm after
// `sdpa_vector` gained a grouped-query first pass: the switch is inside the
// null arm's range in 10 of 12 cells, 1.8 percent behind in one (Qwen3-4B at
// 3K keys) and ahead in one. It stays off by default; the record and the
// reasons are in
// docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md.
inline bool sdpa_deterministic() {
  static bool on = config::get("MLXCEL_SDPA_DETERMINISTIC", 0) != 0;
  return on;
}

// mlxcel (#3928), measurement arm: with the switch on,
// MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1 keeps the one-row decode on cuDNN
// and bars stream-K there too, instead of moving it to `sdpa_vector`. It is
// the "cuDNN, stream-K barred" column of the throughput tables. It was slower
// than the vector route end to end at every measured cell and at op level at
// 15.6K keys (head_dim 128 has one stream-K-off candidate, head_dim 64 has
// three, and none came near the stream-K engine there). The exception is op
// level at 2.8K keys on the 32/4/128 shape, where one stream-K-off engine beat
// the vector route (100 vs 148 us); that was not followed up end to end.
inline bool sdpa_deterministic_keeps_cudnn_decode() {
  static bool on =
      config::get("MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE", 0) != 0;
  return on;
}

// mlxcel (#3928), diagnostic: with the switch on, additionally bar the first N
// stream-K-off candidates in the heuristics' order, to time and hash the ones
// behind the first. MLXCEL_SDPA_PLAN_DEBUG=1 prints the candidate tags and the
// tag each graph was built with.
inline int sdpa_plan_skip() {
  static int skip = config::get("MLXCEL_SDPA_PLAN_SKIP", 0);
  return skip;
}

// If |kv| is kv_cache[..., :offset, :] of a contiguous kv cache, return the
// capacity of the cache, otherwise 0.
int64_t kv_cache_capacity(const array& kv) {
  if (kv.offset() != 0 || kv.shape(2) == 0 || kv.strides(2) == 0 ||
      kv.strides(2) != kv.shape(3)) {
    return 0;
  }
  int64_t T_kv = kv.strides(1) / kv.strides(2);
  // A whole array is not a slice: its length cannot change between calls, so
  // a graph for its exact shape is as reusable and needs no padding.
  if (T_kv <= kv.shape(2) || kv.strides(1) != T_kv * kv.strides(2) ||
      (kv.shape(0) > 1 && kv.strides(0) != kv.shape(1) * kv.strides(1))) {
    return 0;
  }
  // The allocator rounds buffers up, so only require the cache to fit. The
  // capacity is not always a multiple of the cache step: mlx-lm grows the
  // cache by concatenating steps to keys[..., :offset, :].
  if (kv.size() / kv.shape(2) * T_kv > kv.buffer_size() / kv.itemsize()) {
    return 0;
  }
  return T_kv;
}

// Whether to run attention over the whole kv cache with a padding mask, so the
// cuDNN graph is built for the cache capacity and reused as the cache grows,
// instead of being rebuilt for every new sequence length.
bool use_padded_kv(const array& k, const array& v, bool has_arr_mask) {
  // cuDNN does not support the bottom right causal mask with a bias, and the
  // mask would need padding too.
  if (has_arr_mask) {
    return false;
  }
  // Before cuDNN 9.0 the padding mask needs sequence lengths that are
  // multiples of 64.
  if (cudnnGetVersion() < 90000) {
    return false;
  }
  int64_t T_kv = kv_cache_capacity(k);
  return T_kv > 0 && T_kv == kv_cache_capacity(v);
}

bool use_cudnn_for_decoding(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask) {
  if (q.shape(2) != 1) {
    return false;
  }
  if (sdpa_deterministic() && !sdpa_deterministic_keeps_cudnn_decode()) {
    return false;
  }
  // The cuDNN SDPA is faster than vector kernel but for small sequence the
  // overhead would kill the advantage.
  if (k.shape(2) < kv_cache_step) {
    return false;
  }
  // When called during graph building the strides is not available, and we
  // rely on |supports_sdpa_vector| to decide whether to use fast sdpa since
  // we can fallback to |sdpa_vector|.
  if ((k.status() != array::evaluated) || (v.status() != array::evaluated)) {
    return false;
  }
  return use_padded_kv(k, v, has_arr_mask);
}

// Get original kv from slices, i.e. undo keys[..., :offset, :]. The slice
// must start at the beginning of the buffer, see |kv_cache_capacity|.
array unslice_kv(const array& kv) {
  Shape shape = kv.shape();
  shape[2] = /* T_kv */ kv.strides(1) / kv.strides(2);
  array copy(shape, kv.dtype(), nullptr, {});
  copy.copy_shared_buffer(
      kv,
      make_contiguous_strides(shape),
      {true, true, false},
      /* data_size */ kv.size() / kv.shape(2) * shape[2]);
  return copy;
}

// Get the last n keys or values, i.e. kv[..., -n:, :]
array slice_last_kv(const array& kv, int n, Stream s) {
  Shape start(kv.ndim(), 0);
  start[2] = kv.shape(2) - n;
  Shape shape = kv.shape();
  shape[2] = n;
  array out(std::move(shape), kv.dtype(), nullptr, {});
  slice_gpu(kv, out, start, Shape(kv.ndim(), 1), s);
  return out;
}

constexpr int QKV_NDIM = 4;

// ---------------------------------------------------------------------------
// mlxcel: plan-cache key bucketing for small masked multi-row calls (#1820).
//
// A speculative verify round appends a new block of keys every round, so the
// exact k/v sequence length and the additive mask's column count are new every
// round and the plan cache below (keyed on both) never hits. MLX already solves
// this for the one-row decode step: it unslices k/v to the whole fixed-size KV
// cache buffer, whose extent T_kv is a multiple of 256, and tells cuDNN the
// true lengths through set_padding_mask / set_seq_len_{q,kv}. This extends the
// same canonicalization to a small multi-row call carrying an array mask, which
// is the shape the verify round uses, by additionally padding the mask out to
// T_kv with blocked (-inf) columns so its shape and strides stop moving too.
// The bucket is T_kv itself, so no buffer is reallocated and no key position
// outside the already-allocated cache is ever addressed.
// ---------------------------------------------------------------------------

// Upper bound on the query rows eligible for bucketing; 0 disables it.
// Default 0, meaning bucketing is OFF unless a caller opts in. #1820 built and
// validated this path (12 plan builds per generation instead of 82, token ids
// byte-identical to exact-shape cuDNN) and then measured it BEHIND #1799's ops
// fallback at three of five block widths with disjoint ranges, so the shipped
// dispatch is #1799's alone. The code stays because the mechanism is sound and
// the crossover above 2634 keys is plausible and unmeasured: the fallback
// materializes a [B, heads, q_len, k_len] score matrix that grows with the key
// length while this path's cost is flat, so a long-context re-measurement on a
// freshly booted host should be a flag flip rather than a reimplementation.
// See docs/benchmark_results/sdpa-plan-cache-bucket-gb10-2026-09-17.md.
inline int sdpa_plan_bucket_max_queries() {
  static int max_queries =
      config::get("MLXCEL_SDPA_PLAN_BUCKET_MAX_QUERIES", 0);
  return max_queries;
}

// Per-call key/dispatch tracing for the #1820 record; 0 disables it.
inline bool sdpa_plan_debug() {
  static bool on = config::get("MLXCEL_SDPA_PLAN_DEBUG", 0) != 0;
  return on;
}

// Shape-only half of the bucketing gate. Must stay answerable during graph
// building, where strides and buffer sizes are not available yet, so that
// |supports_sdpa_cudnn| gives the same answer then as it does at eval time.
inline bool sdpa_plan_bucket_shape_eligible(
    const array& q,
    const array& k,
    bool has_arr_mask,
    bool do_causal) {
  int max_queries = sdpa_plan_bucket_max_queries();
  if (max_queries <= 0 || !has_arr_mask || do_causal) {
    return false;
  }
  int q_len = q.shape(2);
  return q_len > 1 && q_len <= max_queries && k.shape(2) > q_len;
}

// Per-tensor ceiling on a materialized padded k or v, from
// MLXCEL_SDPA_PLAN_BUCKET_MAX_MB. Above it the call keeps its exact shape and
// pays the plan build, rather than moving hundreds of MB per round per layer.
inline int64_t sdpa_plan_bucket_max_bytes() {
  static int64_t mb = config::get("MLXCEL_SDPA_PLAN_BUCKET_MAX_MB", 64);
  return mb * 1024 * 1024;
}

// mlxcel: prefill length bucketing (Gemma 4 sm_100 optimization report,
// Step 59). A prefill attention call (no array mask, q_len == k_len, causal or
// windowed) is keyed on its exact length, so every new prompt length, and in a
// batched-prefill cohort every new (rows, length) pair, builds a new plan on
// the host: two builds per new length on Gemma 4 (head dim 256 and 512), about
// 42 ms of GPU idle on the B200. Rounding the length up to a multiple of this
// many positions, zero-padding q/k/v to it and passing the true length
// through the padding mask (set_seq_len_q/kv), lets one plan serve every
// length in the bucket; the output is copied back out of the padded buffer.
// 0 disables it.
inline int sdpa_prefill_bucket() {
  static int bucket = config::get("MLXCEL_SDPA_PREFILL_BUCKET", 128);
  return bucket;
}

// The padded length of an eligible prefill call, or 0 to keep its exact shape.
inline int64_t sdpa_prefill_bucket_len(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool has_sinks,
    bool output_logsumexp) {
  int step = sdpa_prefill_bucket();
  if (step <= 0 || has_arr_mask || has_sinks || output_logsumexp) {
    return 0;
  }
  if (q.ndim() != QKV_NDIM || k.ndim() != QKV_NDIM || v.ndim() != QKV_NDIM) {
    return 0;
  }
  int len = q.shape(2);
  if (len <= 1 || k.shape(2) != len || v.shape(2) != len) {
    return 0;
  }
  return (static_cast<int64_t>(len) + step - 1) / step * step;
}

} // namespace

// The rows a prefill attention call over |len| tokens is padded to (|len|
// itself when bucketing is off or does not apply). A producer of q that
// allocates this many rows and returns the leading |len| saves the call its
// copy of q. Declared where it is used, in `head_norm_rope.cpp`.
int64_t mlxcel_sdpa_prefill_rows(int64_t len) {
  int step = sdpa_prefill_bucket();
  if (step <= 0 || len <= 1) {
    return len;
  }
  return (len + step - 1) / step * step;
}

namespace {

// How a call reaches its bucketed key width.
struct SdpaBucketPlan {
  bool apply = false;
  // k/v are a leading slice of one cache buffer, so unslicing them to the whole
  // buffer costs nothing. Otherwise they are copied into a padded buffer.
  bool by_copy = false;
  int64_t bucket = 0;
};

// Layout half of the bucketing gate, decided once the arrays are evaluated.
//
// The mask must be the [B, H, L, k_len] broadcast of a contiguous [L, k_len]
// plane that fast::scaled_dot_product_attention builds, so widening it costs
// L * bucket elements rather than B * H * L * bucket. Given that, k and v reach
// the bucket one of two ways: unsliced to their own cache buffer when they are
// a leading slice of one with room to spare (the dense and speculative-buffered
// caches), or copied into a zero-padded buffer when they are not (a drafter
// that concatenates its proposal keys onto the cache window, and anything else
// that hands SDPA a freshly built array).
SdpaBucketPlan sdpa_plan_bucket(
    const array& q,
    const array& k,
    const array& v,
    const std::optional<array>& mask_arr,
    bool do_causal,
    bool output_logsumexp) {
  SdpaBucketPlan plan;
  if (output_logsumexp || !mask_arr) {
    return plan;
  }
  if (!sdpa_plan_bucket_shape_eligible(q, k, /* has_arr_mask */ true, do_causal)) {
    return plan;
  }
  if ((k.status() != array::evaluated) || (v.status() != array::evaluated) ||
      (mask_arr->status() != array::evaluated)) {
    return plan;
  }
  int k_len = k.shape(2);
  if (k.ndim() != QKV_NDIM || v.ndim() != QKV_NDIM || v.shape(2) != k_len) {
    return plan;
  }
  const array& m = *mask_arr;
  if (m.ndim() != QKV_NDIM || m.shape(2) != q.shape(2) || m.shape(3) != k_len ||
      m.strides(0) != 0 || m.strides(1) != 0 || m.strides(3) != 1 ||
      m.strides(2) != m.shape(3)) {
    return plan;
  }

  int64_t k_extent = kv_cache_slice_extent(k);
  // `>=`, not `>`: when the cache is exactly full the unslice is a no-op view
  // of the same shape, which is free and already canonical. Requiring strict
  // growth room would send that one call down the copy arm to copy a tensor
  // onto a buffer of identical size.
  if (k_extent >= k_len && k_extent == kv_cache_slice_extent(v)) {
    plan.apply = true;
    plan.bucket = k_extent;
    return plan;
  }

  // Round up to the step both MLX and mlxcel's KV cache grow by, so one plan
  // covers a whole step of appends.
  int64_t bucket =
      (static_cast<int64_t>(k_len) + kv_cache_step - 1) / kv_cache_step * kv_cache_step;
  int64_t rows = static_cast<int64_t>(k.shape(0)) * k.shape(1) * bucket;
  int64_t max_bytes = sdpa_plan_bucket_max_bytes();
  if (rows * k.shape(3) * k.itemsize() > max_bytes ||
      rows * v.shape(3) * v.itemsize() > max_bytes) {
    return plan;
  }
  plan.apply = true;
  plan.by_copy = true;
  plan.bucket = bucket;
  return plan;
}

// Widen the additive mask from [B, H, L, k_len] to [B, H, L, bucket], the new
// columns blocked with -inf. Only the [L, bucket] plane is materialized; the
// leading two axes stay stride-0 broadcasts, exactly as the input was, so the
// key's mask strides land on {0, 0, bucket, 1} every round.
array pad_mask_to_bucket(
    cu::CommandEncoder& encoder,
    const array& mask,
    int bucket,
    Stream s) {
  int q_len = mask.shape(2);
  int k_len = mask.shape(3);
  array core(Shape{q_len, bucket}, mask.dtype(), nullptr, {});
  array blocked(-std::numeric_limits<float>::infinity(), mask.dtype());
  encoder.add_temporary(blocked);
  fill_gpu(blocked, core, s);
  copy_gpu_inplace(
      mask,
      core,
      Shape{q_len, k_len},
      Strides{mask.strides(2), mask.strides(3)},
      Strides{bucket, 1},
      /* i_offset */ 0,
      /* o_offset */ 0,
      CopyType::GeneralGeneral,
      s);
  Shape padded_shape = mask.shape();
  padded_shape[3] = bucket;
  array padded(padded_shape, mask.dtype(), nullptr, {});
  padded.copy_shared_buffer(
      core,
      Strides{0, 0, bucket, 1},
      /* flags */ {false, false, false},
      /* data_size */ core.size(),
      /* offset */ 0);
  encoder.add_temporary(core);
  encoder.add_temporary(padded);
  return padded;
}

// Copy |kv| into a zero-padded [B, H, bucket, D] buffer. Used when k/v are not
// a leading slice of a cache buffer, so there is nothing to unslice. The tail
// is zeroed rather than left at whatever the allocator last held, because zero
// is the one value that cannot turn into a NaN if a future cuDNN release ever
// applied the bias before the padding mask.
array pad_kv_to_bucket(
    cu::CommandEncoder& encoder,
    const array& kv,
    int bucket,
    Stream s) {
  Shape padded_shape = kv.shape();
  int len = padded_shape[2];
  padded_shape[2] = bucket;
  array padded(padded_shape, kv.dtype(), nullptr, {});
  padded.set_data(cu::malloc_async(padded.nbytes(), encoder));
  Strides out_strides = make_contiguous_strides(padded_shape);
  copy_gpu_inplace(
      kv,
      padded,
      kv.shape(),
      kv.strides(),
      out_strides,
      /* i_offset */ 0,
      /* o_offset */ 0,
      CopyType::GeneralGeneral,
      s);
  // Zero only the rows past the real length. Filling the whole bucket first
  // and copying over it wrote every row twice: on a 525-token Gemma 4 prefill
  // (bucket 640) the three fills cost about 34 us a layer, 1.4 ms a prompt.
  if (bucket > len) {
    array zero(0, kv.dtype());
    encoder.add_temporary(zero);
    Shape tail_shape = padded_shape;
    tail_shape[2] = bucket - len;
    copy_gpu_inplace(
        zero,
        padded,
        tail_shape,
        Strides(tail_shape.size(), 0),
        out_strides,
        /* i_offset */ 0,
        /* o_offset */ static_cast<int64_t>(len) * out_strides[2],
        CopyType::GeneralGeneral,
        s);
  }
  encoder.add_temporary(padded);
  return padded;
}

// Thrown when cuDNN refuses to build a graph for the bucketed shape, so the
// call can be retried unbucketed instead of aborting the process.
struct SdpaBucketUnsupported : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct SDPACacheKey {
  int device_id;
  fe::DataType_t cudnn_dtype;
  std::array<int, QKV_NDIM> q_shape;
  std::array<int, QKV_NDIM> k_shape;
  std::array<int, QKV_NDIM> v_shape;
  std::array<int64_t, QKV_NDIM> q_strides;
  std::array<int64_t, QKV_NDIM> k_strides;
  std::array<int64_t, QKV_NDIM> v_strides;
  bool do_causal;
  int window_size;
  std::array<int, QKV_NDIM> mask_shape;
  std::array<int64_t, QKV_NDIM> mask_strides;
  bool has_sinks;
  bool output_logsumexp;
  bool padding_mask;
};

inline BytesKey<SDPACacheKey> build_sdpa_cache_key(
    cu::CommandEncoder& encoder,
    const array& q,
    const array& k,
    const array& v,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    bool padding_mask = false,
    bool output_logsumexp = false) {
  BytesKey<SDPACacheKey> cache_key;
  cache_key.pod.device_id = encoder.device().cuda_device();
  cache_key.pod.cudnn_dtype = dtype_to_cudnn_type(q.dtype());
  cache_key.pod.q_shape = vector_key<QKV_NDIM>(q.shape());
  cache_key.pod.k_shape = vector_key<QKV_NDIM>(k.shape());
  cache_key.pod.v_shape = vector_key<QKV_NDIM>(v.shape());
  cache_key.pod.q_strides = vector_key<QKV_NDIM>(q.strides());
  cache_key.pod.k_strides = vector_key<QKV_NDIM>(k.strides());
  cache_key.pod.v_strides = vector_key<QKV_NDIM>(v.strides());
  cache_key.pod.do_causal = do_causal;
  cache_key.pod.window_size = window_size;
  cache_key.pod.has_sinks = sinks.has_value();
  cache_key.pod.output_logsumexp = output_logsumexp;
  cache_key.pod.padding_mask = padding_mask;
  if (mask_arr) {
    cache_key.pod.mask_shape = vector_key<QKV_NDIM>(mask_arr->shape());
    cache_key.pod.mask_strides = vector_key<QKV_NDIM>(mask_arr->strides());
  }
  return cache_key;
}

auto& sdpa_cache() {
  static thread_local LRUBytesKeyCache<SDPACacheKey, DnnGraph> cache(
      "MLX_CUDA_SDPA_CACHE_SIZE", /* default_capacity */ 256);
  return cache;
}

auto& sdpa_backward_cache() {
  static thread_local LRUBytesKeyCache<SDPACacheKey, DnnGraph> cache(
      "MLX_CUDA_SDPA_BACKWARD_CACHE_SIZE", /* default_capacity */ 64);
  return cache;
}

enum UIDS {
  Q,
  K,
  V,
  SCALE,
  BIAS,
  SINKS,
  SEQ_LEN_Q,
  SEQ_LEN_KV,
  O,
  STATS,
  // Backward graph:
  D_Q,
  D_K,
  D_V,
  D_O,
};

// Keep the keys less than window_size away from the query. If T_q == T_kv we
// align to the top left (the same mask) since cuDNN <= 9.9 on Hopper needs it.
template <typename Attributes>
void set_window(
    Attributes& options,
    const array& q,
    const array& k,
    bool do_causal,
    int window_size) {
  options
      .set_diagonal_alignment(
          q.shape(2) == k.shape(2) ? fe::DiagonalAlignment_t::TOP_LEFT
                                   : fe::DiagonalAlignment_t::BOTTOM_RIGHT)
      .set_diagonal_band_left_bound(window_size)
      .set_diagonal_band_right_bound(do_causal ? 0 : window_size - 1);
}

// See sdpa_deterministic(). A forward graph built with the switch on bars its
// stream-K candidates when a stream-K-off one exists. Knob 38 is matched by
// number because CUDNN_KNOB_TYPE_STREAM_K only exists from cuDNN 9.7 headers.
inline bool engine_uses_stream_k(const std::string& tag) {
  auto at = tag.find("_k38=");
  return at != std::string::npos && tag.compare(at, 6, "_k38=0") != 0;
}

// Once per process: the switch is on but this process built a graph it could
// not keep off stream-K, so its output may still vary from run to run.
void warn_stream_k_kept(const char* why) {
  static std::once_flag warned;
  std::call_once(warned, [&] {
    fprintf(
        stderr,
        "[mlxcel-sdpa] warning: MLXCEL_SDPA_DETERMINISTIC=1 but a cuDNN SDPA "
        "graph keeps a stream-K engine (%s); its output may not be bitwise "
        "reproducible (issue #2128).\n",
        why);
  });
}

// Thrown when every stream-K-off candidate fails support or build, so that
// only this case, not a genuine cuDNN refusal, falls back to the default
// selection.
struct StreamKOffUnbuildable : std::runtime_error {
  StreamKOffUnbuildable()
      : std::runtime_error("no buildable stream-K-off SDPA plan") {}
};

// Returns whether any candidate was barred.
bool deselect_stream_k_engines(DnnGraph& graph) {
  std::vector<std::string> barred;
  bool unnamed = false;
  int64_t n = graph.get_execution_plan_count();
  int skip = sdpa_plan_skip();
  for (int64_t i = 0; i < n; ++i) {
    std::string tag;
    graph.get_plan_name_at_index(i, tag);
    if (sdpa_plan_debug()) {
      fprintf(
          stderr,
          "[mlxcel-sdpa] candidate %lld/%lld %s\n",
          static_cast<long long>(i),
          static_cast<long long>(n),
          tag.c_str());
    }
    if (tag.empty() || tag.rfind("INVALID", 0) == 0) {
      unnamed = true;
    } else if (engine_uses_stream_k(tag)) {
      barred.push_back(tag);
    } else if (skip > 0) {
      --skip;
      barred.push_back(tag);
    }
  }
  if (unnamed) {
    warn_stream_k_kept("an engine tag could not be read");
  }
  if (barred.empty()) {
    return false;
  }
  if (static_cast<int64_t>(barred.size()) == n) {
    warn_stream_k_kept(
        sdpa_plan_skip() > 0
            ? "MLXCEL_SDPA_PLAN_SKIP barred every stream-K-off candidate"
            : "every candidate uses stream-K");
    return false;
  }
  graph.deselect_engines(barred);
  return true;
}

// MLXCEL_SDPA_PLAN_DEBUG: name the engine a forward graph was built with.
void debug_print_built_plan(DnnGraph& graph) {
  if (!sdpa_plan_debug()) {
    return;
  }
  std::string tag;
  graph.get_plan_name(tag);
  fprintf(stderr, "[mlxcel-sdpa] built %s\n", tag.c_str());
}

DnnGraph build_sdpa_graph_with(
    bool bar_stream_k,
    cudnnHandle_t handle,
    const array& q,
    const array& k,
    const array& v,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    const std::optional<array>& seq_len_q,
    const std::optional<array>& seq_len_kv,
    bool output_logsumexp,
    const array& o,
    const std::optional<array>& stats) {
  DnnGraph graph(handle, q.dtype());

  auto q_ = graph.tensor("Q", Q, q);
  auto k_ = graph.tensor("K", K, k);
  auto v_ = graph.tensor("V", V, v);

  auto options = fe::graph::SDPA_attributes()
                     .set_name("sdpa_cudnn")
                     .set_attn_scale(graph.scalar("Scale", SCALE, float32))
                     .set_generate_stats(output_logsumexp);
  if (window_size > 0) {
    set_window(options, q, k, do_causal, window_size);
  } else if (do_causal) {
    options.set_causal_mask_bottom_right(do_causal);
  }
  if (mask_arr) {
    options.set_bias(graph.tensor("BIAS", BIAS, *mask_arr));
  }
  if (sinks) {
    options.set_sink_token(graph.tensor_4d("SINKS", SINKS, *sinks, 1));
  }
  if (seq_len_q && seq_len_kv) {
    options.set_padding_mask(true);
    options.set_seq_len_q(graph.tensor("SEQ_LEN_Q", SEQ_LEN_Q, *seq_len_q));
    options.set_seq_len_kv(graph.tensor("SEQ_LEN_KV", SEQ_LEN_KV, *seq_len_kv));
  }

  auto [o_, stats_] = graph.sdpa(q_, k_, v_, options);
  graph.tensor(o_, O, o)->set_output(true);
  if (output_logsumexp) {
    graph.tensor(stats_, STATS, *stats)->set_output(true);
  }

  CHECK_CUDNN_ERROR(graph.prepare());
  graph.select_behavior_notes(
      {fe::BehaviorNote_t::SUPPORTS_CUDA_GRAPH_NATIVE_API});
  if (bar_stream_k && !deselect_stream_k_engines(graph)) {
    // Nothing was barred, so the build below is the plain one.
    bar_stream_k = false;
  }
  if (bar_stream_k) {
    // The remaining stream-K-off candidates can all still fail support or
    // build (the behavior-note filter, shared memory, workspace). Report that
    // to the caller instead of aborting; it rebuilds without the bar.
    if (graph.build().is_bad()) {
      throw StreamKOffUnbuildable();
    }
    debug_print_built_plan(graph);
    return graph;
  }
  CHECK_CUDNN_ERROR(graph.build());
  debug_print_built_plan(graph);
  return graph;
}

// With MLXCEL_SDPA_DETERMINISTIC=1, build the graph without stream-K engines
// and fall back to the default selection, with a one-time warning, when no
// stream-K-off plan builds. The fallback uses a fresh graph because a barred
// candidate stays barred in the one that failed.
DnnGraph build_sdpa_graph(
    cudnnHandle_t handle,
    const array& q,
    const array& k,
    const array& v,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    const std::optional<array>& seq_len_q,
    const std::optional<array>& seq_len_kv,
    bool output_logsumexp,
    const array& o,
    const std::optional<array>& stats) {
  if (sdpa_deterministic()) {
    try {
      return build_sdpa_graph_with(
          true,
          handle,
          q,
          k,
          v,
          do_causal,
          window_size,
          mask_arr,
          sinks,
          seq_len_q,
          seq_len_kv,
          output_logsumexp,
          o,
          stats);
    } catch (const StreamKOffUnbuildable&) {
      warn_stream_k_kept("no stream-K-off plan could be built");
    }
  }
  return build_sdpa_graph_with(
      false,
      handle,
      q,
      k,
      v,
      do_causal,
      window_size,
      mask_arr,
      sinks,
      seq_len_q,
      seq_len_kv,
      output_logsumexp,
      o,
      stats);
}

DnnGraph build_sdpa_backward_graph(
    cudnnHandle_t handle,
    const array& q,
    const array& k,
    const array& v,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    const array& o,
    const array& d_o,
    const array& stats,
    array& d_q,
    array& d_k,
    array& d_v) {
  DnnGraph graph(handle, q.dtype());

  auto q_ = graph.tensor("Q", Q, q);
  auto k_ = graph.tensor("K", K, k);
  auto v_ = graph.tensor("V", V, v);
  auto o_ = graph.tensor("O", O, o);
  auto d_o_ = graph.tensor("D_O", D_O, d_o);
  auto stats_ = graph.tensor("STATS", STATS, stats);

  auto options = fe::graph::SDPA_backward_attributes()
                     .set_name("sdpa_backward_cudnn")
                     .set_attn_scale(graph.scalar("Scale", SCALE, float32));
  if (window_size > 0) {
    set_window(options, q, k, do_causal, window_size);
  } else if (do_causal) {
    // For pretraining, set_causal_mask (top-left mask) is ~1.8x faster than
    // the bottom-right mask for a ~4B model (it depends on the model size: for
    // bigger models the difference is smaller since the FFNs take more FLOPs)
    if (q.shape(2) == k.shape(2)) {
      options.set_causal_mask(do_causal);
    } else {
      options.set_causal_mask_bottom_right(do_causal);
    }
  }
  if (mask_arr) {
    options.set_bias(graph.tensor("BIAS", BIAS, *mask_arr));
  }
  if (sinks) {
    options.set_sink_token(graph.tensor_4d("SINKS", SINKS, *sinks, 1));
  }

  auto [d_q_, d_k_, d_v_] =
      graph.sdpa_backward(q_, k_, v_, o_, d_o_, stats_, options);
  graph.tensor(d_q_, D_Q, d_q)->set_output(true);
  graph.tensor(d_k_, D_K, d_k)->set_output(true);
  graph.tensor(d_v_, D_V, d_v)->set_output(true);

  CHECK_CUDNN_ERROR(graph.prepare());
  graph.select_behavior_notes(
      {fe::BehaviorNote_t::SUPPORTS_CUDA_GRAPH_NATIVE_API});
  CHECK_CUDNN_ERROR(graph.build());
  return graph;
}

} // namespace

void init_cudnn_sdpa_cache() {
  sdpa_cache();
  sdpa_backward_cache();
}

void clear_cudnn_sdpa_cache() {
  sdpa_cache().clear();
  sdpa_backward_cache().clear();
}

bool supports_sdpa_cudnn(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool do_causal,
    int window_size,
    bool output_logsumexp,
    bool prefill_inference,
    Stream s) {
  bool enabled = config::get("MLX_CUDA_USE_CUDNN_SDPA", 1);
  if (!enabled) {
    return false;
  }

  // cuDNN SDPA requires Ampere and later.
  if (cu::device(s.device).compute_capability_major() < 8) {
    return false;
  }

  // mlxcel: small masked query blocks over a longer key sequence are the
  // speculative verify shape; their k_len changes every round, so a cuDNN plan
  // built for them is used once and rebuilt next round (see the file header).
  // When the bucketing added for #1820 can canonicalize the key for such a
  // call (an array mask, which is what a multi-row append carries) it stays on
  // cuDNN and reuses one plan; otherwise #1799's routing applies and it takes
  // MLX's own ops fallback, which has no per-shape build cost. Both halves
  // read only shapes, so this answers the same during graph building, where
  // strides are not available, as it does at eval time.
  static int fallback_max_queries =
      config::get("MLXCEL_SDPA_FALLBACK_MAX_QUERIES", 32);
  if ((has_arr_mask || do_causal) && q.shape(2) > 1 &&
      q.shape(2) <= fallback_max_queries && k.shape(2) > q.shape(2) &&
      !sdpa_plan_bucket_shape_eligible(q, k, has_arr_mask, do_causal)) {
    return false;
  }

  // Only use cuDNN for decoding when k/v are slices from fixed-size kv cache.
  if ((q.shape(2) == 1) && !use_cudnn_for_decoding(q, k, v, has_arr_mask)) {
    return false;
  }

  // cuDNN does not support bottom right mask when T_q > T_kv.
  if (do_causal && (q.shape(2) > k.shape(2))) {
    return false;
  }

  if (window_size > 0) {
    // Older cuDNN does not support sinks (before 9.13) and gives wrong
    // gradients when T_kv % 128 != 0 (before 9.15.1).
    if (cudnnGetVersion() < 91501) {
      return false;
    }
    // cuDNN does not support a window with an array mask, or when T_q > T_kv.
    if (has_arr_mask || q.shape(2) > k.shape(2)) {
      return false;
    }
    // The vector kernel reads only the keys in the window.
    if (q.shape(2) == 1) {
      return false;
    }
  }

  // Without a window, few query rows over many keys can favor the fallback.
  int64_t rows_per_batch = int64_t(q.shape(1)) * q.shape(2);
  static const bool allow_wide =
      config::get("MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM", 1) != 0;
  int max_head_dim = 128;
  if (allow_wide && q.shape(-1) == 256 && v.shape(-1) == 256 && q.shape(2) >= 128 &&
      !has_arr_mask && !output_logsumexp &&
      (window_size > 0 || q.size() / 256 >= 3072 ||
       k.shape(2) <= 2 * rows_per_batch) &&
      cudnnGetVersion() >= 91800) {
    max_head_dim = 256;
  }
  // D_qk and D_v must be a multiple of 8 with maximum value |max_head_dim|,
  // with two mlxcel exceptions past what upstream admits (head dim 256 from
  // 128 query rows on cuDNN 9.18, ml-explore/mlx#5083).
  // mlxcel: on compute capability 10.x cuDNN also runs multi-query (prefill)
  // attention at head dim 256 and 512, Gemma 4's sliding and global layers.
  // The ops fallback those calls took otherwise rounds the scores to bf16
  // before the softmax: at Gemma 4's unit scale (q/k norms, scores in the
  // tens) that put prefill attention 10 to 17 times further from an f32
  // reference than cuDNN, and moved 12.6% of decided next-token predictions
  // in a teacher-forced trace (Report Step 58). A single query keeps its
  // routing.
  // #3824: on GB10 (12.1) only the measured bf16 multi-row prefill shapes at
  // 256 and 512 are extended, keeping every earlier guard, including the
  // native window version floor.
  // `MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0` restores the 128 limit on all three.
  if (q.shape(-1) > max_head_dim || v.shape(-1) > max_head_dim) {
    const auto& device = cu::device(s.device);
    if (allow_wide && device.compute_capability_major() == 10 && q.shape(2) > 1) {
      if (q.shape(-1) > 512 || v.shape(-1) > 512) {
        return false;
      }
    } else {
      return allow_wide && prefill_inference &&
          device.compute_capability_major() == 12 &&
          device.compute_capability_minor() == 1 && cudnnGetVersion() >= 91300 &&
          q.dtype() == bfloat16 && q.shape(2) >= 4 && q.shape(2) == k.shape(2) &&
          (do_causal || has_arr_mask) && (q.shape(-1) == 256 || q.shape(-1) == 512) &&
          q.shape(-1) == v.shape(-1);
    }
  }
  if (q.shape(-1) % 8 != 0 || v.shape(-1) % 8 != 0) {
    return false;
  }

  Dtype dtype = q.dtype();
  return dtype == float16 || dtype == bfloat16;
}

static void sdpa_cudnn_impl(
    array q,
    array k,
    array v,
    float scale,
    array& o_out,
    std::optional<array>& stats,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    bool output_logsumexp,
    bool allow_bucket,
    Stream s) {
  auto& encoder = cu::get_command_encoder(s);
  auto handle = get_cudnn_handle(encoder.device());

  // For decoding, for longer blocks over a kv cache slice, and for a bucketed
  // small multi-row block (#1820), unslice k/v to the whole KV cache buffer
  // and describe the true lengths with a padding mask, so consecutive calls
  // share one plan-cache key.
  std::optional<array> seq_len_q;
  std::optional<array> seq_len_kv;
  std::optional<array> mask_eff = mask_arr;
  bool padded_kv = use_padded_kv(k, v, mask_arr.has_value());
  bool decoding = padded_kv && q.shape(2) == 1;
  SdpaBucketPlan plan;
  if (allow_bucket && !padded_kv) {
    plan = sdpa_plan_bucket(q, k, v, mask_arr, do_causal, output_logsumexp);
  }
  bool bucketed = plan.apply;
  // Prefill length bucketing (see sdpa_prefill_bucket). Exclusive with the
  // decode and #1820 paths, which only take masked or one-row calls.
  int prefill_len = q.shape(2);
  int64_t prefill_bucket = (allow_bucket && !decoding && !bucketed)
      ? sdpa_prefill_bucket_len(
            q, k, v, mask_arr.has_value(), sinks.has_value(), output_logsumexp)
      : 0;
  bool prefill_bucketed = prefill_bucket > 0;
  // A first prefill store is also a slice of its cache. Padding the lengths
  // to the bucket covers q as well, which the unslice alone does not, so new
  // prompt lengths keep sharing a plan.
  if (prefill_bucketed) {
    padded_kv = false;
  }
  // The graph writes into |o|: the caller's output, or a padded buffer whose
  // first |prefill_len| rows are copied back into it after the launch.
  array o = o_out;
  // A call whose SHAPE is bucket-eligible is committed to cuDNN by
  // `supports_sdpa_cudnn`, which narrows #1799's ops fallback on the shape
  // alone because it has to answer identically during graph building and at
  // eval. `sdpa_plan_bucket` can still decline here on LAYOUT, which only
  // eval can see: the by-copy size cap, a mask that is not the broadcast
  // plane `fast::scaled_dot_product_attention` builds (a per-head mask, or
  // one broadcast over the query axis), or k/v that are neither a cache slice
  // nor copyable. Such a call gets NEITHER fix: it rebuilds a plan every
  // round, exactly the #1799 defect, and the LRU's lifetime-miss abort
  // becomes reachable by generation length again. That is a real hole and it
  // must not be silent, so say so once per process rather than leaving it to
  // `MLXCEL_SDPA_PLAN_DEBUG`.
  if (allow_bucket && !decoding && !bucketed && mask_arr &&
      sdpa_plan_bucket_shape_eligible(q, k, /* has_arr_mask */ true, do_causal)) {
    static std::once_flag warned;
    std::call_once(warned, [&] {
      fprintf(
          stderr,
          "[mlxcel-sdpa] warning: a %d-row masked SDPA over %d keys is "
          "shape-eligible for plan-cache bucketing but its layout declined it, "
          "so this call rebuilds a cuDNN plan every round (issue #1820). Raise "
          "MLXCEL_SDPA_PLAN_BUCKET_MAX_MB, or set "
          "MLXCEL_SDPA_PLAN_BUCKET_MAX_QUERIES=0 to hand these calls back to "
          "the MLXCEL_SDPA_FALLBACK_MAX_QUERIES ops fallback.\n",
          q.shape(2),
          k.shape(2));
    });
  }
  int k_len = k.shape(2);
  int64_t k_extent_dbg = kv_cache_slice_extent(k);
  int64_t k_rowstride_dbg = k.ndim() == 4 ? k.strides(2) : -1;
  int64_t bucket = padded_kv ? kv_buffer_extent(k) : plan.bucket;
  if (padded_kv || bucketed) {
    int B = q.shape(0);
    std::vector<int> seq_len_q_vec(B, q.shape(2));
    std::vector<int> seq_len_kv_vec(B, k_len);
    seq_len_q = array(seq_len_q_vec.begin(), {B, 1, 1, 1});
    seq_len_kv = array(seq_len_kv_vec.begin(), {B, 1, 1, 1});
    encoder.add_temporary(*seq_len_q);
    encoder.add_temporary(*seq_len_kv);
    if (bucketed) {
      mask_eff =
          pad_mask_to_bucket(encoder, *mask_arr, static_cast<int>(bucket), s);
    }
    if (bucketed && plan.by_copy) {
      k = pad_kv_to_bucket(encoder, k, static_cast<int>(bucket), s);
      v = pad_kv_to_bucket(encoder, v, static_cast<int>(bucket), s);
    } else {
      k = unslice_kv(k);
      v = unslice_kv(v);
      encoder.add_temporary(k);
      encoder.add_temporary(v);
    }
  }

  if (prefill_bucketed) {
    int B = q.shape(0);
    std::vector<int> lens(B, prefill_len);
    seq_len_q = array(lens.begin(), {B, 1, 1, 1});
    seq_len_kv = array(lens.begin(), {B, 1, 1, 1});
    encoder.add_temporary(*seq_len_q);
    encoder.add_temporary(*seq_len_kv);
    if (prefill_bucket != prefill_len) {
      int to = static_cast<int>(prefill_bucket);
      // A producer that wrote q into a buffer of exactly |to| rows (see
      // `mlxcel_sdpa_prefill_rows`) hands over a leading slice of it, and the
      // graph reads the whole buffer in place. q's padding rows need no
      // contents: attention is row-wise in q, so they reach only output rows
      // past |prefill_len|, which the call never returns. k and v are always
      // copied, because their padding rows are read by every query (a NaN
      // there turns into one through the zero softmax weight), and nothing
      // here can prove a buffer tail is zero, nor that it is free to zero.
      if (kv_cache_slice_extent(q) == prefill_bucket) {
        q = unslice_kv(q);
        encoder.add_temporary(q);
      } else {
        q = pad_kv_to_bucket(encoder, q, to, s);
      }
      k = pad_kv_to_bucket(encoder, k, to, s);
      v = pad_kv_to_bucket(encoder, v, to, s);
      Shape o_shape = o_out.shape();
      o_shape[2] = to;
      o = array(o_shape, o_out.dtype(), nullptr, {});
      malloc_with_same_layout(encoder, o, q);
      encoder.add_temporary(o);
    }
  }

  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  encoder.set_output_array(o);
  if (mask_eff) {
    encoder.set_input_array(*mask_eff);
  }
  if (sinks) {
    encoder.set_input_array(*sinks);
  }
  if (seq_len_q && seq_len_kv) {
    encoder.set_input_array(*seq_len_q);
    encoder.set_input_array(*seq_len_kv);
  }
  if (output_logsumexp) {
    stats->set_data(cu::malloc_async(stats->nbytes(), encoder));
    encoder.set_output_array(*stats);
  }

  // Search cache.
  auto cache_key = build_sdpa_cache_key(
      encoder,
      q,
      k,
      v,
      do_causal,
      window_size,
      mask_eff,
      sinks,
      padded_kv || bucketed || prefill_bucketed,
      output_logsumexp);
  auto it = sdpa_cache().find(cache_key);
  bool built = it == sdpa_cache().end();
  if (built) {
    auto build = [&] {
      return build_sdpa_graph(
          handle,
          q,
          k,
          v,
          do_causal,
          window_size,
          mask_eff,
          sinks,
          seq_len_q,
          seq_len_kv,
          output_logsumexp,
          o,
          stats);
    };
    if (bucketed || prefill_bucketed) {
      // A cuDNN install that cannot plan bias together with a padding mask
      // must degrade to the exact-shape plan, not abort the process.
      //
      // Only `build()` is inside the try, and the `emplace` is deliberately
      // outside it. `LRUBytesKeyCache::emplace` has a throw of its own: the
      // lifetime-miss "Cache thrashing" guard (`lru_cache.h`), which is the
      // exact abort this bucketing exists to prevent. Catching it here would
      // misread it as a cuDNN refusal, permanently switch bucketing off, and
      // then hit it again uncaught on the exact-shape retry, so the abort
      // would still land one call later with a misleading diagnostic.
      auto build_or_decline = [&] {
        try {
          return build();
        } catch (const std::exception& e) {
          throw SdpaBucketUnsupported(e.what());
        }
      };
      it = sdpa_cache().emplace(cache_key, build_or_decline()).first;
    } else {
      it = sdpa_cache().emplace(cache_key, build()).first;
    }
  }
  auto& graph = it->second;

  if (sdpa_plan_debug()) {
    fprintf(
        stderr,
        "[mlxcel-sdpa] q=%dx%dx%dx%d k_len=%d k_extent=%lld k_rowstride=%lld "
        "mask_cols=%d mask_rowstride=%lld mask_lead=%lld,%lld causal=%d "
        "sinks=%d decode=%d bucket=%d copy=%d bucket_to=%lld built=%d plans=%zu\n",
        q.shape(0),
        q.shape(1),
        q.shape(2),
        q.shape(3),
        k_len,
        static_cast<long long>(k_extent_dbg),
        static_cast<long long>(k_rowstride_dbg),
        mask_eff ? mask_eff->shape(3) : -1,
        mask_eff ? static_cast<long long>(mask_eff->strides(2)) : -1LL,
        mask_eff ? static_cast<long long>(mask_eff->strides(0)) : -1LL,
        mask_eff ? static_cast<long long>(mask_eff->strides(1)) : -1LL,
        static_cast<int>(do_causal),
        static_cast<int>(sinks.has_value()),
        static_cast<int>(decoding),
        static_cast<int>(bucketed),
        static_cast<int>(plan.by_copy),
        static_cast<long long>(bucket),
        static_cast<int>(built),
        sdpa_cache().size());
  }

  std::unordered_map<int64_t, void*> variant_pack{
      {Q, gpu_ptr<void>(q)},
      {K, gpu_ptr<void>(k)},
      {V, gpu_ptr<void>(v)},
      {SCALE, &scale},
      {O, gpu_ptr<void>(o)}};
  if (mask_eff) {
    variant_pack[BIAS] = gpu_ptr<void>(*mask_eff);
  }
  if (sinks) {
    variant_pack[SINKS] = gpu_ptr<void>(*sinks);
  }
  if (seq_len_q && seq_len_kv) {
    variant_pack[SEQ_LEN_Q] = gpu_ptr<void>(*seq_len_q);
    variant_pack[SEQ_LEN_KV] = gpu_ptr<void>(*seq_len_kv);
  }
  if (output_logsumexp) {
    variant_pack[STATS] = gpu_ptr<void>(*stats);
  }

  CHECK_CUDNN_ERROR(graph.encode_graph(encoder, std::move(variant_pack)));

  if (o.data_shared_ptr() != o_out.data_shared_ptr()) {
    // The first |prefill_len| rows of the padded output are the call's. The
    // output becomes a view of them, with the padded buffer's strides, rather
    // than a copy (Gemma 4 sm_100 report, Step 78): its consumers already
    // take strided inputs, and the usual one, the transpose to [B, L, H, D]
    // before the output projection, copies anyway. A call with one row per
    // head group (B * H == 1) is still dense.
    // col_contiguous is left false, which is only ever conservative.
    bool dense = o_out.shape(0) * o_out.shape(1) == 1;
    array::Flags flags{dense, dense, false};
    o_out.copy_shared_buffer(
        o, o.strides(), flags, dense ? o_out.size() : o.data_size());
  }
}

void sdpa_cudnn(
    const array& q,
    array k,
    array v,
    float scale,
    array& o,
    std::optional<array>& stats,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    bool output_logsumexp,
    Stream s) {
  auto& encoder = cu::get_command_encoder(s);
  malloc_with_same_layout(encoder, o, q);

  // Cleared for the life of the process the first time cuDNN refuses to plan a
  // bucketed shape, so the retry cost is paid at most once. Kept per sinks
  // setting: a cuDNN that cannot plan a sink token beside a padding mask must
  // not take bucketing away from the layers that have no sinks.
  static bool bucket_supported[2] = {true, true};
  bool& bucket_supported_here = bucket_supported[sinks.has_value() ? 1 : 0];
  if (bucket_supported_here) {
    try {
      sdpa_cudnn_impl(
          q,
          k,
          v,
          scale,
          o,
          stats,
          do_causal,
          window_size,
          mask_arr,
          sinks,
          output_logsumexp,
          /* allow_bucket */ true,
          s);
      return;
    } catch (const SdpaBucketUnsupported& e) {
      bucket_supported_here = false;
      fprintf(
          stderr,
          "[mlxcel-sdpa] cuDNN cannot plan the bucketed attention shape "
          "(sinks=%d), falling back to per-length plans: %s\n",
          static_cast<int>(sinks.has_value()),
          e.what());
    }
  }
  sdpa_cudnn_impl(
      q,
      k,
      v,
      scale,
      o,
      stats,
      do_causal,
      window_size,
      mask_arr,
      sinks,
      output_logsumexp,
      /* allow_bucket */ false,
      s);
}

void sdpa_backward_cudnn(
    const array& q,
    const array& k,
    const array& v,
    float scale,
    const array& o,
    const array& stats,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    const array& d_o,
    array& d_q,
    array& d_k,
    array& d_v,
    Stream s) {
  auto& encoder = cu::get_command_encoder(s);
  auto handle = get_cudnn_handle(encoder.device());

  malloc_with_same_layout(encoder, d_q, q);
  malloc_with_same_layout(encoder, d_k, k);
  malloc_with_same_layout(encoder, d_v, v);

  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  encoder.set_input_array(o);
  encoder.set_input_array(stats);
  encoder.set_input_array(d_o);
  encoder.set_output_array(d_q);
  encoder.set_output_array(d_k);
  encoder.set_output_array(d_v);
  if (mask_arr) {
    encoder.set_input_array(*mask_arr);
  }
  if (sinks) {
    encoder.set_input_array(*sinks);
  }

  // Search cache.
  auto cache_key = build_sdpa_cache_key(
      encoder, q, k, v, do_causal, window_size, mask_arr, sinks);
  auto it = sdpa_backward_cache().find(cache_key);
  if (it == sdpa_backward_cache().end()) {
    auto graph = build_sdpa_backward_graph(
        handle,
        q,
        k,
        v,
        do_causal,
        window_size,
        mask_arr,
        sinks,
        o,
        d_o,
        stats,
        d_q,
        d_k,
        d_v);
    it = sdpa_backward_cache().emplace(cache_key, std::move(graph)).first;
  }
  auto& graph = it->second;

  std::unordered_map<int64_t, void*> variant_pack{
      {Q, gpu_ptr<void>(q)},
      {K, gpu_ptr<void>(k)},
      {V, gpu_ptr<void>(v)},
      {SCALE, &scale},
      {O, gpu_ptr<void>(o)},
      {STATS, gpu_ptr<void>(stats)},
      {D_O, gpu_ptr<void>(d_o)},
      {D_Q, gpu_ptr<void>(d_q)},
      {D_K, gpu_ptr<void>(d_k)},
      {D_V, gpu_ptr<void>(d_v)}};
  if (mask_arr) {
    variant_pack[BIAS] = gpu_ptr<void>(*mask_arr);
  }
  if (sinks) {
    variant_pack[SINKS] = gpu_ptr<void>(*sinks);
  }

  CHECK_CUDNN_ERROR(graph.encode_graph(encoder, std::move(variant_pack)));
}

// Defined in scaled_dot_product_attention.cu file.
bool supports_sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool output_logsumexp);
void sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks,
    const std::optional<array>& mask,
    Stream s);

namespace fast {

namespace {

// Remove the window when it keeps all the keys.
int clip_window(const array& q, const array& k, int window_size) {
  return window_size < std::max(q.shape(2), k.shape(2)) ? window_size : -1;
}

std::tuple<bool, std::string> has_fused_kernel(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool do_causal,
    int window_size,
    bool output_logsumexp,
    bool prefill_inference,
    Stream s) {
  if (s.device != Device::gpu) {
    return {false, "the fused kernels require a GPU stream."};
  }
  if (k.shape(2) == 0) {
    return {false, "the fused kernels require at least one key."};
  }
  window_size = clip_window(q, k, window_size);
  // The vector kernel supports a window only for one query.
  // mlxcel: a masked query is not windowed there (the mask would need the
  // same slice as the keys).
  bool vector_ok =
      supports_sdpa_vector(q, k, v, has_arr_mask, output_logsumexp) &&
      (window_size <= 0 || (q.shape(2) == 1 && !has_arr_mask));
  if (!supports_sdpa_cudnn(
          q,
          k,
          v,
          has_arr_mask,
          do_causal,
          window_size,
          output_logsumexp,
          prefill_inference,
          s) &&
      !vector_ok) {
    std::ostringstream msg;
    msg << "neither the cuDNN attention nor the vector attention kernel "
        << "supports this configuration; got query shape " << q.shape()
        << ", key shape " << k.shape() << ", value shape " << v.shape()
        << " with dtype " << q.dtype() << ".";
    return {false, msg.str()};
  }
  return {true, ""};
}

} // namespace

bool ScaledDotProductAttention::use_fallback(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool has_sinks,
    int window_size,
    bool is_training,
    bool output_logsumexp,
    bool force_fused,
    Stream s) {
  // Training can request no statistics when the fast VJP is unavailable.
  // Exclude it at graph construction; wide cuDNN also excludes the <4-row
  // vector shapes, so eval cannot reroute a training vector op to cuDNN.
  const bool prefill_inference = !is_training && !has_sinks && !output_logsumexp;
  auto [has_fused, reason] = has_fused_kernel(
      q, k, v, has_arr_mask, do_causal, window_size, output_logsumexp, prefill_inference, s);
  if (force_fused) {
    if (!has_fused) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] force_fused=True but no fused "
             "kernel is available: "
          << reason;
      throw std::invalid_argument(msg.str());
    }
    return false;
  }
  return !has_fused;
}

bool ScaledDotProductAttention::supports_bool_mask() {
  return false;
}

void ScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  nvtx3::scoped_range r("ScaledDotProductAttention::eval_gpu");

  auto& s = stream();

  if (outputs[0].size() == 0) {
    auto& encoder = cu::get_command_encoder(s);
    for (auto& out : outputs) {
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
    }
    return;
  }

  array q = prepare_sdpa_input(inputs[0], s);
  array k = prepare_sdpa_input(inputs[1], s);
  array v = prepare_sdpa_input(inputs[2], s);
  array& out = outputs[0];
  bool has_mask = inputs.size() - has_sinks_ > 3;
  bool has_arr_mask = has_mask && !do_causal_;

  std::optional<array> mask_arr;
  if (has_arr_mask) {
    mask_arr = prepare_sdpa_input(inputs[3], s);
  }
  std::optional<array> sinks;
  if (has_sinks_) {
    sinks = inputs.back();
  }
  std::optional<array> stats;
  if (output_logsumexp_) {
    stats = outputs[1];
  }
  int window_size = clip_window(q, k, window_size_);

  if (supports_sdpa_cudnn(
          q,
          k,
          v,
          has_arr_mask,
          do_causal_,
          window_size,
          output_logsumexp_,
          !has_sinks_ && !output_logsumexp_,
          s)) {
    if (sinks) {
      sinks = prepare_sdpa_sinks(*sinks, s);
    }
    sdpa_cudnn(
        q,
        k,
        v,
        scale_,
        out,
        stats,
        do_causal_,
        window_size,
        mask_arr,
        sinks,
        output_logsumexp_,
        s);
  } else {
    // With one query, the window keeps the last window_size keys.
    if (window_size > 0) {
      k = slice_last_kv(k, window_size, s);
      v = slice_last_kv(v, window_size, s);
    }
    sdpa_vector(q, k, v, scale_, out, do_causal_, sinks, mask_arr, s);
  }
}

bool ScaledDotProductAttentionVJP::use_fallback(const array& q, Stream s) {
  // The frontend adds a padding mask when sequence length is not a multiple of
  // tile size.
  if (q.shape(2) % 128 != 0) {
    return true;
  }
  return s.device == Device::cpu;
}

void ScaledDotProductAttentionVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  nvtx3::scoped_range r("ScaledDotProductAttentionVJP::eval_gpu");

  auto& s = stream();

  // Return 0s if q or k is empty
  if (inputs[0].size() == 0 || inputs[1].size() == 0) {
    array zero(0, outputs[0].dtype());
    for (auto& out : outputs) {
      fill_gpu(zero, out, s);
    }
    cu::get_command_encoder(s).add_temporary(std::move(zero));
    return;
  }

  assert(inputs.size() >= 6);
  int primals_size = inputs.size() - 3;
  bool has_arr_mask = primals_size > 3 + has_sinks_;

  array q = prepare_sdpa_input(inputs[0], s);
  array k = prepare_sdpa_input(inputs[1], s);
  array v = prepare_sdpa_input(inputs[2], s);
  array o = prepare_sdpa_input(inputs[primals_size], s);
  array stats = prepare_sdpa_input(inputs[primals_size + 1], s);
  array d_o = prepare_sdpa_input(inputs[primals_size + 2], s);

  std::optional<array> mask_arr;
  if (has_arr_mask) {
    mask_arr = prepare_sdpa_input(inputs[3], s);
  }
  std::optional<array> sinks;
  if (has_sinks_) {
    sinks = prepare_sdpa_sinks(inputs[primals_size - 1], s);
  }

  assert(outputs.size() == 3);
  auto& d_q = outputs[0];
  auto& d_k = outputs[1];
  auto& d_v = outputs[2];

  sdpa_backward_cudnn(
      q,
      k,
      v,
      scale_,
      o,
      stats,
      do_causal_,
      clip_window(q, k, window_size_),
      mask_arr,
      sinks,
      d_o,
      d_q,
      d_k,
      d_v,
      s);
}

} // namespace fast

} // namespace mlx::core
