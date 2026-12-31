// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Thin C shim over the prebuilt IREE runtime C API for the OpenXLA backend
// (issue #449 Phase 3). It loads the #451-emitted `prefill` and `decode_step`
// vmfbs into one IREE session, keeps the model weights resident as device
// buffers (uploaded once), threads the KV cache across decode steps, and returns
// a token id per step. The grown shape of the FFI gate (spike/iree-ffi), proven
// token-exact from Rust before being vendored here. Rust calls the flat C ABI
// (`xla_llama_*`) and never binds the IREE runtime structs directly.
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>  // memcpy, used by the bucket path

// The iree-dist build leaves the system allocator to the application (its
// iree_allocator_system() is gated on IREE_ALLOCATOR_SYSTEM_CTL). Point it at a
// libc malloc/free control function, defined below, before the IREE headers.
#define IREE_ALLOCATOR_SYSTEM_CTL iree_xla_libc_ctl

#include <iree/runtime/api.h>
#include <iree/hal/buffer_view_util.h>
#include <iree/hal/buffer_transfer.h>

#include "xla_local_task.h"
// libc-backed implementation of the system allocator control function.
iree_status_t iree_xla_libc_ctl(void* self, iree_allocator_command_t command,
                                const void* params, void** inout_ptr) {
  (void)self;
  switch (command) {
    case IREE_ALLOCATOR_COMMAND_MALLOC:
    case IREE_ALLOCATOR_COMMAND_CALLOC:
    case IREE_ALLOCATOR_COMMAND_REALLOC: {
      const iree_allocator_alloc_params_t* p =
          (const iree_allocator_alloc_params_t*)params;
      iree_host_size_t len = p->byte_length ? p->byte_length : 1;
      void* ptr = NULL;
      if (command == IREE_ALLOCATOR_COMMAND_CALLOC) {
        ptr = calloc(1, len);
      } else if (command == IREE_ALLOCATOR_COMMAND_REALLOC) {
        ptr = realloc(*inout_ptr, len);
      } else {
        ptr = malloc(len);
      }
      if (!ptr) return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
      *inout_ptr = ptr;
      return iree_ok_status();
    }
    case IREE_ALLOCATOR_COMMAND_FREE:
      free(*inout_ptr);
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED);
  }
}

// Print the FULL annotated IREE status (op / dispatch location, message), not
// just the numeric code, so a runtime fault names its cause instead of an opaque
// "status 13" (issue #613: the metal-spirv packed-dequant prefill invoke).
#define XLA_CHECK(expr)                                                  \
  do {                                                                   \
    iree_status_t _s = (expr);                                          \
    if (!iree_status_is_ok(_s)) {                                       \
      int _c = (int)iree_status_code(_s);                               \
      fprintf(stderr, "xla_iree: %s failed (status %d):\n", #expr, _c); \
      iree_status_fprint(stderr, _s);                                   \
      iree_status_ignore(_s);                                           \
      return _c ? _c : 1;                                               \
    }                                                                    \
  } while (0)

#define XLA_CHECK_GOTO(expr, label, rc_var)                              \
  do {                                                                   \
    iree_status_t _s = (expr);                                           \
    if (!iree_status_is_ok(_s)) {                                        \
      int _c = (int)iree_status_code(_s);                                \
      fprintf(stderr, "xla_iree: %s failed (status %d):\n", #expr, _c); \
      iree_status_fprint(stderr, _s);                                    \
      iree_status_ignore(_s);                                            \
      rc_var = _c ? _c : 1;                                             \
      goto label;                                                        \
    }                                                                    \
  } while (0)

// Threaded recurrent state (epic #564, issue #3339). A recurrent model threads
// a short list of fixed-size state tensors through its graphs instead of (or,
// for a hybrid, next to) the KV cache. Each tensor has its own per-sequence
// shape, described once at create time in `Config::state_tensors` order.
#define XLA_MAX_STATE 8
#define XLA_MAX_STATE_RANK 8
typedef struct {
  int32_t rank;
  int64_t dims[XLA_MAX_STATE_RANK];
  iree_hal_element_type_t elem;
} xla_state_desc;

typedef struct xla_ctx {
  iree_runtime_instance_t* instance;
  iree_hal_device_t* device;
  iree_runtime_session_t* session;   // holds the compatible prefill/decode bundle
  iree_hal_allocator_t* allocator;   // device allocator (shared by all calls)
  // issue #4469: the device's pool keeps freed memory until it is trimmed.
  bool pool_keeps_memory;
  uint64_t compatibility_fingerprint;
  int32_t n_weights;
  int32_t context_capacity;
  int32_t hidden_size;
  // Explicit position ABI selected when the bundle is created:
  // 0 = scalar/1D RoPE, 1 = M-RoPE temporal/height/width coordinates.
  int32_t position_mode;
  // 0 = ordinary `prefill_embeddings.main`, 1 = Gemma3n's distinct
  // `prefill_embeddings_ple.main` with a rank-3 dense PLE argument, 2 = no
  // embeddings entry: the graphs build their per-layer input embeddings from
  // the token ids, which an embeddings entry does not receive (Gemma 4 E2B /
  // E4B on the shared decoder, issue #4234).
  int32_t prefill_embeddings_kind;
  int32_t dense_ple_layers;
  int32_t dense_ple_hidden;
  // Decoder layers one forward runs: a looped layer counts once per pass
  // (issue #4280).
  int32_t model_layers;
  int32_t deepstack_layers;
  int32_t deepstack_visual_positions;
  int32_t* deepstack_target_layers;
  int32_t has_deepstack;
  int32_t has_adapter_modes;
  int32_t has_prefill_diagnostics;
  iree_hal_buffer_view_t** weights;  // resident weights, uploaded once
  iree_hal_buffer_view_t* kcache;    // threaded KV (set by prefill, advanced by decode)
  iree_hal_buffer_view_t* vcache;
  // issue #3043: the single-sequence decode graph may hold its KV cache in two
  // module-level mutable globals instead of the argument list, so the step
  // updates it in place and IREE stops copying the whole 16 MB cache into a
  // fresh output tensor every step. `kv_globals` is set by probing for the
  // `decode_step.kv_import` entry after the bundle loads; `kv_import_pending`
  // means the shim-side kcache/vcache changed (prefill, or a prefill variant)
  // and must be pushed into the globals before the next decode.
  int32_t kv_globals;
  int32_t kv_import_pending;
  // issue #3339: 0 for an attention-free model, which has no KV buffers, no
  // KV results and no `kv_import` at all; every KV use checks it.
  int32_t has_kv;
  // Number of threaded recurrent-state tensors (0 for attention-only models,
  // whose behaviour is unchanged) and their per-sequence shapes.
  int32_t n_state;
  xla_state_desc state_desc[XLA_MAX_STATE];
  // Single-sequence state returned by the last prefill (or zeros after a
  // state reset). The decode module keeps its own copy in `util.global`s;
  // `state_import_pending` means `sscache` changed and must be pushed into
  // them through `decode_step.state_import` before the next decode, exactly
  // like `kv_import_pending`.
  iree_hal_buffer_view_t* sscache[XLA_MAX_STATE];
  int32_t state_import_pending;
  // Zeroed state inputs for a fresh sequence, allocated once per context and
  // re-zeroed on the device before every prefill that consumes them.
  iree_hal_buffer_view_t* state_zero[XLA_MAX_STATE];
  // 0 when the bundle has no embeddings prefill module (recurrent configs,
  // whose embeddings prefill has no state contract yet).
  int32_t has_prefill_embeddings;
  // issue #3060: the 1-D decode graph may take token/pos/cache_len as ABI-level
  // `i32` values instead of rank-0 `tensor<i32>` buffer views. `scalar_inputs`
  // is set by probing for the `decode_step.scalar_inputs` entry after the bundle
  // loads; the shim then pushes VM values and skips the three buffer views, so
  // IREE no longer materializes a host-visible 192-byte staging resource per
  // step. An artifact without the marker (an older bundle, or M-RoPE's tensor
  // position) keeps the buffer-view path unchanged.
  int32_t scalar_inputs;
  // Persistent single-sequence decode scalars. The decode loop used to allocate
  // a device-local buffer for each of token/positions/cache_len and a fresh
  // readback staging buffer every step; each host-visible staging allocation is
  // a pinned hipHostMalloc/hipHostFree pair, and on gfx1151 the free alone costs
  // about 120 us, which shows up as GPU idle between the step's input copies
  // (#3028). These views are allocated once as host-local, device-visible,
  // host-coherent page-locked memory and mapped for their whole lifetime, so a
  // step only writes a few bytes in place. `decode_result` is the persistent
  // device-to-device target of the token readback.
  // `step_scalars_state`: 0 = not allocated yet, 1 = ready, -1 = unsupported
  // here, keep the per-step allocation path.
  int32_t step_scalars_state;
  int32_t step_position_count;
  iree_hal_buffer_view_t* step_token;
  iree_hal_buffer_view_t* step_pos;
  iree_hal_buffer_view_t* step_len;
  iree_hal_buffer_view_t* decode_result;
  iree_hal_buffer_mapping_t step_token_map;
  iree_hal_buffer_mapping_t step_pos_map;
  iree_hal_buffer_mapping_t step_len_map;
  iree_hal_buffer_mapping_t decode_result_map;
  // Batched (continuous-batching) state, used by the ragged decode path
  // (#449 M3 Stage 2b). kcache_b/vcache_b are the rank-5 per-slot KV
  // [B,L,S,nkv,d] the ragged decode threads; a slot is seeded by a single-seq
  // prefill whose rank-4 KV is copied DEVICE-SIDE into the slot's region (no host
  // round-trip). rg_per is one slot's element count; rg_dims is its [L,S,nkv,d].
  iree_hal_buffer_view_t* kcache_b;
  iree_hal_buffer_view_t* vcache_b;
  int32_t rg_bsz;
  // Batch size baked into the resident ragged decode graph, recorded by
  // `xla_llama_ragged_bind` before the first reset (issue #2923). Zero means
  // "not bound"; a reset never guesses it.
  int32_t rg_compiled_b;
  // Per-slot recurrent state (issue #3340): one `[B, ...dims]` buffer per
  // state tensor, threaded through the ragged decode next to the KV and
  // allocated zeroed on the first slot store after a reset. Row `slot` is
  // overwritten whole by that slot's prefill, so a recycled slot never reads
  // its previous occupant's state.
  iree_hal_buffer_view_t* sscache_b[XLA_MAX_STATE];
  // One validity byte per slot: set only after BOTH K and V transfers (and
  // every state transfer, issue #3340) of a prefill slot store succeed,
  // cleared before the first transfer so a torn store can never be observed
  // as valid (issue #2923). A slot prefill clears it on entry, so a refused or
  // failed prefill leaves the slot invalid, and a failed ragged decode on a
  // recurrent bundle clears every slot's flag.
  uint8_t* rg_valid;
  // Test-only hook: fail the slot store after its first transfer (the K
  // transfer, or the first state transfer of an attention-free model).
  int32_t rg_fail_slot_store;
#ifdef MLXCEL_XLA_TEST_SUPPORT
  int32_t rg_decode_failure;
#endif
  // Test-only hook (issue #3339): fail preparing the zero state, so a device
  // test can drive the failed-reset path.
  int32_t fail_state_zero;
  // issue #4417: tokens per chunk of the token and embeddings prefill entries
  // (0 for a one-pass entry), and the `[L,S,h,d]` f32 cache a chunk reads and
  // its rows are written into. Set once by `xla_llama_set_prefill_chunks`.
  int32_t prefill_token_chunk;
  int32_t prefill_embeddings_chunk;
  iree_hal_dim_t prefill_kv_dims[4];
  iree_device_size_t prefill_kv_bytes;
#ifdef MLXCEL_XLA_TEST_SUPPORT
  int32_t prefill_fail_chunk;
  // issue #4469: see xla_pool_probe.h.
  void* probe_pool;
  uint64_t probe_kept;
#endif
  iree_host_size_t rg_per;
  iree_hal_dim_t rg_dims[4];
} xla_ctx;

// Explicit descriptor for host tensors entering the embeddings ABI. `dtype` is
// 0=f32 or 1=i32. Rust supplies every byte/rank/shape field and this shim repeats
// all safety-critical checks before constructing an IREE buffer view.
typedef struct xla_tensor_desc {
  const void* data;
  size_t byte_length;
  int32_t dtype;
  int32_t rank;
  int64_t dims[4];
} xla_tensor_desc;

// Forward declaration: xla_llama_create's error path frees a partial context.
void xla_llama_free(xla_ctx* c);
// Forward declaration: the test-support fallback hook releases the persistent
// decode scalars before the helper that defines that release appears.
static void xla_release_step_scalars(xla_ctx* c);

static const iree_hal_buffer_params_t kDeviceLocalParams = {
    .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
    .access = IREE_HAL_MEMORY_ACCESS_ALL,
    .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
};

#ifdef MLXCEL_XLA_TEST_SUPPORT
// Instrumentation for the lazy batch-KV allocation path (issue #2923). The
// shim records any host mirror and host-to-device upload performed while that
// path is active, so a device test can assert both stay at zero on first admit.
static uint64_t xla_test_bk_host_bytes = 0;
static uint64_t xla_test_bk_h2d_bytes = 0;
static bool xla_test_bk_window = false;

// Issue #3340: allocations of the per-slot state set and their device bytes.
static uint64_t xla_test_bs_allocs = 0;
static uint64_t xla_test_bs_bytes = 0;
uint64_t xla_test_batch_state_allocs(void) { return xla_test_bs_allocs; }
uint64_t xla_test_batch_state_bytes(void) { return xla_test_bs_bytes; }
void xla_test_batch_state_reset_counters(void) {
  xla_test_bs_allocs = 0;
  xla_test_bs_bytes = 0;
}
uint64_t xla_test_batch_kv_host_bytes(void) { return xla_test_bk_host_bytes; }
uint64_t xla_test_batch_kv_h2d_bytes(void) { return xla_test_bk_h2d_bytes; }
void xla_test_batch_kv_reset_counters(void) {
  xla_test_bk_host_bytes = 0;
  xla_test_bk_h2d_bytes = 0;
}

// Mode 1 fails after the first transfer (K, or the first pure-SSM state).
// Mode 2 fails after the first state transfer, after both KV writes in a hybrid.
// Expose validity so device tests can prove both torn-store boundaries reject.
void xla_test_set_slot_store_failure(xla_ctx* c, int32_t fail) {
  if (c) c->rg_fail_slot_store = fail == 2 ? 2 : (fail ? 1 : 0);
}

void xla_test_set_decode_failure(xla_ctx* c, int32_t rc) {
  if (c) c->rg_decode_failure = rc;
}

int32_t xla_test_slot_valid(const xla_ctx* c, int32_t slot) {
  if (!c || !c->rg_valid || slot < 0 || slot >= c->rg_bsz) return -1;
  return c->rg_valid[slot] ? 1 : 0;
}

// Instrumentation for the resident-weight upload path (issue #2961). A base
// context uploads every weight spec exactly once; a capacity bucket shares the
// base's views and uploads nothing. These counters make both claims assertable
// from a device test.
static uint64_t xla_test_weight_upload_calls = 0;
static uint64_t xla_test_weight_upload_bytes = 0;

uint64_t xla_test_weight_upload_calls_get(void) {
  return xla_test_weight_upload_calls;
}
uint64_t xla_test_weight_upload_bytes_get(void) {
  return xla_test_weight_upload_bytes;
}
void xla_test_weight_upload_reset(void) {
  xla_test_weight_upload_calls = 0;
  xla_test_weight_upload_bytes = 0;
}

// Instrumentation for the per-decode-step staging path (issue #3028). A second
// decode step must not allocate any input or readback buffer once the
// persistent scalars exist, so a device test asserts both counters.
static uint64_t xla_test_decode_scalar_alloc_calls = 0;
static uint64_t xla_test_decode_d2d_readbacks = 0;

uint64_t xla_test_decode_scalar_alloc_calls_get(void) {
  return xla_test_decode_scalar_alloc_calls;
}
uint64_t xla_test_decode_d2d_readbacks_get(void) {
  return xla_test_decode_d2d_readbacks;
}
int32_t xla_test_decode_step_scalars_state(const xla_ctx* c) {
  return c ? c->step_scalars_state : -1;
}
// Issue #3060: whether this context's decode graph exports the scalar-input
// marker and therefore takes token/pos/cache_len as ABI-level `i32` values.
int32_t xla_test_decode_scalar_inputs(const xla_ctx* c) {
  return c ? c->scalar_inputs : 0;
}
void xla_test_decode_counters_reset(void) {
  xla_test_decode_scalar_alloc_calls = 0;
  xla_test_decode_d2d_readbacks = 0;
}
// Force the next step onto the per-step allocation path (and keep it there), so
// a device test can prove the fallback still decodes identically.
void xla_test_force_step_scalars_unsupported(xla_ctx* c, int32_t unsupported) {
  if (!c) return;
  if (unsupported) {
    xla_release_step_scalars(c);
    c->step_scalars_state = -1;
  } else {
    c->step_scalars_state = 0;
  }
}
// Issue #3339: the single-sequence state handoff. -1 when the context threads
// no state, else whether the state is present (bit 0) and whether a decode
// still has to import it into the decode globals (bit 1).
int32_t xla_test_state_status(const xla_ctx* c) {
  if (!c || c->n_state == 0) return -1;
  return (c->sscache[0] ? 1 : 0) | (c->state_import_pending ? 2 : 0);
}
// Make every later zero-state preparation fail until cleared.
void xla_test_set_state_zero_failure(xla_ctx* c, int32_t fail) {
  if (c) c->fail_state_zero = fail ? 1 : 0;
}
#endif

static int32_t xla_argmax_f32(const float* v, int32_t n) {
  int32_t best = 0;
  float bv = v[0];
  for (int32_t i = 1; i < n; i++) {
    if (v[i] > bv) {
      bv = v[i];
      best = i;
    }
  }
  return best;
}

// Read the next token from a model output buffer view, auto-detecting the
// sampling mode: a scalar i32 is an on-device argmax result (the Phase 2b
// pattern, 4-byte readback); a [V] f32 vector is raw logits, argmaxed on the
// host. The same shim therefore drives both the logits-returning and the
// on-device-argmax vmfbs.
static iree_status_t xla_read_token(xla_ctx* c, iree_hal_buffer_view_t* out,
                                    int32_t* out_token) {
  iree_host_size_t n = iree_hal_buffer_view_element_count(out);
  iree_hal_element_type_t et = iree_hal_buffer_view_element_type(out);
  if (n == 1 && et == IREE_HAL_ELEMENT_TYPE_INT_32) {
    int32_t tok = 0;
    IREE_RETURN_IF_ERROR(iree_hal_device_transfer_d2h(
        c->device, iree_hal_buffer_view_buffer(out), 0, &tok, sizeof(int32_t),
        IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()));
    *out_token = tok;
    return iree_ok_status();
  }
  float* host = (float*)malloc(n * sizeof(float));
  if (!host) return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
  iree_status_t s = iree_hal_device_transfer_d2h(
      c->device, iree_hal_buffer_view_buffer(out), 0, host, n * sizeof(float),
      IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout());
  if (iree_status_is_ok(s)) *out_token = xla_argmax_f32(host, (int32_t)n);
  free(host);
  return s;
}

// Single-sequence decode readback (#3028). A scalar i32 output is copied
// device-to-device into the persistent, already-mapped slot instead of paying
// the host staging allocation and pinned free that `transfer_d2h` performs per
// call. Any other output shape (the logits-returning vmfbs) and every context
// without the persistent scalars fall back to `xla_read_token`. Only the decode
// step uses this; prefill and ragged decode keep the plain readback.
static iree_status_t xla_read_token_decode(xla_ctx* c,
                                           iree_hal_buffer_view_t* out,
                                           int32_t* out_token) {
  if (c->step_scalars_state != 1 || !c->decode_result) {
    return xla_read_token(c, out, out_token);
  }
  if (iree_hal_buffer_view_element_count(out) != 1 ||
      iree_hal_buffer_view_element_type(out) != IREE_HAL_ELEMENT_TYPE_INT_32) {
    return xla_read_token(c, out, out_token);
  }
  IREE_RETURN_IF_ERROR(iree_hal_device_transfer_d2d(
      c->device, iree_hal_buffer_view_buffer(out), 0,
      iree_hal_buffer_view_buffer(c->decode_result), 0, sizeof(int32_t),
      IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()));
#ifdef MLXCEL_XLA_TEST_SUPPORT
  xla_test_decode_d2d_readbacks++;
#endif
  *out_token = *(const int32_t*)c->decode_result_map.contents.data;
  return iree_ok_status();
}

// Batched output readback (ragged decode): a [B] i32 buffer is an on-device
// per-row argmax (4*B-byte readback); a [B, V] f32 buffer is raw logits,
// argmaxed per row on the host. Fills out_tokens[0..bsz].
// Copy a model output's f32 logits to a host buffer (#449 M3 Stage 2d sampling).
// The ragged engine reads back the full per-row logit distribution and samples on
// the host (temperature / top-k / top-p), versus the on-device argmax variant
// that returns token ids. `count` is the expected element count (`[V]` for prefill,
// `[B*V]` for ragged decode).
static iree_status_t xla_read_logits(xla_ctx* c, iree_hal_buffer_view_t* out,
                                     float* host, iree_host_size_t count) {
  // The transfer below is sized in f32 elements, so a bundle that returned f16
  // (or an i32 argmax row) with a matching element count would be reinterpreted
  // as f32. Match `xla_validate_kv_pair`'s rigor instead of trusting the count.
  if (!out ||
      iree_hal_buffer_view_element_count(out) != count ||
      iree_hal_buffer_view_element_type(out) != IREE_HAL_ELEMENT_TYPE_FLOAT_32 ||
      iree_hal_buffer_view_encoding_type(out) !=
          IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "logits buffer is not a dense f32 buffer of the expected element count");
  }
  return iree_hal_device_transfer_d2h(
      c->device, iree_hal_buffer_view_buffer(out), 0, host,
      count * sizeof(float), IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
      iree_infinite_timeout());
}

static int xla_validate_kv_pair(xla_ctx* c, iree_hal_buffer_view_t* kc,
                                iree_hal_buffer_view_t* vc,
                                iree_host_size_t rank,
                                iree_host_size_t context_axis);

// Diagnostics-only readback of one compact K/V slice per decoder layer.
//
// The normal prefill graph already returns the complete rank-4 caches
// [rows, sequence, kv_heads, head_dim]. Reading the final effective prompt
// position, head zero, and a caller-bounded prefix of head_dim lets the LLaVA
// reference harness compare every layer without compiling a second decoder or
// copying the full caches to host. Production callers pass kv_width=0 and never
// enter this branch.
//
// `slot` is -1 for a rank-4 prefill result, else the batch slot of the rank-5
// [slots, rows, sequence, kv_heads, head_dim] cache to read.
// `layer_rows[model_layers]` names the cache row each decoder layer reads: its
// own, or its donor's when the layer shares K/V and owns no row (issue #4248).
static int xla_read_selected_kv(xla_ctx* c, iree_hal_buffer_view_t* kc,
                                iree_hal_buffer_view_t* vc, int32_t slot,
                                const int32_t* layer_rows, int32_t real_len,
                                int32_t kv_width, float* out_kv) {
  if (kv_width == 0 && out_kv == NULL) return 0;
  if (kv_width <= 0 || !out_kv || !layer_rows || real_len <= 0 ||
      real_len > c->context_capacity) {
    fprintf(stderr, "xla_iree: invalid selected KV diagnostic contract\n");
    return 1;
  }
  iree_host_size_t axis = slot < 0 ? 0 : 1;
  if (xla_validate_kv_pair(c, kc, vc, 4 + axis, 1 + axis) != 0) return 1;
  iree_hal_dim_t slots = slot < 0 ? 1 : iree_hal_buffer_view_shape_dim(kc, 0);
  iree_hal_dim_t rows = iree_hal_buffer_view_shape_dim(kc, axis);
  iree_hal_dim_t sequence = iree_hal_buffer_view_shape_dim(kc, axis + 1);
  iree_hal_dim_t kv_heads = iree_hal_buffer_view_shape_dim(kc, axis + 2);
  iree_hal_dim_t head_dim = iree_hal_buffer_view_shape_dim(kc, axis + 3);
  iree_hal_dim_t first_row = slot < 0 ? 0 : (iree_hal_dim_t)slot * rows;
  if ((slot >= 0 && (iree_hal_dim_t)slot >= slots) || rows <= 0 ||
      kv_heads <= 0 || (iree_hal_dim_t)kv_width > head_dim) {
    fprintf(stderr,
            "xla_iree: selected KV dimensions disagree with runtime "
            "(slot=%d slots=%lld rows=%lld sequence=%lld heads=%lld "
            "head_dim=%lld width=%d)\n",
            slot, (long long)slots, (long long)rows, (long long)sequence,
            (long long)kv_heads, (long long)head_dim, kv_width);
    return 1;
  }

  iree_hal_buffer_t* buffers[2] = {
      iree_hal_buffer_view_buffer(kc),
      iree_hal_buffer_view_buffer(vc),
  };
  for (int32_t layer = 0; layer < c->model_layers; ++layer) {
    if (layer_rows[layer] < 0 || (iree_hal_dim_t)layer_rows[layer] >= rows) {
      fprintf(stderr,
              "xla_iree: selected KV layer %d maps to cache row %d of %lld\n",
              layer, layer_rows[layer], (long long)rows);
      return 1;
    }
    uint64_t element_offset =
        (uint64_t)first_row + (uint64_t)layer_rows[layer];
    if (element_offset > UINT64_MAX / (uint64_t)sequence) {
      fprintf(stderr, "xla_iree: selected KV layer offset overflowed\n");
      return 1;
    }
    element_offset *= (uint64_t)sequence;
    if (element_offset > UINT64_MAX - (uint64_t)(real_len - 1)) {
      fprintf(stderr, "xla_iree: selected KV position offset overflowed\n");
      return 1;
    }
    element_offset += (uint64_t)(real_len - 1);
    if (element_offset > UINT64_MAX / (uint64_t)kv_heads) {
      fprintf(stderr, "xla_iree: selected KV head offset overflowed\n");
      return 1;
    }
    element_offset *= (uint64_t)kv_heads;
    if (element_offset > UINT64_MAX / (uint64_t)head_dim) {
      fprintf(stderr, "xla_iree: selected KV dimension offset overflowed\n");
      return 1;
    }
    element_offset *= (uint64_t)head_dim;
    if (element_offset > UINT64_MAX / sizeof(float)) {
      fprintf(stderr, "xla_iree: selected KV byte offset overflowed\n");
      return 1;
    }
    iree_device_size_t byte_offset =
        (iree_device_size_t)(element_offset * sizeof(float));
    for (int32_t kind = 0; kind < 2; ++kind) {
      float* destination =
          out_kv + (((size_t)layer * 2u + (size_t)kind) * (size_t)kv_width);
      iree_status_t status = iree_hal_device_transfer_d2h(
          c->device, buffers[kind], byte_offset, destination,
          (iree_device_size_t)kv_width * sizeof(float),
          IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout());
      if (!iree_status_is_ok(status)) {
        int code = (int)iree_status_code(status);
        fprintf(stderr,
                "xla_iree: selected KV d2h failed at layer=%d kind=%d "
                "(status %d):\n",
                layer, kind, code);
        iree_status_fprint(stderr, status);
        iree_status_ignore(status);
        return code ? code : 1;
      }
    }
  }
  return 0;
}

// Allocate a resident device buffer view of the given shape/elt and copy bytes.
static iree_status_t xla_alloc_bv(xla_ctx* c, iree_host_size_t rank,
                                  const iree_hal_dim_t* shape,
                                  iree_hal_element_type_t elt, const void* data,
                                  iree_host_size_t nbytes,
                                  iree_hal_buffer_view_t** out) {
#ifdef MLXCEL_XLA_TEST_SUPPORT
  if (xla_test_bk_window && data && nbytes > 0) {
    // Every byte here is one host-resident copy plus one host-to-device
    // upload; the batch-KV path must report neither (issue #2923).
    xla_test_bk_host_bytes += (uint64_t)nbytes;
    xla_test_bk_h2d_bytes += (uint64_t)nbytes;
  }
#endif
  return iree_hal_buffer_view_allocate_buffer_copy(
      c->device, c->allocator, rank, shape, elt,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, kDeviceLocalParams,
      iree_make_const_byte_span(data, nbytes), out);
}

// Host-local, device-visible, host-coherent page-locked scalars. Allocated and
// mapped once per context; the decode loop writes a few bytes in place instead
// of paying a pinned hipHostMalloc/hipHostFree pair per step (#3028).
static const iree_hal_buffer_params_t kStepScalarParams = {
    .type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
            IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE |
            IREE_HAL_MEMORY_TYPE_HOST_COHERENT,
    .access = IREE_HAL_MEMORY_ACCESS_ALL,
    .usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING |
             IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT,
};

// The readback slot is the device's write target and the host's read source, so
// it uses the cached download heap instead of the write-combined upload heap:
// a CPU read of write-combined memory bypasses the cache.
static const iree_hal_buffer_params_t kStepResultParams = {
    .type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
            IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE |
            IREE_HAL_MEMORY_TYPE_HOST_COHERENT |
            IREE_HAL_MEMORY_TYPE_HOST_CACHED,
    .access = IREE_HAL_MEMORY_ACCESS_ALL,
    .usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING |
             IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT,
};

static iree_status_t xla_alloc_step_scalar(
    xla_ctx* c, const iree_hal_buffer_params_t* params,
    iree_host_size_t rank, const iree_hal_dim_t* shape,
    iree_host_size_t nbytes, iree_hal_buffer_view_t** out_view,
    iree_hal_buffer_mapping_t* out_map) {
  IREE_RETURN_IF_ERROR(iree_hal_buffer_view_allocate_buffer_copy(
      c->device, c->allocator, rank, shape, IREE_HAL_ELEMENT_TYPE_INT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, *params,
      iree_const_byte_span_empty(), out_view));
  iree_status_t status = iree_hal_buffer_map_range(
      iree_hal_buffer_view_buffer(*out_view), IREE_HAL_MAPPING_MODE_PERSISTENT,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE, 0, nbytes,
      out_map);
  if (!iree_status_is_ok(status)) {
    iree_hal_buffer_view_release(*out_view);
    *out_view = NULL;
  }
  return status;
}

static void xla_release_step_scalars(xla_ctx* c) {
  iree_hal_buffer_mapping_t* maps[4] = {
      &c->step_token_map, &c->step_pos_map, &c->step_len_map,
      &c->decode_result_map};
  iree_hal_buffer_view_t** views[4] = {
      &c->step_token, &c->step_pos, &c->step_len, &c->decode_result};
  for (int i = 0; i < 4; i++) {
    if (*views[i]) {
      iree_hal_buffer_unmap_range(maps[i]);
      iree_hal_buffer_view_release(*views[i]);
      *views[i] = NULL;
    }
  }
  c->step_scalars_state = 0;
}

// Allocate the persistent decode scalars on first use. Returns the state: 1
// when reuse is active, -1 when the device cannot serve the host-local,
// device-visible heap (the caller keeps today's per-step allocation path).
static int32_t xla_step_scalars_ensure(xla_ctx* c, int32_t position_count) {
  if (c->step_scalars_state != 0) {
    // A context has one fixed position mode, so the shape can only disagree
    // with a direct C caller that switched modes on it; use the per-step path.
    if (c->step_scalars_state == 1 &&
        c->step_position_count != position_count) {
      return -1;
    }
    return c->step_scalars_state;
  }
  c->step_scalars_state = -1;
  iree_hal_dim_t pos_shape[1] = {3};
  iree_status_t status = xla_alloc_step_scalar(
      c, &kStepScalarParams, 0, NULL, sizeof(int32_t), &c->step_token,
      &c->step_token_map);
  if (iree_status_is_ok(status)) {
    status = xla_alloc_step_scalar(c, &kStepScalarParams, 0, NULL,
                                   sizeof(int32_t), &c->step_len,
                                   &c->step_len_map);
  }
  if (iree_status_is_ok(status)) {
    status = xla_alloc_step_scalar(
        c, &kStepScalarParams, position_count > 1 ? 1 : 0,
        position_count > 1 ? pos_shape : NULL,
        (iree_host_size_t)position_count * sizeof(int32_t), &c->step_pos,
        &c->step_pos_map);
  }
  if (iree_status_is_ok(status)) {
    status = xla_alloc_step_scalar(c, &kStepResultParams, 0, NULL,
                                   sizeof(int32_t), &c->decode_result,
                                   &c->decode_result_map);
  }
  if (!iree_status_is_ok(status)) {
    // Degrade to the per-step allocation path, but say so once: a driver that
    // cannot serve this heap is worth seeing in a log.
    fprintf(stderr,
            "xla_iree: persistent decode scalars unavailable, using per-step "
            "allocations (status %d):\n",
            iree_status_code(status));
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    xla_release_step_scalars(c);
    return -1;
  }
  c->step_position_count = position_count;
  c->step_scalars_state = 1;
  return 1;
}

// Zero a device-local buffer with a queue-ordered device fill and wait for it,
// so the caller never needs a host mirror of the buffer.
static iree_status_t xla_zero_fill_device(xla_ctx* c, iree_hal_buffer_t* buffer,
                                          iree_device_size_t bytes) {
  iree_hal_semaphore_t* fence = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(
      c->device, IREE_HAL_QUEUE_AFFINITY_ANY, 0ull,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &fence));
  uint64_t signal_value = 1ull;
  iree_hal_semaphore_list_t signal_list = {
      .count = 1, .semaphores = &fence, .payload_values = &signal_value};
  // A 4-byte zero pattern is the natural f32 fill and a legal HAL pattern
  // length (1, 2, 4 or 8 bytes).
  uint32_t zero = 0;
  iree_status_t status = iree_hal_device_queue_fill(
      c->device, IREE_HAL_QUEUE_AFFINITY_ANY,
      iree_hal_semaphore_list_empty(), signal_list, buffer, 0, bytes, &zero,
      sizeof(zero), IREE_HAL_FILL_FLAG_NONE);
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_wait(fence, signal_value,
                                     iree_infinite_timeout(),
                                     IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree_hal_semaphore_release(fence);
  return status;
}

// Allocate a zeroed device-local buffer view without a host mirror. The fill is
// awaited before the view is published, so no un-awaited fill can escape.
static iree_status_t xla_alloc_zeroed_bv(xla_ctx* c, iree_host_size_t rank,
                                         const iree_hal_dim_t* shape,
                                         iree_hal_element_type_t elt,
                                         iree_device_size_t nbytes,
                                         iree_hal_buffer_view_t** out) {
  iree_hal_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_allocator_allocate_buffer(
      c->allocator, kDeviceLocalParams, nbytes, &buffer));
  iree_status_t status = xla_zero_fill_device(c, buffer, nbytes);
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_view_create(
        buffer, rank, shape, elt, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
        iree_runtime_instance_host_allocator(c->instance), out);
  }
  iree_hal_buffer_release(buffer);
  return status;
}

// ---------------------------------------------------------------------------
// Threaded recurrent state (epic #564, issue #3339)
// ---------------------------------------------------------------------------

static void xla_drop_state(xla_ctx* c);

// Mark batch slot `slot` invalid, so the ragged decode refuses it as an active
// row until a slot store completes again. A no-op for an out-of-range slot or
// before the first reset allocated the flags.
static void xla_invalidate_slot(xla_ctx* c, int32_t slot) {
  if (c && c->rg_valid && slot >= 0 && slot < c->rg_bsz) c->rg_valid[slot] = 0;
}

// Refuse an entry point that threads only the KV cache on a bundle that threads
// recurrent state, or has no KV at all. The embeddings and diagnostics prefills
// have no state contract: on an attention-free model they have no cache to
// fill, and on a hybrid (KV plus state) they would adopt a new KV next to the
// previous request's state. The token prefills, the slot prefill and the
// ragged decode thread the state (issues #3339, #3340). A refusal drops the
// current sequence's state and invalidates `slot` (-1 for none), so neither a
// decode nor a batch row can continue the request before it.
static int xla_require_kv(xla_ctx* c, const char* caller, int32_t slot) {
  if (c && c->has_kv && c->n_state == 0) return 0;
  fprintf(stderr,
          "%s: this bundle threads recurrent state or has no KV cache; only "
          "the token prefills and the decodes thread recurrent state\n",
          caller);
  if (c) {
    xla_drop_state(c);
    xla_invalidate_slot(c, slot);
  }
  return 1;
}

// Element count of one validated state tensor. `xla_set_state_contract` has
// already bounded the product, so this cannot overflow.
static iree_host_size_t xla_state_elements(const xla_state_desc* d) {
  iree_host_size_t n = 1;
  for (int32_t a = 0; a < d->rank; ++a) n *= (iree_host_size_t)d->dims[a];
  return n;
}

// Record and validate the state shapes `xla_llama_create` received. `elems`
// uses the weight dtype codes; only 0 (f32) is a state element type today.
static iree_status_t xla_set_state_contract(xla_ctx* c, int32_t has_kv,
                                            int32_t n_state,
                                            const int32_t* ranks,
                                            const int64_t* dims,
                                            const int32_t* elems) {
  if (has_kv != 0 && has_kv != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "has_kv must be 0 or 1, got %d", has_kv);
  }
  if (n_state < 0 || n_state > XLA_MAX_STATE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "n_state=%d outside [0, %d]", n_state,
                            XLA_MAX_STATE);
  }
  if (!has_kv && n_state == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "a bundle without a KV cache must thread recurrent state");
  }
  if (n_state > 0 && (!ranks || !dims || !elems)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "state ranks, dims and elems are required");
  }
  size_t offset = 0;
  for (int32_t i = 0; i < n_state; ++i) {
    xla_state_desc* d = &c->state_desc[i];
    if (ranks[i] < 1 || ranks[i] > XLA_MAX_STATE_RANK) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "state %d rank %d outside [1, %d]", i, ranks[i],
                              XLA_MAX_STATE_RANK);
    }
    if (elems[i] != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "state %d element code %d is not f32 (0)", i,
                              elems[i]);
    }
    d->rank = ranks[i];
    d->elem = IREE_HAL_ELEMENT_TYPE_FLOAT_32;
    iree_device_size_t bytes = sizeof(float);
    for (int32_t a = 0; a < d->rank; ++a) {
      int64_t dim = dims[offset + (size_t)a];
      if (dim <= 0 || (uint64_t)dim > IREE_DEVICE_SIZE_MAX / bytes ||
          (uint64_t)dim > SIZE_MAX / bytes) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "state %d axis %d=%lld is not a positive "
                                "dimension within the byte budget",
                                i, a, (long long)dim);
      }
      d->dims[a] = dim;
      bytes *= (iree_device_size_t)dim;
    }
    offset += (size_t)d->rank;
  }
  c->has_kv = has_kv;
  c->n_state = n_state;
  return iree_ok_status();
}

// Whether `bv` is a dense row-major buffer with exactly state `i`'s shape and
// element type.
static int xla_validate_state(const xla_ctx* c, int32_t i,
                              iree_hal_buffer_view_t* bv) {
  const xla_state_desc* d = &c->state_desc[i];
  if (!bv || iree_hal_buffer_view_shape_rank(bv) != (iree_host_size_t)d->rank ||
      iree_hal_buffer_view_element_type(bv) != d->elem ||
      iree_hal_buffer_view_encoding_type(bv) !=
          IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR) {
    fprintf(stderr,
            "xla_iree: state result %d is not a dense rank-%d f32 buffer\n", i,
            d->rank);
    return 1;
  }
  for (int32_t a = 0; a < d->rank; ++a) {
    iree_hal_dim_t got = iree_hal_buffer_view_shape_dim(bv, (iree_host_size_t)a);
    if ((int64_t)got != d->dims[a]) {
      fprintf(stderr,
              "xla_iree: state result %d axis %d is %lld, the bundle declared "
              "%lld\n",
              i, a, (long long)got, (long long)d->dims[a]);
      return 1;
    }
  }
  return 0;
}

// Make every `state_zero[i]` a zeroed device buffer: allocated on first use,
// re-zeroed on the device afterwards, so a fresh sequence never starts from
// bytes a previous request could have left behind.
static iree_status_t xla_state_zero_ensure(xla_ctx* c) {
  if (c->fail_state_zero) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "test hook: zero-state preparation forced to fail");
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    const xla_state_desc* d = &c->state_desc[i];
    iree_device_size_t bytes =
        (iree_device_size_t)xla_state_elements(d) * sizeof(float);
    if (c->state_zero[i]) {
      IREE_RETURN_IF_ERROR(xla_zero_fill_device(
          c, iree_hal_buffer_view_buffer(c->state_zero[i]), bytes));
      continue;
    }
    iree_hal_dim_t shape[XLA_MAX_STATE_RANK];
    for (int32_t a = 0; a < d->rank; ++a) shape[a] = (iree_hal_dim_t)d->dims[a];
    IREE_RETURN_IF_ERROR(xla_alloc_zeroed_bv(c, (iree_host_size_t)d->rank,
                                             shape, d->elem, bytes,
                                             &c->state_zero[i]));
  }
  return iree_ok_status();
}

// Forget the current sequence's state (a failed or refused recurrent prefill),
// so a decode refuses until a prefill or a state reset succeeds instead of
// continuing the previous request.
static void xla_drop_state(xla_ctx* c) {
  for (int32_t i = 0; i < c->n_state; ++i) {
    if (c->sscache[i]) iree_hal_buffer_view_release(c->sscache[i]);
    c->sscache[i] = NULL;
  }
  c->state_import_pending = 0;
}

// Forget the current sequence's state before a new request runs (issue #3339).
// The Rust engine calls it at the start of every prefill, so a request that is
// refused before it reaches the shim (an oversized prompt, a bad prepared
// payload) cannot leave the previous request's state for a decode to continue.
// A no-op for a context without recurrent state.
void xla_llama_state_drop(xla_ctx* c) {
  if (c) xla_drop_state(c);
}

#ifdef MLXCEL_XLA_TEST_SUPPORT
// Issue #3339: whether `xla_require_kv` admits a context with this KV/state
// layout, without a device or a bundle.
int32_t xla_test_require_kv(int32_t has_kv, int32_t n_state) {
  if (n_state < 0 || n_state > XLA_MAX_STATE) return -1;
  xla_ctx* c = (xla_ctx*)calloc(1, sizeof(xla_ctx));
  if (!c) return -1;
  c->has_kv = has_kv;
  c->n_state = n_state;
  int32_t refused = xla_require_kv(c, "xla_test_require_kv", -1);
  free(c);
  return refused;
}
#endif

// Release the per-slot `[B, ...dims]` state set (issue #3340).
static void xla_release_batch_state(xla_ctx* c) {
  for (int32_t i = 0; i < XLA_MAX_STATE; ++i) {
    if (c->sscache_b[i]) iree_hal_buffer_view_release(c->sscache_b[i]);
    c->sscache_b[i] = NULL;
  }
}

static void xla_release_state(xla_ctx* c) {
  for (int32_t i = 0; i < XLA_MAX_STATE; ++i) {
    if (c->sscache[i]) iree_hal_buffer_view_release(c->sscache[i]);
    if (c->state_zero[i]) iree_hal_buffer_view_release(c->state_zero[i]);
    c->sscache[i] = NULL;
    c->state_zero[i] = NULL;
  }
  c->state_import_pending = 0;
  xla_release_batch_state(c);
}

// Byte length of one sequence's row of state tensor `i`.
static iree_device_size_t xla_state_row_bytes(const xla_ctx* c, int32_t i) {
  return (iree_device_size_t)xla_state_elements(&c->state_desc[i]) *
         sizeof(float);
}

// Ensure every per-slot state tensor exists as a zeroed `[rg_bsz, ...dims]`
// device buffer, mirroring `xla_ensure_batch_kv`: allocated on the first slot
// store after a reset, with a device fill rather than a host mirror. Either
// the whole set exists afterwards or none of it does. A no-op without state.
static iree_status_t xla_ensure_batch_state(xla_ctx* c) {
  if (c->n_state == 0 || c->sscache_b[0]) return iree_ok_status();
  if (c->rg_bsz <= 0) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "per-slot state needs a ragged reset first");
  }
  iree_status_t status = iree_ok_status();
  uint64_t total = 0;
  for (int32_t i = 0; i < c->n_state && iree_status_is_ok(status); ++i) {
    const xla_state_desc* d = &c->state_desc[i];
    iree_device_size_t row = xla_state_row_bytes(c, i);
    if ((iree_device_size_t)c->rg_bsz > IREE_DEVICE_SIZE_MAX / row ||
        (iree_host_size_t)c->rg_bsz > SIZE_MAX / (iree_host_size_t)row) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "per-slot state %d byte count overflowed", i);
      break;
    }
    iree_device_size_t bytes = (iree_device_size_t)c->rg_bsz * row;
    iree_hal_dim_t shape[XLA_MAX_STATE_RANK + 1];
    shape[0] = (iree_hal_dim_t)c->rg_bsz;
    for (int32_t a = 0; a < d->rank; ++a) {
      shape[a + 1] = (iree_hal_dim_t)d->dims[a];
    }
    status = xla_alloc_zeroed_bv(c, (iree_host_size_t)d->rank + 1, shape,
                                 d->elem, bytes, &c->sscache_b[i]);
    total += (uint64_t)bytes;
  }
  if (!iree_status_is_ok(status)) {
    xla_release_batch_state(c);
    return status;
  }
#ifdef MLXCEL_XLA_TEST_SUPPORT
  xla_test_bs_allocs += 1;
  xla_test_bs_bytes += total;
#else
  (void)total;
#endif
  return iree_ok_status();
}

// Whether `bv` is a dense row-major `[rg_bsz, ...dims]` buffer of state `i`,
// the per-slot shape the ragged decode takes and returns.
static int xla_validate_batch_state(const xla_ctx* c, int32_t i,
                                    iree_hal_buffer_view_t* bv) {
  const xla_state_desc* d = &c->state_desc[i];
  if (!bv ||
      iree_hal_buffer_view_shape_rank(bv) != (iree_host_size_t)d->rank + 1 ||
      iree_hal_buffer_view_element_type(bv) != d->elem ||
      iree_hal_buffer_view_encoding_type(bv) !=
          IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR ||
      iree_hal_buffer_view_shape_dim(bv, 0) != (iree_hal_dim_t)c->rg_bsz) {
    fprintf(stderr,
            "xla_iree: per-slot state result %d is not a dense [%d, ...] f32 "
            "buffer of rank %d\n",
            i, c->rg_bsz, d->rank + 1);
    return 1;
  }
  for (int32_t a = 0; a < d->rank; ++a) {
    iree_hal_dim_t got =
        iree_hal_buffer_view_shape_dim(bv, (iree_host_size_t)a + 1);
    if ((int64_t)got != d->dims[a]) {
      fprintf(stderr,
              "xla_iree: per-slot state result %d axis %d is %lld, the bundle "
              "declared %lld\n",
              i, a + 1, (long long)got, (long long)d->dims[a]);
      return 1;
    }
  }
  return 0;
}

// Seed the decode module's state globals from `sscache` (issue #3339). Runs
// once per prefill or state reset, never per step, so every decode after it
// advances the globals in place. The flag is cleared only after the import
// succeeded; a failed import leaves it set and the decode refuses to run.
static int xla_state_import_globals(xla_ctx* c) {
  if (c->n_state == 0 || !c->state_import_pending) return 0;
  iree_runtime_call_t call;
  iree_status_t status = iree_runtime_call_initialize_by_name(
      c->session, iree_make_cstring_view("decode_step.state_import"), &call);
  if (!iree_status_is_ok(status)) {
    fprintf(stderr, "xla_llama_decode: decode_step.state_import is missing\n");
    iree_status_ignore(status);
    return 1;
  }
  for (int32_t i = 0; i < c->n_state && iree_status_is_ok(status); ++i) {
    status = iree_runtime_call_inputs_push_back_buffer_view(&call, c->sscache[i]);
  }
  if (iree_status_is_ok(status)) status = iree_runtime_call_invoke(&call, 0);
  iree_runtime_call_deinitialize(&call);
  if (!iree_status_is_ok(status)) {
    fprintf(stderr,
            "xla_llama_decode: seeding the decode state globals from the "
            "prefill state failed:\n");
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    return 1;
  }
  c->state_import_pending = 0;
  return 0;
}

// Start a sequence from the zero state without running the prefill graph: the
// recurrent-model path for an empty prompt prefix, where a `real_len = 0`
// prefill would be refused. The next decode imports the zeros.
int xla_llama_state_reset(xla_ctx* c) {
  if (!c || c->n_state == 0) {
    fprintf(stderr, "xla_llama_state_reset: this bundle has no recurrent state\n");
    return 1;
  }
  iree_status_t status = xla_state_zero_ensure(c);
  if (!iree_status_is_ok(status)) {
    // Like a failed prefill: forget the previous request's state, so a decode
    // refuses instead of continuing it.
    fprintf(stderr, "xla_llama_state_reset: preparing the zero state failed:\n");
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    xla_drop_state(c);
    return 1;
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    iree_hal_buffer_view_retain(c->state_zero[i]);
    if (c->sscache[i]) iree_hal_buffer_view_release(c->sscache[i]);
    c->sscache[i] = c->state_zero[i];
  }
  c->state_import_pending = 1;
  return 0;
}

// Push the request-scoped Phi4MM adapter mode immediately after resident
// weights. Adapter-aware single-sequence graphs consume a scalar; ragged graphs
// consume one mode per row. Non-adapter bundles reject non-language modes.
static iree_status_t xla_push_adapter_modes(
    xla_ctx* c, iree_runtime_call_t* call, const int32_t* modes,
    int32_t count, bool vector, iree_hal_buffer_view_t** out) {
  *out = NULL;
  if (!modes || count <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "adapter mode payload is empty");
  }
  for (int32_t i = 0; i < count; ++i) {
    if (modes[i] < 0 || modes[i] > 2) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "adapter mode %d is outside 0..=2", modes[i]);
    }
    if (!c->has_adapter_modes && modes[i] != 0) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "non-language adapter mode supplied to an incompatible bundle");
    }
  }
  if (!c->has_adapter_modes) return iree_ok_status();
  iree_hal_dim_t shape[1] = {(iree_hal_dim_t)count};
  IREE_RETURN_IF_ERROR(xla_alloc_bv(
      c, vector ? 1 : 0, vector ? shape : NULL,
      IREE_HAL_ELEMENT_TYPE_INT_32, modes,
      (iree_host_size_t)count * sizeof(int32_t), out));
  iree_status_t s = iree_runtime_call_inputs_push_back_buffer_view(call, *out);
  if (!iree_status_is_ok(s)) {
    // The call did not take a reference, so the view is ours to release; the
    // caller releases `*out` on its cleanup path and must see NULL.
    iree_hal_buffer_view_release(*out);
    *out = NULL;
  }
  return s;
}

static int xla_validate_tensor_desc(const char* name,
                                    const xla_tensor_desc* desc,
                                    int32_t expected_dtype,
                                    int32_t expected_rank,
                                    const int64_t* expected_dims) {
  if (!desc || !desc->data || desc->dtype != expected_dtype ||
      desc->rank != expected_rank || expected_rank < 0 || expected_rank > 4) {
    fprintf(stderr,
            "xla_iree: invalid %s descriptor pointer/dtype/rank (want dtype=%d rank=%d)\n",
            name, expected_dtype, expected_rank);
    return 1;
  }
  size_t element_size = expected_dtype == 0 ? sizeof(float) : sizeof(int32_t);
  size_t elements = 1;
  for (int32_t axis = 0; axis < expected_rank; ++axis) {
    int64_t dim = desc->dims[axis];
    if (dim <= 0 || dim != expected_dims[axis] ||
        (size_t)dim > SIZE_MAX / elements) {
      fprintf(stderr,
              "xla_iree: invalid %s descriptor axis %d=%lld (want %lld)\n",
              name, axis, (long long)dim, (long long)expected_dims[axis]);
      return 1;
    }
    elements *= (size_t)dim;
  }
  if (elements > SIZE_MAX / element_size) {
    fprintf(stderr, "xla_iree: %s descriptor byte count overflowed\n", name);
    return 1;
  }
  size_t expected_bytes = elements * element_size;
  if (desc->byte_length != expected_bytes) {
    fprintf(stderr,
            "xla_iree: invalid %s descriptor byte_length=%zu (want %zu)\n",
            name, desc->byte_length, expected_bytes);
    return 1;
  }
  return 0;
}

// Reject any prefill position outside [0, context_capacity) before the graph
// runs (issue #2954). The emitted prefill graph indexes the
// [context_capacity, rot] RoPE table with the caller's values and clamps
// nothing, so an out-of-range value is an out-of-bounds device read rather than
// an error the graph can report. All `count` entries of every M-RoPE axis are
// checked, because the padded tail (real_len < count) reaches the same gather.
// `positions` is axis-major: `axis * count + index`.
static int xla_check_prefill_positions(const char* caller,
                                       const int32_t* positions, int32_t count,
                                       int32_t axes, int32_t context_capacity) {
  for (int32_t axis = 0; axis < axes; ++axis) {
    for (int32_t i = 0; i < count; ++i) {
      const int32_t value = positions[(size_t)axis * (size_t)count + (size_t)i];
      if (value < 0 || value >= context_capacity) {
        fprintf(stderr, "%s: position[axis=%d index=%d]=%d outside [0,%d)\n",
                caller, axis, i, value, context_capacity);
        return 1;
      }
    }
  }
  return 0;
}

static iree_status_t xla_alloc_desc_bv(xla_ctx* c,
                                       const xla_tensor_desc* desc,
                                       iree_hal_buffer_view_t** out) {
  iree_hal_dim_t shape[4];
  for (int32_t axis = 0; axis < desc->rank; ++axis) {
    shape[axis] = (iree_hal_dim_t)desc->dims[axis];
  }
  iree_hal_element_type_t element_type =
      desc->dtype == 0 ? IREE_HAL_ELEMENT_TYPE_FLOAT_32
                       : IREE_HAL_ELEMENT_TYPE_INT_32;
  return xla_alloc_bv(c, (iree_host_size_t)desc->rank, shape, element_type,
                      desc->data, (iree_host_size_t)desc->byte_length, out);
}

// Validate the static KV contract shared by the paired prefill/decode modules.
// `context_axis` is 1 for rank-4 [L,S,nkv,d] and 2 for rank-5 [B,L,S,nkv,d].
static int xla_validate_kv_pair(xla_ctx* c, iree_hal_buffer_view_t* kc,
                                iree_hal_buffer_view_t* vc,
                                iree_host_size_t rank,
                                iree_host_size_t context_axis) {
  if (!kc || !vc || iree_hal_buffer_view_shape_rank(kc) != rank ||
      iree_hal_buffer_view_shape_rank(vc) != rank ||
      iree_hal_buffer_view_element_type(kc) !=
          IREE_HAL_ELEMENT_TYPE_FLOAT_32 ||
      iree_hal_buffer_view_element_type(vc) !=
          IREE_HAL_ELEMENT_TYPE_FLOAT_32 ||
      iree_hal_buffer_view_encoding_type(kc) !=
          IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR ||
      iree_hal_buffer_view_encoding_type(vc) !=
          IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR) {
    fprintf(stderr,
            "xla_iree: expected matching dense-row-major rank-%zu f32 K/V buffers\n",
            (size_t)rank);
    return 1;
  }
  for (iree_host_size_t i = 0; i < rank; ++i) {
    iree_hal_dim_t kd = iree_hal_buffer_view_shape_dim(kc, i);
    iree_hal_dim_t vd = iree_hal_buffer_view_shape_dim(vc, i);
    if (kd != vd) {
      fprintf(stderr, "xla_iree: K/V shape mismatch at axis %zu (%lld vs %lld)\n",
              (size_t)i, (long long)kd, (long long)vd);
      return 1;
    }
  }
  iree_hal_dim_t actual =
      iree_hal_buffer_view_shape_dim(kc, context_axis);
  if (actual != (iree_hal_dim_t)c->context_capacity) {
    fprintf(stderr,
            "xla_iree: module KV context dimension %lld disagrees with configured context_capacity=%d\n",
            (long long)actual, c->context_capacity);
    return 1;
  }
  return 0;
}

// Append a bundle's modules to `c->session` and probe every entry point the
// configured shape requires. Shared by the owning create path and the bucket
// create path so a bucket cannot end up with a differently-validated session.
static iree_status_t xla_append_bundle(xla_ctx* c, const char* prefill_vmfb,
                                       const char* prefill_embeddings_vmfb,
                                       const char* prefill_embeddings_deepstack_vmfb,
                                       const char* decode_vmfb,
                                       const char* prefill_diagnostics_vmfb) {
  // All bundle members enter one session atomically. Their distinct names make
  // the calls "prefill.main", "prefill_embeddings.main", and
  // "decode_step.main".
  // issue #3339: a recurrent bundle has no embeddings prefill (that entry has
  // no state contract yet), so the module is optional exactly when the bundle
  // threads state; every attention-only bundle still requires it.
  // issue #4234: a kind-2 bundle has none either, and must not be given one.
  c->has_prefill_embeddings =
      prefill_embeddings_vmfb && prefill_embeddings_vmfb[0] != '\0';
  if (c->prefill_embeddings_kind == 2) {
    if (c->has_prefill_embeddings) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "a bundle whose per-layer inputs come from "
                              "token ids has no embeddings prefill module");
    }
  } else if (!c->has_prefill_embeddings && c->n_state == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the embeddings prefill module is required for a "
                            "bundle without recurrent state");
  }
  IREE_RETURN_IF_ERROR(iree_runtime_session_append_bytecode_module_from_file(
      c->session, prefill_vmfb));
  if (c->has_prefill_embeddings) {
    IREE_RETURN_IF_ERROR(iree_runtime_session_append_bytecode_module_from_file(
        c->session, prefill_embeddings_vmfb));
  }
  if (c->has_deepstack) {
    IREE_RETURN_IF_ERROR(iree_runtime_session_append_bytecode_module_from_file(
        c->session, prefill_embeddings_deepstack_vmfb));
  }
  IREE_RETURN_IF_ERROR(iree_runtime_session_append_bytecode_module_from_file(
      c->session, decode_vmfb));
  if (c->has_prefill_diagnostics) {
    IREE_RETURN_IF_ERROR(iree_runtime_session_append_bytecode_module_from_file(
        c->session, prefill_diagnostics_vmfb));
  }

  const char* embeddings_entry = c->prefill_embeddings_kind == 1
                                     ? "prefill_embeddings_ple.main"
                                     : "prefill_embeddings.main";
  // `decode_step.state_import` is not required here: only the single-sequence
  // decode has it, while the ragged decode of a recurrent bundle threads its
  // per-slot state as arguments (issue #3340). A single-sequence decode on a
  // bundle without it refuses at its first import instead.
  const char* required_entries[] = {
      "prefill.main", "decode_step.main",
      c->has_prefill_embeddings ? embeddings_entry : NULL};
  for (size_t i = 0; i < 3; ++i) {
    if (!required_entries[i]) continue;
    iree_runtime_call_t probe;
    IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
        c->session, iree_make_cstring_view(required_entries[i]), &probe));
    iree_runtime_call_deinitialize(&probe);
  }
  if (c->has_deepstack) {
    iree_runtime_call_t probe;
    IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
        c->session,
        iree_make_cstring_view("prefill_embeddings_deepstack.main"), &probe));
    iree_runtime_call_deinitialize(&probe);
  }
  if (c->has_prefill_diagnostics) {
    iree_runtime_call_t probe;
    const char* diagnostic_entry =
        c->has_deepstack
            ? "prefill_embeddings_deepstack_diagnostics.main"
            : "prefill_diagnostics.main";
    IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
        c->session, iree_make_cstring_view(diagnostic_entry), &probe));
    iree_runtime_call_deinitialize(&probe);
  }
  // issue #3043: a decode graph that keeps its KV cache in module globals
  // exports `decode_step.kv_import` to seed them from the prefill result. Its
  // absence (Gemma3n's fixed-schedule CUDA decode, an older compiled cache)
  // keeps the full-cache argument ABI, which still works unchanged.
  c->kv_globals = 0;
  c->kv_import_pending = 0;
  c->state_import_pending = 0;
  // issue #3060: a decode graph whose token/pos/cache_len are ABI-level `i32`
  // scalars exports `decode_step.scalar_inputs` as a no-op capability marker.
  // Probing it exactly like `kv_import` keeps an older compiled bundle on the
  // buffer-view path without versioning the bundle.
  c->scalar_inputs = 0;
  {
    iree_runtime_call_t probe;
    iree_status_t s = iree_runtime_call_initialize_by_name(
        c->session, iree_make_cstring_view("decode_step.scalar_inputs"), &probe);
    if (iree_status_is_ok(s)) {
      c->scalar_inputs = 1;
      iree_runtime_call_deinitialize(&probe);
    } else {
      iree_status_ignore(s);
    }
  }
  if (c->has_kv) {
    iree_runtime_call_t probe;
    iree_status_t s = iree_runtime_call_initialize_by_name(
        c->session, iree_make_cstring_view("decode_step.kv_import"), &probe);
    if (iree_status_is_ok(s)) {
      c->kv_globals = 1;
      iree_runtime_call_deinitialize(&probe);
    } else {
      iree_status_ignore(s);
    }
  }
  return iree_ok_status();
}

static iree_status_t xla_upload_one_weight_impl(
    xla_ctx* c, int32_t i, const void* weight_data, int32_t weight_dtype,
    int32_t weight_rank, const int64_t* weight_dims, const char* device_uri) {
  int32_t rank = weight_rank;
  iree_hal_dim_t shape[4];
  iree_host_size_t nelem = 1;
  for (int32_t d = 0; d < rank; d++) {
    iree_hal_dim_t dim = (iree_hal_dim_t)weight_dims[d];
    shape[d] = dim;
    nelem *= (iree_host_size_t)dim;
  }
  // issue #516 per-weight dtype: f32 (0, a widened / dequantized weight) or the
  // raw parts of an MLX-quantized projection, f16 (1) or bf16 (3, issue #603)
  // scales / biases, uint8 (4, issue #4249) mxfp4 scales or a packed U32 (2)
  // weight the graph dequantizes in place. The codes mirror `WDT_*` and `QuantScaleDtype::weight_dtype_code` in
  // the Rust loader.
  iree_hal_element_type_t elt;
  iree_host_size_t esize;
  switch (weight_dtype) {
    case 0:
      elt = IREE_HAL_ELEMENT_TYPE_FLOAT_32;
      esize = 4;
      break;
    case 1:
      elt = IREE_HAL_ELEMENT_TYPE_FLOAT_16;
      esize = 2;
      break;
    case 2:
      elt = IREE_HAL_ELEMENT_TYPE_UINT_32;
      esize = 4;
      break;
    case 3:
      elt = IREE_HAL_ELEMENT_TYPE_BFLOAT_16;
      esize = 2;
      break;
    case 4:
      elt = IREE_HAL_ELEMENT_TYPE_UINT_8;
      esize = 1;
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown weight dtype %d for weight %d",
                              weight_dtype, i);
  }
  if (c->weights[i]) {
    iree_hal_buffer_view_release(c->weights[i]);
    c->weights[i] = NULL;
  }
  iree_status_t status =
      xla_alloc_bv(c, (iree_host_size_t)rank, shape, elt, weight_data,
                   nelem * esize, &c->weights[i]);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(
        status, "[weight-upload] failed to allocate/upload weight %d on '%s'",
        i, device_uri ? device_uri : "device");
  }
  return iree_ok_status();
}

static iree_status_t xla_cuda_compute_capability_impl(int64_t* major,
                                                      int64_t* minor) {
  iree_runtime_instance_options_t options;
  iree_runtime_instance_options_initialize(&options);
  iree_runtime_instance_options_use_all_available_drivers(&options);
  iree_runtime_instance_t* instance = NULL;
  IREE_RETURN_IF_ERROR(iree_runtime_instance_create(
      &options, iree_allocator_system(), &instance));
  iree_hal_device_t* device = NULL;
  iree_status_t status = xla_open_device(instance, "cuda",
                                         /*local_task_workers=*/0, &device);
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_query_i64(device, IREE_SV("cuda.device"),
                                       IREE_SV("compute_capability_major"),
                                       major);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_query_i64(device, IREE_SV("cuda.device"),
                                       IREE_SV("compute_capability_minor"),
                                       minor);
  }
  iree_hal_device_release(device);
  iree_runtime_instance_release(instance);
  return status;
}

// Compute capability of the device the "cuda" URI opens, so the prefill can be
// compiled for the GPU that runs it (issue #4365). Asks IREE's own driver:
// mlxcel-core only knows the device in a build with its `cuda` feature, which
// an OpenXLA CUDA build does not need. Returns 0 on success, the IREE status
// code otherwise.
int32_t xla_cuda_compute_capability(int32_t* out_major, int32_t* out_minor) {
  int64_t major = 0;
  int64_t minor = 0;
  iree_status_t status = xla_cuda_compute_capability_impl(&major, &minor);
  if (!iree_status_is_ok(status)) {
    int32_t code = (int32_t)iree_status_code(status);
    fputs("xla_cuda_compute_capability failed: ", stderr);
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    return code;
  }
  *out_major = (int32_t)major;
  *out_minor = (int32_t)minor;
  return 0;
}

static iree_status_t xla_llama_create_impl(
    xla_ctx* c, const char* device_uri, const char* prefill_vmfb,
    const char* prefill_embeddings_vmfb,
    const char* prefill_embeddings_deepstack_vmfb, const char* decode_vmfb,
    const char* prefill_diagnostics_vmfb,
    uint64_t compatibility_fingerprint, int32_t n_weights,
    const void* const* weight_data,
    const int32_t* weight_dtypes, const int32_t* weight_ranks,
    const int64_t* weight_dims, int32_t context_capacity,
    int32_t hidden_size, int32_t position_mode,
    int32_t prefill_embeddings_kind,
    int32_t dense_ple_layers, int32_t dense_ple_hidden, int32_t model_layers,
    int32_t deepstack_layers, int32_t deepstack_visual_positions,
    const int32_t* deepstack_target_layers, int32_t local_task_workers,
    int32_t has_kv, int32_t n_state, const int32_t* state_ranks,
    const int64_t* state_dims, const int32_t* state_elems,
    uint64_t pool_bytes) {
  IREE_RETURN_IF_ERROR(xla_set_state_contract(c, has_kv, n_state, state_ranks,
                                              state_dims, state_elems));
  if (context_capacity <= 0 || hidden_size <= 0 ||
      compatibility_fingerprint == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "bundle fingerprint, context_capacity, and hidden_size must be positive");
  }
  if (position_mode != 0 && position_mode != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "position_mode must be 0 (1D) or 1 (M-RoPE 3D)");
  }
  if ((prefill_embeddings_kind != 0 && prefill_embeddings_kind != 1 &&
       prefill_embeddings_kind != 2) ||
      (prefill_embeddings_kind != 1 &&
       (dense_ple_layers != 0 || dense_ple_hidden != 0)) ||
      (prefill_embeddings_kind == 1 &&
       (dense_ple_layers <= 0 || dense_ple_hidden <= 0))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "invalid embeddings entry kind or dense PLE dimensions");
  }
  bool has_deepstack = prefill_embeddings_deepstack_vmfb &&
                       prefill_embeddings_deepstack_vmfb[0] != '\0';
  if (model_layers <= 0 ||
      (has_deepstack &&
       (prefill_embeddings_kind != 0 || deepstack_layers <= 0 ||
        deepstack_visual_positions <= 0 || !deepstack_target_layers)) ||
      (!has_deepstack &&
       (deepstack_layers != 0 || deepstack_visual_positions != 0 ||
        deepstack_target_layers != NULL))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid optional DeepStack bundle contract");
  }
  for (int32_t i = 0; i < deepstack_layers; ++i) {
    int32_t layer = deepstack_target_layers[i];
    if (layer < 0 || layer >= model_layers ||
        (i > 0 && layer <= deepstack_target_layers[i - 1])) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "DeepStack target layers must be sorted, unique, and in model bounds");
    }
  }
  c->n_weights = n_weights;
  c->context_capacity = context_capacity;
  c->hidden_size = hidden_size;
  c->position_mode = position_mode;
  c->compatibility_fingerprint = compatibility_fingerprint;
  c->prefill_embeddings_kind = prefill_embeddings_kind;
  c->dense_ple_layers = dense_ple_layers;
  c->dense_ple_hidden = dense_ple_hidden;
  c->model_layers = model_layers;
  c->deepstack_layers = deepstack_layers;
  c->deepstack_visual_positions = deepstack_visual_positions;
  c->has_deepstack = has_deepstack;
  if (has_deepstack) {
    c->deepstack_target_layers =
        (int32_t*)malloc((size_t)deepstack_layers * sizeof(int32_t));
    if (!c->deepstack_target_layers) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    memcpy(c->deepstack_target_layers, deepstack_target_layers,
           (size_t)deepstack_layers * sizeof(int32_t));
  }
  c->has_prefill_diagnostics =
      prefill_diagnostics_vmfb && prefill_diagnostics_vmfb[0] != '\0';

  iree_runtime_instance_options_t inst_opts;
  iree_runtime_instance_options_initialize(&inst_opts);
  // The unified runtime's register-all module owns both CUDA and local-task.
  // Pre-registering CUDA here makes register-all stop at the duplicate entry
  // before local-task is reached, which silently breaks CPU parity runs in a
  // CUDA-enabled build.
  iree_runtime_instance_options_use_all_available_drivers(&inst_opts);
  IREE_RETURN_IF_ERROR(iree_runtime_instance_create(
      &inst_opts, iree_allocator_system(), &c->instance));

  // local-task is built with an explicit executor (issue #2790) and CUDA with
  // a pool limit (issue #4469); every other driver comes from the registry.
  iree_status_t status = xla_open_model_device(
      c->instance, device_uri, local_task_workers, pool_bytes, &c->device);
  c->pool_keeps_memory = xla_device_keeps_pool_memory(device_uri, pool_bytes);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(
        status,
        "[runtime-init] failed to open IREE HAL device '%s' (check driver "
        "registration, vendor runtime libraries such as libamdhip64.so / "
        "libcuda.so.1, /dev/kfd + /dev/dri permissions, and visible-device "
        "environment variables)",
        device_uri);
  }

  iree_runtime_session_options_t sess_opts;
  iree_runtime_session_options_initialize(&sess_opts);
  IREE_RETURN_IF_ERROR(iree_runtime_session_create_with_device(
      c->instance, &sess_opts, c->device,
      iree_runtime_instance_host_allocator(c->instance), &c->session));

  status = xla_append_bundle(
      c, prefill_vmfb, prefill_embeddings_vmfb,
      prefill_embeddings_deepstack_vmfb, decode_vmfb, prefill_diagnostics_vmfb);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(
        status,
        "[module-load] failed to load compiled VMFB bundle on device '%s' "
        "(verify target architecture such as MLXCEL_XLA_ROCM_TARGET matches "
        "the host GPU ASIC)",
        device_uri);
  }

  c->allocator = iree_runtime_session_device_allocator(c->session);

  c->weights = (iree_hal_buffer_view_t**)calloc(
      (size_t)n_weights, sizeof(iree_hal_buffer_view_t*));
  if (!c->weights) return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
  if (weight_data != NULL) {
    for (int32_t i = 0; i < n_weights; i++) {
      status = xla_upload_one_weight_impl(
          c, i, weight_data[i], weight_dtypes[i], weight_ranks[i],
          &weight_dims[i * 4], device_uri);
      if (!iree_status_is_ok(status)) {
        return status;
      }
    }
  }
  return iree_ok_status();
}

int xla_llama_upload_weight(xla_ctx* c, int32_t i, const void* weight_data,
                            int32_t weight_dtype, int32_t weight_rank,
                            const int64_t* weight_dims) {
  if (!c || !c->weights || i < 0 || i >= c->n_weights || !weight_data ||
      weight_rank < 0 || weight_rank > 4 || !weight_dims) {
    return 1;
  }
  iree_status_t s = xla_upload_one_weight_impl(
      c, i, weight_data, weight_dtype, weight_rank, weight_dims, NULL);
  if (!iree_status_is_ok(s)) {
    fprintf(stderr, "xla_llama_upload_weight failed (code %d):\n",
            (int)iree_status_code(s));
    iree_status_fprint(stderr, s);
    iree_status_ignore(s);
    return 1;
  }
#ifdef MLXCEL_XLA_TEST_SUPPORT
  {
    iree_host_size_t elements = 1;
    for (int32_t d = 0; d < weight_rank; d++) {
      elements *= (iree_host_size_t)weight_dims[d];
    }
    const iree_host_size_t esize =
        weight_dtype == 4 ? 1  // uint8, f16 / bf16, else f32 / U32
        : (weight_dtype == 1 || weight_dtype == 3) ? 2 : 4;
    xla_test_weight_upload_calls += 1;
    xla_test_weight_upload_bytes += (uint64_t)(elements * esize);
  }
#endif
  return 0;
}

// Create the execution context. `device_uri` is "local-task" (CPU) or another
// registered HAL driver. `weight_data[i]` points at `prod(weight_dims[i*4..])`
// elements of dtype `weight_dtypes[i]` (0 f32, 1 f16, 2 packed U32, 3 bf16,
// 4 uint8; issues #516 / #603 / #4249) laid out row-major; the shim copies them into resident
// device buffers, so the caller may free them after this returns. Returns NULL on failure (after printing
// a diagnostic).

// Create an additional execution context that shares `base`'s uploaded weights
// and device, differing only in the compiled bundle and therefore in the
// context capacity baked into it (#1271 capacity buckets).
//
// Weights dominate device memory: a 4B model widened to f32 is roughly 16 GB,
// while a bucket's own KV cache at capacity 256 is about 0.3 GB. Uploading a
// second copy per bucket would cost more than every bucket's KV combined and
// defeat the point, so the weight buffer views are shared.
//
// Sharing is by refcount, not by borrowing. The bucket retains the instance,
// the device and every weight view, so `xla_llama_free` releases exactly what
// this function retained and needs no special case. That also means the base
// and its buckets have no ordering requirement between them: whichever is
// freed last drops the final reference.
static iree_status_t xla_llama_create_bucket_impl(
    xla_ctx* c, const xla_ctx* base, const char* prefill_vmfb,
    const char* prefill_embeddings_vmfb,
    const char* prefill_embeddings_deepstack_vmfb, const char* decode_vmfb,
    const char* prefill_diagnostics_vmfb, int32_t context_capacity) {
  if (context_capacity <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "bucket context_capacity must be positive, got %d",
                            context_capacity);
  }
  if (!base || !base->instance || !base->device || !base->weights) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "bucket base context is not fully initialized");
  }

  // Everything that describes the model rather than the graph shape is copied
  // verbatim: a bucket that disagreed with its base about layer counts or the
  // position ABI would read the shared weights with the wrong contract.
  c->compatibility_fingerprint = base->compatibility_fingerprint;
  c->hidden_size = base->hidden_size;
  c->position_mode = base->position_mode;
  c->prefill_embeddings_kind = base->prefill_embeddings_kind;
  c->dense_ple_layers = base->dense_ple_layers;
  c->dense_ple_hidden = base->dense_ple_hidden;
  c->model_layers = base->model_layers;
  c->deepstack_layers = base->deepstack_layers;
  c->deepstack_visual_positions = base->deepstack_visual_positions;
  c->has_adapter_modes = base->has_adapter_modes;
  // The state layout describes the model (issue #3339). Each bucket owns its
  // own state buffers, allocated by its own prefill.
  c->has_kv = base->has_kv;
  c->n_state = base->n_state;
  memcpy(c->state_desc, base->state_desc, sizeof(c->state_desc));
  // Derived from the arguments, NOT copied from the base. These two flags decide
  // which modules `xla_append_bundle` appends and which entry points it probes,
  // so copying them would make a bucket try to append a module the caller did
  // not pass whenever the base happened to have one.
  c->has_deepstack = prefill_embeddings_deepstack_vmfb &&
                     prefill_embeddings_deepstack_vmfb[0] != '\0';
  c->has_prefill_diagnostics =
      prefill_diagnostics_vmfb && prefill_diagnostics_vmfb[0] != '\0';
  if (c->has_deepstack != base->has_deepstack) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "bucket deepstack bundle (%d) disagrees with its base (%d); the shared "
        "weights are read under the base's contract",
        c->has_deepstack, base->has_deepstack);
  }
  c->context_capacity = context_capacity;

  if (base->deepstack_target_layers && base->deepstack_layers > 0) {
    // Owned per context, because `xla_llama_free` frees it unconditionally.
    size_t bytes = (size_t)base->deepstack_layers * sizeof(int32_t);
    c->deepstack_target_layers = (int32_t*)malloc(bytes);
    if (!c->deepstack_target_layers) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "failed to copy deepstack target layers");
    }
    memcpy(c->deepstack_target_layers, base->deepstack_target_layers, bytes);
  }

  c->instance = base->instance;
  iree_runtime_instance_retain(c->instance);
  c->device = base->device;
  c->pool_keeps_memory = base->pool_keeps_memory;
  iree_hal_device_retain(c->device);

  iree_runtime_session_options_t sess_opts;
  iree_runtime_session_options_initialize(&sess_opts);
  IREE_RETURN_IF_ERROR(iree_runtime_session_create_with_device(
      c->instance, &sess_opts, c->device,
      iree_runtime_instance_host_allocator(c->instance), &c->session));

  IREE_RETURN_IF_ERROR(xla_append_bundle(
      c, prefill_vmfb, prefill_embeddings_vmfb,
      prefill_embeddings_deepstack_vmfb, decode_vmfb, prefill_diagnostics_vmfb));

  c->allocator = iree_runtime_session_device_allocator(c->session);

  c->n_weights = base->n_weights;
  c->weights = (iree_hal_buffer_view_t**)calloc(
      (size_t)c->n_weights, sizeof(iree_hal_buffer_view_t*));
  if (!c->weights) return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
  for (int32_t i = 0; i < c->n_weights; i++) {
    c->weights[i] = base->weights[i];
    iree_hal_buffer_view_retain(c->weights[i]);
  }
  return iree_ok_status();
}

xla_ctx* xla_llama_create_bucket(const xla_ctx* base, const char* prefill_vmfb,
                                 const char* prefill_embeddings_vmfb,
                                 const char* prefill_embeddings_deepstack_vmfb,
                                 const char* decode_vmfb,
                                 const char* prefill_diagnostics_vmfb,
                                 int32_t context_capacity) {
  xla_ctx* c = (xla_ctx*)calloc(1, sizeof(xla_ctx));
  if (!c) return NULL;
  iree_status_t s = xla_llama_create_bucket_impl(
      c, base, prefill_vmfb, prefill_embeddings_vmfb,
      prefill_embeddings_deepstack_vmfb, decode_vmfb, prefill_diagnostics_vmfb,
      context_capacity);
  if (!iree_status_is_ok(s)) {
    fprintf(stderr, "xla_llama_create_bucket failed (code %d):\n",
            (int)iree_status_code(s));
    iree_status_fprint(stderr, s);
    iree_status_ignore(s);
    xla_llama_free(c);
    return NULL;
  }
  return c;
}

xla_ctx* xla_llama_create(const char* device_uri, const char* prefill_vmfb,
                          const char* prefill_embeddings_vmfb,
                          const char* prefill_embeddings_deepstack_vmfb,
                          const char* decode_vmfb,
                          const char* prefill_diagnostics_vmfb,
                          uint64_t compatibility_fingerprint,
                          int32_t n_weights,
                          const void* const* weight_data,
                          const int32_t* weight_dtypes,
                          const int32_t* weight_ranks,
                          const int64_t* weight_dims,
                          int32_t context_capacity, int32_t hidden_size,
                          int32_t position_mode,
                          int32_t prefill_embeddings_kind,
                          int32_t dense_ple_layers,
                          int32_t dense_ple_hidden, int32_t model_layers,
                          int32_t deepstack_layers,
                          int32_t deepstack_visual_positions,
                          const int32_t* deepstack_target_layers,
                          int32_t has_adapter_modes,
                          int32_t local_task_workers, int32_t has_kv,
                          int32_t n_state, const int32_t* state_ranks,
                          const int64_t* state_dims,
                          const int32_t* state_elems, uint64_t pool_bytes) {
  xla_ctx* c = (xla_ctx*)calloc(1, sizeof(xla_ctx));
  if (!c) return NULL;
  c->has_adapter_modes = has_adapter_modes != 0;
  iree_status_t s =
      xla_llama_create_impl(c, device_uri, prefill_vmfb,
                            prefill_embeddings_vmfb,
                            prefill_embeddings_deepstack_vmfb, decode_vmfb,
                            prefill_diagnostics_vmfb,
                            compatibility_fingerprint, n_weights, weight_data,
                            weight_dtypes, weight_ranks, weight_dims,
                            context_capacity, hidden_size,
                            position_mode,
                            prefill_embeddings_kind, dense_ple_layers,
                            dense_ple_hidden, model_layers, deepstack_layers,
                            deepstack_visual_positions,
                            deepstack_target_layers, local_task_workers,
                            has_kv, n_state, state_ranks, state_dims,
                            state_elems, pool_bytes);
  if (!iree_status_is_ok(s)) {
    fprintf(stderr, "xla_llama_create failed (code %d):\n",
            (int)iree_status_code(s));
    iree_status_fprint(stderr, s);
    iree_status_ignore(s);
    xla_llama_free(c);
    return NULL;
  }
  return c;
}

static int xla_prefill_token_chunks(xla_ctx* c, const char* caller,
                                    int32_t slot, int32_t adapter_mode,
                                    const int32_t* tokens,
                                    const int32_t* positions, int32_t real_len,
                                    int32_t vocab, int32_t* out_token,
                                    float* out_logits);

// Give the pool memory that no buffer uses back to the driver (issue #4469).
// A no-op on a device whose pool keeps none. A failure costs memory, not the
// request, so it is reported and dropped.
void xla_llama_trim_pool(xla_ctx* c) {
  if (!c || !c->pool_keeps_memory) return;
  iree_status_t status = iree_hal_device_trim(c->device);
  if (iree_status_is_ok(status)) return;
  fprintf(stderr, "xla_llama_trim_pool failed (code %d):\n",
          (int)iree_status_code(status));
  iree_status_fprint(stderr, status);
  iree_status_ignore(status);
}

// prefill: tokens[lp], positions[lp] or positions[3, lp], real_len -> first token
// id; the returned KV cache becomes the resident cache decode threads forward.
//
// issue #3339: a recurrent bundle also takes one zeroed input per state tensor
// after `real_len` and returns the advanced state after the (optional) KV; the
// state becomes `sscache` and is imported into the decode globals before the
// next decode. An attention-free bundle returns no KV at all. A recurrent
// prefill refuses `real_len = 0`: its logits row would be row 0 of padding, and
// `xla_llama_state_reset` starts a sequence from the zero state instead.
int xla_llama_prefill(xla_ctx* c, int32_t adapter_mode,
                      const int32_t* tokens, int32_t lp,
                      const int32_t* positions, int32_t real_len,
                      int32_t* out_token) {
  if (!c || !tokens || !positions || !out_token) {
    fprintf(stderr,
            "xla_llama_prefill: invalid context/token/position/output contract\n");
    if (c) xla_drop_state(c);
    return 1;
  }
  if (lp != c->context_capacity || real_len < 0 || real_len > lp ||
      (c->n_state > 0 && real_len == 0)) {
    fprintf(stderr,
            "xla_llama_prefill: lp=%d real_len=%d context_capacity=%d "
            "n_state=%d\n",
            lp, real_len, c->context_capacity, c->n_state);
    xla_drop_state(c);
    return 1;
  }
  if (xla_check_prefill_positions(
          "xla_llama_prefill", positions, lp,
          c->position_mode == 1 ? 3 : 1, c->context_capacity) != 0) {
    xla_drop_state(c);
    return 1;
  }
  if (c->prefill_token_chunk > 0) {
    return xla_prefill_token_chunks(c, "xla_llama_prefill", -1, adapter_mode,
                                    tokens, positions, real_len, 0, out_token,
                                    NULL);
  }
  int rc = 0;
  bool call_ready = false;
  iree_runtime_call_t call;
  iree_hal_buffer_view_t* mode_bv = NULL;
  iree_hal_buffer_view_t* tok_bv = NULL;
  iree_hal_buffer_view_t* pos_bv = NULL;
  iree_hal_buffer_view_t* len_bv = NULL;
  iree_hal_buffer_view_t* token_out = NULL;
  iree_hal_buffer_view_t* kc = NULL;
  iree_hal_buffer_view_t* vc = NULL;
  iree_hal_buffer_view_t* states[XLA_MAX_STATE] = {NULL};
  XLA_CHECK_GOTO(iree_runtime_call_initialize_by_name(
                     c->session, iree_make_cstring_view("prefill.main"), &call),
                 cleanup, rc);
  call_ready = true;
  for (int32_t i = 0; i < c->n_weights; i++) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->weights[i]),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(
      xla_push_adapter_modes(c, &call, &adapter_mode, 1, false, &mode_bv),
      cleanup, rc);
  iree_hal_dim_t seq_shape[1] = {(iree_hal_dim_t)lp};
  iree_hal_dim_t position_shape[2] = {3, (iree_hal_dim_t)lp};
  iree_host_size_t seq_bytes = (iree_host_size_t)lp * sizeof(int32_t);
  iree_host_size_t position_bytes =
      seq_bytes * (c->position_mode == 1 ? 3 : 1);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 1, seq_shape, IREE_HAL_ELEMENT_TYPE_INT_32,
                              tokens, seq_bytes, &tok_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, c->position_mode == 1 ? 2 : 1,
                              c->position_mode == 1 ? position_shape : seq_shape,
                              IREE_HAL_ELEMENT_TYPE_INT_32, positions,
                              position_bytes, &pos_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                              &real_len, sizeof(int32_t), &len_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, tok_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, pos_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, len_bv),
                 cleanup, rc);
  if (c->n_state > 0) {
    // A fresh sequence starts from the zero state, in spec order.
    XLA_CHECK_GOTO(xla_state_zero_ensure(c), cleanup, rc);
    for (int32_t i = 0; i < c->n_state; ++i) {
      XLA_CHECK_GOTO(
          iree_runtime_call_inputs_push_back_buffer_view(&call, c->state_zero[i]),
          cleanup, rc);
    }
  }

  XLA_CHECK_GOTO(iree_runtime_call_invoke(&call, 0), cleanup, rc);

  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &token_out),
                 cleanup, rc);
  if (c->has_kv) {
    XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &kc),
                   cleanup, rc);
    XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &vc),
                   cleanup, rc);
    if (xla_validate_kv_pair(c, kc, vc, 4, 1) != 0) {
      rc = 1;
      goto cleanup;
    }
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_outputs_pop_front_buffer_view(&call, &states[i]),
        cleanup, rc);
    if (xla_validate_state(c, i, states[i]) != 0) {
      rc = 1;
      goto cleanup;
    }
  }
  XLA_CHECK_GOTO(xla_read_token(c, token_out, out_token), cleanup, rc);

  // Every result is valid: adopt them together, so a failed request never
  // leaves the KV of one prompt next to the state of another.
  if (c->has_kv) {
    if (c->kcache) iree_hal_buffer_view_release(c->kcache);
    if (c->vcache) iree_hal_buffer_view_release(c->vcache);
    c->kcache = kc;
    c->vcache = vc;
    kc = NULL;
    vc = NULL;
    c->kv_import_pending = 1;
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    if (c->sscache[i]) iree_hal_buffer_view_release(c->sscache[i]);
    c->sscache[i] = states[i];
    states[i] = NULL;
  }
  if (c->n_state > 0) c->state_import_pending = 1;

cleanup:
  if (rc != 0) xla_drop_state(c);
  if (token_out) iree_hal_buffer_view_release(token_out);
  if (kc) iree_hal_buffer_view_release(kc);
  if (vc) iree_hal_buffer_view_release(vc);
  for (int32_t i = 0; i < XLA_MAX_STATE; ++i) {
    if (states[i]) iree_hal_buffer_view_release(states[i]);
  }
  if (tok_bv) iree_hal_buffer_view_release(tok_bv);
  if (pos_bv) iree_hal_buffer_view_release(pos_bv);
  if (len_bv) iree_hal_buffer_view_release(len_bv);
  if (mode_bv) iree_hal_buffer_view_release(mode_bv);
  if (call_ready) iree_runtime_call_deinitialize(&call);
  return rc;
}

// Shared decode implementation. `position_mode` is an explicit ABI contract,
// never inferred from the position buffer rank.
// Seed the decode graph's KV globals from the shim-side rank-4 cache (issue
// #3043). Runs once per prefill (or prefill variant) rather than per step: each
// decode invocation then advances the globals in place.
//
// The copy is one 32 MB device-to-device pass, against a prefill that costs
// hundreds of milliseconds, so it is paid at a boundary where it does not
// matter. `kv_import_pending` is what keeps it there: a decode never re-imports,
// so a second request that reuses the same session's cache keeps advancing the
// resident globals.
static int xla_kv_import_globals(xla_ctx* c) {
  if (!c->kv_globals || !c->kv_import_pending) return 0;
  iree_runtime_call_t call;
  iree_status_t status = iree_runtime_call_initialize_by_name(
      c->session, iree_make_cstring_view("decode_step.kv_import"), &call);
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_inputs_push_back_buffer_view(&call, c->kcache);
  }
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_inputs_push_back_buffer_view(&call, c->vcache);
  }
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_invoke(&call, 0);
  }
  if (iree_status_is_ok(status)) {
    iree_runtime_call_deinitialize(&call);
    c->kv_import_pending = 0;
    return 0;
  }
  iree_runtime_call_deinitialize(&call);
  fprintf(stderr,
          "xla_llama_decode: seeding the decode KV globals from the prefill "
          "cache failed\n");
  iree_status_ignore(status);
  return 1;
}

static int xla_llama_decode_impl(xla_ctx* c, int32_t adapter_mode,
                                 int32_t token,
                                 const int32_t* positions,
                                 int32_t position_mode, int32_t cache_len,
                                 int32_t* out_token) {
  if (!c || !positions || !out_token) {
    fprintf(stderr,
            "xla_llama_decode: invalid context/position/output contract\n");
    return 1;
  }
  if ((c->has_kv && (!c->kcache || !c->vcache)) ||
      (c->n_state > 0 && !c->sscache[0]) ||
      c->position_mode != position_mode || cache_len < 0 ||
      cache_len >= c->context_capacity) {
    fprintf(stderr,
            "xla_llama_decode: mode=%d bundle_mode=%d cache_len=%d context_capacity=%d or KV/state is uninitialized\n",
            position_mode, c->position_mode, cache_len, c->context_capacity);
    return 1;
  }
  int32_t position_count = position_mode == 1 ? 3 : 1;
  // The scalar-input ABI covers the 1-D decode only: an M-RoPE graph carries a
  // tensor<3xi32> position and therefore does not export the marker. Treat a
  // mismatch as a contract error rather than pushing the wrong value type.
  if (c->scalar_inputs && position_mode != 0) {
    fprintf(stderr,
            "xla_llama_decode: scalar-input decode graph with M-RoPE "
            "positions (mode=%d)\n",
            position_mode);
    return 1;
  }
  for (int32_t axis = 0; axis < position_count; ++axis) {
    if (positions[axis] < 0) {
      fprintf(stderr, "xla_llama_decode: position axis %d is negative (%d)\n",
              axis, positions[axis]);
      return 1;
    }
    // The graph indexes the [context_capacity, rot] RoPE table by this
    // coordinate (the 1-D path directly, M-RoPE through the same bound), so a
    // value at or past the capacity is an out-of-bounds device read. The Rust
    // callers reject first; this keeps a direct C caller from bypassing that
    // bound on the single-sequence entry points too (issue #2923).
    if (positions[axis] >= c->context_capacity) {
      fprintf(stderr,
              "xla_llama_decode: position axis %d coordinate=%d "
              "context_capacity=%d\n",
              axis, positions[axis], c->context_capacity);
      return 1;
    }
  }
  iree_runtime_call_t call;
  if (xla_kv_import_globals(c) != 0) return 1;
  if (xla_state_import_globals(c) != 0) return 1;
  XLA_CHECK(iree_runtime_call_initialize_by_name(
      c->session, iree_make_cstring_view("decode_step.main"), &call));
  for (int32_t i = 0; i < c->n_weights; i++) {
    XLA_CHECK(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->weights[i]));
  }
  iree_hal_buffer_view_t* mode_bv = NULL;
  XLA_CHECK(
      xla_push_adapter_modes(c, &call, &adapter_mode, 1, false, &mode_bv));
  iree_hal_buffer_view_t* tok_bv = NULL;
  iree_hal_buffer_view_t* pos_bv = NULL;
  iree_hal_buffer_view_t* len_bv = NULL;
  // True only when the buffer-view fallback allocated per-step input views that
  // this call now owns and must release.
  bool owns_scalars = false;
  if (c->scalar_inputs) {
    // Issue #3060: the graph takes token/pos/cache_len as ABI-level `i32`
    // values, so push them into the VM call after the weights and adapter mode.
    // No staging allocation, no buffer views: the 192-byte host-visible
    // resource IREE materialized per invocation is gone. The persistent
    // decode_result slot is still allocated (xla_step_scalars_ensure) because
    // the token readback stays device-to-device.
    (void)xla_step_scalars_ensure(c, position_count);
    iree_vm_value_t token_value = iree_vm_value_make_i32(token);
    iree_vm_value_t pos_value = iree_vm_value_make_i32(positions[0]);
    iree_vm_value_t len_value = iree_vm_value_make_i32(cache_len);
    XLA_CHECK(iree_vm_list_push_value(iree_runtime_call_inputs(&call),
                                      &token_value));
    XLA_CHECK(
        iree_vm_list_push_value(iree_runtime_call_inputs(&call), &pos_value));
    XLA_CHECK(
        iree_vm_list_push_value(iree_runtime_call_inputs(&call), &len_value));
  } else {
    // Buffer-view ABI (an artifact without the marker, or M-RoPE whose position
    // stays a `tensor<3xi32>`). Steady-state decode writes the three scalars
    // into buffers allocated and mapped once, instead of allocating a fresh
    // pinned staging buffer per input (see xla_step_scalars_ensure). Fall back
    // to per-step allocation when the device cannot serve that heap.
    owns_scalars = true;
    if (xla_step_scalars_ensure(c, position_count) == 1) {
      owns_scalars = false;
      *(int32_t*)c->step_token_map.contents.data = token;
      *(int32_t*)c->step_len_map.contents.data = cache_len;
      memcpy(c->step_pos_map.contents.data, positions,
             (size_t)position_count * sizeof(int32_t));
      tok_bv = c->step_token;
      pos_bv = c->step_pos;
      len_bv = c->step_len;
    } else {
#ifdef MLXCEL_XLA_TEST_SUPPORT
      // One per input view. Counted here rather than inside xla_alloc_bv so the
      // prefill and ragged allocations do not distort it.
      xla_test_decode_scalar_alloc_calls += 3;
#endif
      XLA_CHECK(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32, &token,
                             sizeof(int32_t), &tok_bv));
      iree_hal_dim_t position_shape[1] = {3};
      XLA_CHECK(xla_alloc_bv(c, position_mode == 1 ? 1 : 0,
                             position_mode == 1 ? position_shape : NULL,
                             IREE_HAL_ELEMENT_TYPE_INT_32, positions,
                             (iree_host_size_t)position_count * sizeof(int32_t),
                             &pos_bv));
      XLA_CHECK(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                             &cache_len, sizeof(int32_t), &len_bv));
    }
    XLA_CHECK(iree_runtime_call_inputs_push_back_buffer_view(&call, tok_bv));
    XLA_CHECK(iree_runtime_call_inputs_push_back_buffer_view(&call, pos_bv));
    XLA_CHECK(iree_runtime_call_inputs_push_back_buffer_view(&call, len_bv));
  }
  // issue #3043: with the cache in module globals the step takes and returns no
  // cache at all; the global is read and written in place by the invocation, so
  // there is no 32 MB input-to-output copy and no per-step cache adoption.
  if (c->has_kv && !c->kv_globals) {
    XLA_CHECK(iree_runtime_call_inputs_push_back_buffer_view(&call, c->kcache));
    XLA_CHECK(iree_runtime_call_inputs_push_back_buffer_view(&call, c->vcache));
  }

  XLA_CHECK(iree_runtime_call_invoke(&call, 0));

  iree_hal_buffer_view_t* token_out = NULL;
  XLA_CHECK(iree_runtime_call_outputs_pop_front_buffer_view(&call, &token_out));
  if (c->has_kv && !c->kv_globals) {
    iree_hal_buffer_view_t* kc = NULL;
    iree_hal_buffer_view_t* vc = NULL;
    XLA_CHECK(iree_runtime_call_outputs_pop_front_buffer_view(&call, &kc));
    XLA_CHECK(iree_runtime_call_outputs_pop_front_buffer_view(&call, &vc));
    if (xla_validate_kv_pair(c, kc, vc, 4, 1) != 0) {
      iree_hal_buffer_view_release(token_out);
      iree_hal_buffer_view_release(kc);
      iree_hal_buffer_view_release(vc);
      if (owns_scalars) {
        iree_hal_buffer_view_release(tok_bv);
        iree_hal_buffer_view_release(pos_bv);
        iree_hal_buffer_view_release(len_bv);
      }
      if (mode_bv) iree_hal_buffer_view_release(mode_bv);
      iree_runtime_call_deinitialize(&call);
      return 1;
    }
    iree_hal_buffer_view_t* old_k = c->kcache;
    iree_hal_buffer_view_t* old_v = c->vcache;
    c->kcache = kc;
    c->vcache = vc;
    XLA_CHECK(xla_read_token_decode(c, token_out, out_token));
    iree_hal_buffer_view_release(token_out);
    if (owns_scalars) {
      iree_hal_buffer_view_release(tok_bv);
      iree_hal_buffer_view_release(pos_bv);
      iree_hal_buffer_view_release(len_bv);
    }
    if (mode_bv) iree_hal_buffer_view_release(mode_bv);
    iree_runtime_call_deinitialize(&call);
    // The old KV was an input to this call; the call held a ref during invoke
    // and dropped it at deinitialize, so release our own ref now.
    iree_hal_buffer_view_release(old_k);
    iree_hal_buffer_view_release(old_v);
    return 0;
  }

  XLA_CHECK(xla_read_token_decode(c, token_out, out_token));

  iree_hal_buffer_view_release(token_out);
  if (owns_scalars) {
    iree_hal_buffer_view_release(tok_bv);
    iree_hal_buffer_view_release(pos_bv);
    iree_hal_buffer_view_release(len_bv);
  }
  if (mode_bv) iree_hal_buffer_view_release(mode_bv);
  iree_runtime_call_deinitialize(&call);
  return 0;
}

int xla_llama_decode(xla_ctx* c, int32_t adapter_mode, int32_t token,
                     int32_t pos, int32_t cache_len, int32_t* out_token) {
  return xla_llama_decode_impl(c, adapter_mode, token, &pos, 0, cache_len,
                               out_token);
}

int xla_llama_decode_mrope(xla_ctx* c, int32_t adapter_mode, int32_t token,
                           const int32_t positions[3], int32_t cache_len,
                           int32_t* out_token) {
  return xla_llama_decode_impl(c, adapter_mode, token, positions, 1, cache_len,
                               out_token);
}

// ===========================================================================
// Ragged continuous-batching decode (#449 M3 Stage 2b). `B_max` slots share one
// rank-5 KV [B,L,S,nkv,d]; each slot carries its OWN token/pos/cache_len, so
// sequences of different lengths decode together. A request is seeded into a
// slot by the single-seq prefill, whose rank-4 KV is copied DEVICE-SIDE into the
// slot's region of the rank-5 cache (no host round-trip; only that slot's bytes
// move, so live slots are untouched). This is the productized engine path; the
// spike (spike/iree-ffi) proved the graph + scheduler with a host-mirror admit
// first, which 2b replaces with this device-side slot write.
// ===========================================================================

// Ensure the rank-5 per-slot KV exists, allocating it zeroed on first use from
// the rank-4 dims the first prefill_slot captured. Inactive slots stay zeroed
// until a prefill_slot overwrites their region; the ragged decode's per-row mask
// makes a zeroed (cache_len 0) slot a harmless no-op whose output is discarded.
//
// The zeroing is a device fill on each cache, not a host mirror: the rank-5
// cache is hundreds of MiB at B=4 and capacity 2048, so a calloc plus two full
// host-to-device uploads doubled the first admit's cost for no benefit
// (issue #2923).
static iree_status_t xla_ensure_batch_kv_inner(xla_ctx* c) {
  if (c->kcache_b && c->vcache_b) return iree_ok_status();
  if (c->rg_bsz <= 0 || c->rg_per == 0 ||
      (iree_host_size_t)c->rg_bsz > SIZE_MAX / c->rg_per) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "batch KV element count overflowed");
  }
  iree_host_size_t count = (iree_host_size_t)c->rg_bsz * c->rg_per;
  if (count > SIZE_MAX / sizeof(float)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "batch KV byte count overflowed");
  }
  iree_host_size_t bytes = count * sizeof(float);
  iree_hal_dim_t shape5[5] = {(iree_hal_dim_t)c->rg_bsz, c->rg_dims[0],
                              c->rg_dims[1], c->rg_dims[2], c->rg_dims[3]};
  // This memory does not come from the pool, and the driver does not take kept
  // pool memory for it. Another engine on the device may have left some.
  xla_llama_trim_pool(c);
  iree_status_t s = xla_alloc_zeroed_bv(c, 5, shape5,
                                        IREE_HAL_ELEMENT_TYPE_FLOAT_32, bytes,
                                        &c->kcache_b);
  if (iree_status_is_ok(s)) {
    s = xla_alloc_zeroed_bv(c, 5, shape5, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                            bytes, &c->vcache_b);
  }
  if (!iree_status_is_ok(s)) {
    if (c->kcache_b) {
      iree_hal_buffer_view_release(c->kcache_b);
      c->kcache_b = NULL;
    }
    if (c->vcache_b) {
      iree_hal_buffer_view_release(c->vcache_b);
      c->vcache_b = NULL;
    }
  }
  return s;
}

static iree_status_t xla_ensure_batch_kv(xla_ctx* c) {
#ifdef MLXCEL_XLA_TEST_SUPPORT
  xla_test_bk_window = true;
#endif
  iree_status_t status = xla_ensure_batch_kv_inner(c);
#ifdef MLXCEL_XLA_TEST_SUPPORT
  xla_test_bk_window = false;
#endif
  return status;
}

// One device-to-device copy of `len` bytes from the start of `src` into `dst`
// at `off`.
static iree_status_t xla_copy_into(xla_ctx* c, iree_hal_buffer_view_t* src,
                                   iree_hal_buffer_view_t* dst,
                                   iree_device_size_t off,
                                   iree_device_size_t len) {
  return iree_hal_device_transfer_d2d(
      c->device, iree_hal_buffer_view_buffer(src), 0,
      iree_hal_buffer_view_buffer(dst), off, len,
      IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout());
}

// Copy one prefill's results into batch slot `slot`, device to device: the
// rank-4 KV pair into the slot's region of the rank-5 cache (when the bundle
// has attention), and each per-sequence state result into row `slot` of its
// `[B, ...dims]` buffer (when it threads recurrent state, issue #3340). Token
// and embeddings prefill both use this exact path; no KV or state bytes cross
// host memory.
//
// One validity flag covers the whole store: it is cleared before the first
// transfer and set only after the last one, so a store that fails part-way
// (a K without its V, a KV without its state, one state tensor without the
// next) is never observed as valid.
static int xla_store_prefill_slot(xla_ctx* c, int32_t slot,
                                  iree_hal_buffer_view_t* kc,
                                  iree_hal_buffer_view_t* vc,
                                  iree_hal_buffer_view_t* const* states) {
  if (slot < 0 || slot >= c->rg_bsz) return 1;
  xla_invalidate_slot(c, slot);
  iree_device_size_t kv_len = 0;
  if (c->has_kv) {
    if (xla_validate_kv_pair(c, kc, vc, 4, 1) != 0) return 1;
    iree_host_size_t per = iree_hal_buffer_view_element_count(kc);
    if (c->rg_per == 0) {
      c->rg_per = per;
      // Axis 0 is L_attn from the emitted prefill, not model_layers:
      // hybrids store only attention rows and append SSM tensors separately.
      for (int32_t i = 0; i < 4; ++i) {
        c->rg_dims[i] = iree_hal_buffer_view_shape_dim(kc, i);
      }
    } else {
      if (per != c->rg_per) {
        fprintf(stderr, "xla_iree: prefill KV element count changed\n");
        return 1;
      }
      for (int32_t i = 0; i < 4; ++i) {
        if (c->rg_dims[i] != iree_hal_buffer_view_shape_dim(kc, i)) {
          fprintf(stderr, "xla_iree: prefill KV shape changed at axis %d\n", i);
          return 1;
        }
      }
    }
    XLA_CHECK(xla_ensure_batch_kv(c));
    if (per > IREE_DEVICE_SIZE_MAX / sizeof(float)) {
      fprintf(stderr, "xla_iree: prefill KV byte count overflowed\n");
      return 1;
    }
    kv_len = (iree_device_size_t)per * sizeof(float);
    if ((iree_device_size_t)slot > IREE_DEVICE_SIZE_MAX / kv_len) {
      fprintf(stderr, "xla_iree: prefill KV slot offset overflowed\n");
      return 1;
    }
  }
  if (c->n_state > 0) {
    if (!states) return 1;
    for (int32_t i = 0; i < c->n_state; ++i) {
      if (xla_validate_state(c, i, states[i]) != 0) return 1;
    }
    XLA_CHECK(xla_ensure_batch_state(c));
  }
  // The K bytes (or the first state rows) are not rolled back on a failure,
  // because the engine re-prefills a slot before it is admitted again
  // (issue #2923).
  int32_t transfers = 0;
  if (c->has_kv) {
    iree_device_size_t off = (iree_device_size_t)slot * kv_len;
    XLA_CHECK(xla_copy_into(c, kc, c->kcache_b, off, kv_len));
    transfers++;
#ifdef MLXCEL_XLA_TEST_SUPPORT
    if (c->rg_fail_slot_store == 1) {
      fprintf(stderr,
              "xla_iree: test hook: simulated V slot store failure at slot=%d\n",
              slot);
      return 1;
    }
#endif
    XLA_CHECK(xla_copy_into(c, vc, c->vcache_b, off, kv_len));
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    // `xla_ensure_batch_state` bounded `rg_bsz * row`, so this cannot wrap.
    iree_device_size_t row = xla_state_row_bytes(c, i);
    XLA_CHECK(xla_copy_into(c, states[i], c->sscache_b[i],
                            (iree_device_size_t)slot * row, row));
#ifdef MLXCEL_XLA_TEST_SUPPORT
    if ((c->rg_fail_slot_store == 1 && transfers == 0) ||
        (c->rg_fail_slot_store == 2 && i == 0)) {
      fprintf(stderr,
              "xla_iree: test hook: simulated state slot store failure at "
              "slot=%d\n",
              slot);
      return 1;
    }
#endif
    transfers++;
  }
  (void)transfers;
  if (c->rg_valid) c->rg_valid[slot] = 1;
  return 0;
}

#include "xla_pool_probe.h"
#include "xla_prefill_chunk.h"

static int xla_prefill_token_chunks(xla_ctx* c, const char* caller,
                                    int32_t slot, int32_t adapter_mode,
                                    const int32_t* tokens,
                                    const int32_t* positions, int32_t real_len,
                                    int32_t vocab, int32_t* out_token,
                                    float* out_logits) {
  const xla_chunk_input in = {
      .entry = "prefill.main",
      .chunk = c->prefill_token_chunk,
      .adapter_mode = adapter_mode,
      .real_len = real_len,
      .tokens = tokens,
      .positions = positions,
  };
  const xla_chunk_output out = {
      .token = out_token, .logits = out_logits, .vocab = vocab};
  return xla_prefill_in_chunks(c, caller, slot, &in, &out);
}

// Record the batch size compiled into this context's ragged decode graph.
// Must be called once after the context is created and before the first reset;
// the graph's static [B,...] shapes cannot be renegotiated at runtime.
int xla_llama_ragged_bind(xla_ctx* c, int32_t compiled_b) {
  if (!c || compiled_b <= 0) {
    fprintf(stderr,
            "xla_llama_ragged_bind: invalid context or compiled_b=%d\n",
            compiled_b);
    return 1;
  }
  c->rg_compiled_b = compiled_b;
  return 0;
}

// Invalidate batch slot `slot` before a request is admitted into it (issue
// #3340). The Rust engine calls this at the start of every slot prefill, so a
// request it refuses before reaching the shim (an empty or oversized prompt, a
// bad prepared payload) cannot leave the slot's previous KV or recurrent state
// valid for the ragged decode. Returns 1 for an out-of-range slot.
int xla_llama_slot_invalidate(xla_ctx* c, int32_t slot) {
  if (!c || slot < 0 || slot >= c->rg_bsz) return 1;
  xla_invalidate_slot(c, slot);
  return 0;
}

// Reset the batched state for `bsz` slots: drop any rank-5 KV and forget the
// per-slot dims (re-captured by the next prefill_slot, which lazily reallocates
// the rank-5 KV once the dims are known). Call once before seeding slots.
//
// `bsz` must equal the batch size baked into this context's ragged decode
// graph. The graph's [B,...] shapes are static, so any other value used to fail
// deep inside IREE as an opaque shape mismatch; reject it here with both values
// instead. `xla_llama_ragged_bind` must have recorded that size first.
int xla_llama_ragged_reset(xla_ctx* c, int32_t bsz) {
  if (!c || bsz <= 0) {
    fprintf(stderr, "xla_llama_ragged_reset: bsz must be positive, got %d\n",
            bsz);
    return 1;
  }
  if (c->rg_compiled_b <= 0) {
    fprintf(stderr,
            "xla_llama_ragged_reset: no compiled ragged batch size is bound "
            "(bsz=%d); call xla_llama_ragged_bind first\n",
            bsz);
    return 1;
  }
  if (bsz != c->rg_compiled_b) {
    fprintf(stderr,
            "xla_llama_ragged_reset: bsz=%d does not match the compiled ragged "
            "batch size compiled_b=%d\n",
            bsz, c->rg_compiled_b);
    return 1;
  }
  // Fresh per-slot validity: a reset must not inherit any slot state from the
  // previous batch (issue #2923).
  uint8_t* valid = (uint8_t*)calloc((size_t)bsz, sizeof(uint8_t));
  if (!valid) {
    fprintf(stderr,
            "xla_llama_ragged_reset: failed to allocate %d slot validity flags\n",
            bsz);
    return 1;
  }
  free(c->rg_valid);
  c->rg_valid = valid;
  c->rg_bsz = bsz;
  c->rg_per = 0;
  if (c->kcache_b) {
    iree_hal_buffer_view_release(c->kcache_b);
    c->kcache_b = NULL;
  }
  if (c->vcache_b) {
    iree_hal_buffer_view_release(c->vcache_b);
    c->vcache_b = NULL;
  }
  // The per-slot state goes with the KV (issue #3340): the next slot store
  // allocates a fresh zeroed set, so no row survives a reset.
  xla_release_batch_state(c);
  return 0;
}

// Seed slot `slot` with a prompt and return its first-token LOGITS (#449 M3
// Stage 2d sampling). Runs the logits prefill graph (returns `[vocab]` logits +
// rank-4 KV), copies the logits to host `out_logits`, then copies the prompt's KV
// DEVICE-SIDE into the slot's region of the rank-5 cache: only this slot's bytes
// move (offset slot*per), so live slots are not disturbed and there is no host
// round-trip. The caller (engine) samples the first token from `out_logits`.
int xla_llama_prefill_slot_logits(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, const int32_t* tokens,
    int32_t lp, const int32_t* positions, int32_t real_len, int32_t vocab,
    float* out_logits) {
  if (!c || !tokens || !positions || !out_logits || vocab <= 0) {
    fprintf(stderr,
            "xla_llama_prefill_slot_logits: invalid context/token/position/"
            "output/vocab contract\n");
    if (c) xla_invalidate_slot(c, slot);
    return 1;
  }
  // The slot stays invalid unless this prefill stores every result, so a
  // refused or failed request never leaves the slot's previous KV or state
  // live for the ragged decode (issue #3340).
  xla_invalidate_slot(c, slot);
  if (slot < 0 || slot >= c->rg_bsz) {
    fprintf(stderr, "xla_llama_prefill_slot_logits: slot %d out of range [0,%d)\n",
            slot, c->rg_bsz);
    return 1;
  }
  if (lp != c->context_capacity || real_len <= 0 || real_len > lp) {
    fprintf(stderr,
            "xla_llama_prefill_slot_logits: lp=%d real_len=%d context_capacity=%d\n",
            lp, real_len, c->context_capacity);
    return 1;
  }
  // The graph gathers the embedding table with these ids and clamps nothing, so
  // an id outside [0, vocab) is an out-of-bounds device read rather than an
  // error the graph can report. The padded tail of the token buffer reaches the
  // same gather, which is why every position is checked, not just `real_len`.
  for (int32_t i = 0; i < lp; ++i) {
    if (tokens[i] < 0 || tokens[i] >= vocab) {
      fprintf(stderr,
              "xla_llama_prefill_slot_logits: token[%d]=%d outside [0,%d)\n", i,
              tokens[i], vocab);
      return 1;
    }
  }
  if (xla_check_prefill_positions(
          "xla_llama_prefill_slot_logits", positions, lp,
          c->position_mode == 1 ? 3 : 1, c->context_capacity) != 0) {
    return 1;
  }
  if (c->prefill_token_chunk > 0) {
    return xla_prefill_token_chunks(c, "xla_llama_prefill_slot_logits", slot,
                                    adapter_mode, tokens, positions, real_len,
                                    vocab, NULL, out_logits);
  }

  int rc = 0;
  bool call_initialized = false;
  iree_runtime_call_t call;
  iree_hal_buffer_view_t* mode_bv = NULL;
  iree_hal_buffer_view_t* logits = NULL;
  iree_hal_buffer_view_t* kc = NULL;
  iree_hal_buffer_view_t* vc = NULL;
  iree_hal_buffer_view_t* tok_bv = NULL;
  iree_hal_buffer_view_t* pos_bv = NULL;
  iree_hal_buffer_view_t* len_bv = NULL;
  iree_hal_buffer_view_t* states[XLA_MAX_STATE] = {NULL};

  XLA_CHECK_GOTO(iree_runtime_call_initialize_by_name(
                     c->session, iree_make_cstring_view("prefill.main"),
                     &call),
                 cleanup, rc);
  call_initialized = true;
  for (int32_t i = 0; i < c->n_weights; i++) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->weights[i]),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(
      xla_push_adapter_modes(c, &call, &adapter_mode, 1, false, &mode_bv),
      cleanup, rc);
  iree_hal_dim_t seq_shape[1] = {(iree_hal_dim_t)lp};
  iree_hal_dim_t position_shape[2] = {3, (iree_hal_dim_t)lp};
  iree_host_size_t seq_bytes = (iree_host_size_t)lp * sizeof(int32_t);
  iree_host_size_t position_bytes =
      seq_bytes * (c->position_mode == 1 ? 3 : 1);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 1, seq_shape, IREE_HAL_ELEMENT_TYPE_INT_32,
                              tokens, seq_bytes, &tok_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, c->position_mode == 1 ? 2 : 1,
                              c->position_mode == 1 ? position_shape : seq_shape,
                              IREE_HAL_ELEMENT_TYPE_INT_32, positions,
                              position_bytes, &pos_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                              &real_len, sizeof(int32_t), &len_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, tok_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, pos_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, len_bv),
                 cleanup, rc);
  if (c->n_state > 0) {
    // A slot prefill always starts a fresh sequence from the zero state, so
    // the slot's previous occupant can never reach it (issue #3340).
    XLA_CHECK_GOTO(xla_state_zero_ensure(c), cleanup, rc);
    for (int32_t i = 0; i < c->n_state; ++i) {
      XLA_CHECK_GOTO(
          iree_runtime_call_inputs_push_back_buffer_view(&call, c->state_zero[i]),
          cleanup, rc);
    }
  }

  XLA_CHECK_GOTO(iree_runtime_call_invoke(&call, 0), cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &logits),
                 cleanup, rc);
  if (c->has_kv) {
    XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &kc),
                   cleanup, rc);
    XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &vc),
                   cleanup, rc);
    if (xla_validate_kv_pair(c, kc, vc, 4, 1) != 0) {
      rc = 1;
      goto cleanup;
    }
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_outputs_pop_front_buffer_view(&call, &states[i]),
        cleanup, rc);
    if (xla_validate_state(c, i, states[i]) != 0) {
      rc = 1;
      goto cleanup;
    }
  }
  XLA_CHECK_GOTO(
      xla_read_logits(c, logits, out_logits, (iree_host_size_t)vocab), cleanup,
      rc);
  rc = xla_store_prefill_slot(c, slot, kc, vc, states);

cleanup:
  if (mode_bv) iree_hal_buffer_view_release(mode_bv);
  if (logits) iree_hal_buffer_view_release(logits);
  if (kc) iree_hal_buffer_view_release(kc);
  if (vc) iree_hal_buffer_view_release(vc);
  if (tok_bv) iree_hal_buffer_view_release(tok_bv);
  if (pos_bv) iree_hal_buffer_view_release(pos_bv);
  if (len_bv) iree_hal_buffer_view_release(len_bv);
  for (int32_t i = 0; i < XLA_MAX_STATE; ++i) {
    if (states[i]) iree_hal_buffer_view_release(states[i]);
  }
  if (call_initialized) iree_runtime_call_deinitialize(&call);
  return rc;
}

#ifdef MLXCEL_XLA_TEST_SUPPORT
// Test support (issue #2954): forward to the real prefill entry points with
// caller-supplied positions. The public Rust API synthesizes canonical
// positions and rejects out-of-range explicit ones before reaching C, so a
// device test cannot otherwise prove the C boundary itself enforces the bound.
int32_t xla_test_prefill(xla_ctx* c, const int32_t* tokens, int32_t lp,
                         const int32_t* positions, int32_t real_len,
                         int32_t* out_token) {
  return xla_llama_prefill(c, 0, tokens, lp, positions, real_len, out_token);
}

int32_t xla_test_prefill_slot_logits(xla_ctx* c, int32_t slot,
                                     const int32_t* tokens, int32_t lp,
                                     const int32_t* positions, int32_t real_len,
                                     int32_t vocab, float* out_logits) {
  return xla_llama_prefill_slot_logits(c, slot, 0, tokens, lp, positions,
                                       real_len, vocab, out_logits);
}
#endif

// Test-only Gemma3n intermediate-oracle entry. The optional diagnostic module
// is never loaded by normal bundles. Its first output is one statically laid
// out f32 vector; K/V are handled exactly like ordinary slot prefill so the
// same loaded context can continue through decode and greedy validation.
int xla_llama_prefill_diagnostics_slot(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, const int32_t* tokens,
    int32_t lp, const int32_t* positions, int32_t real_len,
    int32_t diagnostic_len, float* out_diagnostics) {
  if (!c || !c->has_prefill_diagnostics || !tokens || !positions ||
      slot < 0 || slot >= c->rg_bsz ||
      lp != c->context_capacity || real_len <= 0 || real_len > lp ||
      diagnostic_len <= 0 || !out_diagnostics) {
    fprintf(stderr,
            "xla_llama_prefill_diagnostics_slot: invalid diagnostic bundle/input contract\n");
    return 1;
  }
  if (xla_require_kv(c, "xla_llama_prefill_diagnostics_slot", slot) != 0) {
    return 1;
  }
  if (xla_check_prefill_positions(
          "xla_llama_prefill_diagnostics_slot", positions, lp,
          c->position_mode == 1 ? 3 : 1, c->context_capacity) != 0) {
    return 1;
  }
  int rc = 0;
  bool call_initialized = false;
  iree_runtime_call_t call;
  iree_hal_buffer_view_t* mode_bv = NULL;
  iree_hal_buffer_view_t* tok_bv = NULL;
  iree_hal_buffer_view_t* pos_bv = NULL;
  iree_hal_buffer_view_t* len_bv = NULL;
  iree_hal_buffer_view_t* output = NULL;
  iree_hal_buffer_view_t* kc = NULL;
  iree_hal_buffer_view_t* vc = NULL;
  XLA_CHECK_GOTO(iree_runtime_call_initialize_by_name(
                     c->session,
                     iree_make_cstring_view("prefill_diagnostics.main"), &call),
                 cleanup, rc);
  call_initialized = true;
  for (int32_t i = 0; i < c->n_weights; ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->weights[i]),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(
      xla_push_adapter_modes(c, &call, &adapter_mode, 1, false, &mode_bv),
      cleanup, rc);
  iree_hal_dim_t seq_shape[1] = {(iree_hal_dim_t)lp};
  iree_hal_dim_t position_shape[2] = {3, (iree_hal_dim_t)lp};
  iree_host_size_t seq_bytes = (iree_host_size_t)lp * sizeof(int32_t);
  iree_host_size_t position_bytes =
      seq_bytes * (c->position_mode == 1 ? 3 : 1);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 1, seq_shape, IREE_HAL_ELEMENT_TYPE_INT_32,
                             tokens, seq_bytes, &tok_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, c->position_mode == 1 ? 2 : 1,
                             c->position_mode == 1 ? position_shape : seq_shape,
                             IREE_HAL_ELEMENT_TYPE_INT_32, positions,
                             position_bytes, &pos_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                             &real_len, sizeof(int32_t), &len_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_inputs_push_back_buffer_view(&call, tok_bv), cleanup,
      rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_inputs_push_back_buffer_view(&call, pos_bv), cleanup,
      rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_inputs_push_back_buffer_view(&call, len_bv), cleanup,
      rc);
  XLA_CHECK_GOTO(iree_runtime_call_invoke(&call, 0), cleanup, rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_outputs_pop_front_buffer_view(&call, &output), cleanup,
      rc);
  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &kc),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &vc),
                 cleanup, rc);
  if (xla_validate_kv_pair(c, kc, vc, 4, 1) != 0) {
    rc = 1;
    goto cleanup;
  }
  XLA_CHECK_GOTO(
      xla_read_logits(c, output, out_diagnostics,
                      (iree_host_size_t)diagnostic_len),
      cleanup, rc);
  rc = xla_store_prefill_slot(c, slot, kc, vc, NULL);

cleanup:
  if (mode_bv) iree_hal_buffer_view_release(mode_bv);
  if (output) iree_hal_buffer_view_release(output);
  if (kc) iree_hal_buffer_view_release(kc);
  if (vc) iree_hal_buffer_view_release(vc);
  if (tok_bv) iree_hal_buffer_view_release(tok_bv);
  if (pos_bv) iree_hal_buffer_view_release(pos_bv);
  if (len_bv) iree_hal_buffer_view_release(len_bv);
  if (call_initialized) iree_runtime_call_deinitialize(&call);
  return rc;
}

static int xla_llama_prefill_embeddings_impl(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* dense_ple,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    int32_t real_len, int32_t vocab, int32_t* out_token, float* out_logits,
    const int32_t* kv_layer_rows, int32_t kv_width, float* out_kv) {
  if (!c || real_len <= 0 || real_len > c->context_capacity ||
      position_mode != c->position_mode) {
    fprintf(stderr,
            "xla_llama_prefill_embeddings: real_len=%d context_capacity=%d mode=%d bundle_mode=%d\n",
            real_len, c ? c->context_capacity : 0, position_mode,
            c ? c->position_mode : -1);
    return 1;
  }
  if (xla_require_kv(c, "xla_llama_prefill_embeddings", slot) != 0) return 1;
  if (!c->has_prefill_embeddings) {
    fprintf(stderr,
            "xla_llama_prefill_embeddings: this bundle has no embeddings prefill entry\n");
    return 1;
  }
  int64_t embeddings_dims[2] = {c->context_capacity, c->hidden_size};
  int64_t positions_1d_dims[1] = {c->context_capacity};
  int64_t positions_mrope_dims[2] = {3, c->context_capacity};
  int64_t bias_dims[2] = {c->context_capacity, c->context_capacity};
  int64_t dense_ple_dims[3] = {
      c->context_capacity, c->dense_ple_layers, c->dense_ple_hidden};
  if (xla_validate_tensor_desc("embeddings", embeddings, 0, 2,
                               embeddings_dims) != 0 ||
      xla_validate_tensor_desc(
          "positions", positions, 1, position_mode == 1 ? 2 : 1,
          position_mode == 1 ? positions_mrope_dims : positions_1d_dims) !=
          0 ||
      xla_validate_tensor_desc("attention_bias", attention_bias, 0, 2,
                               bias_dims) != 0) {
    return 1;
  }
  if ((c->prefill_embeddings_kind == 0 && dense_ple != NULL) ||
      (c->prefill_embeddings_kind == 1 &&
       xla_validate_tensor_desc("dense_ple", dense_ple, 0, 3,
                                dense_ple_dims) != 0)) {
    fprintf(stderr,
            "xla_llama_prefill_embeddings: dense PLE does not match bundle kind\n");
    return 1;
  }
  // The descriptor check above proves the buffer holds exactly
  // `context_capacity` positions per axis, so every slot reaches the graph's
  // RoPE gather and must be bounded here (issue #2954).
  if (xla_check_prefill_positions(
          "xla_llama_prefill_embeddings", (const int32_t*)positions->data,
          c->context_capacity, position_mode == 1 ? 3 : 1,
          c->context_capacity) != 0) {
    return 1;
  }
  bool batched = slot >= 0;
  if ((!batched && !out_token) ||
      (batched && (slot >= c->rg_bsz || vocab <= 0 || !out_logits))) {
    fprintf(stderr,
            "xla_llama_prefill_embeddings: invalid slot/output/vocab contract\n");
    return 1;
  }
  if (c->prefill_embeddings_chunk > 0) {
    const xla_chunk_input in = {
        .entry = "prefill_embeddings.main",
        .chunk = c->prefill_embeddings_chunk,
        .adapter_mode = adapter_mode,
        .real_len = real_len,
        .embeddings = (const float*)embeddings->data,
        .bias = (const float*)attention_bias->data,
        .positions = (const int32_t*)positions->data,
    };
    const xla_chunk_output out = {
        .token = batched ? NULL : out_token,
        .logits = batched ? out_logits : NULL,
        .vocab = vocab,
        .kv_layer_rows = kv_layer_rows,
        .kv_width = kv_width,
        .kv = out_kv,
    };
    return xla_prefill_in_chunks(c, "xla_llama_prefill_embeddings", slot, &in,
                                 &out);
  }

  int rc = 0;
  bool call_initialized = false;
  iree_runtime_call_t call;
  iree_hal_buffer_view_t* mode_bv = NULL;
  iree_hal_buffer_view_t* embeddings_bv = NULL;
  iree_hal_buffer_view_t* dense_ple_bv = NULL;
  iree_hal_buffer_view_t* positions_bv = NULL;
  iree_hal_buffer_view_t* len_bv = NULL;
  iree_hal_buffer_view_t* bias_bv = NULL;
  iree_hal_buffer_view_t* output = NULL;
  iree_hal_buffer_view_t* kc = NULL;
  iree_hal_buffer_view_t* vc = NULL;

  XLA_CHECK_GOTO(iree_runtime_call_initialize_by_name(
                     c->session,
                     iree_make_cstring_view(
                         c->prefill_embeddings_kind == 1
                             ? "prefill_embeddings_ple.main"
                             : "prefill_embeddings.main"),
                     &call),
                 cleanup, rc);
  call_initialized = true;
  for (int32_t i = 0; i < c->n_weights; ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->weights[i]),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(
      xla_push_adapter_modes(c, &call, &adapter_mode, 1, false, &mode_bv),
      cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, embeddings, &embeddings_bv), cleanup, rc);
  if (dense_ple) {
    XLA_CHECK_GOTO(xla_alloc_desc_bv(c, dense_ple, &dense_ple_bv), cleanup, rc);
  }
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, positions, &positions_bv), cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                             &real_len, sizeof(int32_t), &len_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, attention_bias, &bias_bv), cleanup, rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_inputs_push_back_buffer_view(&call, embeddings_bv),
      cleanup, rc);
  if (dense_ple_bv) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, dense_ple_bv),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(
      iree_runtime_call_inputs_push_back_buffer_view(&call, positions_bv),
      cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, len_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, bias_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_invoke(&call, 0), cleanup, rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_outputs_pop_front_buffer_view(&call, &output), cleanup,
      rc);
  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &kc),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &vc),
                 cleanup, rc);
  if (xla_validate_kv_pair(c, kc, vc, 4, 1) != 0) {
    rc = 1;
    goto cleanup;
  }

  if (batched) {
    XLA_CHECK_GOTO(
        xla_read_logits(c, output, out_logits, (iree_host_size_t)vocab),
        cleanup, rc);
    rc = xla_read_selected_kv(c, kc, vc, -1, kv_layer_rows, real_len, kv_width,
                              out_kv);
    if (rc != 0) goto cleanup;
    rc = xla_store_prefill_slot(c, slot, kc, vc, NULL);
  } else {
    XLA_CHECK_GOTO(xla_read_token(c, output, out_token), cleanup, rc);
    iree_hal_buffer_view_t* old_k = c->kcache;
    iree_hal_buffer_view_t* old_v = c->vcache;
    c->kcache = kc;
    c->vcache = vc;
    c->kv_import_pending = 1;
    kc = NULL;
    vc = NULL;
    if (old_k) iree_hal_buffer_view_release(old_k);
    if (old_v) iree_hal_buffer_view_release(old_v);
  }

cleanup:
  if (mode_bv) iree_hal_buffer_view_release(mode_bv);
  if (output) iree_hal_buffer_view_release(output);
  if (kc) iree_hal_buffer_view_release(kc);
  if (vc) iree_hal_buffer_view_release(vc);
  if (embeddings_bv) iree_hal_buffer_view_release(embeddings_bv);
  if (dense_ple_bv) iree_hal_buffer_view_release(dense_ple_bv);
  if (positions_bv) iree_hal_buffer_view_release(positions_bv);
  if (len_bv) iree_hal_buffer_view_release(len_bv);
  if (bias_bv) iree_hal_buffer_view_release(bias_bv);
  if (call_initialized) iree_runtime_call_deinitialize(&call);
  return rc;
}

int xla_llama_prefill_embeddings(
    xla_ctx* c, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    int32_t real_len, int32_t* out_token) {
  return xla_llama_prefill_embeddings_impl(
      c, -1, adapter_mode, position_mode, embeddings, NULL, positions,
      attention_bias, real_len, 0, out_token, NULL, NULL, 0, NULL);
}

int xla_llama_prefill_embeddings_slot_logits(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    int32_t real_len, int32_t vocab, float* out_logits) {
  return xla_llama_prefill_embeddings_impl(
      c, slot, adapter_mode, position_mode, embeddings, NULL, positions,
      attention_bias, real_len, vocab, NULL, out_logits, NULL, 0, NULL);
}

int xla_llama_prefill_embeddings_slot_diagnostics(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    int32_t real_len, int32_t vocab, const int32_t* kv_layer_rows,
    int32_t kv_width, float* out_logits, float* out_kv) {
  return xla_llama_prefill_embeddings_impl(
      c, slot, adapter_mode, position_mode, embeddings, NULL, positions,
      attention_bias, real_len, vocab, NULL, out_logits, kv_layer_rows,
      kv_width, out_kv);
}

// Diagnostics-only: the K/V slice at 0-based position `real_len - 1` that every
// decoder layer reads from a prefilled batch slot. Unlike the entry above it
// also serves bundles without an embeddings prefill (Gemma 4 E2B / E4B), whose
// slots are seeded by the token prefill (issue #4248).
int xla_llama_read_slot_kv(xla_ctx* c, int32_t slot,
                           const int32_t* kv_layer_rows, int32_t real_len,
                           int32_t kv_width, float* out_kv) {
  if (!c || !out_kv || slot < 0 || slot >= c->rg_bsz || !c->rg_valid ||
      !c->rg_valid[slot] || !c->kcache_b || !c->vcache_b) {
    fprintf(stderr,
            "xla_llama_read_slot_kv: slot %d holds no prefilled KV\n", slot);
    return 1;
  }
  return xla_read_selected_kv(c, c->kcache_b, c->vcache_b, slot, kv_layer_rows,
                              real_len, kv_width, out_kv);
}

int xla_llama_prefill_embeddings_ple(
    xla_ctx* c, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* dense_ple, const xla_tensor_desc* positions,
    const xla_tensor_desc* attention_bias, int32_t real_len,
    int32_t* out_token) {
  return xla_llama_prefill_embeddings_impl(
      c, -1, adapter_mode, position_mode, embeddings, dense_ple, positions,
      attention_bias, real_len, 0, out_token, NULL, NULL, 0, NULL);
}

int xla_llama_prefill_embeddings_ple_slot_logits(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* dense_ple, const xla_tensor_desc* positions,
    const xla_tensor_desc* attention_bias, int32_t real_len, int32_t vocab,
    float* out_logits) {
  return xla_llama_prefill_embeddings_impl(
      c, slot, adapter_mode, position_mode, embeddings, dense_ple, positions,
      attention_bias, real_len, vocab, NULL, out_logits, NULL, 0, NULL);
}

static int xla_llama_prefill_embeddings_deepstack_impl(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    const xla_tensor_desc* visual_positions,
    const xla_tensor_desc* layer_features,
    const xla_tensor_desc* layer_indices, int32_t actual_layer_count,
    int32_t actual_visual_count, int32_t real_len, int32_t vocab,
    int32_t* out_token, float* out_logits, int32_t state_count,
    float* out_states) {
  if (!c || !c->has_deepstack || position_mode != c->position_mode ||
      real_len <= 0 ||
      real_len > c->context_capacity ||
      actual_layer_count != c->deepstack_layers ||
      actual_visual_count < 0 ||
      actual_visual_count > c->deepstack_visual_positions) {
    fprintf(stderr,
            "xla_llama_prefill_embeddings_deepstack: invalid bundle/mode/count/length contract\n");
    return 1;
  }
  if (xla_require_kv(c, "xla_llama_prefill_embeddings_deepstack", slot) != 0) {
    return 1;
  }
  int64_t embeddings_dims[2] = {c->context_capacity, c->hidden_size};
  int64_t positions_1d_dims[1] = {c->context_capacity};
  int64_t positions_mrope_dims[2] = {3, c->context_capacity};
  int64_t bias_dims[2] = {c->context_capacity, c->context_capacity};
  int64_t visual_position_dims[1] = {c->deepstack_visual_positions};
  int64_t layer_feature_dims[3] = {
      c->deepstack_layers, c->deepstack_visual_positions, c->hidden_size};
  int64_t layer_index_dims[1] = {c->deepstack_layers};
  if (xla_validate_tensor_desc("embeddings", embeddings, 0, 2,
                               embeddings_dims) != 0 ||
      xla_validate_tensor_desc(
          "positions", positions, 1, position_mode == 1 ? 2 : 1,
          position_mode == 1 ? positions_mrope_dims : positions_1d_dims) != 0 ||
      xla_validate_tensor_desc("attention_bias", attention_bias, 0, 2,
                               bias_dims) != 0 ||
      xla_validate_tensor_desc("deepstack.visual_positions", visual_positions,
                               1, 1, visual_position_dims) != 0 ||
      xla_validate_tensor_desc("deepstack.layer_features", layer_features, 0,
                               3, layer_feature_dims) != 0 ||
      xla_validate_tensor_desc("deepstack.layer_indices", layer_indices, 1, 1,
                               layer_index_dims) != 0) {
    return 1;
  }

  const int32_t* visual = (const int32_t*)visual_positions->data;
  const int32_t* layers = (const int32_t*)layer_indices->data;
  const float* features = (const float*)layer_features->data;
  for (int32_t i = 0; i < actual_visual_count; ++i) {
    if (visual[i] < 0 || visual[i] >= real_len ||
        (i > 0 && visual[i] <= visual[i - 1])) {
      fprintf(stderr,
              "xla_llama_prefill_embeddings_deepstack: visual positions must be sorted, unique, and in range\n");
      return 1;
    }
  }
  for (int32_t i = actual_visual_count;
       i < c->deepstack_visual_positions; ++i) {
    if (visual[i] != -1) {
      fprintf(stderr,
              "xla_llama_prefill_embeddings_deepstack: padded visual positions must be -1\n");
      return 1;
    }
  }
  for (int32_t i = 0; i < actual_layer_count; ++i) {
    if (layers[i] != c->deepstack_target_layers[i] || layers[i] < 0 ||
        layers[i] >= c->model_layers) {
      fprintf(stderr,
              "xla_llama_prefill_embeddings_deepstack: layer indices disagree with compiled targets\n");
      return 1;
    }
  }
  size_t feature_count =
      (size_t)c->deepstack_layers *
      (size_t)c->deepstack_visual_positions * (size_t)c->hidden_size;
  for (size_t i = 0; i < feature_count; ++i) {
    if (!isfinite(features[i])) {
      fprintf(stderr,
              "xla_llama_prefill_embeddings_deepstack: non-finite layer feature\n");
      return 1;
    }
  }
  for (int32_t layer = 0; layer < c->deepstack_layers; ++layer) {
    for (int32_t visual_index = actual_visual_count;
         visual_index < c->deepstack_visual_positions; ++visual_index) {
      size_t offset =
          ((size_t)layer * (size_t)c->deepstack_visual_positions +
           (size_t)visual_index) *
          (size_t)c->hidden_size;
      for (int32_t hidden = 0; hidden < c->hidden_size; ++hidden) {
        if (features[offset + (size_t)hidden] != 0.0f) {
          fprintf(stderr,
                  "xla_llama_prefill_embeddings_deepstack: padded feature rows must be zero\n");
          return 1;
        }
      }
    }
  }

  bool batched = slot >= 0;
  bool diagnostics = out_states != NULL;
  size_t expected_state_count =
      (size_t)c->deepstack_layers * (size_t)c->context_capacity *
      (size_t)c->hidden_size;
  if ((!batched && !out_token) ||
      (batched && (slot >= c->rg_bsz || vocab <= 0 || !out_logits)) ||
      (diagnostics &&
       (!c->has_prefill_diagnostics || state_count <= 0 ||
        (size_t)state_count != expected_state_count)) ||
      (!diagnostics && state_count != 0)) {
    fprintf(stderr,
            "xla_llama_prefill_embeddings_deepstack: invalid slot/output/vocab contract\n");
    return 1;
  }

  int rc = 0;
  bool call_initialized = false;
  iree_runtime_call_t call;
  iree_hal_buffer_view_t* mode_bv = NULL;
  iree_hal_buffer_view_t* embeddings_bv = NULL;
  iree_hal_buffer_view_t* positions_bv = NULL;
  iree_hal_buffer_view_t* len_bv = NULL;
  iree_hal_buffer_view_t* bias_bv = NULL;
  iree_hal_buffer_view_t* visual_bv = NULL;
  iree_hal_buffer_view_t* features_bv = NULL;
  iree_hal_buffer_view_t* layers_bv = NULL;
  iree_hal_buffer_view_t* actual_layers_bv = NULL;
  iree_hal_buffer_view_t* actual_visual_bv = NULL;
  iree_hal_buffer_view_t* output = NULL;
  iree_hal_buffer_view_t* kc = NULL;
  iree_hal_buffer_view_t* vc = NULL;
  iree_hal_buffer_view_t* states = NULL;

  const char* entry = diagnostics
                          ? "prefill_embeddings_deepstack_diagnostics.main"
                          : "prefill_embeddings_deepstack.main";
  XLA_CHECK_GOTO(iree_runtime_call_initialize_by_name(
                     c->session, iree_make_cstring_view(entry), &call),
                 cleanup, rc);
  call_initialized = true;
  for (int32_t i = 0; i < c->n_weights; ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->weights[i]),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(
      xla_push_adapter_modes(c, &call, &adapter_mode, 1, false, &mode_bv),
      cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, embeddings, &embeddings_bv), cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, positions, &positions_bv), cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                             &real_len, sizeof(int32_t), &len_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, attention_bias, &bias_bv), cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, visual_positions, &visual_bv), cleanup,
                 rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, layer_features, &features_bv), cleanup,
                 rc);
  XLA_CHECK_GOTO(xla_alloc_desc_bv(c, layer_indices, &layers_bv), cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                             &actual_layer_count, sizeof(int32_t),
                             &actual_layers_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 0, NULL, IREE_HAL_ELEMENT_TYPE_INT_32,
                             &actual_visual_count, sizeof(int32_t),
                             &actual_visual_bv),
                 cleanup, rc);
  iree_hal_buffer_view_t* inputs[] = {
      embeddings_bv, positions_bv, len_bv,          bias_bv, visual_bv,
      features_bv,   layers_bv,    actual_layers_bv, actual_visual_bv};
  for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, inputs[i]),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(iree_runtime_call_invoke(&call, 0), cleanup, rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_outputs_pop_front_buffer_view(&call, &output), cleanup,
      rc);
  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &kc),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &vc),
                 cleanup, rc);
  if (diagnostics) {
    XLA_CHECK_GOTO(
        iree_runtime_call_outputs_pop_front_buffer_view(&call, &states),
        cleanup, rc);
  }
  if (xla_validate_kv_pair(c, kc, vc, 4, 1) != 0) {
    rc = 1;
    goto cleanup;
  }
  if (batched) {
    XLA_CHECK_GOTO(
        xla_read_logits(c, output, out_logits, (iree_host_size_t)vocab),
        cleanup, rc);
    if (diagnostics) {
      XLA_CHECK_GOTO(
          xla_read_logits(c, states, out_states, (iree_host_size_t)state_count),
          cleanup, rc);
    }
    rc = xla_store_prefill_slot(c, slot, kc, vc, NULL);
  } else {
    XLA_CHECK_GOTO(xla_read_token(c, output, out_token), cleanup, rc);
    iree_hal_buffer_view_t* old_k = c->kcache;
    iree_hal_buffer_view_t* old_v = c->vcache;
    c->kcache = kc;
    c->vcache = vc;
    c->kv_import_pending = 1;
    kc = NULL;
    vc = NULL;
    if (old_k) iree_hal_buffer_view_release(old_k);
    if (old_v) iree_hal_buffer_view_release(old_v);
  }

cleanup:
  if (mode_bv) iree_hal_buffer_view_release(mode_bv);
  if (output) iree_hal_buffer_view_release(output);
  if (kc) iree_hal_buffer_view_release(kc);
  if (vc) iree_hal_buffer_view_release(vc);
  if (states) iree_hal_buffer_view_release(states);
  if (embeddings_bv) iree_hal_buffer_view_release(embeddings_bv);
  if (positions_bv) iree_hal_buffer_view_release(positions_bv);
  if (len_bv) iree_hal_buffer_view_release(len_bv);
  if (bias_bv) iree_hal_buffer_view_release(bias_bv);
  if (visual_bv) iree_hal_buffer_view_release(visual_bv);
  if (features_bv) iree_hal_buffer_view_release(features_bv);
  if (layers_bv) iree_hal_buffer_view_release(layers_bv);
  if (actual_layers_bv) iree_hal_buffer_view_release(actual_layers_bv);
  if (actual_visual_bv) iree_hal_buffer_view_release(actual_visual_bv);
  if (call_initialized) iree_runtime_call_deinitialize(&call);
  return rc;
}

int xla_llama_prefill_embeddings_deepstack(
    xla_ctx* c, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    const xla_tensor_desc* visual_positions,
    const xla_tensor_desc* layer_features,
    const xla_tensor_desc* layer_indices, int32_t actual_layer_count,
    int32_t actual_visual_count, int32_t real_len, int32_t* out_token) {
  return xla_llama_prefill_embeddings_deepstack_impl(
      c, -1, adapter_mode, position_mode, embeddings, positions,
      attention_bias, visual_positions, layer_features, layer_indices,
      actual_layer_count, actual_visual_count, real_len, 0, out_token, NULL, 0,
      NULL);
}

int xla_llama_prefill_embeddings_deepstack_slot_logits(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    const xla_tensor_desc* visual_positions,
    const xla_tensor_desc* layer_features,
    const xla_tensor_desc* layer_indices, int32_t actual_layer_count,
    int32_t actual_visual_count, int32_t real_len, int32_t vocab,
    float* out_logits) {
  return xla_llama_prefill_embeddings_deepstack_impl(
      c, slot, adapter_mode, position_mode, embeddings, positions,
      attention_bias, visual_positions, layer_features, layer_indices,
      actual_layer_count, actual_visual_count, real_len, vocab, NULL,
      out_logits, 0, NULL);
}

int xla_llama_prefill_embeddings_deepstack_slot_diagnostics(
    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,
    const xla_tensor_desc* embeddings,
    const xla_tensor_desc* positions, const xla_tensor_desc* attention_bias,
    const xla_tensor_desc* visual_positions,
    const xla_tensor_desc* layer_features,
    const xla_tensor_desc* layer_indices, int32_t actual_layer_count,
    int32_t actual_visual_count, int32_t real_len, int32_t vocab,
    int32_t state_count, float* out_logits, float* out_states) {
  return xla_llama_prefill_embeddings_deepstack_impl(
      c, slot, adapter_mode, position_mode, embeddings, positions,
      attention_bias, visual_positions, layer_features, layer_indices,
      actual_layer_count, actual_visual_count, real_len, vocab, NULL,
      out_logits, state_count, out_states);
}

// Ragged decode_step: token[B], pos[B], cache_len[B] (per row), rank-5 KV ->
// `[B, vocab]` LOGITS (copied to host `out_logits`); advances the resident rank-5
// KV in place. The caller (engine) samples a token per row. Inactive rows
// (token/pos/cache_len 0) are masked no-ops whose logits the caller discards.
static int xla_llama_decode_ragged_inner(
    xla_ctx* c, int32_t bsz, const int32_t* adapter_modes,
    const int32_t* tokens,
    const int32_t* positions, int32_t position_mode,
    const int32_t* cache_len, int32_t vocab, float* out_logits) {
  if (!c || !adapter_modes || !tokens || !positions || !cache_len ||
      !out_logits || vocab <= 0) {
    fprintf(stderr,
            "xla_llama_decode_ragged_logits: invalid context/mode/token/"
            "position/length/vocab/output contract\n");
    return 1;
  }
#ifdef MLXCEL_XLA_TEST_SUPPORT
  if (c->rg_decode_failure) return c->rg_decode_failure;
#endif
  bool state_ready = true;
  for (int32_t i = 0; i < c->n_state; ++i) {
    if (!c->sscache_b[i]) state_ready = false;
  }
  if (bsz != c->rg_bsz || (c->has_kv && (!c->kcache_b || !c->vcache_b)) ||
      !state_ready || c->position_mode != position_mode) {
    fprintf(stderr,
            "xla_llama_decode_ragged_logits: bsz=%d configured=%d mode=%d bundle_mode=%d or KV/state is uninitialized\n",
            bsz, c->rg_bsz, position_mode, c->position_mode);
    return 1;
  }
  for (int32_t i = 0; i < bsz; ++i) {
    // The graph gathers the embedding table with this id and clamps nothing, so
    // an out-of-vocabulary row would be an out-of-bounds device read.
    if (tokens[i] < 0 || tokens[i] >= vocab) {
      fprintf(stderr,
              "xla_llama_decode_ragged_logits: row=%d token=%d outside [0,%d)\n",
              i, tokens[i], vocab);
      return 1;
    }
    if (cache_len[i] < 0 || cache_len[i] >= c->context_capacity) {
      fprintf(stderr,
              "xla_llama_decode_ragged_logits: row=%d cache_len=%d context_capacity=%d\n",
              i, cache_len[i], c->context_capacity);
      return 1;
    }
    int32_t position_count = position_mode == 1 ? 3 : 1;
    // The engine sends an inactive row as all zeros (token, positions and
    // cache_len); anything else is a row it expects to advance.
    bool active = tokens[i] != 0 || cache_len[i] != 0;
    for (int32_t axis = 0; axis < position_count; ++axis) {
      int32_t coordinate = positions[i * position_count + axis];
      if (coordinate != 0) active = true;
      if (coordinate < 0 ||
          (position_mode == 0 && coordinate != cache_len[i])) {
        fprintf(stderr,
                "xla_llama_decode_ragged_logits: row=%d axis=%d coordinate=%d cache_len=%d\n",
                i, axis, coordinate, cache_len[i]);
        return 1;
      }
      // The ragged graph indexes the [context_capacity, rot] RoPE table by this
      // coordinate, so a value at or past the capacity is an out-of-bounds
      // device read. The Rust caller rejects first; this keeps a direct C
      // caller from bypassing that bound (issue #2923).
      if (coordinate >= c->context_capacity) {
        fprintf(stderr,
                "xla_llama_decode_ragged_logits: row=%d axis=%d coordinate=%d "
                "context_capacity=%d\n",
                i, axis, coordinate, c->context_capacity);
        return 1;
      }
    }
    // A row whose KV was only half-written (or never stored) must not reach
    // the graph: decoding it would read a torn prompt. Inactive rows are
    // exempt because they are exactly the all-zero rows the engine uses for
    // free slots (issue #2923).
    if (active && (!c->rg_valid || !c->rg_valid[i])) {
      fprintf(stderr,
              "xla_llama_decode_ragged_logits: row=%d slot=%d token=%d "
              "cache_len=%d is active but its KV slot is not valid\n",
              i, i, tokens[i], cache_len[i]);
      return 1;
    }
  }

  int rc = 0;
  bool call_initialized = false;
  iree_runtime_call_t call;
  iree_hal_buffer_view_t* mode_bv = NULL;
  iree_hal_buffer_view_t* tok_bv = NULL;
  iree_hal_buffer_view_t* pos_bv = NULL;
  iree_hal_buffer_view_t* len_bv = NULL;
  iree_hal_buffer_view_t* logits_out = NULL;
  iree_hal_buffer_view_t* kc = NULL;
  iree_hal_buffer_view_t* vc = NULL;
  iree_hal_buffer_view_t* old_k = NULL;
  iree_hal_buffer_view_t* old_v = NULL;
  iree_hal_buffer_view_t* states[XLA_MAX_STATE] = {NULL};
  iree_hal_buffer_view_t* old_states[XLA_MAX_STATE] = {NULL};

  XLA_CHECK_GOTO(iree_runtime_call_initialize_by_name(
                     c->session, iree_make_cstring_view("decode_step.main"),
                     &call),
                 cleanup, rc);
  call_initialized = true;
  for (int32_t i = 0; i < c->n_weights; i++) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->weights[i]),
        cleanup, rc);
  }
  XLA_CHECK_GOTO(
      xla_push_adapter_modes(c, &call, adapter_modes, bsz, true, &mode_bv),
      cleanup, rc);
  iree_hal_dim_t vshape[1] = {(iree_hal_dim_t)bsz};
  iree_hal_dim_t position_shape[2] = {(iree_hal_dim_t)bsz, 3};
  iree_host_size_t vbytes = (iree_host_size_t)bsz * sizeof(int32_t);
  iree_host_size_t position_bytes =
      vbytes * (position_mode == 1 ? 3 : 1);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 1, vshape, IREE_HAL_ELEMENT_TYPE_INT_32,
                              tokens, vbytes, &tok_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, position_mode == 1 ? 2 : 1,
                              position_mode == 1 ? position_shape : vshape,
                              IREE_HAL_ELEMENT_TYPE_INT_32, positions,
                              position_bytes, &pos_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(xla_alloc_bv(c, 1, vshape, IREE_HAL_ELEMENT_TYPE_INT_32,
                              cache_len, vbytes, &len_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, tok_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, pos_bv),
                 cleanup, rc);
  XLA_CHECK_GOTO(iree_runtime_call_inputs_push_back_buffer_view(&call, len_bv),
                 cleanup, rc);
  if (c->has_kv) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->kcache_b),
        cleanup, rc);
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->vcache_b),
        cleanup, rc);
  }
  // Per-slot recurrent state, in spec order after the KV (issue #3340).
  for (int32_t i = 0; i < c->n_state; ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_inputs_push_back_buffer_view(&call, c->sscache_b[i]),
        cleanup, rc);
  }

  XLA_CHECK_GOTO(iree_runtime_call_invoke(&call, 0), cleanup, rc);
  XLA_CHECK_GOTO(
      iree_runtime_call_outputs_pop_front_buffer_view(&call, &logits_out),
      cleanup, rc);
  if (c->has_kv) {
    XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &kc),
                   cleanup, rc);
    XLA_CHECK_GOTO(iree_runtime_call_outputs_pop_front_buffer_view(&call, &vc),
                   cleanup, rc);
    if (xla_validate_kv_pair(c, kc, vc, 5, 2) != 0 ||
        iree_hal_buffer_view_shape_dim(kc, 0) != (iree_hal_dim_t)c->rg_bsz) {
      fprintf(stderr, "xla_llama_decode_ragged_logits: output batch shape mismatch\n");
      rc = 1;
      goto cleanup;
    }
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    XLA_CHECK_GOTO(
        iree_runtime_call_outputs_pop_front_buffer_view(&call, &states[i]),
        cleanup, rc);
    if (xla_validate_batch_state(c, i, states[i]) != 0) {
      rc = 1;
      goto cleanup;
    }
  }
  // Read back before adopting the new cache: a failed readback must leave the
  // resident KV pair in place rather than swap in a pair the caller never saw.
  XLA_CHECK_GOTO(
      xla_read_logits(c, logits_out, out_logits,
                      (iree_host_size_t)bsz * (iree_host_size_t)vocab),
      cleanup, rc);
  if (c->has_kv) {
    old_k = c->kcache_b;
    old_v = c->vcache_b;
    c->kcache_b = kc;
    c->vcache_b = vc;
    kc = NULL;
    vc = NULL;
  }
  for (int32_t i = 0; i < c->n_state; ++i) {
    old_states[i] = c->sscache_b[i];
    c->sscache_b[i] = states[i];
    states[i] = NULL;
  }

cleanup:
  if (mode_bv) iree_hal_buffer_view_release(mode_bv);
  if (logits_out) iree_hal_buffer_view_release(logits_out);
  if (kc) iree_hal_buffer_view_release(kc);
  if (vc) iree_hal_buffer_view_release(vc);
  if (tok_bv) iree_hal_buffer_view_release(tok_bv);
  if (pos_bv) iree_hal_buffer_view_release(pos_bv);
  if (len_bv) iree_hal_buffer_view_release(len_bv);
  if (call_initialized) iree_runtime_call_deinitialize(&call);
  // The call held its own references to the old pair; drop ours once it can no
  // longer read them.
  if (old_k) iree_hal_buffer_view_release(old_k);
  if (old_v) iree_hal_buffer_view_release(old_v);
  for (int32_t i = 0; i < XLA_MAX_STATE; ++i) {
    if (states[i]) iree_hal_buffer_view_release(states[i]);
    if (old_states[i]) iree_hal_buffer_view_release(old_states[i]);
  }
  return rc;
}

// A failed ragged decode on a bundle that threads recurrent state invalidates
// every slot (issue #3340, the #3339 security-review carry-over). A partly run
// step leaves no trustworthy per-row state to continue from, so every row is
// refused until its slot is prefilled again, mirroring the torn-store flag.
// Attention-only bundles keep their resident KV and their slot flags: a failed
// step never swaps in a cache the caller did not see.
static int xla_llama_decode_ragged_impl(
    xla_ctx* c, int32_t bsz, const int32_t* adapter_modes,
    const int32_t* tokens, const int32_t* positions, int32_t position_mode,
    const int32_t* cache_len, int32_t vocab, float* out_logits) {
  int rc = xla_llama_decode_ragged_inner(c, bsz, adapter_modes, tokens,
                                         positions, position_mode, cache_len,
                                         vocab, out_logits);
  if (rc != 0 && c && c->n_state > 0 && c->rg_valid) {
    memset(c->rg_valid, 0, (size_t)c->rg_bsz);
  }
  return rc;
}


int xla_llama_decode_ragged_logits(xla_ctx* c, int32_t bsz,
                                   const int32_t* adapter_modes,
                                   const int32_t* tokens,
                                   const int32_t* positions,
                                   const int32_t* cache_len, int32_t vocab,
                                   float* out_logits) {
  return xla_llama_decode_ragged_impl(c, bsz, adapter_modes, tokens, positions,
                                      0, cache_len, vocab, out_logits);
}

int xla_llama_decode_ragged_mrope_logits(
    xla_ctx* c, int32_t bsz, const int32_t* adapter_modes,
    const int32_t* tokens,
    const int32_t* positions, const int32_t* cache_len, int32_t vocab,
    float* out_logits) {
  return xla_llama_decode_ragged_impl(c, bsz, adapter_modes, tokens, positions,
                                      1, cache_len, vocab, out_logits);
}

void xla_llama_free(xla_ctx* c) {
  if (!c) return;
  if (c->weights) {
    for (int32_t i = 0; i < c->n_weights; i++) {
      if (c->weights[i]) iree_hal_buffer_view_release(c->weights[i]);
    }
    free(c->weights);
  }
  if (c->kcache) iree_hal_buffer_view_release(c->kcache);
  if (c->vcache) iree_hal_buffer_view_release(c->vcache);
  if (c->kcache_b) iree_hal_buffer_view_release(c->kcache_b);
  if (c->vcache_b) iree_hal_buffer_view_release(c->vcache_b);
  xla_release_state(c);  // also the per-slot state set
  xla_release_step_scalars(c);
  free(c->rg_valid);
  free(c->deepstack_target_layers);
  if (c->session) iree_runtime_session_release(c->session);
  if (c->device) iree_hal_device_release(c->device);
  if (c->instance) iree_runtime_instance_release(c->instance);
  free(c);
}
