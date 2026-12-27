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

// The chunked prefill driver (issue #4417). Private to xla_iree.c, which
// includes it once, after the KV and readback helpers it calls.
//
// A chunked `<entry>.main` computes C prompt rows at cache row `start` against
// the KV cache and returns the hidden row at `last_index` plus the C new K/V
// rows. The driver runs it ceil(real_len / C) times, writes the real rows into
// the cache device to device after each call, and runs `prefill.head` once on
// the last hidden row. Token and embeddings prompts, a single sequence and a
// batch slot all take this path.
#ifndef MLXCEL_XLA_PREFILL_CHUNK_H_
#define MLXCEL_XLA_PREFILL_CHUNK_H_

// The value of a masked cell of an additive attention bias: `neg_big` in the
// emitted graphs.
#define XLA_MASKED_BIAS (-1e30f)

typedef struct {
  const char* entry;  // "prefill.main" or "prefill_embeddings.main"
  int32_t chunk;
  int32_t adapter_mode;
  int32_t real_len;
  // Exactly one of `tokens` [S] and `embeddings` [S,H] is set, the latter with
  // its attention bias [S,S]. The Rust side has refused a bias that attends
  // past the end of a query's own chunk.
  const int32_t* tokens;
  const float* embeddings;
  const float* bias;
  const int32_t* positions;  // [S] or [3,S]
} xla_chunk_input;

// Where the results of one prompt go: exactly one of the two outputs is set.
typedef struct {
  int32_t* token;
  float* logits;
  int32_t vocab;
  // Diagnostics-only readback of the last position's K/V; see
  // xla_read_selected_kv.
  const int32_t* kv_layer_rows;
  int32_t kv_width;
  float* kv;
} xla_chunk_output;

// The host staging of one chunk's inputs, reused across chunks.
typedef struct {
  int32_t* tokens;
  float* embeddings;
  float* bias;
  int32_t* positions;
} xla_chunk_staging;

static void xla_chunk_staging_free(xla_chunk_staging* s) {
  free(s->tokens);
  free(s->embeddings);
  free(s->bias);
  free(s->positions);
}

// Cache rows a chunk reads before its own: every whole chunk before the last
// one of the capacity. The emitter's `past_rows` is the same formula, and the
// bias shape check of the call fails if the two ever differ.
static int32_t xla_chunk_past_rows(const xla_ctx* c, int32_t chunk) {
  return (c->context_capacity - 1) / chunk * chunk;
}

static int32_t xla_position_axes(const xla_ctx* c) {
  return c->position_mode == 1 ? 3 : 1;
}

static iree_status_t xla_chunk_staging_init(const xla_ctx* c,
                                            const xla_chunk_input* in,
                                            xla_chunk_staging* s) {
  size_t chunk = (size_t)in->chunk;
  size_t keys = chunk + (size_t)xla_chunk_past_rows(c, in->chunk);
  s->positions = (int32_t*)malloc(chunk * (size_t)xla_position_axes(c) *
                                  sizeof(int32_t));
  bool ok = s->positions != NULL;
  if (in->tokens) {
    s->tokens = (int32_t*)malloc(chunk * sizeof(int32_t));
    ok = ok && s->tokens;
  } else {
    s->embeddings =
        (float*)malloc(chunk * (size_t)c->hidden_size * sizeof(float));
    s->bias = (float*)malloc(chunk * keys * sizeof(float));
    ok = ok && s->embeddings && s->bias;
  }
  return ok ? iree_ok_status()
            : iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                               "chunked prefill staging");
}

// Fill the staging with rows [start, start + chunk) of the prompt. Rows past
// the capacity (the tail of the last chunk when the capacity is not a multiple
// of the chunk) repeat the last position and hold zeros: nothing reads them.
static void xla_chunk_staging_fill(const xla_ctx* c, const xla_chunk_input* in,
                                   int32_t start, xla_chunk_staging* s) {
  size_t cap = (size_t)c->context_capacity;
  size_t chunk = (size_t)in->chunk;
  size_t first = (size_t)start;
  size_t rows = cap - first < chunk ? cap - first : chunk;
  for (int32_t axis = 0; axis < xla_position_axes(c); ++axis) {
    const int32_t* from = in->positions + (size_t)axis * cap;
    int32_t* to = s->positions + (size_t)axis * chunk;
    for (size_t i = 0; i < chunk; ++i) {
      to[i] = from[first + i < cap ? first + i : cap - 1];
    }
  }
  if (in->tokens) {
    memset(s->tokens, 0, chunk * sizeof(int32_t));
    memcpy(s->tokens, in->tokens + first, rows * sizeof(int32_t));
    return;
  }
  size_t hidden = (size_t)c->hidden_size;
  memset(s->embeddings, 0, chunk * hidden * sizeof(float));
  memcpy(s->embeddings, in->embeddings + first * hidden,
         rows * hidden * sizeof(float));
  // The key axis is the cache rows [0, past), then the chunk's own rows. A
  // cache row at or after `start` is not part of this prompt yet.
  size_t past = (size_t)xla_chunk_past_rows(c, in->chunk);
  size_t keys = past + chunk;
  for (size_t i = 0; i < chunk * keys; ++i) s->bias[i] = XLA_MASKED_BIAS;
  for (size_t i = 0; i < rows; ++i) {
    const float* from = in->bias + (first + i) * cap;
    float* to = s->bias + i * keys;
    memcpy(to, from, first * sizeof(float));
    memcpy(to + past, from + first, rows * sizeof(float));
  }
  // A padded row past the capacity attends itself, so its softmax stays finite.
  for (size_t i = rows; i < chunk; ++i) s->bias[i * keys + past + i] = 0.0f;
}

static iree_status_t xla_call_push_weights(xla_ctx* c,
                                           iree_runtime_call_t* call) {
  for (int32_t i = 0; i < c->n_weights; ++i) {
    IREE_RETURN_IF_ERROR(
        iree_runtime_call_inputs_push_back_buffer_view(call, c->weights[i]));
  }
  return iree_ok_status();
}

// Upload one host tensor and push it; the call keeps its own reference.
static iree_status_t xla_call_push_host(xla_ctx* c, iree_runtime_call_t* call,
                                        iree_host_size_t rank,
                                        const iree_hal_dim_t* shape,
                                        iree_hal_element_type_t type,
                                        const void* data) {
  iree_host_size_t bytes = iree_hal_element_dense_byte_count(type);
  for (iree_host_size_t i = 0; i < rank; ++i) bytes *= shape[i];
  iree_hal_buffer_view_t* view = NULL;
  IREE_RETURN_IF_ERROR(xla_alloc_bv(c, rank, shape, type, data, bytes, &view));
  iree_status_t status =
      iree_runtime_call_inputs_push_back_buffer_view(call, view);
  iree_hal_buffer_view_release(view);
  return status;
}

static iree_status_t xla_chunk_push_inputs(xla_ctx* c, iree_runtime_call_t* call,
                                           const xla_chunk_input* in,
                                           const xla_chunk_staging* s,
                                           int32_t start, int32_t last_index,
                                           iree_hal_buffer_view_t* const kv[2]) {
  const iree_hal_element_type_t i32 = IREE_HAL_ELEMENT_TYPE_INT_32;
  const iree_hal_element_type_t f32 = IREE_HAL_ELEMENT_TYPE_FLOAT_32;
  iree_hal_dim_t chunk = (iree_hal_dim_t)in->chunk;
  IREE_RETURN_IF_ERROR(xla_call_push_weights(c, call));
  iree_hal_buffer_view_t* mode = NULL;
  iree_status_t pushed =
      xla_push_adapter_modes(c, call, &in->adapter_mode, 1, false, &mode);
  if (mode) iree_hal_buffer_view_release(mode);
  IREE_RETURN_IF_ERROR(pushed);
  if (in->tokens) {
    iree_hal_dim_t shape[1] = {chunk};
    IREE_RETURN_IF_ERROR(
        xla_call_push_host(c, call, 1, shape, i32, s->tokens));
  } else {
    iree_hal_dim_t shape[2] = {chunk, (iree_hal_dim_t)c->hidden_size};
    IREE_RETURN_IF_ERROR(
        xla_call_push_host(c, call, 2, shape, f32, s->embeddings));
  }
  iree_hal_dim_t positions[2] = {3, chunk};
  bool mrope = c->position_mode == 1;
  IREE_RETURN_IF_ERROR(xla_call_push_host(c, call, mrope ? 2 : 1,
                                          mrope ? positions : positions + 1,
                                          i32, s->positions));
  IREE_RETURN_IF_ERROR(xla_call_push_host(c, call, 0, NULL, i32, &start));
  IREE_RETURN_IF_ERROR(xla_call_push_host(c, call, 0, NULL, i32, &last_index));
  for (int32_t i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(
        iree_runtime_call_inputs_push_back_buffer_view(call, kv[i]));
  }
  if (!in->tokens) {
    iree_hal_dim_t shape[2] = {
        chunk, chunk + (iree_hal_dim_t)xla_chunk_past_rows(c, in->chunk)};
    IREE_RETURN_IF_ERROR(xla_call_push_host(c, call, 2, shape, f32, s->bias));
  }
  return iree_ok_status();
}

// Write the first `rows` of the chunk results `fresh` [L,C,h,d] into rows
// [start, start + rows) of every layer of `kv` [L,S,h,d], as one submission.
static iree_status_t xla_chunk_store_rows(xla_ctx* c, int32_t chunk,
                                          int32_t start, int32_t rows,
                                          iree_hal_buffer_view_t* const fresh[2],
                                          iree_hal_buffer_view_t* const kv[2]) {
  const iree_hal_dim_t* dims = c->prefill_kv_dims;
  for (int32_t i = 0; i < 2; ++i) {
    if (iree_hal_buffer_view_shape_rank(fresh[i]) != 4 ||
        iree_hal_buffer_view_element_type(fresh[i]) !=
            IREE_HAL_ELEMENT_TYPE_FLOAT_32 ||
        iree_hal_buffer_view_shape_dim(fresh[i], 0) != dims[0] ||
        iree_hal_buffer_view_shape_dim(fresh[i], 1) != (iree_hal_dim_t)chunk ||
        iree_hal_buffer_view_shape_dim(fresh[i], 2) != dims[2] ||
        iree_hal_buffer_view_shape_dim(fresh[i], 3) != dims[3]) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "chunk K/V rows disagree with the cache layout");
    }
  }
  if (rows == 0) return iree_ok_status();
  iree_host_size_t layers = (iree_host_size_t)dims[0];
  iree_hal_transfer_command_t* copies = (iree_hal_transfer_command_t*)calloc(
      layers * 2, sizeof(iree_hal_transfer_command_t));
  if (!copies) return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
  // `xla_llama_set_prefill_chunks` bounded the bytes of the whole cache.
  iree_device_size_t row = (iree_device_size_t)(dims[2] * dims[3]) *
                           sizeof(float);
  for (iree_host_size_t n = 0; n < layers * 2; ++n) {
    iree_host_size_t layer = n / 2;
    copies[n].type = IREE_HAL_TRANSFER_COMMAND_TYPE_COPY;
    copies[n].copy.source_buffer = iree_hal_buffer_view_buffer(fresh[n % 2]);
    copies[n].copy.source_offset = layer * (iree_device_size_t)chunk * row;
    copies[n].copy.target_buffer = iree_hal_buffer_view_buffer(kv[n % 2]);
    copies[n].copy.target_offset =
        (layer * dims[1] + (iree_device_size_t)start) * row;
    copies[n].copy.length = (iree_device_size_t)rows * row;
  }
  iree_hal_command_buffer_t* commands = NULL;
  iree_status_t status = iree_hal_create_transfer_command_buffer(
      c->device, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
      IREE_HAL_QUEUE_AFFINITY_ANY, layers * 2, copies, &commands);
  free(copies);
  iree_hal_semaphore_t* fence = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_create(c->device, IREE_HAL_QUEUE_AFFINITY_ANY,
                                       0ull, IREE_HAL_SEMAPHORE_FLAG_DEFAULT,
                                       &fence);
  }
  uint64_t done = 1ull;
  if (iree_status_is_ok(status)) {
    iree_hal_semaphore_list_t signal = {
        .count = 1, .semaphores = &fence, .payload_values = &done};
    status = iree_hal_device_queue_execute(
        c->device, IREE_HAL_QUEUE_AFFINITY_ANY, iree_hal_semaphore_list_empty(),
        signal, commands, iree_hal_buffer_binding_table_empty(),
        IREE_HAL_EXECUTE_FLAG_NONE);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_wait(fence, done, iree_infinite_timeout(),
                                     IREE_ASYNC_WAIT_FLAG_NONE);
  }
  if (fence) iree_hal_semaphore_release(fence);
  if (commands) iree_hal_command_buffer_release(commands);
  return status;
}

// Run one chunk and store its rows. `*hidden` receives the row at `last_index`.
static iree_status_t xla_run_prefill_chunk(xla_ctx* c, const xla_chunk_input* in,
                                           xla_chunk_staging* staging,
                                           int32_t start,
                                           iree_hal_buffer_view_t* const kv[2],
                                           iree_hal_buffer_view_t** hidden) {
  int32_t rows = in->real_len - start;
  if (rows > in->chunk) rows = in->chunk;
  xla_chunk_staging_fill(c, in, start, staging);
  iree_runtime_call_t call;
  IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
      c->session, iree_make_cstring_view(in->entry), &call));
  iree_hal_buffer_view_t* fresh[2] = {NULL, NULL};
  // An empty prompt reads row 0 of the padding, as the one-pass graph does.
  iree_status_t status = xla_chunk_push_inputs(
      c, &call, in, staging, start, rows > 0 ? rows - 1 : 0, kv);
  if (iree_status_is_ok(status)) status = iree_runtime_call_invoke(&call, 0);
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_outputs_pop_front_buffer_view(&call, hidden);
  }
  for (int32_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    status = iree_runtime_call_outputs_pop_front_buffer_view(&call, &fresh[i]);
  }
  if (iree_status_is_ok(status)) {
    status = xla_chunk_store_rows(c, in->chunk, start, rows, fresh, kv);
  }
  xla_pool_probe_after_chunk(c, fresh[0]);
  for (int32_t i = 0; i < 2; ++i) {
    if (fresh[i]) iree_hal_buffer_view_release(fresh[i]);
  }
  iree_runtime_call_deinitialize(&call);
  return status;
}

// Run every chunk of the prompt against `kv`, then the head on the last row.
static iree_status_t xla_run_prefill_chunks(xla_ctx* c, const xla_chunk_input* in,
                                            iree_hal_buffer_view_t* const kv[2],
                                            iree_hal_buffer_view_t** result) {
  xla_chunk_staging staging = {0};
  iree_hal_buffer_view_t* hidden = NULL;
  iree_status_t status = xla_chunk_staging_init(c, in, &staging);
  int32_t start = 0;
  while (iree_status_is_ok(status)) {
#ifdef MLXCEL_XLA_TEST_SUPPORT
    if (c->prefill_fail_chunk == start / in->chunk + 1) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "test hook: simulated failure of chunk %d",
                                c->prefill_fail_chunk);
      break;
    }
#endif
    xla_pool_probe_before_chunk(c, start);
    status = xla_run_prefill_chunk(c, in, &staging, start, kv, &hidden);
    if (in->real_len - start <= in->chunk) break;
    start += in->chunk;
    if (hidden) iree_hal_buffer_view_release(hidden);
    hidden = NULL;
  }
  xla_chunk_staging_free(&staging);
  if (iree_status_is_ok(status)) {
    iree_runtime_call_t call;
    status = iree_runtime_call_initialize_by_name(
        c->session, iree_make_cstring_view("prefill.head"), &call);
    if (iree_status_is_ok(status)) {
      status = xla_call_push_weights(c, &call);
      if (iree_status_is_ok(status)) {
        status = iree_runtime_call_inputs_push_back_buffer_view(&call, hidden);
      }
      if (iree_status_is_ok(status)) {
        status = iree_runtime_call_invoke(&call, 0);
      }
      if (iree_status_is_ok(status)) {
        status = iree_runtime_call_outputs_pop_front_buffer_view(&call, result);
      }
      iree_runtime_call_deinitialize(&call);
    }
  }
  if (hidden) iree_hal_buffer_view_release(hidden);
  return status;
}

static iree_status_t xla_chunk_read_output(xla_ctx* c,
                                           iree_hal_buffer_view_t* result,
                                           const xla_chunk_output* out) {
  return out->logits ? xla_read_logits(c, result, out->logits,
                                       (iree_host_size_t)out->vocab)
                     : xla_read_token(c, result, out->token);
}

static void xla_release_pair(iree_hal_buffer_view_t* kv[2]) {
  for (int32_t i = 0; i < 2; ++i) {
    if (kv[i]) iree_hal_buffer_view_release(kv[i]);
    kv[i] = NULL;
  }
}

static bool xla_is_prefill_cache(const xla_ctx* c,
                                 iree_hal_buffer_view_t* view) {
  if (!view || iree_hal_buffer_view_shape_rank(view) != 4 ||
      iree_hal_buffer_view_element_type(view) !=
          IREE_HAL_ELEMENT_TYPE_FLOAT_32) {
    return false;
  }
  for (int32_t i = 0; i < 4; ++i) {
    if (iree_hal_buffer_view_shape_dim(view, i) != c->prefill_kv_dims[i]) {
      return false;
    }
  }
  return true;
}

// Zero a cache another prompt has used. A chunk reads every past row and hides
// the unwritten ones by adding a large negative number to their scores, which
// hides any finite value but not a NaN or an infinity.
static iree_status_t xla_clear_cache(xla_ctx* c, iree_hal_buffer_view_t* cache) {
  return xla_zero_fill_device(c, iree_hal_buffer_view_buffer(cache),
                              c->prefill_kv_bytes);
}

// Prefill the single-sequence cache. The context owns no cache while the chunks
// run, so a failure leaves the decode nothing to continue from.
static iree_status_t xla_prefill_chunks_single(xla_ctx* c,
                                               const xla_chunk_input* in,
                                               const xla_chunk_output* out) {
  iree_hal_buffer_view_t* kv[2] = {c->kcache, c->vcache};
  c->kcache = NULL;
  c->vcache = NULL;
  c->kv_import_pending = 0;
  iree_status_t status = iree_ok_status();
  for (int32_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    if (xla_is_prefill_cache(c, kv[i])) {
      status = xla_clear_cache(c, kv[i]);
      continue;
    }
    if (kv[i]) iree_hal_buffer_view_release(kv[i]);
    kv[i] = NULL;
    status = xla_alloc_zeroed_bv(c, 4, c->prefill_kv_dims,
                                 IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                                 c->prefill_kv_bytes, &kv[i]);
  }
  iree_hal_buffer_view_t* result = NULL;
  if (iree_status_is_ok(status)) {
    status = xla_run_prefill_chunks(c, in, kv, &result);
  }
  if (iree_status_is_ok(status)) status = xla_chunk_read_output(c, result, out);
  if (result) iree_hal_buffer_view_release(result);
  if (!iree_status_is_ok(status)) {
    xla_release_pair(kv);
    return status;
  }
  c->kcache = kv[0];
  c->vcache = kv[1];
  c->kv_import_pending = 1;
  return iree_ok_status();
}

// View slot `slot` of a rank-5 batch cache as a rank-4 cache of its own.
static iree_status_t xla_slot_cache_view(xla_ctx* c, iree_hal_buffer_view_t* batch,
                                         int32_t slot,
                                         iree_hal_buffer_view_t** out) {
  iree_allocator_t host = iree_runtime_instance_host_allocator(c->instance);
  iree_hal_buffer_t* region = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_subspan(
      iree_hal_buffer_view_buffer(batch),
      (iree_device_size_t)slot * c->prefill_kv_bytes, c->prefill_kv_bytes, host,
      &region));
  iree_status_t status = iree_hal_buffer_view_create(
      region, 4, c->prefill_kv_dims, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, host, out);
  iree_hal_buffer_release(region);
  return status;
}

// Prefill batch slot `slot` in place. Only that slot's region is written, and
// the slot is valid again only after the last chunk, the head and the readback.
static iree_status_t xla_prefill_chunks_slot(xla_ctx* c, int32_t slot,
                                             const xla_chunk_input* in,
                                             const xla_chunk_output* out) {
  xla_invalidate_slot(c, slot);
  if (c->rg_per == 0) {
    c->rg_per = (iree_host_size_t)(c->prefill_kv_bytes / sizeof(float));
    memcpy(c->rg_dims, c->prefill_kv_dims, sizeof(c->rg_dims));
  } else if (memcmp(c->rg_dims, c->prefill_kv_dims, sizeof(c->rg_dims)) != 0) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "batch KV shape disagrees with the chunked prefill");
  }
  IREE_RETURN_IF_ERROR(xla_ensure_batch_kv(c));
  iree_hal_buffer_view_t* kv[2] = {NULL, NULL};
  iree_hal_buffer_view_t* result = NULL;
  iree_status_t status = xla_slot_cache_view(c, c->kcache_b, slot, &kv[0]);
  if (iree_status_is_ok(status)) {
    status = xla_slot_cache_view(c, c->vcache_b, slot, &kv[1]);
  }
  for (int32_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    status = xla_clear_cache(c, kv[i]);
  }
  if (iree_status_is_ok(status)) {
    status = xla_run_prefill_chunks(c, in, kv, &result);
  }
  if (iree_status_is_ok(status)) status = xla_chunk_read_output(c, result, out);
  if (iree_status_is_ok(status) &&
      xla_read_selected_kv(c, kv[0], kv[1], -1, out->kv_layer_rows,
                           in->real_len, out->kv_width, out->kv) != 0) {
    status = iree_make_status(IREE_STATUS_INTERNAL, "selected KV readback");
  }
  if (result) iree_hal_buffer_view_release(result);
  xla_release_pair(kv);
  if (iree_status_is_ok(status) && c->rg_valid) c->rg_valid[slot] = 1;
  return status;
}

// Prefill one prompt in chunks: into batch slot `slot`, or into the
// single-sequence cache when it is -1. The entry points validate every input
// before they get here. Returns 0 on success.
static int xla_prefill_in_chunks(xla_ctx* c, const char* caller, int32_t slot,
                                 const xla_chunk_input* in,
                                 const xla_chunk_output* out) {
  iree_status_t status = slot >= 0 ? xla_prefill_chunks_slot(c, slot, in, out)
                                   : xla_prefill_chunks_single(c, in, out);
  // The chunks shared one scratch buffer. Nothing uses it any more, also after
  // a failure.
  xla_llama_trim_pool(c);
  if (iree_status_is_ok(status)) return 0;
  int code = (int)iree_status_code(status);
  fprintf(stderr, "%s: chunked prefill failed (status %d):\n", caller, code);
  iree_status_fprint(stderr, status);
  iree_status_ignore(status);
  return code;
}

// Record how this context's prefill entries run: the tokens per chunk of the
// token and embeddings entries (0 for one pass) and the cache layout
// `[layers, S, heads, width]` a chunk reads. Called once, right after the
// context is created. Refuses a bundle whose modules disagree.
int xla_llama_set_prefill_chunks(xla_ctx* c, int32_t token_chunk,
                                 int32_t embeddings_chunk, int32_t kv_layers,
                                 int32_t kv_heads, int32_t kv_width) {
  if (!c || token_chunk < 0 || embeddings_chunk < 0) return 1;
  bool has_head = false;
  iree_vm_function_t head;
  iree_status_t found = iree_runtime_session_lookup_function(
      c->session, iree_make_cstring_view("prefill.head"), &head);
  has_head = iree_status_is_ok(found);
  iree_status_ignore(found);
  bool chunked = token_chunk > 0 || embeddings_chunk > 0;
  if (has_head != chunked || (chunked && (!c->has_kv || c->n_state > 0)) ||
      (embeddings_chunk > 0 &&
       (!c->has_prefill_embeddings || c->prefill_embeddings_kind != 0))) {
    fprintf(stderr,
            "xla_llama_set_prefill_chunks: token_chunk=%d embeddings_chunk=%d "
            "disagree with the bundle (prefill.head %s)\n",
            token_chunk, embeddings_chunk, has_head ? "present" : "absent");
    return 1;
  }
  if (!chunked) return 0;
  iree_hal_dim_t dims[4] = {kv_layers, c->context_capacity, kv_heads, kv_width};
  iree_device_size_t bytes = sizeof(float);
  for (int32_t i = 0; i < 4; ++i) {
    if (dims[i] <= 0 ||
        (iree_device_size_t)dims[i] > IREE_DEVICE_SIZE_MAX / bytes) {
      fprintf(stderr,
              "xla_llama_set_prefill_chunks: invalid KV layout [%d,%d,%d,%d]\n",
              kv_layers, c->context_capacity, kv_heads, kv_width);
      return 1;
    }
    bytes *= (iree_device_size_t)dims[i];
  }
  c->prefill_token_chunk = token_chunk;
  c->prefill_embeddings_chunk = embeddings_chunk;
  memcpy(c->prefill_kv_dims, dims, sizeof(dims));
  c->prefill_kv_bytes = bytes;
  return 0;
}

#ifdef MLXCEL_XLA_TEST_SUPPORT
// Fail the 1-based chunk `chunk` of every later chunked prefill; 0 clears it.
void xla_test_set_prefill_chunk_failure(xla_ctx* c, int32_t chunk) {
  if (c) c->prefill_fail_chunk = chunk;
}
#endif

#endif  // MLXCEL_XLA_PREFILL_CHUNK_H_
