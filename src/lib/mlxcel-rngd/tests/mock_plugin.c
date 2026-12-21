/*
 * Copyright 2025-2026 Lablup Inc.
 * Licensed under the Apache License, Version 2.0.
 *
 * A plugin with no device, for the loader's tests: its model's next token is
 * the last token plus one, modulo its vocabulary of 100. It refuses every
 * struct whose `struct_size` is not its own `sizeof`, so the tests also check
 * the host's declarations against this header.
 */
#define MLXR_PLUGIN_IMPLEMENTATION
#include "mlxcel_rngd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VOCABULARY 100
#define WINDOW 64
#define ROWS 8
#define BLOCK_TOKENS 16
#define BLOCK_BYTES 64
#define LAYERS 2

struct mlxr_device { uint32_t chips; };
struct mlxr_model { mlxr_device *device; mlxr_output output; };
struct mlxr_cache { const mlxr_model *model; uint64_t blocks; uint8_t *pages; };
struct mlxr_call { mlxr_output output; uint64_t rows; int32_t *tokens; };

static _Thread_local char message[256];
static int live;

static mlxr_status fail(mlxr_status status, const char *reason) {
  snprintf(message, sizeof message, "%s", reason);
  return status;
}

static const char *last_error(void) { return message; }

/* Handles not yet freed, for the tests. */
MLXR_EXPORT int mlxr_mock_live(void) { return live; }

static mlxr_status device_open(const mlxr_placement *placement, mlxr_device **device) {
  if (placement->struct_size != sizeof *placement) return fail(MLXR_INVALID, "placement size");
  if (placement->chips[0] == 99) return fail(MLXR_UNSUPPORTED, "no chip 99");
  *device = malloc(sizeof **device);
  (*device)->chips = placement->chip_count;
  live++;
  return MLXR_OK;
}

static void device_close(mlxr_device *device) {
  if (device) { free(device); live--; }
}

static mlxr_status device_synchronize(mlxr_device *device) { (void)device; return MLXR_OK; }

static mlxr_status describe(const mlxr_load_options *options, uint32_t chips, mlxr_limits *limits) {
  if (options->struct_size != sizeof *options) return fail(MLXR_INVALID, "options size");
  if (limits->struct_size != sizeof *limits) return fail(MLXR_INVALID, "limits size");
  if (strstr(options->checkpoint, "missing")) return fail(MLXR_INVALID, "no such checkpoint");
  if (options->output == MLXR_OUTPUT_HIDDEN) return fail(MLXR_UNSUPPORTED, "no hidden rows");
  if (options->chips > 1) return fail(MLXR_UNSUPPORTED, "one chip a model");
  int scores = options->output == MLXR_OUTPUT_SCORES;
  limits->chips = chips;
  limits->window = WINDOW;
  limits->rows = ROWS;
  limits->prompt_slots = 0;
  limits->output = scores ? MLXR_OUTPUT_SCORES : MLXR_OUTPUT_TOKENS;
  limits->output_dtype = scores ? MLXR_DTYPE_F32 : MLXR_DTYPE_I32;
  limits->output_width = scores ? VOCABULARY : 1;
  limits->vocabulary = VOCABULARY;
  limits->adapter_slots = 0;
  limits->adapter_rank = 0;
  limits->pools = 1;
  limits->groups = 1;
  return MLXR_OK;
}

static mlxr_status model_inspect(const mlxr_load_options *options, mlxr_model_summary *summary) {
  if (summary->struct_size != sizeof *summary) return fail(MLXR_INVALID, "summary size");
  mlxr_limits limits = {.struct_size = sizeof limits};
  mlxr_status status = describe(options, 1, &limits);
  if (status != MLXR_OK) return status;
  summary->chips = 1;
  summary->output = limits.output;
  summary->cache_dtype = 0;
  return MLXR_OK;
}

static mlxr_status model_load(mlxr_device *device, const mlxr_load_options *options, mlxr_model **model) {
  mlxr_limits limits = {.struct_size = sizeof limits};
  mlxr_status status = describe(options, device->chips, &limits);
  if (status != MLXR_OK) return status;
  *model = malloc(sizeof **model);
  (*model)->device = device;
  (*model)->output = limits.output;
  live++;
  return MLXR_OK;
}

static void model_free(mlxr_model *model) {
  if (model) { free(model); live--; }
}

static mlxr_status model_limits(const mlxr_model *model, mlxr_limits *limits) {
  mlxr_load_options options = {.struct_size = sizeof options, .checkpoint = "", .output = model->output};
  return describe(&options, model->device->chips, limits);
}

static mlxr_status cache_pool(const mlxr_model *model, uint32_t index, mlxr_cache_pool *pool) {
  (void)model;
  if (pool->struct_size != sizeof *pool) return fail(MLXR_INVALID, "pool size");
  if (index != 0) return fail(MLXR_INVALID, "no such pool");
  pool->block_tokens = BLOCK_TOKENS;
  pool->block_bytes = BLOCK_BYTES;
  return MLXR_OK;
}

static mlxr_status cache_group(const mlxr_model *model, uint32_t index, mlxr_cache_group *group) {
  (void)model;
  if (group->struct_size != sizeof *group) return fail(MLXR_INVALID, "group size");
  if (index != 0) return fail(MLXR_INVALID, "no such group");
  group->pool = 0;
  group->kind = MLXR_GROUP_PAGED;
  group->dtype = MLXR_DTYPE_BF16;
  group->layer_begin = 0;
  group->layer_end = LAYERS;
  group->window = 0;
  group->cross_length = 0;
  return MLXR_OK;
}

static mlxr_status cache_capacity(const mlxr_model *model, uint64_t *blocks) {
  (void)model;
  *blocks = 1024;
  return MLXR_OK;
}

static mlxr_status cache_new(const mlxr_model *model, uint64_t blocks, mlxr_cache **cache) {
  if (blocks > 1024) return fail(MLXR_INVALID, "the device holds 1024 blocks");
  *cache = malloc(sizeof **cache);
  (*cache)->model = model;
  (*cache)->blocks = blocks;
  (*cache)->pages = calloc(LAYERS * blocks, BLOCK_BYTES);
  live++;
  return MLXR_OK;
}

static void cache_free(mlxr_cache *cache) {
  if (cache) { free(cache->pages); free(cache); live--; }
}

static mlxr_status cache_export(const mlxr_cache *cache, uint32_t group, uint32_t chip, mlxr_cache_region *region) {
  if (region->struct_size != sizeof *region) return fail(MLXR_INVALID, "region size");
  if (group != 0 || chip != 0) return fail(MLXR_INVALID, "no such group or chip");
  region->dmabuf = -1;
  region->offset = 4096;
  region->layer_bytes = cache->blocks * BLOCK_BYTES;
  region->layers = LAYERS;
  region->length = 4096 + LAYERS * region->layer_bytes;
  return MLXR_OK;
}

/* Moves positions between the entries' arrays and the cache's pages: a
 * position is its key and then its value, one BF16 element each. */
static mlxr_status move_rows(mlxr_cache *cache, const mlxr_cache_rows *rows, size_t count, int import) {
  for (size_t i = 0; i < count; i++) {
    const mlxr_cache_rows *entry = &rows[i];
    if (entry->struct_size != sizeof *entry) return fail(MLXR_INVALID, "rows size");
    if (entry->group != 0 || entry->layer >= LAYERS) return fail(MLXR_INVALID, "no such layer");
    if (entry->dtype != MLXR_DTYPE_BF16) return fail(MLXR_UNSUPPORTED, "the mock converts no dtype");
    if (entry->width != 1) return fail(MLXR_INVALID, "the group's width is 1");
    if (entry->positions > entry->block_count * BLOCK_TOKENS) return fail(MLXR_INVALID, "the blocks hold fewer positions");
    for (uint64_t position = 0; position < entry->positions; position++) {
      uint32_t block = entry->blocks[position / BLOCK_TOKENS];
      if (block >= cache->blocks) return fail(MLXR_INVALID, "no such block");
      uint16_t *row = (uint16_t *)(cache->pages + (entry->layer * cache->blocks + block) * BLOCK_BYTES) + position % BLOCK_TOKENS * 2;
      uint16_t *key = (uint16_t *)entry->keys + position, *value = (uint16_t *)entry->values + position;
      if (import) { row[0] = *key; row[1] = *value; } else { *key = row[0]; *value = row[1]; }
    }
  }
  return MLXR_OK;
}

static mlxr_status cache_import(mlxr_cache *cache, const mlxr_cache_rows *rows, size_t count) {
  return move_rows(cache, rows, count, 1);
}

static mlxr_status cache_read(mlxr_cache *cache, const mlxr_cache_rows *rows, size_t count) {
  return move_rows(cache, rows, count, 0);
}

static mlxr_status forward(mlxr_model *model, mlxr_cache *cache, const mlxr_request *requests,
                           size_t request_count, const mlxr_adapter *const *adapters,
                           size_t adapter_count, mlxr_call **call) {
  (void)adapters;
  if (adapter_count) return fail(MLXR_UNSUPPORTED, "no adapters");
  uint64_t kept = 0;
  for (size_t r = 0; r < request_count; r++) {
    const mlxr_request *request = &requests[r];
    if (request->struct_size != sizeof *request) return fail(MLXR_INVALID, "request size");
    uint64_t end = request->cached + request->rows;
    if (end > WINDOW) return fail(MLXR_INVALID, "past the window");
    if (request->block_counts[0] * BLOCK_TOKENS < end) return fail(MLXR_INVALID, "too few blocks");
    for (uint64_t b = 0; b < request->block_counts[0]; b++)
      if (request->blocks[0][b] >= cache->blocks) return fail(MLXR_INVALID, "no such block");
    if (!request->tokens && !request->token_source) return fail(MLXR_INVALID, "no tokens");
    if (request->tokens && request->tokens[0] == -7) return fail(MLXR_DEVICE, "the device stopped");
    switch (request->keep) {
      case MLXR_KEEP_NONE: break;
      case MLXR_KEEP_LAST: kept += 1; break;
      case MLXR_KEEP_ALL: kept += request->rows; break;
      case MLXR_KEEP_RANGE: kept += request->keep_end - request->keep_begin; break;
      default: return fail(MLXR_INVALID, "keep");
    }
  }
  mlxr_call *made = malloc(sizeof *made);
  made->output = model->output;
  made->rows = kept;
  made->tokens = malloc((kept ? kept : 1) * sizeof *made->tokens);
  uint64_t at = 0;
  for (size_t r = 0; r < request_count; r++) {
    const mlxr_request *request = &requests[r];
    uint64_t begin = 0, end = 0;
    switch (request->keep) {
      case MLXR_KEEP_LAST: begin = request->rows - 1; end = request->rows; break;
      case MLXR_KEEP_ALL: end = request->rows; break;
      case MLXR_KEEP_RANGE: begin = request->keep_begin; end = request->keep_end; break;
      default: break;
    }
    for (uint64_t row = begin; row < end; row++) {
      int32_t token = request->tokens ? request->tokens[row]
                                      : request->token_source->tokens[request->token_offset + row];
      made->tokens[at++] = (token + 1) % VOCABULARY;
    }
  }
  *call = made;
  live++;
  return MLXR_OK;
}

static mlxr_status call_info(const mlxr_call *call, mlxr_call_info *info) {
  if (info->struct_size != sizeof *info) return fail(MLXR_INVALID, "info size");
  int scores = call->output == MLXR_OUTPUT_SCORES;
  info->output = call->output;
  info->dtype = scores ? MLXR_DTYPE_F32 : MLXR_DTYPE_I32;
  info->rows = call->rows;
  info->width = scores ? VOCABULARY : 1;
  return MLXR_OK;
}

static mlxr_status call_wait(mlxr_call *call) { (void)call; return MLXR_OK; }

static mlxr_status call_read(mlxr_call *call, uint64_t row_begin, uint64_t row_count, void *destination, size_t bytes) {
  if (row_begin + row_count > call->rows) return fail(MLXR_INVALID, "no such rows");
  if (call->output == MLXR_OUTPUT_SCORES) {
    if (bytes != row_count * VOCABULARY * sizeof(float)) return fail(MLXR_INVALID, "destination size");
    float *scores = destination;
    memset(scores, 0, bytes);
    for (uint64_t row = 0; row < row_count; row++)
      scores[row * VOCABULARY + call->tokens[row_begin + row]] = 1.0f;
  } else {
    if (bytes != row_count * sizeof(int32_t)) return fail(MLXR_INVALID, "destination size");
    memcpy(destination, call->tokens + row_begin, bytes);
  }
  return MLXR_OK;
}

static void call_free(mlxr_call *call) {
  if (call) { free(call->tokens); free(call); live--; }
}

static const mlxr_api api = {
  .abi_version = MLXR_ABI_VERSION,
  .struct_size = sizeof(mlxr_api),
  .name = "mock",
  .version = "0.1",
  .capabilities = MLXR_CAP_CACHE_EXPORT | MLXR_CAP_CACHE_IMPORT | MLXR_CAP_DEVICE_TOKENS,
  .last_error = last_error,
  .device_open = device_open,
  .device_close = device_close,
  .device_synchronize = device_synchronize,
  .model_inspect = model_inspect,
  .model_load = model_load,
  .model_free = model_free,
  .model_limits = model_limits,
  .cache_pool = cache_pool,
  .cache_group = cache_group,
  .cache_capacity = cache_capacity,
  .cache_new = cache_new,
  .cache_free = cache_free,
  .cache_export = cache_export,
  .cache_import = cache_import,
  .cache_read = cache_read,
  .forward = forward,
  .call_info = call_info,
  .call_wait = call_wait,
  .call_read = call_read,
  .call_free = call_free,
};

const mlxr_api *mlxr_plugin_entry(uint32_t host_abi_version) {
  return host_abi_version == MLXR_ABI_VERSION ? &api : NULL;
}
