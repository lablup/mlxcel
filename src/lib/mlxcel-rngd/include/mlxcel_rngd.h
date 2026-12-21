/*
 * Copyright 2025-2026 Lablup Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * mlxcel RNGD plugin interface, version 1.
 *
 * The plugin is a shared library that runs models on FuriosaAI RNGD chips.
 * This header is the whole contract: mlxcel links no plugin, and the plugin
 * links no mlxcel. The host loads the library at run time and calls
 * `mlxr_plugin_entry`, which returns the table of functions below.
 *
 * The interface is RNGD's, not a general accelerator's: it names the chip's
 * cores, its paged cache and that cache's page format, so that a host can
 * move keys and values computed elsewhere, such as on a GPU, into it.
 *
 * Division of labour. The plugin loads a checkpoint onto a device, stores the
 * KV cache and runs calls. The host schedules requests, assigns cache blocks
 * to sequences, samples tokens, and decides what a call computes. The plugin
 * never chooses a block and never reads a token on the host's behalf.
 *
 * Calls. A sequence is a list of block IDs for each cache group; block `j` of
 * a paged group holds positions `j * block_tokens .. (j + 1) * block_tokens`.
 * A request appends tokens after the `cached` positions the sequence's blocks
 * already hold, and names the appended rows whose outputs it wants back. One
 * `forward` takes several requests and returns a call handle once the device
 * accepted the work; `call_wait` and `call_read` block until it finished.
 *
 * Cache pages. Block `j` of one layer of a paged group is the layer's bytes
 * `j * block_bytes .. (j + 1) * block_bytes`: `block_tokens` positions, each
 * its key and then its value, each `width` BF16 elements (KV heads by head
 * dimension), so `block_bytes = block_tokens * 2 * width * 2`. Keys are as
 * attention reads them, after the positional rotation. `cache_import` and
 * `cache_read` move positions between host arrays and these pages, and
 * `cache_export` hands the pages themselves to a peer device.
 *
 * Rules every function follows:
 *
 * - It returns an `mlxr_status`. On anything but `MLXR_OK` no output argument
 *   is written, and `last_error` returns a message for the calling thread
 *   that stays valid until that thread's next call into the plugin.
 * - It never unwinds or throws across this boundary; a failure it cannot
 *   classify is `MLXR_INTERNAL`.
 * - Every struct the host passes starts with `struct_size`, which the host
 *   sets to `sizeof` of the struct as this header declares it. A plugin
 *   refuses a size it does not know with `MLXR_INVALID`. Every struct the
 *   plugin fills also starts with `struct_size`, set by the host; the plugin
 *   writes no byte past it.
 * - Strings are NUL-terminated UTF-8. A plugin copies what it keeps.
 * - Handles are opaque and owned by the host, which frees each exactly once
 *   with the matching `*_free` or `device_close`, after every handle made
 *   from it. Freeing NULL does nothing.
 * - Handles made from one device are used by one thread at a time. Different
 *   devices may be used from different threads at once.
 * - After `MLXR_DEVICE` the device and every handle made from it are unusable
 *   except to free; the host frees them, or restarts the process.
 */

#ifndef MLXCEL_RNGD_H
#define MLXCEL_RNGD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The interface version this header declares. A change that breaks a built
 * plugin raises it; additions go at the end of `mlxr_api` and of the structs,
 * behind `struct_size`. */
#define MLXR_ABI_VERSION 1u

/* The symbol the host looks up. */
#define MLXR_PLUGIN_ENTRY_SYMBOL "mlxr_plugin_entry"

typedef int32_t mlxr_status;
enum {
  MLXR_OK = 0,
  /* The input is malformed or breaks a rule of the call. */
  MLXR_INVALID = 1,
  /* The input is well formed, and this plugin or model does not serve it. */
  MLXR_UNSUPPORTED = 2,
  /* The device failed. See the rule above. */
  MLXR_DEVICE = 3,
  /* The plugin failed in a way it cannot classify. */
  MLXR_INTERNAL = 4
};

/* What a call returns of each row it keeps. */
typedef uint32_t mlxr_output;
enum {
  /* In `mlxr_load_options`: whatever the model returns by default. */
  MLXR_OUTPUT_DEFAULT = 0,
  /* The row's greedy token ID: one element. */
  MLXR_OUTPUT_TOKENS = 1,
  /* The row's score of every token: `output_width` elements. */
  MLXR_OUTPUT_SCORES = 2,
  /* The row's hidden values: `output_width` elements. */
  MLXR_OUTPUT_HIDDEN = 3
};

typedef uint32_t mlxr_dtype;
enum {
  MLXR_DTYPE_I32 = 1,
  MLXR_DTYPE_F32 = 2,
  MLXR_DTYPE_BF16 = 3,
  MLXR_DTYPE_F16 = 4,
  MLXR_DTYPE_F8E4M3 = 5
};

/* The appended rows of a request whose outputs a call returns. */
typedef uint32_t mlxr_keep;
enum {
  /* None: the request only writes its keys and values. */
  MLXR_KEEP_NONE = 0,
  /* The last appended row. */
  MLXR_KEEP_LAST = 1,
  /* Every appended row, in position order. */
  MLXR_KEEP_ALL = 2,
  /* Appended rows `keep_begin .. keep_end`, in position order. */
  MLXR_KEEP_RANGE = 3
};

/* What the blocks of a cache group hold. */
typedef uint32_t mlxr_group_kind;
enum {
  /* Keys and values of positions, a block of positions each. */
  MLXR_GROUP_PAGED = 1,
  /* A recurrent state a block. */
  MLXR_GROUP_STATE = 2,
  /* Keys and values of `cross_length` encoder positions. */
  MLXR_GROUP_CROSS = 3
};

/* Bits of `mlxr_api.capabilities`. */
#define MLXR_CAP_ADAPTERS (1u << 0)        /* adapter_load, adapter_free */
#define MLXR_CAP_CACHE_EXPORT (1u << 1)    /* cache_export */
#define MLXR_CAP_CACHE_IMPORT (1u << 4)    /* cache_import, cache_read */
#define MLXR_CAP_DEVICE_TOKENS (1u << 2)   /* mlxr_request.token_source */
#define MLXR_CAP_MULTI_CHIP (1u << 3)      /* placements of several chips */

/* Bits of `mlxr_load_options.flags`. */
#define MLXR_LOAD_BATCH_INVARIANT (1u << 0) /* a row's values do not depend on
                                               the other rows of its calls */
#define MLXR_LOAD_ADAPTERS (1u << 1)        /* load a model whose calls take
                                               adapters */

typedef struct mlxr_device mlxr_device;
typedef struct mlxr_model mlxr_model;
typedef struct mlxr_cache mlxr_cache;
typedef struct mlxr_call mlxr_call;
typedef struct mlxr_adapter mlxr_adapter;

/* The chips a device opens, in the order the model's shards take them. */
typedef struct mlxr_placement {
  uint32_t struct_size;
  /* Zero: the plugin's default cores of each chip. Else cores
   * `core_begin .. core_end` of each chip. */
  uint32_t core_begin;
  uint32_t core_end;
  uint32_t chip_count;
  /* `chip_count` chip indices, as the plugin's device numbering gives them. */
  const uint32_t *chips;
} mlxr_placement;

/* The choices of one load. */
typedef struct mlxr_load_options {
  uint32_t struct_size;
  /* `MLXR_LOAD_*` bits. */
  uint32_t flags;
  /* The checkpoint directory: `config.json` beside its weight files. */
  const char *checkpoint;
  /* NULL, or JSON that replaces the directory's `config.json`. */
  const char *config_json;
  /* NULL, or an architecture name that replaces the config's. */
  const char *architecture;
  /* NULL, or the name of a quantization to apply while loading. */
  const char *quantization;
  /* What each kept row returns; `MLXR_OUTPUT_DEFAULT` for the model's own. */
  mlxr_output output;
  /* Zero for the model's own, else the dtype the cache stores. */
  mlxr_dtype cache_dtype;
  /* Zero for the model's own, else the chips to split the model over. */
  uint32_t chips;
  uint32_t reserved;
} mlxr_load_options;

/* What a load would serve, as far as the checkpoint's config tells without
 * a weight or a device. */
typedef struct mlxr_model_summary {
  uint32_t struct_size;
  /* Chips the device must open for the load. */
  uint32_t chips;
  /* What each kept row returns, or `MLXR_OUTPUT_DEFAULT` when only the
   * loaded model tells. */
  mlxr_output output;
  /* The dtype the cache stores, or zero when only the loaded model tells. */
  mlxr_dtype cache_dtype;
} mlxr_model_summary;

/* What a loaded model's calls hold and return. */
typedef struct mlxr_limits {
  uint32_t struct_size;
  /* Chips the model runs on. */
  uint32_t chips;
  /* Positions a sequence reaches at most. */
  uint64_t window;
  /* Rows one `forward` takes at most, across its requests. */
  uint64_t rows;
  /* Zero, or the most requests of more than one row one `forward` takes. */
  uint64_t prompt_slots;
  /* What each kept row returns, never `MLXR_OUTPUT_DEFAULT`. */
  mlxr_output output;
  /* The element type of a kept row. */
  mlxr_dtype output_dtype;
  /* Elements of a kept row: 1 for tokens. */
  uint64_t output_width;
  /* Token IDs are `0 .. vocabulary`; zero when the model takes no tokens. */
  uint64_t vocabulary;
  /* Adapters one `forward` takes at most; zero when its calls take none. */
  uint32_t adapter_slots;
  /* The highest adapter rank the model takes. */
  uint32_t adapter_rank;
  /* Cache block formats: `cache_pool` indices `0 .. pools`. */
  uint32_t pools;
  /* Cache groups: `cache_group` indices `0 .. groups`. A request names a
   * list of blocks for each, in this order. */
  uint32_t groups;
} mlxr_limits;

/* A cache block format. */
typedef struct mlxr_cache_pool {
  uint32_t struct_size;
  uint32_t reserved;
  /* Positions one block holds. */
  uint64_t block_tokens;
  /* Bytes one block of one layer spans. */
  uint64_t block_bytes;
} mlxr_cache_pool;

/* Layers whose cache has one kind and takes its blocks from one pool. */
typedef struct mlxr_cache_group {
  uint32_t struct_size;
  /* Index of the group's pool. */
  uint32_t pool;
  mlxr_group_kind kind;
  /* The dtype the group stores. */
  mlxr_dtype dtype;
  /* The model layers the group caches: `layer_begin .. layer_end`. */
  uint64_t layer_begin;
  uint64_t layer_end;
  /* Zero when a row attends its whole history, else the positions it
   * attends back to. */
  uint64_t window;
  /* For `MLXR_GROUP_CROSS`: the encoder positions it holds. */
  uint64_t cross_length;
} mlxr_cache_group;

/* One sequence chunk of a call. */
typedef struct mlxr_request {
  uint32_t struct_size;
  mlxr_keep keep;
  /* The sequence's blocks: `groups` lists, list `g` of `block_counts[g]`
   * block IDs below the cache's block count. */
  const uint32_t *const *blocks;
  const uint64_t *block_counts;
  /* Positions the sequence's blocks already hold. */
  uint64_t cached;
  /* Rows the request appends, at positions `cached .. cached + rows`. */
  uint64_t rows;
  /* The appended rows' token IDs: either `rows` IDs here, or NULL. */
  const int32_t *tokens;
  /* With `tokens` NULL: a call that returned tokens, whose kept rows
   * `token_offset .. token_offset + rows` are the appended rows' IDs. The
   * source may still be running. Needs `MLXR_CAP_DEVICE_TOKENS`. */
  const mlxr_call *token_source;
  uint64_t token_offset;
  /* For `MLXR_KEEP_RANGE`. */
  uint64_t keep_begin;
  uint64_t keep_end;
  /* -1, or the index in the call's adapters of the one the rows run with. */
  int32_t adapter;
  uint32_t reserved;
} mlxr_request;

/* What a call returns. */
typedef struct mlxr_call_info {
  uint32_t struct_size;
  mlxr_output output;
  mlxr_dtype dtype;
  uint32_t reserved;
  /* Kept rows, by request and then position. */
  uint64_t rows;
  /* Elements of a row. */
  uint64_t width;
} mlxr_call_info;

/* One chip's storage of a paged cache group, for a peer device such as an
 * RDMA NIC to read and write directly. */
typedef struct mlxr_cache_region {
  uint32_t struct_size;
  /* A dma-buf of the storage, which the host closes; -1 when the plugin
   * exports none. */
  int32_t dmabuf;
  /* Where the group's first layer starts in the dma-buf. */
  uint64_t offset;
  /* Bytes the dma-buf spans. */
  uint64_t length;
  /* Bytes from one layer's first block to the next layer's; block `j` of
   * layer `l` is at `offset + l * layer_bytes + j * block_bytes`. */
  uint64_t layer_bytes;
  /* Layers the region holds back to back. */
  uint64_t layers;
} mlxr_cache_region;

/* Positions of one layer of a paged cache group, as host arrays. */
typedef struct mlxr_cache_rows {
  uint32_t struct_size;
  /* The paged group, by index. */
  uint32_t group;
  /* The layer, counted from the group's first. */
  uint64_t layer;
  /* The sequence's blocks of the group in position order, and how many. */
  const uint32_t *blocks;
  uint64_t block_count;
  /* The positions moved: the first `positions` that the blocks hold. */
  uint64_t positions;
  /* The arrays' element type: `MLXR_DTYPE_BF16`, `MLXR_DTYPE_F16` or
   * `MLXR_DTYPE_F32`. The plugin converts to and from the cache's own, to
   * the nearest value. */
  mlxr_dtype dtype;
  uint32_t reserved;
  /* Elements of one position's key, and of its value: KV heads by head
   * dimension, which must be the group's. */
  uint64_t width;
  /* `positions * width` elements each, position by position. `cache_import`
   * reads them and `cache_read` writes them. */
  void *keys;
  void *values;
} mlxr_cache_rows;

/* The functions of a plugin. Every pointer is set unless a comment names the
 * capability bit that announces it. */
typedef struct mlxr_api {
  /* `MLXR_ABI_VERSION` as the plugin was built with it. */
  uint32_t abi_version;
  /* `sizeof(mlxr_api)` as the plugin was built with it. */
  uint32_t struct_size;
  /* The plugin's name and version, for logs. */
  const char *name;
  const char *version;
  /* `MLXR_CAP_*` bits. */
  uint64_t capabilities;

  /* The calling thread's message for its last failed call. */
  const char *(*last_error)(void);

  /* Opens the chips of `placement`. */
  mlxr_status (*device_open)(const mlxr_placement *placement,
                             mlxr_device **device);
  void (*device_close)(mlxr_device *device);
  /* Waits for every call submitted on the device. */
  mlxr_status (*device_synchronize)(mlxr_device *device);

  /* What a load of `options` would serve, reading no weight and opening no
   * device, so the host knows the chips to open. Refuses what `model_load`
   * would refuse for the same options from the config alone. */
  mlxr_status (*model_inspect)(const mlxr_load_options *options,
                               mlxr_model_summary *summary);
  /* Loads the checkpoint's weights onto `device`. */
  mlxr_status (*model_load)(mlxr_device *device,
                            const mlxr_load_options *options,
                            mlxr_model **model);
  void (*model_free)(mlxr_model *model);
  mlxr_status (*model_limits)(const mlxr_model *model, mlxr_limits *limits);
  mlxr_status (*cache_pool)(const mlxr_model *model, uint32_t index,
                            mlxr_cache_pool *pool);
  mlxr_status (*cache_group)(const mlxr_model *model, uint32_t index,
                             mlxr_cache_group *group);

  /* The most blocks a cache of `model` can hold in the device memory that
   * is free now. */
  mlxr_status (*cache_capacity)(const mlxr_model *model, uint64_t *blocks);
  /* Allocates `blocks` blocks of every layer the model caches. */
  mlxr_status (*cache_new)(const mlxr_model *model, uint64_t blocks,
                           mlxr_cache **cache);
  void (*cache_free)(mlxr_cache *cache);
  /* `MLXR_CAP_CACHE_EXPORT`: chip `chip`'s storage of paged group `group`.
   * The host must keep any block a peer writes out of every call until the
   * write ended: the plugin cannot see it. */
  mlxr_status (*cache_export)(const mlxr_cache *cache, uint32_t group,
                              uint32_t chip, mlxr_cache_region *region);
  /* `MLXR_CAP_CACHE_IMPORT`: writes each entry's keys and values into its
   * blocks, and returns once every later call reads them. It leaves the
   * blocks' other positions as they were. An entry names distinct blocks,
   * and no two entries write the same position of a layer. */
  mlxr_status (*cache_import)(mlxr_cache *cache, const mlxr_cache_rows *rows,
                              size_t count);
  /* `MLXR_CAP_CACHE_IMPORT`: reads each entry's keys and values out of its
   * blocks, as the calls before this one left them. */
  mlxr_status (*cache_read)(mlxr_cache *cache, const mlxr_cache_rows *rows,
                            size_t count);

  /* `MLXR_CAP_ADAPTERS`: loads the adapter checkpoint in `directory` for
   * `model`. */
  mlxr_status (*adapter_load)(const mlxr_model *model, const char *directory,
                              mlxr_adapter **adapter);
  void (*adapter_free)(mlxr_adapter *adapter);

  /* Appends each request's rows to `cache` and returns once the device
   * accepted the work, before it finished. `adapters` holds
   * `adapter_count` adapters, any of which may be NULL. A request that
   * breaks a rule fails the whole call before anything reaches the device. */
  mlxr_status (*forward)(mlxr_model *model, mlxr_cache *cache,
                         const mlxr_request *requests, size_t request_count,
                         const mlxr_adapter *const *adapters,
                         size_t adapter_count, mlxr_call **call);
  mlxr_status (*call_info)(const mlxr_call *call, mlxr_call_info *info);
  /* Waits until the call finished. */
  mlxr_status (*call_wait)(mlxr_call *call);
  /* Waits, then copies kept rows `row_begin .. row_begin + row_count` to
   * `destination`, which holds `bytes` bytes: exactly the rows' size. */
  mlxr_status (*call_read)(mlxr_call *call, uint64_t row_begin,
                           uint64_t row_count, void *destination,
                           size_t bytes);
  void (*call_free)(mlxr_call *call);
} mlxr_api;

/* The one symbol a plugin exports. `host_abi_version` is the host's
 * `MLXR_ABI_VERSION`; the plugin returns its table, which lives as long as
 * the library, or NULL when it cannot serve that version. */
typedef const mlxr_api *(*mlxr_plugin_entry_fn)(uint32_t host_abi_version);

#if defined(_WIN32)
#define MLXR_EXPORT __declspec(dllexport)
#else
#define MLXR_EXPORT __attribute__((visibility("default")))
#endif

#ifdef MLXR_PLUGIN_IMPLEMENTATION
MLXR_EXPORT const mlxr_api *mlxr_plugin_entry(uint32_t host_abi_version);
#endif

#ifdef __cplusplus
}
#endif

#endif /* MLXCEL_RNGD_H */
