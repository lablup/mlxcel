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

// What IREE's CUDA pool holds between the chunks of a prefill (issue #4469).
// Test support, private to xla_iree.c. IREE does not expose its pools, so this
// asks the driver which pool a chunk result came from.
#ifndef MLXCEL_XLA_POOL_PROBE_H_
#define MLXCEL_XLA_POOL_PROBE_H_

#if defined(MLXCEL_XLA_TEST_SUPPORT) && defined(XLA_GATE_CUDA)

#include <dlfcn.h>

// From cuda.h, which the build does not need otherwise.
#define XLA_CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE 17
#define XLA_CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT 5

// IREE's CUDA driver, `cuda_buffer.h`; `CUdeviceptr` is 64 bits wide.
extern unsigned long long iree_hal_cuda_buffer_device_pointer(
    const iree_hal_buffer_t* buffer);

// Not the driver's "used" counter: IREE frees pool memory with `cuMemFree`, and
// after that the counter can stay above what is reserved.
static bool xla_pool_reserved(void* pool, uint64_t* out) {
  void* driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!driver) return false;
  int (*query)(void*, int, void*) =
      (int (*)(void*, int, void*))dlsym(driver, "cuMemPoolGetAttribute");
  bool ok = query && query(pool, XLA_CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, out) == 0;
  dlclose(driver);
  return ok;
}

// Without a release threshold the driver gives freed memory back at the next
// synchronization, not at the free. Force one, or a pool that keeps nothing
// still looks full.
static bool xla_pool_synchronize(void) {
  void* driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!driver) return false;
  int (*synchronize)(void) = (int (*)(void))dlsym(driver, "cuCtxSynchronize");
  bool ok = synchronize && synchronize() == 0;
  dlclose(driver);
  return ok;
}

static void* xla_pool_of(iree_hal_buffer_view_t* view) {
  void* driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!driver) return NULL;
  int (*query)(void*, int, unsigned long long) =
      (int (*)(void*, int, unsigned long long))dlsym(driver,
                                                     "cuPointerGetAttribute");
  void* pool = NULL;
  unsigned long long pointer = iree_hal_cuda_buffer_device_pointer(
      iree_hal_buffer_allocated_buffer(iree_hal_buffer_view_buffer(view)));
  if (!query ||
      query(&pool, XLA_CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, pointer) != 0) {
    pool = NULL;
  }
  dlclose(driver);
  return pool;
}

// Before a chunk: note what the previous one left in the pool.
static void xla_pool_probe_before_chunk(xla_ctx* c, int32_t start) {
  if (start == 0) {
    c->probe_pool = NULL;
    c->probe_kept = UINT64_MAX;
    return;
  }
  uint64_t reserved = 0;
  if (c->probe_pool && xla_pool_synchronize() &&
      xla_pool_reserved(c->probe_pool, &reserved) &&
      reserved < c->probe_kept) {
    c->probe_kept = reserved;
  }
}

// After a chunk, while its results are alive.
static void xla_pool_probe_after_chunk(xla_ctx* c,
                                       iree_hal_buffer_view_t* result) {
  if (result &&
      iree_string_view_equal(iree_hal_device_id(c->device), IREE_SV("cuda"))) {
    c->probe_pool = xla_pool_of(result);
  }
}

// `out` receives the least memory the pool had reserved before a later chunk of
// the last prefill, and what it has reserved now. Returns 0, or 1 when no later
// chunk ran.
int xla_test_pool_probe(const xla_ctx* c, uint64_t out[2]) {
  if (!c || !out || !c->probe_pool || c->probe_kept == UINT64_MAX) return 1;
  out[0] = c->probe_kept;
  return xla_pool_reserved(c->probe_pool, &out[1]) ? 0 : 1;
}

#else

static inline void xla_pool_probe_before_chunk(xla_ctx* c, int32_t start) {
  (void)c;
  (void)start;
}
static inline void xla_pool_probe_after_chunk(xla_ctx* c,
                                              iree_hal_buffer_view_t* result) {
  (void)c;
  (void)result;
}
#ifdef MLXCEL_XLA_TEST_SUPPORT
int xla_test_pool_probe(const xla_ctx* c, uint64_t out[2]) {
  (void)c;
  (void)out;
  return 1;
}
#endif

#endif

#endif  // MLXCEL_XLA_POOL_PROBE_H_
