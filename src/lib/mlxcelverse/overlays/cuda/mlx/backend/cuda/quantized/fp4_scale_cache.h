// Copyright 2026 Lablup Inc.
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

#pragma once

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/quantized/fp4_capability.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace mlx::core::cu {

// Each call site passes a distinct lambda type, separating dense, NVFP4
// expert and MXFP4 expert layouts. Only immutable row-contiguous uint8
// weight scales enter here. Activation scales are computed per invocation.
template <typename Tile>
array cached_fp4_scales(
    const array& scales,
    CommandEncoder& encoder,
    const Stream& stream,
    Fp4KernelVariant variant,
    Tile tile) {
  // A contiguous slice can start anywhere within a shared allocation.
  // Keep work on the producing stream until the tile has been consumed.
  using Key = std::tuple<int, int, Fp4KernelVariant, uintptr_t, int64_t>;
  const Key key{
      encoder.device().cuda_device(),
      stream.index,
      variant,
      reinterpret_cast<uintptr_t>(scales.data_shared_ptr().get()),
      scales.offset()};
  struct Entry {
    // Pin the storage against donation and address reuse without retaining
    // the input's computation graph.
    std::shared_ptr<array::Data> source;
    Shape shape;
    array tiled;
    uint64_t last_use;
  };
  static std::mutex mutex;
  static std::map<Key, Entry> cache;
  static uint64_t clock = 0;
  constexpr size_t kMaxEntries = 512;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end() && it->second.shape == scales.shape()) {
      it->second.last_use = ++clock;
      // A later miss can evict the tile before asynchronous work finishes.
      encoder.add_temporary(it->second.tiled);
      return it->second.tiled;
    }
  }
  array tiled = tile();
  std::lock_guard<std::mutex> lock(mutex);
  // Drop unloaded weights on cache misses. Bound even live views and
  // multiple slices that keep the same allocation alive for each other.
  for (auto it = cache.begin(); it != cache.end();) {
    if (it->second.source.use_count() == 1) {
      it = cache.erase(it);
    } else {
      ++it;
    }
  }
  cache.insert_or_assign(
      key, Entry{scales.data_shared_ptr(), scales.shape(), tiled, ++clock});
  if (cache.size() > kMaxEntries) {
    cache.erase(std::min_element(
        cache.begin(), cache.end(), [](const auto& a, const auto& b) {
          return a.second.last_use < b.second.last_use;
        }));
  }
  return tiled;
}

} // namespace mlx::core::cu
