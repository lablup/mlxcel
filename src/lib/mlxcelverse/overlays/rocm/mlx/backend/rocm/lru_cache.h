// Copyright © 2025 Apple Inc.

#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace mlx::core::rocm {

// Cache capacity from an environment variable (lablup/mlxcel#2051). Unset
// gives the default with no output. The value must be a whole decimal integer
// from 1 to INT_MAX, parsed like MLX_ROCM_GPU_WATCHDOG_SECS in device.cpp;
// anything else (empty, trailing junk such as "8abc", overflow, zero or a
// negative value) prints one line to stderr naming the variable and the
// default, and the default is used. std::stoul used to take "-1" as SIZE_MAX
// and "8abc" as 8, accept "0" (whose first put() then popped an empty list),
// and throw a bare "stoul" for anything else.
inline size_t capacity_from_env(const char* env_var, size_t default_capacity) {
  const char* env = std::getenv(env_var);
  if (!env) {
    return default_capacity;
  }
  char* end = nullptr;
  errno = 0;
  long v = std::strtol(env, &end, 10);
  if (end == env || *end != '\0' || errno == ERANGE || v <= 0 ||
      v > std::numeric_limits<int>::max()) {
    std::fprintf(
        stderr,
        "[ROCm] ignoring invalid %s=\"%s\" (expected a positive integer); "
        "using the default %zu\n",
        env_var,
        env,
        default_capacity);
    return default_capacity;
  }
  return static_cast<size_t>(v);
}

// LRU cache with byte-based keys
template <typename Key, typename Value>
class LRUBytesKeyCache {
 public:
  LRUBytesKeyCache(const char* env_var, size_t default_capacity)
      : capacity_(capacity_from_env(env_var, default_capacity)) {
    // put() evicts while size() >= capacity_, which pops an empty list at 0.
    if (capacity_ == 0) {
      throw std::runtime_error("LRUCache requires capacity > 0.");
    }
  }

  std::optional<Value> get(const Key& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = cache_map_.find(key);
    if (it == cache_map_.end()) {
      return std::nullopt;
    }
    // Move to front (most recently used)
    cache_list_.splice(cache_list_.begin(), cache_list_, it->second);
    return it->second->second;
  }

  void put(const Key& key, const Value& value) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = cache_map_.find(key);
    if (it != cache_map_.end()) {
      // Update existing entry and move to front
      it->second->second = value;
      cache_list_.splice(cache_list_.begin(), cache_list_, it->second);
      return;
    }

    // Evict if at capacity
    while (cache_list_.size() >= capacity_) {
      auto last = cache_list_.back();
      cache_map_.erase(last.first);
      cache_list_.pop_back();
    }

    // Insert new entry at front
    cache_list_.emplace_front(key, value);
    cache_map_[key] = cache_list_.begin();
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    cache_list_.clear();
    cache_map_.clear();
  }

  size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cache_list_.size();
  }

 private:
  size_t capacity_;
  std::list<std::pair<Key, Value>> cache_list_;
  std::unordered_map<Key, typename std::list<std::pair<Key, Value>>::iterator>
      cache_map_;
  mutable std::mutex mutex_;
};

// Simple LRU cache with size_t keys
template <typename Value>
class LRUCache {
 public:
  explicit LRUCache(size_t capacity) : capacity_(capacity) {
    if (capacity_ == 0) {
      throw std::runtime_error("LRUCache requires capacity > 0.");
    }
  }

  std::optional<Value> get(size_t key) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = cache_map_.find(key);
    if (it == cache_map_.end()) {
      return std::nullopt;
    }
    cache_list_.splice(cache_list_.begin(), cache_list_, it->second);
    return it->second->second;
  }

  void put(size_t key, const Value& value) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = cache_map_.find(key);
    if (it != cache_map_.end()) {
      it->second->second = value;
      cache_list_.splice(cache_list_.begin(), cache_list_, it->second);
      return;
    }

    while (cache_list_.size() >= capacity_) {
      auto last = cache_list_.back();
      cache_map_.erase(last.first);
      cache_list_.pop_back();
    }

    cache_list_.emplace_front(key, value);
    cache_map_[key] = cache_list_.begin();
  }

 private:
  size_t capacity_;
  std::list<std::pair<size_t, Value>> cache_list_;
  std::unordered_map<
      size_t,
      typename std::list<std::pair<size_t, Value>>::iterator>
      cache_map_;
  mutable std::mutex mutex_;
};

// LRU map with a fixed limit and no lock (lablup/mlxcel#4481): the caller owns
// the synchronization, or keeps one map per thread. `find` returns a pointer
// into the map, so a value need not be copyable; the pointer is valid until
// the next `put` or `erase`.
template <typename Key, typename Value, typename Hash = std::hash<Key>>
class BoundedLRUMap {
 public:
  explicit BoundedLRUMap(size_t limit) : limit_(limit) {
    if (limit_ == 0) {
      throw std::runtime_error("BoundedLRUMap requires a limit > 0.");
    }
  }

  // The entry, marked most recently used, or null.
  Value* find(const Key& key) {
    auto it = index_.find(key);
    if (it == index_.end()) {
      return nullptr;
    }
    entries_.splice(entries_.begin(), entries_, it->second);
    return &it->second->second;
  }

  // Inserts or replaces an entry. Returns how many others were evicted.
  size_t put(const Key& key, Value value) {
    if (Value* found = find(key)) {
      *found = std::move(value);
      return 0;
    }
    size_t evicted = 0;
    while (entries_.size() >= limit_) {
      index_.erase(entries_.back().first);
      entries_.pop_back();
      evicted++;
    }
    entries_.emplace_front(key, std::move(value));
    index_[key] = entries_.begin();
    return evicted;
  }

  void erase(const Key& key) {
    auto it = index_.find(key);
    if (it != index_.end()) {
      entries_.erase(it->second);
      index_.erase(it);
    }
  }

  size_t size() const {
    return entries_.size();
  }

 private:
  using Entries = std::list<std::pair<Key, Value>>;
  size_t limit_;
  Entries entries_;
  std::unordered_map<Key, typename Entries::iterator, Hash> index_;
};

} // namespace mlx::core::rocm
