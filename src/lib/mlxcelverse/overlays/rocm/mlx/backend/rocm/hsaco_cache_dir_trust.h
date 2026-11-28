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

// The opt-in trusted root of the JIT kernel disk cache (lablup/mlxcel#3527),
// POSIX only. hsaco_cache_dir.h includes it; like that header it has no HIP
// dependency, so scripts/mlxcelverse/rocm_hsaco_cache_test.sh runs it on any
// POSIX host. The rules are the CUDA overlay's ptx_cache_trust.h (#3503),
// copied rather than shared because a ROCm build never sees the CUDA overlay.
//
// MLXCEL_CACHE_TRUSTED_ROOT=<absolute dir> names an ancestor of the cache
// directory. The root and everything above it are not judged by owner or mode.
// Each component below it is created with mode 0700 if missing, opened with
// openat(O_NOFOLLOW) from its parent's descriptor, and must be a real directory
// owned by the current user (root does not count here) that neither group nor
// others can write. The directory that holds <arch> is pinned once per process
// and each architecture is opened from it; the <arch> descriptor is pinned too,
// and every entry is read and published through it (hsaco_cache_entry_ref), so
// what happens to the path after the descent does not decide what is loaded.
//
// Threat model, as for CUDA: another uid that can write the trusted root, or a
// directory above it, can delete or rename what sits in the root, or put a
// symlink or a directory of its own at the cache's first component. Each of
// those turns the cache off or cold, none gets a file it owns loaded, and none
// redirects a running process. Not covered: before the process first resolves
// the cache (its first kernel compile or load), it can rename another directory
// of this user that sits directly in the root to the cache's first component,
// and files there named and placed like cache entries would load. When
// MLX_HSACO_CACHE_DIR is the trusted root itself, each <arch> is such a first
// component, so the window reopens whenever a new architecture is first
// resolved. Putting MLXCEL_CACHE_DIR one level below the trusted root keeps
// mlxcel's directories, the model store included, inside one first component
// that is pinned from the first resolve on.

#pragma once

#if !defined(_WIN32)

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace mlx::core::rocm {

// Rule 1 of #3527: hand the cache the gid whose write access on a path
// component counts as the user's own, or a negative value for none (the state
// when this is never called). mlxcel's binaries pass the effective gid only
// when mlxcel-core's private_group.rs proves it private. Defined in
// jit_module.cpp; read when an architecture's cache directory is first
// resolved.
void set_hsaco_cache_trusted_group(std::int64_t gid);

// A valid MLXCEL_CACHE_TRUSTED_ROOT: the canonical root and the cache directory
// relative to it (one or more plain names).
struct HsacoTrustedRoot {
  std::filesystem::path root;
  std::filesystem::path below;
};

// Resolve MLXCEL_CACHE_TRUSTED_ROOT `value` against the absolute cache
// directory `cache_dir` as it was given, before any symlink in it is resolved.
// True with `out` set when the value names an existing directory that a proper
// prefix of `cache_dir` resolves to. Otherwise false, with `ignored` holding
// the reason for the "ignored" notice, or left empty for an empty value.
//
// The split is taken on the path as given so that the names below the root are
// the ones the caller asked for, and the descent opens exactly those without
// following a symlink. Splitting the canonical path would accept <root>/mlxcel
// after someone who can write the root replaced it with a symlink to another
// directory of this user. The shortest matching prefix is used, so a symlink
// below the root that points back at the root is refused by the descent too. `cache_dir` is
// normalized lexically; a `..` in it is not resolved through symlinks.
inline bool resolve_hsaco_trusted_root(
    const std::filesystem::path& value,
    const std::filesystem::path& cache_dir,
    HsacoTrustedRoot& out,
    std::string& ignored) {
  if (value.empty()) {
    return false;
  }
  if (!value.is_absolute()) {
    ignored = "must be an absolute path, got \"" + value.string() + "\"";
    return false;
  }
  std::error_code error;
  auto root = std::filesystem::canonical(value, error);
  if (error) {
    ignored = value.string() + " cannot be resolved (" + error.message() + ")";
    return false;
  }
  if (!std::filesystem::is_directory(root, error) || error) {
    ignored = root.string() + " is not a directory";
    return false;
  }
  std::filesystem::path prefix;
  std::filesystem::path below;
  bool found = false;
  for (const auto& part : cache_dir.lexically_normal()) {
    if (part.empty()) {
      continue; // a trailing separator
    }
    if (found) {
      below /= part;
      continue;
    }
    prefix /= part;
    auto resolved = std::filesystem::canonical(prefix, error);
    if (error) {
      break; // nothing that does not exist yet can be the root
    }
    found = resolved == root;
  }
  if (!found || below.empty()) {
    ignored = root.string() + " is not an ancestor of " + cache_dir.string();
    return false;
  }
  out.root = std::move(root);
  out.below = std::move(below);
  return true;
}

// Open the directories named by `below` (one or more plain names), starting in
// the directory `start_fd` refers to, creating missing ones with mode 0700.
// Returns a descriptor of the last one, which the caller owns, or -1 with
// `reason` naming the offending component; `start_fd` stays open either way.
// `start_path` is where `start_fd` was opened, for the reason only.
//
// Each name is created if missing and opened from its parent's descriptor
// without following a symlink, then checked on the descriptor: a directory
// owned by `euid` that neither group nor others can write. A name in a
// directory others may write can be a symlink, their own directory or nothing,
// each of which is refused; once a component is held and private, nobody else
// can change what is below it. An existing component is never chmodded.
inline int open_hsaco_cache_components(
    int start_fd,
    const std::filesystem::path& start_path,
    const std::filesystem::path& below,
    std::uint32_t euid,
    std::string& reason) {
  const int flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
  int fd = start_fd;
  auto path = start_path;
  for (const auto& part : below) {
    path /= part;
    const char* refusal = nullptr;
    std::string detail;
    int next = -1;
    if (::mkdirat(fd, part.c_str(), 0700) != 0 && errno != EEXIST) {
      refusal = "cannot be created";
      detail = std::string(" (") + std::strerror(errno) + ")";
    } else if ((next = ::openat(fd, part.c_str(), flags)) < 0) {
      // ELOOP or ENOTDIR for a symlink, depending on the platform: ask.
      struct stat st;
      if (::fstatat(fd, part.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
        refusal = "cannot be inspected";
      } else if (S_ISLNK(st.st_mode)) {
        refusal = "is a symbolic link";
      } else if (!S_ISDIR(st.st_mode)) {
        refusal = "is not a directory";
      } else {
        refusal = "cannot be inspected";
      }
    } else {
      struct stat st;
      if (::fstat(next, &st) != 0) {
        refusal = "cannot be inspected";
      } else if (!S_ISDIR(st.st_mode)) {
        refusal = "is not a directory";
      } else if (static_cast<std::uint32_t>(st.st_uid) != euid) {
        refusal = "is not owned by the current user";
      } else if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        refusal = "is group- or other-writable";
      }
    }
    if (fd != start_fd) {
      ::close(fd);
    }
    if (refusal != nullptr) {
      if (next >= 0) {
        ::close(next);
      }
      reason = path.string() + " " + refusal + detail;
      return -1;
    }
    fd = next;
  }
  if (fd == start_fd) {
    reason = start_path.string() + " cannot be inspected";
    return -1;
  }
  return fd;
}

// Open the trusted root itself. It and each directory above it must exist and
// not be a symlink (canonical() resolved them; one found now was swapped in
// since); nothing else about them is checked. Returns a descriptor the caller
// owns, or -1 with `reason` set.
inline int open_hsaco_trusted_root(
    const std::filesystem::path& root,
    std::string& reason) {
  for (auto component = root;; component = component.parent_path()) {
    struct stat st;
    if (::lstat(component.c_str(), &st) != 0) {
      reason = component.string() + " cannot be inspected";
      return -1;
    }
    if (S_ISLNK(st.st_mode)) {
      reason = component.string() + " is a symbolic link";
      return -1;
    }
    if (component == component.root_path()) {
      break;
    }
  }
  const int fd = ::open(
      root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    reason = root.string() + " cannot be inspected";
  }
  return fd;
}

// Cache directories the descent opened, with the descriptor that pins each.
// The descriptors live as long as the process.
struct HsacoPinnedDir {
  std::string prefix; // the directory's path with a trailing separator
  int fd;
};

inline std::mutex& hsaco_pinned_dirs_mutex() {
  static auto* mtx = new std::mutex;
  return *mtx;
}

inline std::vector<HsacoPinnedDir>& hsaco_pinned_dirs() {
  static auto* dirs = new std::vector<HsacoPinnedDir>;
  return *dirs;
}

// Hand `fd`, a descriptor of the cache directory `dir`, to the process-wide
// list that entry I/O consults. The list owns it from then on.
inline void pin_hsaco_cache_dir(const std::filesystem::path& dir, int fd) {
  std::lock_guard<std::mutex> lock(hsaco_pinned_dirs_mutex());
  hsaco_pinned_dirs().push_back({dir.string() + "/", fd});
}

// How to reach a cache file or directory: a descriptor and a name relative to
// it, or AT_FDCWD and the path itself.
struct HsacoCacheEntryRef {
  int dir_fd;
  std::string name;
};

// How to reach `path`: through the pinned directory that holds it, or by the
// path itself when none does, which is every case without a trusted root. The
// pinned directory's own path is not "held" by it and resolves by path.
inline HsacoCacheEntryRef hsaco_cache_entry_ref(
    const std::vector<HsacoPinnedDir>& pinned,
    const std::filesystem::path& path) {
  std::string name = path.string();
  for (const auto& dir : pinned) {
    if (name.size() > dir.prefix.size() &&
        name.compare(0, dir.prefix.size(), dir.prefix) == 0) {
      name.erase(0, dir.prefix.size());
      return {dir.fd, std::move(name)};
    }
  }
  return {AT_FDCWD, std::move(name)};
}

// hsaco_cache_entry_ref against the process-wide list.
inline HsacoCacheEntryRef hsaco_cache_entry_ref(
    const std::filesystem::path& path) {
  std::lock_guard<std::mutex> lock(hsaco_pinned_dirs_mutex());
  return hsaco_cache_entry_ref(hsaco_pinned_dirs(), path);
}

// Whether `path` is a pinned directory itself.
inline bool hsaco_cache_dir_is_pinned(const std::filesystem::path& path) {
  const std::string prefix = path.string() + "/";
  std::lock_guard<std::mutex> lock(hsaco_pinned_dirs_mutex());
  for (const auto& dir : hsaco_pinned_dirs()) {
    if (dir.prefix == prefix) {
      return true;
    }
  }
  return false;
}

// Create each missing component of `relative` below `dir_fd` with mode 0700,
// for the nested directories of a long module name. False when a component can
// neither be created nor found as a directory.
inline bool make_private_directories_at(
    int dir_fd,
    const std::filesystem::path& relative) {
  std::filesystem::path partial;
  for (const auto& part : relative) {
    partial /= part;
    if (::mkdirat(dir_fd, partial.c_str(), 0700) == 0 || errno == EEXIST) {
      continue;
    }
    struct stat st;
    if (::fstatat(dir_fd, partial.c_str(), &st, 0) != 0 ||
        !S_ISDIR(st.st_mode)) {
      return false;
    }
  }
  return true;
}

// What a process keeps across architectures under a trusted root: the
// directory <arch> sits in and its descriptor (the trusted root's own when it
// is that directory), opened once, so a later architecture is opened from the
// directory the first descent checked rather than by descending again. The
// descriptor is never closed. `refusal` is the first descent's failure, which
// every later architecture repeats.
struct HsacoTrustedParent {
  std::filesystem::path dir;
  int fd = -1;
  std::string refusal;

  // Whether the trusted root has been applied, successfully or not.
  bool decided() const {
    return fd >= 0 || !refusal.empty();
  }
};

// Descend from the trusted root to the directory above <arch> (the last name
// of `root.below`) and keep it in `held`. False with `held.refusal` set.
inline bool open_hsaco_trusted_parent(
    const HsacoTrustedRoot& root,
    std::uint32_t euid,
    HsacoTrustedParent& held) {
  const std::filesystem::path above = root.below.parent_path();
  std::string reason;
  const int root_fd = open_hsaco_trusted_root(root.root, reason);
  int fd = root_fd;
  if (root_fd >= 0 && !above.empty()) {
    fd = open_hsaco_cache_components(root_fd, root.root, above, euid, reason);
    ::close(root_fd);
  }
  if (fd < 0) {
    held.refusal = reason;
    return false;
  }
  held.dir = above.empty() ? root.root : root.root / above;
  held.fd = fd;
  return true;
}

// Open <arch> from the held parent and pin it for entry I/O. True with `dir`
// set; false with `reason` set.
inline bool open_hsaco_arch_below_parent(
    const HsacoTrustedParent& held,
    const std::string& arch,
    std::uint32_t euid,
    std::filesystem::path& dir,
    std::string& reason) {
  if (held.fd < 0) {
    reason = held.refusal;
    return false;
  }
  const int fd =
      open_hsaco_cache_components(held.fd, held.dir, arch, euid, reason);
  if (fd < 0) {
    return false;
  }
  dir = held.dir / arch;
  pin_hsaco_cache_dir(dir, fd);
  return true;
}

} // namespace mlx::core::rocm

#endif // !_WIN32
