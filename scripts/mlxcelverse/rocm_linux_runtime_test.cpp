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

// Host-only tests for the Linux ROCm runtime checks in the overlay's
// runtime_dir.h (lablup/mlxcel#3594): the mixed-runtime guard that
// rocm.cpp runs over the loaded objects, and the hiprtc include directory
// derived from where libamdhip64 was loaded. The decisions are pure; one case
// resolves a real symlinked directory on POSIX hosts. No HIP needed.
#include "mlx/backend/rocm/runtime_dir.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using mlx::core::rocm::is_shared_object_of;
using mlx::core::rocm::kSingleRuntimeLibraries;
using mlx::core::rocm::loaded_runtime_libraries;
using mlx::core::rocm::LoadedRuntimeLibrary;
using mlx::core::rocm::mixed_runtime_error;
using mlx::core::rocm::runtime_include_dir_for_library;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

// A resolver that knows no symlinks: every path is already real.
std::string identity(const std::string& path) {
  return path;
}

// Every library of the guard, as the loader names them, in `dir`.
std::vector<std::string> full_runtime(const std::string& dir) {
  return {
      dir + "/libamdhip64.so.7",
      dir + "/librocblas.so.5",
      dir + "/libhipblaslt.so.1",
      dir + "/libhipfft.so.0",
      dir + "/libhiprtc.so.7",
      dir + "/libamd_comgr.so.3",
      dir + "/libhsa-runtime64.so.1",
  };
}

std::string guard(
    const std::vector<std::string>& loaded,
    std::string (*resolve)(const std::string&) = identity) {
  return mixed_runtime_error(loaded_runtime_libraries(loaded, resolve));
}

void test_library_names() {
  check(
      is_shared_object_of("libamdhip64.so", "libamdhip64"), "names: dev link");
  check(
      is_shared_object_of("libamdhip64.so.7", "libamdhip64"), "names: soname");
  check(
      is_shared_object_of("libamdhip64.so.7.16.26385-0000000", "libamdhip64"),
      "names: full version");
  check(
      !is_shared_object_of("libhiprtc-builtins.so.7", "libhiprtc"),
      "names: hiprtc-builtins is not hiprtc");
  check(!is_shared_object_of("libhiprtc.a", "libhiprtc"), "names: archive");
  check(
      !is_shared_object_of("libhiprtcx.so", "libhiprtc"),
      "names: prefix only");
  check(!is_shared_object_of("libamdhip64", "libamdhip64"), "names: no suffix");
  check(
      sizeof(kSingleRuntimeLibraries) / sizeof(kSingleRuntimeLibraries[0]) == 8,
      "names: base runtime libraries and optional RCCL");
}

void test_single_directory() {
  std::vector<std::string> loaded = full_runtime("/srv/mlxcel/lib");
  // Unrelated objects, and libraries outside the list, never count.
  loaded.push_back("/lib/x86_64-linux-gnu/libc.so.6");
  loaded.push_back("/usr/lib/x86_64-linux-gnu/libopenblas.so.0");
  loaded.push_back("/opt/rocm/lib/libhiprtc-builtins.so.7");
  loaded.push_back("/opt/rocm/lib/llvm/lib/libLLVM.so.24.0git");
  check(guard(loaded).empty(), "single: one directory passes");
  check(
      loaded_runtime_libraries(loaded, identity).size() == 7,
      "single: all seven libraries found, nothing else");
}

void test_two_directories() {
  std::vector<std::string> loaded = full_runtime("/srv/mlxcel/lib");
  loaded[1] = "/opt/rocm/lib/librocblas.so.5"; // the bundle lacked rocBLAS
  std::string error = guard(loaded);
  check(!error.empty(), "two dirs: refused");
  check(contains(error, "2 directories"), "two dirs: counts the directories");
  check(
      contains(error, "libamdhip64.so.7: /srv/mlxcel/lib"),
      "two dirs: names the bundle library and directory");
  check(
      contains(error, "librocblas.so.5: /opt/rocm/lib"),
      "two dirs: names the system library and directory");
  check(
      contains(error, "libhsa-runtime64.so.1: /srv/mlxcel/lib"),
      "two dirs: lists every library, not only the odd one");
  check(contains(error, "LD_LIBRARY_PATH"), "two dirs: says what to change");

  // The same library loaded twice, once from each installation.
  std::vector<std::string> twice = full_runtime("/srv/mlxcel/lib");
  twice.push_back("/opt/rocm/lib/libamdhip64.so");
  std::string error_twice = guard(twice);
  check(
      contains(error_twice, "libamdhip64.so: /opt/rocm/lib") &&
          contains(error_twice, "libamdhip64.so.7: /srv/mlxcel/lib"),
      "two dirs: a second copy of one library is refused");
}

void test_symlinked_directory(const fs::path& scratch) {
  // /opt/rocm/lib links to /opt/rocm/core-10.1/lib (TheRock layout); some
  // libraries load under one name and some under the other.
  std::vector<std::string> loaded = full_runtime("/opt/rocm/lib");
  loaded[2] = "/opt/rocm/core-10.1/lib/libhipblaslt.so.1";
  std::string (*resolve)(const std::string&) = [](const std::string& path) {
    const std::string link = "/opt/rocm/lib/";
    if (path.compare(0, link.size(), link) == 0) {
      return "/opt/rocm/core-10.1/lib/" + path.substr(link.size());
    }
    return path;
  };
  check(
      guard(loaded, resolve).empty(),
      "symlink: one directory under two names");
  check(!guard(loaded).empty(), "symlink: unresolved, the names differ");
  // realpath failing (the file vanished) falls back to the path as loaded.
  std::string (*failing)(const std::string&) = [](const std::string&) {
    return std::string();
  };
  check(
      guard(full_runtime("/srv/mlxcel/lib"), failing).empty(),
      "symlink: unresolvable paths count as loaded");

#if !defined(_WIN32)
  // A real symlinked directory, resolved by the file system, in the scratch
  // directory rocm_runtime_dir_test.sh made for this run.
  std::error_code ec;
  fs::path root = scratch / "symlinked-runtime";
  fs::create_directories(root / "core" / "lib", ec);
  fs::create_directory_symlink(root / "core" / "lib", root / "lib", ec);
  if (ec) {
    check(false, "symlink: could not create the test directories");
  } else {
    std::vector<std::string> on_disk;
    for (const std::string& path : full_runtime((root / "lib").string())) {
      std::FILE* f = std::fopen(
          (root / "core" / "lib" / fs::path(path).filename()).c_str(), "w");
      if (f) {
        std::fclose(f);
      }
      on_disk.push_back(path);
    }
    on_disk[0] = (root / "core" / "lib" / "libamdhip64.so.7").string();
    std::string (*canonical)(const std::string&) = [](const std::string& p) {
      std::error_code e;
      fs::path real = fs::canonical(p, e);
      return e ? std::string() : real.string();
    };
    check(
        guard(on_disk, canonical).empty(),
        "symlink: real symlinked directory");
  }
  fs::remove_all(root, ec);
#else
  (void)scratch;
#endif
}

void test_missing_optional_library() {
  // hipFFT and comgr not loaded (yet): what is loaded still agrees.
  std::vector<std::string> loaded = full_runtime("/srv/mlxcel/lib");
  loaded.erase(loaded.begin() + 5); // libamd_comgr
  loaded.erase(loaded.begin() + 3); // libhipfft
  check(guard(loaded).empty(), "missing: a subset in one directory passes");
  check(guard({}).empty(), "missing: no ROCm library loaded at all");
  check(
      guard({"/srv/mlxcel/lib/libamdhip64.so.7"}).empty(),
      "missing: one library alone");
  auto iree = loaded;
  iree.push_back("/srv/mlxcel/lib/librccl.so.1");
  check(guard(iree).empty(), "IREE: RCCL alongside HIP passes");
  iree.back() = "/opt/rocm/lib/librccl.so.1";
  check(contains(guard(iree), "librccl.so.1: /opt/rocm/lib"),
        "IREE: a system RCCL mixed with bundled HIP fails");
  // ...but a missing one is no excuse for the rest to disagree.
  loaded[0] = "/opt/rocm/lib/libamdhip64.so.7";
  check(!guard(loaded).empty(), "missing: the loaded subset still must agree");
}

void test_runtime_include_dir() {
  std::map<std::string, bool> headers = {
      {"/srv/mlxcel/include", true},
      {"/opt/rocm/include", true},
  };
  auto has = [&headers](const std::string& include) {
    auto it = headers.find(include);
    return it != headers.end() && it->second;
  };
  check(
      runtime_include_dir_for_library(
          "/srv/mlxcel/lib/libamdhip64.so.7", has) == "/srv/mlxcel/include",
      "include: bundle lib/ -> include/");
  check(
      runtime_include_dir_for_library("/opt/rocm/lib/libamdhip64.so.7", has) ==
          "/opt/rocm/include",
      "include: system ROCm keeps the /opt/rocm/include string");
  check(
      runtime_include_dir_for_library("/srv/bare/lib/libamdhip64.so.7", has)
          .empty(),
      "include: no headers beside the runtime");
  check(
      runtime_include_dir_for_library("lib/libamdhip64.so.7", has).empty(),
      "include: relative loader path");
  check(runtime_include_dir_for_library("", has).empty(), "include: unknown");
  check(
      runtime_include_dir_for_library("/libamdhip64.so.7", has).empty(),
      "include: library in the root directory");
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <empty scratch directory>\n", argv[0]);
    return EXIT_FAILURE;
  }
  test_library_names();
  test_single_directory();
  test_two_directories();
  test_symlinked_directory(argv[1]);
  test_missing_optional_library();
  test_runtime_include_dir();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
