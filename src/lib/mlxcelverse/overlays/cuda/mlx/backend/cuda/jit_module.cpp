// Copyright © 2025-2026 Apple Inc.
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/jit_module.cpp
// Modified by mlxcel (rebased onto 9a795735 in #1198):
// - CCCL include resolution honors the MLXCEL_CCCL_DIR override and resolves
//   the executable directory from /proc/self/exe, so the bundled headers are
//   found regardless of how the process is launched (a relative ./mlxcel from
//   inside bin/ otherwise yields a relative dli_fname from dladdr and the
//   lookup misses). Upstream's cccl_dir() (dirs.cpp, MLX_CCCL_DIR) remains the
//   final fallback.
// - A one-time notice when CUDA kernels are JIT-compiled on a cold cache, so
//   the slower first response is not a mystery (suppress with MLXCEL_QUIET_JIT).
// - Custom kernels (mx.fast.cuda_kernel) are written to the disk cache like the
//   built-in ones, and cache files are published by rename so a concurrent
//   reader never loads a partial file (issue #2492). The cache heals itself:
//   an empty or unparseable entry is a miss, and an entry that fails to load
//   is discarded, recompiled and republished once.
// - Windows CUDA header lookup (#58): a missing default toolkit directory is
//   "not found" instead of an uncaught directory_iterator exception, and the
//   build-time toolkit include dir (MLXCEL_CUDA_INCLUDE_DIR) is tried after
//   CUDA_HOME / CUDA_PATH, so a dev binary built against a toolkit outside
//   Program Files runs without either variable set.
// - Windows CUDA runtime bundle (lablup/mlxcel#2640): when delayload.cpp
//   chose a bundle directory (MLXCEL_CUDA_RUNTIME_DIR or the executable's
//   directory, runtime_dir.h), the include/ in or beside it is added to the
//   NVRTC include path (CUTLASS/CuTe), its cccl/ comes before the build-time
//   CCCL, and its CUDA headers come after CUDA_HOME but before CUDA_PATH,
//   which the CUDA installer sets machine-wide (choose_cuda_include_dir()).
//   With CUDA_HOME set the bundle's include/ is the last include path, so
//   CUDA_HOME's CUDA headers are the ones NVRTC finds.
// - Disk cache trust and keying (lablup/mlxcel#2539, POSIX parts only): the
//   cache directory is used only when every component from the leaf up to /
//   is owned by the current user or by root and is not group- or
//   other-writable (a root-owned sticky directory such as /tmp excepted), and
//   one notice says when it is refused. The temp fallback is a per-user
//   $TMPDIR/mlx-<euid>/ root, entries are keyed by an sm<cc>-nvrtc<version>
//   subdirectory (both must be real directories, not symlinks), stale publish
//   temporaries are swept, and temporaries are opened with
//   O_CREAT|O_EXCL|O_NOFOLLOW so a planted symlink is never written through.
// - Disk cache residuals (lablup/mlxcel#2765, POSIX parts only): `..` in the
//   cache path is resolved before any directory is created, a cache entry is
//   loaded only when it is a regular file owned by the current user or by
//   root (as the directory check allows, so a root-owned prebuilt cache still
//   hits) that no one else can write (opened without following a symlink and
//   checked on the descriptor; anything else is a miss that is recompiled and
//   republished), and the test-only MLXCEL_PTX_CACHE_TEST_TMP_SUFFIX hook is
//   compiled in only when the build defines MLXCEL_PTX_CACHE_TEST_HOOKS
//   (mlxcel's debug and test-fast profiles, never release).
// - Disk cache on Windows and relative paths (lablup/mlxcel#2797): a relative
//   MLX_PTX_CACHE_DIR or MLXCEL_CACHE_DIR turns the cache off on every platform.
//   On Windows the directory is used only when every component below the drive
//   root has a trusted owner and no write entry for another account
//   (ptx_cache_dir_win.h, the rules of the ROCm overlay's cache), for the
//   variable, the persistent default and the temp fallback, each cache entry
//   passes the same rules on load or is a miss, and the variables are read from
//   the process environment, since the C runtime's copy does not hold what
//   ensure_persistent_ptx_cache set. An empty MLX_PTX_CACHE_DIR counts as unset.
// - Disk cache under a container volume root (lablup/mlxcel#3503, POSIX only;
//   the rules are in ptx_cache_trust.h). A volume root given to a nonroot pod
//   is root-owned and group-writable (fsGroup, mode 2775) or mode 0777, and
//   the process cannot change it, so the walk above refused every such cache.
//   Two rules accept one:
//   Rule 1, no opt-in. A component that its group can write, and others
//   cannot, passes when that group is the trusted gid passed to
//   set_ptx_cache_trusted_group. mlxcel's binaries pass the effective gid only
//   when mlxcel-core's private_group.rs proves from /etc/nsswitch.conf,
//   /etc/group and /etc/passwd that no other account is in it, so the bit
//   grants nothing to anyone else. It is a call, not an environment variable,
//   so a launcher cannot name a shared group. Cache entries keep their rule.
//   Rule 2, opt-in. MLXCEL_CACHE_TRUSTED_ROOT=<absolute dir> names an existing
//   directory that a proper prefix of the cache path, as given, resolves to.
//   The root and the directories above it are then not judged by owner or
//   mode (they must still exist and not be symlinks). Each component below it
//   is created with mode 0700 if missing, opened from its parent's descriptor
//   with O_NOFOLLOW, and must be a directory owned by the current user (root
//   does not count there) that neither group nor others can write. The device
//   cache directory's descriptor is kept and the device subdirectory is
//   opened from it; entries are read, published, discarded and swept through
//   the device subdirectory's descriptor. An unusable value is ignored with
//   one line,
//   `mlxcel: MLXCEL_CACHE_TRUSTED_ROOT ignored: <reason>`, and the walk
//   applies.
//   Threat model of Rule 2. The adversary is another uid that can write the
//   trusted root or a directory above it (none of them is judged), which is
//   what the opt-in declares harmless above the cache.
//   It can delete or rename what sits directly in the root, plant a symlink
//   or a directory of its own at the cache's first component, or create that
//   name first. Each of those turns the cache off or cold (kernels compile
//   again); none gets a file the adversary owns loaded, because every
//   component below the root and every entry is owner-checked, and none
//   redirects a running process, because the entries come through the pinned
//   descriptor, not the path. Not covered: the adversary can rename another
//   directory of this user that also sits directly in the root to the cache's
//   first component, any time before the process first resolves the cache
//   directory (its first kernel compile or load; from then on the descriptor
//   is held). The owner checks pass, and a file there named and placed like a
//   cache entry would be loaded. So the opt-in is sound only when no one else
//   can write the root (a sticky root also stops the rename), or when the
//   user's other directories directly under it hold no
//   <...>/sm<cc>-nvrtc<ver>/<module>.ptx tree of someone else's choosing. A
//   model store beside the cache (MLXCEL_CACHE_DIR equal to the trusted root
//   puts models/ next to cuda-ptx/) has the same depth as the cache and holds
//   downloaded file names; mlxcel's own downloader does not fetch .ptx files,
//   other tools do. Putting MLXCEL_CACHE_DIR one level below the trusted
//   root keeps all of mlxcel's directories inside the first component.
//   Processes with the same uid are one trust domain, as before: a volume
//   shared by pods that run as one uid is one shared cache.
//   Limit of Rule 1. The proof reads the host's or image's account files. It
//   does not see a group granted another way: a pod's fsGroup, runAsGroup or
//   supplementalGroups shared with a container running as another uid, or an
//   NFS export where another host uses the same gid. Such a member can write
//   the component Rule 1 accepted and do what the Rule 2 adversary can,
//   and the walk pins nothing, so also while the process runs.
//   The test-only MLXCEL_PTX_CACHE_TEST_TRUSTED_GID (`none` or a gid) replaces
//   the trusted gid, under MLXCEL_PTX_CACHE_TEST_HOOKS only.
// - A caller can opt one module out of the disk cache (DiskCache::Bypass,
//   #2833): the cuda-oxide fused RMSNorm module is a precompiled payload
//   validated against its manifest, and a cache hit would load bytes that were
//   never compared to it. The parameter is trailing and defaults to
//   DiskCache::Use.
// - ml-explore/mlx#5050 gave upstream's cache atomic publishing, a size check
//   and a retry of an entry that does not load. mlxcel's own versions of
//   those (issue #2492 above) stay, with the entry format unchanged, so
//   existing caches keep hitting. `JitModule::load`, the RAII module handle
//   and `jit_cache_signature` are upstream's.
// - Redistributable headers only (lablup/mlxcel#3538): mlxcel_grid.cuh joins
//   the embedded device headers, and two more embedded texts answer to the
//   toolkit names cuda_runtime.h and mma.h (mlxcel_cuda_runtime_shim.h,
//   mlxcel_mma_shim.h), which the bundled CUTLASS includes. With them the JIT
//   reads only CUDA toolkit headers the CUDA EULA lists as redistributable;
//   scripts/ci/check_nvrtc_headers.py holds that line. The disk cache keeps
//   the modules compiled from the earlier sources, which compute the same
//   results, so no module name changes.

#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/runtime_dir.h"
#include "mlx/version.h"

#include "cuda_jit_sources.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <shared_mutex>
#include <sstream>
#include <string_view>
#include <unordered_map>

#if !defined(_WIN32)
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include <fmt/format.h>
#include <nvrtc.h>

// After the backend's headers: on Windows it brings in <windows.h>.
#include "mlx/backend/cuda/ptx_cache_dir.h"
#include "mlx/backend/cuda/ptx_cache_trust.h"

#if defined(_WIN32)
#include <process.h>
#endif

namespace mlx::core::cu {

// Defined in dirs.cpp to avoid invalidating compile cache.
const char* cccl_dir();

namespace {

// [mlxcel #3503] The gid Rule 1 trusts, or -1. See ptx_cache_dir.h.
std::atomic<std::int64_t>& trusted_group_storage() {
  static std::atomic<std::int64_t> gid{-1};
  return gid;
}

} // namespace

void set_ptx_cache_trusted_group(std::int64_t gid) {
  trusted_group_storage().store(gid < 0 ? -1 : gid);
}

namespace {

#define CHECK_NVRTC_ERROR(cmd) check_nvrtc_error(#cmd, (cmd))

void check_nvrtc_error(const char* name, nvrtcResult err) {
  if (err != NVRTC_SUCCESS) {
    throw std::runtime_error(
        fmt::format("{} failed: {}", name, nvrtcGetErrorString(err)));
  }
}

// Return the default path to CUDA toolkit.
const std::filesystem::path& default_cuda_toolkit_path() {
#if defined(_WIN32)
  static auto cached_path = []() -> std::filesystem::path {
    std::filesystem::path root(
        LR"(C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA)");
    // No installer toolkit (for example a redistributable toolkit unpacked
    // elsewhere) is "not found", not an exception out of the JIT.
    std::error_code ec;
    for (auto it = std::filesystem::directory_iterator(root, ec);
         !ec && it != std::filesystem::directory_iterator();
         it.increment(ec)) {
      if (std::filesystem::exists(it->path() / "include" / "cuda.h")) {
        return it->path();
      }
    }
    return {};
  }();
#else
  static std::filesystem::path cached_path = "/usr/local/cuda";
#endif
  return cached_path;
}

// Get the dirname of nvidia python package that contains CUDA headers.
inline const char* cudart_dirname() {
#if CUDART_VERSION == 0
#error "CUDART_VERSION not defined"
#elif CUDART_VERSION < 13000
  return "cuda_runtime";
#elif CUDART_VERSION < 14000
  return "cu13";
#else
  return "cu14";
#endif
}

// The headers of the CUDA runtime bundle delayload.cpp loaded the DLLs from:
// <runtime dir>/include, or the include/ beside it (the bundle keeps bin/ and
// include/ under one root), whichever holds cuda_runtime_api.h. Empty when the
// runtime directory is not a bundle or ships no headers. Windows only.
std::filesystem::path bundle_include_dir() {
#if defined(_WIN32)
  if (!is_runtime_bundle(cuda_runtime_dir_source())) {
    return {};
  }
  const std::filesystem::path& runtime = cuda_runtime_dir();
  for (const std::filesystem::path& include :
       {runtime / "include", runtime.parent_path() / "include"}) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(
            include / "cuda_runtime_api.h", ec)) {
      return include;
    }
  }
#endif
  return {};
}

// `path` for an NVRTC argument, or "" when it has no narrow spelling (a
// character outside the ANSI code page), instead of an exception out of the
// JIT.
std::string narrow_path(const std::filesystem::path& path) {
  try {
    return path.string();
  } catch (const std::exception&) {
    return "";
  }
}

// Return the --include-path args used for invoking NVRTC.
const std::vector<std::string>& include_path_args() {
  static std::vector<std::string> cached_args = []() {
    std::vector<std::string> args;
    // Resolve the directory of the running executable. MLX's current_binary_dir
    // uses dladdr, whose dli_fname can be relative when the program is launched
    // by a relative argv[0] (e.g. ./mlxcel from inside bin/), which breaks the
    // bundled-header lookup below. Prefer the canonical absolute path from
    // /proc/self/exe on Linux so resolution does not depend on the launch path.
    std::filesystem::path root_dir;
#if defined(__linux__)
    {
      std::error_code exe_ec;
      auto exe_path = std::filesystem::read_symlink("/proc/self/exe", exe_ec);
      root_dir = exe_ec ? current_binary_dir() : exe_path.parent_path();
    }
#else
    root_dir = current_binary_dir();
#endif
#if !defined(_WIN32)
    root_dir = root_dir.parent_path();
#endif
    // Add path to bundled headers.
    auto path = root_dir / "include";
    if (std::filesystem::exists(path)) {
      args.push_back(fmt::format("--include-path={}", path.string()));
    }
    // A Windows runtime bundle's include/ (CUTLASS/CuTe and the CUDA
    // headers), when it is not the directory just added. NVRTC takes each
    // header from the first include path that holds it, so with CUDA_HOME
    // set, which outranks a bundle's CUDA headers (choose_cuda_include_dir()),
    // the bundle's include/ goes last instead, after CUDA_HOME's include/,
    // and supplies only what that lacks (CUTLASS/CuTe).
    const std::string bundle_include = narrow_path(bundle_include_dir());
    const char* cuda_home = std::getenv("CUDA_HOME");
    const bool bundle_include_last =
        !bundle_include.empty() && cuda_home && *cuda_home;
    const bool bundle_include_added = !bundle_include.empty() &&
        !bundle_include_last && bundle_include != path.string();
    if (bundle_include_added) {
      args.push_back(fmt::format("--include-path={}", bundle_include));
    }
    // CCCL headers: an explicit MLXCEL_CCCL_DIR override wins (it lets an
    // embedder such as Backend.AI:GO point at the headers regardless of the
    // on-disk layout), then the bundled layout next to the executable
    // (bin/ + include/cccl/), then upstream's cccl_dir() fallback compiled
    // into dirs.cpp via MLX_CCCL_DIR.
    if (const char* cccl_override = std::getenv("MLXCEL_CCCL_DIR");
        cccl_override != nullptr && *cccl_override != '\0' &&
        std::filesystem::exists(cccl_override)) {
      path = cccl_override;
    } else {
      path = path / "cccl";
      if (!std::filesystem::exists(path) && !bundle_include.empty() &&
          std::filesystem::exists(
              std::filesystem::path(bundle_include) / "cccl")) {
        path = std::filesystem::path(bundle_include) / "cccl";
      }
      if (!std::filesystem::exists(path) && cccl_dir()) {
        path = cccl_dir();
      }
    }
    if (std::filesystem::exists(path)) {
      args.push_back(fmt::format("--include-path={}", path.string()));
    }
    // CUTLASS/CuTe headers for the runtime-JIT'd quantized kernels (upstream
    // #3706/#3576 compile qmm_sm80/sm90/naive and gather_gemm with NVRTC, and
    // those kernels include <cute/...> / <cutlass/...>). Installed layouts are
    // already covered by the bundled include/ path added above (upstream
    // installs cute/ and cutlass/ directly into include/); here an explicit
    // MLXCEL_CUTLASS_DIR override wins, then the build-tree fallback compiled
    // in via MLX_CUTLASS_DIR covers uninstalled dev binaries.
    if (const char* cutlass_override = std::getenv("MLXCEL_CUTLASS_DIR");
        cutlass_override != nullptr && *cutlass_override != '\0' &&
        std::filesystem::exists(cutlass_override)) {
      args.push_back(fmt::format("--include-path={}", cutlass_override));
    }
#if defined(MLX_CUTLASS_DIR)
    else if (std::filesystem::exists(MLX_CUTLASS_DIR)) {
      args.push_back(fmt::format("--include-path={}", MLX_CUTLASS_DIR));
    }
#endif
    // Add path to CUDA runtime headers, try local-installed python package
    // first and then system-installed headers.
    path = root_dir.parent_path() / "nvidia" / cudart_dirname() / "include";
    if (!std::filesystem::exists(path)) {
      // CUDA_HOME, a runtime bundle's include/, CUDA_PATH, the toolkit this
      // binary was built against (Windows, #58; ahead of the Program Files
      // scan, so Linux keeps /usr/local/cuda), then the default toolkit.
#if defined(_WIN32) && defined(MLXCEL_CUDA_INCLUDE_DIR)
      const char* baked = MLXCEL_CUDA_INCLUDE_DIR;
      bool baked_exists = std::filesystem::exists(baked);
#else
      const char* baked = nullptr;
      bool baked_exists = false;
#endif
      const std::filesystem::path& default_root = default_cuda_toolkit_path();
      std::string default_include =
          default_root.empty() ? "" : narrow_path(default_root / "include");
      path = choose_cuda_include_dir(
          cuda_home,
          std::getenv("CUDA_PATH"),
          bundle_include,
          !bundle_include.empty(),
          baked,
          baked_exists,
          default_include);
      if (path.empty() || !std::filesystem::exists(path)) {
        throw std::runtime_error(
            "Can not find locations of CUDA headers, please set environment "
            "variable CUDA_HOME or CUDA_PATH.");
      }
    }
    if (!bundle_include_added || path.string() != bundle_include) {
      args.push_back(fmt::format("--include-path={}", path.string()));
    }
    if (bundle_include_last && path.string() != bundle_include) {
      args.push_back(fmt::format("--include-path={}", bundle_include));
    }
    return args;
  }();
  return cached_args;
}

// [mlxcel #2539] Say once per process that the disk cache is off and why, so
// a user can see why every run compiles again and fix the directory. Not
// suppressed by MLXCEL_QUIET_JIT: a refused cache is a configuration problem,
// not progress noise.
void report_cache_disabled(const std::string& detail) {
  static std::once_flag once;
  std::call_once(once, [&]() {
    std::fprintf(
        stderr, "mlxcel: CUDA kernel disk cache disabled: %s\n", detail.c_str());
    std::fflush(stderr);
  });
}

#if !defined(_WIN32)
// [mlxcel #2539] Create |dir| with mode 0700 and confirm that what sits at the
// path is a real directory. For a component only mlxcel creates (the
// per-user fallback root and the device subdirectory), a symlink or other
// file there was planted by someone else: following it would put the cache
// wherever the link points, and the trust check that follows inspects the
// target, which may pass while holding modules written before it was made
// private. False with |reason| set when the path is a symlink or not a
// directory; false with |reason| empty when it can be neither created nor
// inspected.
bool make_owned_directory(const std::filesystem::path& dir, std::string& reason) {
  if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
    return false;
  }
  struct stat st;
  if (::lstat(dir.c_str(), &st) != 0) {
    return false;
  }
  if (S_ISLNK(st.st_mode)) {
    reason = fmt::format("{} is a symbolic link", dir.string());
    return false;
  }
  if (!S_ISDIR(st.st_mode)) {
    reason = fmt::format("{} is not a directory", dir.string());
    return false;
  }
  return true;
}

// [mlxcel #2539] Create each missing component of the absolute |dir| with mode
// 0700. Existing components are left as they are, never chmod-ed:
// cache_dir_is_trusted decides whether they are acceptable. False when a
// component can neither be created nor found as a directory.
bool make_private_directories(const std::filesystem::path& dir) {
  std::filesystem::path partial;
  for (const auto& part : dir) {
    partial /= part;
    if (::mkdir(partial.c_str(), 0700) == 0 || errno == EEXIST) {
      continue;
    }
    struct stat st;
    if (::stat(partial.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
      return false;
    }
  }
  return true;
}

// [mlxcel #3503] The trusted gid the walk uses: what
// set_ptx_cache_trusted_group stored, or, in a build with the test hooks,
// what MLXCEL_PTX_CACHE_TEST_TRUSTED_GID says (`none` or a decimal gid; any
// other value is ignored). The hook wins in both directions, so a test's
// outcome does not depend on how the host's groups are set up.
std::int64_t ptx_cache_trusted_group() {
#if defined(MLXCEL_PTX_CACHE_TEST_HOOKS)
  if (const char* value = std::getenv("MLXCEL_PTX_CACHE_TEST_TRUSTED_GID");
      value != nullptr && *value != '\0') {
    const std::string_view text(value);
    if (text == "none") {
      return -1;
    }
    if (text.size() <= 10 && std::all_of(text.begin(), text.end(), [](char c) {
          return c >= '0' && c <= '9';
        })) {
      return std::strtoll(value, nullptr, 10);
    }
  }
#endif
  return trusted_group_storage().load();
}

// [mlxcel #2539] Whether |dir| is safe to load compiled modules from. On a
// multi-user host, whoever can write the cache directory, or replace it
// through a parent they can write, can plant modules under derivable names
// that load into this process. So every component of the canonical path,
// from the leaf up to /, must be owned by the current user or by root and
// must not be group- or other-writable, unless it is root-owned with the
// sticky bit set (/tmp) or, [mlxcel #3503], only its group can write it and
// that group is the trusted one. Trusting the leaf alone is not enough: the
// owner of a parent can rename the leaf away and put their own in its place.
// On success |resolved| holds the canonical path, which callers use from then
// on so a symlink component swapped in after the check cannot redirect them.
// On failure |reason| names the offending component. The rules themselves
// are in ptx_cache_trust.h, which the host tests run.
bool cache_dir_is_trusted(
    const std::filesystem::path& dir,
    std::filesystem::path& resolved,
    std::string& reason) {
  return ptx_cache_dir_is_trusted(
      dir, ::geteuid(), ptx_cache_trusted_group(), resolved, reason);
}

// [mlxcel #3503] The valid MLXCEL_CACHE_TRUSTED_ROOT of this process, set
// while ptx_cache_dir() resolves the cache directory: |dir| is the cache
// directory below the root and |fd| the descriptor the descent opened for it,
// kept so the device subdirectories are opened from that directory and not
// by descending from the root again. |dir| is empty when there is no trusted
// root and the walk decides. device_cache_dir reads it only after
// ptx_cache_dir() returned.
struct ActiveTrustedRoot {
  std::filesystem::path dir;
  int fd = -1;
};
ActiveTrustedRoot& active_trusted_root() {
  static auto* root = new ActiveTrustedRoot;
  return *root;
}

// [mlxcel #3503] Directories opened by the descent under the trusted root,
// with the descriptor that pins each. Leaked like get_jit_module's cache.
std::mutex& pinned_cache_dirs_mutex() {
  static auto* mtx = new std::mutex;
  return *mtx;
}
std::vector<PtxPinnedDir>& pinned_cache_dirs() {
  static auto* dirs = new std::vector<PtxPinnedDir>;
  return *dirs;
}

void pin_cache_dir(const std::filesystem::path& dir, int fd) {
  std::lock_guard<std::mutex> lock(pinned_cache_dirs_mutex());
  pinned_cache_dirs().push_back({dir.string() + "/", fd});
}

// [mlxcel #3503] How to reach the cache file or directory |path|: see
// ptx_cache_entry_ref. Without a trusted root nothing is pinned and this is
// the path itself.
PtxCacheEntryRef cache_entry_ref(const std::filesystem::path& path) {
  std::lock_guard<std::mutex> lock(pinned_cache_dirs_mutex());
  return ptx_cache_entry_ref(pinned_cache_dirs(), path);
}

// [mlxcel #3503] make_private_directories for the directory |dir| holds
// entries in: by path without a pinned directory, exactly as before, and
// through the descriptor with one.
bool make_private_entry_directories(const std::filesystem::path& dir) {
  const auto entry_dir = cache_entry_ref(dir);
  if (entry_dir.dir_fd == AT_FDCWD) {
    return make_private_directories(dir);
  }
  return make_private_directories_at(entry_dir.dir_fd, entry_dir.name);
}
#endif

// Get the cache directory for storing compiled results.
const std::filesystem::path& ptx_cache_dir() {
  static std::filesystem::path cache = []() -> std::filesystem::path {
    // [mlxcel #2797] A relative path resolves against the current directory, so
    // it is refused before anything is created under it.
    const PtxCacheEnv env = ptx_cache_env_from_process();
    if (const auto refusal = ptx_cache_env_refusal(env); !refusal.empty()) {
      report_cache_disabled(refusal);
      return std::filesystem::path();
    }
#if defined(_WIN32)
    // [mlxcel #2797] Whatever its source (MLX_PTX_CACHE_DIR, the persistent
    // default mlxcel's binaries set through it, or the temp fallback), the
    // directory is used only if it passes the trust check. The result keeps
    // the long-path prefix upstream added to support long file paths.
    std::filesystem::path base;
    std::vector<std::filesystem::path> tail;
    if (!env.override_dir.empty()) {
      base = env.override_dir;
    } else {
      std::error_code tmp_error;
      base = std::filesystem::temp_directory_path(tmp_error);
      if (tmp_error) {
        return std::filesystem::path();
      }
      tail = {"mlx", version(), "ptx"};
    }
    std::string reason;
    auto trusted = resolve_ptx_cache_dir(base, tail, reason);
    if (trusted.empty() && !reason.empty()) {
      report_cache_disabled(reason);
    }
    return trusted;
#else
    std::filesystem::path cache;
    if (!env.override_dir.empty()) {
      cache = env.override_dir;
    } else {
      // [mlxcel #2539] A per-user root. Upstream's shared <tmp>/mlx was owned
      // by whoever created it first, who could then plant modules for
      // everyone else.
      std::error_code tmp_error;
      auto tmp = std::filesystem::temp_directory_path(tmp_error);
      if (tmp_error) {
        return std::filesystem::path();
      }
      // The temp directory is shared, so another user can create this name
      // first; only a real directory is used (ownership and mode are checked
      // below).
      auto user_root = tmp / ("mlx-" + std::to_string(::geteuid()));
      std::string root_reason;
      if (!make_owned_directory(user_root, root_reason)) {
        if (!root_reason.empty()) {
          report_cache_disabled(root_reason);
        }
        return std::filesystem::path();
      }
      cache = user_root / version() / "ptx";
    }

    // [mlxcel #2539] Missing components are created private, and the result
    // is used only if it passes the trust check, whatever its source
    // (MLX_PTX_CACHE_DIR, the persistent default mlxcel's binaries set
    // through it, or the temp fallback). A refused or uncreatable directory
    // turns the cache off, which read_cached_ptx and write_cached_ptx honor;
    // compilation still works.
    if (cache.empty()) {
      return std::filesystem::path();
    }
    if (cache.is_relative()) {
      std::error_code abs_error;
      cache = std::filesystem::absolute(cache, abs_error);
      if (abs_error) {
        return std::filesystem::path();
      }
    }
    // [mlxcel #3503] A valid MLXCEL_CACHE_TRUSTED_ROOT replaces the walk by
    // the descent from that root, which also creates what is missing. The
    // split is taken on the path as given, before weakly_canonical below
    // would resolve a symlink planted under the root. An unusable value is
    // reported here, apart from report_cache_disabled, whose single notice
    // would otherwise be spent before a refusal by the walk.
    {
      PtxTrustedRoot trusted_root;
      std::string ignored;
      if (resolve_ptx_trusted_root(
              env.trusted_root, cache, trusted_root, ignored)) {
        std::string reason;
        const int fd = open_ptx_cache_below_trusted_root(
            trusted_root.root, trusted_root.below, ::geteuid(), reason);
        if (fd < 0) {
          report_cache_disabled(reason);
          return std::filesystem::path();
        }
        auto trusted = trusted_root.root / trusted_root.below;
        active_trusted_root() = {trusted, fd};
        return trusted;
      }
      if (!ignored.empty()) {
        std::fprintf(
            stderr,
            "mlxcel: MLXCEL_CACHE_TRUSTED_ROOT ignored: %s\n",
            ignored.c_str());
        std::fflush(stderr);
      }
    }
    // [mlxcel #2765] Resolve `..` before creating anything. The component
    // walk below would otherwise create <dir>/missing for <dir>/missing/../cache
    // and step back out of it, leaving a stray directory. weakly_canonical
    // resolves the existing prefix as canonical() in the trust check does and
    // normalizes the rest lexically, so the check sees the same directory.
    {
      std::error_code normalize_error;
      auto normalized = std::filesystem::weakly_canonical(cache, normalize_error);
      if (normalize_error || normalized.empty()) {
        return std::filesystem::path();
      }
      cache = std::move(normalized);
    }
    if (!make_private_directories(cache)) {
      return std::filesystem::path();
    }
    std::filesystem::path trusted;
    std::string reason;
    if (!cache_dir_is_trusted(cache, trusted, reason)) {
      report_cache_disabled(reason);
      return std::filesystem::path();
    }
    return trusted;
#endif
  }();
  return cache;
}

std::filesystem::path get_ptx_path(
    const std::filesystem::path& cache_dir,
    const std::string& module_name) {
  constexpr int max_file_name_length = 245;
  if (module_name.size() <= max_file_name_length) {
    return cache_dir / (module_name + ".ptx");
  }

  auto ptx_path = cache_dir;
  int offset = 0;
  while (module_name.size() - offset > max_file_name_length) {
    ptx_path /= module_name.substr(offset, max_file_name_length);
    offset += max_file_name_length;
  }
  ptx_path /= module_name.substr(offset) + ".ptx";

  return ptx_path;
}

#if !defined(_WIN32)
// [mlxcel #2765] Read the cache entry at |path| into |contents|. False (a
// miss) unless it is a regular file owned by the current user or by root that
// neither group nor others can write. The directory checks keep others from
// planting entries, but a file can still be writable by others inside a
// trusted directory, from a restored backup or an earlier umask. Root is
// accepted as cache_dir_is_trusted accepts it for directories: root can write
// any file anyway, and a root-owned prebuilt cache (one baked into a container
// image, say) would otherwise be a permanent miss for a non-root user, with
// every process recompiling every kernel and nothing reported. The file is
// opened without following a symlink (O_NONBLOCK so a FIFO cannot block the
// open) and checked through the descriptor, so the file read is the file
// checked. A short read is a miss too.
bool read_trusted_cache_entry(
    const std::filesystem::path& path,
    std::string& contents) {
  contents.clear();
  // Closes the descriptor on every path, including an exception thrown by
  // contents.resize on an absurd st_size.
  struct FdCloser {
    int fd;
    ~FdCloser() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } guard{-1};
  // [mlxcel #3503] Through the pinned directory when there is one.
  const auto entry = cache_entry_ref(path);
  guard.fd = ::openat(
      entry.dir_fd,
      entry.name.c_str(),
      O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  const int fd = guard.fd;
  if (fd < 0) {
    return false;
  }
  struct stat st;
  bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
      (st.st_uid == ::geteuid() || st.st_uid == 0) &&
      (st.st_mode & (S_IWGRP | S_IWOTH)) == 0;
  if (ok) {
    const auto size = static_cast<size_t>(st.st_size);
    try {
      contents.resize(size);
    } catch (const std::exception&) {
      contents.clear();
      return false;
    }
    size_t done = 0;
    while (done < size) {
      ssize_t n = ::read(fd, contents.data() + done, size - done);
      if (n < 0 && errno == EINTR) {
        continue;
      }
      if (n <= 0) {
        ok = false;
        break;
      }
      done += static_cast<size_t>(n);
    }
  }
  if (!ok) {
    contents.clear();
  }
  return ok;
}
#endif

// Try to read the cached |ptx| and |ptx_kernels| from |cache_dir|.
bool read_cached_ptx(
    const std::filesystem::path& cache_dir,
    const std::string& module_name,
    std::string& ptx,
    std::vector<std::pair<std::string, std::string>>& ptx_kernels) {
  if (cache_dir.empty()) {
    return false;
  }

  auto ptx_path = get_ptx_path(cache_dir, module_name);
  // [mlxcel #2765, #2797] Both files of the entry pass the per-file checks or
  // the entry is a miss. [mlxcel #2492] So is an empty .ptx, so the caller
  // recompiles and republishes it. Upstream accepted an empty .ptx or an empty
  // kernel map, which fails at load time on every launch; with custom kernels
  // now cached, that would break decode permanently.
  if (!read_trusted_cache_entry(ptx_path, ptx) || ptx.empty()) {
    ptx.clear();
    return false;
  }
  std::string kernel_map;
  if (!read_trusted_cache_entry(ptx_path.replace_extension(".txt"), kernel_map)) {
    ptx.clear();
    return false;
  }
  std::istringstream txt_file(kernel_map);
  std::string line;
  bool valid = true;
  while (std::getline(txt_file, line)) {
    auto tab = line.find('\t');
    if (tab == std::string::npos || tab == 0 || tab + 1 >= line.size()) {
      valid = false;
      break;
    }
    ptx_kernels.emplace_back(line.substr(0, tab), line.substr(tab + 1));
  }
  if (!valid || ptx_kernels.empty()) {
    ptx.clear();
    ptx_kernels.clear();
    return false;
  }
  return true;
}

// [mlxcel #2539] Whether |s| has the form of a publish temporary's suffix,
// `.tmp<hex>_<hex>` (process id and clock tick, see write_cached_ptx).
bool is_temp_suffix(std::string_view s) {
  constexpr std::string_view prefix = ".tmp";
  if (!s.starts_with(prefix)) {
    return false;
  }
  s.remove_prefix(prefix.size());
  auto underscore = s.find('_');
  if (underscore == std::string_view::npos) {
    return false;
  }
  auto is_hex = [](std::string_view v) {
    return !v.empty() && std::all_of(v.begin(), v.end(), [](char c) {
      return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
  };
  return is_hex(s.substr(0, underscore)) && is_hex(s.substr(underscore + 1));
}

// [mlxcel #2539] Whether |name| is a publish temporary: the suffix followed
// by the extension of the file it publishes (.txt, .ptx, or the .cu source).
bool is_publish_temporary(std::string_view name) {
  for (std::string_view ext : {".ptx", ".txt", ".cu"}) {
    if (name.size() > ext.size() && name.ends_with(ext) &&
        is_temp_suffix(name.substr(0, name.size() - ext.size()))) {
      return true;
    }
  }
  return false;
}

// [mlxcel #2539] Test-only hook: MLXCEL_PTX_CACHE_TEST_TMP_SUFFIX replaces the
// generated temporary suffix, so a test can plant a file or symlink at the
// exact path a publish will open. Honored only when it has the generated form
// `.tmp<hex>_<hex>`, so it can never carry a path separator; any other value
// is ignored. Empty when unset or ignored.
//
// [mlxcel #2765] Compiled in only when the build defines
// MLXCEL_PTX_CACHE_TEST_HOOKS, which mlxcel-core's build script does for the
// debug and test-fast Cargo profiles and never for release: a shipped binary
// always generates its own suffix.
const std::string& test_temp_suffix() {
  static const std::string suffix = []() -> std::string {
#if defined(MLXCEL_PTX_CACHE_TEST_HOOKS)
    const char* value = std::getenv("MLXCEL_PTX_CACHE_TEST_TMP_SUFFIX");
    if (value != nullptr && is_temp_suffix(value)) {
      return value;
    }
#endif
    return {};
  }();
  return suffix;
}

#if !defined(_WIN32)
// Write all of |data| to |fd|, retrying short writes and EINTR.
bool write_all(int fd, const char* data, size_t size) {
  while (size > 0) {
    ssize_t n = ::write(fd, data, size);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    data += n;
    size -= static_cast<size_t>(n);
  }
  return true;
}
#endif

// Write the |ptx| and |ptx_kernels| to |cache_dir| with |name|.
void write_cached_ptx(
    const std::filesystem::path& cache_dir,
    const std::string& module_name,
    const std::string& ptx,
    const std::vector<std::pair<std::string, std::string>>& ptx_kernels,
    const std::string& source_code) {
  if (cache_dir.empty()) {
    return;
  }

  auto ptx_path = get_ptx_path(cache_dir, module_name);

  // Ensure that the directory exists. A failure only leaves the cache cold.
  auto parent = ptx_path.parent_path();
  if (parent != cache_dir) {
#if defined(_WIN32)
    std::error_code dir_error;
    std::filesystem::create_directories(parent, dir_error);
    if (dir_error) {
      return;
    }
#else
    // [mlxcel #2539] Nested directories (module names over 245 characters)
    // are private like the cache directory itself.
    if (!make_private_entry_directories(parent)) {
      return;
    }
#endif
  }

  // [mlxcel #2492] Publish each file by writing a process-unique temporary and
  // renaming it into place. Upstream wrote the final paths directly, so a
  // second process (a parallel test binary, a server next to a CLI run) could
  // read a truncated .ptx and fail in cuModuleLoadDataEx. The .txt kernel map
  // is published before the .ptx, and the .ptx only when the map made it,
  // because read_cached_ptx keys the hit on the .ptx: once it exists, its map
  // is complete. Each temporary is closed before its state is checked, so a
  // failed final flush (a full disk) is caught before the rename. A failed
  // write or rename only leaves the cache cold, which the next process
  // repairs by recompiling. Within a process get_jit_module serializes
  // writers, so the process id plus a clock tick names the temporary.
#if defined(_WIN32)
  const auto process_id = static_cast<unsigned long long>(_getpid());
#else
  const auto process_id = static_cast<unsigned long long>(getpid());
#endif
  const auto unique_suffix = !test_temp_suffix().empty()
      ? test_temp_suffix()
      : fmt::format(
            ".tmp{:x}_{:x}",
            process_id,
            static_cast<unsigned long long>(
                std::chrono::steady_clock::now().time_since_epoch().count()));
  // [mlxcel #2423] The temporary is named from the suffix and the extension
  // only, not appended to the final name: `get_ptx_path` keeps a module name
  // of up to 245 characters in one path component, so `<name>.txt` plus the
  // suffix could pass the 255-byte NAME_MAX. That open failed with
  // ENAMETOOLONG, the entry was never published, and every process
  // NVRTC-compiled such a kernel again (a 234-character fused tanh-GELU
  // kernel cost about 1.7 s per process). The rename stays within one
  // directory, so publishing is still atomic.
  auto publish = [&](const std::filesystem::path& path,
                     const char* data,
                     size_t size) -> bool {
    auto tmp = path.parent_path() /
        (unique_suffix + path.extension().string());
    bool written = false;
#if defined(_WIN32)
    {
      std::ofstream file(tmp, std::ios::binary);
      if (size > 0) {
        file.write(data, size);
      }
      file.close();
      written = !file.fail();
    }
    std::error_code error;
    if (written) {
      std::filesystem::rename(tmp, path, error);
      if (!error) {
        return true;
      }
    }
    std::filesystem::remove(tmp, error);
    return false;
#else
    // [mlxcel #2539] Create the temporary exclusively and without following
    // a symlink. Upstream's std::ofstream opened an existing path, so a
    // symlink planted at a predicted temporary name was written through,
    // to wherever it pointed. Any failure here (EEXIST from a planted file
    // or symlink, ELOOP) leaves this entry unpublished and the cache cold
    // for this kernel, whose compiled code is still used; the path is not
    // ours, so it is not removed either.
    // [mlxcel #3503] The temporary is created, renamed and removed through
    // the pinned directory when there is one (cache_entry_ref); otherwise
    // these are the same calls by path as before.
    const auto tmp_ref = cache_entry_ref(tmp);
    const auto path_ref = cache_entry_ref(path);
    int fd = ::openat(
        tmp_ref.dir_fd,
        tmp_ref.name.c_str(),
        O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
        0600);
    if (fd < 0) {
      return false;
    }
    written = write_all(fd, data, size);
    if (::close(fd) != 0) {
      written = false;
    }
    if (written &&
        ::renameat(
            tmp_ref.dir_fd,
            tmp_ref.name.c_str(),
            path_ref.dir_fd,
            path_ref.name.c_str()) == 0) {
      return true;
    }
    ::unlinkat(tmp_ref.dir_fd, tmp_ref.name.c_str(), 0);
    return false;
#endif
  };

  // Write the mangled names, then the compiled code
  std::string kernel_map;
  for (const auto& [name, mangled] : ptx_kernels) {
    kernel_map += name;
    kernel_map += '\t';
    kernel_map += mangled;
    kernel_map += '\n';
  }
  auto txt_path = ptx_path;
  txt_path.replace_extension(".txt");
  if (!publish(txt_path, kernel_map.data(), kernel_map.size()) ||
      !publish(ptx_path, ptx.data(), ptx.size())) {
    return;
  }

  // Write the generated code
  auto source_path = ptx_path;
  source_path.replace_extension(".cu");
  publish(source_path, source_code.data(), source_code.size());
}

// [mlxcel #2539] A live publish renames its temporary within milliseconds, so
// one older than this was orphaned by a process killed mid-publish.
constexpr auto kStaleTempAge = std::chrono::hours(1);

// [mlxcel #2539] Remove orphaned publish temporaries from the top level of
// |dir|. Only regular files are removed, judged without following symlinks;
// errors are ignored (the sweep is housekeeping, not correctness).
void sweep_stale_temporaries(const std::filesystem::path& dir) {
#if !defined(_WIN32)
  // [mlxcel #3503] A pinned directory is listed and cleaned through its
  // descriptor: its path may lead somewhere else by now.
  if (const auto probe = cache_entry_ref(dir / "x");
      probe.dir_fd != AT_FDCWD) {
    const int list_fd =
        ::openat(probe.dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    DIR* listing = list_fd >= 0 ? ::fdopendir(list_fd) : nullptr;
    if (listing == nullptr) {
      if (list_fd >= 0) {
        ::close(list_fd);
      }
      return;
    }
    const auto age = std::chrono::duration_cast<std::chrono::seconds>(
        kStaleTempAge).count();
    const auto now = ::time(nullptr);
    while (const dirent* item = ::readdir(listing)) {
      struct stat st;
      if (is_publish_temporary(item->d_name) &&
          ::fstatat(probe.dir_fd, item->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0 &&
          S_ISREG(st.st_mode) && now - st.st_mtime >= age) {
        ::unlinkat(probe.dir_fd, item->d_name, 0);
      }
    }
    ::closedir(listing);
    return;
  }
#endif
  std::error_code error;
  const auto now = std::filesystem::file_time_type::clock::now();
  for (std::filesystem::directory_iterator it(dir, error), end;
       !error && it != end;
       it.increment(error)) {
    const auto& entry = *it;
    if (!is_publish_temporary(entry.path().filename().string())) {
      continue;
    }
    std::error_code entry_error;
    auto status = entry.symlink_status(entry_error);
    if (entry_error || !std::filesystem::is_regular_file(status)) {
      continue;
    }
    auto mtime = std::filesystem::last_write_time(entry.path(), entry_error);
    if (entry_error || now - mtime < kStaleTempAge) {
      continue;
    }
    std::filesystem::remove(entry.path(), entry_error);
  }
}

// [mlxcel #2539] The cache directory for |device|'s modules:
// <ptx_cache_dir()>/sm<cc major><cc minor>-nvrtc<major>.<minor>. compile()
// targets the device's architecture and may emit SASS, so a module built for
// one device or compiler must not be found by another; upstream's flat
// directory shared one name across both. The directory is created private
// and trust-checked like the root, and stale temporaries in it are swept,
// once per process; empty (cache off) when the root is off or either step
// fails. Entries from the flat layout are no longer read.
std::filesystem::path device_cache_dir(Device& device) {
  const auto& root = ptx_cache_dir();
  if (root.empty()) {
    return {};
  }
  int nvrtc_major = 0;
  int nvrtc_minor = 0;
  if (nvrtcVersion(&nvrtc_major, &nvrtc_minor) != NVRTC_SUCCESS) {
    return {};
  }
  const auto key = fmt::format(
      "sm{}{}-nvrtc{}.{}",
      device.compute_capability_major(),
      device.compute_capability_minor(),
      nvrtc_major,
      nvrtc_minor);

  // Leaked like get_jit_module's cache: modules may still be built during
  // static teardown.
  static auto* mtx = new std::mutex;
  static auto* resolved =
      new std::unordered_map<std::string, std::filesystem::path>;
  std::lock_guard<std::mutex> lock(*mtx);
  if (auto it = resolved->find(key); it != resolved->end()) {
    return it->second;
  }

  auto dir = root / key;
#if defined(_WIN32)
  // [mlxcel #2797] As on POSIX: a real directory, then the trust check.
  std::string reason;
  dir = resolve_ptx_cache_subdir(root, key, reason);
  if (dir.empty() && !reason.empty()) {
    report_cache_disabled(reason);
  }
#else
  std::filesystem::path trusted;
  std::string reason;
  if (const auto& trusted_root = active_trusted_root(); trusted_root.fd >= 0) {
    // [mlxcel #3503] Under a trusted root the device subdirectory is opened
    // from the descriptor ptx_cache_dir() kept, not by path, and its own
    // descriptor is kept for the entries.
    const int fd = open_ptx_cache_components(
        trusted_root.fd, trusted_root.dir, key, ::geteuid(), reason);
    if (fd >= 0) {
      pin_cache_dir(dir, fd);
    } else {
      if (!reason.empty()) {
        report_cache_disabled(reason);
      }
      dir.clear();
    }
  } else if (make_owned_directory(dir, reason) &&
      cache_dir_is_trusted(dir, trusted, reason)) {
    dir = std::move(trusted);
  } else {
    if (!reason.empty()) {
      report_cache_disabled(reason);
    }
    dir.clear();
  }
#endif
  if (!dir.empty()) {
    sweep_stale_temporaries(dir);
  }
  resolved->emplace(key, dir);
  return dir;
}

// Return if |device|'s version is not newer than |major|.|minor| version.
inline bool version_lower_equal(Device& device, int major, int minor) {
  if (device.compute_capability_major() < major) {
    return true;
  } else if (device.compute_capability_major() == major) {
    return device.compute_capability_minor() <= minor;
  } else {
    return false;
  }
}

// Return whether NVRTC supports compiling to |device|'s SASS code.
bool compiler_supports_device_sass(Device& device) {
  int nvrtc_major, nvrtc_minor;
  CHECK_NVRTC_ERROR(nvrtcVersion(&nvrtc_major, &nvrtc_minor));
  if (nvrtc_major < 9) {
    return false;
  } else if (nvrtc_major == 9) {
    return version_lower_equal(device, 7, 2);
  } else if (nvrtc_major == 10) {
    return version_lower_equal(device, 7, 5);
  } else if (nvrtc_major == 11 && nvrtc_minor == 0) {
    return version_lower_equal(device, 8, 0);
  } else if (nvrtc_major == 11 && nvrtc_minor < 8) {
    return version_lower_equal(device, 8, 6);
  } else {
    return true;
  }
}

#define INCLUDE_PREFIX "mlx/backend/cuda/device/"

constexpr const char* g_include_names[] = {
    INCLUDE_PREFIX "atomic_ops.cuh",
    INCLUDE_PREFIX "binary_ops.cuh",
    INCLUDE_PREFIX "cast_op.cuh",
    INCLUDE_PREFIX "config.h",
    INCLUDE_PREFIX "complex.cuh",
    INCLUDE_PREFIX "cute_dequant.cuh",
    INCLUDE_PREFIX "fp16_math.cuh",
    INCLUDE_PREFIX "gemm_sm70.cuh",
    INCLUDE_PREFIX "hadamard.cuh",
    INCLUDE_PREFIX "indexing.cuh",
    INCLUDE_PREFIX "mlxcel_grid.cuh",
    INCLUDE_PREFIX "qmm_naive.cuh",
    INCLUDE_PREFIX "qmm_sm80.cuh",
    INCLUDE_PREFIX "qmm_sm90.cuh",
    INCLUDE_PREFIX "scatter_ops.cuh",
    INCLUDE_PREFIX "unary_ops.cuh",
    INCLUDE_PREFIX "ternary_ops.cuh",
    INCLUDE_PREFIX "utils.cuh",
    // Stand-ins for the toolkit headers of these names, which the bundled
    // CUTLASS includes and which mlxcel may not ship. NVRTC takes an include
    // from these names before it searches the include path, so the toolkit's
    // copies are not opened even where one is installed (lablup/mlxcel#3538).
    "cuda_runtime.h",
    "mma.h",
};

#undef INCLUDE_PREFIX

constexpr const char* g_headers[] = {
    jit_source_atomic_ops,
    jit_source_binary_ops,
    jit_source_cast_op,
    jit_source_config,
    jit_source_complex,
    jit_source_cute_dequant,
    jit_source_fp16_math,
    jit_source_gemm_sm70,
    jit_source_hadamard,
    jit_source_indexing,
    jit_source_mlxcel_grid,
    jit_source_qmm_naive,
    jit_source_qmm_sm80,
    jit_source_qmm_sm90,
    jit_source_scatter_ops,
    jit_source_unary_ops,
    jit_source_ternary_ops,
    jit_source_utils,
    jit_source_mlxcel_cuda_runtime_shim,
    jit_source_mlxcel_mma_shim,
};

void compile(
    Device& device,
    const std::string& module_name,
    const std::string& source,
    const std::vector<std::string>& kernel_names,
    std::string& ptx,
    std::vector<std::pair<std::string, std::string>>& ptx_kernels) {
  // Create the program
  nvrtcProgram prog;
  CHECK_NVRTC_ERROR(nvrtcCreateProgram(
      &prog,
      source.c_str(),
      (module_name + ".cu").c_str(),
      std::size(g_headers),
      g_headers,
      g_include_names));
  std::unique_ptr<nvrtcProgram, void (*)(nvrtcProgram*)> prog_freer(
      &prog,
      [](nvrtcProgram* p) { CHECK_NVRTC_ERROR(nvrtcDestroyProgram(p)); });
  for (const auto& name : kernel_names) {
    CHECK_NVRTC_ERROR(nvrtcAddNameExpression(prog, name.c_str()));
  }

  // Required for compiling CUTLASS code.
  std::vector<const char*> args;
  args.push_back("--device-as-default-execution-space");

  // Target current device.
  bool use_sass = compiler_supports_device_sass(device);
  auto cc = device.compute_capability_major();
  std::string arch_tag = (cc >= 9) ? "a" : "";
  std::string compute = fmt::format(
      "--gpu-architecture={}_{}{}{}",
      use_sass ? "sm" : "compute",
      cc,
      device.compute_capability_minor(),
      arch_tag);
  args.push_back(compute.c_str());
  for (const auto& include : include_path_args()) {
    args.push_back(include.c_str());
  }

  // Compile program.
  nvrtcResult compile_result =
      nvrtcCompileProgram(prog, args.size(), args.data());
  if (compile_result != NVRTC_SUCCESS) {
    size_t log_size;
    CHECK_NVRTC_ERROR(nvrtcGetProgramLogSize(prog, &log_size));
    std::vector<char> log(log_size + 1, 0);
    CHECK_NVRTC_ERROR(nvrtcGetProgramLog(prog, log.data()));
    throw std::runtime_error(
        fmt::format("Failed to compile kernel: {}.", log.data()));
  }

  // Get mangled names of kernel names.
  for (const auto& name : kernel_names) {
    const char* mangled;
    CHECK_NVRTC_ERROR(nvrtcGetLoweredName(prog, name.c_str(), &mangled));
    ptx_kernels.emplace_back(name, mangled);
  }

  // Get ptx data.
  size_t ptx_size;
  if (use_sass) {
    CHECK_NVRTC_ERROR(nvrtcGetCUBINSize(prog, &ptx_size));
  } else {
    CHECK_NVRTC_ERROR(nvrtcGetPTXSize(prog, &ptx_size));
  }
  ptx.resize(ptx_size);
  if (use_sass) {
    CHECK_NVRTC_ERROR(nvrtcGetCUBIN(prog, ptx.data()));
  } else {
    CHECK_NVRTC_ERROR(nvrtcGetPTX(prog, ptx.data()));
  }
}

} // namespace

bool JitModule::load(
    const std::string& module_name,
    const std::string& ptx,
    const std::vector<std::pair<std::string, std::string>>& ptx_kernels,
    bool from_cache) {
  // Load module.
  char jit_log[4089] = {};
  CUjit_option options[] = {
      CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void* values[] = {jit_log, reinterpret_cast<void*>(std::size(jit_log) - 1)};
  CUmodule module;
  CUresult jit_result = cuModuleLoadDataEx(
      &module, ptx.data(), std::size(options), options, values);
  if (jit_result != CUDA_SUCCESS) {
    if (from_cache &&
        (jit_result == CUDA_ERROR_INVALID_IMAGE ||
         jit_result == CUDA_ERROR_INVALID_PTX ||
         jit_result == CUDA_ERROR_UNSUPPORTED_PTX_VERSION ||
         jit_result == CUDA_ERROR_NO_BINARY_FOR_GPU)) {
      return false;
    }
    throw std::runtime_error(
        fmt::format(
            "Failed to load compiled {} kernel: {}.", module_name, jit_log));
  }
  module_.reset(module);

  // Load kernels.
  for (const auto& [name, mangled] : ptx_kernels) {
    CUfunction kernel;
    auto result = cuModuleGetFunction(&kernel, module, mangled.c_str());
    if (from_cache && result == CUDA_ERROR_NOT_FOUND) {
      kernels_.clear();
      module_.reset();
      return false;
    }
    check_cuda_error("cuModuleGetFunction", result);
    kernels_[name] = std::make_tuple(kernel, false, 0);
  }
  return true;
}

JitModule::JitModule(
    Device& device,
    const std::string& module_name,
    const KernelBuilder& builder,
    bool use_disk_cache,
    DiskCache disk_cache) {
  // Will hold the actual device executable source code and kernel names
  std::string ptx;
  std::vector<std::pair<std::string, std::string>> ptx_kernels;

  // [mlxcel #2539] Keyed by device and compiler, trust-checked; empty when
  // the disk cache is off.
  // [mlxcel #2833] Empty too when the caller bypasses the cache entirely.
  const std::filesystem::path cache_dir = disk_cache == DiskCache::Use
      ? device_cache_dir(device)
      : std::filesystem::path();

  // Compile from source (or take the precompiled blob) and publish the result
  // to the file cache.
  auto compile_and_publish = [&]() {
    ptx.clear();
    ptx_kernels.clear();
    auto [precompiled, source_code, kernel_names] = builder();

    // Get the PTX or cubin
    if (precompiled) {
      ptx = std::move(source_code);
      for (auto& name : kernel_names) {
        ptx_kernels.emplace_back(name, name);
      }
    } else {
      // The first NVRTC compile on a cold cache makes the first response
      // noticeably slower (gather/indexing kernels are JIT-built here). Emit a
      // one-time notice so the latency is not a mystery; a function-local static
      // initializes exactly once and is thread-safe. Suppress with
      // MLXCEL_QUIET_JIT.
      [[maybe_unused]] static const bool mlxcel_jit_notice = []() {
        if (std::getenv("MLXCEL_QUIET_JIT") == nullptr) {
          std::fputs(
              "Compiling CUDA kernels (first run on this host; cached for later runs)...\n",
              stderr);
          std::fflush(stderr);
        }
        return true;
      }();
      compile(device, module_name, source_code, kernel_names, ptx, ptx_kernels);
    }

    // Save them in the file cache for the next launch.
    //
    // [mlxcel #2492] Upstream skips the write when use_disk_cache is false,
    // which only custom_kernel.cpp passes, so every mx.fast.cuda_kernel was
    // NVRTC-compiled again in every process (the read above is attempted
    // either way, it just never hit). mlxcel's fused decode kernels (MoE,
    // SSM, ...) are custom kernels, and their first launch lands inside the
    // first decode step: on GB10 the fused MoE pair alone added about 1.2 s
    // to each `mlxcel generate`, which made granite-4.0-h decode at -n 256
    // read 20% slower with the kernel than without it although the kernel
    // is faster per token (docs/benchmark_results/
    // fused-moe-jit-cache-gb10-2026-10-22.md). The module name already keys
    // on the template-argument hash and on a hash of the full source
    // (custom_kernel.cpp), so a hit can only return code compiled from the
    // same source, which makes caching them as safe as caching the built-in
    // kernels. The parameter stays for upstream signature parity.
    (void)use_disk_cache;
    write_cached_ptx(cache_dir, module_name, ptx, ptx_kernels, source_code);
  };

  // Try to load them from the file cache
  const bool cache_hit =
      read_cached_ptx(cache_dir, module_name, ptx, ptx_kernels);
  if (!cache_hit) {
    compile_and_publish();
  }

  // Load the module
  if (!cache_hit) {
    load(module_name, ptx, ptx_kernels, /* from_cache */ false);
    return;
  }
  // [mlxcel #2492] A cached entry that fails to load (a truncated or corrupt
  // file, or code built for another device) is discarded and rebuilt once, so
  // a bad entry cannot break the kernel permanently. Upstream's `load` reports
  // the usual load errors of a cached entry by returning false; any other
  // error it throws gets the same single retry here. A second failure takes
  // the original error path.
  bool loaded = false;
  try {
    loaded = load(module_name, ptx, ptx_kernels, /* from_cache */ true);
  } catch (const std::exception&) {
  }
  if (loaded) {
    return;
  }
  kernels_.clear();
  module_.reset();
  auto bad_path = get_ptx_path(cache_dir, module_name);
#if defined(_WIN32)
  std::error_code remove_error;
  std::filesystem::remove(bad_path, remove_error);
#else
  // [mlxcel #3503] Through the pinned directory when there is one.
  const auto bad_ref = cache_entry_ref(bad_path);
  ::unlinkat(bad_ref.dir_fd, bad_ref.name.c_str(), 0);
#endif
  compile_and_publish();
  load(module_name, ptx, ptx_kernels, /* from_cache */ false);
}

std::pair<CUfunction, uint32_t> JitModule::get_kernel_and_dims(
    const std::string& kernel_name,
    std::function<void(CUfunction)> configure_kernel) {
  auto it = kernels_.find(kernel_name);
  if (it == kernels_.end()) {
    throw std::runtime_error(
        fmt::format("There is no kernel named {}.", kernel_name));
  }

  // [mlxcel #1566] Serialize the lazy fill below. Upstream published the
  // configured flag before max_block_dim, so a second thread could observe the
  // flag set, skip the block, and read max_block_dim while it was still zero.
  // That zero reaches get_launch_args as max_block_dim, which computes
  // block_dim = min(max_block_dim, nthreads) = 0 and then divides nthreads by
  // it, raising SIGFPE. Reproduced on a Tesla V100 with
  // `mlxcel_core ffi_tests::compiled --test-threads=4`, which dies in the grid
  // computation for a compiled kernel; the same fault predates this repository's
  // Volta work and is upstream's, not the overlay's.
  //
  // The lock is held across configure_kernel, which is safe: every call site
  // passes a lambda that only calls cuFuncSetAttribute and never re-enters this
  // function. kernels_.find above needs no lock because the map is filled once
  // in the constructor, under the write lock in get_jit_module, and is never
  // restructured afterwards; only the two mapped fields are mutated here.
  std::lock_guard<std::mutex> lock(kernels_mtx_);

  // If it is the first time we run this kernel then configure it. Do it only
  // once!
  auto kernel = std::get<0>(it->second);
  if (!std::get<1>(it->second)) {
    if (configure_kernel) {
      configure_kernel(kernel);
    }
    // Publish max_block_dim before the flag, so that even without the lock a
    // reader that sees the flag set cannot observe a zero dimension.
    std::get<2>(it->second) = max_occupancy_block_dim(kernel);
    std::get<1>(it->second) = true;
  }

  return {kernel, std::get<2>(it->second)};
}

CUfunction JitModule::get_kernel(
    const std::string& kernel_name,
    std::function<void(CUfunction)> configure_kernel) {
  return get_kernel_and_dims(kernel_name, std::move(configure_kernel)).first;
}

std::string jit_cache_signature(Device& device) {
  static auto signature = [] {
    int major, minor;
    CHECK_NVRTC_ERROR(nvrtcVersion(&major, &minor));
    std::string inputs =
        fmt::format("{}_{}_{}_{}", version(), major, minor, CUDART_VERSION);
    for (const auto* header : g_headers) {
      inputs += header;
    }
    for (const auto& path : include_path_args()) {
      inputs += path;
    }
    return std::hash<std::string>{}(inputs);
  }();
  return fmt::format(
      "sm{}{}_{:x}",
      device.compute_capability_major(),
      device.compute_capability_minor(),
      signature);
}

JitModule& get_jit_module(
    Device& device,
    const std::string& name,
    const KernelBuilder& builder,
    bool use_disk_cache,
    DiskCache disk_cache) {
  // The cache are leak intentionally as user code may still be running JIT
  // compiled code after main thread teardown.
  static auto* cache = new std::unordered_map<std::string, JitModule>;
  static auto* mtx = new std::shared_mutex;

  {
    std::shared_lock rlock(*mtx);
    if (auto it = cache->find(name); it != cache->end()) {
      return it->second;
    }
  }

  std::unique_lock wlock(*mtx);
  auto it = cache->find(name);
  if (it == cache->end()) {
    it = cache
             ->try_emplace(
                 name, device, name, builder, use_disk_cache, disk_cache)
             .first;
  }
  return it->second;
}

} // namespace mlx::core::cu
