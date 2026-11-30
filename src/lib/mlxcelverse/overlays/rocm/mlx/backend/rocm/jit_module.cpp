// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/jit_module.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/runtime_dir.h"
#include "mlx/backend/rocm/utils.h"
#include "mlx/version.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <unordered_set>

#include <fcntl.h>
#include <hip/hiprtc.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

// Last: on Windows it brings in <windows.h>, whose macros must not reach the
// headers above.
#include "mlx/backend/rocm/hsaco_cache_dir.h"

namespace mlx::core::rocm {

namespace {

#ifdef _WIN32
constexpr const char* kNullDevice = "NUL";
constexpr int kStderrFd = 2;
inline int sys_dup(int fd) {
  return _dup(fd);
}
inline int sys_dup2(int from, int to) {
  return _dup2(from, to);
}
inline int sys_open_null() {
  return _open(kNullDevice, _O_WRONLY);
}
inline int sys_close(int fd) {
  return _close(fd);
}
#else
constexpr int kStderrFd = STDERR_FILENO;
inline int sys_dup(int fd) {
  return dup(fd);
}
inline int sys_dup2(int from, int to) {
  return dup2(from, to);
}
inline int sys_open_null() {
  return open("/dev/null", O_WRONLY);
}
inline int sys_close(int fd) {
  return close(fd);
}
#endif

// RAII helper that silences stderr during hipRTC compilation.
// AMD's comgr library (used by hipRTC) unconditionally writes preprocessed
// source and internal diagnostics to fd 2. This floods the terminal with
// thousands of lines of compiler-internal defines every time a new fused
// kernel is JIT-compiled.
struct StderrSuppressor {
  StderrSuppressor() {
    saved_fd_ = sys_dup(kStderrFd);
    if (saved_fd_ >= 0) {
      int devnull = sys_open_null();
      if (devnull >= 0) {
        sys_dup2(devnull, kStderrFd);
        sys_close(devnull);
        active_ = true;
      } else {
        // Could not open the null device — leave stderr alone.
        sys_close(saved_fd_);
        saved_fd_ = -1;
      }
    }
  }
  ~StderrSuppressor() {
    restore();
  }
  void restore() {
    if (active_) {
      fflush(stderr);
      sys_dup2(saved_fd_, kStderrFd);
      sys_close(saved_fd_);
      saved_fd_ = -1;
      active_ = false;
    }
  }
  StderrSuppressor(const StderrSuppressor&) = delete;
  StderrSuppressor& operator=(const StderrSuppressor&) = delete;

 private:
  int saved_fd_ = -1;
  bool active_ = false;
};

// Extract the last N lines from a compiler log.  AMD comgr prepends the
// entire preprocessed source to the error log, making it enormous.  The
// actual compiler errors are always at the end.
std::string tail_lines(const std::string& text, size_t n = 60) {
  if (text.empty()) {
    return text;
  }
  // Walk backwards to find the start of the last `n` lines.
  size_t count = 0;
  size_t pos = text.size();
  while (pos > 0 && count < n) {
    --pos;
    if (text[pos] == '\n') {
      ++count;
    }
  }
  if (pos > 0) {
    // Skip past the newline we stopped on.
    return "... [preprocessed source truncated] ...\n" + text.substr(pos + 1);
  }
  return text;
}

// Truncate long kernel names to avoid exceeding filesystem 255-byte limit.
// Names > 200 chars are replaced with a prefix + hash.
std::string safe_filename(const std::string& name) {
  constexpr size_t kMaxLen = 200;
  if (name.size() <= kMaxLen) {
    return name;
  }
  auto h = std::hash<std::string>{}(name);
  std::ostringstream oss;
  oss << name.substr(0, 64) << "_" << std::hex << h;
  return oss.str();
}

#define CHECK_HIPRTC_ERROR(cmd) check_hiprtc_error(#cmd, (cmd))

void check_hiprtc_error(const char* name, hiprtcResult err) {
  if (err != HIPRTC_SUCCESS) {
    std::ostringstream oss;
    oss << name << " failed: " << hiprtcGetErrorString(err);
    throw std::runtime_error(oss.str());
  }
}

// An empty variable counts as unset: "" would turn the hiprtc include flag
// into "-I/include", the root of the current drive on Windows, where any local
// user can plant hip/hip_runtime.h. Matches windows_rocm::resolve_rocm_root in
// mlxcel-core's build script.
const char* getenv_nonempty(const char* name) {
  const char* value = std::getenv(name);
  return (value && *value) ? value : nullptr;
}

// The include directory hiprtc compiles against, from the candidates in
// order: ROCM_HOME and ROCM_PATH, each a ROCm root whose include/ is used
// (explicit overrides); then the include/ of the ROCm runtime directory the
// DLLs were loaded from when that directory is a runtime bundle
// (`runtime_is_bundle`: MLXCEL_ROCM_RUNTIME_DIR or the executable's
// directory, Windows, lablup/mlxcel#2606; on Linux the directory the loader
// took libamdhip64 from, lablup/mlxcel#3594) and holds hip/hip_runtime.h; then
// HIP_PATH (Windows), whose include/ is used, and which a bundle outranks
// because the HIP SDK installer sets it machine-wide rather than per run
// (lablup/mlxcel#2639); then the runtime directory's include/ when it is the
// build-time SDK; then the build-time include directory if it still exists on
// disk (Windows, lablup/mlxcel#2602); then /opt/rocm/include if it exists
// (Linux). Pure, so the order reads in one place: callers pass the getenv
// results (nullptr or "" is unset), the runtime include directory ("" if none
// qualifies), whether the runtime directory is a bundle, the baked directory
// (nullptr if none) and whether it and /opt/rocm exist. Returns "" when
// nothing qualifies.
std::string choose_rocm_include_dir(
    const char* rocm_home,
    const char* rocm_path,
    const char* hip_path,
    const std::string& runtime_include_dir,
    bool runtime_is_bundle,
    const char* baked_include_dir,
    bool baked_include_dir_exists,
    bool opt_rocm_exists) {
  for (const char* root : {rocm_home, rocm_path}) {
    if (root && *root) {
      return std::string(root) + "/include";
    }
  }
  if (runtime_is_bundle && !runtime_include_dir.empty()) {
    return runtime_include_dir;
  }
  if (hip_path && *hip_path) {
    return std::string(hip_path) + "/include";
  }
  if (!runtime_include_dir.empty()) {
    return runtime_include_dir;
  }
  if (baked_include_dir && *baked_include_dir && baked_include_dir_exists) {
    return baked_include_dir;
  }
  if (opt_rocm_exists) {
    return "/opt/rocm/include";
  }
  return "";
}

#if defined(_WIN32)
// The HIP headers that belong to the ROCm runtime directory, as UTF-8 (the
// encoding of the baked directory): <runtime dir>/include, or the include/
// beside it, which is where both the SDK (bin/ and include/ under one root)
// and the runtime bundle keep them. "" when neither holds hip/hip_runtime.h.
std::string runtime_include_dir() {
  const std::filesystem::path& runtime = rocm_runtime_dir();
  if (runtime.empty()) {
    return "";
  }
  for (const std::filesystem::path& include :
       {runtime / "include", runtime.parent_path() / "include"}) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(
            include / "hip" / "hip_runtime.h", ec)) {
      // u8string() throws for a path that is not valid UTF-16 (an unpaired
      // surrogate); fall through to the next candidate instead of letting
      // the exception escape the JIT.
      try {
        auto utf8 = include.u8string(); // std::u8string from C++20
        return std::string(utf8.begin(), utf8.end());
      } catch (const std::exception&) {
        return "";
      }
    }
  }
  return "";
}
#endif

// Return the ROCm include directory for the hiprtc -I flag.
const std::string& rocm_include_dir() {
  static std::string dir = []() -> std::string {
#if defined(_WIN32)
    // Set by the HIP SDK installer.
    const char* hip_path = getenv_nonempty("HIP_PATH");
#else
    const char* hip_path = nullptr;
#endif
#if defined(_WIN32)
    // <runtime dir>/include when the chosen runtime directory ships the HIP
    // headers, so a runtime bundle compiles against its own headers.
    std::string runtime_include = runtime_include_dir();
    RuntimeDirSource runtime_source = rocm_runtime_dir_source();
    bool runtime_is_bundle = runtime_source == RuntimeDirSource::Env ||
        runtime_source == RuntimeDirSource::ExeDir;
#elif defined(__linux__)
    // [mlxcel #3594] <dir>/../include of the directory the loader took
    // libamdhip64 from, when it holds the HIP headers: a runtime bundle
    // compiles against its own headers with ROCM_PATH unset, below the
    // explicit ROCM_HOME/ROCM_PATH and above the /opt/rocm fallback.
    std::string runtime_include = runtime_include_dir_for_library(
        rocm_hip_library_path(), [](const std::string& include) {
          std::error_code ec;
          return std::filesystem::is_regular_file(
              std::filesystem::path(include) / "hip" / "hip_runtime.h", ec);
        });
    RuntimeDirSource runtime_source = runtime_include.empty()
        ? RuntimeDirSource::None
        : RuntimeDirSource::LoadedLibrary;
    bool runtime_is_bundle = !runtime_include.empty();
#else
    std::string runtime_include;
    RuntimeDirSource runtime_source = RuntimeDirSource::None;
    bool runtime_is_bundle = false;
#endif
#if defined(_WIN32) && defined(MLXCEL_ROCM_INCLUDE_DIR)
    // <ROCM_PATH>/include of the SDK the binary was built against, so a
    // binary started without ROCM_PATH still JIT-compiles.
    const char* baked = MLXCEL_ROCM_INCLUDE_DIR;
    bool baked_exists = std::filesystem::exists(baked);
#else
    const char* baked = nullptr;
    bool baked_exists = false;
#endif
#if defined(__linux__)
    bool opt_rocm_exists = std::filesystem::exists("/opt/rocm");
#else
    bool opt_rocm_exists = false;
#endif
    const char* rocm_home_env = getenv_nonempty("ROCM_HOME");
    const char* rocm_path_env = getenv_nonempty("ROCM_PATH");
    std::string chosen = choose_rocm_include_dir(
        rocm_home_env,
        rocm_path_env,
        hip_path,
        runtime_include,
        runtime_is_bundle,
        baked,
        baked_exists,
        opt_rocm_exists);
    if (chosen.empty()) {
      throw std::runtime_error(
          "Environment variable ROCM_HOME or ROCM_PATH is not set.");
    }
    // One line when an environment variable and a runtime bundle offered
    // different headers, naming both. On Linux ROCM_PATH=/opt/rocm/core-10.1
    // and a runtime loaded through the /opt/rocm/lib symlink name one
    // directory under two strings, so the file system has the last word.
    std::string notice = rocm_include_dir_notice(
        rocm_home_env,
        rocm_path_env,
        hip_path,
        runtime_include,
        runtime_is_bundle,
        runtime_dir_source_name(runtime_source),
        chosen);
#if defined(__linux__)
    if (!notice.empty()) {
      std::error_code ec;
      if (std::filesystem::equivalent(chosen, runtime_include, ec)) {
        notice.clear();
      }
    }
#endif
    if (!notice.empty()) {
      std::fprintf(stderr, "%s\n", notice.c_str());
      std::fflush(stderr);
    }
    return chosen;
  }();
  return dir;
}

std::string get_gpu_arch();

#if !defined(_WIN32)
// [mlxcel #3527] The gid Rule 1 trusts, or -1. See hsaco_cache_dir_trust.h.
std::atomic<std::int64_t>& hsaco_trusted_group_storage() {
  static std::atomic<std::int64_t> gid{-1};
  return gid;
}

// [mlxcel #3527] Say once per process that MLXCEL_CACHE_TRUSTED_ROOT was not
// used and why; the strict walk applies instead. Kept apart from
// report_hsaco_cache_disabled, whose single notice a refusal by the walk may
// still need.
void report_hsaco_trusted_root_ignored(const std::string& detail) {
  static std::once_flag once;
  std::call_once(once, [&]() {
    std::fprintf(
        stderr, "mlxcel: MLXCEL_CACHE_TRUSTED_ROOT ignored: %s\n", detail.c_str());
    std::fflush(stderr);
  });
}
#endif

// [mlxcel #2641] Say once per process that the disk cache is off and why, so a
// user can see why every run compiles again and fix the directory. A refused
// cache is a configuration problem, not progress noise.
void report_hsaco_cache_disabled(const std::string& detail) {
  static std::once_flag once;
  std::call_once(once, [&]() {
    std::fprintf(
        stderr, "mlxcel: ROCm kernel disk cache disabled: %s\n", detail.c_str());
    std::fflush(stderr);
  });
}

// Get the cache directory for storing compiled results. The GPU arch is part of
// the path so that, on a multi-GPU host (e.g. an integrated gfx1151 APU + a
// discrete gfx1201 R9700), kernels compiled for one arch are never loaded on
// the other — which fails with "no kernel image" or, worse, silently hangs.
//
// Resolve per CURRENT-device arch and memoize per arch. A single static path
// would freeze the arch to whatever device was current at the FIRST call (the
// default device 0 / APU, e.g. from a load-time static initializer), then serve
// that arch's cache dir to kernels compiled for the OTHER device — defeating
// the whole purpose on a multi-GPU host.
const std::filesystem::path& hsaco_cache_dir() {
  static std::mutex mtx;
  static std::map<std::string, std::filesystem::path> by_arch;
  std::string arch = get_gpu_arch();
  std::lock_guard<std::mutex> lk(mtx);
  if (auto it = by_arch.find(arch); it != by_arch.end()) {
    return it->second;
  }
  // [mlxcel #2641] Per-user by default and refused unless every component is
  // private: read_cached_hsaco loads what it finds here into the GPU. Upstream's
  // shared <tmp>/mlx could be created first by another user, who could then
  // plant kernels for everyone else. An empty path turns the cache off;
  // compilation still works.
#if defined(_WIN32)
  HsacoCacheDir cache = resolve_hsaco_cache_dir(
      hsaco_cache_env_from_process(), version(), arch, cache_current_euid());
#else
  // [mlxcel #3527] Rule 1's gid and Rule 2's trusted root. Under a trusted
  // root the directory above <arch> is opened once and kept, so every arch is
  // opened from the directory the first descent checked; entries are read and
  // published through the pinned <arch> descriptor.
  static HsacoTrustedParent trusted_parent;
  HsacoCacheTrust trust;
  trust.trusted_gid = hsaco_trusted_group_storage().load();
  trust.trusted_root = hsaco_cache_trusted_root_from_process();
  trust.parent = &trusted_parent;
  HsacoCacheDir cache = resolve_hsaco_cache_dir(
      hsaco_cache_env_from_process(), version(), arch, cache_current_euid(), trust);
  if (!cache.ignored.empty()) {
    report_hsaco_trusted_root_ignored(cache.ignored);
  }
#endif
  if (!cache.refusal.empty()) {
    report_hsaco_cache_disabled(cache.refusal);
  }
  return by_arch.emplace(std::move(arch), std::move(cache.dir)).first->second;
}

// Get the path for HSACO file, splitting long names into nested directories.
// [mlxcel #2641] Nothing below the cache directory is trust-checked, and it does
// not have to be: JitModule passes safe_filename(module_name), which caps a name
// at 200 characters, so with the 245 limit below the nesting branch is not reached
// and every entry sits directly in the checked directory.
// This mirrors the CUDA backend approach to handle long kernel names that
// would otherwise exceed filesystem filename limits (typically 255 chars).
std::filesystem::path get_hsaco_path(
    const std::filesystem::path& cache_dir,
    const std::string& module_name,
    const std::string& extension) {
  constexpr int max_file_name_length = 245;
  if (module_name.size() <= max_file_name_length) {
    return cache_dir / (module_name + extension);
  }

  auto hsaco_path = cache_dir;
  int offset = 0;
  while (module_name.size() - offset > max_file_name_length) {
    hsaco_path /= module_name.substr(offset, max_file_name_length);
    offset += max_file_name_length;
  }
  hsaco_path /= module_name.substr(offset) + extension;

  return hsaco_path;
}

// Try to read the cached |hsaco| and |hsaco_kernels| from |cache_dir|.
// If |expected_source| is non-null, the cached .hip source must match it
// exactly or the cache is treated as a miss (kernel source changed in place
// without a version bump — a stale binary would have a mismatched ABI).
bool read_cached_hsaco(
    const std::filesystem::path& cache_dir,
    const std::string& module_name,
    std::string& hsaco,
    std::vector<std::pair<std::string, std::string>>& hsaco_kernels,
    const std::string* expected_source = nullptr) {
  if (cache_dir.empty()) {
    return false;
  }

  // [mlxcel #2641] Each entry must pass read_trusted_cache_entry, the .txt too:
  // it picks the function each kernel name launches. An entry that cannot be
  // used is a miss, as in the CUDA overlay (#2492), so the caller compiles and
  // republishes it: an empty .hsaco, a missing or empty .txt, or a malformed
  // .txt line, any of which would otherwise fail at load or launch on every run.
  if (expected_source) {
    std::string cached_source;
    if (!read_trusted_cache_entry(
            get_hsaco_path(cache_dir, module_name, ".hip"), cached_source) ||
        cached_source != *expected_source) {
      return false;
    }
  }

  std::string kernel_map;
  if (!read_trusted_cache_entry(
          get_hsaco_path(cache_dir, module_name, ".hsaco"), hsaco) ||
      hsaco.empty() ||
      !read_trusted_cache_entry(
          get_hsaco_path(cache_dir, module_name, ".txt"), kernel_map)) {
    hsaco.clear();
    return false;
  }
  std::istringstream lines(kernel_map);
  std::string line;
  bool valid = true;
  while (std::getline(lines, line)) {
    auto tab = line.find('\t');
    if (tab == std::string::npos || tab == 0 || tab + 1 >= line.size()) {
      valid = false;
      break;
    }
    hsaco_kernels.emplace_back(line.substr(0, tab), line.substr(tab + 1));
  }
  if (!valid || hsaco_kernels.empty()) {
    hsaco.clear();
    hsaco_kernels.clear();
    return false;
  }
  return true;
}

// Write the |hsaco| and |hsaco_kernels| to |cache_dir| with |name|. Entries are
// published atomically with mode 0600 ([mlxcel #2641]): the mangled names, then
// the compiled code, then the source a later read compares against.
void write_cached_hsaco(
    const std::filesystem::path& cache_dir,
    const std::string& module_name,
    const std::string& hsaco,
    const std::vector<std::pair<std::string, std::string>>& hsaco_kernels,
    const std::string& source_code) {
  if (cache_dir.empty()) {
    return;
  }

  auto hsaco_path = get_hsaco_path(cache_dir, module_name, ".hsaco");

  // Create parent directories if they don't exist (for long module names)
  if (!make_private_directories(hsaco_path.parent_path())) {
    return;
  }

  std::string kernel_map;
  for (const auto& [name, mangled] : hsaco_kernels) {
    kernel_map += name;
    kernel_map += '\t';
    kernel_map += mangled;
    kernel_map += '\n';
  }
  if (!publish_cache_entry(
          get_hsaco_path(cache_dir, module_name, ".txt"),
          kernel_map.data(),
          kernel_map.size()) ||
      !publish_cache_entry(hsaco_path, hsaco.data(), hsaco.size())) {
    return;
  }
  publish_cache_entry(
      get_hsaco_path(cache_dir, module_name, ".hip"),
      source_code.data(),
      source_code.size());
}

// Get GPU architecture string for the current device
std::string get_gpu_arch() {
  hipDeviceProp_t props;
  int device_id;
  CHECK_HIP_ERROR(hipGetDevice(&device_id));
  CHECK_HIP_ERROR(hipGetDeviceProperties(&props, device_id));
  // gcnArchName already contains the full architecture name like "gfx1011"
  return std::string(props.gcnArchName);
}

void compile(
    Device& device,
    const std::string& module_name,
    const std::string& source,
    const std::vector<std::string>& kernel_names,
    std::string& hsaco,
    std::vector<std::pair<std::string, std::string>>& hsaco_kernels) {
  // Create the program
  // Use a hash of the module name to avoid "File name too long" errors
  // from hiprtc creating temporary files with the program name.
  auto program_name = "kernel_" +
      std::to_string(std::hash<std::string>{}(module_name)) + ".hip";
  hiprtcProgram prog;
  CHECK_HIPRTC_ERROR(hiprtcCreateProgram(
      &prog, source.c_str(), program_name.c_str(), 0, nullptr, nullptr));

  std::unique_ptr<hiprtcProgram, void (*)(hiprtcProgram*)> prog_freer(
      &prog,
      [](hiprtcProgram* p) { CHECK_HIPRTC_ERROR(hiprtcDestroyProgram(p)); });

  for (const auto& name : kernel_names) {
    CHECK_HIPRTC_ERROR(hiprtcAddNameExpression(prog, name.c_str()));
  }

  // Compile program.
  std::vector<const char*> args;
  std::vector<std::string> arg_strings;

  // Add standard flags
  arg_strings.push_back("--std=c++17");
  arg_strings.push_back("-O3");
  arg_strings.push_back("-DMLX_USE_ROCM");

  // Add GPU architecture
  std::string gpu_arch = get_gpu_arch();
  std::string arch_flag = "--offload-arch=" + gpu_arch;
  arg_strings.push_back(arch_flag);

  // Add include paths
  std::string rocm_include = "-I" + rocm_include_dir();
  arg_strings.push_back(rocm_include);

  for (const auto& arg : arg_strings) {
    args.push_back(arg.c_str());
  }

  // Suppress stderr during hipRTC compilation.  AMD's comgr backend
  // unconditionally dumps the entire preprocessed source to fd 2, flooding
  // the terminal with thousands of lines of compiler-internal defines.
  StderrSuppressor suppressor;
  hiprtcResult compile_result =
      hiprtcCompileProgram(prog, args.size(), args.data());
  suppressor.restore(); // restore stderr before any error reporting

  if (compile_result != HIPRTC_SUCCESS) {
    size_t log_size;
    CHECK_HIPRTC_ERROR(hiprtcGetProgramLogSize(prog, &log_size));
    std::vector<char> log(log_size + 1, 0);
    CHECK_HIPRTC_ERROR(hiprtcGetProgramLog(prog, log.data()));
    // The comgr log prepends the entire preprocessed source before the
    // actual error messages.  Truncate to only the trailing error lines.
    std::string truncated = tail_lines(std::string(log.data()));
    std::ostringstream oss;
    oss << "Failed to compile kernel '" << module_name << "': " << truncated;
    throw std::runtime_error(oss.str());
  }

  // Get mangled names of kernel names.
  for (const auto& name : kernel_names) {
    const char* mangled;
    CHECK_HIPRTC_ERROR(hiprtcGetLoweredName(prog, name.c_str(), &mangled));
    hsaco_kernels.emplace_back(name, mangled);
  }

  // Get code data.
  size_t code_size;
  CHECK_HIPRTC_ERROR(hiprtcGetCodeSize(prog, &code_size));
  hsaco.resize(code_size);
  CHECK_HIPRTC_ERROR(hiprtcGetCode(prog, hsaco.data()));
}

void load_module(
    const std::string& module_name,
    const std::string& hsaco,
    const std::vector<std::pair<std::string, std::string>>& hsaco_kernels,
    hipModule_t& module_,
    std::unordered_map<std::string, std::pair<hipFunction_t, bool>>& kernels) {
  // Load module.
  hipError_t load_result = hipModuleLoadData(&module_, hsaco.data());
  if (load_result != hipSuccess) {
    std::ostringstream oss;
    oss << "Failed to load compiled " << module_name
        << " kernel: " << hipGetErrorString(load_result) << ".";
    throw std::runtime_error(oss.str());
  }

  // Load kernels.
  for (const auto& [name, mangled] : hsaco_kernels) {
    hipFunction_t kernel;
    CHECK_HIP_ERROR(hipModuleGetFunction(&kernel, module_, mangled.c_str()));
    kernels[name] = std::make_pair(kernel, false);
  }
}

} // namespace

#if !defined(_WIN32)
void set_hsaco_cache_trusted_group(std::int64_t gid) {
  hsaco_trusted_group_storage().store(gid < 0 ? -1 : gid);
}
#endif

JitModule::JitModule(
    Device& device,
    const std::string& module_name,
    const KernelBuilder& builder,
    bool use_disk_cache) {
  // Bind the target device before compiling/loading: hipModuleLoadData and
  // hipModuleGetFunction load into the CURRENT device's context, and the
  // kernels are later launched on this device's stream. If the module loaded
  // into device 0's context but launches on device 1, the queue wedges.
  device.make_current();
  // Will hold the actual device executable source code and kernel names
  std::string hsaco;
  std::vector<std::pair<std::string, std::string>> hsaco_kernels;

  // Use a safe filename for disk cache to avoid exceeding 255-byte limit
  std::string cache_name = safe_filename(module_name);

  // Build the source first so the disk cache can be validated against it: a
  // JIT kernel whose source changed in place (same module_name, no version
  // bump) must invalidate the cached binary, otherwise a stale binary with a
  // mismatched argument ABI is loaded and launched.
  auto [precompiled, source_code, kernel_names] = builder();

  const std::string* expected_source = precompiled ? nullptr : &source_code;
  bool cache_hit = read_cached_hsaco(
      hsaco_cache_dir(), cache_name, hsaco, hsaco_kernels, expected_source);

  // Source-only cache keys miss symbol-list growth (e.g. work_per_thread
  // expanded 1/4/8 → 1/4/8/16). A hit with incomplete .txt then throws
  // "There is no kernel named …_strided<…, 16>" at launch. Require every
  // requested name to be present; otherwise recompile.
  if (cache_hit && !precompiled) {
    std::unordered_set<std::string> have;
    have.reserve(hsaco_kernels.size());
    for (const auto& p : hsaco_kernels) {
      have.insert(p.first);
    }
    for (const auto& name : kernel_names) {
      if (!have.count(name)) {
        cache_hit = false;
        hsaco.clear();
        hsaco_kernels.clear();
        break;
      }
    }
  }

  if (!cache_hit) {
    // Get the HSACO (AMD GPU binary)
    if (precompiled) {
      hsaco = std::move(source_code);
      for (auto& name : kernel_names) {
        hsaco_kernels.emplace_back(name, name);
      }
    } else {
      compile(
          device, module_name, source_code, kernel_names, hsaco, hsaco_kernels);
    }

    // If requested save them in the file cache for the next launch
    if (use_disk_cache) {
      write_cached_hsaco(
          hsaco_cache_dir(), cache_name, hsaco, hsaco_kernels, source_code);
    }
  }

  // Load the module
  load_module(module_name, hsaco, hsaco_kernels, module_, kernels_);
}

JitModule::~JitModule() {
  if (module_) {
    (void)hipModuleUnload(module_);
  }
}

hipFunction_t JitModule::get_kernel(
    const std::string& kernel_name,
    std::function<void(hipFunction_t)> configure_kernel) {
  auto it = kernels_.find(kernel_name);
  if (it == kernels_.end()) {
    throw std::runtime_error(
        std::string("There is no kernel named ") + kernel_name + ".");
  }

  // [mlxcel #2183] Serialize the configured-flag check and set, as the CUDA
  // overlay does (#1566). kernels_.find above needs no lock: the map is filled
  // once in the constructor, under the write lock in get_jit_module, and is
  // never restructured afterwards. The lock is held across configure_kernel;
  // no ROCm caller passes one today, and one that does must not re-enter
  // get_kernel.
  std::lock_guard<std::mutex> lock(kernels_mtx_);

  // If it is the first time we run this kernel then configure it. Do it only
  // once!
  if (!it->second.second) {
    if (configure_kernel) {
      configure_kernel(it->second.first);
    }
    it->second.second = true;
  }

  return it->second.first;
}

JitModule& get_jit_module(
    const mlx::core::Device& mlx_device,
    const std::string& name,
    const KernelBuilder& builder,
    bool cache) {
  // [mlxcel #2183] Lock the process-global cache as upstream CUDA does at the
  // pin. Server workers (scheduler, embedding, rerank, audio) launch on their
  // own threads, and the JitModule constructor below compiles through hiprtc
  // for tens to hundreds of milliseconds, so an unlocked find/try_emplace let
  // two threads compile and insert the same key, or rehash the table under a
  // concurrent find. The storage is leaked on purpose, as upstream's is: user
  // code may still run JIT code after the main thread tears down. It also
  // means no hipModuleUnload runs during static teardown, where on a faulted
  // device every HIP call fails (LOCAL_FIXES item 7).
  static auto* modules = new std::unordered_map<std::string, JitModule>;
  static auto* mtx = new std::shared_mutex;

  // Key by device too: a module compiled/loaded into one device's context is
  // not valid on another. Sharing by name across devices would hand a device-1
  // launch a hipFunction_t from device 0's context and wedge the queue.
  auto key = std::to_string(mlx_device.index) + ":" + name;

  {
    std::shared_lock rlock(*mtx);
    if (auto it = modules->find(key); it != modules->end()) {
      return it->second;
    }
  }

  // A compile or load failure throws out of the constructor before anything
  // is inserted, and unwinding releases the lock, so the next caller retries.
  std::unique_lock wlock(*mtx);
  auto it = modules->find(key);
  if (it == modules->end()) {
    it = modules->try_emplace(key, device(mlx_device), name, builder, cache)
             .first;
  }
  return it->second;
}

} // namespace mlx::core::rocm
