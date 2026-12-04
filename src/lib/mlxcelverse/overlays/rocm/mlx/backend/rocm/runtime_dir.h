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

// Choice of the one directory the Windows ROCm runtime is loaded from
// (lablup/mlxcel#2606). delayload.cpp loads every ROCm DLL from it and
// jit_module.cpp compiles against its include/ when present. The selection is
// a pure, header-only function so scripts/mlxcelverse/rocm_runtime_dir_test.sh
// can test it on any host without HIP or Windows.
//
// On Linux the dynamic loader picks the directory (LD_LIBRARY_PATH, then the
// binary's DT_RUNPATH `$ORIGIN/../lib:<ROCM_PATH>/lib`, lablup/mlxcel#3594);
// the pure functions at the end of this header check after the fact that it
// picked one directory for every ROCm library, and find the headers that
// belong to it.

#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace mlx::core::rocm {

enum class RuntimeDirSource {
  None,
  Env, // MLXCEL_ROCM_RUNTIME_DIR
  ExeDir, // the directory of the running executable
  Baked, // MLXCEL_ROCM_BIN_DIR, the SDK bin directory recorded at build time
  LoadedLibrary, // Linux: the directory the loader took libamdhip64 from
};

enum class RuntimeDirError {
  None,
  EnvNotAbsolute, // MLXCEL_ROCM_RUNTIME_DIR is a relative path
  EnvMissingRuntime, // MLXCEL_ROCM_RUNTIME_DIR lacks the HIP runtime DLL
  NotFound, // neither the executable's directory nor the SDK has it
};

struct RuntimeDirChoice {
  std::filesystem::path dir;
  RuntimeDirSource source = RuntimeDirSource::None;
  RuntimeDirError error = RuntimeDirError::None;
};

// Pick the ROCm runtime directory from, in order:
//   1. `env_dir` (MLXCEL_ROCM_RUNTIME_DIR; empty means unset). An explicit
//      choice: it must be absolute and hold the HIP runtime, otherwise the
//      result is an error rather than a fall back to another candidate, so a
//      mistyped override never silently runs a different ROCm.
//   2. `exe_dir`, when it holds the HIP runtime (a bundle extracted beside
//      mlxcel.exe).
//   3. `baked_dir`, when it holds the HIP runtime (a developer build).
// `has_hip_runtime(dir)` reports whether `dir` contains the HIP runtime DLL
// the binary delay-loads. Only one directory is ever returned, so DLLs from
// two ROCm installations are never mixed.
inline RuntimeDirChoice choose_rocm_runtime_dir(
    const std::filesystem::path& env_dir,
    const std::filesystem::path& exe_dir,
    const std::filesystem::path& baked_dir,
    const std::function<bool(const std::filesystem::path&)>& has_hip_runtime) {
  RuntimeDirChoice choice;
  if (!env_dir.empty()) {
    choice.dir = env_dir;
    choice.source = RuntimeDirSource::Env;
    if (!env_dir.is_absolute()) {
      choice.error = RuntimeDirError::EnvNotAbsolute;
    } else if (!has_hip_runtime(env_dir)) {
      choice.error = RuntimeDirError::EnvMissingRuntime;
    }
    return choice;
  }
  if (!exe_dir.empty() && has_hip_runtime(exe_dir)) {
    choice.dir = exe_dir;
    choice.source = RuntimeDirSource::ExeDir;
    return choice;
  }
  if (!baked_dir.empty() && has_hip_runtime(baked_dir)) {
    choice.dir = baked_dir;
    choice.source = RuntimeDirSource::Baked;
    return choice;
  }
  choice.error = RuntimeDirError::NotFound;
  return choice;
}

inline const char* runtime_dir_source_name(RuntimeDirSource source) {
  switch (source) {
    case RuntimeDirSource::Env:
      return "MLXCEL_ROCM_RUNTIME_DIR";
    case RuntimeDirSource::ExeDir:
      return "executable directory";
    case RuntimeDirSource::Baked:
      return "build-time ROCm SDK";
    case RuntimeDirSource::LoadedLibrary:
      return "directory libamdhip64 was loaded from";
    case RuntimeDirSource::None:
      break;
  }
  return "none";
}

// Case-insensitive ASCII prefix test (`prefix` must be lower case).
inline bool starts_with_ci(std::string_view name, std::string_view prefix) {
  if (name.size() < prefix.size()) {
    return false;
  }
  for (size_t i = 0; i < prefix.size(); ++i) {
    char c = name[i];
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
    if (c != prefix[i]) {
      return false;
    }
  }
  return true;
}

// The DLLs the HIP runtime and hipRTC open by plain name at run time, which
// delayload.cpp preloads by full path from the runtime directory. Each prefix
// must match at least one `<prefix>*.dll` there: without a copy in the chosen
// directory the plain-name LoadLibrary would resolve through the standard
// search, which reaches System32 (the display driver's older amd_comgr.dll,
// with which the SDK's HIP runtime finds no device) and PATH.
inline constexpr std::string_view kRuntimePreloadPrefixes[] = {
    "amd_comgr",
    "hiprtc-builtins",
};

// Whether `filename` is `<prefix>*.dll` (case-insensitive).
inline bool is_preload_dll(std::string_view filename, std::string_view prefix) {
  constexpr std::string_view ext = ".dll";
  return filename.size() >= prefix.size() + ext.size() &&
      starts_with_ci(filename, prefix) &&
      starts_with_ci(filename.substr(filename.size() - ext.size()), ext);
}

// The prefixes of kRuntimePreloadPrefixes with no matching DLL among
// `filenames` (the entries of the runtime directory). Empty when the
// directory can serve every plain-name load itself.
inline std::vector<std::string_view> missing_runtime_preloads(
    const std::vector<std::string>& filenames) {
  std::vector<std::string_view> missing;
  for (std::string_view prefix : kRuntimePreloadPrefixes) {
    bool found = false;
    for (const std::string& name : filenames) {
      if (is_preload_dll(name, prefix)) {
        found = true;
        break;
      }
    }
    if (!found) {
      missing.push_back(prefix);
    }
  }
  return missing;
}

// Whether `a` and `b` name the same include directory as far as a string can
// tell: slash and backslash are the same separator, a run of separators
// counts as one, trailing separators are ignored and ASCII letters compare
// case-insensitively (Windows paths: only Windows has a runtime bundle, so
// only Windows ever compares two non-empty candidates).
inline bool same_include_dir(std::string_view a, std::string_view b) {
  auto normalize = [](std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
      bool sep = c == '/' || c == '\\';
      if (sep) {
        if (out.empty() || out.back() != '/') {
          out.push_back('/');
        }
        continue;
      }
      if (c >= 'A' && c <= 'Z') {
        c = static_cast<char>(c - 'A' + 'a');
      }
      out.push_back(c);
    }
    if (out.size() > 1 && out.back() == '/') {
      out.pop_back();
    }
    return out;
  };
  return normalize(a) == normalize(b);
}

// The one stderr line rocm_include_dir() prints when the hiprtc headers it
// chose (`chosen`, from choose_rocm_include_dir() in jit_module.cpp with the
// same arguments) differ from headers a runtime bundle or HIP_PATH offered
// (lablup/mlxcel#2639):
//   - ROCM_HOME or ROCM_PATH overrode the headers of a runtime bundle
//     (`runtime_is_bundle`, a runtime directory from MLXCEL_ROCM_RUNTIME_DIR
//     or the executable's directory, whose include dir is
//     `runtime_include_dir`);
//   - a runtime bundle's headers won over HIP_PATH, which the HIP SDK
//     installer sets machine-wide.
// `runtime_source` names where the runtime directory came from
// (runtime_dir_source_name()). Returns "" when nothing was overridden or the
// two candidates are the same directory. Pure, like the choice itself.
inline std::string rocm_include_dir_notice(
    const char* rocm_home,
    const char* rocm_path,
    const char* hip_path,
    const std::string& runtime_include_dir,
    bool runtime_is_bundle,
    const char* runtime_source,
    const std::string& chosen) {
  if (chosen.empty() || !runtime_is_bundle || runtime_include_dir.empty()) {
    return "";
  }
  auto line = [](const std::string& dir,
                 const char* source,
                 const std::string& other,
                 const char* other_source) {
    return "[mlx-rocm] hiprtc headers: " + dir + " (" + source +
        "); ignoring " + other + " from " + other_source;
  };
  const char* env_var = nullptr;
  if (rocm_home && *rocm_home) {
    env_var = "ROCM_HOME";
  } else if (rocm_path && *rocm_path) {
    env_var = "ROCM_PATH";
  }
  if (env_var) {
    if (same_include_dir(chosen, runtime_include_dir)) {
      return "";
    }
    return line(chosen, env_var, runtime_include_dir, runtime_source);
  }
  if (hip_path && *hip_path && same_include_dir(chosen, runtime_include_dir)) {
    std::string hip_include = std::string(hip_path) + "/include";
    if (same_include_dir(hip_include, runtime_include_dir)) {
      return "";
    }
    return line(chosen, runtime_source, hip_include, "HIP_PATH");
  }
  return "";
}

// --- Linux: one ROCm runtime per process (lablup/mlxcel#3594) ---
//
// The libraries that must all come from one directory. Each one either is
// linked by mlxcel (DT_NEEDED) or is a dependency the HIP runtime and hiprtc
// load by name; with two ROCm installations on the search path (a runtime
// bundle in LD_LIBRARY_PATH and /opt/rocm, say) a missing file in one would
// silently be taken from the other, and ROCm components of two releases are
// not compatible with each other. This is the Linux form of the Windows rule
// that every DLL comes from the chosen runtime directory.
inline constexpr std::string_view kSingleRuntimeLibraries[] = {
    "libamdhip64",
    "librocblas",
    "libhipblaslt",
    "libhipfft",
    "libhiprtc",
    "libamd_comgr",
    "libhsa-runtime64",
    "librccl", // optional, loaded by the IREE HIP backend
};

// Whether `filename` is the shared object of `lib`: `<lib>.so` or
// `<lib>.so.<version>`. `libhiprtc-builtins.so.7` is not `libhiprtc`.
inline bool is_shared_object_of(
    std::string_view filename,
    std::string_view lib) {
  if (filename.size() < lib.size() + 3 ||
      filename.substr(0, lib.size()) != lib) {
    return false;
  }
  std::string_view rest = filename.substr(lib.size());
  return rest == ".so" || rest.substr(0, 4) == ".so.";
}

// The part of `path` after its last '/'.
inline std::string_view path_basename(std::string_view path) {
  size_t slash = path.find_last_of('/');
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

// The part of `path` before its last '/' ("/" for a file in the root, "" for
// a bare file name).
inline std::string path_dirname(std::string_view path) {
  size_t slash = path.find_last_of('/');
  if (slash == std::string_view::npos) {
    return "";
  }
  return std::string(slash == 0 ? path.substr(0, 1) : path.substr(0, slash));
}

struct LoadedRuntimeLibrary {
  std::string file; // the file name the loader opened, e.g. libamdhip64.so.7
  std::string dir; // the directory of its resolved path
};

// The objects among `loaded` (the paths of every object loaded in the
// process, from dl_iterate_phdr) that are one of kSingleRuntimeLibraries,
// each with the directory it really lives in: `resolve(path)` returns the
// path with every symlink resolved (realpath), or "" when that fails, in
// which case the path itself counts. Resolving makes /opt/rocm/lib and the
// /opt/rocm/core-10.1/lib it links to one directory.
inline std::vector<LoadedRuntimeLibrary> loaded_runtime_libraries(
    const std::vector<std::string>& loaded,
    const std::function<std::string(const std::string&)>& resolve) {
  std::vector<LoadedRuntimeLibrary> libs;
  for (const std::string& path : loaded) {
    std::string_view file = path_basename(path);
    for (std::string_view lib : kSingleRuntimeLibraries) {
      if (is_shared_object_of(file, lib)) {
        std::string real = resolve(path);
        libs.push_back(
            {std::string(file), path_dirname(real.empty() ? path : real)});
        break;
      }
    }
  }
  return libs;
}

// "" when every library in `libs` lives in one directory, which includes a
// process that has loaded only some of them (or none). Otherwise the error
// to print, naming each library and its directory.
inline std::string mixed_runtime_error(
    const std::vector<LoadedRuntimeLibrary>& libs) {
  std::vector<std::string> dirs;
  for (const LoadedRuntimeLibrary& lib : libs) {
    bool seen = false;
    for (const std::string& dir : dirs) {
      seen = seen || dir == lib.dir;
    }
    if (!seen) {
      dirs.push_back(lib.dir);
    }
  }
  if (dirs.size() <= 1) {
    return "";
  }
  std::string out = "ROCm libraries were loaded from " +
      std::to_string(dirs.size()) +
      " directories; refusing to mix two ROCm installations:";
  for (const LoadedRuntimeLibrary& lib : libs) {
    out += "\n  " + lib.file + ": " + lib.dir;
  }
  out +=
      "\nPoint LD_LIBRARY_PATH at one ROCm runtime (a runtime bundle's lib/ "
      "directory or the system ROCm's lib/), or unset it.";
  return out;
}

// The hiprtc include directory that belongs to the HIP runtime loaded from
// `hip_library` (the path the loader opened libamdhip64 under, from dladdr):
// `<its directory>/../include`, lexically, when `has_hip_runtime_h(include)`
// says it holds hip/hip_runtime.h. The bundle and the SDK both keep include/
// beside lib/. "" for a relative path or no headers.
inline std::string runtime_include_dir_for_library(
    const std::string& hip_library,
    const std::function<bool(const std::string&)>& has_hip_runtime_h) {
  if (hip_library.empty() || hip_library.front() != '/') {
    return "";
  }
  std::string lib_dir = path_dirname(hip_library);
  std::string root = path_dirname(lib_dir);
  if (lib_dir.empty() || lib_dir == "/" || root.empty()) {
    return "";
  }
  std::string include = (root == "/" ? "" : root) + "/include";
  return has_hip_runtime_h(include) ? include : "";
}

#if defined(_WIN32)
// The directory chosen for this process by delayload.cpp, or an empty path
// when no candidate qualified (the first ROCm DLL load then fails).
const std::filesystem::path& rocm_runtime_dir();

// Where rocm_runtime_dir() came from: RuntimeDirSource::None when no
// candidate qualified. jit_module.cpp lets a bundle's headers (Env or ExeDir)
// outrank HIP_PATH, but not the SDK the binary was built against (Baked).
RuntimeDirSource rocm_runtime_dir_source();
#elif defined(__linux__)
// The path the dynamic loader opened libamdhip64 under (dladdr on
// hipGetDeviceCount), or "" when it cannot tell. Defined in rocm.cpp.
std::string rocm_hip_library_path();

// Stop the process with mixed_runtime_error()'s message when the ROCm
// libraries loaded in it come from more than one directory. Runs once, from
// is_available() before the first HIP call. Defined in rocm.cpp.
void require_single_rocm_runtime();
#endif

} // namespace mlx::core::rocm
