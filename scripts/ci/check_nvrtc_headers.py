#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Keep the CUDA kernels compiled at run time within redistributable headers.

The CUDA backend compiles kernels with NVRTC on the user's machine, and NVRTC
reads CUDA toolkit headers while it does. A release, a Windows runtime bundle
or a container image can only carry the toolkit headers the CUDA EULA names as
redistributable (Attachment A; ``nvrtc_header_allowlist.txt`` is that list). A
kernel source that reaches any other toolkit header works where the whole
toolkit is installed and fails for everyone who has only what mlxcel shipped
(issue #3538).

Two layers:

1. Static, needs only Python. Every ``#include`` written in a JIT source (the
   device headers, the preludes of ``compiled.cpp`` and ``custom_kernel.cpp``,
   and string literals with includes in the kernel sources and the CUDA
   backend) must name an embedded header, a bundled CCCL or CUTLASS/CuTe
   header, or an allow-listed toolkit header. On a pull request this sees the
   files of this repository; with a build tree it also sees upstream MLX's.
2. NVRTC, needs libnvrtc, a CUDA toolkit and a CUDA build tree (no GPU). It
   compiles every JIT root, with the flags and embedded headers of
   ``jit_module.cpp``, against a directory holding only the allow-listed
   headers. Only this layer sees headers reached through another header, such
   as those the bundled CUTLASS includes. Without ``--require-nvrtc`` a missing
   prerequisite skips it with a notice; the release workflow passes the flag.

Exit status: 0 clean, 1 a violation, 2 a prerequisite or usage error.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CUDA_OVERLAY = "src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda"
DEVICE_PREFIX = "mlx/backend/cuda/device/"
KERNEL_SOURCE_DIRS = ("src/lib/mlxcel-core/cpp", "src/lib/mlxcelverse/kernels")
KERNEL_SOURCE_SUFFIXES = (".cpp", ".cc", ".h", ".hpp", ".cu", ".cuh")
# Include prefixes served by headers mlxcel bundles next to the binary: CCCL
# (cuda/, nv/) and CUTLASS/CuTe (cute/, cutlass/).
BUNDLED_PREFIXES = ("cuda/", "nv/", "cute/", "cutlass/")
# An include of one of these belongs to Metal or ROCm source and is not judged.
FOREIGN_INCLUDE = re.compile(r"metal_|rocm|hip/")
# Architectures to compile for, in order; one this NVRTC rejects is skipped.
# The 9.0 target is required: it is the only one that compiles qmm_sm90.cuh.
ARCHS = ("sm_80", "sm_90a", "sm_120a")
REQUIRED_ARCH = "sm_90a"
# Device headers that compile only from a minimum compute capability.
MIN_ARCH = {"qmm_sm90.cuh": 90}
# Kernels to instantiate, as (device header, lowest and highest compute
# capability, name expression): an include line alone compiles no template, and
# the stand-ins for cuda_runtime.h and mma.h are only proven harmless by a
# kernel that goes through the bundled CUTLASS and still compiles. The names
# are spelled as quantized/qmm/qmm_sm90.cu and qmm_sm80.cu spell them for
# 4-bit bf16 weights with group size 64, and as indexing.cpp spells the scatter
# and slice-update kernels, which a plain text generation does not launch.
# qmm_sm90 runs on compute capability 9.x only, which no GB10 or Blackwell host
# exercises.
# fmt: off
INSTANTIATIONS = (
    ("qmm_sm90.cuh", 90, 99,
     "cutlass::device_kernel<mlx::core::cu::qmm_sm90_kernel_t<64, cutlass::bfloat16_t, "
     "cutlass::uint4b_t, cute::Shape<cute::Int<128>, cute::Int<64>, cute::Int<64>>>>"),
    ("qmm_sm80.cuh", 80, 999,
     "mlx::core::cu::qmm_sm80_kernel<64, cutlass::bfloat16_t, cutlass::uint4b_t, "
     "cutlass::bfloat16_t, cute::Shape<cute::Int<64>, cute::Int<64>, cute::Int<64>>>"),
    ("scatter.cuh", 0, 999, "mlx::core::cu::scatter<float, int32_t, mlx::core::cu::ScatterAssign, 1, 2, int32_t>"),
    ("scatter.cuh", 0, 999, "mlx::core::cu::masked_scatter<float, true, false, int64_t>"),
    ("scatter.cuh", 0, 999, "mlx::core::cu::masked_scatter_vec_contiguous<float, int32_t, 16>"),
    ("slice_update.cuh", 0, 999,
     "mlx::core::cu::slice_update_op<float, int32_t, mlx::core::cu::Add, true, false, false, 4>"),
)
# fmt: on

INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include(?:_next)?[ \t]*[<"]([^>"]+)[>"]', re.MULTILINE)
# A raw string literal, or an ordinary one that spells an include directive.
RAW_STRING_RE = re.compile(r'R"([^()\\\s"]{0,16})\((.*?)\)\1"', re.DOTALL)
PLAIN_STRING_RE = re.compile(r'"((?:[^"\\\n]|\\.)*#[ \t]*include(?:[^"\\\n]|\\.)*)"')
MISSING_HEADER_RE = re.compile(r'cannot open source file "([^"]+)"')


class CheckError(Exception):
    """A prerequisite is missing or a source no longer has the expected shape."""


@dataclass(frozen=True)
class JitSource:
    """One piece of text NVRTC compiles, with where it came from."""

    origin: str
    text: str
    min_arch: int = 0
    max_arch: int = 10**6
    name_expression: str | None = None


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise CheckError(f"cannot read {path}: {e}") from e


def load_allowlist(path: Path) -> list[str]:
    names = [n for n in (line.split("#", 1)[0].strip() for line in read_text(path).splitlines()) if n]
    if not names:
        raise CheckError(f"{path} lists no header")
    return names


def raw_string_constant(text: str, name: str, origin: str) -> str:
    m = re.search(rf'\b{name}\s*=\s*R"\((.*?)\)"', text, re.DOTALL)
    if not m:
        raise CheckError(f"{origin}: raw string constant `{name}` not found")
    return m.group(1)


def embedded_table(jit_module: str, origin: str) -> list[tuple[str, str]]:
    """(include name, device file stem) pairs jit_module.cpp hands to NVRTC."""

    def array_body(name: str) -> str:
        m = re.search(rf"{name}\[\]\s*=\s*\{{(.*?)\}};", jit_module, re.DOTALL)
        if not m:
            raise CheckError(f"{origin}: array `{name}` not found")
        return re.sub(r"//[^\n]*", "", m.group(1))

    names = []
    for prefixed, name in re.findall(r'(INCLUDE_PREFIX\s*)?"([^"]+)"', array_body("g_include_names")):
        names.append((DEVICE_PREFIX if prefixed else "") + name)
    stems = re.findall(r"jit_source_(\w+)", array_body("g_headers"))
    if len(names) != len(stems) or not names:
        raise CheckError(
            f"{origin}: g_include_names has {len(names)} entries and g_headers {len(stems)}; they must pair up"
        )
    return list(zip(names, stems))


def device_files(root: Path, mlx_src: Path | None) -> dict[str, str]:
    """Device headers by file name: the build tree's, overridden by the overlay."""
    files: dict[str, str] = {}
    upstream = [mlx_src / "mlx/backend/cuda/device"] if mlx_src is not None else []
    for d in [*upstream, root / CUDA_OVERLAY / "device"]:
        if not d.is_dir():
            raise CheckError(f"device header directory missing: {d}")
        for p in sorted(d.iterdir()):
            if p.suffix in (".cuh", ".h") and not p.name.startswith("."):
                files[p.name] = read_text(p)
    return files


def include_literals(base: Path, root: Path) -> list[JitSource]:
    """String literals under `base` that spell an include directive, as JIT sources."""
    found = []
    for path in sorted(base.rglob("*")) if base.is_dir() else []:
        if path.suffix not in KERNEL_SOURCE_SUFFIXES or not path.is_file() or path.name.startswith("."):
            continue
        text = read_text(path)
        raw = [(m.start(), m.group(2)) for m in RAW_STRING_RE.finditer(text)]
        plain = [
            (m.start(), m.group(1).replace("\\n", "\n").replace('\\"', '"')) for m in PLAIN_STRING_RE.finditer(text)
        ]
        for start, literal in raw + plain:
            if any(not FOREIGN_INCLUDE.search(i) for i in INCLUDE_RE.findall(literal)):
                origin = path.relative_to(root) if root in path.parents else path
                found.append(JitSource(f"{origin}:{text.count(chr(10), 0, start) + 1}", literal))
    return found


def include_lines(text: str) -> str:
    """The include directives of a literal, minus Metal and ROCm ones."""
    lines = [m.group(0).strip() for m in INCLUDE_RE.finditer(text) if not FOREIGN_INCLUDE.search(m.group(1))]
    return "\n".join(lines) + "\n"


@dataclass
class Sources:
    devices: dict[str, str]
    embedded: list[tuple[str, str]]  # (include name, device file name)
    fused_prelude: JitSource
    custom_prelude: JitSource
    kernel_headers: list[JitSource]  # header literals handed to cuda_kernel
    programs: list[JitSource]  # literals in the CUDA backend itself (call-site programs)
    complete: bool  # device headers and programs include the upstream ones


def collect(root: Path, mlx_src: Path | None) -> Sources:
    overlay = root / CUDA_OVERLAY
    devices = device_files(root, mlx_src)
    by_stem = {Path(name).stem: name for name in devices}
    embedded = []
    for include_name, stem in embedded_table(read_text(overlay / "jit_module.cpp"), "jit_module.cpp"):
        if stem in by_stem:
            embedded.append((include_name, by_stem[stem]))
        elif mlx_src is not None:
            raise CheckError(f"jit_module.cpp embeds jit_source_{stem}, but no device/{stem}.cuh or .h exists")
    compiled = f"{CUDA_OVERLAY}/compiled.cpp"
    custom = f"{CUDA_OVERLAY}/custom_kernel.cpp"
    return Sources(
        devices=devices,
        embedded=embedded,
        fused_prelude=JitSource(
            f"{compiled} (g_jit_includes)",
            raw_string_constant(read_text(root / compiled), "g_jit_includes", compiled),
        ),
        custom_prelude=JitSource(
            f"{custom} (default_header)",
            raw_string_constant(read_text(root / custom), "default_header", custom),
        ),
        kernel_headers=[lit for rel in KERNEL_SOURCE_DIRS for lit in include_literals(root / rel, root)],
        # The build tree's backend directory already holds the overlay's files.
        programs=include_literals(mlx_src / "mlx/backend/cuda" if mlx_src is not None else overlay, root),
        complete=mlx_src is not None,
    )


def static_violations(src: Sources, allow: set[str]) -> list[str]:
    embedded_names = {name for name, _ in src.embedded}
    texts = [JitSource(f"device/{name}", text) for name, text in sorted(src.devices.items())]
    texts += [src.fused_prelude, src.custom_prelude, *src.kernel_headers, *src.programs]
    out = []
    for item in texts:
        for name in INCLUDE_RE.findall(item.text):
            if name.startswith(DEVICE_PREFIX):
                if src.complete and name[len(DEVICE_PREFIX) :] not in src.devices:
                    out.append(f'{item.origin}: includes "{name}", which is not a device header')
                continue
            if name in embedded_names | allow or name.startswith(BUNDLED_PREFIXES) or FOREIGN_INCLUDE.search(name):
                continue
            out.append(
                f"{item.origin}: includes <{name}>, which is neither embedded, bundled "
                "(CCCL, CUTLASS/CuTe) nor an allow-listed CUDA toolkit header"
            )
    return out


def roots(src: Sources, extra: list[Path]) -> list[JitSource]:
    """Every program text the JIT can hand to NVRTC, reduced to its includes."""
    out = []
    embedded_files = {file for _, file in src.embedded}
    for include_name, file in src.embedded:
        out.append(JitSource(f"embedded {include_name}", f'#include "{include_name}"\n', MIN_ARCH.get(file, 0)))
    for name, text in sorted(src.devices.items()):
        if name not in embedded_files:  # gather.cuh and the like are compiled as programs
            out.append(JitSource(f"device/{name}", text, MIN_ARCH.get(name, 0)))
    for file, low, high, name in INSTANTIATIONS:
        if file in src.devices:
            text = f'#include "{DEVICE_PREFIX}{file}"\n' if file in embedded_files else src.devices[file]
            out.append(JitSource(f"device/{file} instantiating {name.split('<')[0]}", text, low, high, name))
    out += [src.fused_prelude, src.custom_prelude]
    for header in src.kernel_headers:
        out.append(JitSource(header.origin, src.custom_prelude.text + header.text))
    seen = set()
    for program in src.programs:  # format strings do not compile; their include lines do
        lines = include_lines(program.text)
        if lines not in seen:
            seen.add(lines)
            out.append(JitSource(program.origin, lines))
    for path in extra:
        out.append(JitSource(f"extra root {path}", read_text(path)))
    return out


class Nvrtc:
    def __init__(self, path: str):
        try:
            self.lib = ctypes.CDLL(path)
        except OSError as e:
            raise CheckError(f"cannot load NVRTC from {path}: {e}") from e
        self.path = path
        major, minor = ctypes.c_int(), ctypes.c_int()
        self.lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
        self.version = f"{major.value}.{minor.value}"

    def compile(
        self, source: str, headers: list[tuple[str, str]], options: list[str], name_expression: str | None = None
    ) -> tuple[int, str]:
        prog = ctypes.c_void_p()
        n = len(headers)
        texts = (ctypes.c_char_p * n)(*[text.encode() for _, text in headers])
        names = (ctypes.c_char_p * n)(*[name.encode() for name, _ in headers])
        rc = self.lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"jit_root.cu", n, texts, names)
        if rc != 0:
            raise CheckError(f"nvrtcCreateProgram failed with {rc}")
        try:
            if name_expression is not None:
                rc = self.lib.nvrtcAddNameExpression(prog, name_expression.encode())
                if rc != 0:
                    raise CheckError(f"nvrtcAddNameExpression failed with {rc}")
            opts = (ctypes.c_char_p * len(options))(*[o.encode() for o in options])
            rc = self.lib.nvrtcCompileProgram(prog, len(options), opts)
            size = ctypes.c_size_t()
            self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            self.lib.nvrtcGetProgramLog(prog, log)
            return rc, log.value.decode(errors="replace")
        finally:
            self.lib.nvrtcDestroyProgram(ctypes.byref(prog))


def find_nvrtc(explicit: str | None, cuda_include: Path | None) -> str | None:
    if explicit:
        return explicit
    homes = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    if cuda_include is not None:
        homes.append(str(cuda_include.parent))
    homes.append("/usr/local/cuda")
    for home in filter(None, homes):
        for sub, pattern in (("lib64", "libnvrtc.so*"), ("lib", "libnvrtc.so*"), ("bin", "nvrtc64_*.dll")):
            hits = sorted(p for p in Path(home, sub).glob(pattern) if "builtins" not in p.name)
            if hits:
                return str(hits[0])
    return ctypes.util.find_library("nvrtc")


def find_deps(target_dir: Path) -> Path | None:
    """The newest CUDA build tree's _deps directory under a cargo target directory."""
    need = ("mlx-src/mlx/backend/cuda/device", "cccl-src/include/cuda", "cutlass-src/include/cutlass")
    hits = [p for p in target_dir.glob("*/build/mlxcel-core-*/out/build/_deps") if all((p / n).is_dir() for n in need)]

    def built(p: Path) -> float:  # the library the build wrote last, not a directory's mtime
        lib = p.parent / "lib/libmlx.a"
        return (lib if lib.is_file() else p / need[0]).stat().st_mtime

    return max(hits, key=built, default=None)


def stage_allowlisted(cuda_include: Path, allow: list[str], stage: Path) -> list[str]:
    staged = []
    for name in allow:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise CheckError(f"allow-list entry `{name}` must be a path inside the toolkit include directory")
        source = cuda_include / name
        if source.is_file():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            staged.append(name)
    if not staged:
        raise CheckError(f"{cuda_include} holds none of the allow-listed headers; is it a toolkit include directory?")
    return staged


def nvrtc_violations(nvrtc, programs, headers, include_dirs, archs, verbose) -> tuple[list[str], list[str]]:
    """Compile each program for each architecture; (violations, architectures compiled)."""
    out, compiled_archs = [], []
    for arch in archs:
        options = ["--device-as-default-execution-space", f"--gpu-architecture={arch}"]
        options += [f"--include-path={d}" for d in include_dirs]
        rc, log = nvrtc.compile("__global__ void mlxcel_arch_probe() {}\n", [], options)
        if rc != 0:
            print(f"  {arch}: not supported by NVRTC {nvrtc.version}, skipped")
            continue
        compiled_archs.append(arch)
        cc = int(re.sub(r"\D", "", arch))
        for program in programs:
            if not program.min_arch <= cc <= program.max_arch:
                continue
            rc, log = nvrtc.compile(program.text, headers, options, program.name_expression)
            if verbose:
                print(f"  {arch} {'ok  ' if rc == 0 else 'FAIL'} {program.origin}")
            if rc == 0:
                continue
            missing = sorted(set(MISSING_HEADER_RE.findall(log)))
            if missing:
                for name in missing:
                    out.append(
                        f"{program.origin} ({arch}): reaches <{name}>, which is not an allow-listed CUDA toolkit header"
                    )
            else:
                first = next((line for line in log.splitlines() if "error" in line), log.strip()[:300])
                out.append(f"{program.origin} ({arch}): does not compile: {first}")
    if not compiled_archs:
        out.append(f"NVRTC {nvrtc.version} supports none of {', '.join(archs)}; nothing was compiled")
    if REQUIRED_ARCH in archs and REQUIRED_ARCH not in compiled_archs:
        out.append(f"NVRTC {nvrtc.version} cannot target {REQUIRED_ARCH}, so qmm_sm90.cuh was not checked")
    return out, compiled_archs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # fmt: off
    arg = ap.add_argument
    arg("--root", type=Path, default=REPO_ROOT, help="repository root (default: this checkout)")
    arg("--allowlist", type=Path, help="default: nvrtc_header_allowlist.txt next to this script")
    arg("--deps-dir", type=Path,
        help="a CUDA build tree's _deps (mlx-src, cccl-src, cutlass-src); default: the newest under the target directory")
    arg("--target-dir", type=Path,
        help="cargo target directory to search for a build tree (default: $CARGO_TARGET_DIR, then target/)")
    arg("--bundle-include", type=Path,
        help="a packaged include/ (cccl/, cute/, cutlass/) to use instead of the build tree's CCCL and CUTLASS")
    arg("--cuda-include", type=Path,
        help="CUDA toolkit include directory (default: $CUDA_HOME/include, then /usr/local/cuda/include)")
    arg("--nvrtc", help="path to libnvrtc (default: next to the toolkit)")
    arg("--require-nvrtc", action="store_true", help="fail instead of skipping when the NVRTC layer cannot run")
    arg("--static-only", action="store_true", help="run the static layer only")
    arg("--arch", action="append", help=f"compile for this architecture only, repeatable (default: {', '.join(ARCHS)})")
    arg("--extra-root", type=Path, action="append", default=[],
        help="an additional program for the NVRTC layer (used by the self-test)")
    arg("--verbose", action="store_true")
    # fmt: on
    args = ap.parse_args()

    try:
        root = args.root.resolve()
        allow = load_allowlist(args.allowlist or Path(__file__).with_name("nvrtc_header_allowlist.txt"))
        target_dir = args.target_dir or Path(os.environ.get("CARGO_TARGET_DIR") or root / "target")
        deps = None if args.static_only else (args.deps_dir or find_deps(target_dir))
        mlx_src = deps / "mlx-src" if deps is not None else None
        src = collect(root, mlx_src)
        violations = static_violations(src, set(allow))
        print(
            f"static: {len(src.devices)} device headers ({'overlay and build tree' if src.complete else 'overlay only'}), "
            f"2 preludes, {len(src.kernel_headers)} kernel header literals, {len(src.programs)} backend literals"
        )

        skipped = None
        cuda_include = args.cuda_include
        if cuda_include is None:
            candidates = [Path(h, "include") for h in (os.environ.get("CUDA_HOME"), "/usr/local/cuda") if h]
            cuda_include = next((c for c in candidates if c.is_dir()), None)
        nvrtc_path = None if args.static_only else find_nvrtc(args.nvrtc, cuda_include)
        if args.static_only:
            skipped = "--static-only"
        elif deps is None:
            skipped = f"no CUDA build tree under {target_dir} (pass --deps-dir)"
        elif cuda_include is None:
            skipped = "no CUDA toolkit include directory (pass --cuda-include)"
        elif nvrtc_path is None:
            skipped = "libnvrtc not found (pass --nvrtc)"

        if skipped is None:
            nvrtc = Nvrtc(nvrtc_path)
            with tempfile.TemporaryDirectory(prefix="nvrtc-headers-") as tmp:
                staged = stage_allowlisted(cuda_include, allow, Path(tmp))
                if args.bundle_include is not None:
                    include_dirs = [args.bundle_include, args.bundle_include / "cccl"]
                else:
                    include_dirs = [deps / "cccl-src/include", deps / "cutlass-src/include"]
                for d in include_dirs:
                    if not d.is_dir():
                        raise CheckError(f"include directory missing: {d}")
                include_dirs.append(Path(tmp))  # the toolkit goes last, as in jit_module.cpp
                headers = [(name, src.devices[file]) for name, file in src.embedded]
                programs = roots(src, args.extra_root)
                print(f"deps: {deps}")
                print(
                    f"nvrtc {nvrtc.version} ({nvrtc.path}): {len(programs)} roots, {len(headers)} embedded headers, "
                    f"{len(staged)} of {len(allow)} allow-listed headers staged from {cuda_include}"
                )
                found, archs = nvrtc_violations(
                    nvrtc, programs, headers, include_dirs, tuple(args.arch or ARCHS), args.verbose
                )
                violations += found
                print(f"nvrtc: compiled for {', '.join(archs) or 'no architecture'}")
        elif args.require_nvrtc:
            raise CheckError(f"the NVRTC layer cannot run: {skipped}")
        else:
            print(f"nvrtc: skipped, {skipped}")
    except CheckError as e:
        print(f"check_nvrtc_headers: {e}", file=sys.stderr)
        return 2

    if violations:
        for v in sorted(set(violations)):
            print(f"ERROR: {v}", file=sys.stderr)
        print(
            "\nA run-time kernel may include only embedded device headers, the bundled CCCL and CUTLASS/CuTe, and the\n"
            "toolkit headers in scripts/ci/nvrtc_header_allowlist.txt. Replace the use; extend the list only from the EULA.",
            file=sys.stderr,
        )
        return 1
    print("check_nvrtc_headers: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
