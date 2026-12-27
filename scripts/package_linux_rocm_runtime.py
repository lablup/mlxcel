#!/usr/bin/env python3
# Copyright 2026 Lablup Inc.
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
"""Build the Linux ROCm runtime bundle for mlxcel (issue #3594).

A Linux ``--features rocm`` build finds ROCm through its DT_RUNPATH
``$ORIGIN/../lib:<ROCM_PATH>/lib``, after ``LD_LIBRARY_PATH`` (see
docs/installation.md). This script copies what a ROCm runtime directory needs
out of a ROCm SDK, so mlxcel runs on a machine without ``/opt/rocm``: either
with the binaries in the bundle's ``bin/`` (``--add-binary``), or with
``LD_LIBRARY_PATH`` pointing at the bundle's ``lib/``.

The bundle keeps the SDK's layout, because every ROCm library finds its own
dependencies through a ``$ORIGIN`` rpath and its data relative to its file::

    mlxcel-rocm-runtime-<version>-linux-x86_64/
      lib/                  the shared objects below (the runtime directory)
      lib/llvm/lib/         libLLVM and libclang-cpp, which comgr links
      lib/llvm/amdgcn/bitcode/
                            device libraries the hiprtc JIT links against
      lib/rocm_sysdeps/lib/ ROCm's private copies of libdrm, libelf, zlib...
      lib/rocblas/library/  rocBLAS kernels for the requested --arch targets
      lib/hipblaslt/library/
      .kpack/               rocBLAS, hipBLASLt and rocFFT device code, opened
                            as <lib>/../.kpack/<family>_<arch>.kpack
      include/hip/          headers the hiprtc JIT compiles against
      licenses/<component>/
      bin/                  mlxcel and mlxcel-server, with --add-binary

Symbolic links (``libamdhip64.so.7 -> libamdhip64.so.7.16...``) are kept as
links. A pattern below that matches nothing in the SDK is an error, so a
renamed library in a later ROCm release fails here and not on a user's
machine. So is an ``--arch`` without kernel data.

Usage::

    python3 scripts/package_linux_rocm_runtime.py --rocm-path /opt/rocm \\
        --arch gfx1151 --out dist
    python3 scripts/package_linux_rocm_runtime.py --arch gfx1151 \\
        --stage-dir dist/mlxcel --add-binary target/release/mlxcel ...

Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path

# The shared-object closure of `mlxcel generate` and `mlxcel-server`, as
# patterns under lib/. Measured with LD_DEBUG=files on ROCm 10.1.0 (gfx1151,
# 2026-11-30), cold kernel cache included: the five libraries mlxcel links
# (libamdhip64, librocblas, libhiprtc, libhipblaslt, libhipfft), what they
# load in turn, the two loaded by name at run time (libhsa-amd-aqlprofile64
# by the HSA runtime, libhiprtc-builtins by hiprtc), and the unversioned
# libamdhip64.so that IREE's HIP HAL driver dlopens. Each pattern takes the
# soname, the file it links to and the development link.
RUNTIME_LIBRARIES = (
    "libamdhip64.so*",
    "libhsa-runtime64.so*",
    "libhsa-amd-aqlprofile64.so*",
    "libamd_comgr.so*",
    "libhiprtc.so*",
    "libhiprtc-builtins.so*",
    "librocblas.so*",
    "libhipblaslt.so*",
    "librocroller.so*",
    "liborigami.so*",
    "libhipfft.so*",
    "librocfft.so*",
    "librocm_kpack.so*",
    "librocprofiler-register.so*",
    "libroctx64.so*",
    "llvm/lib/libLLVM.so*",
    "llvm/lib/libclang-cpp.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_drm.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_drm_amdgpu.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_elf.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_numa.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_z.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_zstd.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_liblzma.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_bz2.so*",
)

# RCCL links AMD SMI, which in turn needs the SDK-private netlink libraries.
RCCL_LIBRARIES = (
    "librccl.so*",
    "libamd_smi.so*",
    "librocm-core.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_nl_3.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_nl_genl_3.so*",
    "rocm_sysdeps/lib/librocm_sysdeps_mnl.so*",
)

# Directories copied whole: the amdgcn device libraries comgr links into
# every JIT-compiled kernel, and the headers hiprtc compiles against
# (hip/hip_runtime.h, hip/hip_fp16.h and hip/hip_bfloat16.h and what they
# include).
WHOLE_DIRS = (
    "lib/llvm/amdgcn/bitcode",
    "include/hip",
)

# Kernel-data directories under lib/ that rocBLAS and hipBLASLt open beside
# their shared objects.
KERNEL_LIBRARIES = ("rocblas/library", "hipblaslt/library")

# Device-code archives under .kpack/, one per library family and architecture.
KPACK_FAMILIES = ("blas_lib", "fft_lib")

# share/doc/<component> directories whose license files ship with the bundle.
# rocm_kpack and the sysdeps have no license file in the SDK.
LICENSE_COMPONENTS = (
    "amd_comgr",
    "hip",
    "hipblaslt",
    "hipfft",
    "hsa-amd-aqlprofile",
    "origami",
    "rocblas",
    "rocfft",
    "rocm-core",
    "rocprofiler-register",
    "rocprofiler-sdk-roctx",
    "rocr",
    "rocroller",
)

GFX_TOKEN = re.compile(r"gfx[0-9a-z]+", re.IGNORECASE)
ARCH_PATTERN = re.compile(r"^gfx[0-9a-f]+$")
# A version becomes part of the archive name and of every entry's top folder,
# so it may not hold a path separator or anything else a file name cannot.
VERSION_PATTERN = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]*")


class PackagingError(Exception):
    """The SDK lacks a file the bundle needs, or the arguments are invalid."""


class Plan:
    """Entries to copy: (source, path relative to the bundle root, link).

    ``link`` is the target of a symbolic link to recreate (relative, as in
    the SDK), or None for a regular file copied from ``source``.
    """

    def __init__(self) -> None:
        self.entries: list[tuple[Path, str, str | None]] = []

    def add(self, source: Path, dest: str, link: str | None = None) -> None:
        self.entries.append((source, dest, link))

    def dests(self) -> set[str]:
        return {dest for _, dest, _ in self.entries}

    def total_bytes(self) -> int:
        return sum(src.stat().st_size for src, _, link in self.entries if link is None)


def sdk_root(rocm_path: Path) -> Path:
    """The real SDK root: the parent of ``lib/`` with every link resolved.

    ``/opt/rocm`` on a TheRock install is a directory of symlinks into
    ``/opt/rocm/core-<version>``, and ``.kpack/`` exists only there.
    """
    lib = rocm_path / "lib"
    if not lib.is_dir():
        raise PackagingError(f"{rocm_path} is not a ROCm SDK root (no lib/).")
    return Path(os.path.realpath(lib)).parent


def rocm_version(root: Path) -> str:
    """The SDK version from ``.info/version``."""
    marker = root / ".info" / "version"
    if not marker.is_file():
        raise PackagingError(
            f"{marker} does not exist; pass --rocm-version to name the bundle."
        )
    version = marker.read_text(encoding="utf-8").strip()
    if not VERSION_PATTERN.fullmatch(version):
        raise PackagingError(f"{marker} holds an unexpected version {version!r}.")
    return version


def checked_version(version: str) -> str:
    """``--rocm-version``, held to the same rule as ``.info/version``."""
    if not VERSION_PATTERN.fullmatch(version):
        raise PackagingError(
            f"--rocm-version {version!r} must be letters, digits and . + _ - only."
        )
    return version


def add_path(plan: Plan, root: Path, path: Path) -> None:
    """Add ``path`` (below ``root``) as a file, or as a link plus its target.

    A link must stay inside the directory it lives in, the way the SDK's
    soname links do; anything else would point outside the bundle.
    """
    rel = path.relative_to(root).as_posix()
    if path.is_symlink():
        target = os.readlink(path)
        if "/" in target:
            raise PackagingError(f"{path} links outside its directory ({target}).")
        if not (path.parent / target).exists():
            raise PackagingError(f"{path} is a dangling link to {target}.")
        plan.add(path, rel, target)
        if not (path.parent / target).is_symlink():
            plan.add(path.parent / target, str(Path(rel).parent / target))
        else:
            add_path(plan, root, path.parent / target)
    elif path.is_file():
        plan.add(path, rel)


def keep_for_arches(name: str, arches: set[str]) -> bool:
    """Whether a kernel-library entry belongs in the bundle.

    Entries that name no GPU architecture are arch-independent and kept; the
    rest are kept when they name one of ``arches``.
    """
    tokens = {t.lower() for t in GFX_TOKEN.findall(name)}
    return not tokens or bool(tokens & arches)


def plan_kernel_library(plan: Plan, root: Path, rel: str, arches: set[str]) -> None:
    lib_root = root / "lib" / rel
    if not lib_root.is_dir():
        raise PackagingError(f"{lib_root} does not exist.")
    for entry in sorted(lib_root.iterdir()):
        if not keep_for_arches(entry.name, arches):
            continue
        if entry.is_dir():
            for path in sorted(p for p in entry.rglob("*") if p.is_file()):
                plan.add(path, path.relative_to(root).as_posix())
        elif entry.is_file():
            plan.add(entry, entry.relative_to(root).as_posix())


def library_arches(lib_root: Path) -> set[str]:
    """The GPU architectures any entry below a kernel-library dir names."""
    found: set[str] = set()
    for path in lib_root.rglob("*"):
        found |= {t.lower() for t in GFX_TOKEN.findall(path.name)}
    return found


def missing_arch_data(
    root: Path, arches: set[str], families: tuple[str, ...]
) -> dict[str, list[str]]:
    """For each of ``arches`` the SDK has no kernel data for, what is absent."""
    gaps: dict[str, list[str]] = {}
    present = {
        rel: library_arches(root / "lib" / rel)
        for rel in KERNEL_LIBRARIES
        if (root / "lib" / rel).is_dir()
    }
    for arch in sorted(arches):
        absent = [
            f".kpack/{family}_{arch}.kpack"
            for family in families
            if not (root / ".kpack" / f"{family}_{arch}.kpack").is_file()
        ]
        absent += [
            f"lib/{rel}/*{arch}*" for rel, found in present.items() if arch not in found
        ]
        if absent:
            gaps[arch] = absent
    return gaps


def build_plan(
    root: Path, arches: list[str], add_binaries: list[Path], *, with_rccl: bool = False
) -> Plan:
    """Every entry of the bundle, or PackagingError naming what is missing."""
    arch_set = {a.lower() for a in arches}
    bad = sorted(a for a in arch_set if not ARCH_PATTERN.match(a))
    if bad:
        raise PackagingError(f"not a GPU architecture: {', '.join(bad)}")
    if not arch_set:
        raise PackagingError("pass at least one --arch, e.g. --arch gfx1151")

    libraries = RUNTIME_LIBRARIES
    components = LICENSE_COMPONENTS
    families = KPACK_FAMILIES
    if with_rccl:
        families += ("rccl_lib",)
        libraries += RCCL_LIBRARIES
        components += ("rccl", "amd-smi-lib")

    # A bundle without kernel data for a target would load on that GPU and
    # fail at the first GEMM, so every uncovered target stops the build.
    gaps = missing_arch_data(root, arch_set, families)
    if gaps:
        lines = "\n  ".join(
            f"{arch}: {', '.join(absent)}" for arch, absent in gaps.items()
        )
        raise PackagingError(
            f"{root} has no kernel data for {', '.join(gaps)}:\n  {lines}\n"
            "Package from an SDK that covers every --arch or drop the --arch."
        )

    plan = Plan()
    missing: list[str] = []

    # IREE's HIP driver dlopens both unversioned names by default.
    if with_rccl:
        for name in ("libamdhip64.so", "librccl.so"):
            path = root / "lib" / name
            if not path.is_file():
                missing.append(str(path))

    for pattern in libraries:
        matches = sorted((root / "lib").glob(pattern))
        if not matches:
            missing.append(str(root / "lib" / pattern))
        for path in matches:
            add_path(plan, root, path)

    for rel in WHOLE_DIRS:
        tree = root / rel
        if not tree.is_dir():
            missing.append(str(tree))
            continue
        for path in sorted(tree.rglob("*")):
            add_path(plan, root, path)

    jit_header = root / "include" / "hip" / "hip_runtime.h"
    if (root / "include" / "hip").is_dir() and not jit_header.is_file():
        missing.append(str(jit_header))

    for family in families:
        for arch in sorted(arch_set):
            plan.add(
                root / ".kpack" / f"{family}_{arch}.kpack",
                f".kpack/{family}_{arch}.kpack",
            )

    for component in components:
        doc = root / "share" / "doc" / component
        licenses = (
            sorted(p for p in doc.iterdir() if p.name.upper().startswith("LICENSE"))
            if doc.is_dir()
            else []
        )
        if not licenses:
            missing.append(str(doc / "LICENSE*"))
        for path in licenses:
            plan.add(path, f"licenses/{component}/{path.name}")

    if missing:
        raise PackagingError(
            "the ROCm SDK lacks files the bundle needs:\n  " + "\n  ".join(missing)
        )

    for rel in KERNEL_LIBRARIES:
        plan_kernel_library(plan, root, rel, arch_set)

    for binary in add_binaries:
        if not binary.is_file():
            raise PackagingError(f"--add-binary {binary} does not exist.")
        plan.add(binary, f"bin/{binary.name}")

    # A soname link and the pattern that also matched its target add the
    # target twice; keep the first. Two different sources for one path is a
    # real clash (two --add-binary files with one name).
    unique: dict[str, tuple[Path, str, str | None]] = {}
    for entry in plan.entries:
        seen = unique.get(entry[1])
        if seen is not None and (seen[0], seen[2]) != (entry[0], entry[2]):
            raise PackagingError(f"two files map to {entry[1]}")
        unique.setdefault(entry[1], entry)
    plan.entries = list(unique.values())
    return plan


def stage(plan: Plan, dest: Path) -> None:
    if dest.exists() and not dest.is_dir():
        raise PackagingError(f"{dest} is not a directory.")
    if dest.exists() and any(dest.iterdir()):
        raise PackagingError(f"{dest} is not empty.")
    for source, rel, link in plan.entries:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if link is not None:
            os.symlink(link, target)
        else:
            shutil.copy2(source, target)


def write_tar(plan: Plan, tar_path: Path, top: str) -> None:
    if tar_path.exists():
        raise PackagingError(f"{tar_path} already exists.")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(tar_path.name + ".partial")
    try:
        with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
            for source, rel, link in plan.entries:
                name = f"{top}/{rel}"
                if link is not None:
                    info = tarfile.TarInfo(name)
                    info.type = tarfile.SYMTYPE
                    info.linkname = link
                    info.mode = 0o777
                    tf.addfile(info)
                else:
                    tf.add(source, name, recursive=False)
        os.replace(tmp, tar_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def archive_top(version: str) -> str:
    return f"mlxcel-rocm-runtime-{version}-linux-x86_64"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the mlxcel Linux ROCm runtime bundle from a ROCm SDK."
    )
    parser.add_argument(
        "--rocm-path",
        default=os.environ.get("ROCM_PATH") or "/opt/rocm",
        help="ROCm SDK root (default: ROCM_PATH, else /opt/rocm)",
    )
    parser.add_argument(
        "--arch",
        action="append",
        default=[],
        help="GPU architecture to keep kernels for, e.g. gfx1151 (repeatable)",
    )
    parser.add_argument(
        "--with-rccl", action="store_true",
        help="include RCCL and its device kernels for the IREE HIP backend",
    )
    out = parser.add_mutually_exclusive_group()
    out.add_argument(
        "--out",
        default=".",
        help="directory to write mlxcel-rocm-runtime-<version>-linux-x86_64.tar.gz "
        "into (default: the current directory)",
    )
    out.add_argument(
        "--stage-dir",
        help="copy the bundle tree into this empty directory instead of archiving it",
    )
    parser.add_argument(
        "--add-binary",
        action="append",
        default=[],
        help="file to copy into bin/, e.g. mlxcel and mlxcel-server for a "
        "complete application folder (repeatable)",
    )
    parser.add_argument(
        "--rocm-version", help="version for the bundle name (default: .info/version)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        root = sdk_root(Path(args.rocm_path))
        version = (
            checked_version(args.rocm_version)
            if args.rocm_version
            else rocm_version(root)
        )
        plan = build_plan(
            root, args.arch, [Path(p) for p in args.add_binary], with_rccl=args.with_rccl
        )
        top = archive_top(version)
        if args.stage_dir:
            dest = Path(args.stage_dir)
            stage(plan, dest)
        else:
            dest = Path(args.out) / f"{top}.tar.gz"
            write_tar(plan, dest, top)
    except PackagingError as e:
        print(f"package_linux_rocm_runtime: {e}", file=sys.stderr)
        return 1
    mib = plan.total_bytes() / (1 << 20)
    print(f"{dest}: {len(plan.entries)} entries, {mib:.1f} MiB uncompressed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
