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
"""Assemble a CUDA toolkit and cuDNN for a Windows build from NVIDIA's redist archives.

The Windows CUDA build (docs/installation.md, "Windows with NVIDIA CUDA") needs
``bin\\nvcc.exe``, ``include\\``, ``lib\\<arch>\\`` and ``bin\\<arch>\\`` in one
directory. NVIDIA ships Windows on Arm only as redistributable archives, and a
hosted runner has no toolkit at all, so the release workflow builds that
directory from the archives listed here: the components the docs name, plus
the cuDNN archive for CUDA 13.

Each archive comes from the version's ``redistrib_<version>.json`` manifest.
The manifests are pinned by SHA-256 below, and each archive is checked against
the digest its manifest lists before it is extracted, so a changed download
fails the build instead of reaching the compiler. Every archive keeps its files
under one top-level directory; that directory is stripped and the trees are
merged into ``--dest``. The archives all carry a file named ``LICENSE``, so
each one is also kept as ``licenses\\<component>.txt``.

Usage
-----
    python scripts/ci/fetch_windows_cuda_redist.py --platform windows-x86_64 --dest C:\\cuda-ci
    python scripts/ci/fetch_windows_cuda_redist.py --platform windows-arm64 --dest C:\\cuda-ci
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

CUDA_BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
CUDNN_BASE = "https://developer.download.nvidia.com/compute/cudnn/redist/"

# The validated configuration (docs/installation.md): CUDA 13.4.3, cuDNN 9.27.
# Bump the version and its manifest digest together.
CUDA_VERSION = "13.4.3"
CUDA_MANIFEST_SHA256 = "1420d5c676cad98a5ff423d529f116fee92f6b99559a3afdad41e782d6a11dba"
CUDNN_VERSION = "9.27.0"
CUDNN_MANIFEST_SHA256 = "d3f870db59da3fd12581aeca5fda381afa50ce1d4d9cccc8dcd79d7a628c22a2"
CUDNN_VARIANT = "cuda13"

COMPONENTS = (
    "cuda_cudart",
    "cuda_nvcc",
    "cuda_crt",
    "cuda_nvrtc",
    "cccl",
    "libcublas",
    "libcufft",
    "libcusolver",
    "libcusparse",
    "libnvjitlink",
    "libnvvm",
)

PLATFORMS = ("windows-x86_64", "windows-arm64")


class FetchError(Exception):
    """A manifest, download or archive that does not match what is pinned."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_manifest(data: bytes, expected_sha256: str, name: str) -> dict:
    actual = sha256_bytes(data)
    if actual != expected_sha256:
        raise FetchError(f"{name}: SHA-256 {actual}, expected {expected_sha256}")
    return json.loads(data)


def platform_entry(entry: dict, platform: str, variant: str | None) -> dict:
    """The archive record of one manifest entry for `platform`.

    CUDA entries map the platform to the record directly. A cuDNN entry does
    that on some platforms and nests one record per CUDA variant on others
    (``windows-x86_64`` has ``cuda12`` and ``cuda13``; ``windows-arm64`` has
    one record built for CUDA 13).
    """
    record = entry.get(platform)
    if record is None:
        raise FetchError(f"no {platform} archive")
    if "relative_path" not in record:
        if variant is None or variant not in record:
            raise FetchError(f"no {variant} variant for {platform}")
        record = record[variant]
    return record


def select_archives(cuda: dict, cudnn: dict, platform: str) -> list[tuple[str, str, str]]:
    """(component, URL, SHA-256) for every archive the build needs."""
    archives = []
    for component in COMPONENTS:
        if component not in cuda:
            raise FetchError(f"{component} is missing from the CUDA {CUDA_VERSION} manifest")
        try:
            record = platform_entry(cuda[component], platform, None)
        except FetchError as err:
            raise FetchError(f"{component}: {err}") from None
        archives.append((component, CUDA_BASE + record["relative_path"], record["sha256"]))
    try:
        record = platform_entry(cudnn["cudnn"], platform, CUDNN_VARIANT)
    except (FetchError, KeyError) as err:
        raise FetchError(f"cudnn: {err}") from None
    archives.append(("cudnn", CUDNN_BASE + record["relative_path"], record["sha256"]))
    return archives


def member_target(name: str) -> PurePosixPath | None:
    """The path of an archive member below its top-level directory.

    None for the top-level directory itself; FetchError for a member outside
    one top-level directory or one that climbs out of it.
    """
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if not parts or parts[0] in ("/", "..") or ":" in parts[0]:
        raise FetchError(f"archive member {name!r} is not under a top-level directory")
    rest = parts[1:]
    if any(part in ("..", "") or ":" in part for part in rest):
        raise FetchError(f"archive member {name!r} leaves its directory")
    return PurePosixPath(*rest) if rest else None


def extract(archive: Path, dest: Path, component: str) -> None:
    licenses = dest / "licenses"
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            target = member_target(info.filename)
            if target is None or info.is_dir():
                continue
            out = dest.joinpath(*target.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if target.parts == ("LICENSE",):
                licenses.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(out, licenses / f"{component}.txt")


def download(url: str, path: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, path.open("wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)


def fetch(platform: str, dest: Path) -> None:
    with urllib.request.urlopen(f"{CUDA_BASE}redistrib_{CUDA_VERSION}.json", timeout=60) as r:
        cuda = parse_manifest(r.read(), CUDA_MANIFEST_SHA256, f"redistrib_{CUDA_VERSION}.json")
    with urllib.request.urlopen(f"{CUDNN_BASE}redistrib_{CUDNN_VERSION}.json", timeout=60) as r:
        cudnn = parse_manifest(r.read(), CUDNN_MANIFEST_SHA256, f"redistrib_{CUDNN_VERSION}.json")
    archives = select_archives(cuda, cudnn, platform)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for component, url, expected in archives:
            path = Path(tmp) / url.rsplit("/", 1)[1]
            print(f"{component}: {url}", flush=True)
            download(url, path)
            actual = sha256_file(path)
            if actual != expected:
                raise FetchError(f"{path.name}: SHA-256 {actual}, manifest lists {expected}")
            extract(path, dest, component)
            path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--platform", required=True, choices=PLATFORMS)
    parser.add_argument("--dest", required=True, type=Path, help="directory to assemble the toolkit in")
    args = parser.parse_args(argv)
    try:
        fetch(args.platform, args.dest)
    except FetchError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"CUDA {CUDA_VERSION} and cuDNN {CUDNN_VERSION} for {args.platform} in {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
