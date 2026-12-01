"""Provisioning tests: no network, no real release, no real engine binary.

Every test swaps the transport for an ``httpx.MockTransport`` that serves a tiny
stand-in "binary" zip plus its published ``<sha256>  <name>`` sibling, so the
checksum, extraction, cache, and resolution-order logic all run for real without
touching GitHub. The cache root is redirected into a temporary directory so a
developer's real ``~/Library/Caches/mlxcel`` is never read or written.

There is no automated real-release test: ``test_e2e.py`` covers managed
mode against an engine you supply with MLXCEL_BIN, not provisioning. A download
from GitHub is therefore verified by hand (``python -m mlxcel install -v``)
rather than in CI, which is why the offline suite fixes every archive shape the
installer is expected to accept or refuse.
"""

from __future__ import annotations

import errno
import hashlib
import io
import logging
import multiprocessing
import os
import time
import zipfile
from pathlib import Path
from typing import Callable, List

import httpx
import pytest

import mlxcel
from mlxcel import _provision
from mlxcel.errors import MlxcelServerError


@pytest.fixture()
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every input ``resolve_for_managed_mode`` consults.

    PATH is emptied as well as the ``MLXCEL_*`` variables: the resolver checks
    PATH early, so on a developer machine that followed the docs and ran
    ``brew install lablup/tap/mlxcel`` a PATH hit would otherwise short-circuit
    the gates these tests are about and the suite would depend on the host.
    """
    root = tmp_path / "cache"
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setattr(_provision, "user_cache_dir", lambda *a, **k: str(root))
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.delenv("MLXCEL_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("MLXCEL_BIN", raising=False)
    monkeypatch.delenv("MLXCEL_RELEASE", raising=False)
    return root


def _fake_archive(nested: bool = False) -> bytes:
    """A minimal zip mirroring the shipped release layout.

    ``nested`` reproduces the Linux asset: ``<asset>/bin/mlxcel`` plus the
    ``<asset>/include/`` header tree the runtime JIT compiles against. The flat
    form reproduces the macOS asset, which puts the engine and its runtime
    files loose at the archive root.
    """
    body = "#!/bin/sh\nprintf 'stand-in mlxcel\\n'\n"
    member = "mlxcel-linux-x86_64-cuda13/bin/mlxcel" if nested else "mlxcel"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(member, body)
        if nested:
            zf.writestr("mlxcel-linux-x86_64-cuda13/bin/mlxcel-server", "#!/bin/sh\n")
            zf.writestr("mlxcel-linux-x86_64-cuda13/include/cccl/cuda/std/tuple", "// cccl\n")
            zf.writestr(
                "mlxcel-linux-x86_64-cuda13/include/cute/numeric/numeric_types.hpp",
                "// cute\n",
            )
        zf.writestr("NOTICE", "not the binary")
    return buffer.getvalue()


def _sha_body(payload: bytes, name: str) -> bytes:
    """The published checksum sibling: digest, two spaces, then the asset name."""
    return f"{hashlib.sha256(payload).hexdigest()}  {name}\n".encode()


class _Server:
    """A scripted stand-in for the release endpoint."""

    def __init__(self, payload: bytes, sha_body: bytes | None = None) -> None:
        self.payload = payload
        self.sha_body = sha_body
        self.requests: List[str] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            self.requests.append(url)
            if url.endswith(".sha256"):
                body = self.sha_body
                if body is None:
                    body = _sha_body(self.payload, Path(url).name[: -len(".sha256")])
                return httpx.Response(200, content=body)
            return httpx.Response(200, content=self.payload)

        return httpx.MockTransport(handler)


@pytest.fixture()
def server() -> _Server:
    return _Server(_fake_archive())


def _pin(monkeypatch: pytest.MonkeyPatch, version: str = "9.9.9") -> None:
    monkeypatch.setenv("MLXCEL_RELEASE", version)


def test_asset_mapping_covers_every_published_platform() -> None:
    assert _provision.asset_name("Darwin", "arm64") == "mlxcel-macos-aarch64.zip"
    assert _provision.asset_name("Linux", "x86_64") == "mlxcel-linux-x86_64-cuda13.zip"
    assert _provision.asset_name("Linux", "aarch64") == "mlxcel-linux-aarch64-cuda13.zip"
    # platform.machine() spellings on Linux arm64 hosts.
    assert _provision.asset_name("Linux", "arm64") == "mlxcel-linux-aarch64-cuda13.zip"


def test_unsupported_platform_names_the_alternatives() -> None:
    with pytest.raises(MlxcelServerError) as caught:
        _provision.asset_name("Windows", "AMD64")
    message = str(caught.value)
    assert "No prebuilt" in message
    assert "base_url" in message and "MLXCEL_BIN" in message


def test_download_verifies_extracts_and_caches(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)

    path = _provision.download_binary(transport=server.transport())

    binary = Path(path)
    assert binary == cache / "bin" / "9.9.9" / "bin" / "mlxcel"
    assert binary.is_file()
    assert os.access(binary, os.X_OK)
    assert "stand-in mlxcel" in binary.read_text()
    # Both the asset and its checksum sibling were fetched, in that order.
    assert len(server.requests) == 2
    assert server.requests[0].endswith(".sha256")
    assert server.requests[1].endswith(_provision.asset_name())


def test_download_requests_the_linux_asset_on_a_linux_host(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The macOS and Linux branches are both exercised on every host."""
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    server = _Server(_fake_archive(nested=True))

    path = _provision.download_binary(transport=server.transport())

    assert server.requests[1].endswith("mlxcel-linux-x86_64-cuda13.zip")
    assert "stand-in mlxcel" in Path(path).read_text()


def test_nested_archive_layout_still_extracts_the_binary(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped Linux archive is three parts deep; it must still extract."""
    _pin(monkeypatch)
    server = _Server(_fake_archive(nested=True))

    path = _provision.download_binary(transport=server.transport())

    assert Path(path).is_file()
    assert "stand-in mlxcel" in Path(path).read_text()


def test_a_deeply_nested_relative_member_still_extracts(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Depth is not the safety boundary, so a deep relative member is accepted."""
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("a/b/c/d/mlxcel", "#!/bin/sh\nprintf 'deep'\n")
    server = _Server(buffer.getvalue())

    path = Path(_provision.download_binary(transport=server.transport()))

    assert "deep" in path.read_text()


@pytest.mark.parametrize(
    "member",
    ["../mlxcel", "/tmp/mlxcel", "a/../../mlxcel", "./mlxcel-x/../mlxcel"],
)
def test_unsafe_member_paths_reject_the_whole_archive(
    cache: Path, member: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absolute or parent-escaping member disqualifies the archive entirely.

    The archive is refused rather than silently skipping the entry: a release
    asset that carries a traversal path is not a legitimate release, and
    extracting its remaining contents would be trusting a suspect artifact.
    """
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(member, "#!/bin/sh\nprintf 'unsafe'\n")
        zf.writestr("NOTICE", "innocent")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "unsafe entry" in str(caught.value)
    assert _provision.find_cached_binary() is None


def test_colocated_runtime_files_are_installed_with_the_engine(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The macOS asset ships mlx.metallib beside the engine; dropping it breaks it.

    MLX's Metal device loader searches the binary's own directory only, so a
    provisioned ``mlxcel`` without ``mlx.metallib`` traps with SIGTRAP and prints
    nothing. Everything shipped next to the engine must be installed next to it.
    """
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\nprintf 'engine'\n")
        zf.writestr("mlx.metallib", "metal kernels")
        zf.writestr("mlxcel-server", "#!/bin/sh\nprintf 'server'\n")
    server = _Server(buffer.getvalue())

    path = Path(_provision.download_binary(transport=server.transport()))

    bin_dir = path.parent
    assert path == bin_dir / "mlxcel"
    assert bin_dir.name == "bin"
    assert sorted(p.name for p in bin_dir.iterdir()) == [
        "mlx.metallib",
        "mlxcel",
        "mlxcel-server",
    ]
    assert (bin_dir / "mlx.metallib").read_text() == "metal kernels"


def test_linux_include_tree_lands_where_the_jit_looks_for_it(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Linux runtime JIT compiles kernels with <exe-dir>/../include.

    ``jit_module.cpp`` resolves ``root_dir = current_binary_dir()``, takes its
    parent, then adds ``include``; the release workflow describes the same shape
    as "<exe-dir>/../include/cccl, hence bin/ + include/cccl/". Dropping the
    archive's ``include/`` therefore breaks every quantized-model run on Linux
    with an NVRTC "cannot open source file" error, so the header tree is part of
    the install, not an optional extra.
    """
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    server = _Server(_fake_archive(nested=True))

    path = Path(_provision.download_binary(transport=server.transport()))

    version_dir = path.parent.parent
    assert path == cache / "bin" / "9.9.9" / "bin" / "mlxcel"
    # The engine sits in bin/ so that <exe-dir>/../include is the version dir.
    assert (version_dir / "bin" / "mlxcel").is_file()
    assert (version_dir / "include" / "cccl" / "cuda" / "std" / "tuple").is_file()
    assert (version_dir / "include" / "cute" / "numeric" / "numeric_types.hpp").is_file()


def test_failed_extraction_leaves_no_partial_version_directory(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staging failure must not leave a runnable-looking half tree behind."""
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("NOTICE", "no engine here")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "does not contain an entry" in str(caught.value)
    assert _provision.find_cached_binary() is None
    assert [p for p in cache.rglob(".extract-*")] == []


def test_apple_double_sidecars_are_not_installed(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ditto --sequesterRsrc` adds __MACOSX/._* sidecars; they are dead weight."""
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\nprintf 'engine'\n")
        zf.writestr("__MACOSX/._mlxcel", "resource fork")
        zf.writestr("._mlxcel-server", "resource fork")
    server = _Server(buffer.getvalue())

    path = Path(_provision.download_binary(transport=server.transport()))

    assert path.is_file()
    assert [p.name for p in path.parent.iterdir()] == ["mlxcel"]


def test_checksum_mismatch_is_refused_and_leaves_nothing(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    payload = _fake_archive()
    # A wrong digest that still names the right asset, so the name check cannot
    # fire first and mask the comparison this test is about.
    wrong = _sha_body(payload, _provision.asset_name()).replace(
        hashlib.sha256(payload).hexdigest().encode(), b"0" * 64
    )
    server = _Server(payload, sha_body=wrong)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "Checksum mismatch" in str(caught.value)
    assert _provision.find_cached_binary() is None
    # Nothing executable was left anywhere under the cache.
    leftovers = [p for p in cache.rglob("mlxcel") if p.is_file()]
    assert leftovers == []


def test_malformed_checksum_file_is_refused(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch)
    server = _Server(_fake_archive(), sha_body=b"deadbeef  something-else.zip\n")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "malformed" in str(caught.value)


def test_checksum_naming_another_asset_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    payload = _fake_archive()
    body = _sha_body(payload, "some-other-asset.zip")
    server = _Server(payload, sha_body=body)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "names 'some-other-asset.zip'" in str(caught.value)


def test_second_resolve_reuses_the_cache(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    transport = server.transport()

    _provision.download_binary(transport=transport)
    assert len(server.requests) == 2

    _provision.download_binary(transport=transport)
    assert len(server.requests) == 2, "a cached version must not be re-downloaded"


def test_force_redownloads(cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch)
    transport = server.transport()

    _provision.download_binary(transport=transport)
    _provision.download_binary(force=True, transport=transport)

    assert len(server.requests) == 4


@pytest.fixture()
def installed_binary(tmp_path: Path) -> str:
    binary = tmp_path / "installed-mlxcel"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    return str(binary)


def test_explicit_binary_wins_over_download(
    cache: Path, server: _Server, installed_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)

    resolved = _provision.resolve_for_managed_mode(installed_binary, transport=server.transport())

    assert resolved == installed_binary
    assert server.requests == []


def test_mlxcel_bin_wins_over_download(
    cache: Path, server: _Server, installed_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    monkeypatch.setenv("MLXCEL_BIN", installed_binary)

    resolved = _provision.resolve_for_managed_mode(None, transport=server.transport())

    assert resolved == installed_binary
    assert server.requests == []


def test_missing_explicit_binary_is_an_error_not_a_download(
    cache: Path, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.resolve_for_managed_mode(str(tmp_path / "absent"), transport=server.transport())

    assert "not found" in str(caught.value)
    assert server.requests == []


def test_no_download_env_prevents_fetching(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    monkeypatch.setenv("MLXCEL_NO_DOWNLOAD", "1")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.resolve_for_managed_mode(None, transport=server.transport())

    assert "MLXCEL_NO_DOWNLOAD" in str(caught.value)
    assert server.requests == []
    assert _provision.find_cached_binary() is None


def test_path_binary_wins_over_the_cache_and_over_download(
    cache: Path, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mlxcel` on PATH is consulted before the cache and before any download."""
    _pin(monkeypatch)
    empty_bin = tmp_path / "on-path"
    empty_bin.mkdir()
    on_path = empty_bin / "mlxcel"
    on_path.write_text("#!/bin/sh\nexit 0\n")
    on_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(empty_bin))

    resolved = _provision.resolve_for_managed_mode(None, transport=server.transport())

    assert resolved == str(on_path)
    assert server.requests == [], "a PATH binary must not trigger a download"
    assert _provision.find_cached_binary() is None


def test_path_binary_is_consulted_before_the_no_download_gate(
    cache: Path, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MLXCEL_NO_DOWNLOAD must not hide an already installed on-PATH engine."""
    empty_bin = tmp_path / "on-path"
    empty_bin.mkdir()
    on_path = empty_bin / "mlxcel"
    on_path.write_text("#!/bin/sh\nexit 0\n")
    on_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("MLXCEL_NO_DOWNLOAD", "1")

    assert _provision.resolve_for_managed_mode(None) == str(on_path)
    assert server.requests == []


def test_no_download_env_does_not_block_an_installed_binary(
    cache: Path, installed_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLXCEL_NO_DOWNLOAD", "1")

    assert _provision.resolve_for_managed_mode(installed_binary) == installed_binary


def test_auto_download_false_prevents_fetching(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.resolve_for_managed_mode(None, auto_download=False, transport=server.transport())

    assert "auto_download=False" in str(caught.value)
    assert server.requests == []


def test_http_error_is_reported_clearly(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=httpx.MockTransport(handler))

    message = str(caught.value)
    assert "HTTP 404" in message
    assert "binary=..." in message


def test_large_asset_http_error_is_wrapped(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An HTTP failure on the big asset must surface as MlxcelServerError, not httpx."""
    _pin(monkeypatch)
    payload = _fake_archive()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith(".sha256"):
            return httpx.Response(200, content=_sha_body(payload, _provision.asset_name()))
        return httpx.Response(500)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=httpx.MockTransport(handler))

    assert "HTTP 500" in str(caught.value)
    assert "binary=..." in str(caught.value)


def test_large_asset_transport_error_is_wrapped(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped connection while streaming the big asset is a caller-visible error."""
    _pin(monkeypatch)
    payload = _fake_archive()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith(".sha256"):
            return httpx.Response(200, content=_sha_body(payload, _provision.asset_name()))
        raise httpx.ConnectError("connection dropped")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=httpx.MockTransport(handler))

    assert "ConnectError" in str(caught.value) or "failed partway" in str(caught.value)
    assert _provision.find_cached_binary() is None
    # The temporary download directory is removed with the failure. The prefix
    # is f".{resolved}.download-" (see download_binary), so matching only
    # ".download-*" would silently match nothing and assert nothing.
    assert list(cache.rglob(".*.download-*")) == []
    assert list(cache.rglob(".9.9.9.*")) == [], "no staging or download dirs survive"


def test_unsupported_platform_makes_no_request(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Windows")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "AMD64")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.resolve_for_managed_mode(None, transport=server.transport())

    assert "No prebuilt" in str(caught.value)
    assert server.requests == []


def test_clear_cache_removes_only_this_tool_directory(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    path = Path(_provision.download_binary(transport=server.transport()))
    sibling = cache / "unrelated.txt"
    sibling.write_text("keep me")

    _provision.clear_cache("9.9.9")

    assert not path.exists()
    assert sibling.read_text() == "keep me"


@pytest.mark.parametrize("lost_race_errno", [errno.ENOTEMPTY, errno.EEXIST])
def test_publish_rides_out_a_rival_that_is_momentarily_displaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost_race_errno: int
) -> None:
    """A single probe would report a false failure under 3+ publishers.

    P's phase-2 rename fails ENOTEMPTY because rival R1 published. R2 then
    renames R1's tree aside before P probes, so a one-shot probe reads absent
    and P raises "Could not install" for a version that is installed and
    runnable. The classification probe therefore has to re-observe across a
    bounded window; this test fails if it only probes once.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    (tmp_path / "bin").mkdir(parents=True)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec ours\n")

    observations = {"count": 0}
    real_usable = _provision._usable_binary
    real_replace = os.replace
    engine = dest_root / "bin" / "mlxcel"

    def flaky(candidate: Path) -> bool:
        observations["count"] += 1
        # The rival's tree is absent for the early probes (it is mid-swap) and
        # only becomes visible once the interleaving settles.
        if observations["count"] < 4:
            return False
        engine.parent.mkdir(parents=True, exist_ok=True)
        engine.write_text("#!/bin/sh\nexec rival\n")
        engine.chmod(0o755)
        return real_usable(candidate)

    def occupied(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            raise OSError(lost_race_errno, os.strerror(lost_race_errno), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(_provision, "_usable_binary", flaky)
    monkeypatch.setattr(_provision.os, "replace", occupied)
    try:
        published = _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    assert published == _provision._RIVAL, "a rival published, so this call must not publish"
    assert observations["count"] >= 4, "the classification must re-observe, not probe once"
    monkeypatch.setattr(_provision, "_usable_binary", real_usable)
    assert real_usable(dest_root), "the rival's engine must survive"


@pytest.mark.parametrize("lost_race_errno", [errno.ENOTEMPTY, errno.EEXIST])
def test_publish_treats_only_occupied_name_errnos_as_a_lost_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost_race_errno: int
) -> None:
    """The rival set is exactly the "name is occupied" errnos POSIX allows.

    A rename onto a non-empty directory reports ENOTEMPTY or EEXIST depending on
    the platform, and nothing else in that family means "another publisher got
    there first". Pinned as a parametrized test so that widening the set (for
    example to EBUSY, which for rename means a live mount point, not a rival)
    fails here instead of silently swallowing a local fault.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    assembled = tmp_path / "bin" / ".assemble-test"
    dest_root.mkdir(parents=True)
    (dest_root / "bin").mkdir()
    (dest_root / "bin" / "mlxcel").write_text("#!/bin/sh\nexec old\n")
    assembled.mkdir()
    (assembled / "bin").mkdir()
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def occupied(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            rival = dest_root / "bin" / "mlxcel"
            rival.parent.mkdir(parents=True, exist_ok=True)
            rival.write_text("#!/bin/sh\nexec rival\n")
            rival.chmod(0o755)
            raise OSError(lost_race_errno, os.strerror(lost_race_errno))
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", occupied)
    try:
        assert _provision._publish(assembled, dest_root) == _provision._RIVAL
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)


def test_publish_treats_a_busy_mount_as_a_local_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EBUSY is classified as a local fault, not as a lost race.

    The name reads like a lost race, which is exactly why widening the set to it
    is tempting and wrong: for ``rename`` EBUSY means the source or destination
    is a live mount point. A publisher that treats it as a rival returns quiet
    success, ``_await_concurrent_publish`` then polls for a tree that will never
    appear, and the caller times out instead of being told the mount is busy.

    This pins the classification only. It injects EBUSY through a stub and so
    does not exercise a real mount point; what it guarantees is that the errno
    is routed to the restore-and-raise path rather than the deferred path.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    assembled = tmp_path / "bin" / ".assemble-test"
    dest_root.mkdir(parents=True)
    (dest_root / "bin").mkdir()
    (dest_root / "bin" / "mlxcel").write_text("#!/bin/sh\nexec old\n")
    assembled.mkdir()
    (assembled / "bin").mkdir()
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def busy(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            raise OSError(errno.EBUSY, "Resource busy")
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", busy)
    try:
        with pytest.raises(_provision.MlxcelServerError) as excinfo:
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    assert "Resource busy" in str(excinfo.value)
    # And the previous install was restored, not lost.
    assert (dest_root / "bin" / "mlxcel").read_text() == "#!/bin/sh\nexec old\n"


def test_a_failed_download_leaves_no_bare_version_directory(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed download must not reserve the install path.

    Creating `<version>/bin` before the asset arrives leaves an occupied-looking
    install path behind on failure, which is what made a concurrent publisher
    treat a bare directory as a published rival. Reserving only the cache root
    removes that state at the source rather than defending against it.
    """
    _pin(monkeypatch)

    # The checksum must name the asset this host will request, otherwise
    # _parse_sha256 raises before the code under test is reached and the
    # assertions below pass without ever exercising the reservation.
    asset = _provision.asset_name()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith(".sha256"):
            return httpx.Response(200, content=b"0" * 64 + f"  {asset}\n".encode())
        raise httpx.ConnectError("asset fetch failed", request=request)

    with pytest.raises(MlxcelServerError):
        _provision.download_binary(transport=httpx.MockTransport(handler))

    # The install path is <cache-root>/bin/<version>; asserting on
    # <cache-root>/<version> would be a check the code can never fail.
    assert not (cache / "bin" / "9.9.9").exists(), "no bare version directory was reserved"
    assert _provision.find_cached_binary("9.9.9") is None


def test_a_bare_reserved_bin_dir_is_not_mistaken_for_a_published_rival(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An occupied path is not a won race: it must hold a usable engine.

    A peer that reserved ``<version>/bin`` and then failed to fetch the asset
    leaves a bare ``bin/`` behind, so renaming onto it raises a genuine
    ENOTEMPTY. Classifying that ENOTEMPTY as "another publisher won" (the
    errno-only rule) both hides a real failure and, worse, let the aside cleanup
    delete the sole working install because ``dest_root`` merely existed. The
    occupant must be a runnable engine; here it is not, so the previous install
    is restored in place.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    (dest_root / "bin").mkdir(parents=True)
    previous = dest_root / "bin" / "mlxcel"
    previous.write_text("#!/bin/sh\nexec old\n")
    previous.chmod(0o755)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def rival_reserved_a_dir(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            # Reproduce the peer's pre-download mkdir inside the swap window,
            # then let the rename fail exactly as the kernel would.
            (dest_root / "bin").mkdir(parents=True, exist_ok=True)
            raise OSError(errno.ENOTEMPTY, "Directory not empty")
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", rival_reserved_a_dir)
    try:
        with pytest.raises(_provision.MlxcelServerError) as excinfo:
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    # A bare directory is not a published rival, so this is a local failure that
    # must surface rather than a quiet "someone else won": the caller would
    # otherwise report a successful install for a tree that was never installed.
    assert "previous install was restored" in str(excinfo.value)
    # The previous install is back at the canonical path and still runnable:
    # this is the data-loss regression the errno-only rule caused.
    assert _provision._usable_binary(dest_root), "the previous engine survived"
    assert previous.read_text() == "#!/bin/sh\nexec old\n"
    # No aside tree is stranded, and nothing was silently deleted. (There is no
    # `.junk-` tree to check for: that displacement design was removed, so
    # asserting its absence would be a check that can never fail.)
    assert [p for p in tmp_path.rglob(".9.9.9.old-*")] == []


def test_an_interrupt_between_the_two_renames_keeps_the_previous_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C mid-swap must not delete the only surviving copy.

    Retention used to be inferred from a flag assigned inside the ``except``
    block. A BaseException raised between the two renames skips that block, so
    the flag stayed False and the cleanup deleted the tree that had just been
    renamed aside, while ``_extract_archive``'s cleanup removed the assembled
    tree. Net result: a Ctrl-C silently uninstalled a working engine. Deriving
    retention from the filesystem closes this because it cannot be skipped.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    (dest_root / "bin").mkdir(parents=True)
    previous = dest_root / "bin" / "mlxcel"
    previous.write_text("#!/bin/sh\nexec old\n")
    previous.chmod(0o755)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def interrupted(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            raise KeyboardInterrupt("user pressed Ctrl-C")
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    # The engine survived, wherever it ended up.
    survivors = [p for p in tmp_path.rglob("mlxcel") if p.is_file()]
    assert any(p.read_text() == "#!/bin/sh\nexec old\n" for p in survivors), (
        f"the previous engine was destroyed; survivors={survivors}"
    )


def test_a_failed_restore_keeps_the_only_surviving_copy(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the move AND the restore both fail, the old tree must remain on disk.

    Deleting the aside tree here is the original DATA LOSS: the version
    directory is empty, nothing remains to recover from, and a full disk has
    silently uninstalled a working engine. The aside tree is the only surviving
    copy, so it is kept and named in the error.
    """
    _pin(monkeypatch)
    transport = server.transport()
    first = _provision.download_binary(transport=transport)
    assert Path(first).is_file()

    real_replace = os.replace

    def double_fault(src: object, dst: object) -> None:
        source = str(src)
        if ".assemble-" in source and str(dst).endswith(os.sep + "9.9.9"):
            raise OSError(errno.ENOSPC, "No space left on device")
        if ".old-" in source and str(dst).endswith(os.sep + "9.9.9"):
            raise OSError(errno.EIO, "Input/output error")
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", double_fault)
    with pytest.raises(_provision.MlxcelServerError) as excinfo:
        _provision.download_binary(force=True, transport=transport)
    monkeypatch.setattr(_provision.os, "replace", real_replace)

    # The only surviving copy is on disk, and the error says where it is.
    preserved = [p for p in cache.rglob(".9.9.9.old-*")]
    assert len(preserved) == 1, f"expected the aside tree to survive, got {preserved}"
    assert (preserved[0] / "bin" / "mlxcel").is_file(), "the preserved tree is intact"
    assert str(preserved[0]) in str(excinfo.value)
    assert "preserved at" in str(excinfo.value)


def test_download_staging_never_lives_inside_the_version_tree(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tempdir must sit beside the version dir, not inside the tree we swap.

    A download tempdir under ``<version>/bin/`` is deleted by whichever process
    publishes that version first, so the second process fails partway through its
    download. Pin the staging location instead of relying on a race to show it.
    """
    _pin(monkeypatch)
    payload = _fake_archive()
    seen: dict[str, Path] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith(".sha256"):
            return httpx.Response(200, content=_sha_body(payload, _provision.asset_name()))
        # The archive path is <tmpdir>/<asset>; record where that tmpdir lives.
        seen["archive"] = Path(url.rsplit("/", 1)[-1])
        return httpx.Response(200, content=payload)

    original = _provision._download_to

    def spy(client: httpx.Client, url: str, dest: Path) -> str:
        seen["dest"] = dest
        return original(client, url, dest)

    monkeypatch.setattr(_provision, "_download_to", spy)
    _provision.download_binary(transport=httpx.MockTransport(handler))

    version_dir = _provision.cached_binary_path().parent.parent
    staging = seen["dest"].parent
    assert version_dir not in staging.parents, (
        f"download staging {staging} is inside the version tree {version_dir}"
    )


def _provision_worker(job: tuple[str, str]) -> str:
    """Provision one version in a child process; returns "ok" or the error text.

    The cache root is passed explicitly because the child starts fresh under the
    ``spawn`` start method, so the parent's monkeypatch does not carry over.

    The asset handler pauses briefly: a real engine download takes seconds, and
    the concurrency defect only shows when one process is mid-download while
    another publishes. An instantaneous mock would close that window and the
    test would pass against the broken code.
    """
    version, _cache_root = job
    payload = _fake_archive()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith(".sha256"):
            return httpx.Response(200, content=_sha_body(payload, _provision.asset_name()))
        time.sleep(0.25)
        return httpx.Response(200, content=payload)

    try:
        _provision.download_binary(version, transport=httpx.MockTransport(handler))
    except Exception as exc:  # reported per worker, asserted by the caller
        return f"{type(exc).__name__}: {exc}"
    return "ok"


def test_concurrent_provisioning_of_one_version_all_succeed(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two processes provisioning the same version must not destroy each other.

    Publishing swaps a whole directory, so a download tempdir inside the version
    tree would be deleted by whichever process publishes first. This drives real
    processes at one cache to prove the staging and publish paths survive it.
    """
    workers = 4
    # `spawn`, not `fork`: the test process is multi-threaded, and forking it is
    # both deprecated and deadlock-prone. Children cannot inherit the parent's
    # monkeypatch, so the cache is redirected through the environment instead.
    ctx = multiprocessing.get_context("spawn")
    jobs = [("9.9.9", str(cache))] * workers
    real_root = cache.parent
    with monkeypatch.context() as env:
        env.setenv("XDG_CACHE_HOME", str(real_root))
        env.delenv("MLXCEL_RELEASE", raising=False)
        for _ in range(3):
            with ctx.Pool(workers) as pool:
                results = pool.map(_provision_worker, jobs)
            assert results == ["ok"] * workers, results

    version_dir = real_root / "mlxcel" / "bin" / "9.9.9"
    assert (version_dir / "bin" / "mlxcel").is_file()
    assert [p for p in real_root.rglob(".9.9.9.download-*")] == []


def test_downloaded_binary_is_exposed_from_the_package(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch)
    monkeypatch.setattr(_provision, "_new_http_client", _patched_client_factory(server.transport()))

    # The public API delegates to the same code path the CLI uses.
    path = mlxcel.download_binary("9.9.9")

    assert Path(path).is_file()
    assert mlxcel.find_cached_binary("9.9.9") == path
    mlxcel.clear_cache("9.9.9")
    assert mlxcel.find_cached_binary("9.9.9") is None


def _patched_client_factory(
    transport: httpx.MockTransport,
) -> Callable[..., httpx.Client]:
    """A stand-in for ``_provision._new_http_client`` bound to ``transport``."""

    def factory(*args: object, **kwargs: object) -> httpx.Client:
        return httpx.Client(transport=transport, timeout=5.0)

    return factory


def test_cli_install_prints_the_path(
    cache: Path,
    server: _Server,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mlxcel import __main__ as cli

    _pin(monkeypatch)
    monkeypatch.setattr(_provision, "_new_http_client", _patched_client_factory(server.transport()))

    code = cli.main(["install"])

    assert code == 0
    printed = capsys.readouterr().out.strip()
    assert printed.endswith("mlxcel")
    assert Path(printed).is_file()


def test_cli_install_reports_failure(
    cache: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An explicit install is not silenced by MLXCEL_NO_DOWNLOAD; it reports the real error."""
    from mlxcel import __main__ as cli

    _pin(monkeypatch)
    monkeypatch.setenv("MLXCEL_NO_DOWNLOAD", "1")

    def failing(*args: object, **kwargs: object) -> httpx.Client:
        transport = httpx.MockTransport(lambda r: httpx.Response(503))
        return httpx.Client(transport=transport, timeout=5.0)

    monkeypatch.setattr(_provision, "_new_http_client", failing)

    code = cli.main(["install"])

    assert code == 1
    assert "HTTP 503" in capsys.readouterr().err


def test_env_release_with_a_path_is_refused(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A version is one cache path component, so a path-like value is refused."""
    monkeypatch.setenv("MLXCEL_RELEASE", "../escape")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary()

    assert "not a valid mlxcel release version" in str(caught.value)


def test_clear_cache_refuses_a_path_like_version(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``clear_cache`` must not become an arbitrary rmtree through its argument."""
    outside = cache.parent / "keep-me"
    outside.mkdir(parents=True)
    (outside / "precious.txt").write_text("keep")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.clear_cache("../keep-me")

    assert "not a valid mlxcel release version" in str(caught.value)
    assert (outside / "precious.txt").read_text() == "keep"


def test_clear_cache_guard_survives_a_path_like_version_reaching_it(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defence in depth: even a caller that bypasses ``_resolve_version`` is stopped.

    ``_resolve_version`` rejects path-like values first, so the ``is_relative_to``
    guard inside ``clear_cache`` is unreachable through the public API. It is
    still the last line of defence if a future caller composes the target
    itself, so it is pinned here by handing ``clear_cache`` an escaping target.
    """
    outside = cache.parent / "sibling"
    outside.mkdir(parents=True)
    (outside / "precious.txt").write_text("keep")
    monkeypatch.setattr(_provision, "_resolve_version", lambda version=None: "../sibling")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.clear_cache("9.9.9")

    assert "outside the mlxcel cache" in str(caught.value)
    assert (outside / "precious.txt").read_text() == "keep"


def test_redirect_loop_is_wrapped(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An httpx redirect loop must not escape as a raw httpx exception."""
    _pin(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TooManyRedirects("too many redirects", request=request)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=httpx.MockTransport(handler))

    # Translated, never leaked: the caller only knows the Mlxcel* hierarchy.
    assert "Failed to fetch" in str(caught.value)
    assert not isinstance(caught.value, httpx.HTTPError)
    assert isinstance(caught.value.__cause__, httpx.HTTPError)


def test_unexpected_error_never_escapes_as_a_non_mlxcel_exception(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any unforeseen failure is translated, so callers only handle Mlxcel*."""
    _pin(monkeypatch)

    def boom(*args: object, **kwargs: object) -> bytes:
        raise RuntimeError("surprise")

    monkeypatch.setattr(_provision, "_download_bytes", boom)

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary()

    assert "surprise" in str(caught.value)


def test_corrupt_archive_leaves_no_partial_file(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zip that cannot be opened is refused and nothing is cached."""
    _pin(monkeypatch)
    server = _Server(b"this is not a zip archive")

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "could not be extracted" in str(caught.value)
    assert _provision.find_cached_binary() is None
    assert [p for p in cache.rglob("mlxcel") if p.is_file()] == []


def test_archive_with_a_traversal_member_is_rejected(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One escaping member disqualifies the archive even beside a valid engine."""
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\nprintf 'engine'\n")
        zf.writestr("../escaped", "payload")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "unsafe entry" in str(caught.value)
    assert not (cache.parent / "escaped").exists()


def test_archive_with_only_a_traversal_member_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archive carrying nothing but an escape is refused, not treated as empty."""
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("../only", "payload")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "unsafe entry" in str(caught.value)
    assert _provision.find_cached_binary() is None


def test_archive_with_two_candidates_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two entries named mlxcel are ambiguous; guessing could run the wrong one."""
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\nprintf 'one'\n")
        zf.writestr("sub/mlxcel", "#!/bin/sh\nprintf 'two'\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "several entries" in str(caught.value)
    assert _provision.find_cached_binary() is None


def test_an_unsafe_member_is_rejected_even_when_it_looks_like_a_sidecar(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation precedes the AppleDouble skip, so a disguised escape is refused.

    A member named ``__MACOSX/../../evil`` matches the sidecar heuristic by its
    first component. If the skip ran first the entry would vanish silently and
    the archive be accepted; the path check therefore has to run before it.
    """
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\nprintf 'engine'\n")
        zf.writestr("__MACOSX/../../evil", "payload")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "unsafe entry" in str(caught.value)


def test_linux_layout_is_normalised_to_the_version_root(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive's <asset>/ prefix is stripped: the version dir is the install."""
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    server = _Server(_fake_archive(nested=True))

    path = Path(_provision.download_binary(transport=server.transport()))

    version_dir = cache / "bin" / "9.9.9"
    assert path == version_dir / "bin" / "mlxcel"
    assert sorted(p.name for p in version_dir.iterdir()) == ["bin", "include"]
    assert not (version_dir / "mlxcel-linux-x86_64-cuda13").exists()


def test_download_announces_itself_without_logging_configuration(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first run is a multi-hundred-megabyte pause, so one line is guaranteed.

    With no logging configuration the effective level is WARNING; an INFO
    announcement would be invisible and the first run would look hung. The
    announcement is therefore emitted at WARNING.
    """
    _pin(monkeypatch)
    records: List[logging.LogRecord] = []

    class _Grab(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Grab()
    target = logging.getLogger("mlxcel.provision")
    target.addHandler(handler)
    try:
        _provision.download_binary(transport=server.transport())
    finally:
        target.removeHandler(handler)

    announcements = [r for r in records if "downloading engine" in r.getMessage()]
    assert announcements, "the download must announce itself"
    assert announcements[0].levelno == logging.WARNING


def test_publish_replaces_an_existing_version_tree(tmp_path: Path) -> None:
    """A newer build replaces the old tree wholesale rather than merging into it."""
    dest_root = tmp_path / "bin" / "9.9.9"
    (dest_root / "bin").mkdir(parents=True)
    (dest_root / "bin" / "mlxcel").write_text("#!/bin/sh\nexec old\n")
    (dest_root / "stale").write_text("left over from an older build")
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    assert _provision._publish(assembled, dest_root) == _provision._PUBLISHED

    assert (dest_root / "bin" / "mlxcel").read_text() == "#!/bin/sh\nexec new\n"
    assert not (dest_root / "stale").exists(), "the old tree must not be merged into"


def test_a_failed_publish_keeps_the_previous_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed swap must leave the previous install runnable, not uninstall it.

    The engine being replaced is the only working copy on the machine; losing it
    to a transient rename failure would turn an upgrade into an outage.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    (dest_root / "bin").mkdir(parents=True)
    previous = dest_root / "bin" / "mlxcel"
    previous.write_text("#!/bin/sh\nexec old\n")
    previous.chmod(0o755)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def refuse(src: object, dst: object) -> None:
        if ".assemble-" in str(src):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", refuse)
    try:
        with pytest.raises(_provision.MlxcelServerError) as excinfo:
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    # The swap failed and the previous install was restored into place, but the
    # tree just downloaded was NOT installed. Reporting success here would let
    # `install --force` exit 0 having done nothing, so this is an error.
    assert "previous install was restored" in str(excinfo.value)
    assert previous.is_file()
    assert os.access(previous, os.X_OK)
    assert previous.read_text() == "#!/bin/sh\nexec old\n"


def test_publish_reports_a_local_failure_even_when_the_destination_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A destination that exists is not by itself evidence that a rival won.

    Classification is by errno plus usability. A local fault (here EACCES) must
    surface even though the destination name is occupied at probe time.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    (dest_root / "bin").mkdir(parents=True)
    # No executable inside: the name is occupied but holds no runnable engine.
    (dest_root / "bin" / "mlxcel").write_text("not executable")
    (dest_root / "bin" / "mlxcel").chmod(0o644)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def refuse(src: object, dst: object) -> None:
        if ".assemble-" in str(src):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", refuse)
    try:
        with pytest.raises(MlxcelServerError) as caught:
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    assert "Could not install" in str(caught.value)


@pytest.mark.parametrize("lost_race_errno", [errno.ENOTEMPTY, errno.EEXIST])
def test_a_rival_publish_is_classified_by_errno_not_by_destination_occupancy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost_race_errno: int
) -> None:
    """A rival that published makes this call return ``_RIVAL``, not raise."""
    dest_root = tmp_path / "bin" / "9.9.9"
    (tmp_path / "bin").mkdir(parents=True)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def occupied(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            rival = dest_root / "bin" / "mlxcel"
            rival.parent.mkdir(parents=True, exist_ok=True)
            rival.write_text("#!/bin/sh\nexec rival\n")
            rival.chmod(0o755)
            raise OSError(lost_race_errno, os.strerror(lost_race_errno), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", occupied)
    try:
        assert _provision._publish(assembled, dest_root) == _provision._RIVAL
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)


@pytest.mark.parametrize("lost_race_errno", [errno.ENOTEMPTY, errno.EEXIST])
def test_publish_classifies_a_lost_race_by_errno_not_by_destination_occupancy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost_race_errno: int
) -> None:
    """The same loser path reached with a prior install: nothing is destroyed."""
    dest_root = tmp_path / "bin" / "9.9.9"
    (dest_root / "bin").mkdir(parents=True)
    previous = dest_root / "bin" / "mlxcel"
    previous.write_text("#!/bin/sh\nexec old\n")
    previous.chmod(0o755)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def occupied(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            raise OSError(lost_race_errno, os.strerror(lost_race_errno), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", occupied)
    try:
        with pytest.raises(_provision.MlxcelServerError) as excinfo:
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    # The name was free (this process moved the old tree aside first), so the
    # rename failure cannot be blamed on a rival: the previous install was
    # restored, which is a local failure to report, not a win to defer to.
    assert "previous install was restored" in str(excinfo.value)
    assert previous.is_file() and os.access(previous, os.X_OK)
    assert previous.read_text() == "#!/bin/sh\nexec old\n"
    assert [p for p in (tmp_path / "bin").iterdir() if p.name.startswith(".9.9.9")] == []


def test_unsafe_member_paths_are_never_selected(tmp_path: Path) -> None:
    """Every non-plain-relative spelling is refused by the predicate itself."""
    for name in ["../mlxcel", "./mlxcel-x/../mlxcel", "/tmp/mlxcel", "a/../../mlxcel"]:
        assert not _provision._is_plain_relative(name), name
    # A leading './' is legal: it names a path inside the archive, and pathlib
    # normalises it away, so it must still be accepted.
    assert _provision._is_plain_relative("./mlxcel")
    for name in ["mlxcel", "a/b/c/mlxcel"]:
        assert _provision._is_plain_relative(name), name


def test_a_promised_preserved_path_is_never_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A promised path must survive even if a rival then occupies dest_root.

    ``retained`` is the single decision point for what this call promises the
    caller: the error message says "Your previous install was preserved at
    <aside>", so that path must exist afterwards. Gating the cleanup purely on
    "is dest_root usable now" would let a rival publishing into dest_root delete
    exactly the path the message promised. The filesystem probe is therefore only
    additional protection for the interrupt path, where ``retained`` is False.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    (dest_root / "bin").mkdir(parents=True)
    previous = dest_root / "bin" / "mlxcel"
    previous.write_text("#!/bin/sh\nexec old\n")
    previous.chmod(0o755)
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def settle_rival_into_place() -> None:
        """Publish a rival tree at dest_root, as a competing process would."""
        target = dest_root / "bin" / _provision._EXECUTABLE_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("#!/bin/sh\nexec rival\n")
        target.chmod(0o755)

    def scripted(src: object, dst: object) -> None:
        source = str(src)
        if ".assemble-" in source or ".old-" in source:
            # The publish rename fails, and so does the restore. Both are needed:
            # the failed restore is what sets retained=True and composes the
            # "preserved at" sentence.
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), str(dst))
        real_replace(src, dst)

    real_warning = _provision.logger.warning

    def warning_then_rival(message: str, *args: object) -> None:
        # The "could not restore" warning is emitted at exactly the point where
        # retained becomes True, i.e. after the promise is made but before the
        # cleanup runs. A rival publishing into dest_root in that window is the
        # interleaving that used to delete the promised path.
        if "could not restore" in message:
            settle_rival_into_place()
        return real_warning(message, *args)

    monkeypatch.setattr(_provision.os, "replace", scripted)
    monkeypatch.setattr(_provision.logger, "warning", warning_then_rival)
    try:
        with pytest.raises(MlxcelServerError) as caught:
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.undo()

    message = str(caught.value)
    assert "preserved at" in message, message
    assert _provision._usable_binary(dest_root), "the rival's tree is in place"
    preserved = list((tmp_path / "bin").glob(".9.9.9.old-*"))
    assert preserved, "the aside tree the message promised was deleted"
    assert (preserved[0] / "bin" / "mlxcel").read_text() == "#!/bin/sh\nexec old\n"


def test_a_failed_publish_reports_a_rival_without_claiming_a_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rival's tree must not be reported as *our* restored install.

    When the aside rename finds nothing (``moved_aside`` is False) this process
    had no tree at dest_root, so a runnable engine appearing there can only have
    been installed by another publisher. The failure is still correct to raise,
    but the sentence must not claim a restore that never happened, and the
    remediation must not advise deleting a working engine that belongs to
    someone else.
    """
    dest_root = tmp_path / "bin" / "9.9.9"
    assembled = tmp_path / "bin" / ".assemble-test"
    (assembled / "bin").mkdir(parents=True)
    (assembled / "bin" / "mlxcel").write_text("#!/bin/sh\nexec new\n")

    real_replace = os.replace

    def rival_races_the_publish(src: object, dst: object) -> None:
        if ".assemble-" in str(src) and str(dst) == str(dest_root):
            # Another publisher lands its tree and our rename loses.
            target = dest_root / "bin" / _provision._EXECUTABLE_NAME
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("#!/bin/sh\nexec rival\n")
            target.chmod(0o755)
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", rival_races_the_publish)
    try:
        with pytest.raises(MlxcelServerError) as caught:
            _provision._publish(assembled, dest_root)
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    message = str(caught.value)
    assert _provision._usable_binary(dest_root)
    assert "another process" in message, message
    assert "previous install was restored" not in message, message
    # Advising `Remove <dest_root>` here would tell the caller to delete the
    # rival's working install.
    assert "Remove" not in message, message


def test_a_transient_fetch_failure_is_retried_then_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The checksum fetch retries transient transport errors before giving up.

    The retry loop keeps only the final exception, so this pins both that more
    than one attempt actually happens and that the reported cause is the last
    one rather than an earlier, already-superseded failure.
    """
    calls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        raise httpx.ConnectError(f"final-attempt-{len(calls)}", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(MlxcelServerError) as caught:
            _provision._download_bytes(client, "https://example.invalid/x.sha256")
    finally:
        client.close()

    # Two attempts, asserted literally: reading _RETRIES from the code under
    # test would pass even if the loop collapsed to a single attempt.
    assert len(calls) == 2, calls
    assert "final-attempt-2" in str(caught.value)


def test_a_failed_reinstall_never_reports_success(
    cache: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A force reinstall whose publish fails must not look like it worked.

    ``_publish`` restores the previous tree when the swap fails, so a runnable
    engine is present either way. If the caller treats "the path is runnable" as
    success it reports an install it never performed: ``python -m mlxcel install
    --force`` exits 0 and prints the cache path while the downloaded tree was
    never installed. The previous engine is still there, so this is not data
    loss, but the exit status is a lie about what happened.
    """
    _pin(monkeypatch)
    # Seed a working install, then ask for a forced reinstall.
    installed = _provision.download_binary(transport=server.transport())
    assert Path(installed).is_file()

    real_replace = os.replace

    def refuse(src: object, dst: object) -> None:
        if ".assemble-" in str(src):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(_provision.os, "replace", refuse)
    try:
        with pytest.raises(MlxcelServerError) as caught:
            _provision.download_binary(force=True, transport=server.transport())
    finally:
        monkeypatch.setattr(_provision.os, "replace", real_replace)

    # The message must describe a failed publish, not a concurrent provisioner.
    message = str(caught.value)
    assert "previous install was restored" in message, message
    assert "concurrent" not in message, message
    # And the earlier install must still be the one on disk, runnable.
    assert _provision.find_cached_binary("9.9.9") is not None


def test_a_packaged_tree_without_include_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Linux tree that ships bin/ but no include/ must fail loudly.

    The engine compiles kernels against ``<exe-dir>/../include``; a tree without
    it installs cleanly and then fails at the first compile, which is the same
    installs-but-cannot-run trap as a macOS tree without ``mlx.metallib``.
    Dropping the header tree silently was the risk this pins.
    """
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel-linux-x86_64-cuda13/bin/mlxcel", "#!/bin/sh\nprintf 'engine'\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "no include/" in str(caught.value), str(caught.value)
    assert _provision.find_cached_binary("9.9.9") is None


def test_a_flat_archive_with_headers_beside_the_engine_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flat tree cannot carry headers: every sibling is moved under bin/.

    Installing it would put the headers at ``<version>/bin/include``, where the
    JIT -- which reads ``<exe-dir>/../include`` -- cannot see them. That is the
    silent, header-less install the packaged branch refuses, so the flat branch
    refuses it too rather than trading a loud error for a late one.
    """
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\necho flat\n")
        zf.writestr("include/cccl/cuda/std/tuple", "// cccl\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "cannot put where the engine will look for it" in str(caught.value)
    assert _provision.find_cached_binary("9.9.9") is None
    assert not (cache / "bin" / "9.9.9").exists()


def test_a_flat_archive_with_a_plain_include_file_is_also_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard is about the name being present, not about it being a directory.

    A zip entry called ``include`` that happens to be a regular file is the same
    trap as a header tree: it lands at ``<version>/bin/include``, out of the
    JIT's reach. Keying the check on ``is_dir()`` would let it through.
    """
    _pin(monkeypatch)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\necho flat\n")
        zf.writestr("include", "not a header tree\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "cannot put where the engine will look for it" in str(caught.value)
    assert not (cache / "bin" / "9.9.9").exists()


def test_a_packaged_tree_in_a_renamed_directory_is_still_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Headers are found wherever they sit, not only beside a ``bin/`` engine.

    The packaged branch is entered by the engine's parent being named ``bin``, so
    an archive whose inner directory was renamed (``engine/``) falls through to
    the flat branch with its ``include/`` one level up. Checking only the
    engine's own directory there would move the headers to ``bin/include`` -- the
    silent, header-less install this whole guard exists to prevent.
    """
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel-linux-x86_64-cuda13/engine/mlxcel", "#!/bin/sh\necho hi\n")
        zf.writestr("mlxcel-linux-x86_64-cuda13/include/cccl/cuda/std/tuple", "// cccl\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    message = str(caught.value)
    assert "cannot put where the engine will look for it" in message
    assert _provision.find_cached_binary("9.9.9") is None
    assert not (cache / "bin" / "9.9.9").exists()


def test_a_packaged_tree_with_headers_inside_bin_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stray ``bin/include`` is stranded, so it must not be installed either.

    The packaged branch moves ``bin/`` verbatim, so an ``include`` entry inside
    it ends up at ``<version>/bin/include`` -- out of the JIT's reach. Refusing
    only a *missing* sibling ``include/`` let that archive install cleanly, which
    is the same silently header-less outcome the sibling check exists to prevent.
    """
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel-linux-x86_64-cuda13/bin/mlxcel", "#!/bin/sh\nprintf engine\n")
        zf.writestr("mlxcel-linux-x86_64-cuda13/bin/include/stray.h", "// stray\n")
        zf.writestr("mlxcel-linux-x86_64-cuda13/include/cccl/cuda/std/tuple", "// cccl\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    message = str(caught.value)
    assert "cannot put where the engine will look for it" in message
    assert "bin/include" in str(caught.value), str(caught.value)
    assert not (cache / "bin" / "9.9.9").exists()


def test_a_plain_include_file_in_a_renamed_package_directory_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ``include`` name is a hazard, not just the ones that are directories.

    A renamed package directory sends the archive to the flat branch, whose drain
    moves every sibling -- a regular file named ``include`` included -- under
    ``bin/``. Keying the guard on ``is_dir()`` missed exactly that pairing.
    """
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel-linux-x86_64-cuda13/engine/mlxcel", "#!/bin/sh\nprintf engine\n")
        zf.writestr("mlxcel-linux-x86_64-cuda13/include", "not a header tree\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    message = str(caught.value)
    assert "cannot put where the engine will look for it" in message
    assert not (cache / "bin" / "9.9.9").exists()


def test_a_macos_archive_with_an_unrelated_include_directory_is_accepted(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the engine's own directory and its ancestors matter, not every include.

    A flat macOS asset may legitimately ship something like
    ``runtime/include/python3.12/``. That is not a header layout -- nothing is
    stranded and the engine still finds ``mlx.metallib`` beside it -- so
    refusing it would block a working archive. A guard that scans the whole
    staging tree cannot tell the difference; one that walks the engine's
    directory up to the archive root can, because ``runtime/`` is below the
    engine rather than above it.
    """
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "arm64")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("mlxcel", "#!/bin/sh\necho engine\n")
        zf.writestr("mlx.metallib", "METAL")
        zf.writestr("mlxcel-server", "#!/bin/sh\necho server\n")
        zf.writestr("runtime/include/python3.12/Python.h", "// CPython\n")
    server = _Server(buffer.getvalue())

    path = Path(_provision.download_binary(transport=server.transport()))

    version_dir = cache / "bin" / "9.9.9"
    assert path == version_dir / "bin" / "mlxcel"
    assert (version_dir / "bin" / "mlx.metallib").is_file()


def test_a_header_tree_above_a_deeply_renamed_package_directory_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ancestor walk reaches the archive root, not just one level up.

    A renamed package directory can nest arbitrarily: ``a/b/c/mlxcel`` with the
    header tree at ``a/include``. Two fixed candidates missed that and dropped
    the headers with the staging tree; walking the engine's ancestors up to the
    staging root is what makes the check independent of the depth.
    """
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("a/b/c/mlxcel", "#!/bin/sh\nprintf engine\n")
        zf.writestr("a/include/cccl/cuda/std/tuple", "// cccl\n")
    server = _Server(buffer.getvalue())

    with pytest.raises(MlxcelServerError) as caught:
        _provision.download_binary(transport=server.transport())

    assert "cannot put where the engine will look for it" in str(caught.value), str(caught.value)
    assert "a/include" in str(caught.value), str(caught.value)
    assert not (cache / "bin" / "9.9.9").exists()


def test_an_include_tree_beside_bin_is_still_accepted(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped layout (include/ beside bin/) keeps working."""
    _pin(monkeypatch)
    monkeypatch.setattr(_provision.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_provision.platform, "machine", lambda: "x86_64")
    server = _Server(_fake_archive(nested=True))

    path = Path(_provision.download_binary(transport=server.transport()))

    version_dir = cache / "bin" / "9.9.9"
    assert path == version_dir / "bin" / "mlxcel"
    assert (version_dir / "include" / "cccl" / "cuda" / "std" / "tuple").is_file()


def test_an_unreadable_cache_is_a_provisioning_error_not_a_bare_oserror(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache directory this process cannot stat still surfaces as Mlxcel*.

    ``find_cached_binary`` is the only place that looks at the cache on behalf of
    all three public entry points, so an unreadable cache root (left behind by an
    earlier ``sudo`` install, or a restricted ``$HOME``) used to escape as a bare
    ``PermissionError`` from every one of them. The docs promise that every
    provisioning failure is an ``MlxcelServerError``, so the conversion belongs
    here rather than in each caller.
    """
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("only a non-root POSIX uid is denied by mode 000")
    _pin(monkeypatch)
    server = _Server(_fake_archive(nested=True))
    blocked = cache / "blocked"
    # cache_root() appends a "bin" segment, so the binary lives under
    # <blocked>/bin/<version>/bin/mlxcel; build the tree the code will stat.
    version_dir = blocked / "bin" / "9.9.9" / "bin"
    try:
        version_dir.mkdir(parents=True)
        (version_dir / "mlxcel").write_bytes(b"#!/bin/sh\n")
        blocked.chmod(0o000)
        monkeypatch.setattr(_provision, "user_cache_dir", lambda *a, **k: str(blocked))
        for call in (
            lambda: _provision.find_cached_binary("9.9.9"),
            lambda: _provision.resolve_for_managed_mode(transport=server.transport()),
            lambda: _provision.download_binary("9.9.9", transport=server.transport()),
        ):
            with pytest.raises(MlxcelServerError) as caught:
                call()
            assert "Cannot read the mlxcel cache" in str(caught.value), str(caught.value)
    finally:
        if blocked.exists():
            blocked.chmod(0o755)
