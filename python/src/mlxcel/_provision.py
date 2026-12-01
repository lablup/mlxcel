"""On-demand provisioning of the ``mlxcel`` engine binary for managed mode.

The PyPI wheel is pure Python and small, so a ``pip install mlxcel`` does not
carry an engine. When no installed binary can be found, the client downloads the
release asset that matches the running platform, verifies it against the
release's published sha256, extracts the executable into a per-user cache keyed
by version, and runs it from there. This mirrors ``playwright install``.

Design constraints (lablup/mlxcel#416):

* Installing a binary explicitly (``binary=``, ``MLXCEL_BIN``, or ``mlxcel`` on
  ``PATH``) always wins; downloading is a fallback for when nothing was found.
* A version is pinned per client release so a client never silently tracks
  "latest" and picks up an incompatible engine. ``MLXCEL_RELEASE`` overrides it.
* A downloaded asset is never executed unless its sha256 matched the published
  checksum. (Binaries you install yourself, or find on PATH/MLXCEL_BIN, are used
  as-is: verifying them is the installer's job, not the client's.)
* The cache is keyed by version, so several versions coexist and a re-run is
  offline-fast.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import platform
import re
import secrets
import shutil
import stat
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, Final, Literal, Optional, Tuple

import httpx
from platformdirs import user_cache_dir

from .errors import MlxcelError, MlxcelServerError

logger = logging.getLogger("mlxcel.provision")

#: The mlxcel release whose binary this client provisions by default. Bump it
#: together with the client release so the pair stays compatible; a client
#: release always fetches an engine it was tested against. ``MLXCEL_RELEASE``
#: overrides it for power users.
_PINNED_RELEASE = "0.8.1"

_RELEASE_REPO = "lablup/mlxcel"

#: GitHub release asset URL template. The tag is ``v<version>``.
_ASSET_URL = "https://github.com/{repo}/releases/download/v{version}/{asset}"

#: Asset basename per (normalized OS, normalized machine) pair.
_ASSETS: Dict[Tuple[str, str], str] = {
    ("darwin", "arm64"): "mlxcel-macos-aarch64.zip",
    ("darwin", "aarch64"): "mlxcel-macos-aarch64.zip",
    ("linux", "x86_64"): "mlxcel-linux-x86_64-cuda13.zip",
    ("linux", "amd64"): "mlxcel-linux-x86_64-cuda13.zip",
    ("linux", "aarch64"): "mlxcel-linux-aarch64-cuda13.zip",
    ("linux", "arm64"): "mlxcel-linux-aarch64-cuda13.zip",
}

#: The executable name inside every release zip. The archive layouts differ
#: between platforms (macOS puts the binaries at the zip root, Linux nests them
#: under the asset directory), so extraction locates the entry by basename.
_EXECUTABLE_NAME = "mlxcel"

#: Bytes per read while streaming a download and while hashing.
_CHUNK = 1 << 20

#: Timeouts for the provisioning HTTP client: a generous read for a ~100 MB
#: asset, a short connect so an unreachable host fails fast.
_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)

#: Transient GitHub failures retried once before giving up.
_RETRIES = 2

#: A version is used as one path component of the cache path, so it is
#: restricted to characters that cannot name something outside the cache.
_VERSION_PATTERN = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]*")

#: Errnos that mean "someone else already occupies the destination name", i.e.
#: this publisher lost a race rather than hit a local fault.
#:
#: Only a rename onto a non-empty *directory* can produce these, and POSIX allows
#: either ENOTEMPTY or EEXIST for that single case; every other errno a rename
#: can report on a directory target is a local fault. Measured on macOS: a
#: directory moved onto a populated directory gives ENOTEMPTY, one moved onto an
#: empty directory *succeeds* (so this publisher's tree legitimately wins), and
#: 400 racing publishes produced ENOTEMPTY for every loser and no EEXIST.
#:
#: EBUSY is deliberately absent even though it reads like "busy": for rename it
#: means the source or destination is a live mount point, which is a local
#: condition that must not be mistaken for a rival that will fill the tree.
_RIVAL_WON_ERRNOS = frozenset({errno.ENOTEMPTY, errno.EEXIST})

#: ``_publish`` outcomes. A caller may not treat "not published" as "a rival
#: published": a failed swap whose previous tree was restored leaves this
#: process's own older engine in place, with no other process involved, and that
#: is a failure to report rather than a deferral to honour.
_PUBLISHED: Final = "published"
_RIVAL: Final = "rival"
_Outcome = Literal["published", "rival"]


def _env_disabled() -> bool:
    """Whether ``MLXCEL_NO_DOWNLOAD`` disables automatic provisioning."""
    value = os.environ.get("MLXCEL_NO_DOWNLOAD", "")
    return value.strip().lower() not in ("", "0", "false", "no", "off")


def _normalized_platform() -> Tuple[str, str]:
    """Return the normalized ``(os, machine)`` used for asset selection."""
    os_name = platform.system().lower()
    machine = platform.machine().lower()
    return os_name, machine


def asset_name(system: Optional[str] = None, machine: Optional[str] = None) -> str:
    """Return the release asset basename for a platform.

    Args:
        system: Override for :func:`platform.system` (unnormalized).
        machine: Override for :func:`platform.machine` (unnormalized).

    Raises:
        MlxcelServerError: on a platform with no published binary, naming the
            connect-mode and manual-install routes.
    """
    if system is None or machine is None:
        default_os, default_machine = _normalized_platform()
        system = system if system is not None else default_os
        machine = machine if machine is not None else default_machine
    key = (system.lower(), machine.lower())
    asset = _ASSETS.get(key)
    if asset is None:
        raise MlxcelServerError(
            f"No prebuilt mlxcel binary is published for {system}/{machine}. "
            "Use connect mode (pass base_url= or socket= to reach a running "
            "server), install the engine another way (e.g. 'brew install "
            "lablup/tap/mlxcel' on macOS arm64, or a GitHub release asset from "
            f"https://github.com/{_RELEASE_REPO}/releases), and pass it with "
            "binary=... or the MLXCEL_BIN environment variable."
        )
    return asset


def _resolve_version(version: Optional[str]) -> str:
    """Return the release version to fetch: explicit, env, then the pin.

    The version becomes one component of the cache path, so a value carrying a
    separator or ``..`` could resolve outside the cache and, through
    :func:`clear_cache`, delete an unrelated directory. Anything that is not a
    plain version string is refused rather than sanitized silently.

    Raises:
        MlxcelServerError: when the requested version is not a plain string.
    """
    if version:
        candidate = version.strip().lstrip("v")
    else:
        candidate = os.environ.get("MLXCEL_RELEASE", "").strip().lstrip("v")
    if not candidate:
        return _PINNED_RELEASE
    # ``_VERSION_PATTERN`` already refuses ``.``, ``..``, separators and
    # absolute spellings, so the pattern is the whole check.
    if not _VERSION_PATTERN.fullmatch(candidate):
        raise MlxcelServerError(
            f"{candidate!r} is not a valid mlxcel release version. Pass a plain "
            "version such as '0.8.1', or unset MLXCEL_RELEASE; the value is used "
            "as a cache directory name, so paths and '..' are refused."
        )
    return candidate


def cache_root() -> Path:
    """Return the per-user directory holding provisioned binaries."""
    return Path(user_cache_dir("mlxcel")) / "bin"


def cached_binary_path(version: Optional[str] = None) -> Path:
    """Return the cache path where a version's binary lives (whether or not present)."""
    return cache_root() / _resolve_version(version) / "bin" / _EXECUTABLE_NAME


def find_cached_binary(version: Optional[str] = None) -> Optional[str]:
    """Return the cached executable for a version if it is present and runnable.

    A cache entry counts only when it is a regular file with an executable bit.
    Provisioning publishes the version directory with ``os.replace``, so an
    interrupted download never produces a runnable-looking entry here; this check
    guards a hand-damaged cache, not an internal failure mode.
    """
    path = cached_binary_path(version)
    try:
        if stat.S_ISREG(path.stat().st_mode) and os.access(path, os.X_OK):
            return str(path)
        return None
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise MlxcelServerError(
            f"Cannot read the mlxcel cache at {str(path)!r}: {exc}. "
            "Fix the permissions or point XDG_CACHE_HOME at a writable directory."
        ) from exc


def clear_cache(version: Optional[str] = None) -> None:
    """Remove the cached binary for one version (or every version when ``None``).

    Only this tool's own cache directory is touched; nothing outside it is
    removed.

    Raises:
        MlxcelServerError: when the target resolves outside :func:`cache_root`.
            :func:`_resolve_version` already refuses path-like versions; this is
            the second half of the guard, so a future caller cannot turn the
            export into an arbitrary ``rmtree``.
    """
    root = cache_root().resolve()
    target = root if version is None else root / _resolve_version(version)
    if not target.resolve().is_relative_to(root):
        raise MlxcelServerError(
            f"Refusing to remove {target}: it is outside the mlxcel cache at {root}."
        )
    shutil.rmtree(target, ignore_errors=True)


def _new_http_client(transport: Optional[httpx.BaseTransport] = None) -> httpx.Client:
    """Build the provisioning HTTP client.

    A single place to construct it, so tests can bind a mock transport without
    patching ``httpx`` process-wide.
    """
    return httpx.Client(timeout=_TIMEOUT, transport=transport, follow_redirects=True)


def _parse_sha256(payload: str, expect_name: str) -> str:
    """Read a ``<64 hex>  <filename>`` checksum file, checking the name matches.

    The release publishes the output of ``shasum -a 256`` (macOS) or
    ``sha256sum`` (Linux): both write the digest, two spaces, then the file name.

    Raises:
        MlxcelServerError: when the file is malformed or names another asset.
    """
    lines = [line for line in payload.splitlines() if line.strip()]
    if not lines:
        raise MlxcelServerError(
            f"The sha256 file for {expect_name} is empty; refusing to run an "
            "unverified binary. Download the release asset manually from "
            f"https://github.com/{_RELEASE_REPO}/releases and pass it with binary=..."
        )
    parts = lines[0].split()
    if len(parts) < 2 or len(parts[0]) != 64:
        raise MlxcelServerError(
            f"The sha256 file for {expect_name} is malformed ({lines[0]!r}); "
            "refusing to run an unverified binary."
        )
    digest = parts[0].lower()
    try:
        int(digest, 16)
    except ValueError as exc:
        raise MlxcelServerError(
            f"The sha256 file for {expect_name} has a non-hex digest ({digest!r}); "
            "refusing to run an unverified binary."
        ) from exc
    named = parts[-1].lstrip("*")
    if named != expect_name:
        raise MlxcelServerError(
            f"The sha256 file names {named!r} but the asset is {expect_name!r}; "
            "refusing to run an unverified binary."
        )
    return digest


def _download_bytes(client: httpx.Client, url: str) -> bytes:
    """Fetch a small file (the checksum) fully, retrying transient failures."""
    last: Optional[Exception] = None
    for attempt in range(_RETRIES):
        try:
            response = client.get(url)
            response.raise_for_status()
            return response.content
        except httpx.HTTPStatusError as exc:
            raise MlxcelServerError(
                f"Failed to fetch {url} (HTTP {exc.response.status_code}). "
                "Check network access, or install the engine manually and pass "
                "it with binary=... or MLXCEL_BIN."
            ) from exc
        except httpx.RequestError as exc:
            last = exc
            if attempt + 1 == _RETRIES:
                break
            logger.debug("retrying %s after %s", url, exc)
    if not isinstance(last, httpx.TransportError):
        raise MlxcelServerError(
            f"Failed to fetch {url} ({last!r}). "
            "Check network access, or install the engine manually and pass "
            "it with binary=... or MLXCEL_BIN."
        ) from last
    raise MlxcelServerError(
        f"Failed to reach {url} ({last}). If this machine is offline, provision "
        "the engine ahead of time with 'python -m mlxcel install', or install it "
        "manually and pass it with binary=... or MLXCEL_BIN."
    ) from last


def _download_to(client: httpx.Client, url: str, dest: Path) -> str:
    """Stream a URL into ``dest`` and return the sha256 of the bytes written.

    The asset is the large one (~90-280 MB), so a dropped connection here is the
    likeliest network failure of the whole flow. Every transport-level failure is
    translated into ``MlxcelServerError`` with the manual-install hint; letting a
    raw ``httpx`` exception escape would leak an implementation detail to a
    caller that only knows the ``Mlxcel*`` hierarchy. A partial file is left in
    the caller's temporary directory, which is removed with it.

    Raises:
        MlxcelServerError: on an HTTP error status or a transport/timeout failure.
    """
    digest = hashlib.sha256()
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with dest.open("wb") as handle:
                for chunk in response.iter_bytes(_CHUNK):
                    digest.update(chunk)
                    handle.write(chunk)
    except httpx.HTTPStatusError as exc:
        raise MlxcelServerError(
            f"Failed to download {url} (HTTP {exc.response.status_code}). "
            "Check network access, or install the engine manually and pass it "
            "with binary=... or MLXCEL_BIN."
        ) from exc
    except httpx.RequestError as exc:
        raise MlxcelServerError(
            f"The download of {url} failed partway ({exc}). Retry, provision "
            "ahead of time with 'python -m mlxcel install' on a connected host, "
            "or install the engine manually and pass it with binary=... or "
            "MLXCEL_BIN."
        ) from exc
    return digest.hexdigest()


def _extract_archive(archive: Path, dest_root: Path) -> _Outcome:
    """Extract a release archive preserving the layout the engine expects at runtime.

    The unit of installation is the *version directory*, not a single file, and
    the archive's own layout is kept rather than flattened, because the engine
    resolves its runtime files relative to its own location:

    * Linux ``jit_module.cpp`` looks for ``<exe-dir>/../include`` for the CCCL and
      CUTLASS headers it needs to compile kernels (the release workflow comments
      this as ``<exe-dir>/../include/cccl, hence bin/ + include/cccl/``).
      The Linux asset ships ``<asset>/bin/mlxcel`` plus ``<asset>/include/...``.
    * macOS ``device.cpp`` searches the binary's own directory for
      ``mlx.metallib``; without it the engine traps with ``SIGTRAP`` and prints
      nothing. That asset ships the three files loose at the archive root.

    So every install ends up as ``<version>/bin/<engine>`` (plus anything shipped
    beside it) with ``<version>/include/...`` next to ``bin/``. The macOS
    root-level files are moved into ``bin/`` to reproduce that same shape.

    Extraction happens in staging directories and the finished tree is moved into
    place, so a failure never leaves a half-populated version directory.

    Returns:
        The ``_publish`` outcome: ``_PUBLISHED`` when this process installed the
        tree, ``_RIVAL`` when a concurrent provisioner did.

    Raises:
        MlxcelServerError: when the archive is corrupt, contains an unsafe path,
            does not contain exactly one engine binary, ships the engine under
            ``bin/`` without the ``include/`` tree the Linux JIT needs beside it,
            carries an ``include`` entry where the installer could not leave it
            for the engine to find, or the publish failed with no usable engine
            left behind.
    """
    dest_root.parent.mkdir(parents=True, exist_ok=True)
    # Separate temp trees: members unpack in `staging`, the finished layout is
    # assembled in `assembled` so a source directory that is itself the archive
    # root is never moved into itself.
    staging = Path(tempfile.mkdtemp(dir=dest_root.parent, prefix=".extract-"))
    assembled = Path(tempfile.mkdtemp(dir=dest_root.parent, prefix=".assemble-"))
    try:
        try:
            with zipfile.ZipFile(archive) as zf:
                _extract_members(zf, staging, archive)
        except (zipfile.BadZipFile, OSError) as exc:
            raise MlxcelServerError(
                f"The release archive {archive.name} could not be extracted "
                f"({exc}). Download the asset manually from "
                f"https://github.com/{_RELEASE_REPO}/releases and pass it with "
                "binary=... or MLXCEL_BIN."
            ) from exc

        binary = _find_staged_binary(staging, archive)
        bin_dir = assembled / "bin"
        bin_dir.mkdir()

        if binary.parent.name == "bin":
            # Packaged layout (Linux): <asset>/bin/* beside <asset>/include/**.
            # Keep it verbatim, and lift include/ next to our bin/.
            package_root = binary.parent.parent
            _refuse_misplaced_headers(staging, binary, package_root / "include", archive)
            # sorted(): moving entries out while the scandir cursor walks the
            # same directory has unspecified enumeration, and a skipped sibling
            # would silently drop a runtime file.
            for entry in sorted(binary.parent.iterdir()):
                shutil.move(str(entry), str(bin_dir / entry.name))
            # A packaged Linux tree without its header tree installs cleanly and
            # then fails at the first kernel compile, exactly as a macOS tree
            # without mlx.metallib traps at launch. Refuse it here instead: a
            # relocated or renamed include/ must be a loud failure, not a
            # silently header-less install.
            #
            # Only ``<asset>/include`` is accepted. The engine looks for
            # ``<exe-dir>/../include``, so headers left under ``<asset>/bin/``
            # would land at ``<version>/bin/include`` where it cannot see them;
            # accepting that layout would trade a loud failure for the silent
            # one this check exists to prevent.
            include = package_root / "include"
            if not include.is_dir():
                raise MlxcelServerError(
                    f"The release archive {archive.name} ships {_EXECUTABLE_NAME!r} "
                    "under bin/ but carries no include/ tree beside it, which the "
                    "Linux engine needs to compile kernels. The release layout may "
                    "have changed; install the engine manually from "
                    f"https://github.com/{_RELEASE_REPO}/releases and pass it with "
                    "binary=..."
                )
            shutil.move(str(include), str(assembled / "include"))
        else:
            # Flat layout (macOS): the engine's siblings are its runtime files
            # (mlx.metallib, mlxcel-server), which must stay beside it.
            #
            # A flat archive cannot carry headers: every sibling is moved under
            # ``bin/``, so ``include/`` would land at ``bin/include`` where the
            # JIT cannot see it -- the silent, header-less install the packaged
            # branch refuses. No shipped asset has this shape, so treat it as a
            # changed layout.
            #
            # The search walks the engine's ancestors up to the staging root,
            # not just its siblings: a packaged archive whose inner directory
            # was renamed (``engine/`` instead of ``bin/``) reaches this branch
            # with its ``include/`` some levels up, and checking only the
            # siblings would drop that header tree silently.
            _refuse_misplaced_headers(staging, binary, None, archive)
            for entry in sorted(binary.parent.iterdir()):
                shutil.move(str(entry), str(bin_dir / entry.name))

        (bin_dir / _EXECUTABLE_NAME).chmod(0o755)

        if _publish(assembled, dest_root) != _PUBLISHED:
            return _RIVAL
        return _PUBLISHED
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(assembled, ignore_errors=True)


def _refuse_misplaced_headers(
    staging: Path, engine: Path, allowed: Optional[Path], archive: Path
) -> None:
    """Refuse an archive whose headers cannot land where the engine looks.

    The engine reads ``<exe-dir>/../include`` and nothing else, so a header tree
    is usable only when it sits exactly beside the directory holding the engine
    *and* the install lifts it to ``<version>/include``. ``allowed`` names that
    one entry, or is ``None`` when the branch lifts no headers at all (the flat,
    macOS-shaped layout).

    Only the engine's own directory and its ancestors inside ``staging`` are
    inspected. Those are exactly the positions the installer would either bury
    under ``bin/`` (a sibling of the engine) or discard with the staging tree
    (anything higher); the archive root is the last of them, which covers a
    packaged tree whose inner directory was renamed at any depth. A name
    collision anywhere else is not a header layout at all -- a macOS asset that
    happens to ship ``runtime/include/python3.12/`` installs and runs perfectly
    well, and refusing it would block a working archive.

    Runs before the drain loop that moves entries out of the staging directory;
    afterwards the evidence this looks for is gone.
    """
    candidates = []
    node = engine.parent
    while node == staging or staging in node.parents:
        candidates.append(node / "include")
        if node == staging:
            break
        node = node.parent
    misplaced = [found for found in candidates if found.exists() and found != allowed]
    if not misplaced:
        return
    where = ", ".join(sorted(str(found.relative_to(staging)) for found in misplaced))
    raise MlxcelServerError(
        f"The release archive {archive.name} has an 'include' entry at {where} "
        "that this installer cannot put where the engine will look for it. The "
        "engine reads '<exe-dir>/../include' and nothing else, so that entry is "
        "either moved under bin/ or dropped with the staging tree. If it is the "
        "header tree the engine needs, a Linux install would then only fail "
        "later, at the first kernel compile, so the archive is refused up front "
        "instead. The release layout may have changed; "
        f"install the engine manually from https://github.com/{_RELEASE_REPO}/releases "
        "and pass it with binary=..."
    )


def _usable_binary(dest_root: Path) -> bool:
    """Whether ``dest_root`` currently holds a runnable engine."""
    candidate = dest_root / "bin" / _EXECUTABLE_NAME
    try:
        return candidate.is_file() and os.access(candidate, os.X_OK)
    except OSError:
        return False


def _await_usable_binary(dest_root: Path, attempts: int = 20, delay: float = 0.05) -> bool:
    """Wait briefly for a usable engine to appear at ``dest_root``.

    A single probe is racy with three or more concurrent publishers: the rename
    can fail because one rival published, and a second rival can rename that
    tree aside before the probe runs, so the probe reads absent for a version
    that is in fact installed. Polling a bounded window rides out those
    interleavings; a genuinely absent engine still falls through quickly.
    """
    for attempt in range(attempts):
        if _usable_binary(dest_root):
            return True
        if attempt + 1 < attempts:
            time.sleep(delay)
    return False


def _publish(assembled: Path, dest_root: Path) -> _Outcome:
    """Move the assembled tree into ``dest_root``, surviving a concurrent publisher.

    ``dest_root`` may already hold a tree from another process that provisioned
    the same version at the same time, and it must never be deleted while someone
    is still writing into it. The existing tree is therefore renamed aside (an
    atomic rename works on a non-empty directory) and the assembled tree is
    moved into the now-free path.

    A failed move is classified by *errno*, not by whether the destination now
    exists, because a rival is itself mid-two-phase-swap and leaves
    ``dest_root`` briefly absent. Moving onto an occupied name fails with
    ENOTEMPTY or EEXIST; a local fault (full disk, denied permission, I/O error)
    fails with something else.

    "Occupied" is not the same as "a rival won", which is why the errno alone is
    not enough: an occupied path raises a genuine ENOTEMPTY even when nothing
    runnable lives there (a crashed attempt, or a hand-damaged tree). So an
    occupied-name errno only counts as a lost race when a *usable* engine is
    present, checked over a short settle window because a rival may be caught
    between its own two swap phases. Otherwise the previous install is restored
    and the failure is reported.

    Returns:
        ``_PUBLISHED`` when this process installed the tree, ``_RIVAL`` when
        another publisher's engine is the one now in place.

    Raises:
        MlxcelServerError: when the move failed and no usable engine is left at
            ``dest_root``. A failure of the *first* rename (moving an existing
            tree aside) is deliberately not translated here: it happens before
            anything of ours has moved, the previous tree is untouched, and
            ``download_binary`` wraps it at the public boundary. Only the second
            rename composes the rich "restored / preserved at / installed by
            another process" message.
    """
    aside = dest_root.with_name(f".{dest_root.name}.old-{os.getpid()}-{secrets.token_hex(3)}")
    moved_aside = False
    retained = False
    try:
        try:
            os.replace(dest_root, aside)
            moved_aside = True
        except FileNotFoundError:
            pass
        try:
            os.replace(assembled, dest_root)
        except OSError as exc:
            if exc.errno in _RIVAL_WON_ERRNOS and _await_usable_binary(dest_root):
                # Another provisioner published a runnable engine here.
                return _RIVAL
            # Either a local failure, or the name is held by something that is
            # not a usable engine. Put the previous install back.
            if moved_aside:
                restored = False
                try:
                    os.replace(aside, dest_root)
                    restored = True
                except OSError as restore_exc:
                    # The name is taken. Clear it only when it holds no engine,
                    # so a rival's freshly published tree is never destroyed.
                    if not _usable_binary(dest_root) and dest_root.exists():
                        shutil.rmtree(dest_root, ignore_errors=True)
                        try:
                            os.replace(aside, dest_root)
                            restored = True
                        except OSError:
                            restored = False
                    if not restored and _usable_binary(dest_root):
                        # A rival published during the restore; defer to it.
                        shutil.rmtree(aside, ignore_errors=True)
                        return _RIVAL
                    if not restored:
                        retained = True
                        logger.warning(
                            "mlxcel: could not restore the previous install "
                            "after a failed publish; it was kept at %s",
                            aside,
                        )
                        exc = restore_exc
            # Only tell the caller to delete a directory that exists, and never
            # advise removing one that holds a usable engine: when this process
            # had no tree at dest_root (``moved_aside`` is False) such an engine
            # was put there by another publisher, and deleting it would be
            # destructive advice against someone else's install.
            clear_hint = (
                f" Remove {dest_root} and retry, or install"
                if dest_root.exists() and not _usable_binary(dest_root)
                else " Install"
            )
            if retained:
                suffix = (
                    f" Your previous install was preserved at {aside}; move it back "
                    f"to {dest_root} to recover it."
                )
            elif moved_aside and _usable_binary(dest_root):
                # This call did not publish and its own previous version is back in
                # place: no rival is involved, so this is a local failure to report
                # rather than a deferral. Quiet success would claim a reinstall
                # that never happened.
                suffix = (
                    " The previous install was restored and remains runnable; the "
                    "tree just downloaded was not installed."
                )
            elif _usable_binary(dest_root):
                # No tree of this process's was ever at dest_root (the aside
                # rename found nothing), yet a runnable engine is there now, so
                # another publisher installed it. Saying "the previous install
                # was restored" here would describe a restore that never
                # happened.
                suffix = (
                    f" A usable engine was installed by another process at "
                    f"{dest_root} during this attempt; the tree just downloaded "
                    "was not installed."
                )
            else:
                suffix = ""
            raise MlxcelServerError(
                f"Could not install mlxcel into {dest_root} ({exc}).{clear_hint} "
                f"the engine manually from "
                f"https://github.com/{_RELEASE_REPO}/releases and pass it with "
                f"binary=... or MLXCEL_BIN."
                f"{suffix}"
            ) from exc
        return _PUBLISHED
    finally:
        # Two conditions, and both matter. ``retained`` is the single decision
        # point for anything this call *promised* the caller: when the error says
        # the previous install was preserved at ``aside``, that path must survive,
        # so a later rival publishing into ``dest_root`` cannot license deleting
        # it. The filesystem probe is purely additive and covers the one case a
        # flag cannot: a BaseException (Ctrl-C) raised between the two renames
        # skips every assignment below, so ``retained`` still reads False while
        # the aside holds the only surviving copy. Requiring a usable engine at
        # the canonical path keeps that copy alive, because there the destination
        # is absent.
        if moved_aside and not retained and _usable_binary(dest_root):
            shutil.rmtree(aside, ignore_errors=True)


def _extract_members(zf: zipfile.ZipFile, staging: Path, archive: Path) -> None:
    """Write every plain-relative file member of ``zf`` under ``staging``.

    Raises:
        MlxcelServerError: when a member path is absolute or contains a ``..`` part.
    """
    for info in zf.infolist():
        if info.is_dir():
            continue
        # Validate before the AppleDouble skip: otherwise an entry named like a
        # resource fork but shaped like a traversal (``../../__MACOSX/x``) would
        # be dropped silently and the archive accepted, instead of the archive
        # being rejected as unsafe.
        if not _is_plain_relative(info.filename):
            raise MlxcelServerError(
                f"The release archive {archive.name} contains the unsafe entry "
                f"{info.filename!r}; refusing to extract it. Install the engine "
                "manually and pass it with binary=..."
            )
        if _is_appledouble(info.filename):
            # Finder resource forks written by `ditto --sequesterRsrc`; pure
            # weight in the cache and irrelevant to the engine.
            continue
        target = staging / info.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as source, target.open("wb") as handle:
            shutil.copyfileobj(source, handle)


def _find_staged_binary(staging: Path, archive: Path) -> Path:
    """Return the single extracted entry named ``mlxcel``.

    Raises:
        MlxcelServerError: when there is none, or more than one.
    """
    found = [path for path in staging.rglob(_EXECUTABLE_NAME) if path.is_file()]
    if not found:
        raise MlxcelServerError(
            f"The release archive {archive.name} does not contain an entry "
            f"named {_EXECUTABLE_NAME!r}. The release layout may have "
            "changed; install the engine manually and pass it with binary=..."
        )
    if len(found) > 1:
        names = ", ".join(sorted(str(p.relative_to(staging)) for p in found))
        raise MlxcelServerError(
            f"The release archive {archive.name} contains several entries "
            f"named {_EXECUTABLE_NAME!r} ({names}); refusing to guess which "
            "one is the engine. Install the engine manually and pass it with "
            "binary=..."
        )
    return found[0]


def _is_appledouble(filename: str) -> bool:
    """Whether ``filename`` is a macOS AppleDouble resource-fork sidecar."""
    parts = Path(filename).parts
    if len(parts) > 1 and parts[0] == "__MACOSX":
        return True
    return Path(filename).name.startswith("._")


def _is_plain_relative(filename: str) -> bool:
    """Whether ``filename`` is a relative zip path with no ``..`` part.

    Depth is not capped: the shipped archives nest differently (macOS puts the
    binary at the root, Linux under ``<asset>/bin/``), and traversal safety comes
    from rejecting those components, not from limiting depth.
    """
    parts = Path(filename).parts
    if not parts:
        return False
    # ``pathlib`` normalises ``.`` away, so only ``..`` can survive as a part.
    return not any(part == os.pardir or os.path.isabs(part) for part in parts)


def download_binary(
    version: Optional[str] = None,
    force: bool = False,
    *,
    transport: Optional[httpx.BaseTransport] = None,
) -> str:
    """Download, verify, and cache the engine binary; return its path.

    This is the explicit pre-provisioning entry point (``python -m mlxcel
    install``), for CI or an air-gapped host prepared ahead of time. It does not
    require a model and never launches the server. Automatic provisioning from
    managed mode calls the same function.

    Args:
        version: Release version to fetch; defaults to ``MLXCEL_RELEASE`` then
            the client's pinned release.
        force: Re-download even when the version is already cached.
        transport: Override for the HTTP transport (tests inject an
            ``httpx.MockTransport``).

    Returns:
        Absolute path to the verified, executable binary.

    Raises:
        MlxcelServerError: on an unsupported platform, HTTP failure, checksum
            mismatch, or a malformed archive.
    """
    resolved = _resolve_version(version)
    cached = find_cached_binary(resolved)
    if cached is not None and not force:
        logger.debug("using cached mlxcel %s at %s", resolved, cached)
        return cached

    asset = asset_name()
    url = _ASSET_URL.format(repo=_RELEASE_REPO, version=resolved, asset=asset)
    sha_url = f"{url}.sha256"
    dest = cached_binary_path(resolved)

    # A WARNING, not INFO: the default logging configuration has no handler for
    # this package and a level of WARNING, so an INFO line would make the first
    # run a silent multi-hundred-megabyte pause. This is the one progress line
    # the user is promised, so it has to be visible with no configuration.
    logger.warning("mlxcel: downloading engine %s (%s) from %s", resolved, asset, url)

    try:
        with _new_http_client(transport) as client:
            expected = _parse_sha256(
                _download_bytes(client, sha_url).decode("utf-8", "replace"), asset
            )
            # Only the cache root, not the version directory: creating
            # `dest.parent` before the asset arrives would leave a bare
            # `<version>/bin` behind if the download fails, and a concurrent
            # publisher would then mistake that empty install path for an
            # occupied one. `_extract_archive` creates the version parent once
            # it has a real tree to move in.
            cache_root().mkdir(parents=True, exist_ok=True)
            #
            # The download tempdir must live OUTSIDE the version tree: publishing
            # swaps that whole tree, so a tempdir inside it would be destroyed by
            # a concurrent provisioner of the same version.
            with tempfile.TemporaryDirectory(
                dir=cache_root(), prefix=f".{resolved}.download-"
            ) as tmpdir:
                archive = Path(tmpdir) / asset
                actual = _download_to(client, url, archive)
                if actual != expected:
                    raise MlxcelServerError(
                        f"Checksum mismatch for {asset}: expected {expected}, got "
                        f"{actual}. The download is corrupt or tampered with; "
                        "refusing to run it. Retry, or install the engine manually "
                        "from "
                        f"https://github.com/{_RELEASE_REPO}/releases and pass it "
                        "with binary=... or MLXCEL_BIN."
                    )
                published = _extract_archive(archive, dest.parent.parent)
    except MlxcelError:
        raise
    except Exception as exc:  # never leak a non-Mlxcel exception to the caller
        raise MlxcelServerError(
            f"Provisioning mlxcel {resolved} failed ({exc!r}). Install the engine "
            f"manually from https://github.com/{_RELEASE_REPO}/releases and pass "
            "it with binary=... or MLXCEL_BIN."
        ) from exc

    if published == _RIVAL:
        # Another provisioner published this version while we were extracting;
        # its tree is the current one, so resolve against it rather than the
        # path this process expected to own.
        winner = _await_concurrent_publish(resolved)
        if winner is not None:
            logger.debug("a concurrent provisioner installed mlxcel %s at %s", resolved, winner)
            return winner

    if not os.access(dest, os.X_OK):  # defensive: never hand back a dead path
        # A concurrent provisioner may be mid-publish: the loser of the swap sees
        # the tree briefly renamed aside. Give it a moment to land rather than
        # reporting a half-second window as a provisioning failure.
        winner = _await_concurrent_publish(resolved)
        if winner is not None:
            logger.debug("a concurrent provisioner installed mlxcel %s at %s", resolved, winner)
            return winner
        raise MlxcelServerError(
            f"Provisioned {dest} is not executable; refusing to run it. Remove "
            f"{dest.parent} and retry, or install the engine manually."
        )
    logger.info("provisioned mlxcel %s at %s", resolved, dest)
    return str(dest)


def _await_concurrent_publish(
    version: str, *, attempts: int = 40, delay: float = 0.05
) -> Optional[str]:
    """Return a usable cached binary installed by another provisioner, if it lands.

    Two processes provisioning the same version both stage a complete tree and
    swap it in; the loser can observe the version directory mid-swap, when the
    winner has renamed the old tree aside but not yet moved the new one in. That
    window is milliseconds, so a short bounded poll distinguishes it from a truly
    broken install.
    """
    for _ in range(attempts):
        winner = find_cached_binary(version)
        if winner is not None:
            return winner
        time.sleep(delay)
    return None


def resolve_for_managed_mode(
    binary: Optional[str] = None,
    *,
    auto_download: bool = True,
    transport: Optional[httpx.BaseTransport] = None,
) -> str:
    """Resolve the binary for managed mode, provisioning when nothing is installed.

    Order: ``binary=`` argument, ``MLXCEL_BIN``, ``mlxcel`` on ``PATH``, the
    version-keyed cache, then (only when nothing was found and auto-download is
    allowed) a fresh download. An explicitly installed binary always wins, so
    provisioning stays a fallback.

    Raises:
        MlxcelServerError: when nothing is installed and provisioning is
            disabled, unavailable, or fails.
    """
    explicit = binary or os.environ.get("MLXCEL_BIN")
    if explicit:
        resolved = shutil.which(explicit) or (explicit if os.path.isfile(explicit) else None)
        if resolved:
            return resolved
        raise MlxcelServerError(
            f"mlxcel binary not found at {explicit!r}. Pass a valid path with "
            "binary=..., or set MLXCEL_BIN to one."
        )

    found = shutil.which(_EXECUTABLE_NAME)
    if found:
        return found

    cached = find_cached_binary()
    if cached is not None:
        return cached

    version = _resolve_version(None)
    if _env_disabled():
        raise MlxcelServerError(
            "No mlxcel binary is installed and MLXCEL_NO_DOWNLOAD is set, so "
            "automatic provisioning is disabled. Install the engine (e.g. "
            "'brew install lablup/tap/mlxcel' on macOS arm64, or a release "
            f"asset from https://github.com/{_RELEASE_REPO}/releases), pass it "
            "with binary=..., or unset MLXCEL_NO_DOWNLOAD."
        )
    if not auto_download:
        raise MlxcelServerError(
            "No mlxcel binary is installed and auto_download=False, so automatic "
            "provisioning is disabled. Install the engine, pass it with "
            "binary=..., or allow auto_download."
        )

    logger.info("no mlxcel binary found; provisioning release %s", version)
    return download_binary(version, transport=transport)


__all__ = [
    "asset_name",
    "cache_root",
    "cached_binary_path",
    "clear_cache",
    "download_binary",
    "find_cached_binary",
    "resolve_for_managed_mode",
]
