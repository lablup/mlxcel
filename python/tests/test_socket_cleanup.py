"""Closing a manager removes only a stale socket, and only once it has spawned a child."""

from __future__ import annotations

import errno
import os
import signal
import socket
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, List, Optional, Tuple

import pytest

import mlxcel
from mlxcel._server import ManagedServer

FAKE_SERVER = Path(__file__).resolve().parent / "fake_server.py"

# Children that exit on their own; argv[1] is the socket path. The first never
# binds it, but moves another owner's entry (argv[2]) there once start() has
# found the path free. The second binds it and dies without cleaning up.
EXIT_BEFORE_BIND = "import os, sys; os.rename(sys.argv[2], sys.argv[1]); sys.exit(3)"
BIND_AND_CRASH = """
import os, signal, socket, sys
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(sys.argv[1])
server.listen(1)
os.kill(os.getpid(), signal.SIGKILL)
"""

posix_only = pytest.mark.skipif(sys.platform.startswith("win"), reason="Unix socket lifecycle")


@pytest.mark.skipif(sys.platform.startswith("win"), reason="Unix socket lifecycle")
@pytest.mark.parametrize("path_kind", ["regular", "live_socket"])
@pytest.mark.parametrize("caller", ["manager_close", "sync_constructor", "async_constructor"])
def test_unstarted_manager_preserves_existing_path(path_kind: str, caller: str) -> None:
    # Keep sun_path short even when pytest's own temporary directory is long.
    with tempfile.TemporaryDirectory(prefix="mlxcel-owner-", dir="/tmp") as directory:
        root = Path(directory)
        path = root / "existing.sock"
        live = None
        if path_kind == "regular":
            path.write_text("owned by the test, not the manager")
        else:
            live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            live.bind(str(path))
            live.listen(1)
            live.settimeout(1.0)

        try:
            if caller == "manager_close":
                manager = ManagedServer("unused/model", socket_path=str(path))
                assert manager._proc is None
                manager.close()
                manager.close()  # idempotent, including before start
            else:
                cls = mlxcel.LLM if caller == "sync_constructor" else mlxcel.AsyncLLM
                with pytest.raises(mlxcel.MlxcelServerError, match="binary not found"):
                    cls("unused/model", binary=str(root / "absent-binary"), socket=str(path))

            assert path.exists()
            if live is None:
                assert path.read_text() == "owned by the test, not the manager"
            else:
                # Check the listener is still reachable, not merely its path.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(1.0)
                    client.connect(str(path))
                    accepted, _ = live.accept()
                    accepted.close()
        finally:
            if live is not None:
                live.close()


@pytest.fixture
def root() -> Iterator[Path]:
    # Keep sun_path short even when pytest's own temporary directory is long.
    with tempfile.TemporaryDirectory(prefix="mlxcel-owner-", dir="/tmp") as directory:
        yield Path(directory)


def _bind(path: Path, kind: int = socket.SOCK_STREAM) -> socket.socket:
    bound = socket.socket(socket.AF_UNIX, kind)
    bound.bind(str(path))
    return bound


def _listen(path: Path) -> socket.socket:
    listener = _bind(path)
    listener.listen(8)
    return listener


def _fill_accept_queue(path: Path) -> List[socket.socket]:
    """Connect until the kernel takes no more; return the clients that hold the queue."""
    clients: List[socket.socket] = []
    for _ in range(16):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.setblocking(False)
        clients.append(client)
        try:
            client.connect(str(path))
        except (BlockingIOError, ConnectionRefusedError):
            # EAGAIN on Linux. macOS refuses, as it does for a stale socket.
            return clients
    pytest.fail("the accept queue never filled")


def _create_entry(kind: str, entry: Path) -> List[socket.socket]:
    """Create another owner's entry; return its open sockets, the owner's first."""
    if kind == "live_socket":
        return [_listen(entry)]
    if kind == "full_accept_queue":
        return [_listen(entry), *_fill_accept_queue(entry)]
    if kind == "not_listening_yet":
        # Refused on Linux too, so it covers there what a full queue does on macOS.
        return [_bind(entry)]
    if kind == "datagram_socket":
        return [_bind(entry, socket.SOCK_DGRAM)]
    if kind == "regular":
        entry.write_text("another owner's file")
    elif kind == "directory":
        entry.mkdir()
    else:
        # Following the link would find a socket nobody listens on.
        target = entry.with_name("target.sock")
        _bind(target).close()
        entry.symlink_to(target)
    return []


def _identity(entry: Path) -> Tuple[int, int, int]:
    found = entry.lstat()
    return found.st_dev, found.st_ino, found.st_mode


def _assert_kept(path: Path, before: Tuple[int, int, int], owner: Optional[socket.socket]) -> None:
    assert os.path.lexists(path), "another owner's entry was removed"
    assert _identity(path) == before
    if owner is not None and owner.type == socket.SOCK_STREAM:
        # Check the owner is still reachable, not merely its path. Listening
        # again makes room in a full queue and starts a socket only bound so far.
        owner.listen(16)
        owner.settimeout(5.0)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(5.0)
            client.connect(str(path))
            accepted, _ = owner.accept()
            accepted.close()


def _start_exiting_child(
    path: Path, monkeypatch: pytest.MonkeyPatch, code: int, script: str, *args: str
) -> None:
    """Spawn a child that exits on its own; start() must report that exit and no other error."""
    manager = ManagedServer("unused/model", socket_path=str(path))
    command = [sys.executable, "-c", script, str(path), *args]
    monkeypatch.setattr(manager, "_build_command", lambda: command)
    wait_until_ready = manager._wait_until_ready

    def wait_for_exit_first() -> None:
        # Otherwise a /health request could reach the test's own listener and
        # wait there for an answer.
        assert manager._proc is not None
        manager._proc.wait(timeout=30.0)
        wait_until_ready()

    monkeypatch.setattr(manager, "_wait_until_ready", wait_for_exit_first)
    with pytest.raises(mlxcel.MlxcelServerError, match=f"exited with code {code} before"):
        manager.start()


def _start_fake_server(path: Path, monkeypatch: pytest.MonkeyPatch) -> ManagedServer:
    manager = ManagedServer("unused/model", socket_path=str(path), startup_timeout=30.0)
    command = [sys.executable, str(FAKE_SERVER), "--uds", str(path)]
    monkeypatch.setattr(manager, "_build_command", lambda: command)
    manager.start()
    return manager


def _patch_probe_socket(monkeypatch: pytest.MonkeyPatch, factory: Callable[..., Any]) -> None:
    """Let ``factory`` create the probe's sockets, and nobody else's."""
    stand_in = SimpleNamespace(
        AF_UNIX=socket.AF_UNIX,
        SOCK_DGRAM=socket.SOCK_DGRAM,
        SOCK_STREAM=socket.SOCK_STREAM,
        socket=factory,
    )
    monkeypatch.setattr("mlxcel._server.socket", stand_in)


def _leave_one_descriptor(monkeypatch: pytest.MonkeyPatch, total: Optional[int] = None) -> None:
    """Leave the probe one descriptor, and none once it has created ``total`` sockets.

    A total of 0 fails its first attempt, 1 the one that follows a refusal.
    """
    created: List[socket.socket] = []

    def create(*args: Any) -> socket.socket:
        if len(created) == total or any(probe.fileno() != -1 for probe in created):
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        created.append(socket.socket(*args))
        return created[-1]

    _patch_probe_socket(monkeypatch, create)


@posix_only
@pytest.mark.parametrize(
    "kind",
    [
        "regular",
        "directory",
        "symlink",
        "live_socket",
        "full_accept_queue",
        "not_listening_yet",
        "datagram_socket",
    ],
)
@pytest.mark.parametrize("child", ["exits_before_bind", "loses_its_path_while_running"])
def test_spawned_manager_keeps_another_owners_entry(
    kind: str, child: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    other = root / "other.sock"
    sockets = _create_entry(kind, other)
    before = _identity(other)
    try:
        if child == "exits_before_bind":
            _start_exiting_child(path, monkeypatch, 3, EXIT_BEFORE_BIND, str(other))
        else:
            manager = _start_fake_server(path, monkeypatch)
            path.rename(root / "child.sock")
            other.rename(path)
            manager.close()
            assert manager._proc is not None and manager._proc.poll() is not None
        _assert_kept(path, before, sockets[0] if sockets else None)
    finally:
        for opened in sockets:
            opened.close()


@posix_only
def test_close_does_not_queue_a_connection_on_a_replacement_listener(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    other = root / "other.sock"
    with _bind(other) as owner:
        owner.listen(1)
        owner.setblocking(False)
        _start_exiting_child(path, monkeypatch, 3, EXIT_BEFORE_BIND, str(other))
        with pytest.raises(BlockingIOError):
            conn, _ = owner.accept()
            conn.close()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(2)
            client.connect(str(path))
            conn, _ = owner.accept()
            conn.close()


@posix_only
@pytest.mark.parametrize("crash", ["during_startup", "while_serving"])
def test_stale_socket_of_a_crashed_child_is_removed(
    crash: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    if crash == "during_startup":
        # The exit code shows the child got past its bind before it died.
        _start_exiting_child(path, monkeypatch, -signal.SIGKILL, BIND_AND_CRASH)
    else:
        manager = _start_fake_server(path, monkeypatch)
        assert manager._proc is not None
        manager._proc.kill()
        manager._proc.wait(timeout=30.0)
        assert stat.S_ISSOCK(path.lstat().st_mode), "the crash left nothing to clean up"
        manager.close()
    assert not os.path.lexists(path), "the stale socket was left behind"


@posix_only
@pytest.mark.parametrize("phase", ["start", "close", "close_after_stream"])
def test_entry_that_replaces_the_socket_during_the_probe_is_kept(
    phase: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    other = root / "other.sock"
    probed = root / "probed.sock"
    # Shutdown probes in the opposite order. Exercise the identity
    # check between attempts and the one just before removal.
    replace_after = socket.SOCK_STREAM if phase == "close_after_stream" else socket.SOCK_DGRAM

    class ReplacedDuringProbe(socket.socket):
        def connect(self, address: Any) -> None:
            try:
                super().connect(address)
            finally:
                if self.type == replace_after:
                    # Moved, not unlinked, so that its inode number stays taken.
                    path.rename(probed)
                    other.rename(path)

    _patch_probe_socket(monkeypatch, ReplacedDuringProbe)
    with _listen(other) as owner:
        before = _identity(other)
        if phase == "start":
            _bind(path).close()
            manager = ManagedServer("unused/model", binary=sys.executable, socket_path=str(path))
            with pytest.raises(mlxcel.MlxcelServerError, match="while it was being checked"):
                manager.start()
            assert manager._proc is None, "a child was started on another owner's path"
        else:
            _start_exiting_child(path, monkeypatch, -signal.SIGKILL, BIND_AND_CRASH)
        assert stat.S_ISSOCK(probed.lstat().st_mode), "the stale socket was never probed"
        owner.setblocking(False)
        with pytest.raises(BlockingIOError):
            conn, _ = owner.accept()
            conn.close()
        _assert_kept(path, before, owner)


@posix_only
@pytest.mark.parametrize("phase", ["start", "close"])
def test_socket_that_is_out_of_reach_during_the_probe_is_kept(
    phase: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = root / "run"
    directory.mkdir()
    path = directory / "server.sock"
    other = root / "other.sock"
    moved = root / "moved"
    missed: List[Any] = []

    class OutOfReachDuringProbe(socket.socket):
        def connect(self, address: Any) -> None:
            if self.type != socket.SOCK_DGRAM:
                super().connect(address)
                return
            # The directory is back before the path is looked
            # at again, and the socket keeps its inode number and change time.
            directory.rename(moved)
            try:
                super().connect(address)
            except FileNotFoundError:
                missed.append(address)
                raise
            finally:
                moved.rename(directory)

    _patch_probe_socket(monkeypatch, OutOfReachDuringProbe)
    # Not listening yet, so every system refuses the attempt before the last.
    with _bind(other) as owner:
        before = _identity(other)
        if phase == "start":
            other.rename(path)
            manager = ManagedServer("unused/model", binary=sys.executable, socket_path=str(path))
            with pytest.raises(mlxcel.MlxcelServerError, match="Cannot tell whether"):
                manager.start()
            assert manager._proc is None, "a child was started on another owner's path"
        else:
            _start_exiting_child(path, monkeypatch, 3, EXIT_BEFORE_BIND, str(other))
        assert missed, "the path was never missing during a probe"
        _assert_kept(path, before, owner)


@posix_only
@pytest.mark.parametrize("code", [errno.EACCES, errno.EAGAIN])
def test_failed_datagram_probe_preserves_the_cause(
    code: int, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    failure = OSError(code, os.strerror(code))

    class FailedDatagramProbe(socket.socket):
        def connect(self, address: Any) -> None:
            if self.type == socket.SOCK_DGRAM:
                raise failure
            super().connect(address)

    _patch_probe_socket(monkeypatch, FailedDatagramProbe)
    with _bind(path) as owner:
        before = _identity(path)
        manager = ManagedServer("unused/model", binary=sys.executable, socket_path=str(path))
        with pytest.raises(mlxcel.MlxcelServerError, match="Cannot tell whether") as caught:
            manager.start()
        assert caught.value.__cause__ is failure
        assert manager._proc is None
        _assert_kept(path, before, owner)


@posix_only
def test_path_that_cannot_be_inspected_after_the_probe_stops_the_start(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.geteuid() == 0:
        pytest.skip("only a non-root POSIX uid is denied by mode 000")
    directory = root / "run"
    directory.mkdir()
    path = directory / "server.sock"

    class BlockedAfterProbe(socket.socket):
        def connect(self, address: Any) -> None:
            # The directory moves away with the socket, so the attempt finds
            # nothing, and one without search permission takes its place.
            directory.rename(root / "moved")
            try:
                super().connect(address)
            finally:
                directory.mkdir(mode=0)

    _patch_probe_socket(monkeypatch, BlockedAfterProbe)
    with _listen(path):
        manager = ManagedServer("unused/model", binary=sys.executable, socket_path=str(path))
        with pytest.raises(mlxcel.MlxcelServerError, match="Cannot tell whether") as caught:
            manager.start()
    assert isinstance(caught.value.__cause__, PermissionError)
    assert manager._proc is None, "a child was started on a path nobody could inspect"


@posix_only
def test_leftover_removed_during_the_probe_does_not_stop_the_start(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    _bind(path).close()

    class RemovedDuringProbe(socket.socket):
        def connect(self, address: Any) -> None:
            if self.type == socket.SOCK_DGRAM:
                path.unlink()
            super().connect(address)

    _patch_probe_socket(monkeypatch, RemovedDuringProbe)
    # The exit code shows the child was started and could bind the path.
    _start_exiting_child(path, monkeypatch, -signal.SIGKILL, BIND_AND_CRASH)


@posix_only
@pytest.mark.parametrize("total", [0, 1])
def test_failed_probe_does_not_mask_the_start_error(
    total: int, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    _leave_one_descriptor(monkeypatch, total)
    _start_exiting_child(path, monkeypatch, -signal.SIGKILL, BIND_AND_CRASH)
    assert stat.S_ISSOCK(path.lstat().st_mode), "a socket nobody could probe was removed"


@posix_only
@pytest.mark.parametrize("total", [0, 1])
def test_failed_probe_stops_the_start(
    total: int, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    _bind(path).close()
    _leave_one_descriptor(monkeypatch, total)
    manager = ManagedServer("unused/model", binary=sys.executable, socket_path=str(path))
    with pytest.raises(mlxcel.MlxcelServerError, match="Cannot tell whether"):
        manager.start()
    assert manager._proc is None, "a child was started on a path nobody could check"
    assert stat.S_ISSOCK(path.lstat().st_mode), "a socket nobody could probe was removed"


@posix_only
def test_one_free_descriptor_is_enough_to_probe(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "server.sock"
    _bind(path).close()
    _leave_one_descriptor(monkeypatch)
    # The child can bind only if start() removed the leftover, and close() then
    # has to remove the socket that the crash leaves behind.
    _start_exiting_child(path, monkeypatch, -signal.SIGKILL, BIND_AND_CRASH)
    assert not os.path.lexists(path), "the stale socket was left behind"
