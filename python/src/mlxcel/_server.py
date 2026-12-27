"""Lifecycle management for a local ``mlxcel serve`` subprocess.

``ManagedServer`` discovers the binary, picks a transport (Unix domain socket on
POSIX, TCP elsewhere or on request), spawns the server, waits until ``/health``
reports ready, forwards the server's stderr to the ``mlxcel.server`` logger, and
shuts the process down cleanly. The server loads and warms up the model *before*
it binds its listener, so a first-run weight download can keep the socket
unavailable for minutes; readiness is therefore driven by polling ``/health``
with a generous timeout while watching the child process for an early exit.
"""

from __future__ import annotations

import atexit
import errno
import logging
import os
import secrets
import socket
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Deque, List, Optional

import httpx

from ._provision import resolve_for_managed_mode
from .errors import MlxcelServerError, MlxcelTimeoutError

logger = logging.getLogger("mlxcel.server")

# Conservative Unix domain socket path limit. The kernel struct sun_path is
# 104 bytes on macOS and 108 on Linux; 100 leaves headroom for the trailing NUL
# and keeps a single rule across platforms.
_MAX_SOCKET_PATH = 100

# Number of trailing stderr lines retained for crash/error reporting.
_STDERR_TAIL_LINES = 50

_IS_WINDOWS = sys.platform.startswith("win")


def _free_tcp_port() -> int:
    """Bind an ephemeral TCP port, then release it so the child can claim it.

    There is an unavoidable race between releasing the port and the child
    rebinding it, but it is small for a local single-launch flow.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _same_entry(before: os.stat_result, after: os.stat_result) -> bool:
    """Whether two ``lstat`` results describe the same file, unchanged in between.

    The inode number alone does not tell: a filesystem may give a new file the
    number an unlink just freed. So the type and the change time must match too.
    """
    return (
        os.path.samestat(before, after)
        and before.st_mode == after.st_mode
        and before.st_ctime_ns == after.st_ctime_ns
    )


def _is_held_open(path: str) -> bool:
    """Whether a process still has the stream socket at ``path`` open.

    A refused stream connect does not rule that out: macOS also refuses while a
    listener's accept queue is full, and every system does before ``listen``. A
    datagram connect requests no connection, so neither matters to it. An open
    stream socket answers it with a type mismatch (EPROTOTYPE); it is refused
    only when no socket is left at the path. Failing to create the probe says
    nothing either way, and neither does a missing path: the socket may have been
    moved along with its directory. Those errors are left to the caller.
    """
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as probe:
        probe.setblocking(False)
        try:
            probe.connect(path)
        except ConnectionRefusedError:
            return False
        except OSError as exc:
            if exc.errno != errno.EPROTOTYPE:
                raise
    return True


def _stream_refused(path: str) -> bool:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.setblocking(False)
        try:
            probe.connect(path)
        except ConnectionRefusedError:
            return True
        except BlockingIOError:
            # A full stream accept queue means the listener is there.
            pass
    return False


def _clear_stale_socket(path: str, *, closing: bool = False) -> None:
    """Remove a socket nobody listens on; refuse any other existing entry.

    A socket file outlives the process that bound it, so a leftover from a
    crashed server is removed. Two things are left alone, with an error that
    stops a start and that a close only logs: an entry that is not a socket (a
    regular file, a directory, a symlink), and a socket that still has a
    listener, which would otherwise keep running with its path taken away.

    Both non-blocking probes must agree. Only "connection
    refused" reads as nobody there. A connection that is accepted or queued, or
    a full accept queue (EAGAIN on Linux), means a listener; any other error (no
    permission to connect, a socket of another type, a path missing only during
    the attempt, no descriptor left for it) leaves the question open, and the
    socket is not removed on a guess. macOS answers "connection refused" for a
    full accept queue too, so a refusal only counts once :func:`_is_held_open`
    finds no open socket there either.

    An entry that is no longer the one inspected before the attempt is left
    alone as well. Comparing it and removing it are still two steps, so this is
    not a lock against another process replacing the path in between.
    """
    try:
        observed = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise MlxcelServerError(f"Cannot inspect Unix socket path {path!r}: {exc}") from exc
    if not stat.S_ISSOCK(observed.st_mode):
        raise MlxcelServerError(
            f"Unix socket path {path!r} exists and is not a socket; it is left as it is. "
            "Remove it or pass another socket=... path."
        )

    stale = False
    unknown: Optional[OSError] = None
    try:
        if closing:
            # A stream probe can take the last slot in a replacement
            # listener's accept queue. Check without queuing a connection
            # first, and only confirm a refusal on the same entry.
            stale = (
                not _is_held_open(path)
                and _same_entry(observed, os.lstat(path))
                and _stream_refused(path)
            )
        else:
            # Preserve the startup diagnostics for non-stream sockets.
            stale = _stream_refused(path) and not _is_held_open(path)
    except FileNotFoundError as exc:
        # The path was missing during an attempt, which does not show that the
        # socket is closed. A start goes on only if the path is still missing.
        # If it is back, or cannot be inspected, the socket stays and a start
        # stops here: the server could remove it after one refused connection.
        try:
            os.lstat(path)
        except FileNotFoundError:
            return
        except OSError as inspect_exc:
            unknown = inspect_exc
        else:
            unknown = exc
    except OSError as exc:
        # Also reached when the socket for either attempt cannot be created.
        unknown = exc
    if unknown is not None:
        raise MlxcelServerError(
            f"Cannot tell whether Unix socket {path!r} is still in use ({unknown}); it is left "
            "as it is. Remove it or pass another socket=... path."
        ) from unknown
    if not stale:
        raise MlxcelServerError(
            f"Unix socket path {path!r} is in use by a running listener; it is left as it is. "
            "Stop that server, pass another socket=... path, or connect to it by passing "
            "socket=... without a model."
        )

    try:
        if not _same_entry(observed, os.lstat(path)):
            raise MlxcelServerError(
                f"Unix socket path {path!r} changed while it was being checked; it is left as it "
                "is. Try again or pass another socket=... path."
            )
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise MlxcelServerError(f"Cannot remove stale Unix socket {path!r}: {exc}") from exc


def _default_socket_path() -> str:
    """A short, unique Unix socket path under ``/tmp``.

    ``/tmp`` is used deliberately rather than ``tempfile.gettempdir()``: on
    macOS the latter resolves to a long ``/var/folders/...`` path that can blow
    past the sun_path limit.
    """
    return f"/tmp/mlxcel-{os.getpid()}-{secrets.token_hex(3)}.sock"


class ManagedServer:
    """Spawn and supervise a local ``mlxcel serve`` process.

    Either a Unix domain socket (default on POSIX) or TCP is used. After
    construction, call :meth:`start` to launch and block until ready, then read
    :attr:`base_url`, :attr:`uds_path`, and :attr:`api_key` to build a client.
    """

    def __init__(
        self,
        model: str,
        *,
        binary: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        socket_path: Optional[str] = None,
        api_key: Optional[str] = None,
        ctx_size: Optional[int] = None,
        n_predict: Optional[int] = None,
        alias: Optional[str] = None,
        warmup: Optional[bool] = None,
        extra_args: Optional[List[str]] = None,
        startup_timeout: float = 600.0,
        shutdown_grace: float = 5.0,
        auto_download: bool = True,
    ) -> None:
        self.model = model
        self._binary_arg = binary
        self._auto_download = auto_download
        self.api_key = api_key
        self._ctx_size = ctx_size
        self._n_predict = n_predict
        self._alias = alias
        self._warmup = warmup
        self._extra_args = list(extra_args or [])
        self._startup_timeout = startup_timeout
        self._shutdown_grace = shutdown_grace

        self._proc: Optional[subprocess.Popen[str]] = None
        self._log_thread: Optional[threading.Thread] = None
        self._stderr_tail: Deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._closed = False
        self._atexit_registered = False

        # Transport resolution. TCP is forced on Windows or when host/port given.
        self.uds_path: Optional[str] = None
        self.host: Optional[str] = None
        self.port: Optional[int] = None

        use_tcp = _IS_WINDOWS or host is not None or port is not None
        if use_tcp:
            self.host = host or "127.0.0.1"
            # Resolve zero before spawning so the client knows which port to probe.
            self.port = _free_tcp_port() if port is None or port == 0 else port
        else:
            path = socket_path or _default_socket_path()
            path_bytes = len(os.fsencode(path))
            if path_bytes > _MAX_SOCKET_PATH:
                raise MlxcelServerError(
                    f"Unix socket path is too long ({path_bytes} > {_MAX_SOCKET_PATH} bytes): "
                    f"{path!r}. Pass a shorter socket=... path (e.g. under /tmp)."
                )
            self.uds_path = path

    @property
    def _http_origin(self) -> str:
        """HTTP origin, bracketing IPv6 literals without altering the bind host."""
        if self.uds_path is not None:
            return "http://mlxcel"
        assert self.host is not None and self.port is not None
        host = self.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.port}"

    @property
    def base_url(self) -> str:
        """OpenAI base URL (with the ``/v1`` suffix) for this transport.

        For a Unix socket the host portion is a placeholder; the actual routing
        happens through the httpx ``uds`` transport.
        """
        return f"{self._http_origin}/v1"

    @property
    def _health_url(self) -> str:
        return f"{self._http_origin}/health"

    def _build_command(self) -> List[str]:
        """Build the ``mlxcel serve`` argv.

        The API key is intentionally NOT placed on the command line: argv is
        world-readable via ``ps`` / ``/proc/<pid>/cmdline`` on multi-user hosts.
        It is passed to the child through the ``LLAMA_API_KEY`` environment
        variable in :meth:`start` instead.
        """
        binary = resolve_for_managed_mode(self._binary_arg, auto_download=self._auto_download)
        cmd: List[str] = [binary, "serve", "-m", self.model]

        if self.uds_path is not None:
            # UDS mode: --port 0 and --host reinterpreted as the socket path.
            cmd += ["--host", self.uds_path, "--port", "0"]
        else:
            assert self.host is not None and self.port is not None
            cmd += ["--host", self.host, "--port", str(self.port)]

        if self._ctx_size is not None:
            cmd += ["--ctx-size", str(self._ctx_size)]
        if self._n_predict is not None:
            cmd += ["--n-predict", str(self._n_predict)]
        if self._alias is not None:
            cmd += ["-a", self._alias]
        if self._warmup is True:
            cmd += ["--warmup"]
        elif self._warmup is False:
            cmd += ["--no-warmup"]
        cmd += self._extra_args
        return cmd

    def start(self) -> None:
        """Spawn the server and block until ``/health`` returns HTTP 200.

        Raises:
            MlxcelServerError: if the binary cannot be found, the process exits
                before becoming ready, or another launch failure occurs.
            MlxcelTimeoutError: if readiness is not reached within
                ``startup_timeout``.
        """
        if self._proc is not None:
            raise MlxcelServerError("Server already started.")

        cmd = self._build_command()
        # Safe to log: the API key is passed via the environment, not argv.
        logger.debug("Launching mlxcel server: %s", " ".join(cmd))

        # Pass the API key through the environment so it never appears in argv
        # (visible via ps / /proc/<pid>/cmdline) or in the launch log above.
        env = os.environ.copy()
        if self.api_key:
            env["LLAMA_API_KEY"] = self.api_key

        # Remove a stale socket file so bind does not fail on EADDRINUSE, and
        # refuse to start over anything else that is already at the path.
        if self.uds_path is not None:
            _clear_stale_socket(self.uds_path)

        try:
            self._proc = subprocess.Popen(  # noqa: S603 - command built from trusted args
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                # A byte the locale cannot decode must not raise: that ends log
                # forwarding, and the child blocks once the unread pipe is full.
                errors="replace",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            raise MlxcelServerError(f"Failed to launch mlxcel server: {exc}") from exc

        self._start_log_forwarding()
        self._register_atexit()

        try:
            self._wait_until_ready()
        except BaseException:
            # Any failure (including KeyboardInterrupt) during startup must not
            # leak the child process.
            self.close()
            raise

    def _start_log_forwarding(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stderr is not None
        stderr = proc.stderr

        def _pump() -> None:
            try:
                for raw in stderr:
                    line = raw.rstrip("\n")
                    self._stderr_tail.append(line)
                    logger.info("%s", line)
            except (ValueError, OSError):
                # Pipe closed during shutdown; expected, never raise.
                return

        thread = threading.Thread(target=_pump, name="mlxcel-server-logs", daemon=True)
        thread.start()
        self._log_thread = thread

    def _stderr_snapshot(self) -> str:
        return "\n".join(self._stderr_tail)

    def _make_probe_client(self) -> httpx.Client:
        if self.uds_path is not None:
            transport = httpx.HTTPTransport(uds=self.uds_path)
            return httpx.Client(transport=transport, timeout=5.0)
        # Readiness must come from the spawned server, not an environment proxy.
        return httpx.Client(timeout=5.0, trust_env=False)

    def _wait_until_ready(self) -> None:
        proc = self._proc
        assert proc is not None
        deadline = time.monotonic() + self._startup_timeout
        backoff = 0.05
        url = self._health_url

        with self._make_probe_client() as client:
            while True:
                exit_code = proc.poll()
                if exit_code is not None:
                    raise MlxcelServerError(
                        f"mlxcel server exited with code {exit_code} before becoming ready.",
                        stderr=self._stderr_snapshot(),
                    )

                remaining = deadline - time.monotonic()
                if remaining > 0:
                    # A slow /health request must not use the full five-second
                    # probe timeout when less startup budget remains.
                    ready = self._probe_once(client, url, timeout=min(5.0, remaining))
                    remaining = deadline - time.monotonic()
                    if ready and remaining > 0:
                        return

                if remaining <= 0:
                    raise MlxcelTimeoutError(
                        f"mlxcel server did not become ready within {self._startup_timeout:.0f}s.",
                        stderr=self._stderr_snapshot(),
                    )

                time.sleep(min(backoff, remaining))
                backoff = min(backoff * 1.5, 1.0)

    @staticmethod
    def _probe_once(client: httpx.Client, url: str, *, timeout: float = 5.0) -> bool:
        """Return True once ``/health`` answers HTTP 200.

        Connection errors (socket file not yet present, connection refused),
        transient probe timeouts, a connection dropped before a response (a
        child that exits mid-request: macOS reports it as a protocol error,
        Linux as a read error) and HTTP 503 (loading / no slot) are treated as
        "still starting"; the caller's liveness check then reports a dead child
        as ``MlxcelServerError``. The caller enforces the overall startup
        deadline and caps the per-phase HTTP timeout to its budget.
        """
        try:
            resp = client.get(url, timeout=timeout)
        except (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.ReadError,
            httpx.RemoteProtocolError,
        ):
            return False
        if resp.status_code == 200:
            return True
        if resp.status_code == 503:
            return False
        # Any other status is unexpected for /health; keep polling rather than
        # failing hard, the next iteration's process-liveness check will catch a
        # dead server.
        return False

    def ensure_alive(self) -> None:
        """Raise if the supervised process has died.

        Call before delegating work so a crashed server surfaces a clear
        ``MlxcelServerError`` (with stderr context) instead of an opaque
        connection error.
        """
        proc = self._proc
        if proc is None:
            raise MlxcelServerError("Server is not running.")
        exit_code = proc.poll()
        if exit_code is not None:
            raise MlxcelServerError(
                f"mlxcel server has exited with code {exit_code}.",
                stderr=self._stderr_snapshot(),
            )

    def close(self) -> None:
        """Terminate the process (SIGTERM, then SIGKILL) and clean up the socket."""
        if self._closed:
            return
        self._closed = True

        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=self._shutdown_grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=self._shutdown_grace)
                except subprocess.TimeoutExpired:
                    logger.warning("mlxcel server did not exit after SIGKILL.")

        if self._log_thread is not None and self._log_thread.is_alive():
            self._log_thread.join(timeout=1.0)

        # Before a child is spawned (for example, binary discovery failed),
        # this manager has not created a socket and must not unlink that path.
        # Even after a spawn the entry can be another owner's: the child may
        # have exited before its bind, or its socket may have been replaced. So
        # only a stale socket is removed. A refusal is logged, not raised, to
        # keep the error that start() is reporting when it calls this.
        if proc is not None and self.uds_path is not None:
            try:
                _clear_stale_socket(self.uds_path, closing=True)
            except (MlxcelServerError, OSError) as exc:
                logger.debug("Left Unix socket path %r in place: %s", self.uds_path, exc)

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True

    def __del__(self) -> None:
        # Best-effort cleanup for a leaked handle. Interpreter shutdown may have
        # already torn down modules, so swallow everything.
        try:
            self.close()
        except Exception:
            pass


__all__ = ["ManagedServer"]
