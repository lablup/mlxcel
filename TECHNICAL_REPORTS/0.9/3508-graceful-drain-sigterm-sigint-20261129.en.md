# Technical Report: PR #3508 - Drain gracefully on SIGTERM and SIGINT

**Date**: 2026-11-29
**Status**: Merged as `42a391c6b` (closes #3483; part of epic #3488). 19 files, +1552 / -82. Validated on M1 Ultra before merge; Linux CUDA was not validated at merge time (see Section 4)
**Languages**: Rust
**Risk Level**: Low

## Executive Summary

`mlxcel-server` and `mlxcel serve` now stop on SIGTERM and SIGINT through a bounded graceful drain, join their model workers and exit 0. Before this PR a container's PID 1 ignored both signals until SIGKILL, and outside a container SIGTERM killed the process mid-request with exit 143. The drain window is set by `--shutdown-timeout <SECONDS>` or `MLXCEL_SHUTDOWN_TIMEOUT`, default `30`, where `0` means no drain. Exit code is 0 after a full drain and after a drain that hit the timeout, and 1 on a second signal. The Docker image (#3484) and the Helm chart (#3486) of epic #3488 depend on this contract.

## 1. Problem Statement

A process running as PID 1 in a container has no default signal disposition for SIGTERM and SIGINT: the kernel drops signals that PID 1 has not installed a handler for. `mlxcel-server` installed none, so `docker stop` and a Kubernetes pod termination always waited out the grace period and ended in SIGKILL, cutting in-flight requests and SSE streams. Outside a container the default disposition applied, so SIGTERM ended the process immediately with exit 143 and no `[DONE]` on open streams. Router mode had its own `ctrl_c()` arm and handled only SIGINT. A rolling update of the chart therefore could not finish a request that was in progress when the pod was asked to stop.

## 2. Change Summary

| File | Change |
|---|---|
| `src/server/shutdown.rs` (new, +399) | Signal handler installed at the top of `start_server`. The first SIGTERM or SIGINT is latched in a `CancellationToken`; a second one logs `second shutdown signal (...); exiting without drain` and calls `_exit(1)`, which skips the static destructors behind #2738. `unless_shutdown` races pipeline bring-up waits against the latch. `SocketIdentity` and `remove_own_socket` record device, inode and change time at bind and unlink only a matching socket. If the SIGTERM handler cannot be installed, the error is logged and the server runs with SIGINT only. |
| `src/server/listen.rs` | `serve` takes `shutdown` and `drain` in `ServeOptions`. On shutdown it stops accepting, calls hyper's `graceful_shutdown` on every live connection (idle keep-alive connections close at once, in-flight responses including SSE finish), and aborts connections still open at the deadline with `shutdown: drain timeout after N s, aborting M connection(s)`. Connections are tracked in a `JoinSet`; each connection waits on a child token of the drain token. A TLS handshake runs inside the tracked task. |
| `src/server/router_server.rs` | The `ctrl_c()` arm is removed. `serve_http` owns the signal, and `shutdown_all(ROUTER_SHUTDOWN_TIMEOUT)` runs after it returns. |
| `src/server/startup.rs` | A signal during coordinator discovery or a `--pp-peer` waiting for its assignment ends startup with exit 0 before any model loads. A signal during model load or warmup is kept: the listener logs `shutdown requested before the listener was bound; not serving` and the process exits 0 through the worker join. |
| `src/bin/mlx_server.rs`, `src/main.rs`, `src/server/cli_input.rs`, `src/server/transport.rs` | `--shutdown-timeout` with `env = "MLXCEL_SHUTDOWN_TIMEOUT"` and `DEFAULT_SHUTDOWN_TIMEOUT_SECS` on both binaries. |
| `src/server/listen_shutdown_tests.rs` (new), `src/server/shutdown_tests.rs` (new), `tests/server_graceful_shutdown.rs` (new, +484) | Socket-level drain tests and process-level tests against real binaries (Section 4). |
| `docs/server-features.md`, `docs/environment-variables.md` | Shutdown behavior, exit codes, the timeout flag and variable, and the `/v1/realtime` limitation. |

Commits: `811561a87` (main change), `f8a479ac7` (end pipeline bring-up on a signal and keep a peer's socket), `0090482c2` (unlink the socket before closing it and use child drain tokens).

## 3. Technical Decisions

- **Latch the first signal at the very start.** Installing the handler at the top of `start_server`, before model load, means a SIGTERM during a long load is not lost and not fatal. The process finishes the load, does not serve, and exits 0. The alternative of installing it when the listener binds would leave a window where PID 1 still ignores the signal.
- **`JoinSet` instead of tokio-util's `TaskTracker`.** `JoinSet` can `abort_all` at the deadline and needs no tokio-util `rt` feature. `TaskTracker` can wait for tasks but cannot abort them.
- **Router mode: remove the signal arm instead of replacing it.** Racing a signal future against `serve_http` would drop `serve_http` mid-drain. Moving signal ownership into `serve_http` lets the drain finish before `shutdown_all` runs.
- **Child tokens per connection.** The security review noted that every connection selecting on one shared token takes that token's `Notify` waiter mutex on each IO wake (every SSE chunk). Each connection now waits on `graceful.child_token()`, so the shared lock is taken only when a child is created and dropped. Contention was not measured; the change follows from reading tokio's `Notify` implementation.
- **Unlink the Unix socket before closing the listener, only if it is ours.** The implementation review found that cleanup could delete a replacement server's socket. The identity check (device, inode, ctime captured at bind) fixes that case, and doing the check and unlink while the listener is still bound closes the check-to-unlink race the security review raised: while the socket is live, another process's `bind_unix` refuses the path.
- **`_exit(1)` on the second signal.** A second signal means the operator wants the process gone now. `_exit` skips static destructors, which avoids the static-destructor problem tracked in #2738 (a pure virtual call at process exit).

## 4. Verification

Before merge, on M1 Ultra with `qwen3-1.7b-4bit`:

- `cargo test --release --lib -- server::listen:: server::shutdown::`: 38 passed, including 8 new socket-level drain tests (idle, silent client, keep-alive, in-flight SSE, deadline abort, zero drain, pre-bind cancel, Unix socket removal), `ConnectionDrain` tests and socket identity tests.
- `cargo test --release --test server_graceful_shutdown`: 8 passed against real `mlxcel-server` and `mlxcel serve` processes (idle SIGTERM, a stream finishing with `[DONE]`, `--shutdown-timeout 2` abort, SIGINT, second signal exits 1, router mode, `mlxcel serve`, Unix socket removal). The test fell back to `qwen3-1.7b-4bit` because the `qwen3-0.6b-4bit` link on that host was dangling, and `server_exit_joins_worker` skipped for the same reason.
- clippy `-D warnings` on `--lib --tests --bins` with `metal,accelerate`, `cargo fmt --check`, and the env-var, native-env, llama-compat and cross-repo-reference checkers.
- Manual single runs, `kill -<SIG>` then wait:

| Binary | Case | Exit | Signal to exit | Client |
|---|---|---|---|---|
| this PR | idle SIGTERM (3 runs) | 0 | 0.15 to 0.16 s | |
| this PR | idle SIGINT | 0 | 0.15 s | |
| this PR | SIGTERM mid-stream (64 tokens) | 0 | 0.97 s | `[DONE]` received |
| this PR | SIGINT mid-stream | 0 | 0.61 s | `[DONE]` received |
| this PR | SIGTERM, `--shutdown-timeout 2 --ignore-eos`, 30k-token stream | 0 | 2.21 s | aborted, 1 connection logged |
| this PR | SIGTERM 1.5 s into an 11B load | 0 | after load, not serving | |
| pre-change build | idle SIGTERM | 143 | 0.16 s | |
| pre-change build | SIGTERM mid-stream | 143 | 0.15 s | stream cut, no `[DONE]` |

Linux CUDA: the PR body lists it as "not possible on this host and still open". The first CUDA run of `tests/server_graceful_shutdown.rs` on GB10 passed 7 of 8 tests; the one failure came from a port-bind race, and the PR was merged before a re-run. A later re-run on GB10 passed 8 of 8, three times in a row. These GB10 results are not recorded in the PR or its comments. The test file is unchanged since the merge (as of `9ca904807`); it picks a port by binding a probe listener on `127.0.0.1:0` and releasing it (`free_port`), so another process can take the port before the server binds it, and the race may recur.

## 5. Open Items and Risks

- **Long model load with an early bind.** If a signal arrives during a model load longer than `WORKER_EXIT_TIMEOUT` (120 s) on a path that binds before the load finishes, the process exits through the existing worker-join timeout error, which is non-zero. No test signals during load. Known and left unchanged.
- **`/v1/realtime` WebSockets are not drained.** An upgraded connection has left hyper's connection, so it is cut at process exit. Documented.
- **`resolve_distributed_startup` waits** are not raced against the latch; each is bounded by a 5 s timeout.
- **Slow TLS clients.** A client that opens TCP and never sends a ClientHello, or trickles headers, keeps the drain waiting until the deadline. Bounded by `--shutdown-timeout`.
- **HTTP/2 stream tasks** are spawned through `TokioExecutor`, outside the `JoinSet`, so `abort_all` does not cancel them directly. They end when their connection is dropped.
- **chmod or chown on the socket after bind** changes its ctime, so cleanup leaves it in place and logs that it belongs to another server. This fails safe, but the log message is misleading.
- **Second signal with `--threads-http 1`.** `_exit(1)` depends on the runtime polling the listener task; a blocked single HTTP worker could delay it. With the default worker count this does not occur.
- **Fatal accept error.** With no signal, a fatal accept error now waits up to `--shutdown-timeout` for live connections before returning.
- **Integration tests skip** when neither `qwen3-0.6b-4bit` nor `qwen3-1.7b-4bit` resolves.

## 6. Learning Points

- PID 1 in a Linux PID namespace gets no default action for signals it has not handled. A server meant for containers must install SIGTERM handling itself, or run under an init such as `tini`.
- Graceful shutdown has two halves: stop accepting, then let live connections finish under a deadline. hyper's `graceful_shutdown` handles the second half per connection; the server still has to track connections so it can abort the remainder.
- Do not race a signal future against a function that is itself draining. Hand the signal to that function instead.
- Removing a Unix socket at shutdown is a shared-path operation. Check identity, and do it while the socket is still bound, so a replacement server cannot be harmed.
