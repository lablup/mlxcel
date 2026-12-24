# 기술 보고서: PR #3508 - SIGTERM과 SIGINT에서 graceful drain 수행

**작성일**: 2026-11-29
**상태**: `42a391c6b`로 머지됨(closes #3483, 에픽 #3488의 일부). 19개 파일, +1552 / -82. 머지 전 M1 Ultra에서 검증했으며, 머지 시점에 Linux CUDA는 검증되지 않았음(4절 참고)
**언어**: Rust
**위험도**: 낮음

## 요약

`mlxcel-server`와 `mlxcel serve`는 이제 SIGTERM과 SIGINT를 받으면 시간 제한이 있는 graceful drain을 거쳐 model worker를 join하고 exit 0으로 종료한다. 이 PR 이전에는 컨테이너의 PID 1이 SIGKILL이 올 때까지 두 신호를 모두 무시했고, 컨테이너 밖에서는 SIGTERM이 요청 도중에 프로세스를 exit 143으로 종료시켰다. drain 시간은 `--shutdown-timeout <SECONDS>` 또는 `MLXCEL_SHUTDOWN_TIMEOUT`으로 정하며 기본값은 `30`, `0`은 drain 없음이다. 종료 코드는 drain을 끝까지 마친 경우와 timeout에 걸린 경우 모두 0이고, 두 번째 신호를 받으면 1이다. 에픽 #3488의 Docker 이미지(#3484)와 Helm chart(#3486)가 이 계약에 의존한다.

## 1. 문제 정의

컨테이너에서 PID 1로 실행되는 프로세스에는 SIGTERM과 SIGINT의 기본 동작이 적용되지 않는다. 커널은 PID 1이 handler를 설치하지 않은 신호를 버린다. `mlxcel-server`는 handler를 설치하지 않았으므로 `docker stop`과 Kubernetes pod 종료는 항상 grace period를 다 기다린 뒤 SIGKILL로 끝났고, 진행 중인 요청과 SSE stream이 끊겼다. 컨테이너 밖에서는 기본 동작이 적용되어 SIGTERM이 프로세스를 즉시 exit 143으로 종료했고, 열려 있던 stream은 `[DONE]`을 받지 못했다. router 모드에는 별도의 `ctrl_c()` arm이 있어 SIGINT만 처리했다. 따라서 chart의 rolling update는 pod 종료 요청 시점에 진행 중이던 요청을 끝마칠 수 없었다.

## 2. 변경 요약

| 파일 | 변경 |
|---|---|
| `src/server/shutdown.rs` (신규, +399) | `start_server` 맨 앞에서 설치되는 신호 handler. 첫 SIGTERM 또는 SIGINT를 `CancellationToken`에 latch한다. 두 번째 신호는 `second shutdown signal (...); exiting without drain`을 로그로 남기고 `_exit(1)`을 호출해 #2738의 원인인 static destructor를 건너뛴다. `unless_shutdown`은 pipeline bring-up 대기를 latch와 경쟁시킨다. `SocketIdentity`와 `remove_own_socket`은 bind 시점의 device, inode, change time을 기록해 두고 일치하는 socket만 unlink한다. SIGTERM handler를 설치하지 못하면 오류를 로그로 남기고 SIGINT만으로 계속 실행한다. |
| `src/server/listen.rs` | `serve`가 `ServeOptions`로 `shutdown`과 `drain`을 받는다. 종료 시 accept를 멈추고 모든 활성 연결에 hyper의 `graceful_shutdown`을 호출한다(idle keep-alive 연결은 즉시 닫히고, SSE를 포함한 진행 중 응답은 끝까지 전송된다). deadline에 남아 있는 연결은 `shutdown: drain timeout after N s, aborting M connection(s)`와 함께 abort한다. 연결은 `JoinSet`으로 추적하며 각 연결은 drain token의 child token을 기다린다. TLS handshake는 추적되는 task 안에서 실행된다. |
| `src/server/router_server.rs` | `ctrl_c()` arm 제거. 신호는 `serve_http`가 소유하고, 반환 후 `shutdown_all(ROUTER_SHUTDOWN_TIMEOUT)`이 실행된다. |
| `src/server/startup.rs` | coordinator discovery 중이거나 `--pp-peer`가 assignment를 기다리는 중에 신호가 오면 모델을 로드하기 전에 exit 0으로 startup을 끝낸다. 모델 로드나 warmup 중의 신호는 유지된다. listener가 `shutdown requested before the listener was bound; not serving`을 로그로 남기고 프로세스는 worker join을 거쳐 exit 0으로 종료한다. |
| `src/bin/mlx_server.rs`, `src/main.rs`, `src/server/cli_input.rs`, `src/server/transport.rs` | 두 바이너리에 `env = "MLXCEL_SHUTDOWN_TIMEOUT"`인 `--shutdown-timeout`과 `DEFAULT_SHUTDOWN_TIMEOUT_SECS` 추가. |
| `src/server/listen_shutdown_tests.rs` (신규), `src/server/shutdown_tests.rs` (신규), `tests/server_graceful_shutdown.rs` (신규, +484) | socket 수준 drain 테스트와 실제 바이너리를 대상으로 한 프로세스 수준 테스트(4절). |
| `docs/server-features.md`, `docs/environment-variables.md` | 종료 동작, 종료 코드, timeout 플래그와 환경 변수, `/v1/realtime` 제약. |

커밋: `811561a87`(주 변경), `f8a479ac7`(신호 시 pipeline bring-up 종료, peer의 socket 보존), `0090482c2`(listener를 닫기 전에 socket unlink, child drain token 사용).

## 3. 기술적 선택과 그 이유

- **첫 신호를 가장 먼저 latch.** handler를 `start_server` 맨 앞, 모델 로드 전에 설치하므로 긴 로드 중의 SIGTERM이 사라지거나 치명적인 결과로 이어지지 않는다. 프로세스는 로드를 마치고 서비스하지 않은 채 exit 0으로 종료한다. listener bind 시점에 설치하는 대안은 PID 1이 여전히 신호를 무시하는 구간을 남긴다.
- **tokio-util의 `TaskTracker` 대신 `JoinSet`.** `JoinSet`은 deadline에 `abort_all`을 할 수 있고 tokio-util `rt` feature가 필요 없다. `TaskTracker`는 task를 기다릴 수는 있지만 abort할 수 없다.
- **router 모드: 신호 arm을 교체하지 않고 제거.** 신호 future를 `serve_http`와 경쟁시키면 drain 도중 `serve_http`가 drop된다. 신호 소유권을 `serve_http` 안으로 옮기면 `shutdown_all` 실행 전에 drain이 끝난다.
- **연결마다 child token.** security review는 모든 연결이 하나의 공유 token을 select하면 IO wake마다(SSE chunk마다) 그 token의 `Notify` waiter mutex를 잡는다고 지적했다. 이제 각 연결은 `graceful.child_token()`을 기다리므로 공유 lock은 child를 만들고 drop할 때만 잡힌다. 경합은 측정하지 않았고, 이 변경은 tokio의 `Notify` 구현을 읽고 판단한 것이다.
- **Unix socket은 자기 것일 때만, listener를 닫기 전에 unlink.** implementation review는 cleanup이 교체된 서버의 socket을 지울 수 있음을 발견했다. bind 시점에 기록한 identity(device, inode, ctime) 검사가 이 경우를 막고, listener가 아직 bind된 상태에서 검사와 unlink를 하면 security review가 제기한 check-to-unlink race도 닫힌다. socket이 살아 있는 동안 다른 프로세스의 `bind_unix`는 그 경로를 거부한다.
- **두 번째 신호에 `_exit(1)`.** 두 번째 신호는 운영자가 즉시 종료를 원한다는 뜻이다. `_exit`는 static destructor를 건너뛰므로 #2738에서 추적하는 static destructor 문제(프로세스 종료 시의 pure virtual call)를 피한다.

## 4. 검증

머지 전, M1 Ultra에서 `qwen3-1.7b-4bit`로:

- `cargo test --release --lib -- server::listen:: server::shutdown::`: 38개 통과. 새 socket 수준 drain 테스트 8개(idle, 아무것도 보내지 않는 client, keep-alive, 진행 중 SSE, deadline abort, drain 0, bind 전 취소, Unix socket 제거)와 `ConnectionDrain` 테스트, socket identity 테스트를 포함한다.
- `cargo test --release --test server_graceful_shutdown`: 실제 `mlxcel-server`와 `mlxcel serve` 프로세스를 대상으로 8개 통과(idle SIGTERM, `[DONE]`으로 끝나는 stream, `--shutdown-timeout 2` abort, SIGINT, 두 번째 신호 시 exit 1, router 모드, `mlxcel serve`, Unix socket 제거). 해당 호스트의 `qwen3-0.6b-4bit` 링크가 깨져 있어 테스트는 `qwen3-1.7b-4bit`로 fallback했고, 같은 이유로 `server_exit_joins_worker`는 skip되었다.
- `metal,accelerate`로 `--lib --tests --bins`에 대한 clippy `-D warnings`, `cargo fmt --check`, env-var, native-env, llama-compat, cross-repo-reference checker.
- 수동 단일 실행, `kill -<SIG>` 후 대기:

| 바이너리 | 경우 | 종료 코드 | 신호부터 종료까지 | Client |
|---|---|---|---|---|
| 이 PR | idle SIGTERM (3회) | 0 | 0.15 ~ 0.16 s | |
| 이 PR | idle SIGINT | 0 | 0.15 s | |
| 이 PR | stream 중 SIGTERM (64 tokens) | 0 | 0.97 s | `[DONE]` 수신 |
| 이 PR | stream 중 SIGINT | 0 | 0.61 s | `[DONE]` 수신 |
| 이 PR | SIGTERM, `--shutdown-timeout 2 --ignore-eos`, 30k-token stream | 0 | 2.21 s | abort, 연결 1개 로그 |
| 이 PR | 11B 로드 시작 1.5 s 후 SIGTERM | 0 | 로드 후, 서비스하지 않음 | |
| 변경 전 빌드 | idle SIGTERM | 143 | 0.16 s | |
| 변경 전 빌드 | stream 중 SIGTERM | 143 | 0.15 s | stream 끊김, `[DONE]` 없음 |

Linux CUDA: PR 본문은 이를 "이 호스트에서는 불가능하며 아직 열려 있음"으로 적었다. GB10에서 `tests/server_graceful_shutdown.rs`를 처음 CUDA로 실행했을 때 8개 중 7개가 통과했다. 실패한 하나는 port-bind race 때문이었고, PR은 재실행 전에 머지되었다. 이후 GB10 재실행에서는 8개 모두 세 번 연속 통과했다. 이 GB10 결과는 PR이나 그 코멘트에 기록되어 있지 않다. 테스트 파일은 머지 이후 바뀌지 않았다(`9ca904807` 기준). 이 테스트는 `127.0.0.1:0`에 probe listener를 bind했다가 해제하는 방식(`free_port`)으로 port를 고르므로, 서버가 bind하기 전에 다른 프로세스가 그 port를 가져갈 수 있고 race는 다시 나타날 수 있다.

## 5. 남은 항목과 위험

- **bind가 먼저 일어나는 긴 모델 로드.** 로드가 끝나기 전에 bind하는 경로에서 `WORKER_EXIT_TIMEOUT`(120 s)보다 긴 모델 로드 중에 신호가 오면, 프로세스는 기존 worker-join timeout 오류로 0이 아닌 코드로 종료한다. 로드 중에 신호를 보내는 테스트는 없다. 알려진 동작이며 변경하지 않았다.
- **`/v1/realtime` WebSocket은 drain되지 않는다.** upgrade된 연결은 hyper의 연결을 벗어났으므로 프로세스 종료 시 끊긴다. 문서화되어 있다.
- **`resolve_distributed_startup` 대기**는 latch와 경쟁시키지 않는다. 각각 5 s timeout으로 제한된다.
- **느린 TLS client.** TCP만 열고 ClientHello를 보내지 않거나 header를 조금씩 보내는 client는 deadline까지 drain을 붙잡는다. `--shutdown-timeout`으로 제한된다.
- **HTTP/2 stream task**는 `TokioExecutor`로 `JoinSet` 밖에서 spawn되므로 `abort_all`이 직접 취소하지 않는다. 연결이 drop되면 끝난다.
- **bind 후 socket에 chmod나 chown**을 하면 ctime이 바뀌어 cleanup이 socket을 그대로 두고 다른 서버의 것이라고 로그를 남긴다. 안전한 쪽으로 실패하지만 로그 메시지는 오해를 부른다.
- **`--threads-http 1`에서의 두 번째 신호.** `_exit(1)`은 runtime이 listener task를 poll해야 실행된다. 하나뿐인 HTTP worker가 막히면 지연될 수 있다. 기본 worker 수에서는 일어나지 않는다.
- **치명적 accept 오류.** 신호가 없을 때 치명적 accept 오류가 나면 오류를 반환하기 전에 활성 연결을 최대 `--shutdown-timeout`까지 기다린다.
- **통합 테스트 skip**: `qwen3-0.6b-4bit`와 `qwen3-1.7b-4bit` 모두 찾을 수 없으면 skip된다.

## 6. 학습 포인트

- Linux PID namespace의 PID 1은 처리하지 않은 신호에 기본 동작을 받지 않는다. 컨테이너용 서버는 SIGTERM 처리를 직접 설치하거나 `tini` 같은 init 아래에서 실행해야 한다.
- graceful shutdown은 두 부분으로 나뉜다. accept를 멈추고, 그다음 deadline 안에서 활성 연결이 끝나도록 둔다. hyper의 `graceful_shutdown`은 연결 단위로 두 번째 부분을 처리하지만, 남은 연결을 abort하려면 서버가 연결을 추적해야 한다.
- 자체적으로 drain 중인 함수와 신호 future를 경쟁시키지 말고, 신호를 그 함수에 넘긴다.
- 종료 시 Unix socket 제거는 공유 경로에 대한 작업이다. identity를 확인하고 socket이 아직 bind된 상태에서 수행해야 교체된 서버를 해치지 않는다.
