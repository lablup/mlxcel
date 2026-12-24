# 기술 보고서: PR #3509 - CUDA PTX 디스크 캐시가 컨테이너 볼륨 루트를 신뢰하도록 변경

**작성일**: 2026-11-28
**상태**: `ec87f9df7`로 머지됨(closes #3503, 에픽 #3488의 일부). 20개 파일, +2230 / -87. GB10과 macOS 호스트 테스트에서 검증했으며, 실제 Kubernetes pod, minimal 이미지, Windows 빌드에서는 실행하지 않음
**언어**: Rust, C++, Python
**위험도**: 낮음

## 요약

CUDA 커널(PTX) 디스크 캐시는 group 또는 other가 쓸 수 있는 경로 구성 요소 아래의 캐시 디렉터리를 모두 거부했다. Kubernetes 볼륨 루트는 root 소유 `0777`이거나 `fsGroup`으로 group 쓰기가 가능하므로, pod 안에서는 캐시가 항상 꺼져 있었고 pod가 시작될 때마다 커널을 다시 컴파일했다. 이 PR은 두 가지 신뢰 규칙을 추가한다. Rule 1(opt-in 없음)은 group만 쓸 수 있는 구성 요소라도 그 group이 프로세스의 effective gid이고 private임이 증명되면 통과시킨다. Rule 2(opt-in, `MLXCEL_CACHE_TRUSTED_ROOT=<absolute dir>`)는 소유자와 mode를 판단하지 않는 상위 디렉터리를 지정하고, 그 아래를 `openat(O_NOFOLLOW)`로 내려가며 모든 구성 요소가 현재 사용자 소유이고 group이나 other 쓰기가 없는 디렉터리이기를 요구한다(없으면 `0700`으로 생성). GB10에서 Qwen3-4B-4bit로, 두 종류의 루트 모두에서 두 번째 시작은 cold의 약 18 s 대비 약 2 s 만에 첫 토큰에 도달했고, `main`은 두 루트를 모두 거부했다.

## 1. 문제 정의

기존의 신뢰 walk는 다른 계정이 컴파일된 커널을 심거나 바꿔치기하지 못하도록 PTX 캐시를 보호한다. 캐시 경로의 어떤 구성 요소라도 group이나 other가 쓸 수 있으면 `mlxcel: CUDA kernel disk cache disabled: <root> is group- or other-writable`과 함께 캐시를 끈다. 공유 호스트에서는 맞는 규칙이지만, 적대적인 공유 디렉터리와 컨테이너 볼륨을 구별하지 못한다. `emptyDir`, local-path, NFS 볼륨 루트는 root 소유 `0777`일 것으로 예상되고(이 PR에서 클러스터로 확인하지는 않음), `fsGroup`은 이를 group 쓰기 가능하게 만든다. nonroot 컨테이너는 이들을 chmod할 수 없다. 그 결과 에픽 #3488의 컨테이너 이미지에서는 캐시가 한 번도 활성화되지 않았고, 각 pod는 시작할 때마다 JIT 비용 전체를 치렀다(GB10에서 Qwen3-4B-4bit의 첫 토큰까지 18 s 중 약 16 s).

## 2. 변경 요약

`overlays/`로 시작하는 경로는 `src/lib/mlxcelverse/` 아래에 있고, `mlxcel-core/`는 `src/lib/mlxcel-core/`이다.

| 파일 | 변경 |
|---|---|
| `overlays/cuda/mlx/backend/cuda/ptx_cache_trust.h` (신규, +375) | 호스트 테스트가 GPU 없이 실행할 수 있도록 `jit_module.cpp`에서 분리한 POSIX 신뢰 규칙. Rule 1 group 검사와 Rule 2 `openat(O_NOFOLLOW)` descent를 담는다. |
| `overlays/cuda/mlx/backend/cuda/jit_module.cpp` | Rule 2는 캐시 디렉터리의 descriptor를 유지하고, 그로부터 device 하위 디렉터리를 열며, 그 descriptor를 통해 항목을 읽고, publish하고, 폐기하고, sweep한다. `set_ptx_cache_trusted_group`이 설정한 신뢰 gid를 저장한다. Windows publish 분기는 동작 변화 없이 구조만 바꿨다. |
| `overlays/cuda/mlx/backend/cuda/ptx_cache_dir.h` | 신뢰 루트 아래의 새 거부 사유: `<path> cannot be created (<error>)`. |
| `mlxcel-core/cpp/mlx_cxx_bridge.h`, `mlx_cxx_ext.cpp`, `src/lib.rs` | cxx-bridge setter `set_ptx_cache_trusted_group(gid: i64)`. `ensure_persistent_ptx_cache`는 `private_group::own_group_is_private()`가 group에 다른 계정이 없음을 증명할 때만 effective gid를, 그렇지 않으면 `-1`을 넘기며, `MLX_PTX_CACHE_DIR` early return보다 먼저 호출한다. |
| `mlxcel-core/src/ptx_cache_dirs.rs` | `ptx_cache_trusted_gid`. `MLXCEL_CACHE_TRUSTED_ROOT`가 설정되면 Rust 쪽은 디렉터리 생성을 overlay에 맡긴다. |
| `tests/cuda_ptx_cache_trust/trusted_root.rs` (신규), `pinned_dir.rs` (신규), `entries.rs`, `tests/cuda_ptx_cache_trust.rs` | 실제 커널을 거치는 GPU 테스트, 새 시나리오 13개. |
| `scripts/mlxcelverse/cuda_runtime_dir_test.*` | 실제 디렉터리를 대상으로 규칙을 검사하는 호스트 테스트, CI job `overlay-host-tests`에서 실행. |
| `scripts/bench/ptx_cache_trust_ttft.py` (신규), `docs/benchmark_results/ptx-cache-trust-gb10-2026-11-28.md` (신규) | hit 판정이 포함된 TTFT harness와 GB10 기록. |
| `docs/environment-variables.md`, `docs/installation.md` | `MLXCEL_CACHE_TRUSTED_ROOT`, 두 규칙, 권장 레이아웃, 잔여 위험. |

PR은 #3484와 #3486을 위한 규칙을 기록한다. `MLXCEL_CACHE_DIR=/cache`가 아니라 `MLXCEL_CACHE_DIR=/cache/mlxcel`과 `MLXCEL_CACHE_TRUSTED_ROOT=/cache`를 쓴다. 그래야 모델 저장소가 신뢰 루트 바로 아래에서 `cuda-ptx` 옆에 놓이지 않는다.

## 3. 기술적 선택과 그 이유

- **Rule 1은 private임이 증명된 group만 신뢰한다.** group 쓰기는 group에 다른 사람이 없을 때만 무해하다. `own_group_is_private()`는 `/etc/nsswitch.conf`, `/etc/passwd`, `/etc/group`을 읽고, 이를 증명하지 못하면 닫힌 쪽으로 실패한다. pod spec이 부여하는 group(`fsGroup`, `runAsGroup`, `supplementalGroups`)은 보지 못하므로, chart는 캐시 볼륨에서 다른 uid로 실행되는 컨테이너에 이 group들을 주면 안 된다.
- **Rule 2는 canonical-path walk의 플래그가 아니라 descriptor descent다.** 검사를 완화한 canonical-path walk는 `<root>/cuda-ptx`가 사용자가 소유한 다른 디렉터리로의 symlink로 바뀐 뒤에도 이를 받아들인다. 루트에서부터 구성 요소 하나씩 `openat(O_NOFOLLOW)`로 내려가며 각 descriptor를 `fstat`으로 검사하고, 캐시 디렉터리의 descriptor를 유지하면 이후의 모든 읽기와 publish가 검사한 트리 안에서 일어난다.
- **신뢰 루트 아래에서는 root 소유가 인정되지 않는다.** 엄격한 walk는 root 또는 현재 사용자 소유의 구성 요소를 받아들인다. 신뢰 루트 아래에서는 모든 구성 요소가 현재 사용자 소유여야 하므로, 신뢰되는 디렉터리는 이 계정이 만든 것(`0700`)이거나 이미 소유하고 있으며 group이나 other 쓰기가 없는 것뿐이다.
- **사용할 수 없는 값은 엄격한 walk로 돌아간다.** 상대 경로, resolve할 수 없는 경로, 디렉터리가 아닌 경로, 캐시 경로의 상위가 아닌 루트는 `mlxcel: MLXCEL_CACHE_TRUSTED_ROOT ignored: <reason>`을 한 번 출력하고 기존 동작을 유지한다. 잘못된 설정이 신뢰 범위를 넓히는 일은 없다.
- **호스트 테스트가 include할 수 있는 header에 규칙을 둔다.** `ptx_cache_trust.h`로 옮기면 CI가 GPU 없이 실제 디렉터리로 규칙을 검사할 수 있다. 의도적으로 규칙을 깨뜨린 네 가지 변경은 각각 이 테스트를 실패시킨다.

## 4. 검증

- macOS: 호스트 테스트 스크립트(의도적 규칙 위반 네 가지가 실패시킴), `cargo test --release -p mlxcel-core ptx_cache_dirs::`, `mlxcel-core` clippy, fmt, env-var와 native-env checker.
- GB10, `--features cuda`: GPU lock 아래에서 `tests/cuda_ptx_cache_trust.rs` 30개 통과(13개 신규). 신뢰 루트 아래 첫 구성 요소에 심은 symlink, 그 아래의 group 쓰기 가능 디렉터리와 root 소유 디렉터리, group 쓰기 가능 항목, pinned descriptor를 통한 stale-temporary sweep, 변수의 사용할 수 없는 값 각각을 포함한다.
- GB10, `mlxcel-server`, Qwen3-4B-4bit, 셀당 5회, 호스트 load 3.7 ~ 8.0. warm 실행은 JIT notice를 출력하지 않고 캐시 파일을 쓰지 않을 때만 hit로 인정하며, 그렇지 않으면 harness가 표를 출력하지 않는다. 시작부터 첫 토큰까지의 중앙값:

| Arm | 바이너리 | 볼륨 루트 | 환경 | 캐시 | 초 |
|---|---|---|---|---|---|
| A cold | branch | `root:root 0777` | `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | 허용 | 17.98 |
| A warm | branch | `root:root 0777` | 동일 | hit | 2.10 |
| B cold | branch | `root:1000 2775` | 없음 (Rule 1) | 허용 | 17.96 |
| B warm | branch | `root:1000 2775` | 없음 (Rule 1) | hit | 1.99 |
| C | branch | `root:root 0777` | opt-in 없음 | 거부 | 18.13 |
| D | main | `root:root 0777` | `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | 거부 | 17.35 |
| E | main | `root:1000 2775` | 없음 | 거부 | 19.51 |

- 권장 레이아웃(`MLXCEL_CACHE_DIR=<root>/mlxcel`, 셀당 2회): cold 18.16 s, warm 1.99 s.
- 절대 시간은 부하가 걸린 호스트에서 나온 값이다. cold 대 warm 비율(약 9배)은 각 셀 안의 편차를 크게 벗어나며, hit 신호는 부하와 무관하다.

## 5. 남은 항목과 위험

- **Rule 2 잔여 위험(문서화됨).** 신뢰 루트나 그 위 디렉터리에 쓸 수 있는 다른 uid는, 프로세스가 캐시를 처음 resolve하기 전에 사용자가 소유한 형제 디렉터리를 캐시의 첫 구성 요소 이름으로 rename할 수 있다. 소유자 검사는 통과하고, 그 안에 캐시 항목 이름을 가진 파일이 있으면 로드된다. 권장 레이아웃이 실제적인 경우를 없앤다. 코드 안에서의 완화책은 찾지 못했다.
- **Rule 1은 아무것도 pin하지 않는다(문서화됨, 수정하지 않음).** 증명이 보지 못하는 group 구성원은 같은 바꿔치기를 프로세스 실행 중에도 할 수 있다. 채택하지 않은 선택지: 가장 위의 Rule 1 구성 요소 아래에서 pinned descent를 실행하거나, #3248처럼 Rule 1을 캐시 디렉터리보다 위의 상위 디렉터리로 한정하는 것.
- **`fsGroupChangePolicy: Always`는 확인하지 않았다.** kubelet이 mount마다 수행하는 재귀 relabel이 디렉터리와 항목을 group 쓰기 가능하게 만들 수 있고, 그러면 두 규칙 모두 거부하거나 miss한다. `OnRootMismatch`를 쓰거나 캐시 볼륨에 `fsGroup`을 주지 않으면 피할 수 있다. 검증되지 않음.
- **실행하지 않음:** 실제 Kubernetes pod(`emptyDir`, local-path, NFS 루트의 실제 소유자와 mode는 관찰하지 않고 손으로 맞췄다), Rule 1이 닫힌 쪽으로 실패하는 minimal 이미지, Windows 빌드, GB10 이외의 GPU, Qwen3-4B-4bit 이외의 모델, 조용한 호스트.
- `jit_module.cpp`의 **Windows 분기**는 어떤 CI job도 컴파일하지 않는다. 구조 변경은 코드를 읽어서만 확인했다.
- **리뷰 이후 변경**(유지되는 descriptor, descriptor sweep, Rust 쪽 생성 생략)은 테스트했지만 두 번째 리뷰는 받지 않았다.
- ROCm 후속 작업은 이후 #3527로 등록되어 #3530으로 반영되었다.

## 6. 학습 포인트

- 경로를 walk하며 권한을 검사한 뒤 이름으로 그 경로를 다시 쓰는 방식에는 check-to-use 간격이 있다. 검사한 descriptor를 유지하고 이후의 모든 I/O를 그 기준(`openat`, `renameat`, `unlinkat`)으로 하면 그 descriptor 아래 전체에서 간격이 사라진다.
- `O_NOFOLLOW`는 여는 경로의 마지막 구성 요소에만 적용된다. 구성 요소를 하나씩 `O_NOFOLLOW`로 여는 descent는 모든 구성 요소에 적용한다.
- 보안 규칙을 완화하는 opt-in은 잘못된 값에서 엄격한 규칙 쪽으로 실패하고, stderr에 한 번 알려야 한다.
- 캐시 hit 판정은 타이밍이 아니라 한 방향으로만 움직이는 신호(JIT notice, 기록된 파일)로 해야 한다.
