# 기술 보고서: PR #3530 - ROCm hsaco 디스크 캐시가 컨테이너 볼륨 루트를 신뢰하도록 변경

**작성일**: 2026-11-29
**상태**: `76599fcab`로 머지됨(closes #3527, 에픽 #3488의 일부). 18개 파일, +1246 / -47. 사용자 소유 볼륨 루트로 ROCm 호스트 한 대(gfx1151)에서 검증했으며, root 소유 루트, Windows, bridge 변경의 CUDA와 Metal 빌드, 다중 아키텍처 호스트, Kubernetes pod는 실행하지 않음
**언어**: Rust, C++, Python, Shell
**위험도**: 낮음

## 요약

ROCm 커널(hsaco) 디스크 캐시에는 #3503이 CUDA에서 고친 것과 같은 문제가 있었다. group 또는 other가 쓸 수 있는 구성 요소 아래의 캐시 디렉터리를 모두 거부했으므로 Kubernetes 볼륨 루트에서는 항상 꺼져 있었다. 이 PR은 #3509의 두 규칙을 POSIX에서 ROCm 캐시에 적용한다. Rule 1은 group만 쓸 수 있는 구성 요소라도 그 group이 effective gid이고 private임이 증명되면 통과시킨다. gid는 새 cxx-bridge setter `set_hsaco_cache_trusted_group`으로 전달되며, 시작 시 `mlxcel_core::ensure_hsaco_cache_trust()`가 이를 호출한다. Rule 2는 `MLXCEL_CACHE_TRUSTED_ROOT`를 `openat(O_NOFOLLOW)` descent와 pinned descriptor로 지원한다. gfx1151에서 두 규칙 모두 거부되던 캐시를 hit로 바꿨다. 테스트한 모델은 JIT 컴파일하는 모듈이 하나뿐이어서 측정 가능한 시간 절약은 없었다.

## 1. 문제 정의

hsaco 캐시 walk는 group 또는 other가 쓸 수 있는 구성 요소 아래의 디렉터리를 모두 거부하고 `mlxcel: ROCm kernel disk cache disabled: <root> is group- or other-writable`을 출력했다. root 소유 `0777` 볼륨이나 group 쓰기 가능한 `fsGroup` 볼륨에서는 pod가 시작될 때마다 커널을 다시 컴파일했다. #3509는 CUDA에서만 이를 고쳤다. ROCm backend는 `hsaco_cache_dir.h`에서 캐시 디렉터리를 직접 resolve하고 CUDA overlay를 보지 않으므로 CUDA 변경이 닿지 않았다. #3509 PR 본문은 이 후속 작업을 아직 등록하지 않은 항목으로 적었고, 이것이 #3527이 되었다.

## 2. 변경 요약

`overlays/`로 시작하는 경로는 `src/lib/mlxcelverse/` 아래에 있고, `mlxcel-core/`는 `src/lib/mlxcel-core/`이다.

| 파일 | 변경 |
|---|---|
| `overlays/rocm/mlx/backend/rocm/hsaco_cache_dir_trust.h` (신규, +396) | Rule 2 descent. 무엇이든 resolve, 생성, 수리하기 전에 주어진 그대로의 캐시 경로를 `MLXCEL_CACHE_TRUSTED_ROOT`에서 나누고, 그 아래의 모든 구성 요소를 `openat(O_NOFOLLOW)`로 열며, 없으면 `0700`으로 만들고, 각 구성 요소가 현재 사용자 소유(root는 인정하지 않음)이고 group이나 other 쓰기가 없기를 요구한다. CUDA `ptx_cache_trust.h`를 이 캐시에 맞게 고친 복사본이다. |
| `overlays/rocm/mlx/backend/rocm/hsaco_cache_dir.h` | `cache_component_refusal`의 Rule 1. `<arch>` 위의 디렉터리는 프로세스당 한 번 열어 유지하므로 두 번째 GPU 아키텍처는 거기서 연다. `<arch>` descriptor는 pin된다. 사용할 수 없는 값은 `mlxcel: MLXCEL_CACHE_TRUSTED_ROOT ignored: <reason>`을 한 번 출력하고 walk를 적용한다. |
| `overlays/rocm/mlx/backend/rocm/jit_module.cpp` | `set_hsaco_cache_trusted_group`. 항목 읽기, publish(`openat`, `renameat`, `unlinkat`), 중첩 디렉터리 생성은 pin된 `<arch>` descriptor를 통해 이루어진다. |
| `mlxcel-core/cpp/mlx_cxx_bridge.h`, `mlx_cxx_ext.cpp`, `src/lib.rs` | bridge setter와 `ensure_hsaco_cache_trust()`. `private_group`이 private임을 증명할 때만 effective gid를 넘긴다. |
| `src/main.rs`, `src/bin/mlx_server.rs` | 시작 시 `ensure_persistent_ptx_cache` 옆에서 `ensure_hsaco_cache_trust()`를 호출. |
| `scripts/mlxcelverse/rocm_hsaco_cache_test_trust.inc` (신규, +482), `rocm_hsaco_cache_test.{sh,cpp}` | 실제 디렉터리로 두 규칙을 검사하는 호스트 테스트. |
| `scripts/bench/ptx_cache_trust_ttft.py` | `--backend rocm`. |
| `docs/benchmark_results/hsaco-cache-trust-gfx1151-2026-11-29.md` (신규) | gfx1151 기록. |
| `docs/environment-variables.md`, `docs/installation.md`, overlay `README.md`, `LOCAL_FIXES.md` | ROCm의 규칙과 잔여 위험. `installation.md`의 ROCm "Kernel disk cache" 절이 group 쓰기 가능한 명시적 디렉터리는 항상 거부된다고 적고 있었기 때문에, 이슈가 지정한 두 env-var 행 외에 이 파일도 수정했다. |

커밋: `a43056040`(주 변경), `979c026a6`(gfx1151 기록), `d350c1849`(신뢰 루트가 `<arch>`의 직접 부모인 경우의 테스트), `4df3b4f41`(macOS clippy 수정), `2feeca7f2`(직접 부모 잔여 위험 문서화).

## 3. 기술적 선택과 그 이유

- **CUDA header를 공유하지 않고 복사.** ROCm 빌드는 `overlays/cuda`를 보지 않으며, 모든 빌드에 닿는 것은 upstream 출처 파일을 담는 `overlays/core`뿐이다. implementation review는 본문을 비교해 descent, 루트 분할, entry-ref 코드가 충실한 복사본임을 확인했다. 대가는 동기화해야 할 사본이 두 개가 된다는 점이다.
- **별도의 시작 시 호출.** CUDA overlay는 CUDA 캐시 디렉터리도 resolve하는 `ensure_persistent_ptx_cache`에서 gid를 받는다. ROCm header는 자기 디렉터리를 스스로 resolve하므로 `ensure_hsaco_cache_trust()`는 두 바이너리에서 그 옆에 놓인 별도의 호출이다.
- **`<arch>`의 부모를 열어 둔다.** 프로세스는 GPU 아키텍처를 둘 이상 쓸 수 있다. 각 `<arch>`는 루트에서 다시 내려가지 않고 유지된 부모 descriptor에서 열리므로, 이후의 아키텍처도 이미 검사한 트리를 통해 접근된다.
- **동작 변화 없이 macOS clippy 실패 수정.** 리뷰에서 Linux가 아닌 환경에서는 `ensure_hsaco_cache_trust`의 본문이 `if !cfg!(feature = "rocm") { return; }` 하나로 줄어들고, `clippy::needless_return`이 `-D warnings`에서 이를 거부한다는 점이 발견되었다. PR CI는 Linux에서만 clippy를 실행하므로, 이 문제는 nightly macOS `make verify`에서 처음 깨졌을 것이다. `rocm` 검사를 Linux 블록 안으로 옮겼다(`4df3b4f41`).

## 4. 검증

- macOS clang과 Debian gcc 14, `-Werror`로 `scripts/mlxcelverse/rocm_hsaco_cache_test.sh`. 새 `.inc`는 루트 아래 첫 구성 요소에 심은 symlink, 그 아래의 root 소유 구성 요소, 경로를 바꿔치기한 뒤 pinned descriptor를 통한 항목 읽기와 publish, 유지된 부모에서 여는 두 번째 아키텍처, `<arch>`의 직접 부모인 루트를 다룬다. 의도적 규칙 위반 여덟 가지가 각각 이 테스트를 실패시킨다. implementation review는 별도로 세 가지 mutation(descent의 uid 검사 제거, `O_NOFOLLOW` 제거, 항목을 경로로 접근)을 실행했고, 각각 호스트 테스트를 실패시켰다.
- `cuda_runtime_dir_test.sh`, `make verify-rocm-overlay`, env-var와 native-env checker, ROCm 호스트(halo)에서 `cargo clippy --release --features rocm -p mlxcel-core --lib -- -D warnings`.
- halo(AMD Strix Halo, gfx1151), Qwen3-4B-4bit로 `mlxcel-server`, 셀당 5회, 실행 자체로 인한 load 1.5 ~ 4.9. ROCm backend는 JIT notice를 출력하지 않으므로 hit 판정은 신호 하나로 한다. `hsaco` 아래 파일이 생성, 교체, 수정되지 않았는가. 허용된 cold 실행은 모두 같은 세 파일을 publish했고, warm 실행은 모두 그 세 파일을 찾고 아무것도 바꾸지 않았다. `main`(D, E)과 opt-in이 없는 branch(C)는 한 줄로 거부하고 아무것도 캐시하지 않았다.

| Arm | 바이너리 | 볼륨 루트 | 환경 | 캐시 | 시작부터 첫 토큰까지(중앙값 s) |
|---|---|---|---|---|---|
| A cold | branch | `0777` | `MLXCEL_CACHE_DIR=<root>/mlxcel`, `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | 허용 | 1.53 |
| A warm | branch | `0777` | 동일 | hit | 1.48 |
| B cold | branch | `2775`, 자신의 private group | `MLXCEL_CACHE_DIR=<root>` (Rule 1) | 허용 | 1.47 |
| B warm | branch | `2775`, 자신의 private group | 동일 | hit | 1.48 |
| C | branch | `0777` | opt-in 없음 | 거부 | 1.49 |
| D | main | `0777` | `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | 거부 | 1.47 |
| E | main | `2775`, 자신의 private group | 없음 | 거부 | 1.47 |

- `mlxcel generate`(`src/main.rs` 시작 경로)도 private group의 `2775` 루트 아래에서 같은 방식으로 확인했다.
- 시간 차이는 보이지 않는다. gfx1151에서 Qwen3-4B-4bit는 모듈 하나(fused sigmoid-multiply 커널)만 JIT 컴파일한다. ROCm에서 캐시의 가치는 모델이 컴파일하는 모듈 수에 비례하며, 더 많이 컴파일하는 모델은 측정하지 않았다.
- security review는 CRITICAL이나 HIGH를 찾지 못했다. 이 리뷰는 macOS에서만 호스트 테스트와 `make verify-rocm-overlay`를 실행했다. ROCm GPU가 없었고, cargo 빌드를 실행하지 않았으며, Linux errno 경로는 실행하지 않고 읽기만 했고, Rust 쪽 전달은 코드를 읽어서 검토했다.

## 5. 남은 항목과 위험

- **볼륨 루트는 root 소유가 아니라 사용자 소유였다.** 호스트에 sudo, docker, `newuidmap`이 없었다. Rule 2는 루트의 소유자를 판단하지 않고 walk는 root와 현재 사용자를 같게 취급하므로 mode가 결정한다. root 소유의 경우(신뢰 gid의 `02775`, 신뢰 루트 아래의 root 소유 구성 요소)는 호스트 테스트로만 다뤘다.
- **GPU 검증 이후의 clippy 재구성.** `4df3b4f41`은 halo의 GPU 실행과 clippy 실행 이후에 들어갔다. macOS에서 독립 crate로 lint를 재현해 확인했으며, 새 ROCm 빌드로 확인하지는 않았다.
- **Windows.** 신뢰 header와 호출부는 모두 `!_WIN32` 아래에 있고 Windows `resolve_hsaco_cache_dir` signature는 바뀌지 않았다. Windows host-test job은 통과했고, implementation review 작성 시점에 Windows compile-only job은 아직 대기 중이었다.
- **실행하지 않음:** 로컬 Windows 빌드나 Windows 호스트 테스트, bridge와 `lib.rs` 변경의 CUDA 또는 Metal 빌드, GPU 아키텍처가 둘인 호스트(유지된 부모 경로는 호스트 테스트로만 다룸), 모듈을 많이 컴파일하는 모델, 조용한 호스트, 실제 Kubernetes pod(kubelet의 재귀 `fsGroup` 변경과 Rule 1이 닫힌 쪽으로 실패하는 minimal 이미지 포함).
- **CUDA에서 이어진 잔여 위험:** 첫 resolve 전의 sibling-rename 구간, 그리고 Rule 1의 증명이 pod spec group을 보지 못한다는 점. ROCm 고유: `MLX_HSACO_CACHE_DIR`가 신뢰 루트와 같으면 각 `<arch>`가 루트 바로 아래에 놓이므로, 새 아키텍처를 처음 쓸 때마다 그 구간이 다시 열린다. 문서화되어 있으며, 권장 레이아웃(`MLXCEL_CACHE_DIR=<root>/mlxcel`)에는 영향이 없다.
- **security review의 LOW 항목, 수정하지 않음:** `hsaco_cache_entry_ref`는 lexical prefix가 일치하지 않으면 경로 기반 I/O로 fallback한다(fail-open). `safe_filename`과 `arch`는 `..`나 `/`에 대해 검증되지 않는다(둘 다 프로세스 내부에서 온다). `parent` 없이 일회성으로 호출한 `resolve_hsaco_cache_dir`도 자기 descriptor를 프로세스 전역 pin 목록에 추가한다(테스트에서만 그렇게 호출). 주어진 경로의 상위 디렉터리에 쓸 수 있는 사람은 prefix가 신뢰 루트로 canonicalize되게 만들 수 있으며, 이는 받아들인 잔여 위험과 같은 부류다.

## 6. 학습 포인트

- backend마다 구현된 보안 규칙은 backend마다 이식해야 한다. backend가 빌드 overlay로 분리되어 있다면, 규칙을 바꾸는 이슈에 각 backend의 사본을 나열해 둔다.
- `cfg!`는 일반 boolean 표현식이므로 그 주변 코드는 모든 target에서 lint된다. Linux가 아닌 환경에서 함수 본문이 `if ... { return; }` 하나로 줄어들었고, `needless_return`이 이를 거부했다. Linux에서만 도는 CI clippy는 macOS에서만 발생하는 lint를 잡지 못한다.
- backend가 JIT notice를 출력하지 않는다면, 파일 시스템 신호(모든 캐시 파일의 전후 inode와 mtime)만으로 hit를 판정할 수 있다.
- 테스트 모델에서 아무것도 절약하지 못하는 캐시도 정확성은 검증할 수 있다. 다만 속도 이득은 보이지 않았다고 분명히 적어야 한다.
