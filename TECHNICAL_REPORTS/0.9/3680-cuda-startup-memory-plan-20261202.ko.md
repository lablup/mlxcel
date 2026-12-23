# 기술 보고서: PR #3680 - CUDA 서버 시작 시 메모리 계획과 레이어별 paged KV 슬랩

**작성일**: 2026-12-02
**상태**: 머지됨 (#3664 종료, 에픽 #3671의 일부)
**언어**: Rust, C++ (브리지 접근자)
**위험도**: 중간 (CUDA 서버 시작 시 크기 결정을 바꾼다. Metal과 ROCm은 구조상 도달하지 않는다)

## 요약

CUDA `mlxcel-server`는 이제 가중치 적재 후, 스케줄러 시작 전에 메모리를 한 번 계획한다. 프리필 한 번을 프로파일해 활성화 피크를 재고, 디바이스의 전체 메모리와 여유 메모리를 읽는다. 그다음 모델 자신의 KV 기하로 paged KV 풀을 레이어별로 잡고, MLX 버퍼 캐시에 상한을 두고, 할당자 한도를 설치한다. `--parallel` 시퀀스를 슬롯당 컨텍스트로 담을 수 없으면 숫자와 조정 옵션을 밝히고 서빙을 거부한다. 새 `--gpu-memory-utilization` 플래그(환경 변수 `MLXCEL_GPU_MEMORY_UTILIZATION`, 기본 0.90)는 계획이 기준으로 삼는 디바이스 비율이다. GB10에서 Gemma 4 31B NVFP4를 `--parallel 32 --ctx-size 262144`로 띄우면 슬랩 크기와 KV 용량을 로그로 남기고, c=32 512/128 셀을 실패 0건, NVRM 오류 없이 처리한다.

## 1. 문제

이전에는 paged 풀이 모든 레이어에 같은 슬랩 크기를 쓰고, 블록 예산도 모든 레이어의 KV 폭이 같다고 보고 셌다. Gemma 4 31B는 슬라이딩 레이어 50개(윈도 1024, KV 헤드 16 x 256)와 전체 어텐션 레이어 10개(KV 헤드 4 x 512)로 이뤄진다. 그래서 균일 추정은 슬라이딩 레이어를 과하게 예약하는 동시에, 전체 레이어에는 8192 토큰 시퀀스 32개를 담기에 작은 슬랩을 줬다. 그 결과 fused decode가 다중 슬랩 gather로 떨어졌다. CUDA에서는 MLX 버퍼 캐시에 상한이 없었고, 공유 통합 메모리 호스트의 여유 메모리와 계획을 비교하는 절차도 없었다.

## 2. 설계

### 2.1 레이어별 기하

`LanguageModel::paged_layer_geometry()`는 레이어마다 `PagedLayerGeometry`를 돌려준다. 종류(전체, 윈도가 있는 슬라이딩, 저장 없음), KV 헤드, 헤드 차원, `shared_kv` 플래그, 풀 소속 여부를 담는다. Gemma 4(텍스트, VL, unified 래퍼)가 설정에서 이를 구현한다. #3676 이후 CUDA의 Gemma 4 슬라이딩 레이어는 dense ring 캐시를 쓰므로 `outside_pool()`로 보고된다. 계획은 이 레이어의 바이트(시퀀스당 `window` 토큰)를 풀 예산 밖에 예약한다. `None`을 돌려주는 모델은 이전 예산과 슬랩 크기를 그대로 쓰며, 테스트가 이 값을 고정한다.

### 2.2 레이어별 슬랩

`PagedBlockPool`은 레이어마다 슬랩 크기를 갖는다(`set_layer_slab_blocks`). 전체 레이어는 `ceil(per_slot_ctx / block) * parallel` 블록, 풀 안의 슬라이딩 레이어는 `(ceil(window / block) + 2) * parallel` 블록이다. 둘 다 프롬프트 캐시가 고정할 수 있는 행을 더한다. 풀 밖 레이어는 하한값을 유지한다. 계획한 슬랩을 넘는 레이어는 `paged KV planning miss` 경고를 한 번 남긴다.

### 2.3 예산 계산

`kv_budget = utilization * total - (weights + max(activation peak, cache limit) + v2 workspace)`이다. 두 번째 상한은 `free - max(peak, cache) - workspace - (1 - utilization) * total`이며, 둘 중 작은 값을 쓴다. GB10 실행에서 두 가지를 고쳤다.

- 첫 버전은 활성화 피크와 캐시 한도를 더했다. 캐시가 보관하는 것은 다음 forward가 재사용할 해제된 활성화이므로 같은 바이트를 두 번 센 셈이었다. 그 결과 262144 실행이 47.00 GiB의 KV를 요구하는데 34.29 GiB만 남는다며 시작을 거부했다. 이제는 둘 중 큰 값만 예약한다.
- 프로파일 피크에서 프로파일 forward가 남겨 두는 것(자신의 KV와 logits)을 뺀다. 이는 계획이 이미 레이어별로 센다.

통합 메모리 CUDA 디바이스(GB10, Thor, Orin)에서 드라이버의 여유 메모리 값은 회수 가능한 페이지 캐시를 빼고 계산한다. 방금 디스크에서 읽은 체크포인트도 여기에 포함된다. 그래서 커널의 `MemAvailable`이 더 크면 그 값을 쓴다.

### 2.4 캐시 상한

`MLXCEL_CACHE_LIMIT`가 없으면 캐시 상한은 `1.25 * activation peak`를 2~8 GiB 범위로 제한한 값이다. 8 GiB 상한은 3.3절 스윕에 이슈의 규칙을 적용해 정했다. 규칙은 파생 공식이 최고 TPOT의 3% 안일 때만 유지한다는 것이다.

### 2.5 Gemma 4에는 K == V가 해당하지 않는다

이슈는 K와 V가 같은 텐서인 레이어에 공유 슬랩 하나를 쓰자고 제안했다. Gemma 4에서 공유되는 것은 원시 projection뿐이다. 이후 K에는 `k_norm`(가중치가 있는 RMSNorm)과 부분 회전 RoPE(전체 레이어에서 factor 0.25)가 적용되고, V에는 `v_norm`(`RMSNormNoScale`)만 적용되고 RoPE는 적용되지 않는다. 따라서 캐시되는 K와 V는 다르다. 공유 슬랩을 쓰면 어텐션이 깨지므로 구현하지 않았다. `shared_kv`는 바이트 계산용으로만 기하 타입에 남아 있고, 이를 설정하는 모델은 없다.

### 2.6 게이트

계획은 다음 조건을 모두 만족할 때만 실행된다: `gpu_backend_kind() == Cuda`, 모델이 기하를 보고함, `--kv-cache-budget`이 `auto`, 백엔드가 dense가 아님, `MLXCEL_PAGED_SLAB_BLOCKS` 미설정. Metal과 ROCm은 여기에 도달하지 않으며, `GpuBackendKind::ALL`을 순회하는 테스트가 이를 확인한다.

## 3. 검증 (GB10, sm_121, 128 GB 통합 메모리)

모든 실행 동안 호스트는 다른 세션의 빌드와 테스트로 공유된 상태였다(load average 15~25). 그래서 시간 수치는 참고용이다. 게이트는 정확성과 262144 수용 실행이다.

### 3.1 262144 컨텍스트 수용 실행

기본 플래그로 `mlxcel-server -m models/gemma-4-31b-it-nvfp4 --parallel 32 --ctx-size 262144`를 실행했다.

```
Startup memory plan (--gpu-memory-utilization 0.90): weights 30.39 GiB, activation peak 11.21 GiB, cache limit 8.00 GiB, KV need 47.00 GiB, KV budget 51.59 GiB (utilization cap 67.86 GiB, free-memory cap 51.59 GiB), allocator limit 93.25 GiB profile_tokens=2048
Paged KV slabs: 10 full layers x 9011 blocks, 50 dense (outside the pool) layers
KV capacity: 262144 full-attention tokens (32 sequences at 8192 tokens per slot), sliding layers sized for 32 sequences
```

c=32 512/128 셀은 128/128 요청을 실패 0건으로 끝냈다(TPOT 중앙값 608 ms, 출력 45.0 tok/s). 호스트 전체 사용 메모리(MemTotal - MemAvailable, 다른 사용자 포함)의 최고치는 96.9 GiB로, `0.90 * 121.69 + 2 = 111.5 GiB` 아래였다. NVRM 수는 실행 전후 모두 461이었다.

### 3.2 변경 전후 비교, `--parallel 32 --ctx-size 32768`, 교차 2라운드

변경 전 arm은 `927e71510`의 main이다. 표의 각 칸은 라운드별 값이고, 마지막 열은 라운드별 쌍 차이(변경 후 - 변경 전)다.

| c | TPOT 중앙값 ms (전 / 후) | TTFT 중앙값 ms | 출력 tok/s | 라운드별 TPOT 차이 |
|---|---|---|---|---|
| 1 | 170.6, 159.8 / 163.8, 159.5 | 857, 823 / 837, 817 | 5.6, 6.0 / 5.9, 6.0 | -4.0%, -0.2% |
| 8 | 298.3, 283.0 / 289.1, 285.0 | 3699, 3626 / 3779, 3667 | 23.1, 26.0 / 25.2, 25.7 | -3.1%, +0.7% |
| 32 | 573.9, 558.6 / 559.2, 599.9 | 13968, 13636 / 14064, 13678 | 47.1, 48.3 / 48.1, 44.2 | -2.6%, +7.4% |

c=8과 c=32에서는 라운드마다 차이의 부호가 바뀐다. 부하가 걸린 호스트의 잡음 범위 안이므로 어느 방향도 주장하지 않는다.

### 3.3 캐시 한도 스윕 (브랜치 바이너리, 2라운드)

| 캐시 상한 | c=8 TPOT 중앙값 ms | c=32 TPOT 중앙값 ms |
|---|---|---|
| 파생값 1.25 x peak (14.0 GiB) | 289.1, 285.0 | 559.2, 599.9 |
| 4 GiB | 285.2, 288.8 | 557.6, 586.1 |
| 8 GiB | 281.8, 285.3 | 545.9, 545.7 |
| 16 GiB | 287.1, 281.4 | 565.1, 554.1 |
| 32 GiB | 계획이 거부(1라운드), 287.5 | 계획이 거부(1라운드), 549.2 |

8 GiB 상한이 두 동시성 모두에서 가장 좋았다. 파생값 14 GiB는 c=8에서 1.2% 안이었지만 c=32에서 6.2% 뒤처졌으므로, 파생 공식을 8 GiB에서 자른다. 1라운드에서 32 GiB arm은 시작을 거부했다. 여유 메모리가 더 적었고, 32 GiB 캐시를 빼면 29.50 GiB의 KV 요구에 27.79 GiB만 남았다. 이는 계획이 의도한 거부다. 공유 호스트의 n=2는 약한 근거이므로 B200 후속 작업에서 다시 스윕해야 한다.

### 3.4 테스트

- mlxcel: `memory_estimate` 76, `memory_plan` 8, `model_worker` 46, `gemma4` 314(41 ignored), `cli_input` 170.
- mlxcel-core: `cache::paged` 158, `paged_geometry` 1, `memory::` 27, `per_layer_slab` 1.
- `--features cuda` 범위 clippy와 `cargo fmt --check`는 경고 없이 통과했고, `check_env_var_docs.py`도 통과했다.
- 기하 테스트는 31B 픽스처를 손 계산과 1% 이내로 비교하고, None 기하 테스트는 이전 값을 고정한다.

## 4. 보류

다음 항목은 B200 후속 측정 이슈로 넘긴다.

- B200 c=32 TPOT 목표(138.8 ms)
- `nvidia-smi` 피크 확인
- 262144 수용 실행의 B200 재현

공유 K/V 슬랩은 해당하지 않는다(2.5절).
