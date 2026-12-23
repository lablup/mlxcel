# 기술 보고서: PR #3691 - 배치 디코드의 RoPE와 paged KV 쓰기 실행을 배치 단위로 묶기

**작성일**: 2026-12-02
**상태**: 병합됨 (#3665 종료, 에픽 #3671의 일부)
**언어**: Rust, C++ (브리지와 CUDA JIT 커널)
**위험도**: 중간. CUDA 배치 디코드 경로의 RoPE 커널 선택이 바뀌고, 인플레이스 인덱스 KV 쓰기가 새로 들어간다. Metal, ROCm, CPU는 기본값에서 행별 코드를 그대로 쓴다.

## 요약

CUDA에서 배치 디코드는 이제 계층마다 배치 전체에 대해 RoPE를 한 번 실행한다. pool 기반 paged 경로에서는 KV 쓰기도 슬랩마다 K, V 각각 한 번만 실행한다. 이전에는 행마다 slice, 연산, concatenate가 따로 실행됐다. 백엔드 게이트 `MLXCEL_BATCHED_DECODE_LAUNCHES`는 CUDA에서만 기본으로 켜진다. 행별 코드는 Metal 경로이자 폴백으로 남는다.

GB10에서 Gemma 4 12B, c=8 기준으로 스텝당 RoPE 실행이 689회에서 97회로 줄었다. 97회는 c=1과 같은 수치다. pool 경로에서 스텝당 copy는 Llama 3.1 8B가 1661회에서 515회로, `MLXCEL_PAGED_SLIDING=1`의 Gemma 4가 2028회에서 214회로 줄었다. greedy 출력은 근소 동률 지점을 빼면 `main`과 같다. 그 동률은 MLX의 일반 RoPE 커널과 단일 행 RoPE 커널 사이의 bf16 1 ulp 차이에서 나온다.

## 1. 문제

B200에서 Gemma 4 31B NVFP4를 서빙한 nsys 프로파일(#3650)에서 실행 횟수의 대부분을 행별 소형 커널이 차지했다. 해당 커널은 `copy_v`, `copy_gg_nd`, `rope_single`, `rms_norm_small`, `gather`이고, 실행 횟수가 배치 크기에 비례해 늘었다.

`fast_rope_batched`는 배치를 행으로 잘라 행마다 스칼라 오프셋 RoPE를 부른 뒤 결과를 이어 붙였다. 이유는 전치된 `[B, H, 1, D]` 디코드 텐서의 stride 구조에 있다.

- 이 텐서에서는 배치 stride와 시퀀스 stride가 같다.
- 그 상태로 Metal RoPE 커널을 실행하면 행 `b`에 위치 `offset + b`가 들어간다.

pool 기반 paged 디코드는 계층마다 행별로 slice 2회와 쓰기 2회로 K, V를 추가했다.

## 2. 설계

### 2.1 배열 오프셋 RoPE

MLX `fast::rope`는 이미 `[B]` 오프셋 배열을 받고, CUDA 커널은 축마다 자기 stride로 인덱싱한다. 브리지에 이 오버로드를 `fast_rope_offsets`와 `fast_rope_offsets_with_freqs`로 노출했다.

게이트가 켜져 있으면 다음 세 함수가 이 오버로드를 쓴다.

- `fast_rope_batched`
- `fast_rope_batched_with_freqs`
- 전체 head 입력에 대한 `apply_proportional_rope_batched` (Gemma 4 full-attention 디코드)

세 함수 모두 먼저 `x`를 contiguous로 만들어 배치 stride와 시퀀스 stride를 분리한다. 그다음 스텝마다 int32 오프셋 배열을 하나 만들고 한 번만 호출한다. `B == 1`이면 스칼라 경로를 그대로 쓴다.

### 2.2 배치 paged KV 쓰기

`PagedBlockPool::write_decode_rows`는 호스트 장부 처리를 행마다 `write_prefill`과 똑같이 한다.

- 윈도 정리
- `append_tokens(1)`
- span 사전 확보
- 다른 시퀀스가 참조 중인 블록의 copy-on-write

그다음 슬랩별로 `(배치 행, 슬랩 행)` 쌍을 모으고, 슬랩마다 K, V 각각 한 번의 인플레이스 인덱스 쓰기로 텐서를 옮긴다.

어떤 행이 배치 쓰기로 처리되려면 다음 조건을 모두 만족해야 한다.

- pool이 FP16이다.
- 인플레이스 쓰기가 켜져 있다.
- 대상 블록을 이미 소유하고 있고, 다른 시퀀스와 공유하지 않는다.
- 슬롯 geometry가 맞는다.

조건을 만족하지 않는 행은 같은 스텝 안에서 기존 행별 `write_block`으로 처리된다. `paged_decode_rows`는 `B > 1`일 때 이 경로를 쓴다. 두 행이 하나의 시퀀스 상태를 공유하면 행별 루프로 돌아간다.

MLX `scatter`는 새 배열을 반환하므로 매 스텝 슬랩 전체를 복사하게 된다. 그래서 새 primitive `InplaceScatterRows`(`mlxcelverse/kernels/kv_inplace_scatter.{h,cpp}`)를 만들었다.

- 출력이 대상 버퍼를 공유한다. 기존 인플레이스 slice 쓰기와 같은 방식이다.
- JIT CUDA 커널이 쌍마다 행의 비트를 그대로 복사한다. 원소 크기 1, 2, 4바이트를 지원한다.
- source와 쌍 배열을 입력으로 등록하므로, 스텝의 생산자 연산과의 순서는 그래프가 보장한다.
- 뒤따르는 fused paged 읽기가 이 primitive의 출력에 의존한다.

### 2.3 코드가 필요 없었던 부분

- **q/k norm**: Gemma 4 배치 디코드는 행을 나누기 전에 이미 배치 텐서 전체에 q, k, v norm을 적용한다. nsys에서도 스텝당 `rms_norm` 실행은 배치 크기와 상관없이 두 arm 모두 339회다.
- **K == V 한 번 쓰기**: Gemma 4에서 공유되는 것은 원시 projection뿐이다. 이후 K에는 `k_norm`과 RoPE가, V에는 `v_norm`이 적용되므로 둘은 서로 다르고 따로 써야 한다.
- **MTP verify**: `gemma4.rs`의 행별 RoPE 루프는 `L > 1` verify용이라 변경하지 않았다.

### 2.4 #3676과의 관계

이 이슈가 작성된 뒤 병합된 #3676이 CUDA에서 Gemma 4의 기본 저장 방식을 시퀀스별 dense 캐시로 바꿨다. 그래서 CUDA 기본값에서 배치 paged 쓰기가 실행되는 모델은 pool 계열뿐이다. Llama 3, Qwen 2/2.5/3, Helium과 이를 기반으로 한 VLM이 여기에 해당한다. Gemma 4에서 이 경로를 쓰려면 `MLXCEL_PAGED_SLIDING=1`이 필요하다.

dense Gemma 4 경로에는 행별 attend(`attend_batched_rows`의 행 slice와 출력 concatenate)가 남아 있다. 그래서 이 경로의 copy 횟수는 여전히 배치 크기에 비례하고, 이 부분은 #3667/#3668에서 다룬다.

### 2.5 게이트

`batched_decode_launches_from(env, backend)`의 동작은 다음과 같다.

- 1/true/on/yes와 0/false/off/no를 받는다.
- 값이 없으면 `backend == Cuda`를 돌려준다.

테스트는 `GpuBackendKind::ALL`을 모두 확인한다. 인덱스 쓰기 커널은 CUDA에서만 컴파일되고, 다른 백엔드에서는 `inplace_scatter_rows_available()`이 false를 돌려준다. 따라서 Metal에서 게이트를 강제로 켜도 KV 쓰기는 행별로 실행된다.

## 3. 검증 (GB10, sm_121)

### 3.1 디코드 스텝당 실행 횟수

실행 횟수는 forward 스텝 수로 나눈 값이다. 스텝 수는 스텝마다 한 번 실행되는 greedy `arg_reduce` 횟수로 셌다.

Gemma 4 12B 4-bit, CUDA 기본값:

| arm | c | steps | rope/step | copy/step | kv_scatter/step | rms_norm/step | launches/step | GPU ms/step |
|---|---|---|---|---|---|---|---|---|
| main-aa52c2f6e | 1 | 137 | 97 | 106 | 0 | 339 | 1272 | 68.2 |
| 3665 | 1 | 137 | 97 | 106 | 0 | 339 | 1272 | 71.3 |
| main-aa52c2f6e | 8 | 144 | 689 | 2243 | 0 | 339 | 4816 | 105.0 |
| 3665 | 8 | 144 | 97 | 1058 | 0 | 339 | 3038 | 102.5 |
| main-aa52c2f6e | 32 | 295 | 1336 | 4528 | 0 | 338 | 8628 | 98.6 |
| 3665 | 32 | 168 | 97 | 3595 | 0 | 339 | 7852 | 118.3 |

Llama 3.1 8B 4-bit, pool paged 디코드, c=8:

| arm | c | steps | rope/step | copy/step | kv_scatter/step | rms_norm/step | launches/step | GPU ms/step |
|---|---|---|---|---|---|---|---|---|
| main-aa52c2f6e | 8 | 144 | 459 | 1661 | 0 | 64 | 3288 | 67.5 |
| 3665 | 8 | 144 | 63 | 515 | 56 | 64 | 1722 | 63.0 |

Gemma 4 12B 4-bit, `MLXCEL_PAGED_SLIDING=1`, c=8:

| arm | c | steps | rope/step | copy/step | kv_scatter/step | rms_norm/step | launches/step | GPU ms/step |
|---|---|---|---|---|---|---|---|---|
| main-aa52c2f6e | 8 | 144 | 689 | 2028 | 0 | 339 | 4525 | 105.5 |
| 3665 | 8 | 144 | 97 | 214 | 81 | 339 | 2200 | 103.5 |

### 3.2 greedy 일치와 근소 동률

모든 실행은 64 토큰, temperature 0으로 했다. `main`과 비교한 결과는 다음과 같다.

- Llama 3.1 8B(배치 쓰기 활성): 12/12 행 일치
- Gemma 4 31B NVFP4 기본 경로: 11/12 행 일치
- Gemma 4 12B paged 경로: 서로 다른 프롬프트 8행 중 5행 일치. 같은 프롬프트 4행은 같은 지점에서 한 번 갈라진다.

원인을 좁히려고 두 가지를 추가로 실행했다.

- 게이트를 끄면 브랜치 출력이 모든 행에서 `main`과 일치했다.
- 인플레이스 쓰기만 끄면(KV는 행별로 쓰고 RoPE는 배치) 12B의 불일치가 그대로 남았다. 따라서 원인은 KV 쓰기가 아니라 RoPE다.

Gemma 4 비례 주파수 테이블로 만든 bf16 단위 테스트에서 두 방식은 원소 하나가 1 ulp 다른 것을 빼면 비트 단위로 같았다. 그 원소도 f32 기준값과의 거리는 두 방식이 같다.

갈라진 토큰은 모두 `main` 자신의 logprob에서 근소 동률이었다. 상위 2개 후보의 차이는 0에서 0.375였고, bf16 logprob의 표현 간격은 0.125다.

### 3.3 서빙 (Gemma 4 31B NVFP4, 1라운드)

`models/gemma-4-31b-it-nvfp4`를 `--parallel 32 --ctx-size 32768`로 띄우고, 약 512 토큰의 무작위 프롬프트에 출력 128 토큰(`ignore_eos`)으로 측정했다. 요청 수는 c=1에서 16개, 나머지에서 4c개다. 이 CUDA 기본 경로에서 Gemma 4는 dense 행을 쓰므로, 이 표는 배치 RoPE 변경만 측정한다.

라운드 1만 완료했다(n=1).

- 브랜치 arm이 끝난 뒤 커널 로그에 `NV_ERR_NO_MEMORY` 한 줄이 새로 찍혔다. 시각은 18:12:20으로, 해당 arm의 c=32 구간이었다.
- 그 시점의 호스트 전체 최대 사용량은 81.6 GiB였다. `main` arm의 최대치는 83.4 GiB였다.
- 이 호스트에서는 NVRM 메모리 부족이 한 번이라도 나오면 멈추는 규칙이 있어서, 측정을 여기서 중단했다.

호스트는 다른 세션의 작업과 함께 쓰였다. 각 arm 시작 시점의 상태는 다음과 같다.

- `main` arm: 1분 load average 4.3, 가용 메모리 109 GiB
- 브랜치 arm: 1분 load average 2.3, 가용 메모리 104 GiB

공유 호스트에서 n=1로 잰 값이라 수치는 참고용이다. 이 정도 잡음 안에서는 어느 방향의 차이도 주장하지 않으며, 병합 조건으로도 쓰지 않는다.

| c | ok/failed (main / branch) | TPOT median ms (main / branch, delta) | TTFT median ms (main / branch) | output tok/s (main / branch) |
|---|---|---|---|---|
| 1 | 16/0 / 16/0 | 155.0 / 156.9 (+1.2%) | 795 / 790 | 6.26 / 6.18 |
| 8 | 32/0 / 32/0 | 280.9 / 265.5 (-5.5%) | 3563 / 3484 | 26.12 / 27.54 |
| 32 | 128/0 / 128/0 | 536.9 / 477.7 (-11.0%) | 13236 / 12842 | 50.28 / 55.70 |

## 4. 보류

다음 항목은 B200 후속 측정 이슈로 넘긴다.

- 스텝당 GPU 시간 기준(c=32가 c=1의 1.5배 이내)
- B200 서빙 표
- 대상 체크포인트의 nsys 캡처

GB10의 기본 dense Gemma 4 경로에서는 c=32의 스텝당 GPU 시간이 c=1의 1.66배이고, 이 기준을 넘게 만드는 연산은 행별 dense attend다.
