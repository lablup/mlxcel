# 기술 보고서: PR #3695 - CUDA 디코드 스텝에서 호스트 생성 입력 제거

**작성일**: 2026-12-02
**상태**: 열린 드래프트 (#3667 종료 예정, 에픽 #3671의 일부)
**언어**: Rust, C++ (브리지, CUDA 스테이징 모듈, 할당자 오버레이 변경)
**위험도**: 중간. 모든 CUDA 디코드 스텝이 작은 정수 입력을 하나의 영구 디바이스 버퍼에서 읽고, pool 기반 스텝은 패드 행을 추가로 실행한다. 둘 다 CUDA에서 기본으로 켜지며 끄는 스위치가 있다(`MLXCEL_STEP_INPUTS=0`, `MLXCEL_DECODE_PADDING=0`). Metal, ROCm, CPU는 바뀌지 않았고 켤 수도 없다.

## 요약

CUDA에서 스케줄러의 디코드 스텝은 더 이상 스텝 입력을 매번 새 호스트 배열로 만들지 않는다. 토큰 id, RoPE 오프셋, paged 페이지 테이블과 plan 배열, KV 쓰기 슬롯, token-bias 행을 pinned 스테이징 슬롯에 쓴다. 지연 평가되는 업로드 노드 하나가 이를 스케줄러 수명 동안 주소가 고정된 디바이스 버퍼로 옮기고, 커널은 그 버퍼의 타입 지정 뷰를 읽는다. pool 기반 디코드 스텝은 `decode_bucket_for`가 정한 버킷 크기로 패딩된다. 이 함수는 #3668의 그래프 캡처가 키로 쓸 함수이기도 하다. CUDA 할당자 오버레이는 자신이 내준 unified 버퍼 수를 세고, `/metrics`가 그 수와 패딩된 스텝 수를 노출한다.

GB10에서 정상 상태 디코드 스텝당 unified 버퍼 요청은 측정한 모든 경로에서 0이 됐다. 이전 값은 Llama 3.2 1B pool 경로 163, `MLXCEL_PAGED_SLIDING=1`의 Gemma 4 12B 483, dense Gemma 4 12B 99였다. greedy 출력은 실행한 모든 조건에서 `main` 바이너리와 같다(f16 pool은 모든 토큰). 이 PR이 스텝을 그래프 캡처 가능하게 만들지는 않는다. 호스트 배열이라는 장애물을 없애고, #3668에 남은 호스트 입력의 짧은 목록을 넘긴다.

## 1. 문제

#3667의 목표는 디코드 스텝에서 할당을 없애 #3668이 스텝을 CUDA 그래프로 캡처해 재생할 수 있게 하는 것이다. 그래프는 고정된 디바이스 주소를 재생한다. 따라서 매 스텝 호스트 slice로 만드는 입력(`mx::array(host_data, ...)`, 매번 새 unified 버퍼를 받는다)은 드라이버가 그 아래에서 무엇을 하든 재생을 깨뜨린다.

이슈는 프로파일링 구간마다 약 99k회의 `cudaMallocManaged` / `cudaFree` 호출을 근거로 들었다. 이 수치는 스텝 사이에 할당자 캐시를 비우던, 병합되지 않은 #3650 브랜치에서 나왔다. `main`은 그렇게 한 적이 없다(`clear_cache_between_steps`, `MLXCEL_STEP_CACHE_CLEAR`는 main에 없고 이 PR도 추가하지 않는다). 그래서 MLX의 크기 키 버퍼 캐시가 이미 호스트 배열을 처리하고 있었고, GB10에서 `main`은 이 PR 이전에도 이슈의 nsys 기준 아래였다. 그래도 배열 요청은 매 스텝 있었고, 그 스텝별 요청이 #3668을 막는 요인이다.

## 2. 설계

### 2.1 카운터는 드라이버 호출이 아니라 요청을 센다

`main`에서는 캐시가 배열을 흡수하므로, 드라이버 호출 수는 변경 전후 모두 0에 가깝게 나와 아무것도 증명하지 못한다. 그래서 `mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp` 오버레이에 relaxed atomic 세 개를 추가했다.

- `requests`: 스칼라 pool의 8바이트 블록보다 큰 unified 버퍼로 결정된 모든 `malloc_async`. 캐시 조회 전에 센다.
- `moves`: 호스트가 읽어서 unified 메모리로 옮겨진 디바이스 버퍼.
- `driver_allocs`: `unified_malloc` 호출.

`mlxcel_core::memory::unified_alloc_count()`는 `requests + moves`를 돌려준다. `/metrics`는 이를 `mlxcel_cuda_unified_buffer_requests_total`로 내보낸다(이름은 requests지만 값에는 moves가 포함된다). 옆에 `mlxcel_batch_decode_padded_steps_total`도 있다. CUDA가 아니면 0이다.

8바이트 하한은 사각지대다. 원소 하나짜리 int32 배열은 스칼라 pool로 가서 세지지 않는다. 따라서 카운터가 평평하다고 해서 스텝에 호스트 배열이 없다는 뜻은 아니다(4.1 참고).

### 2.2 디바이스 버퍼 하나, 스테이징 슬롯 둘, 지연 업로드

상태는 `mlxcelverse/kernels/step_inputs.{h,cpp}`에 있다. 계획된 용량의 디바이스 버퍼 하나, 같은 크기의 pinned 호스트 스테이징 슬롯 둘, 슬롯마다 CUDA 이벤트 하나다.

- `stage`는 호스트 값을 현재 슬롯에 복사하고 지연 `StepInputsView` 배열을 돌려준다. 이 배열은 디바이스 버퍼의 특정 오프셋에 대한 타입 지정 뷰다. 모든 뷰는 현재 generation의 `StepInputsUpload` 노드 하나에 의존한다.
- 어떤 소비자가 평가되면 업로드 노드의 `eval_gpu`가 먼저 `encoder.commit()`을 호출한다. 그래서 이미 인코딩된 커널 중 이전 내용을 읽는 것들이 덮어쓰기 전에 실행된다. 그 다음 사용한 구간마다(head와 tail, 그래서 generation당 최대 두 번) MLX 스트림에 `cudaMemcpyAsync`를 하나씩 내고 슬롯의 이벤트를 기록한다.
- `begin_step`은 다른 슬롯으로 바꾸고, 그 슬롯의 마지막 복사가 끝나지 않았을 때만 이벤트를 기다린다. lookahead 파이프라인은 스텝 N의 복사가 아직 큐에 있을 때 스텝 N+1을 만들기 때문에 슬롯이 둘이다. 측정한 fused와 lookahead 조건에서 50스텝 동안 `slot_waits`는 0, 업로드는 스텝당 한 번이었다.

디바이스 버퍼는 둘이 아니라 하나다. 다음 스텝의 업로드가 그 버퍼를 덮어쓰며, 정확성은 스트림 순서와 복사 전 commit에 기댄다.

순서는 명시적 업로드 호출이 아니라 그래프에서 나온다. 이슈 본문은 `V2Context::from_persistent`와 `mlxcel_step_inputs_upload` 함수를 제안했지만 둘 다 만들지 않았다. 소비자는 `stage_i32` / `stage_i32_tail` / `stage_f32`를 호출하고, 복사가 실패하면 해당 스텝의 eval 오류로 CUDA 오류 문자열과 함께 드러난다. 나머지가 스테이징되기 전에 스텝 일부가 평가되면, 그 뒤의 배열은 자기 업로드를 가진 새 generation을 연다. 그래서 한 스텝이 두 번보다 많이 복사할 수 있다. 3.1의 표에서 tail 배열이 있는 경로는 스텝당 약 2회, dense Gemma는 약 1회다.

다음 `begin_step` 이후에 평가된 뷰나 업로드는 다른 스텝의 값을 읽는 대신 예외를 던진다. `unevaluated` 카운터와 한 번만 나오는 경고가 스텝이 남긴 뷰를 알려 준다.

버퍼에는 head 영역(배치 크기에만 의존하는 배열, 호출 순서대로 오프셋 0부터)과 tail 영역(CSR 페이지 인덱스처럼 길이가 바뀌는 배열, 끝에서부터 아래로)이 있다. 그래서 페이지 수가 바뀌어도 고정 크기 배열의 오프셋은 유지된다.

### 2.3 스테이징이 적용되는 곳

`StepInputScope`는 스케줄러의 버퍼를 thread-local에 설치한다. 스코프 안에서 스테이징 헬퍼는 뷰를 돌려주고, 밖에서는 정확히 `from_slice_i32` / `from_slice_f32`다. thread-local이 `Rc`를 소유하므로 스코프가 순서와 다르게 drop돼도 dangling 버퍼가 남지 않는다(리뷰 수정 사항).

헬퍼로 바뀐 호출 지점: 디코드 토큰 id, `rope_offsets_array`, `V2Context::build`와 `launch_with_lse`(CSR 배열, request와 tile 인덱스, `o_indptr`), `PagedBlockPool::paged_decode_fused`와 `gather_visible`, 배치 KV 쓰기 슬롯, `apply_token_bias_rows`.

스코프를 여는 곳은 동기 디코드 tick, 단일 행 tick, lookahead prime뿐이다. prefill, speculative와 MTP verify(L > 1), cascade 실행(기본 꺼짐), 행별 sampler 체인은 호스트 배열을 유지한다. lookahead의 다음 스텝 토큰 id는 이미 디바이스에 있으므로 스테이징하지 않는다.

버퍼는 스케줄러의 첫 디코드 스텝(시작 시 warmup)에서 만든다. 버퍼 크기를 정하는 계층별 슬랩 크기(`capacity_for`, 256 KiB에서 64 MiB 사이로 제한)가 생성 이후에 설치되기 때문이다. 들어가지 않는 배치는 그 스텝의 나머지를 호스트 배열로 만들고 한 번 로그를 남긴다.

### 2.4 패드 행은 실제 pool 시퀀스다

`src/server/batch/scheduler/step_rows.rs`의 `decode_bucket_for(rows, max_batch)`는 1, 2, 4, 8, 16, 24, 32, 그 뒤로 16 간격 중 가장 작은 값을 `--parallel`로 상한을 둬서 돌려준다. `rows`가 상한을 넘으면 panic한다. 이 PR과 #3668의 버킷 크기는 이 함수 하나에서 나온다.

패드 행은 paged pool에 열린 평범한 시퀀스다. `Engine::forward_padded`는 패딩된 forward마다 먼저 패드 행을 토큰 하나로 되감는다. 그래서 KV 쓰기는 매 스텝 자기 블록의 두 번째 슬롯에 떨어지고, 입력 토큰은 id 0이며, logits는 샘플링 전에 잘려 나간다. 대안이었던 패드 행마다 빈 CSR 범위를 두는 방식은 시도했다가 버렸다. 페이지가 0인 요청은 paged plan의 요청당 chunk 가정을 깨고 NaN 행을 만들었다. 토큰 하나를 남기면 패드 행이 매 스텝 전에 자기 블록을 소유하게 되고, 이는 #3691의 배치 인플레이스 KV 쓰기가 요구하는 조건이다.

패딩은 버퍼가 켜져 있고, 스텝에 행이 둘 이상이며, 모든 행이 순수 paged 기반일 때만 적용된다. 기본 dense 경로의 Gemma 4와 모델이 소유한 시퀀스 상태는 패딩 없이 실행된다. 그래도 이들의 호스트 배열은 버퍼로 옮겨졌다.

### 2.5 패드 행 회수 경로

패드 행은 어떤 요청도 필요로 하지 않는 pool 슬롯과 KV 블록을 쥐고 있다. 그래서 그것이 필요한 모든 경로가 먼저 돌려받는다.

- **pool 슬롯**: `allocate_sequence_state`는 open이 실패하면 패드 행을 닫고 한 번 더 시도한다. 패드 행 자신은 형제를 밀어내지 않는 `open_sequence_state`를 쓴다.
- **KV 블록**: 디코드 예약, prefill 승인, chunked prefill 예약이 모두 지나는 단일 지점인 `reclaim_blocks`가 이제 prefix 축출이나 요청 선점 전에 `PagedBlockReclaimer::release_spare_blocks`를 호출한다. 리뷰에서 prefill 승인과 chunk 예약 경로에 이것이 빠진 것을 찾았고 46fa9137d에서 고쳤다.
- **압박 상황의 open**: 여유 블록이 실제 행의 필요량과 승인 헤드룸의 합을 넘지 않으면 패드 행을 열지 않는다. 바쁜 pool에서 tick마다 열었다 닫는 순환을 막는다.
- **유휴**: 배치가 비면 모든 패드 행을 닫으므로, 유휴 스케줄러는 자기 시퀀스나 블록을 갖지 않는다.

어느 것도 얻지 못하면 스텝은 패딩 없이 실행되고 한 번 로그를 남긴다.

### 2.6 Metal 게이트

`step_inputs::enabled_from(env, backend)`는 백엔드가 CUDA가 아니면 환경 변수와 관계없이 false다. 환경 변수는 기능을 끄는 것만 할 수 있다. `padding_enabled_from`은 버퍼를 전제로 한다. Metal, ROCm, CPU에서는 스케줄러가 버퍼를 만들지 않고, 스코프가 활성화되지 않으며, 모든 헬퍼가 `from_slice_*`다. 단위 테스트가 모든 백엔드를 확인한다.

업로드는 pinned 메모리에서의 CUDA 스트림 복사이고 다른 백엔드용 구현이 없다. Metal의 unified 메모리에는 이 PR이 없애는 managed 메모리 비용이 없다. 그러므로 이 게이트는 Metal 이식을 미룬 것이 아니라 필요 없다고 판단한 것이다.

## 3. 검증 (GB10, sm_121)

### 3.1 요청과 드라이버 호출

약 430 프롬프트 토큰의 greedy 요청 4개 동시 실행, `--parallel 8 --ctx-size 65536`, 10초 정상 상태 구간. "스텝당 요청"은 `/metrics` 값이고, "이전"은 같은 바이너리에 `MLXCEL_STEP_INPUTS=0`을 준 것이다. nsys 열은 구간당 수치이고, 괄호 안은 구간의 스텝 수다.

| 구성 | 스텝당 요청 | `cudaMallocManaged` | `cudaFree` / `cudaFreeAsync` | `cudaMallocAsync` | 이후 `cudaMemcpyAsync` |
|---|---|---|---|---|---|
| Llama 3.2 1B 4bit, pool | 163 -> 0 | 18, 16 -> 0 | 0 / 6, 7 -> 0 / 0 | 0 -> 1 | 1990 (994 스텝) |
| Gemma 4 12B 4bit, `MLXCEL_PAGED_SLIDING=1` | 483 -> 0 | 0 -> 0 | 0 -> 0 | 204, 176 -> 176 (약 126 스텝) | 254 |
| Gemma 4 12B 4bit, 기본 dense | 99 -> 0 | 0 -> 0 | 0 -> 0 | 322, 322 -> 322, 322 (약 118 스텝) | 117 |

Gemma에 남은 `cudaMallocAsync`(스텝당 1.4에서 2.7회, 이슈 기준 8 이하)는 변경 유무와 관계없이 같다. 더 추적하지 않았다. Llama의 스텝당 `cudaGraphLaunch`는 17.2로 변함없다. nsys 행은 최종 커밋이 아니라 a19f08101에 패드 행 축출 변경을 더한 상태에서 측정했다. 아래의 카운터와 일치성 실행은 최종 커밋 기준이다.

서버 smoke 실행 전체(prefill 포함)에서 기본값 대 끄기 스위치: 161 대 18458 요청(Llama 3.2 1B f16 pool), 226 대 18462(FP8 pool), 1338 대 13810(Gemma 4 12B 기본), 1728 대 61093(FP8를 쓴 Gemma 4 12B paged sliding), 351 대 31544(Qwen3 1.7B).

### 3.2 테스트

- 서버 테스트 `scheduler_step_inputs`(Llama 3.2 1B 4bit, 4행, 정상 상태 50스텝)는 gather, fused v2, lookahead 조건에서 unified 요청 +0을 보였다. `main`에 카운터만 더한 상태에서는 +12150, +8630, +12132였다. Gemma 4 12B 조건은 `MLXCEL_PAGED_SLIDING=1` 유무 모두 +0이다. `main` 병합 후 f16 pool 8/8, FP8 pool 8/8로 통과한다.
- `step_inputs` 단위 테스트(13개)는 값, 고정 디바이스 주소, 다음 스텝의 스테이징 이후에도 살아남는 진행 중 스텝, stale 평가 오류, 넘침 폴백, 순서가 바뀐 스코프 drop, 음수와 과대 shape, 게이트를 다룬다.
- `block_reclaim` 31개 통과(패드 행 회수 테스트 7개 포함). `batch::scheduler` 349개, core `paged_` 285개 통과.

### 3.3 greedy 일치성

`mlxcel-server`에서 `main` 11f1c0ab4 바이너리와 비교, 64 토큰, 각각 두 번 반복, 반복끼리 대응해 비교(`main` 자체의 두 반복도 c=5와 Gemma에서 한 행씩 다르다).

- Llama c=4: 4/4.
- Llama c=3을 4로 패딩: 3/3.
- Llama c=5를 8로 패딩: 5/5.
- Gemma 4 12B 기본 4/4, `MLXCEL_PAGED_SLIDING=1` 4/4.

패딩 켜기 대 끄기: 4행 버킷의 3개 행이 gather, fused, lookahead 조건에서 요청마다 같은 greedy 토큰 114개를 낸다.

### 3.4 시간 측정 (참고용)

공유 호스트, 부하 2.4에서 8.8, n=2. c=8에서 Llama 3.2 1B 초당 디코드 스텝: `main` 93, 90, 브랜치 90, 90(쌍별 -3.2%, -0.6%). 패딩 켜기 대 끄기: c=3에서 119, 115 대 109, 112, c=5에서 78, 83 대 77, 81. 어느 방향으로도 속도 주장을 뒷받침하지 않는다. c=1/8/32 서빙 표는 이 에픽에서 시간 측정은 선택 사항이라는 2026-12-02 결정에 따라 돌리지 않았다.

## 4. 남은 항목

### 4.1 #3668이 아직 해야 할 일

카운터가 0인 것은 그래프 캡처의 필요조건이지 충분조건이 아니다.

- **`V2Context::launch_with_lse`의 `params`**: paged v2 실행마다 만드는 원소 하나짜리 int32 배열(`pages_per_chunk`)이다. 8바이트 스칼라 pool에 들어가므로 카운터에 보이지 않는다. 캡처 전에 상주 버퍼로 옮겨야 한다.
- **cascade 실행 배열**: cascade 경로는 기본으로 꺼져 있고 호스트 배열을 유지했다.
- **FP8 `full_f32` 스케일 상수**: 체크포인트가 1.0이 아닌 KV 스케일을 선언할 때 만들어진다.
- **sampler 스칼라**: fused sampler의 temperature, top-p, top-k, seed는 배열이 아니라 커널 실행 인자로 값 전달된다. 남은 호스트 배열은 아니지만, 캡처된 그래프는 커널 인자를 고정하므로 #3668은 이를 버퍼로 옮기거나 값이 바뀔 때 다시 캡처해야 한다.
- **버킷별로 고정되지 않은 스테이징 레이아웃**: C++ `stage`는 오프셋 고정을 위한 `reserve_bytes` 인자를 받지만 브리지는 항상 0을 넘긴다. head 오프셋은 호출 순서를 따르므로, 선택적 배열(어떤 스텝에는 있고 어떤 스텝에는 없는 token-bias 행)이나 거부된 배열이 그 뒤의 모든 오프셋을 밀어낸다. 따라서 같은 버킷 안에서도 뷰의 오프셋이 스텝마다 같다는 보장이 없다. #3668은 고정 뷰 오프셋에 기대기 전에 버킷별 슬롯을 예약해야 한다. 이는 PR 본문의 주장이 아니라 코드를 읽고 내린 판단이다.
- **dense Gemma 4 attend**: #3691 보고서는 행별 dense attend(`attend_batched_rows`의 행 slice와 concatenate)를 #3667/#3668로 미뤘다. 이 PR은 dense Gemma의 호스트 배열을 버퍼로 옮겼지만 패딩도 attend 재작성도 하지 않았다. 행별 copy는 남아 있고 이 항목은 #3668의 몫이다. 마찬가지로 #3668 끝으로 미뤄진 `MLXCEL_PAGED_SLIDING` 기본값 결정이 이 항목의 비중을 정한다.

### 4.2 FP8 배치 모양 관찰

FP8 pool(#3666/#3693, 이 브랜치에 병합됨)에서는 긴 생성의 후반에 요청의 greedy 토큰이 배치 모양에 따라 달라진다. `MLXCEL_STEP_INPUTS=0`이고 패딩이 없을 때, Llama 3.2 1B에서 요청 0을 단독으로 돌린 결과와 3개나 4개 배치 안에서 돌린 결과가 47번째 토큰 근처에서 갈라진다. f16 pool에서는 그렇지 않다. 그 결과 160 토큰 생성에서 패딩한 FP8 실행과 패딩하지 않은 FP8 실행이 약 100번째와 150번째 토큰 사이에서 갈라진다. 각 조건은 결정적이고 64 토큰 실행은 일치한다. 그래서 패딩 테스트의 FP8 조건은 처음 32 토큰만 비교하고, f16 조건은 모든 토큰을 비교한다.

이 효과는 이 PR이 만든 것이 아니다. 스테이징과 패딩이 없어도 나타난다. fused FP8 디코드 커널이 배치 모양에 불변이 아닌 성질로 보인다. #3668에 중요한 이유는 패딩이 설계상 배치 모양을 바꾸기 때문이다. FP8 pool에서는 긴 생성에서 패딩한 출력을 패딩하지 않은 출력과 토큰 단위로 같게 유지할 수 없다. FP8 일치성을 게이트로 쓰기 전에 #3666에 대한 후속 이슈가 필요하다.

### 4.3 알려진 빈틈과 잠재 위험

- **stale 뷰 실패 (잠재, MEDIUM)**: 다음 `begin_step` 이후 평가된 뷰는 예외를 던진다. 따라서 KV 쓰기가 스텝 logits의 조상이 아닌 모델 계열은 모든 CUDA 디코드 스텝이 실패한다. 측정한 모든 조건에서 `unevaluated`는 0이었고 그렇지 않으면 한 번 경고하지만, 모든 계열을 다루는 테스트는 없다. 새 모델 계열을 CUDA에서 돌릴 때는 이 경고부터 확인해야 한다.
- **시작 메모리 계획 밖의 메모리 (LOW)**: 버퍼 크기는 #3680 메모리 계획 이후에 정해지며, 계획이 세지 않는 디바이스 메모리 최대 64 MiB와 pinned 호스트 메모리 2 x 64 MiB를 쓸 수 있다. GB10 테스트 구성에서 버퍼는 수백 KiB다.
- **패드 행 회계 (LOW)**: `paged_prefill_room`(배치 prefill 창)과 prompt-lookup verify 적합성 검사는 회수 없이 여유 블록을 센다. 그래서 패드 행이 배치 prefill을 줄이거나 verify 스텝을 일반 디코드로 바꿀 수 있다. 버킷이 줄어든 뒤 남는 패드 행은 배치가 비거나 회수가 실행될 때까지 열려 있고, `active_count()` 게이지에 포함된다.
- **문서 표현**: `docs/CONTINUOUS_BATCHING.md`의 새 절은 스테이징되는 배열에 "the sampling parameters"를 포함한다. 코드상 스테이징되는 것은 token-bias 행뿐이고 sampler 스칼라는 값으로 전달된다.

### 4.4 B200 후속 측정 이슈로 미룬 항목

- Gemma 4 31B NVFP4에서 25초 c=8 512/128 구간의 nsys(managed와 `cudaFree` 합 100 미만, 스텝당 `cudaMallocAsync` 8 이하).
- 3% 회귀 기준을 둔 c=1, 8, 32 서빙 표와 31B 수치 전부. 이 PR에서는 31B를 로드하지 않았다.
- 버킷 사이 패딩 비용, 특히 7행 amortizing 커널을 넘어 8로 패딩되는 5에서 7행.

이 보고서의 어떤 내용도 B200 측정에 기반하지 않는다.

## 5. 학습 포인트

- 캐시가 없애려는 비용을 가리고 있다면 드라이버 호출이 아니라 요청을 세야 한다. 이슈의 드라이버 호출 수치는 캐시를 무력화한 브랜치에서 나왔다. `main`에서는 이미 낮았고, 스텝이 여전히 그래프 재생을 깨는지는 요청 카운터만 보여 준다.
- 지연 그래프를 통한 순서 보장은 새 동기화 계약 없이 업로드를 올바르게 유지한다. 업로드는 스테이징된 모든 뷰의 조상이므로 어떤 소비자보다 먼저 실행되고, 복사 전 commit이 이전 내용을 읽는 커널을 보호한다.
- 패드 행은 실제 시퀀스여야 한다. 빈 범위가 더 싸 보이지만 하위 커널이 기대는 불변식(요청당 chunk 하나, 소유한 대상 블록)을 깬다. 실제 시퀀스로 만들고 나면 자원을 해제하는 모든 경로가 이를 먼저 해제해야 하고, 그 자리는 회수의 단일 지점이다.
- 카운터에는 임계값이 있다. 이 카운터를 싸게 만드는 8바이트 하한이 `params` 배열을 가린다. 그래서 #3668의 남은 작업 목록은 지표가 아니라 호출 지점을 읽어서 만들어야 한다.
