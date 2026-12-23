# 기술 보고서: PR #3714 - CUDA 디코드 스텝을 버킷별 그래프로 캡처하고 재생

**작성일**: 2026-12-03
**상태**: 열린 드래프트 (#3668 종료 예정, 에픽 #3671의 일부)
**언어**: Rust, C++ (CUDA 인코더 오버레이 변경, 새 step-graph 브리지 모듈, 스텝 입력 스테이징 변경)
**위험도**: 중간에서 높음. CUDA에서 조건을 만족하는 greedy 디코드 스텝은 이제 평가하지 않고 이전 스텝에서 캡처한 그래프를 launch해서 답할 수 있다. 키가 틀리면 다른 스텝의 버퍼로 계산한 토큰이 반환된다. 이 PR은 CUDA에서 `MLXCEL_PAGED_SLIDING`도 다시 기본으로 켠다. 그래서 Gemma 3와 Gemma 4가 paged pool로 옮겨지고, FP8 KV를 선언한 체크포인트는 FP8 pool을 쓰게 된다. 끄는 스위치: `MLXCEL_DECODE_GRAPHS=0`, `MLXCEL_PAGED_SLIDING=0`. Metal, ROCm, CPU에서는 디코드 그래프를 켤 수 없다.

## 요약

#3695는 CUDA 디코드 스텝의 스텝별 입력을 모두 하나의 영구 디바이스 버퍼로 옮기고, pool 기반 스텝을 버킷 크기로 패딩했다. 이 PR은 그 위에서 조건을 만족하는 디코드 스텝을 한 번 CUDA 그래프 하나로 캡처하고, 같은 키를 가진 이후 스텝마다 그 그래프를 launch한다. 재생 스텝의 비용은 `cudaGraphLaunch` 한 번, 스테이징 입력 업로드 한 번, 샘플링된 토큰 readback 한 번이다. `main`이 매 스텝 호출하는 `cudaGraphAddKernelNode`, `ExecUpdate`, `Instantiate`, `Destroy`는 호출하지 않는다.

캡처는 `cudaStreamBeginCapture`가 아니라 CUDA 인코더 오버레이에 새로 넣은 스텝 캡처 모드로 한다. MLX가 커밋마다 CUDA 그래프를 만드는 경우와 커널을 직접 launch하는 경우(`MLX_USE_CUDA_GRAPHS=0`, mlxcel이 Gemma 4에 설정한다) 모두에서 동작한다. 재생 키는 스텝의 지연 그래프, 입력 주소, 작은 상수, 스테이징 레이아웃, 샘플러 값의 해시다. launch 전에는 primitive 단위와 주소 단위로도 한 번 더 확인한다. GB10 nsys에서 스텝당 `cudaGraphLaunch`는 1번이다. `main`에서는 Llama 3.2 1B가 17.2번, paged 경로의 Gemma 4 12B는 커널 직접 launch 1341번이었다. 같은 스텝 구조의 평가와 재생을 비교하면 시험한 모든 모델과 버킷에서 토큰이 같았다.

재생 스텝은 동기식이다. 그래서 기본 설정에서는 lookahead 파이프라인이 처리할 수 있는 다중 행 틱을 파이프라인에 남긴다. GB10에서 paged Gemma 4 12B 경로가 요청 1, 4, 8개 모두에서 dense ring보다 빨랐기 때문에 CUDA 기본값을 다시 paged sliding state로 바꿨다. 이 보고서의 어떤 수치도 B200 측정이 아니다.

## 1. 문제

CUDA에서 디코드 스텝의 호스트 시간은 대부분 지연 MLX 그래프를 평가하는 데 쓰인다. 커널마다 `cudaGraphAddKernelNode`가 하나씩 생긴다. 인코더 커밋(커널 20~100개마다 한 번)마다 `cudaGraphExec_t`를 찾거나 갱신하거나 인스턴스화하고, launch한 뒤 빌더 그래프를 파괴한다. GB10의 Llama 3.2 1B에서는 스텝당 `AddKernelNode` 345번, 그리고 `Create`, `ExecUpdate`, `AddDependencies`, `Destroy`, `cudaGraphLaunch`가 각각 17.2번이다. Gemma 4는 MLX CUDA 그래프를 끈 채(#688) 실행되므로 스텝 하나가 커널 직접 launch 1341번이다.

#3668은 버킷을 키로 하는 스텝 전체 캡처와 재생을 요구했다. #3667/#3695는 재생이 따라갈 수 없는 스텝별 호스트 배열을 없앴고, 남은 장애물 목록을 넘겼다(이 PR이 그중 무엇을 해결했는지는 5.1절). 함께 넘어온 문제가 하나 더 있다. #3676은 B200 회귀(Gemma 4 31B NVFP4, pp512/tg128에서 63.1에서 50~51 tok/s로 하락) 때문에 CUDA에서 `MLXCEL_PAGED_SLIDING`을 껐다. 에픽의 규칙은 정확성 확인을 거친 뒤 paged가 느리지 않을 때만 다시 켜는 것이었다. dense ring 캐시는 매 스텝 모양이 바뀌므로 재생할 수 있는 경로는 paged뿐이다.

## 2. 설계

### 2.1 스트림 캡처가 아니라 인코더 안의 스텝 캡처

스텝마다 그래프 하나를 얻는 방법으로 두 가지를 검토했다.

- **일반 평가를 `cudaStreamBeginCapture`로 감싸기.** 측정이 아니라 분석으로 기각했다. 평가 중에 MLX는 스트림 순서 할당을 하고 스트림에 이벤트를 기록하는데, 스트림 캡처는 이것까지 그래프에 넣는다. 그러면 재생할 때마다 캡처한 스텝의 할당과 이벤트 기록이 반복된다.
- **인코더 오버레이의 스텝 캡처 모드**(`src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/device.cpp`). 이 방식을 택했다. `begin_step_capture`와 `end_step_capture` 사이에서는 `commit_impl`이 launch 없이 반환하고 `needs_commit`은 false다. `synchronize`는 예외를 던진다. 캡처된 것은 아직 아무것도 실행되지 않았으므로 호스트가 읽으면 쓰이지 않은 버퍼를 보게 되기 때문이다. 한 번의 `mx::eval`이 만드는 모든 커널 노드와 cuBLAS 자식 그래프가 `cudaGraph_t` 하나에 모인다. `end_step_capture`는 간선을 한 번 추가하고(`finish_graph_edges`), 그래프를 launch하지 않은 채 인스턴스화하며, 인코더의 임시 버퍼를 `StepGraphCapture::held`로 넘긴다. `launch_step_graph`는 대기 중인 작업을 커밋한 뒤 exec를 launch한다.

인코더의 나머지 부분(의존성 추적기, 커널 노드 생성, 자식 그래프)은 바꾸지 않고 그대로 쓴다. 그래서 캡처는 즉시 평가가 내보낼 노드를 정확히 그대로 본다. 부수 효과로, 캡처 중에는 입력과 임시 버퍼가 해제되지 않으므로 그래프 안에서 버퍼가 재사용되지 않는다.

`mlxcelverse/kernels/step_graph.{h,cpp}`가 오버레이를 감싼다(`walk`, `capture`, `mismatch`, `launch`, `read_output`, `adopt`). Rust 쪽 인터페이스는 `mlxcel_core::step_graph`다. `mlxcel_core::engine::decode_graphs::DecodeGraphs`는 엔진 하나의 그래프를 소유하고, 스텝마다 평가, 캡처, 재생 중 무엇을 할지 정한다.

### 2.2 두 가지 의존성 모드

- **MLX CUDA 그래프 켜짐(대부분 패밀리의 기본).** 노드는 인코더 추적기가 버퍼 주소로 도출한 의존성을 그대로 가진다. 캡처 중에는 커밋이 일어나지 않으므로, 원래라면 커밋 경계였던 곳을 넘어서도 이 의존성이 이어진다.
- **`MLX_USE_CUDA_GRAPHS=0`(Gemma 4, #688 그래프 위험 때문에 `src/loading/mod.rs`에서 설정).** 평소에는 커널을 직접 launch하므로 그래프 노드가 아예 없다. 스텝 캡처 중에는 `add_kernel_node_raw`, `add_graph_node`, `CaptureContext`가 그래도 그래프 경로를 탄다. `insert_graph_dependencies`는 각 노드가 바로 앞에 인코딩된 노드에 의존하게 만든다(`step_chain_`, `chain_tail_`). 캡처된 그래프는 직접 launch했을 순서대로 이어진 하나의 체인이므로, #688이 피한 의존성 추적기에 기대지 않는다.

체인 때문에 Gemma 4는 스텝 내부의 동시성을 잃지만, 직접 launch 때도 동시성은 없었다. 코어 테스트는 두 모드 모두에서 실행했다(4.4절).

### 2.3 키가 다루는 범위, 그리고 고정된 값이 재생되지 않는 이유

캡처된 커널 노드는 인자를 고정한다. 버퍼 주소, grid, 스칼라가 그렇다. 설계 원칙은 재생 스텝이 같은 버퍼에 같은 커널을 같은 값 인자로 GPU에 넘겨야 하며, 달라도 되는 것은 스텝 입력 버퍼와 pool의 내용뿐이라는 것이다. 장치는 세 겹이다.

**키**(`engine/decode_graphs.rs`의 `StepKey`):

- `signature`는 `walk`가 지연 그래프를 결정적 후위 순서로 돌며 계산한 64비트 FNV-1a 해시다. 각 노드의 primitive 이름, 출력 모양과 dtype, 스트림, 입력 순번(위상)을 넣는다. `CustomKernel`이면 커널 이름, 소스 해시, grid, block, 공유 메모리, 초기값, 모든 스칼라도 넣는다. 평가가 끝난 leaf마다 내용(호스트 상주, 4096바이트 이하, row-contiguous)을 넣거나, 디바이스 주소와 `nbytes`, `data_size`, stride, contiguity 플래그를 넣는다.
- `layout`은 스테이징된 배열마다 영역, 오프셋, 크기, dtype, 모양을 넣은 해시다(`step_inputs_layout_hash`).
- `notes`는 커널이 값으로 받아서 walk가 볼 수 없는 호스트 값의 해시다. 호출자가 `step_graph::note`로 넣는다. fused 샘플러 파라미터(`note_params`)와, 행별 KV 쓰기 경로의 레이어, 행, 슬롯 오프셋이 여기에 해당한다.

**launch 전마다 하는 두 가지 확인**(`step_graph.cpp`의 `mismatch`):

- 캡처한 leaf 디바이스 주소와, 어느 leaf를 내용으로 키잉했는지를 직접 비교한다. 따라서 64비트 해시 충돌이 있어도 다른 버퍼 위에서 그래프가 launch되지 않는다.
- 모든 노드에 대해 캡처한 스텝의 primitive와 `Primitive::is_equivalent`를 확인한다. MLX 자체 primitive에는 해시가 다루지 않는 파라미터(slice 범위, 축)가 있기 때문이다. `is_equivalent`가 없는 primitive는 불일치로 처리한다. 예외는 `StepInputsView`, `StepInputsUpload`, `CustomKernel`이며, 이들의 파라미터는 각각 레이아웃 해시, 버퍼 주소, `hash_custom_kernel`이 다룬다.

**키 감사**(pr-reviewer 코멘트). Llama 3.2 1B와 Gemma 4 12B 그래프 스텝에 나오는 고유 primitive를 `MLXCEL_DECODE_GRAPH_DUMP`로 뽑고, 각 primitive의 `is_equivalent`가 그 primitive가 가진 파라미터를 모두 다루는지 확인했다.

유지보수자가 알아야 할 범위가 있다. 직접 비교하는 것은 주소와, 내용 키인지 주소 키인지의 구분뿐이다. stride, 크기, 상수 내용, 위상, custom kernel 스칼라, 레이아웃, notes는 64비트 해시에 기댄다(보안 리뷰 등급 LOW). custom kernel 밖에서 값으로 넘기는 호스트 값은 호출자가 `note`를 잊지 않은 곳에서만 보호된다. `CustomKernel` 밖의 새 커널이 스텝별 값을 값 인자로 받으면서 `note`가 없다면, 캡처 당시의 값으로 재생된다. 새 패밀리에서 이를 잡는 도구가 `verify` 모드(재생 후 평가해 비교)다.

키는 두 번째로 나타날 때 캡처된다(기억하는 키 `MAX_SEEN` = 64). 반복되지 않는 구조는 캡처 비용이 들지 않는다.

### 2.4 그래프가 소유하는 버퍼와 pool slab

그래프는 자기 스텝이 할당한 것(중간값과 출력)과, 키로 쓴 작은 호스트 상수를 살려 둔다. 이것이 캡처 아레나이며 `mlxcel_batch_decode_graph_bytes`로 보고된다. 스텝 이전부터 있었고 주소로 키잉된 버퍼(가중치, pool slab, 스텝 입력 버퍼)에 대해서는 참조를 갖지 않는다. `end_step_capture` 이후 `capture`가 `array::Data` 동일성으로 이들을 `held`에서 제거한다. 재사용된 주소를 leaf로 착각하지 않도록 control block도 확인한다.

이것이 slab 소유권 수정(2a2303149)이다. pool slab에 소유자가 하나 더 있으면 MLX가 버퍼를 donate하지 못하므로, 이후 `slice_update`가 slab 전체를 복사한다. 로컬에서 이 수정을 되돌리자 admission 테스트가 실패했고, slab이 이동했으며, 그래프가 1.6 GB를 잡았다.

재생 때 `adopt`는 새로 빌드한 지연 배열마다 버퍼를 준다. 캡처한 노드가 소유한 버퍼면 그것을 주고(`copy_shared_buffer`), 기존 버퍼를 공유한 노드(slab 제자리 쓰기, 스테이징 뷰)면 재생 스텝 자신의 입력을 기록된 stride, 플래그, 오프셋으로 본 뷰를 준다. 그런 다음 배열을 평가 완료로 표시하고 detach한다. 모델이 가진 상태(제자리 쓰기로 바뀐 slab 핸들 등)는 primitive가 실행되지 않았어도 평범한 평가 완료 배열이 된다. adopt된 배열이 소유권을 공유하므로, 축출이 살아 있는 배열이 쓰는 버퍼를 해제할 수는 없다.

### 2.5 그래프 스텝의 구조

재생 스텝도 매번 지연 그래프를 빌드한다. 이 빌드는 즉시 스텝과 공유하는 호스트 계획이다. 블록 테이블과 길이를 진행시키고 스텝별 값을 모두 스테이징하므로, 재생과 평가는 장부 관리에서 어긋날 수 없다. 비용은 Llama 3.2 1B 한 행에서 4.7 ms 스텝 중 0.2 ms, Gemma 4 12B 네 행에서 74 ms 중 1.0 ms이고, walk에도 비슷한 시간이 더 든다. `StructureScope` 안에서는 모양이 버킷과 페이지 tier에만 의존하도록 몇몇 경로가 바뀐다.

- **항상 fused paged read.** 컨텍스트에 따라 모양이 커지는 gather 경로는 타지 않는다(`floor` 0, batch-1 특수 처리 생략).
- **tier plan.** `PagedDecodePlan::uniform`은 모든 요청을 `tier_pages` 페이지짜리로 보고 계획한다. `tier_pages`는 가장 긴 행이 들어가는, 8 이상인 가장 작은 2의 거듭제곱이다. 그러면 chunk 배열, grid, partial 출력 모양이 tier마다 고정된다. 행의 마지막 페이지를 넘는 chunk는 LSE `-inf`를 내고 merge가 건너뛴다. FP8 cascade launch는 쓰지 않는다.
- **tier 크기의 페이지 테이블.** CSR 인덱스를 `batch * tier_pages`까지 0으로 채운다. 그래서 그 뒤에 오는 오프셋이 움직이지 않는다. 커널은 `indptr`로 인덱싱하므로 채운 부분은 읽히지 않는다.
- **고정된 스테이징 레이아웃.** `pin_active_layout`은 tail 요청을 head 영역에 배치해 오프셋이 호출 순서에만 의존하게 한다. 레이아웃 해시는 키에 포함된다. `flush_active`는 키 매칭 전에 스텝의 바이트를 업로드한다. 캡처된 그래프는 버퍼를 읽지만 업로드 노드를 갖지 않기 때문이다.
- **새 블록도 배치 제자리 쓰기.** 새 블록에 들어가는 행은 먼저 블록 행을 할당받으므로, 페이지 경계를 넘어도 구조가 바뀌지 않는다.
- **한 행도 배치 진입점으로.** 엔진, Gemma 3, Gemma 4는 한 행을 배치 forward로 보낸다. 그러면 RoPE 오프셋과 쓰기 슬롯이 호스트 값이 아니라 스테이징 배열이 된다. `structure_active()`로 제한되므로 그래프 스텝 밖에서는 아무것도 바뀌지 않는다.
- **버킷 전체에서 샘플링.** 패드 행도 샘플링하고, 그 토큰은 호스트에서 버린다.
- **Gemma 4 KV donor 행.** KV 공유 레이어가 없는 체크포인트(`stored_kv_unread`)는 행별 donor 경로를 건너뛴다. 저장한 것을 읽는 레이어가 없기 때문이다.

요청이 tier를 넘으면 컨텍스트가 두 배가 될 때마다 캡처가 한 번 든다. tier plan에도 비용이 있다. 짧은 행들 사이에 긴 행이 하나 있으면 모든 행이 긴 행의 chunk 수를 받는다. 그래서 긴 행은 스텝별 휴리스틱이 줬을 어텐션 병렬도의 약 1/B만 받는다. 리뷰에서 발견됐고 열린 채로 남았다.

### 2.6 대상 조건과 라우팅: 재생은 동기식이다

다음을 모두 만족하면 그래프 스텝이다.

- 모든 행(패드 행 포함)이 모든 레이어의 KV를 paged pool에 둔다. 평범한 캐시든 pool 기반 레이어 상태든 상관없다.
- 모델이 배치를 지원한다.
- 모든 행이 greedy fused draw(`temperature 0` 또는 `top_k 1`) 하나를 공유한다.
- penalty, 구조화 출력 마스크, 토큰 override, logprobs가 없다(token bias는 스테이징 데이터이므로 대상으로 남는다).
- 틱을 구동하는 speculative 디스패치가 없다.
- 버킷이 `MLXCEL_DECODE_GRAPH_MAX_BS` 이내다.

stochastic draw는 랜덤 키가 호스트에서 진행되므로 대상이 아니다.

재생은 그래프를 launch한 뒤 스트림 동기화와 함께 토큰을 읽는다. 그래서 lookahead 파이프라인이 한 스텝의 샘플링과 장부 처리를 다음 스텝의 GPU 작업과 겹치던 이점이 사라진다. GB10의 Llama 3.2 1B(기본 실행)에서 파이프라인 즉시 실행은 네 행일 때 134.3, 133.9, 134.2 steps/s, 재생은 127.1, 125.5, 126.3이었다. 여덟 행에서는 100.5 대 94.8이었다. 한 행은 재생이 205.6과 207.4, 즉시 실행이 179.8과 180.5였다.

이 측정이 기본 라우팅(`DecodeGraphMode::Replay`, `yields_to_lookahead`)을 정한다.

- 파이프라인이 처리할 수 있는 다중 행 틱은 파이프라인에 남는다.
- 한 행은 재생한다.
- 파이프라인이 처리할 수 없는 틱은 모두 재생한다. `--ctx-size`나 `--max-kv-size` 설정, 대기 중인 admission, chunked prefill이나 preemption(`lookahead_safe`)이 그런 경우다.
- `MLXCEL_DECODE_GRAPHS=always`는 다중 행 틱도 재생한다.

라우팅은 패밀리마다 다르다.

- **Llama, Qwen 등 pool 기반 패밀리.** 기본 실행에서 한 행은 재생되고(95스텝 중 90), 네 행은 파이프라인으로 간다(95스텝 중 93).
- **Gemma 4.** 파이프라인이 Gemma 4 행을 실행하지 않으므로, 다중 행 틱도 기본으로 재생된다.
- **Gemma 3.** `MLXCEL_PAGED_SLIDING=1`에서는 Llama처럼 다중 행 틱이 파이프라인으로 간다(한 행은 63스텝 중 60 재생). 기본값에서는 CUDA에서 dense 슬라이딩 상태를 유지하므로(페이지드 슬라이딩 결정 참고) 재생하지 않는다.

그래프 틱이면 `run_decode_tick`은 실행 중인 lookahead를 정리하고(speculative 위치 trim), 엔진을 arm한 뒤 동기 스텝을 실행하고 disarm한다.

### 2.7 캡처 실패 HIGH와 그 수정

스텝 캡처 중의 `mx::eval`은 커널이 하나도 실행되기 전에 모든 배열을 평가 완료로 표시한다. 커널은 그래프를 launch할 때 비로소 실행되기 때문이다. 첫 버전은 세 가지 출구를 잘못 처리했다.

- `end_step_capture`의 `instantiate` 실패. 이후 `abort_step_capture`가 같은 그래프에 `finish_graph_edges`를 다시 실행했고(CUDA는 이미 있는 간선을 거부한다) 그 오류는 삼켜졌다.
- 평가 도중의 예외.
- 캡처 이후의 거부(연속 디바이스 버퍼가 없는 출력).

어느 경우든 그래프는 launch되지 않고 버려졌다. 이미 평가 완료로 표시된 배열에 대해 Rust 대체 경로 `evaluate(tokens)`는 아무 일도 하지 않았다. 그 결과 쓰이지 않은 토큰이 `Ok`로 반환됐고, 스텝의 KV 쓰기는 빠졌으며, pool 장부는 이미 진행된 상태였다.

수정(c9b08f401, bcb83ae1c):

- `step_graph::capture`의 모든 출구는 둘 중 하나를 한다. 캡처된 것을 한 번 launch하고 held 버퍼가 사라지기 전에 기다리거나(그래서 배열이 실제 값을 가지고 일반 평가를 이어갈 수 있다), `[step_graph] fatal:`로 시작하는 오류를 던진다.
- fatal 오류면 `DecodeGraphs::capture`가 그래프를 끄고, 스텝을 평가하지 않고 실패시킨다.
- `GraphEdges { none, adding, added }`로 간선 추가가 최대 한 번만 일어나게 했다. 간선이 일부만 추가된 그래프는 launch할 수 없는 것으로 보고 fatal로 처리한다.
- `begin_step_capture` 실패도 fatal이다. 대기 중인 작업을 먼저 커밋하기 때문이다.
- 다른 스트림(다른 GPU 스트림이나 CPU)의 지연 노드는 아무것도 평가하기 전에 거부한다. 캡처된 노드는 기본 GPU 스트림에서만 실행되므로, 그런 노드는 캡처 때만 실행되고 재생 때는 실행되지 않는다.

테스트는 거부되는 strided 출력(그래도 기준값을 낸다), 스텝 중간 예외, 빈 캡처, CPU 스트림 노드를 MLX CUDA 그래프 켜짐과 꺼짐 양쪽에서 다룬다.

### 2.8 churn과 메모리의 상한

모든 상수는 `engine/decode_graphs.rs`에 있고 엔진 단위로 적용된다.

- **그래프 24개**(`MAX_GRAPHS`). 가장 오래전에 launch된 것부터 축출한다.
- **스텝 버퍼 2 GiB**(`MAX_GRAPH_BYTES`). 오래된 것부터 축출한다. 혼자서 상한을 넘는 그래프는 스텝을 실행한 뒤 버린다. 그 이후 해당 버킷과 더 큰 버킷은 즉시 실행으로 돌리고(`max_bucket = bucket - 1`), 버킷 1이면 그래프를 끈다. 측정한 아레나는 Llama 256행 그래프 하나에 554 MB, Gemma 4 12B 8행 그래프 둘에 352 MB였다. Gemma 4 12B 256행 그래프는 vocabulary 때문에 상한을 넘는다.
- **churn**: 60초 안에 24번 축출되면 그래프를 60초 동안 중단한다(706d09313). 아래의 누적 thrash 규칙은 재생이 쌓인 뒤에는 발동하지 않는다. 버킷과 페이지 tier를 계속 바꾸는 요청 조합이 캡처와 축출을 끝없이 반복할 수 있었다.
- **연속 miss**: 대상 스텝이 64번 연속으로 어떤 그래프와도 맞지 않으면 그래프를 60초 동안 중단한다. 스텝이 매번 바뀌는 패밀리는 파이프라인을 포함해 기존 경로를 유지한다.
- **thrash**: 캡처가 48번 이상이면서 재생이 캡처보다 적으면 그 엔진의 그래프를 끈다.
- **캡처 실패**: fatal이 아닌 캡처 실패는 스텝을 평가하고, 세 번 쌓이면 그래프를 끈다.
- **재생 오류**: launch나 readback 중 CUDA 오류가 나면 스텝을 실패시키고 그래프를 끈다.

그래프 버퍼는 #3680 시작 시 메모리 계획 밖에 있다. `held_bytes`는 스텝의 배열 출력은 세지만 `held`에 있는 인코더 scratch 임시 버퍼는 세지 않는다. 둘 다 열린 채로 남았다.

### 2.9 Metal 게이트

`step_graph::mode_from(env, backend, step_inputs, capture_available)`은 백엔드가 CUDA이고, #3695 스텝 입력 버퍼가 켜져 있고, 빌드가 캡처할 수 있을 때만 `Off`가 아닌 값을 반환한다. 환경 변수는 CUDA에서 모드를 고르는 것만 할 수 있다. CUDA가 아니면 structure scope도, 캡처도, 그래프도 만들어지지 않는다. 비 CUDA 브리지는 거부만 하는 stub이다. 단위 테스트가 모든 백엔드를 확인하고, default-features 검사도 통과한다.

## 3. `MLXCEL_PAGED_SLIDING` 기본값 복귀

`paged_sliding_state_default_from`에서 `cuda` 인자가 빠졌다. 끄는 값이 아니면 모든 백엔드에서 켜진다.

**속도.** Gemma 4 12B 4bit, 최종 바이너리, 기본 실행 플래그(요청 8개에는 `--parallel 8`), 기본 그래프 모드, 20초 구간, 교차 2라운드, steps/s:

| 요청 | Dense, 1라운드 / 2라운드 | Paged, 1라운드 / 2라운드 | Paged 재생 스텝 |
|---|---|---|---|
| greedy 1개 | 15.9 / 15.9 | 16.5 / 16.6 | 516 중 510 |
| greedy 4개 | 12.2 / 12.4 | 13.6 / 13.7 | 429 중 423 |
| greedy 8개 | 8.9 / 8.7 | 10.3 / 10.3 | 323 중 317 |
| temperature 0.7로 4개 | 12.2 / 12.3 | 12.3 / 12.5 | 없음(즉시 실행) |

greedy 이득은 재생에서 온다. 캡처할 수 있는 경로는 paged뿐이다. 재생되지 않는 temperature 0.7 단일 요청을 따로 측정하면 paged가 15.45와 15.46 tok/s, dense가 15.74와 15.78이었다. 약 2% 느리고 두 라운드 모두 같은 방향이지만, GB10 노이즈 범위 안이다. 저장 방식 변경만의 비용을 분리해서 본 수치이며, B200에서 다시 확인해야 한다.

**정확성.** 두 저장 방식의 greedy 출력이 항상 토큰 단위로 같지는 않다. 동시 요청 4개에서는 64토큰 기준 네 행 중 두 행이 일치했다. 요청 1개에서는 그 한 행이 일치하지 않았다. 그래프를 꺼도 결과는 같았다. top-2 logprobs로 보면 처음 갈라지는 토큰은 매번 근소한 동률이었다.

| 요청 | 토큰 | Dense | Paged |
|---|---|---|---|
| 요청 1개, 행 0 | 21 | ` frequently` -1.125, ` often` -1.25 | ` often` -1.125, ` frequently` -1.25 |
| 요청 4개, 행 0 | 21 | 같음 | 둘 다 -1.125 |
| 요청 4개, 행 1 | 42 | ` escapes` -0.6875, ` goes` -0.8125 | 둘 다 -0.75 |

차이는 최대 0.125 nats로 logits 해상도의 한 단계다. 따라서 저장 방식의 버그가 아니라 커널 반올림이다.

**파급 효과.**

- **FP8을 선언한 Gemma 4 체크포인트.** Gemma 4 레이어가 pool에 있으므로, FP8 KV를 선언한 체크포인트(31B NVFP4)는 이제 CUDA sm_89 이상에서 기본으로 FP8을 저장한다. 이 체크포인트는 실행하지 않았다. 12B 4bit는 아무것도 선언하지 않으며, 로그로 f16 실행을 확인했다. `docs/turbo-kv-cache.md`, `docs/CONTINUOUS_BATCHING.md`, `kv_fp8.rs` 경고 문구는 pool에서 빠지는 방법으로 `MLXCEL_PAGED_SLIDING=0`을 안내하도록 수정됐다.
- **Gemma 3.** 처음에는 기본값 변경이 Gemma 3에도 적용됐다. 기본 실행에서 네 행 틱은 파이프라인에서 eager로 돌았고 페이지드 경로가 dense보다 느렸다(Gemma 3 1B 4bit, 교차 2라운드: 페이지드 123.1, 123.4 스텝/s 대 dense 130.8, 135.7. 한 행 재생은 102.2, 97.5 대 78.1, 79.2로 더 빨랐다). 그래서 마지막 커밋은 Gemma 3에 별도의 `gemma3_paged_sliding_state_default`를 주어 #3676의 CUDA 기본값(off)을 유지한다. 최종 바이너리의 기본 실행은 main과 토큰 단위로 동일하고 재생은 0이다. `MLXCEL_PAGED_SLIDING=1`에서는 정상 출력, 한 행과 네 행에서 `verify` 불일치 없음, dense 대비 요청 1개에서 동일, 4개에서 네 행 중 세 행 동일이었다.
- **환경 변수 없는 Gemma 4 12B.** 기본 실행에서 paged 경로를 탄다. 요청 1개에서 63스텝 중 60, 요청 4개 이후 126스텝 중 121을 재생했고, 앞서 `MLXCEL_PAGED_SLIDING=1`을 명시한 실행과 같은 토큰을 냈다.

#3676의 B200 수치는 그래프를 켠 상태로 다시 측정하지 않았다. 이 결정은 GB10 결과에만 근거한다.

## 4. 검증 (GB10, sm_121, 공유 호스트, 부하 3~7)

### 4.1 재생과 평가 비교

각 경우는 `verify` 모드와, 같은 구조의 `eager` 대조군과 재생을 비교하는 방식으로 70~280스텝 동안 실행했다. 페이지 경계와 tier 경계를 넘었다.

| 모델 | 버킷과 사례 | 결과 |
|---|---|---|
| Llama 3.2 1B 4bit, f16 pool | 1, 4, 8, 32, 256, 3을 4로 패딩, logit bias, 1024 넘는 컨텍스트, 재생 사이 admission | 동일 |
| Llama 3.2 1B 4bit, FP8 pool | 1, 4, 32, 3을 4로 패딩 | 동일 |
| Qwen3 1.7B 4bit | 1, 4 | 동일 |
| Gemma 3 1B 4bit, paged sliding | 1, 4 | 동일 |
| Gemma 4 12B 4bit, paged sliding | 1, 4, 1024 윈도우 초과, admission, FP8에서 4 | 동일 |

`mlxcel-server`(`--parallel 8 --ctx-size 16384`, 64~96토큰, 2회 반복)에서 그래프 켜짐과 `eager` 대조군은 모든 행이 같았다. 프롬프트 캐시를 켠 기본 실행에서 요청 1개와 4개로 `verify`를 돌렸다. 두 번째 실행이 캐시된 prefix를 채택하도록 반복했고, 불일치는 없었다.

즉시 실행으로 빠지는 경우도 시험했다. stochastic draw, penalty, logprobs, 구조화 출력 마스크, dense 캐시, 상한을 넘는 버킷, 그래프 꺼짐, speculative 디스패치다. 4096바이트를 넘는 호스트 상수가 주소로 키잉되는 것, LRU 축출 후 두 번째 등장에서 다시 캡처되는 것도 시험했다.

### 4.2 그래프 켜짐과 꺼짐 비교

이 비교는 정확히 일치하지 않으며, 원인은 plan 모양이다. 그래프 스텝은 항상 tier plan과 함께 fused read를 쓴다. 꺼진 쪽은 fused 하한 아래에서 gather 경로를 쓰고 스텝별 chunk plan을 쓴다.

- **고정하지 않았을 때.** 서버에서 Llama f16은 20행 중 17행, Gemma 4 paged는 10행 중 5행이 일치했다.
- **fused read와 요청당 chunk 1개로 고정했을 때**(`MLXCEL_PAGED_ATTENTION_NATIVE=1 MLXCEL_PAGED_DECODE_V2_TARGET_CTAS=1`). Llama는 서버 20행 중 20행이 일치했다. 32행 스케줄러 테스트는 f16과 FP8 pool 모두에서 32행 중 32행이 일치했다(고정하지 않았을 때는 27행).
- **Gemma 4를 고정했을 때.** 10행 중 8행이 일치했다. 남은 차이로 의심되는 것은 KV donor 레이어 두 개다(꺼진 쪽은 행별 gather, 그래프 스텝은 fused read). 분리해서 확인하지는 않았다.

"고정된 값 없음"의 기준은 같은 구조와의 재생 비교(4.1)이며, 그 비교는 정확히 일치한다.

### 4.3 드라이버 호출

nsys, 동시 greedy 요청 4개, 10초 정상 구간, 디코드 스텝당 호출 수. main 쪽 수치는 22ee93927 기준이고, 브랜치 수치는 최종 head에서 다시 측정했다.

| | 그래프 빌드와 갱신 | launch | `cudaMemcpyAsync` |
|---|---|---|---|
| Llama 1B, main | `AddKernelNode` 345, `Create`, `ExecUpdate`, `AddDependencies`, `Destroy` 각 17.2 | `cudaGraphLaunch` 17.2 | 2.0 |
| Llama 1B, 이 PR | 재생 1170스텝에서 0 | `cudaGraphLaunch` 1.0 | 2.0 |
| Gemma 4 12B paged, main | 없음(`MLX_USE_CUDA_GRAPHS=0`) | 커널 직접 launch 1341 | 2.0 |
| Gemma 4 12B paged, 이 PR | 0 | `cudaGraphLaunch` 1.0 | 2.0 |

Llama 구간에는 tier 경계에서 생긴 평가 스텝 하나와 캡처 하나도 들어 있었다(`AddKernelNode` 674, `Create` 18, `Instantiate` 1).

참고용 시간: `--ctx-size` 설정(파이프라인 없음), 계측 빌드 하나의 디코드 틱 중앙값, n=1, 꺼짐 대 켜짐. 한 행 6.23에서 4.75 ms, 네 행 9.06에서 7.76 ms, 여덟 행 12.0에서 10.9 ms.

### 4.4 테스트

세 출처가 서로 다른 커밋에서 다른 필터로 실행했으므로 수치가 다르다.

- **PR 본문, 최종 head.** 코어 테스트가 CUDA 그래프 켜짐(43)과 `MLX_USE_CUDA_GRAPHS=0`(29)에서 통과했다. `batch::scheduler`는 349개 통과. 범위 지정 clippy, `cargo fmt`, default-features 검사, `verify-*` 계약 목록도 통과했다.
- **pr-reviewer, c9b08f401 이후.** 코어 필터 `step_graph decode_graphs paged_v2 step_inputs engine::`가 219개, `MLX_USE_CUDA_GRAPHS=0`에서 133개 통과했다. `scheduler_decode_graphs_tests --ignored`는 Llama f16 18/18, FP8 4/4, Gemma 3 1B 2/2, Gemma 4 12B 재생 3/3이었다.
- **보안 리뷰.** `decode_graphs` 14(두 CUDA 그래프 모드), `step_graph` 15, `paged_v2` 96.

실행하지 않은 것: Gemma 4 다섯 행 이상, 256행 FP8 pool.

#3692의 멈춘 엔진 감지를 병합한 뒤에는 캡처 틱이 한 번 느린 스텝으로 보이고, 재생 틱은 진행으로 집계된다. `--stall-timeout 3`에서 멈춤 보고는 없었다(캡처 시간은 Llama 10 ms, Gemma 4 약 90 ms).

## 5. 남은 항목

### 5.1 #3695가 #3668에 넘긴 목록

| #3695 항목 | 이 PR의 결과 |
|---|---|
| `launch_with_lse`의 `params`(`pages_per_chunk`) 호스트 배열 | 여전히 호스트 배열이다. 4096바이트 이하이고 호스트 상주이므로 내용으로 키잉되고 그래프가 보유한다. |
| cascade launch 배열 | 그래프 스텝은 cascade launch를 타지 않는다(`structure_active`에서 flat launch 강제). |
| FP8 `full_f32` 스케일 상수 | 별도 변경 없음. 4096바이트 이하 호스트 상수는 일반 규칙으로 내용 키가 된다. 1이 아닌 KV 스케일을 가진 체크포인트는 실행하지 않았다. |
| 값으로 넘기는 샘플러 스칼라 | `note_params`로 키에 넣는다. stochastic draw는 계속 대상이 아니다. |
| 버킷별로 고정되지 않은 스테이징 레이아웃 | 버킷별 예약은 하지 않는다(`reserve_elems`는 여전히 항상 0). 대신 레이아웃을 호출 순서로 고정하고 해시를 키에 넣는다. 레이아웃이 밀리면 잘못된 재생이 아니라 다른 키가 된다. |
| dense Gemma 4 행별 attend | 다시 쓰지 않았다. dense 경로는 즉시 실행으로 남고, paged sliding이 다시 기본이다. |

### 5.2 알려진 한계

- **tier plan 병렬도(MEDIUM).** 다중 행 그래프 스텝에서 짧은 행들 사이에 긴 행이 하나 있으면, 긴 행은 휴리스틱 어텐션 병렬도의 약 1/B를 받는다.
- **Gemma 4 paged와 그래프 꺼짐, 고정 시 10행 중 8행(MEDIUM).** 원인을 밝히지 못했다.
- **31B의 기본 FP8(MEDIUM).** 뒷받침하는 실행이 없다. 3절 참고.
- **paged stochastic Gemma 4 약 2% 느림(MEDIUM).** n=2, 노이즈 범위 안, 같은 방향.
- **아레나 집계(MEDIUM).** 그래프 버퍼가 시작 시 메모리 계획 밖에 있고, `held_bytes`가 인코더 scratch를 빠뜨린다.
- **새 행 쓰기가 #1965의 복사 규칙을 우회(LOW).** 그래프 스텝에서 새 행이나 재활용 행은 제자리에 쓰인다. 블록 해제 후에도 남는 지연 reader는 디코드 경로에서 찾지 못했다.
- **`OxideFusedAddRmsNorm`은 재생되지 않음(LOW).** opt-in이고 `is_equivalent`를 정의하지 않는다. 이것을 쓰는 스텝은 재생되지 않고, miss 64번 뒤 그래프가 중단된다.
- **`dense_caches_run_eagerly`는 평범한 캐시 패밀리만 다룸(LOW).** 테스트 빌드에서는 Gemma 4 dense 경로에 도달할 수 없다(`cfg!(test)`가 paged sliding을 강제로 켠다).
- **만들지 않은 것.** 캡처는 시작 시가 아니라 처음 사용할 때(두 번째 등장) 일어난다. 파이프라인 재생은 없다.

### 5.3 문서와 코드의 차이

이 보고서를 쓰면서 발견했고, PR에서 고쳐지지 않은 것들이다.

- **launch 전 비교의 범위.** PR 본문은 캡처한 입력마다 "디바이스 주소, stride, 크기"를 launch 전에 비교한다고 쓴다. `mismatch`가 직접 비교하는 것은 leaf 주소와 내용 키/주소 키 플래그뿐이다. stride와 크기는 64비트 signature 안에 있을 뿐 직접 비교하지 않는다. `docs/CONTINUOUS_BATCHING.md`는 "디바이스 주소"만 적고 있어 코드와 맞는다.
- **그래프가 보유하는 것.** `docs/CONTINUOUS_BATCHING.md`와 `device.h` 오버레이의 `StepGraphCapture` 주석은 캡처된 그래프가 노드가 읽거나 쓰는 모든 버퍼를 보유한다고 쓴다. 실제로 `step_graph.cpp`는 주소로 키잉한 leaf(slab, 가중치, 스텝 입력 버퍼)를 `held`에서 뺀다. 이것이 slab 소유권 수정이다. `step_graph.h`는 정확하게 설명한다.
- **실패 처리.** 문서는 실패한 캡처가 스텝을 평가하게 둔다고만 쓴다. 코드는 fatal 캡처에서 스텝을 실패시키고 그래프를 끄며, fatal이 아닌 캡처 실패가 세 번이면 끄고, 캡처 48번 이상에 재생이 캡처보다 적으면 영구히 끈다.
- **"프로세스 전체".** 문서와 PR 본문은 재생 오류가 그래프를 "프로세스에서" 끈다고 쓴다. `disabled`는 엔진 하나의 `DecodeGraphs` 필드이므로, 엔진이 여럿인 경우(router 모드) 범위는 엔진 단위다.
- **Gemma 4 버킷.** Gemma 4 행은 패딩되지 않는다(레이어 상태 행에 대해 `row_is_pooled`가 false). 그래서 그래프 키가 정확한 행 수와 tier로 나뉜다("행 수마다 그래프 두 개"). 행 수가 계속 바뀌는 Gemma 4 서버는 패딩되는 패밀리보다 빨리 그래프 24개 상한에 닿는다. 또 `decode_graph_decline`은 패딩된 버킷으로 상한을 확인하지만 엔진은 실제 행 수로 확인한다. 보수적으로 어긋나며, `MLXCEL_DECODE_GRAPH_MAX_BS` 경계에서만 영향이 있다.
- **메트릭.** `/metrics`에 나가는 것은 재생, 캡처, 보유 그래프 수, 보유 바이트뿐이다. miss, 파라미터 불일치, 축출, 중단, 캡처 실패, verify 불일치는 `DecodeGraphStats`와 로그에만 있다.

### 5.4 B200 후속 측정 이슈로 미룬 항목

- `scripts/bench/serving_compare.py`의 서빙 TPOT(목표 c=1에서 12.0 ms, c=8에서 8.5 ms, c=32에서 10.5 ms)와 c=1, 8, 32 서빙 표.
- Gemma 4 31B NVFP4에서 c=8, 25초 nsys.
- 그래프를 켠 상태에서 B200과 31B로 paged와 dense sliding state 비교. FP8 pool과 stochastic draw 격차를 포함한다. #3676의 회귀가 아직 유효한지 판단할 측정이다.
- 파이프라인 재생(다중 행 틱을 기본으로 재생할 수 있게 한다), stochastic draw용 디바이스 측 랜덤 키, 시작 시 모든 버킷 캡처, 그래프 버퍼를 시작 시 메모리 계획에 포함하기.

이 보고서의 어떤 내용도 B200 측정에 근거하지 않는다.

## 6. 학습 포인트

- **스트림이 아니라 노드가 만들어지는 곳에서 캡처한다.** 인코더 커밋을 미루면 MLX 자체의 노드 생성과 의존성 추적을 그대로 쓸 수 있고, MLX의 스트림 순서 할당과 이벤트 기록이 캡처에 섞이지 않는다. `MLX_USE_CUDA_GRAPHS=0`용 의존성 모드를 넣을 자리도 한 곳으로 정해진다.
- **지연 실행에서 "평가 완료"는 약속일 뿐이다.** `eval`이 배열을 평가 완료로 표시했는데 아무것도 실행되지 않았다면, 모든 오류 경로는 캡처한 것을 실행하거나 분명히 실패해야 한다. 조용히 평가로 돌아가면 쓰레기 값을 성공으로 읽는다.
- **해시 키에는 충돌이 깨뜨릴 대상에 대한 직접 확인이 필요하다.** 64비트 signature가 모든 것을 다루지만, 잘못된 재생이 망가뜨리는 것은 버퍼 주소다. 그래서 주소는 직접 비교한다. 커널이 값으로 받는 값은 호출자가 note한 곳에서만 안전하며, `verify` 모드가 있는 이유가 그것이다.
- **소유하지 않는 것도 정확성의 일부다.** pool slab을 보유하는 그래프가 더 안전해 보였지만, MLX가 제자리 쓰기마다 slab을 복사하게 만들었다. 주소로 키잉하고 소유권은 pool에 두면 재생과 donation이 모두 동작한다.
- **launch를 줄였다고 모든 경우가 빨라지지는 않았다.** 재생은 호스트 launch 비용 대부분을 없앴지만 파이프라인의 겹침을 포기했다. 작은 모델의 네 행과 여덟 행에서는 겹침의 가치가 더 컸다. 기본 라우팅은 그 측정을 따른다.
