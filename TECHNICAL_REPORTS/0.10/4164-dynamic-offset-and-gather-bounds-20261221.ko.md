# PR #4164 - dynamic slice 오프셋을 복사본으로 읽고 gather/scatter 인덱스 범위 제한

**날짜**: 2026-12-21
**상태**: 완료 (#4157 종료)
**언어**: C++/HIP (ROCm 오버레이), C++ 브리지, Rust 테스트, Markdown
**위험도**: 중간 (임베딩 행 gather를 포함한 모든 ROCm gather와 scatter가 바뀐 커널을 지남)

## 요약

#4118 / PR #4128의 후속입니다. 그 PR은 MLX의 `contiguous` 플래그를 믿고 인덱스를 평탄 배열로 읽던 ROCm 커널을 고쳤습니다. 이 PR은 그때 낮음으로 남긴 두 항목과 리뷰에서 새로 찾은 한 항목을 마무리합니다. `compute_dynamic_offset`은 이제 업스트림 CUDA처럼 broadcast되거나 strided인 시작 인덱스를 먼저 연속 배열로 복사합니다. gather 커널은 범위를 벗어난 인덱스를 소스 축 안으로 clamp하고, scatter 커널은 범위를 벗어난 쓰기를 버립니다. 그래서 잘못된 인덱스가 더 이상 임의의 장치 메모리를 읽거나 쓰지 못합니다. 인덱스 배열이 5~8개인 gather와 scatter는 이제 실제 개수에 맞는 커널을 실행합니다. 이전에는 gather가 쓰레기 인덱스 포인터를 읽어 주소 0에서 폴트가 났고, scatter는 다섯 번째 이후 좌표를 모두 버렸습니다. 처리량은 변하지 않았습니다.

## 1. 문제 정의

- **dynamic slice 오프셋.** `DynamicSlice`와 `DynamicSliceUpdate`는 스레드 하나짜리 JIT 커널로 오프셋을 계산하는데, 이 커널은 `i < NIDX`에 대해 `indices[i]`를 평탄하게 읽습니다. MLX는 0차원 또는 1차원 정수 시작 인덱스를 모두 받으므로, 원소 하나에서 broadcast한 시작 인덱스는 버퍼 밖을 읽었고, strided 시작 인덱스(전치 행렬의 한 행)는 저장 순서대로 읽혔습니다. 테스트 전용 `slice_update_dynamic` 브리지는 `clip`이 조밀한 배열을 만들어서 이 문제를 가렸습니다.
- **범위 검사 없는 인덱스 값.** gather 커널은 음수 인덱스를 한 번 감싼 뒤 검사 없이 그 위치를 읽었습니다. #4118이 레이아웃 버그에서 `HSA_STATUS_ERROR_MEMORY_FAULT`로 번진 이유가 이것입니다(읽은 인덱스가 float `1.0`의 비트 패턴이었음). scatter 커널도 같은 식으로 검사 없는 인덱스에 썼습니다. 업스트림 CUDA와 Metal도 같고, MLX는 범위 밖 인덱스를 정의하지 않습니다.
- **인덱스 개수 디스패치(리뷰어가 발견).** `Gather::eval_gpu`는 인덱스 배열 5~7개를 `NIDX = 8` 인스턴스로 보냈는데, 실행 코드는 `nidx`개짜리 호스트 벡터에서 포인터 8개를 복사했고 커널 루프는 설정되지 않은 shape와 axis 슬롯을 읽었습니다. `Scatter::eval_gpu`는 5개 이상을 `NIDX = 4` 인스턴스로 보내, 나머지 축을 무시하고 틀린 원소에 썼습니다.

## 2. 기술적 선택과 그 이유

| 주제 | 결정 | 이유 |
|---|---|---|
| 시작 인덱스 레이아웃 | 행 연속이 아닌 시작 인덱스를 encoder 임시 배열로 연속 복사한 뒤 재귀 호출 | 업스트림 CUDA, Metal과 같음. 복사는 특이한 레이아웃에서만 일어나고, encoder 임시 배열이므로 오프셋으로 donate되지 않음 |
| gather 정책 | 음수 감싸기 뒤 `[0, dim - slice_size]`로 clamp (XLA "clip") | 분기 없는 `min`/`max` 하나로 모든 읽기가 소스 안에 머묾 |
| scatter 정책 | 인덱스나 update 조각 `[idx, idx + extent)`가 출력을 벗어나면 쓰기 생략 (XLA "drop") | scatter를 clamp하면 유효한 행을 조용히 덮어씀 |
| 길이 0인 소스 축 | `GatherAxis`가 비어 있지 않은 `take_along_axis` 출력을 0으로 채움 | op 계층이 이 경우를 거부하지 않고, 빈 축으로는 어떤 인덱스도 clamp할 수 없음 |
| 인덱스 개수 | general 커널이 런타임 `num_idx`를 받음. `NIDX = 8` 인스턴스가 5~8개를 맡고, 0~4 인스턴스는 컴파일 타임 상한 유지. 8개 초과는 실행 전에 `invalid_argument` | MLX의 축당 한도를 덮으면서 scatter 인스턴스를 480개 대신 120개만 추가하고, 흔한 1~2개 인덱스 경로는 그대로 둠 |
| 테스트 전용 브리지 | `slice_dynamic`(신규), `slice_update_dynamic`, `scatter_indices`(신규)가 범위 안의 시작 인덱스는 그대로 넘김. 범위 검사는 64비트로, 음수 slice extent는 `Err` | 테스트가 실제 레이아웃에 닿게 하면서도 브리지가 소스 밖을 가리킬 수 없다는 약속을 지킴. 64비트 검사와 음수 extent 오류는 리뷰에서 추가 |

배제한 것: stride를 따르는 빠른 커널(폴백 복사로 충분), gather마다 stream을 동기화하는 호스트 측 검증, ROCm 포크 수정(수정은 mlxcelverse의 LOCAL_FIXES 88, 89, 90번 항목으로 둠).

## 3. 검증

- 새 lib 테스트 `dynamic_slice_start_layout_tests`(모든 백엔드)와 `index_bounds_tests`(ROCm 전용, CPU 백엔드는 여전히 배열 밖을 읽음). 각 테스트는 틀린 대상을 유효한 메모리 안에 두므로, 결함이 폴트에 의존하지 않고 틀린 값으로 드러납니다. 이전 오버레이에서는 `(2, 2)` broadcast slice가 `[22, 23, 32, 33]` 대신 `[20, 21, 30, 31]`을 반환했고, `[9, -10]` 행 take가 clamp된 행 11, 4 대신 저장된 행 13, 2를 반환했으며, `put_along_axis`가 `(2, 1)`, `(1, 2)`에 썼고, 인덱스 5개 scatter가 31, 21, 1 대신 30, 20, 0에 썼고, 인덱스 5개 gather는 주소 0에서 폴트가 났습니다. 수정 후 모두 통과합니다.
- main `dcd07a646` 대비 릴리스 A/B, 각 3회(전, 후): qwen3-8b-4bit decode 40.17, 40.17 tok/s, prefill 708.4, 706.6 tok/s. gpt-oss-20b decode 44.10, 44.28 tok/s, prefill 373.7, 372.3 tok/s. prefill 차이는 실행 간 편차 안입니다(qwen3 수정 전 703~713).
- 로컬 ROCm 게이트(호스팅 CI 중단 중): 릴리스 빌드, 워크스페이스 clippy `-D warnings`, `verify-rocm-overlay`를 포함한 정적 검사, GPU smoke, 모든 워크스페이스 테스트 바이너리를 `--test-threads=1` 청크로 실행해 20,820개 통과, 2개 실패, 661개 무시. 두 실패는 단독 재실행에서 통과했습니다. `chunked_prefill_throughput_reaches_floor`(SDPA 처리량 하한, 청크 실행 중 1.1 기준에 1.08 TFLOP/s, 단독 3회 중 3회 통과)와 `nixl::reader_rejects_short_extra_and_nonzero_exit_helpers`(헬퍼 프로세스의 broken pipe, 단독 5회 중 5회 통과)이며, 둘 다 바뀐 코드에 닿지 않습니다. #4120, #4128 게이트와 마찬가지로 한 청크가 느린 `sorted_gather_history_tests` 그룹에서 시간 한도에 걸렸고, 남은 테스트는 다시 큐에 넣어 통과했습니다.

## 4. 알려진 한계

- `uint32`, `uint64` 인덱스는 여전히 부호 있는 값으로 읽히므로, 매우 큰 부호 없는 id는 음수로 감싸져 `dim - 1`이 아니라 0으로 clamp됩니다. 범위 안에 머물며, 이 PR 이전부터 있던 동작입니다.
- `gather_general_kernel`의 `dim - slice_size` 상한은 인덱스 축을 따라 폭이 1보다 큰 slice를 쓰는 테스트가 없습니다. `take`로는 그런 slice를 만들 수 없습니다.
- 기존 `ffi::gather` 바인딩은 `Result`를 반환하지 않으므로, op 계층 검증 오류가 나면 오류를 돌려주지 않고 프로세스가 중단됩니다.
- clamp와 drop 정책은 MLX가 정의하지 않은 입력에 대한 이 백엔드의 선택입니다. CPU, CUDA, Metal은 여전히 범위 밖을 읽습니다.
