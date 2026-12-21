# PR #4186 - 부호 없는 gather, scatter 인덱스를 부호 없이 비교하고, ffi::gather가 Result를 반환하며, SDPA 하한 테스트를 안정화

**날짜**: 2026-12-21
**상태**: 완료 (#4184 종료)
**언어**: C++/HIP (ROCm 오버레이), C++ 브리지 헤더, Rust 테스트, Markdown
**위험도**: 낮음 (ROCm의 모든 gather와 scatter가 바뀐 커널을 지나지만, 부호 있는 인덱스 dtype은 이전과 같은 경로를 탑니다)

## 요약

PR #4164가 남긴 LOW 항목 세 개를 처리합니다. ROCm에서 2^31 이상인 uint32 id와 2^63 이상인 uint64 id가 음수로 읽혀, #4164의 clip/drop 정책이 엉뚱한 행을 골랐습니다. 최상위 비트만 선 id의 gather는 마지막 행이 아니라 0행으로 clamp됐고, 가장 큰 id의 scatter는 버려지지 않고 마지막 행으로 감겨 그 자리에 썼습니다. 이제 gather/scatter 커널 다섯 개가 부호 없는 dtype을 부호 없이 읽는 헬퍼로 id를 읽습니다. `ffi::gather` 바인딩은 `Result`를 반환하므로, op 계층의 검증 오류가 프로세스 종료 대신 `Err`가 됩니다. #4164 게이트에서 동시 부하 때문에 실패한 SDPA chunked-prefill 처리량 테스트는 이제 최대 세 라운드에 걸쳐 가장 빠른 호출을 검사합니다. 처리량은 변하지 않았습니다.

## 1. 문제 정의

- **부호 없는 id.** 디스패치는 인덱스 인스턴스 두 개 중 하나를 고릅니다. int32와 uint32는 `int32_t`, 나머지는 `int64_t`입니다(좁은 dtype은 먼저 int32로 넓힙니다, #1853). 커널은 `static_cast<int64_t>(indices[...])`를 했으므로 2^31 이상의 uint32 id와 2^63 이상의 uint64 id가 음수가 됐습니다. 그러면 #4164의 음수 wrap과 clamp가 이들을 잘못된 위치의 범위 안으로 되돌렸습니다. 메모리는 범위 안에 머물렀지만 결과는 문서화된 정책을 따르지 않았습니다.
- **`ffi::gather`.** cxx 바인딩이 `UniquePtr<MlxArray>`만 반환했습니다. MLX의 `gather`는 잘못된 축, slice 차원, slice 크기에 `std::invalid_argument`를 던지고, `Result`가 아닌 cxx 함수를 넘어가는 예외는 프로세스를 종료시킵니다. 지금은 테스트만 호출합니다.
- **SDPA 하한.** `chunked_prefill_throughput_reaches_floor`는 5회 호출의 중앙값을 1.1 TFLOP/s와 비교했습니다. #4164의 청크 게이트에서 다른 테스트 바이너리와 GPU를 나눠 쓰며 1.08이 나왔고, 단독으로는 3회 모두 통과했습니다.

## 2. 기술적 선택과 그 이유

| 주제 | 결정 | 이유 |
|---|---|---|
| 부호 없는 처리 | 커널 다섯 개 모두에 런타임 `bool idx_unsigned`를 두고, 인덱스 dtype이 uint32나 uint64이면 켭니다. id는 `load_index`로 읽습니다(uint32는 zero-extend, `INT64_MAX`를 넘는 uint64는 포화) | 인스턴스가 늘지 않습니다. #1853은 이 파일의 dtype별 인스턴스화로 컴파일 시간이 26초에서 348초가 된다고 측정했습니다. 플래그는 launch 전체에서 같으므로 분기 비용은 인덱스 로드당 extend 하나 정도입니다 |
| 포화 값 | `INT64_MAX`를 넘는 uint64는 `INT64_MAX`가 됩니다 | 그만큼 큰 값은 어느 축보다 크므로, 새 비교 없이도 기존 clamp나 drop이 너무 큰 값으로 처리합니다 |
| scatter general | 범위를 벗어난 첫 인덱스에서 stride를 곱하기 전에 멈춥니다 | drop 결과는 이전과 같고, 포화된 id에 stride를 곱해 `int64_t`가 overflow되는 일이 없습니다 |
| 플래그 출처 | 첫 인덱스 배열의 dtype | MLX op 계층이 모든 인덱스 배열을 한 dtype으로 승격합니다. 넓혀진 좁은 dtype은 음수가 아니므로 플래그를 끈 채로 둡니다 |
| gather 바인딩 | `Result<UniquePtr<MlxArray>>` 반환, 헤더 시그니처만 변경 | #4164의 `scatter_indices`처럼 cxx 기본 trycatch가 던져진 예외를 변환합니다 |
| SDPA 테스트 | 워밍업 3회 후 5회 중 가장 빠른 호출을 그대로인 1.1 하한과 비교, 최대 3라운드. 바이너리 안의 테스트 세 개는 mutex로 직렬화 | 경합은 시간을 늘리기만 하므로 가장 빠른 호출은 커널 자체 비용을 따라가고, 느려진 커널은 모든 호출을 늦춥니다. mutex는 처리량 테스트 중에 16K-key 정확성 테스트가 GPU를 쓰지 못하게 합니다 |

배제한 대안: 부호 없는 dtype용 별도 인스턴스(컴파일 시간), 인덱스 값의 호스트 검사(gather마다 스트림 동기화), SDPA 하한 낮추기(#4164 이전 커널을 더는 잡지 못함), 테스트 ignore 처리(게이트에서 더는 실행되지 않음).

## 3. 검증

- `index_bounds_tests`에 ROCm 전용 테스트 다섯 개를 추가했습니다(row take, column take, `take_along_axis`, `put_along_axis`, general scatter). 각각 uint32와 uint64를 다룹니다. `indexing.hip`을 main으로 되돌리면 다섯 개 모두 두 dtype에서 실패했습니다. `[MAX, TOP, 3]`의 row take는 7, 7, 3 대신 7, 0, 3을 반환했고, `put_along_axis`는 `MAX` 업데이트를 3열에 썼습니다. 수정 후 모두 통과합니다. 새 `gather_binding_tests`(모든 백엔드)는 유효한 호출 하나가 `Ok`이고 잘못된 호출 세 개가 `Err`인지 확인합니다. main에서는 컴파일되지 않습니다.
- gfx1151의 SDPA 테스트: 정상 1.24~1.28 TFLOP/s로 통과, 정확성 테스트 프로세스를 반복 실행하는 옆에서 1.41~1.59로 통과, `MLX_SDPA_NO_WMMA=1`에서는 세 라운드 모두 0.34로 의도대로 실패.
- merge base `68124c1fc` 대비 release A/B, 각 3회(전, 후, 평균): qwen3-8b-4bit decode 40.13과 40.16 tok/s, prefill 698.9와 699.4 tok/s, gpt-oss-20b decode 44.11과 44.16 tok/s, prefill 370.4와 370.3 tok/s.
- 로컬 ROCm 게이트(호스팅 CI 중단): release 빌드, `-D warnings` 워크스페이스 clippy, `verify-rocm-overlay`를 포함한 정적 검사, GPU smoke, 모든 워크스페이스 테스트 바이너리 청크 실행에서 21,114개 통과, 2개 실패, 670개 무시. `read_only_enum_fixture_lists_every_spelling`은 merge base에서도 실패합니다(#4175의 `q4` KV 모드가 설정 fixture에 빠졌고, main에서 #4188로 고쳐졌습니다). `nixl::reader_rejects_short_extra_and_nonzero_exit_helpers`는 알려진 broken pipe flake로 단독 실행에서 3회 모두 통과했습니다. 이전 게이트처럼 느린 `sorted_gather_history_tests` 그룹에서 청크 하나가 시간 한도에 걸렸고, 남은 테스트는 재큐잉 후 통과했습니다.

## 4. 알려진 한계

- 다른 작업이 세 라운드 내내 GPU를 포화시키면 SDPA 테스트는 여전히 실패합니다. 지속 포화는 느린 커널과 구별되지 않기 때문입니다. 중요할 때는 `scripts/rocm_gpu_guard.sh` 아래에서 실행하십시오.
- 가장 빠른 호출을 쓰면 하한과 부분 회귀 사이의 여유가 좁아집니다. #4164 이전 커널은 유휴 중앙값 0.95 TFLOP/s였고, 현재 커널은 부하 중 클럭 부스트로 1.59까지 나왔으므로, 부스트된 실행에서는 예전 속도 수준으로의 회귀가 통과할 수도 있습니다. WMMA를 끈 완전한 회귀(0.34)는 큰 차이로 잡힙니다.
- `gather_binding_tests`는 main에서 실행 시가 아니라 컴파일 단계에서 실패합니다. 재빌드를 피하려고 main의 프로세스 중단은 재현하지 않았습니다.
- clip/drop 정책은 MLX가 정의하지 않은 입력에 대한 이 백엔드의 선택입니다. CPU, CUDA, Metal은 여전히 범위 밖을 읽습니다.
