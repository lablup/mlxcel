# PR #4128 - 행 gather 빠른 경로에 행 연속 인덱스 요구

**날짜**: 2026-12-19
**상태**: 완료 (#4118 종료)
**언어**: C++/HIP (ROCm 오버레이), Rust 테스트, Markdown
**위험도**: 중간 (모든 axis-0 `take`, 모든 ROCm `rms_norm`, 정렬된 MoE `gather_mm` 경로가 바뀐 가드를 지남)

## 요약

mlxcel lib 테스트 바이너리가 `raon_dflash2` 테스트에서 `gather_rows_kernel`의 `HSA_STATUS_ERROR_MEMORY_FAULT`로 간헐적으로 중단됐고, 그 테스트만 단독으로 돌리면 재현되지 않았습니다. 원인은 MLX의 `contiguous` 플래그를 믿고 인덱스를 `size()`개 원소의 평탄 배열로 읽는 빠른 경로였습니다. 이 플래그는 broadcast 뷰와 열 우선 뷰에서도 참입니다. 오버레이를 감사해 같은 패턴을 세 곳(`rms_norm`, 정렬된 rhs `gather_mm` 세그먼트, opt-in grouped WMMA prefill)에서 더 찾았고, 같은 `gather_mm` 경로에서 순열된 lhs를 무시하는 정확성 버그도 찾았습니다. 다섯 가지 모두 고쳤고, 각각 수정 전에 결정적으로 실패하는 테스트가 있습니다. decode와 prefill 처리량은 변하지 않았습니다.

## 1. 문제 정의

`Gather::eval_gpu`는 인덱스 배열이 하나인 axis-0 전체 행 gather를 `gather_rows_kernel`로 보내고, 이 커널은 출력 행마다 `idx[row]`를 읽습니다. Raon DFlash2 selector는 `take(&predecessor, &pred_ids, 0)`을 호출하는데, `pred_ids`는 `[1]` 보너스 토큰을 `k`개 후보에 broadcast한 것입니다. 커널은 4바이트 버퍼 뒤의 `idx[1]`, `idx[2]`를 읽었고, 그 값은 이전 할당이 small pool 슬롯 패딩에 남긴 내용이었습니다. 계측한 폴트 실행에서 폴트 주소가 코드북 base에 `0x3F800000 * 16`을 더한 값이었으므로, 읽은 인덱스는 float `1.0`의 비트 패턴이었습니다. 폴트 여부는 앞선 테스트가 풀에 무엇을 남겼는지에 달려 있었고, 그래서 전체 바이너리에서만 나타났습니다(좁은 필터 15회 중 4회, `drafter` 필터는 첫 실행마다).

유지보수자가 기억할 사실: MLX에서 `flags().contiguous`는 "저장된 원소가 하나의 조밀한 블록"이라는 뜻이지, "배열이 행 우선 순서의 조밀한 원소 `size()`개"라는 뜻이 아닙니다. `0..size()`를 평탄하게 인덱싱하는 커널은 `row_contiguous`를 확인하거나 `size()` 대신 `data_size()`를 세야 합니다.

## 2. 기술적 선택과 그 이유

| 위치 | 결함 | 결정 |
|---|---|---|
| `indexing.hip` 행 gather | broadcast 인덱스는 버퍼 밖을 읽고, 열 우선 인덱스는 저장 순서대로 행을 반환 | `idx.flags().row_contiguous` 요구. 다른 레이아웃은 stride를 따르는 `gather_general_kernel`로 |
| `rms_norm.hip` packed 경로 | 출력은 입력 레이아웃과 `data_size()`개 원소를 받는데 실행은 `out.size() / axis_size` 행을 세서, broadcast 입력이면 두 버퍼 밖으로 `R - 1`행을 읽고 씀 | `x.data_size() / axis_size` 행을 셈(업스트림과 같은 계산). strided 경로는 출력이 조밀하므로 `out.size()` 유지 |
| `matmul.cpp` `try_sorted_rhs_gather_mm` | 레이아웃 확인 없이 expert id `batch`개를 호스트로 복사하고 `a`를 `i * K`에서 읽음 | `a.size() == batch * K`와 `batch`개 id의 행 연속 `rhs_indices` 요구. `try_moe_segment_gather_mm`에 이미 있던 가드와 같음 |
| 같은 함수, lhs | 이 포크는 `sorted_indices`가 주어지면 명시적 lhs가 있어도 `right_sorted_`를 켜는데, 세그먼트는 `lhs_indices`를 무시 | expert id와 같은 stream sync 안에서 lhs를 복사하고, 항등이 아니면 폴백. MLX 기본 lhs(`arange`)는 항상 통과하므로 MoE 호출자는 세그먼트 GEMM을 유지. 비용은 기존 sync에 `batch * 4`바이트 |
| `qmm.hip` grouped WMMA prefill (`MLX_ROCM_GROUPED_PREFILL=1`) | 그룹핑 커널이 모든 `b < B`에 대해 `lhs[b]`, `rhs[b]`를 읽음 | 둘 다 `B`개 원소의 행 연속 배열 요구 |

stride를 따르는 새 빠른 커널을 만드는 대신, 특이한 레이아웃을 기존 일반 커널로 보내는 가드로 고쳤습니다. 여기서 측정한 어떤 핫 경로에도 broadcast나 전치 인덱스는 나오지 않으므로 폴백 비용은 사실상 없고 변경도 작게 유지됩니다. 모두 LOCAL_FIXES 86, 87번 항목이며, 포크 정책에 따라 mlxcelverse에 둡니다.

## 3. 검증

- `gather_index_layout_tests.rs`는 각 인덱스를 더 큰 버퍼의 뷰로 만들고, 그 버퍼의 다른 원소는 유효하지만 틀린 행을 가리키게 합니다. 그래서 결함이 풀 내용에 의존하지 않고 매 실행마다 틀린 값으로 드러납니다. 수정 전에는 행 gather 테스트 4개 중 3개가 실패했고(broadcast `[0]`이 행 0, 1, 2를 반환), broadcast id `gather_mm` 테스트는 행 1에 expert 0을 받았으며, 순열 lhs 테스트는 320 대신 79.25를 반환했습니다. 수정 후 6개 모두 통과합니다.
- `rms_norm_broadcast_input_tests.rs`: `[1, 256]` 행을 `2^18`행으로 broadcast하면 수정 전 3회 중 3회 `rms_norm_kernel`에서 폴트가 났고, 수정 후 두 테스트 모두 통과합니다.
- `drafter` 필터 10회 연속 실행: 매번 388개 통과, 폴트 없음.
- 처리량, 릴리스 빌드, 수정 전후 각 3회: qwen3-8b decode 40.15, 40.16 tok/s, prefill 703, 709 tok/s. gpt-oss-20b(MoE, 정렬된 `gather_mm` 경로 사용) decode 44.2, 44.2, prefill 373, 373.
- 로컬 ROCm 게이트(호스팅 CI 중단 중): 정적 검사, 워크스페이스 clippy `-D warnings`, GPU smoke, 모든 워크스페이스 테스트 바이너리를 `--test-threads=1` 청크로 실행해 20,694개 통과, 0개 실패, 658개 무시. 한 청크가 느린 `sorted_gather_history_tests` 그룹 안에서 시간 한도에 걸렸고(PR #4120 실행에서도 같은 그룹에서 같은 일이 있었음), 남은 17개 테스트를 다시 돌려 모두 통과했습니다. #4120 게이트에서 청크를 중단시킨 `raon_dflash2` 폴트는 다시 나오지 않았습니다.

## 4. 알려진 한계

- `slicing.cpp`의 `compute_dynamic_offset`은 여전히 broadcast 시작 인덱스를 평탄 배열로 읽습니다. 호출자가 작은 조밀 인덱스 배열을 넘기므로 낮음으로 평가했고, 이 PR에서는 고치지 않았습니다.
- gather 커널은 인덱스 값의 범위를 검사하지 않습니다(업스트림도 같음). 이 PR은 인덱스 버퍼 밖 읽기를 고친 것이지, 범위를 벗어난 인덱스 값을 막는 것이 아닙니다.
- grouped WMMA prefill은 환경 변수 스위치를 프로세스당 한 번만 읽으므로, 새 가드에는 테스트가 없습니다.
