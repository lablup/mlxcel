# PR #4108 - 양자화 로더 두 곳에서 평면 모양과 packed 자료형 검사

**날짜**: 2026-12-18
**상태**: 완료 (#4107 닫음, 잘못된 실제 체크포인트는 로드해 보지 않음)
**언어**: Rust
**위험도**: 낮음 (로드 시점 검사만 추가, 새로 거부되는 체크포인트는 이전에도 실행되지 못함)

## 요약

양자화 로더 두 곳이 GPU 커널이 안전하게 쓸 수 없는 텐서를 받아들였습니다. MLA multi-linear 로더는 `.scales`, `.biases`의 앞쪽 축을 `.weight`와 비교하지 않아서, 잘못 만든 체크포인트가 로드되고 커널이 scales 버퍼 밖을 읽을 수 있었습니다. 양자화 임베딩 로더는 `uint32`가 아닌 packed 테이블을 받아들였고, 그러면 MLX가 첫 조회에서 프로세스를 종료했습니다. 이제 둘 다 텐서 이름을 밝힌 로드 오류가 됩니다.

## 1. 문제

두 문제 모두 PR #4068 리뷰에서 발견됐고 그 이전부터 있었습니다.

- **`QuantizedMultiLinear::from_weights`** (DeepSeek V3, DeepSeek V3.2, GLM4 MoE Lite, LongCat Flash NGram의 `embed_q`, `unembed_out`). `quantized_matmul`은 scales와 biases를 head와 출력 행으로 색인합니다. 로더는 마지막 축만 보고 비트 폭과 레이아웃을 정했기 때문에 앞쪽 축이 짧아도 통과했습니다. 범위 밖 읽기는 코드에서 추론한 것이고 재현하지 않았습니다.
- **`QuantizedEmbedding::from_weights_with_mode`** (`QuantizedEmbedding::from_weights`와 `UnifiedEmbedding::from_weights`도 여기를 거침). MLX의 `validate_quantized_input`은 `uint32`가 아닌 packed weight에 예외를 던집니다. 이 예외는 첫 조회나 tied head 행렬곱에서 나고, cxx 브리지를 건너며 프로세스 종료로 바뀝니다.

## 2. 기술적 결정

| 항목 | 결정 |
|---|---|
| 모양 검사 | 임베딩 로더와 `validate_quantized_packing`이 이미 쓰는 `check_scales_leading_axes`를 재사용하고, 비트 폭 계산보다 먼저 실행 |
| 자료형 검사 | 임베딩 로더에만 추가. `validate_quantized_packing`은 많은 fixture가 f32 packed weight를 쓰므로 계속 건너뜀 |
| Fixture | f32 packed 테이블로 임베딩 로더에 닿던 fixture 5개를 `uint32`로 변경 (`layers.rs` 2개, Mamba, Mamba2, GPT-2 위치 테이블) |
| 오류 문구 | 새 `dtype::name` 도우미로 텐서와 자료형 이름을 표시 |

저장소의 변환기 중 다른 packed 자료형을 쓰는 것은 없고, MLX의 dequantize와 1비트 임베딩 커널도 이미 거부합니다. 그래서 이전에 실행되던 체크포인트가 새로 거부되지는 않습니다.

## 3. 검증

**오케스트레이터, main `fac62af06` 기준 브랜치:** fmt, 두 크레이트의 clippy `-D warnings`(lib, tests, bins), CI 스크립트 5개, 계약 테스트 `mlx_test_guard_coverage`(6) 통과. core `layers`와 `dtype::tests` 149개 통과(1개 무시). 메인 크레이트 선택자 deepseek_v3, deepseek_v32, glm4_moe_lite, longcat_flash_ngram, gpt2, mamba, embed, bailing에서 1,002개 통과(10개 무시, deepseek 선택자는 서로 겹침).

**리뷰어와 보안 검사:** CRITICAL, HIGH, MEDIUM 없음. `QuantizedEmbedding`을 만드는 모든 경로가 새 검사를 거칩니다. 검사는 로드 시점에만 실행됩니다.

**수정 전 실패 확인:** 이전 코드로 실행하지 않았습니다. 코드상 이전 로더는 새 테스트가 거부하는 입력을 모두 받아들입니다.

실행하지 않은 것: CUDA, Linux, 워크스페이스 전체 테스트, 실제 DeepSeek나 GLM4 MoE Lite 체크포인트.

## 4. 알려진 한계

- `QuantizedMultiLinear::from_weights`는 여전히 `uint32`가 아닌 packed weight를 받아들입니다. MLX가 커널 실행 전에 `quantized_matmul` 안에서 거부하므로 범위 밖 읽기가 아니라 첫 MLA 순전파에서의 종료입니다. 고치려면 f32 fixture 약 10개를 더 바꿔야 합니다.
- 어떤 block-float 레이아웃과도 맞지 않는 bias 없는 MLA 평면은 weight 폭 검사 없이 선언된 값으로 저장됩니다. 불일치는 MLX의 차원 검사가 잡지만 역시 종료로 나타납니다.
- `ffi_tests::nvfp4_vector_and_multi_row_paths_sum_rows_identically`는 Metal에서 이 브랜치와 main `fac62af06` 모두 실패합니다. CUDA PR #3650이 추가한 테스트이고 이 로더들과 관계없습니다.
