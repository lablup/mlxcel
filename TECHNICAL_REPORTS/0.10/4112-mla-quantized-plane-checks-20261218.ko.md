# PR #4112 - MLX가 실행할 수 없는 MLA 양자화 평면 거부

**날짜**: 2026-12-18
**상태**: 완료 (#4110 닫음, 실제 MLA 체크포인트는 로드해 보지 않음)
**언어**: Rust, Markdown
**위험도**: 낮음 (로드 시점 검사만 추가, 새로 거부되는 평면은 모두 이전에도 첫 순전파에서 종료됨)

## 요약

MLA multi-linear 로더(DeepSeek V3, DeepSeek V3.2, GLM4 MoE Lite, LongCat Flash NGram의 `embed_q`, `unembed_out`)는 MLX가 `quantized_matmul` 안에서 거부하는 평면 세 종류를 받아들였습니다. 그 거부는 cxx 브리지를 건너며 첫 순전파에서 프로세스 종료로 나타납니다. 이제 셋 모두 텐서 이름을 밝힌 로드 오류입니다. 셋 다 범위 밖 읽기는 아닙니다. 그 경우는 PR #4108에서 막았습니다.

## 1. 문제

PR #4108 리뷰에서 발견했습니다.

- **packed 자료형.** `uint32`가 아닌 packed `.weight`가 로드됐습니다.
- **폭.** weight 폭과 scales 폭이 선택된 group size, bits와 맞지 않는 평면이 로드됐습니다.
- **bias 없는 평면의 scales** (이 PR의 보안 검사에서 발견). scales가 `uint8`이 아니거나 모양이 어떤 block-float 레이아웃과도 맞지 않는 bias 없는 평면이 선언된 값과 block-float 모드로 저장됐습니다. 그러면 MLX가 "Scale type must be uint8"을 던지거나 커널을 찾지 못합니다.

## 2. 기술적 결정

| 항목 | 결정 |
|---|---|
| 자료형 검사 | PR #4108이 임베딩 로더에 넣은 것과 같은 `uint32` 검사 |
| 폭 검사 | MLX 자체 식(`w * 32 / bits == s * group_size`)을 쓰는 도우미 `check_packed_width_against_scales` 하나로, `validate_quantized_packing`과 공유. 그 함수의 기존 호출자가 받는 오류 문구는 그대로 |
| bias 없는 평면 | scales가 `uint8`이고 모양이 mxfp4(32/4), nvfp4(16/4), mxfp8(32/8) 중 하나일 때만 허용. MLX의 block-float 커널은 이 셋뿐이고 셋 다 이미 모양에서 인식되므로, 실행 가능한 체크포인트는 거부되지 않음 |
| affine 평면 | 변경 없음. 경로별 폭 계산(#2356)이 이미 정확한 일치를 요구하므로 3, 5, 6비트 평면도 통과 |

float scales를 가진 bias 없는 평면이 로드된다고 단언하던 테스트 세 개가 있었고, 이는 결함 자체였습니다. 이제 실제 block-float 모양을 쓰거나 오류를 기대합니다.

## 3. 검증

**오케스트레이터, main `443ed9354`와 병합한 브랜치:** fmt, 두 크레이트의 clippy `-D warnings`(lib, tests, bins), CI 스크립트 5개, 계약 테스트 `mlx_test_guard_coverage`(6) 통과. core `layers`, `one_bit`, `quantiz`, `packing` 257개 통과(2개 무시). 메인 크레이트 선택자 deepseek_v3, deepseek_v32, glm4_moe_lite, longcat_flash_ngram, xing4_0, kimi, glm5_next, embed, bailing, gpt_neox, lille에서 1,231개 통과(선택자는 서로 겹침).

**수정 전 실패 확인** (구현 에이전트): 자료형·폭 검사를 끄면 해당 새 테스트가 실패합니다. float16 scales 경우는 이전 코드로 실행하지 않았지만, 이전 로더는 바로 그 레이아웃을 저장했습니다.

**리뷰어와 보안 검사:** CRITICAL, HIGH 없음. 리뷰어가 중복된 폭 검사를 공용 도우미로 합쳤습니다. 보안 검사가 bias 없는 scales 문제를 찾았고 이 PR에서 고쳤습니다.

실행하지 않은 것: CUDA, Linux, 워크스페이스 전체 테스트, 실제 MLA 체크포인트.

## 4. 알려진 한계

- `src/models/kimi_linear.rs`에는 Kimi K3와 GLM-5 Next도 쓰는 별도 `MultiLinear::from_weights`가 있습니다. 여기에는 이 검사들도, PR #4108의 앞쪽 축 검사도 없습니다. `embed_q`, `unembed_out`을 이미 양자화해서 담은 체크포인트가 이 로더에 닿고, scales의 행 축이 짧으면 GPU 범위 밖 읽기가 됩니다. 여기서는 고치지 않았고 별도 보안 이슈가 필요합니다.
- `UnifiedLinear::from_weights`와 `QuantizedEmbedding::from_weights`는 여전히 float scales를 가진 bias 없는 평면을 받아들이고, 첫 순전파에서 종료됩니다.
- MLX는 폭을 C++ `int`로 계산하므로, packed 축이 2^26 워드를 넘으면 i64 검사는 통과해도 MLX 계산이 넘칠 수 있습니다. 그런 평면도 MLX의 활성 폭 검사에서 종료됩니다.
