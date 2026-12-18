# PR #4114 - kimi_linear MLA 양자화 평면을 core 로더로 검사

**날짜**: 2026-12-19
**상태**: 완료 (#4113 해결; 실제 Kimi·GLM-5 Next 체크포인트는 로드하지 않음)
**언어**: Rust, Markdown
**위험도**: 낮음 (로드 시점 검사만 추가; dense 경로는 그대로)

## 요약

KimiLinear, Kimi K3, GLM-5 Next는 MLA `embed_q`와 `unembed_out` 투영을 `src/models/kimi_linear.rs`의 비공개 `MultiLinear::from_weights`로 로드합니다. 이 함수의 양자화 분기는 선언된 group size·bits와 mode/biases 짝만 검사했습니다. PR #4108과 #4112에서 공용 core 로더에 넣은 평면 검사가 하나도 없어서, 조작된 체크포인트가 GPU에서 `quantized_matmul`이 scales나 biases 버퍼 밖을 읽게 만들 수 있었습니다. 이제 이 분기는 `QuantizedMultiLinear::from_weights`를 호출하고 그 결과 필드를 넘겨받으므로, 두 로더가 같은 검사를 거칩니다.

## 1. 문제

PR #4112 보안 검토에서 발견해 #4113(보안, MEDIUM)으로 등록했습니다. 실제로 도달 가능한 경로입니다. `kv_b_proj.weight` 없이 이미 양자화된 `embed_q` / `unembed_out` 평면을 담은 체크포인트는 `sanitize_weights`를 그대로 통과해 이 로더에 닿습니다.

- **범위 밖 읽기.** head 축이나 행 축이 짧은 scales·biases가 그대로 저장되고, 커널이 버퍼 밖을 인덱싱했습니다.
- **잡을 수 없는 종료.** uint32가 아닌 packed weight, weight와 scales 폭 불일치, float scales이거나 MLX block-float 형식에 맞지 않는 bias 없는 평면이 로드됐습니다. 그러면 MLX가 `quantized_matmul` 안에서 예외를 던지고, 이 예외는 cxx 경계를 넘으며 첫 순전파에서 프로세스를 종료시켰습니다.

## 2. 기술적 결정

| 항목 | 결정 |
|---|---|
| 검사 위치 | 사본을 두지 않고 `QuantizedMultiLinear::from_weights`에 위임합니다(필드가 `pub`). 앞으로 추가되는 검사도 세 계열에 함께 적용됩니다 |
| dense 분기 | 그대로입니다. `.scales` 없는 평면에 딸린 `.biases`는 더 이상 저장하지 않지만, dense `matmul` 경로는 원래 이를 읽지 않았습니다 |
| 동작 변화 | 1비트 평면 거부, bias 없는 평면은 shape가 가리키는 block-float 형식으로 저장, 선언되지 않은 폭의 affine 평면은 shape로 푼 폭으로 로드(#2356). 셋 다 core 로더와 같습니다 |
| 테스트 데이터 | 기존 테스트 두 개가 expert 평면 헬퍼로 float32 packed 평면을 만들었습니다. 이제 형식별 실제 shape를 쓰는 uint32 MLA 평면 픽스처를 씁니다 |

## 3. 검증

**개발 에이전트:** 새 거부 테스트 6개(짧은 scales 축, 짧은 biases 축, float32 packed weight, 폭 불일치, bias 없는 float scales, 형식이 없는 bias 없는 평면)는 `main`의 `kimi_linear.rs`로 바꾸면 모두 실패하고, 수정본에서는 통과합니다. 양성 테스트는 affine 4비트 평면과 mxfp4 평면을 로드해 순전파까지 실행합니다.

**오케스트레이터, main `2ef40a05c`와 병합한 브랜치:** fmt, 두 크레이트의 clippy(`-D warnings`), CI 스크립트 5개, `mlx_test_guard_coverage` 계약 테스트가 통과했습니다. core `layers::`와 메인 크레이트 kimi, glm5_next, raon, bailing_moe_v3 선택자도 통과했습니다.

**리뷰어:** MEDIUM 이상 없음. LOW 4건 수정(오류 단언 강화, 문서와 "Used by" 갱신). **보안 검사:** CRITICAL·HIGH 없음. 체크포인트가 담을 수 있는 평면 조합은 모두 로드 시 거부되거나 MLX가 안전하게 실행합니다.

실행하지 않은 것: CUDA, Linux, 워크스페이스 전체 테스트, 미리 분해된 양자화 MLA 평면을 담은 실제 체크포인트.

## 4. 알려진 한계

보안 검사에서 나왔고 이 PR 이전부터 있던 문제로, 여기서는 고치지 않았습니다.

- MLA 평면을 config 차원(head 수, `kv_lora_rank`, head 차원)과 대조하는 검사가 로드 시점에도 순전파 시점에도 없습니다. 이 로더와 core `MultiLinear`를 쓰는 모든 모델(DeepSeek V3/V3.2/V4, GLM4 MoE Lite, LongCat Flash NGram, Bailing, Omoikane)이 해당됩니다. 자체로는 일관되지만 입력 폭이 틀린 평면은 첫 순전파에서 종료됩니다. `decompose_kv_b_proj`는 `kv_b_proj` 경로에서만 이를 검사합니다. MEDIUM이며, 범위 밖 읽기가 아니라 종료입니다.
- rank가 틀리거나 정수 dtype인 dense `embed_q.weight`는 `swap_axes`나 `matmul`에서 종료됩니다. MEDIUM.
- `src/lib/mlxcel-core/src/mla/absorb.rs`의 `quantized_fold`는 `kv_b_proj` 조각으로 `QuantizedMultiLinear::new`를 만들면서 uint32와 폭을 검사하지 않습니다. 원본이 이미 앞 축 검사를 통과했으므로 최악의 경우는 종료입니다. LOW.
