# PR #4116 - MLA head별 투영 평면을 로드 시 config 차원과 대조

**날짜**: 2026-12-19
**상태**: 완료 (#4115 해결; 실제 체크포인트 10개 로드, Bailing·Omoikane은 없음)
**언어**: Rust, Markdown
**위험도**: 중간 (12개 모델 계열에 로드 검사 추가; 기대 shape가 틀리면 실제 체크포인트를 거부할 수 있음)

## 요약

MLA 모델은 head별 투영 평면(`embed_q`, `unembed_out`, DeepSeek V4 `wo_a`, V4.1 `o_a_proj`)을 로드하는데, 이 shape를 모델 config와 비교하는 곳이 없었습니다. 자체 scales와는 맞지만 head 수나 폭이 틀린 평면은 그대로 로드됐고, 첫 순전파에서 MLX가 `quantized_matmul`이나 `matmul` 안에서 예외를 던져 프로세스가 종료됐습니다. 이제 이 평면들을 로드 시점에 config와 대조합니다. dense 평면은 3차원 부동소수점이어야 하고, MLA absorb fold는 core 로더의 packed 평면 검사를 재사용합니다.

## 1. 문제

PR #4114 보안 검토에서 발견해 #4115로 등록했습니다. 세 항목 모두 범위 밖 읽기가 아니라, 잘못된 체크포인트로 인한 프로세스 종료입니다.

- **config 차원 (MEDIUM).** 어떤 MLA 계열도 평면을 `num_attention_heads`, `kv_lora_rank`, `qk_nope_head_dim`, `v_head_dim`과 비교하지 않았습니다. `decompose_kv_b_proj`만 자기 경로에서 검사했습니다.
- **dense 평면 (MEDIUM).** 1차원이거나 정수형인 `embed_q.weight`가 로드되고, `swap_axes`나 `matmul`에서 종료됐습니다.
- **absorb fold (LOW).** `quantized_fold`가 `kv_b_proj` 조각으로 `QuantizedMultiLinear::new`를 만들면서 uint32와 폭을 검사하지 않았습니다.

## 2. 기술적 결정

| 항목 | 결정 |
|---|---|
| 검사 위치 | 로드가 끝난 레이어에 대해, `layers_mla_plane.rs`의 함수 하나로 검사합니다. core `MultiLinear`와 kimi의 비공개 `MultiLinear`가 같은 함수를 호출합니다 |
| 양자화 폭 | 로더가 확정한 bits로 풀어 계산합니다. 그래서 per-path 오버라이드(4비트 기본값 아래 8비트 MLA 평면을 쓰는 Xing4.0)도 계속 로드됩니다 |
| 기대 shape | 호출 지점마다 순전파 코드에서 도출했습니다. 대부분은 `[heads, kv_lora_rank, qk_nope]`와 `[heads, v_head, kv_lora_rank]`, DeepSeek V4·V4.1은 `[o_groups, o_lora_rank, heads / o_groups * head_dim]`입니다. GLM-5 Next는 query head 전체가 `qk_nope`입니다 |
| Bailing | 이미 `validate_weights`에서 로드 전에 검사합니다. 첫 초안이 넣은 중복 검사는 리뷰어가 제거했습니다 |
| 산술 | 전부 i64로 계산하고 `bits <= 0`은 나눗셈 전에 거부합니다. 조작된 config 값으로 wrap이나 0으로 나누기가 생기지 않습니다 |

## 3. 검증

**개발 에이전트:** 검사를 비활성화하면 새 거부 테스트가 모두 실패합니다. 정상적인 dense, 4비트, 8비트 오버라이드 평면은 로드되고 순전파까지 실행됩니다.

**리뷰어:** PR 바이너리로 실제 체크포인트 10개를 로드해 생성까지 확인했습니다(Raon nano, GLM-4.7 Flash, Xing4.0 두 종류, Kimi Linear 48B, LongCat Flash Lite, DeepSeek V4 Flash, GLM-5.3 Flash, DeepSeek V4.1 Flash 2비트, DeepSeek V3.2). 잘못 거부된 것은 없었습니다. 중복 Bailing 검사를 제거했고, Omoikane `kv_b_proj` 분할이 행렬이 아니거나 정수형인 원본을 거부하도록 보강했습니다.

**보안 검사:** CRITICAL·HIGH 없음. 오버플로, 검사 순서, 로드 비용을 확인했습니다. **finalizer:** `quantized_fold`의 행 검사 테스트를 추가하고 산술을 i64로 바꿨습니다.

**오케스트레이터:** fmt, 두 크레이트의 clippy(`-D warnings`), CI 스크립트 5개, `mlx_test_guard_coverage`, core `layers::`·`mla::`, 바뀐 모든 계열의 lib 테스트가 Metal에서 통과했습니다.

실행하지 않은 것: CUDA, Linux, 워크스페이스 전체 테스트, Bailing·Omoikane 체크포인트.

## 4. 알려진 한계

- `UnifiedLinear`에는 packed weight의 uint32 검사가 없습니다. float로 packed된 `kv_b_proj`는 DeepSeek V2 첫 순전파에서 여전히 종료됩니다. 이제는 fold가 아니라 비융합 경로에서 종료됩니다. MLX가 커널 실행 전에 거부하므로 범위 밖 읽기는 아닙니다. 모든 linear가 거치는 공용 로더에서 고쳐야 합니다.
- 테스트 전용 `bailing_mla_parity_oracle` 로더는 검사하지 않습니다.
- 리뷰어의 4토큰 로드 확인에서 DeepSeek V3.2가 "Hello"를 반복했습니다. 이 PR은 순전파 코드를 바꾸지 않으며, main과 출력을 비교하지는 않았습니다.
