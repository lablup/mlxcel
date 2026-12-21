# PR #4219 - NVIDIA Nemotron 3.5 Decision 8B 결정 패밀리 지원

**Date**: 2026-12-21
**Status**: Complete (closes #4162)
**Languages**: Rust, Python (fixture 생성기), Markdown
**Risk Level**: Medium (Nemotron-3-Embed의 양방향 루프를 `Ministral3Model`로 옮기고, 공용 decision worker의 캐시 및 취소 동작을 바꿈)

## Executive Summary

Nemotron 3.5 Decision 8B는 전체 양방향 attention으로 돌리는 Ministral 3 디코더로, 유형이 정해진 질문에 보정된 확률로 답한다. `config.json`이 생성 모델의 `model_type: ministral3`을 그대로 두기 때문에, 이 PR 이전에는 `-m`이 causal 채팅 모델로 로드했고 `--decision-model`은 거부했다. 이 PR은 체크포인트 자체의 `modeling_nemotron_decision.py`와 `decision_utils.py`를 포팅해 기존 `/v1/decisions` 계약과 `mlxcel decide` 뒤에 `nemotron_decision` 패밀리를 추가한다. BF16과 ModelOpt NVFP4 export 모두 로드되고 답한다.

## 1. 기술적 결정

- **아키텍처로 감지.** NVFP4 export에는 `auto_map`이 없으므로 `architectures[0]` 또는 `auto_map` 값의 `NemotronForDecision`으로 감지한다. `mlxcel generate`는 decision 진입점을 안내하며 거부하고, Nemotron-3-Embed와 일반 Ministral 3 경로는 그대로다.
- **양방향 루프 하나.** 임베더의 루프를 `Ministral3Model::forward_bidirectional_hidden`으로 옮겨 임베더와 scorer가 함께 쓰며, 이전 코드와 바이트 단위로 같음을 확인했다.
- **transformers와 같은 프롬프트 렌더링.** 체크포인트의 `decision_template.jinja`를 Python 방식 `json.dumps` 텍스트 위에서 minijinja로 렌더링하고, 호출자 텍스트가 제어 토큰을 주입할 수 없도록 `sanitize_control_tokens`를 포팅했다.
- **NVFP4는 로더 변경이 필요 없었다.** 139개 NVFP4 linear는 repack되고 99개 per-tensor FP8 linear는 기존 `sanitize_modelopt_nvfp4_weights` 경로로 mxfp8로 재양자화된다. warn 레벨 subscriber가 켜진 상태에서 `quantized layout does not match declared metadata` 경고가 나오지 않아, 이슈의 결정 규칙은 "config 병합 불필요"로 결론났다.
- **레퍼런스 외 추가 제한.** 각 질문이 단일 decision worker에서 state를 반복하므로 한 요청의 read 합계를 2^22 토큰으로 제한한다. `false`/`true` 이외의 `bool` criteria 키는 레퍼런스처럼 400이다(공용 검증은 무시만 했다).

## 2. 리뷰 중 변경

`pr-reviewer`는 CRITICAL/HIGH가 없었다. MEDIUM 하나(`mlxcel-core`의 `Used-by` 목록이 여전히 임베더를 가리켜 used-by 검사가 실패)와 sidecar 검증 관련 LOW 넷을 고쳤다. `pr-security-checker`는 토큰화 전에 과대한 state와 질문 텍스트를 바이트 길이로 거부, 선형 시간 제어 토큰 표시, 어휘 범위 검사와 시작 시 probe read, decision 요청마다 MLX 캐시 해제, 시간 초과 요청이 다음 read에서 멈추도록 하는 thread-local 취소 플래그를 추가했다. 보안 에이전트는 최종 보고를 전달하지 않았고, 대신 오케스트레이터가 최종 head에서 게이트를 다시 돌렸다(아래).

## 3. 검증

모두 GB10 CUDA에서, main을 병합한 브랜치(`2461877e4`) 기준:

- transformers 5.23.0(bf16, SDPA, GB10 GPU)으로 만든 fixture, 요청 5개: 프롬프트 토큰 id와 `usage` 완전 일치. BF16은 모든 argmax 일치, 최대 차이 8.41e-4(기준 1e-2). NVFP4 대 mlxcel BF16은 argmax 일치, 최대 차이 8.15e-3(기준 5e-2).
- `MLXCEL_REQUIRE_MODELS=1`, `MLX_ENABLE_TF32=0`, ignored 포함으로 lib 필터 `decision::`, `models::detection`, `ministral3`, `server::decision_worker`, `server::routes::decisions`: 385개 통과, 실패 0.
- 최종 head에서 end to end: `mlxcel decide`의 BF16과 NVFP4가 같은 답(bool 확률 0.9933 대 0.9937, choice 확률 0.99839 대 0.99829, 입력 290 토큰). `mlxcel-server --decision-model <BF16>`은 CLI와 같은 JSON을 반환하고, `/v1/models`에 `decision` capability를 표시하며, `instructions` 없는 질문에 400 `q: instructions is required by this model`로 답한다.
- Clippy `--release --features cuda --lib --tests -D warnings`, `cargo fmt --check`, report/used-by/env-var 계약 검사 통과.

## 4. 알려진 한계

- `models::ministral3_embedding`의 실제 체크포인트 Nemotron-3-Embed 배치 일관성 테스트 2개가 임시 별칭으로 돌렸을 때 GB10 CUDA에서 1e-6 기준에 대해 cosine 0.9999884가 나왔다. 저장소가 체크포인트 이름을 소문자로 두어 이 호스트에서는 평소 skip된다. 옮긴 루프가 바이트 단위로 같아 이 PR 탓으로 보지 않지만, main 빌드와 비교하지는 않았다.
- 알 수 없는 질문 필드는 무시된다. 모든 decision 패밀리의 공용 계약이다.
- 기본 `state_sees_own_question` 레이아웃만 포팅했다.
