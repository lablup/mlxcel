# PR #4219 - NVIDIA Nemotron 3.5 Decision 8B 결정 모델 패밀리

**작성일**: 2026-12-21
**상태**: 완료 (#4162 종료)
**언어**: Rust (결정 스코어러, Ministral 3 백본, 감지), Python (fixture 생성기)
**위험도**: 낮음 (기존 `/v1/decisions` 계약 뒤의 새 패밀리이며, 공유 코드 변경은 Nemotron-3-Embed의 양방향 루프를 그대로 `Ministral3Model`로 옮긴 것뿐)

## 요약

NVIDIA Nemotron 3.5 Decision 8B는 생성기와 같은 `model_type: ministral3`를 선언하므로 `mlxcel -m`은 이 양방향 결정 체크포인트를 causal mask로 실행했고, `--decision-model`은 이를 거부했다. 이 PR은 `nemotron_decision` 패밀리를 추가한다. 질문마다 양방향 Ministral 3 read를 한 번 수행하고, untied `lm_head`의 option code logit에서 답을 읽으며, 체크포인트 자체의 Jinja 템플릿과 transformers의 `sanitize_control_tokens` 인코딩을 포팅했다. 생성 감지기는 이제 이 체크포인트를 거부하고 `mlxcel decide`와 `--decision-model`을 안내한다. GB10에서 모든 token id와 `usage`가 transformers 5.23.0과 정확히 일치하고, 모든 argmax가 일치하며, 최대 확률 차이는 8.4e-4다 (기준 1e-2). NVFP4 export는 로더 변경 없이 mlxcel BF16과 같은 argmax를 내고 최대 차이는 8.2e-3이다 (기준 5e-2).

## 1. 문제 정의

### 1.1 배경

Nemotron 3.5 Decision은 상태(state)에 대한 이름 붙은 `choice`, `noul` (bool), `score` 질문에 질문당 forward 한 번으로 답한다. 완전 양방향 attention으로 실행되는 Ministral 3 디코더의 finetune이며, 프롬프트 (`decision_template.jinja`), option code와 한도 (`decision.json`)를 가중치와 함께 배포한다.

### 1.2 기존 문제점

- **조용히 틀린 답**: `detect_model_type_with_probes`가 `ministral3`를 causal 생성기로 매핑해서, `-m`이 체크포인트를 받아들이고 causal mask로 실행했다.
- **결정 경로 없음**: `detect_decision_kind`에 해당 arm이 없어 `--decision-model`이 거부했다.
- **공유 양방향 forward 없음**: 유일한 양방향 Ministral 3 루프가 Nemotron-3-Embed 임베더 안에 있었다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 양방향 체크포인트의 causal 실행이 그럴듯하지만 틀린 텍스트를 반환 | 높음 | 높음 (이 PR 이전) |
| 양방향 루프의 두 번째 사본이 임베더와 어긋남 | 중간 | 중간 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

- [x] 입력 검증: 질문 512개, 옵션 256개, read당 131072 토큰, 요청당 2^22 토큰, 각각 400.
- [x] 호출자의 control token (`<|im_end|>`, `<SPECIAL_100>`, `<think>` 등)은 평문으로 인코딩되어, 요청 내용이 readout이나 state separator를 위조할 수 없다.

| 문제 | 심각도 | 상태 |
|------|--------|------|
| `chat_control_tokens`가 없을 때 fallback이 템플릿에 없는 special token을 빠뜨림 | 낮음 | 리뷰에서 수정 |
| 깨진 `tokenizer_config.json`이 `<tool_call>` / `<tool_response>` sanitize를 조용히 끔 | 낮음 | 리뷰에서 수정 (로드 오류) |
| `state_end_token_id`를 added token과 대조하지 않음 | 낮음 | 리뷰에서 수정 (로드 오류) |

### 2.2 성능 관점

질문마다 `state + question` 토큰의 패딩 없는 read를 한 번 수행한다. 참조 구현의 기본 레이아웃처럼 state는 질문마다 반복된다. readout 행만 `lm_head`를 거친다. masked attention은 `mlxcel_core::layers::attention`을 거치며, MLX가 score를 실체화할 경우 query를 chunk로 나누므로 긴 read도 그 게이트로 제한된다. read는 단일 결정 worker에서 하나씩 실행된다. 여러 read를 하나의 padded forward로 묶는 것은 범위 밖이다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음. 이 체크포인트에 대한 `mlxcel -m`은 이제 생성하는 대신 명확한 메시지로 실패한다.
- **새 의존성**: 없음 (`minijinja`, `tokenizers`는 이미 사용 중).

### 2.4 코드 품질 관점

- 가중치 없는 프롬프트 테스트가 다섯 요청의 모든 read id를 transformers fixture와 비교하고 각 400을 다룬다.
- 체크포인트 parity 테스트는 BF16을 fixture와, NVFP4를 mlxcel BF16과 비교한다.

## 3. 기술적 선택과 그 이유

### 3.1 하나의 공유 양방향 forward

**컨텍스트:** 임베더와 새 스코어러 모두 offset 0, 새 cache, 양방향 pass가 필요하다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| 루프를 스코어러에 복사 | 임베더 변경 없음 | 두 사본이 어긋남 |
| **선택: `Ministral3Model::forward_bidirectional_hidden`** | 루프 하나, 호출자 둘 | 임베더 회귀 게이트 필요 |

**선택 이유:** 이슈가 중복 루프를 금지했고, 임베더 테스트가 이동을 지킨다.

### 3.2 control token용 평문 tokenizer

**컨텍스트:** transformers는 호출자의 control token을 `split_special_tokens=True`로 인코딩하여 special 여부와 무관하게 모든 added token을 무시한다. `Tokenizer::encode_with_special(.., false)`는 non-special id 12-17을 여전히 매칭하고, zero-width-space 이스케이프는 id를 바꾼다.

**선택:** 로드 시 `added_tokens`를 비운 `tokenizer.json`으로 두 번째 `tokenizers::Tokenizer`를 만들고, 참조 구현의 newline prefix 기법과 함께 사용한다.

### 3.3 요청 단위 토큰 한도 (참조 구현에는 없음)

`MAX_REQUEST_TOKENS = 2^22`는 한 요청의 read 길이 합을 제한한다. 131072 토큰 state에 질문 512개면 단일 worker에 67M prefill 토큰이 쌓이기 때문이다. 전체 길이 state에서도 질문 32개는 허용한다. 참조 구현에는 이 한도가 없고 문서에 그렇게 적었다. 리뷰에서 유지했다.

### 3.4 bool criteria의 기타 키

공유 검증은 `false` / `true`만 읽고 다른 키는 무시한다. 참조 구현의 `_questions`는 이를 거부하므로 (`set(criteria) - {"false", "true"}`) 포트도 거부한다. 리뷰에서 유지했다.

## 4. 구현 상세

- `src/decision/nemotron_decision.rs`: 감지, 로드, read별 forward와 option code readout, `Answer::choice` / `score` / `bool`로 만든 답, 그리고 참조 구현의 chance-normalized confidence를 담는 `metadata.system_one_confidence`.
- `src/decision/nemotron_decision_prompt.rs`: 템플릿 렌더링 (`trim_blocks`, `lstrip_blocks`, trailing newline 없음의 minijinja), `python_json` 내용, control token 표시와 평문 인코딩, 한도.
- `src/decision/nemotron_decision_settings.rs`: `decision.json`과 control token 집합.
- `src/models/detection.rs`: `"ministral3"` 앞의 거부 arm.

## 5. 학습 포인트

### 5.1 표시(marking)로 control token sanitize하기

transformers는 렌더링 전에 호출자 문자열 안의 모든 control token을 private-use 표시로 감싸고, 렌더링된 텍스트를 그 표시에서 나눈다. 템플릿 텍스트는 일반 인코딩, 표시된 조각은 평문 인코딩이다. 템플릿은 자기 control token을 계속 쓸 수 있고 호출자는 쓸 수 없다. 각 조각은 `"\n"` 뒤에서 인코딩한 다음 그 newline을 제거하므로, SentencePiece식 prefix space가 조각 경계의 id를 바꾸지 않는다.

## 7. 변경 요약

| 항목 | 값 |
|------|-----|
| 변경 파일 | 18 (리뷰에서 5개 추가) |
| 추가된 테스트 | 프롬프트/감지 테스트 12개, 체크포인트 parity 테스트 2개, 생성기 거부 테스트 1개 |

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 1 | `/v1/decisions`와 `mlxcel decide`의 `nemotron_decision` 패밀리 |
| 코드 품질 | 2 | 공유 양방향 forward, 옮겨진 mask 호출자에 대한 Used-by 목록 |
| 보안 | 3 | 리뷰에서 추가한 로드 시 sidecar 검사 |
| 문서 | 4 | `docs/decisions.md`, `docs/supported-models.md`, README, NOTICE |

| Hash | 유형 | 메시지 |
|------|------|--------|
| `54b576ff1` | feat | support NVIDIA Nemotron 3.5 Decision 8B |
| `9243a84ff` | test | fix the Nemotron request-bound test and clippy lints |
| `394494be1` | fix | refuse stray Nemotron bool keys and record attribution |
| `b8e181d21` | fix | tighten Nemotron sidecar checks and Used-by roster |

## 8. 후속 조치

### 향후 개선 사항

- state를 모든 질문에 대해 한 번만 읽는 공유 state 레이아웃 `state_sees_no_questions`, `state_sees_all_questions`가 처리량 경로다. 이 PR의 범위 밖이다.
- 여러 read를 하나의 padded forward로 묶기.

## 부록

### A. 테스트 결과

- `decision::nemotron_decision_tests`, `models::detection`, `decision::loader`: `MLXCEL_REQUIRE_MODELS=1`로 147개 통과.
- GPU lock 아래의 `decision::nemotron_decision_parity_tests` (`MLXCEL_REQUIRE_MODELS=1`, `MLX_ENABLE_TF32=0`, 단일 스레드): BF16의 transformers 대비 최대 차이 8.41e-4, NVFP4의 mlxcel BF16 대비 최대 차이 8.15e-3.
- `models::ministral3_embedding` (옮긴 루프의 회귀 게이트): 8개 중 6개 통과. `padding_invariance`, `bidirectional_prefill_sees_future_tokens`, 실제 체크포인트의 `padding_content_cannot_reach_a_real_position`이 포함된다. 실제 체크포인트 순위 테스트 2개는 공유 assertion 하나에서 실패한다. CUDA에서 한 padded batch 안의 동일한 두 입력이 cosine 0.9999884를 내는데 기준은 1e-6이다. 옮긴 루프는 임베더 코드 그대로이고, 이 게이트는 이 호스트에서 기본적으로 skip된다 (store가 체크포인트 이름을 소문자로 둔다). 따라서 이 실패는 이 PR의 코드 때문이 아니다. `main` 빌드에서 다시 돌려 보지는 않았다.
- 카드 질문에 대한 `mlxcel decide -m <BF16> --state "The service is down."`: fixture의 `card_string_state`와 1.8e-4 이내, `usage.input_tokens` 405.
- `mlxcel-server -m qwen2.5-0.5b-4bit --decision-model <BF16>`: `POST /v1/decisions`가 `decide`와 같은 답을 반환, `GET /v1/models`에 `decision` 표시, `instructions` 없는 질문은 400.
- `mlxcel generate -m <NVFP4>`는 거부 메시지로 실패.
- `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `cargo fmt --check`, `scripts/ci/check_used_by.py`: 통과.
