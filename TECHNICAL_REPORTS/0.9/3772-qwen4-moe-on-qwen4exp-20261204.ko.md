# 기술 보고서: PR #3772 - qwen4_exp 경로에서 Qwen4-35B-A3B(qwen4_moe) 지원

**작성일**: 2026-12-04
**상태**: 머지됨 (`f680e62a2`, #3767 종료)
**언어**: Rust (`qwen4_exp` 로더, 레이아웃 감지, 설정, 서버 채팅 경로, 토크나이저), Python (fixture 생성기, mlx-vlm logit trace arm), Markdown (문서), JSON과 safetensors fixture
**위험도**: 중간. 가장 중요한 로드 결정, 즉 zero-centered norm이 `w`로 저장되었는지 `1 + w`로 저장되었는지를 텐서 키 레이아웃으로 정한다. 이 결정이 틀리면 에러 없이 그럴듯한 출력이 나온다. 애매한 레이아웃은 추측하지 않고 이름을 밝혀 거부하며, 결정은 두 upstream 레이아웃의 fixture와 실제 체크포인트 trace로 검증된다. 서버 변경은 메시지 텍스트에 control token 철자가 들어 있는 Qwen4 요청에만 영향을 준다.

## 요약

Qwen4-35B-A3B는 `model_type: qwen4_moe`(텍스트 설정 `qwen4_moe_text`)를 선언한다. mlxcel은 이 타입을 몰랐지만, 아키텍처는 이미 `qwen4_exp`(Qwen3.8-Flash-Next)로 서빙하던 것과 같다. transformers는 모든 `Qwen4Moe*` 클래스를 대응하는 `Qwen4Exp*` 클래스의 하위 클래스로 정의하고, mlx-vlm의 `qwen4_moe`는 `qwen4_exp` 모델을 그대로 재사용한다(Neywa-Labs/mlx-vlm#2897). 따라서 작업은 새 모델이 아니라 주변의 세 문제였다. 타입 별칭이 리터럴 `qwen4_exp`를 비교하던 모든 게이트에 닿아야 했고, 공개 체크포인트는 같은 모델을 설정 필드로 구분할 수 없는 세 가지 텐서 레이아웃으로 저장하며, 공식 저장소는 루트에 `tokenizer.json`이 없고 Qwen3.8과 의미가 다른 채팅 템플릿을 쓴다.

이 PR은 별칭을 목록 하나로 모으고, mlx-lm의 `sanitize`처럼 키 레이아웃으로 norm 저장 방식을 정하고, mlx-lm 레이아웃(병합된 block inject, head별 n-gram 테이블, 2차원 patch embedding, `weight_scale`)과 텍스트 전용 빌드를 로드하고, `tokenizer-compat/`로 폴백하며, 서버에서는 메시지 텍스트에 control token 철자가 있으면 요청을 data segment 단위로 인코딩한다. 머지 시점에 FP8 체크포인트는 여전히 이름을 밝혀 거부되었고, 이는 #3776에서 풀렸다.

## 1. 문제 정의

- **타입 게이트.** 감지, `mlxcel arch`, prompt-cache snapshot 크기 계산, SSD expert streaming, `prepare-expert-stream`, 내장 MTP head 감지가 각각 리터럴 `qwen4_exp`를 비교했으므로 `qwen4_moe`는 그중 첫 게이트에서 실패했다.
- **Norm 저장 방식.** 여덟 가지 norm weight 접미사(`q_norm`, `k_norm`, `hc_norm`, `norm_key`, `norm_query` 등)는 zero-centered이고, 모델은 `1 + w`를 적용한다. Hugging Face와 mlx-vlm 레이아웃은 `w`를 저장하고, mlx-lm 변환기(ml-explore/mlx-lm#2140, ml-explore/mlx-lm#2141, 미머지)는 이를 접어 `1 + w`를 저장한다. 이 PR 전에는 `optiq_vision` 마커만 unfold를 일으켰으므로, mlx-lm 변환본은 `w`로 읽혀 에러 없이 `1 + (1 + w)`로 실행되었을 것이다. 아래 검증 표의 되돌린 arm이 그 비용을 보여 준다.
- **그 밖의 mlx-lm 레이아웃 차이.** `block_inject_weight`가 `input_mix_weight_down`에 병합되어 있고(`hc_lowrank + hc_count`행), n-gram 테이블이 row shard 대신 head별로 하나씩 있으며 hash-state 텐서는 빠져 있고, vision tower가 `model.vision_tower.*` 아래에 2차원 patch embedding으로 있고, `ngram_embedding.weight_scale`이 있다.
- **토크나이저와 템플릿.** 공식 저장소의 참조 토크나이저는 `tiktoken.model` 위의 원격 Python 코드이고, `tokenizer-compat/` 디렉터리에 `tokenizer.json`과 템플릿이 있다. 템플릿의 `enable_thinking`은 세 상태를 가지므로, 서버가 기본으로 넘기던 명시적 `true`는 `reasoning_effort="off"`와 충돌한다. 또 참조 토크나이저는 메시지 텍스트를 데이터로 취급한다. 사용자가 입력한 `<think>`는 control token이 아니라 문자이고, 렌더링 후 통째로 토크나이즈하는 기존 경로는 이를 재현하지 못했다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| 별칭 목록 | `mlxcel-core`의 `QWEN4_EXP_FAMILY_MODEL_TYPES`가 감지, registry 별칭, snapshot 크기 계산, SSD expert streaming과 `prepare-expert-stream`, 내장 MTP head 감지를 담당한다. `SNAPSHOT_FAMILY`(영속화된 태그)와 tensor-parallel 이름 맵은 게이트가 아니므로 바꾸지 않았다. |
| 설정 | `qwen4_moe` 기본값은 mlx-vlm 설정 클래스를 따른다. `norm_topk_prob`가 없으면 true, `output_gate_type`은 `hidden_act`에서 기본값을 얻고, 없는 `rope_parameters` 키는 Qwen4 기본값을 쓴다. `qwen4_exp` 설정은 더 엄격한 계약을 유지한다. |
| 레이아웃 감지 | 새 파일 `src/models/qwen4_exp_layout.rs`: `detect_norm_storage`, `unfold_zero_centered_norms`, `split_merged_block_inject`, `apply_ngram_weight_scale`, 그리고 `Qwen4ExpLayoutError` variant들. |
| 로더 | `src/loading/vlm_qwen4_exp.rs`와 `qwen4_exp_sanitize.rs`가 레이아웃 결정을 적용한다. `vision_config`가 없는 체크포인트는 같은 wrapper로 텍스트 전용 로드되고, `model.vision_tower.*`는 patch embedding을 복원해 tower로 매핑된다. |
| PLE | head별 n-gram 테이블을 row shard가 만드는 것과 같은 논리 테이블로 읽고, hash state는 설정에서 유도한다. |
| 토크나이저 | 루트 `tokenizer.json`이 우선이고, 없으면 `tokenizer-compat/tokenizer.json`과 그 템플릿을 쓴다. `--lang-bias`도 같은 파일을 해시한다. |
| 서버 | 새 파일 `src/server/qwen4_chat_segments.rs`(data segment 인코더)를 `chat_request.rs`, `chat_template.rs`, `routes/chat.rs`, `state.rs`에 연결했다. disaggregated router는 사전 렌더링된 prompt id를 거부하는 메시지에서 Qwen4 경우를 명시한다. |
| Fixture와 도구 | `tests/fixtures/qwen4_moe/`(두 upstream 레이아웃으로 쓴 작은 float32 모델, 참조 logit, 설정, 템플릿, 생성기), `scripts/qwen4_moe_mlx_vlm_logit_trace.py`, `docs/environment-variables.md`의 `MLXCEL_QWEN4_NORM_STORAGE` 항목. |

## 3. 기술적 선택과 그 이유

### 3.1 키 prefix로 norm 저장 방식을 정하고, 증거가 충돌하면 거부

규칙은 mlx-lm `sanitize`가 쓰는 것과 같다([`mlx_lm/models/qwen4_exp/checkpoint.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen4_exp/checkpoint.py)의 `fold`). `model.language_model.*`와 `language_model.*`는 `w`, 접두사 없는 `model.*`는 `1 + w`이며, `optiq_vision` 블록은 여전히 접힌 변환본을 뜻한다. 설정 필드가 더 나은 증거겠지만 그런 필드는 없고, mlx-lm 체크포인트를 쓴 변환기가 자기가 쓴 것에 대한 권위다.

규칙으로 결정할 수 없는 세 레이아웃은 추측하지 않고 이름 있는 에러로 만든다.

- `AmbiguousNormLayout`: 두 prefix 아래에 norm이 있다.
- `ConflictingNormLayout`: 접두사 없는 `model.*` 키 옆에, 변환되지 않은 Hugging Face 텍스트 export만 가진 텐서가 있다. 텍스트 전용 Hugging Face export도 접두사 없는 키를 쓰지만 `w`를 저장하므로, 이 검사가 없으면 prefix 규칙이 원본 norm에서 조용히 1을 뺐을 것이다. 증거는 `mlp.experts.*`와 `ngram_embedding.shard_*`로 판단한다. n-gram hash-state 텐서는 일부러 쓰지 않는다. OptiQ Qwen3.8-Flash-Next 빌드도 이를 접두사 없는 `model.*` 아래에 저장하므로, 마커 없는 OptiQ 텍스트 전용 빌드가 거부되기 때문이다(`92ad4a1`의 리뷰 후속 수정).
- `PerHeadTablesUnderMlxVlmPrefix`: `language_model.*` 옆에 head별 n-gram 테이블이 있다. mlx-lm은 이 prefix를 `shards.K` 옆에서만 `w`로 읽으므로 두 참조 구현의 판단이 갈린다.

거부 메시지는 `MLXCEL_QWEN4_NORM_STORAGE=zero_centered|folded`를 안내한다. 이 변수는 감지를 건너뛰고 지정한 대로 norm을 읽는다. 감지기가 거부한 체크포인트를 위한 탈출구이자 trace의 negative-control arm이다.

### 3.2 로드 시 mlx-lm 레이아웃을 모델 레이아웃으로 되돌림

모델 코드는 텐서 레이아웃 하나만 유지한다. 병합된 mix-down은 행 수로 분리하고, inject는 mix-down의 양자화 쌍을 물려받는다. head별 테이블은 같은 논리 테이블로 읽으므로 lookup 경로는 row shard 레이아웃과 공유된다. `weight_scale`은 dense 테이블에, 또는 양자화된 테이블의 scales와 biases에 곱한다. 잘못된 입력은 어떤 변경보다도 먼저 거부한다. NaN, 무한대, 0인 `weight_scale`(`WeightScaleInvalid`), rank나 행 수가 틀린 병합 mix-down sidecar(`MixDownSidecarShape`), 오버플로하는 patch-embed 설정 차원(checked arithmetic), 외부 `ple_storage` 테이블 위의 1이 아닌 scale이 그 대상이다.

### 3.3 서버의 data segment 인코딩, 실패 시 닫힘

Qwen4 채팅 요청의 메시지 텍스트에 control token 철자가 있으면, 서버는 각 메시지 텍스트를 sentinel 쌍으로 감싸 템플릿을 렌더링한 뒤, 템플릿 골격은 added-vocabulary 매칭을 켠 채로, 표시된 텍스트는 끈 채로 인코딩한다. 이렇게 하면 체크포인트의 [`README-tokenizer.md`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md) 예제의 token id 36개가 재현된다. sentinel 선택은 리뷰 커밋 세 개를 거쳐 완성되었다.

- `81dcb1d`: 쌍을 요청마다 비문자 U+FDD0..U+FDEF 32개 중에서, 어떤 메시지 텍스트, 도구 정의, kwarg에도 나오지 않는 것으로 고른다(이전에는 U+FDD0을 입력하면 요청이 flat 인코딩으로 돌아갔다). control 철자는 메시지별로 합친 content 전체에서 찾는다(이전에는 두 content part에 나뉜 `<thi` + `nk>`가 빠져나갔다). 여러 part로 된 assistant content는 템플릿의 `| trim`처럼 렌더링된 양 끝에서만 trim한다.
- `44f3b0e`: 후보 목록이 기본 쌍에서 시작하도록 해 dead-code lint를 없앴다.
- `bcdbd74`: 쌍을 직렬화된 메시지 목록 전체와 대조한다. 과거 tool call의 이름과 인자처럼 표시되지 않는 필드도 렌더링되어 분할을 어긋나게 할 수 있었기 때문이다.

control 철자가 발견된 뒤 이 경로의 모든 실패는 flat 토크나이즈로 돌아가지 않고 400이 된다(`92ad4a1`). 후보 32개를 모두 쓴 요청도 거부한다. 이런 대화는 Kimi K3의 opt-out처럼 다음 턴 prompt-cache warm-up도 받지 않는다. warm-up probe는 flat으로 토크나이즈되므로 segment 인코딩된 id와 일치할 수 없기 때문이다.

### 3.4 세 상태 `enable_thinking`은 정의하지 않은 채로 둠

이 템플릿에서는 서버가 명시적 `enable_thinking=true`를 넘기지 않는다. 템플릿이 이를 `reasoning_effort="off"`와 충돌로 보기 때문이다. 모르는 effort(Qwen3.8에서는 유효한 `medium`)와 충돌하는 쌍은 템플릿 자체의 메시지와 함께 400을 반환한다.

## 4. 검증 (PR 본문과 문서 기준)

Fixture: mlx-vlm `bb224121`(Hugging Face 레이아웃)과 ml-explore/mlx-lm#2141 변환기 `9e1accb`(mlx-lm 레이아웃)로 쓴 작은 float32 모델 하나가, 40 토큰 prefill과 8 디코드 스텝에서 두 레이아웃 모두 mlx-vlm logit과 상대 오차 `1e-5` 안에서 일치한다. fold 감지를 건너뛴 negative control은 양방향 모두 그 1000배 넘게 벗어난다. 두 fixture 레이아웃이 sanitize 후 같은 텐서 집합이 되는지도 테스트로 확인한다.

실제 체크포인트, M1 Ultra 128 GB. `generate`는 `2510318c3`의 release 빌드, trace와 서버는 `--profile test-fast` 빌드에서 실행했다. PR 본문에 따르면 이후 리뷰 커밋은 에러 경우, segment 경로, 입력 검사만 바꾸며 유효한 체크포인트의 로드와 forward 경로는 바꾸지 않는다.

- `mlx-community/Qwen4-35B-A3B-4bit-text`: cold 로드 10.8초, 29.5 GB, 약 45 tok/s. `-p "The capital of France is" -n 64 --temp 0`은 기본 `high` effort에서 64 토큰을 모두 reasoning 채널에 쓴다. `-n 256`은 `Paris.`로 끝나고, `--reasoning-effort off`는 29 토큰으로 `The capital of France is **Paris**.`라고 답한다.
- `docs/architecture.md` 위 teacher-forced logit trace, 256 폭 forward로 1024 위치:

| 참조 | 후보 | 결정된 top-1 불일치 | Perplexity |
|---|---|---|---|
| mlx-lm PR head | mlxcel | 1 / 476 | 16.154 대 16.437 (+1.75%) |
| mlx-lm PR head | mlxcel, `MLXCEL_QWEN4_NORM_STORAGE=zero_centered` | 471 / 476 | 1.65e6 |
| mlx-vlm | mlxcel | 0 / 469 | 16.508 대 16.437 (-0.43%) |
| mlx-vlm | mlx-lm PR head | 2 / 469 | 16.508 대 16.154 (-2.14%) |

mlx-lm arm과 되돌린 arm은 fold 결정을 검증한다. mlx-vlm arm은 산술을 검증하며, mlx-vlm은 이 레이아웃을 읽지 못하므로 `scripts/qwen4_moe_mlx_vlm_logit_trace.py`가 메모리에서 텐서를 변환한다. mlxcel과 mlx-lm 사이의 차이는 두 참조 구현 사이의 차이다. `docs/supported-models.md` 항목은 되돌린 arm을 mlx-vlm 기준으로 보고한다(결정된 469개 중 463개).

- 긴 컨텍스트, `docs/CONTINUOUS_BATCHING.md` 위 2560 토큰 forward 한 번: mlx-vlm 대비 결정된 1016개 중 0개(+1.26%), sparse QSA 분기가 도는 토큰 2051 이후 508 위치에서는 211개 중 0개(+1.74%, 같은 구간 mlx-lm 대 mlx-vlm은 +2.83%). mlx-lm 대비 1021개 중 1개(+1.21%). 4,053 토큰 프롬프트를 올바르게 요약하고, 끝에 심어 둔 code word를 기억해 낸다.
- `mlxcel-server`: 도구를 선언한 스트리밍 요청은 reasoning delta 뒤에 `get_weather {"city":"Paris","days":3}`와 `finish_reason: tool_calls`를 반환하고, 도구 결과가 담긴 후속 요청에 답한다. `medium`과 충돌하는 `enable_thinking`은 400을 반환한다.
- `mlx-community/Qwen4-35B-A3B-4bit`는 `tests/fixtures/test_image_shapes.png`를 올바르게 설명하고, 텍스트 전용 빌드는 같은 요청을 이름을 밝혀 거부한다.
- 로더에는 읽지 않은 텐서 경고가 없으므로 완전성은 다른 방법으로 확인했다. 두 실제 인덱스의 키 패턴이 양자화 sidecar를 빼면 mlx-lm fixture와 같다.
- 워크스페이스 게이트: 이 PR이 건드리지 않은 파일에서 두 실패(`deepseek_v41_fakequant_tests::fp4_e4m3_scale_ties_round_to_the_even_grid_point`, `mlxcel-core` `ffi_tests::metal_few_row_dense_matmul_matches_single_rows`)가 있었고, 리뷰 커밋 전에도 있었다.

## 5. 기술적 검토 사항

리뷰 기록은 PR 코멘트(구현 리뷰, 후속 코멘트, 보안과 성능 리뷰)에 있다. GitHub review 객체는 없다.

| 지적 사항 | 심각도 | 머지 시점 상태 |
|---|---|---|
| 메시지 텍스트의 sentinel 문자가 요청을 flat 인코딩으로 되돌렸다 | HIGH | 수정 (`81dcb1d`, `bcdbd74`) |
| control 철자를 content part별로 검사해, 나뉜 `<think>`가 빠져나갔다 | HIGH | 수정 (`81dcb1d`) |
| 여러 part로 된 assistant content가 표시 후 템플릿의 바깥 trim 필터를 잃었다 | MEDIUM | 수정 (`81dcb1d`) |
| head별 테이블 옆의 `language_model.*`를 조용히 `w`로 읽었다 | MEDIUM | 수정: `PerHeadTablesUnderMlxVlmPrefix` |
| n-gram hash-state 텐서를 Hugging Face 전용 증거로 세면 마커 없는 OptiQ 빌드가 거부된다 | MEDIUM | 수정 (`92ad4a1`) |
| `--lang-bias`가 공식 레이아웃에 없는 루트 `tokenizer.json`을 해시했다 | MEDIUM | 수정 (`92ad4a1`) |
| 템플릿 거부 외의 segment 인코딩 에러가 flat 토크나이즈로 폴백했다 | MEDIUM | 수정: 요청 에러 (`92ad4a1`) |
| segment 대화에서 다음 턴 prompt-cache warm-up이 쓸모없는 flat prefill을 돌렸다 | MEDIUM | 수정: 건너뜀 (`92ad4a1`) |
| 미디어나 assistant prefill이 있는 요청과 `mlxcel generate`는 여전히 flat으로 토크나이즈하고, 과거 tool call 이름과 인자는 골격으로 렌더링된다 | MEDIUM | 미해결, 문서화된 제약 |
| `apply_ngram_weight_scale`이 NaN, 무한대, 0 scale을 받아들였다 | LOW | 수정: `WeightScaleInvalid` |
| `split_merged_block_inject`가 rank와 행 수를 확인하지 않고 sidecar를 잘랐다 | LOW | 수정: `MixDownSidecarShape` |
| `restore_mlx_lm_patch_embed`가 오버플로 검사 없이 설정값을 곱했다 | LOW | 수정: checked arithmetic |
| `apply_ngram_weight_scale`이 float가 아닌 테이블 텐서를 조용히 건너뛰었다 | LOW | 머지 시점 미해결. #3776이 이름 있는 에러(`WeightScaleNotApplied`)로 바꿈 |
| flat `qwen4_moe_text` 설정은 `qwen35_vl_token_ids`에서 실패하고, 내장 MTP 설정은 중첩된 `text_config`를 요구한다 | LOW | 미해결. 공개된 flat 체크포인트는 없음 |
| `text_config_from_full`에 flat 설정의 `eos_token_id`에 관한, 아래에 코드가 없는 주석이 남아 있다 | LOW | 미해결 |
| 모든 Qwen4 요청이 철자 검사 전에 메시지 목록, 도구, kwarg를 직렬화하고, `plain` 토크나이저는 어휘 전체를 다시 직렬화해 지연 생성된다 | LOW | 미해결 |

## 6. 머지 시점에 하지 않은 것

- 공식 bf16 체크포인트(113 GB)와 `oQ4e-mtp`는 실제 가중치로 실행하지 않았다. 레이아웃은 fixture와 키 레이아웃 테스트로만 검증된다. `oQ4e-mtp`는 tiktoken 모델만 제공하므로 머지 시점에는 로드 가능한 토크나이저가 없었다.
- 참조 토크나이저가 도구 블록과 tool call 본문 안에 긋는 segment 경계, 그리고 응답 쪽의 control token id 기준 분할은 재현하지 않는다. 응답이 직접 `<think>`를 적으면 그 뒤가 reasoning 채널로 간다.
- `qwen4_moe` 체크포인트의 내장 MTP head는 감지되지만 drafter로 검증되지 않았다(이후 #3786에서 검증).
- Qwen3.8-Flash-Next 체크포인트는 실제 가중치로 다시 실행하지 않았고, fixture 테스트는 통과한다.
- `prepare-external-ple`은 row shard만 읽으므로 head별 레이아웃을 받지 않는다.

## 7. 학습 포인트

- 어떤 설정 필드도 레이아웃을 기록하지 않는다면, 생산자 자신의 변환기가 쓰는 증거를 택하고 두 생산자의 규칙이 갈리는 경우는 거부한다. 한 생산자에게 맞는 추측은 다른 생산자에게 조용히 틀리며, zero-centered norm 오류는 깨진 텍스트로 드러나지 않는다.
- 결정을 되돌리는 negative control(`zero_centered` arm, fold를 건너뛴 fixture)이 있어야 통과한 parity 테스트가 의미를 가진다. 476개 중 1개 불일치는 476개 중 471개 옆에 놓일 때에만 정보가 된다.
- sentinel로 사용자 텍스트를 표시하는 방식은, 표시되지 않는 필드까지 포함해 템플릿이 렌더링하는 어디에도 sentinel이 나올 수 없을 때에만 안전하다. 직렬화된 입력 전체를 기준으로 요청마다 고르고 실패 시 닫히게 하면 이 부류의 문제가 막힌다.
