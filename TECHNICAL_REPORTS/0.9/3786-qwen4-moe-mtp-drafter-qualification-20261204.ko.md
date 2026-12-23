# 기술 보고서: PR #3786 - Qwen4-35B-A3B 내장 MTP 헤드를 드래프터로 검증

**작성일**: 2026-12-04
**상태**: 열린 드래프트 (#3769 종료 예정)
**언어**: Rust (설정 가드, 새 테스트 모듈), Markdown (문서)
**위험도**: 낮음. 디코드 경로는 바뀌지 않았다. 새로 추가한 설정 거부 두 개는 공개된 어떤 체크포인트도 쓰지 않는 헤드 설정에서만 동작한다. 이 계열의 MTP 게이트 동작은 테스트로 고정했을 뿐 바꾸지 않았다.

## 요약

#3767과 #3768 이후 Qwen4-35B-A3B(`qwen4_moe`)의 내장 MTP 헤드는 이미 `qwen4_exp` 드래프터 경로로 로드되었다. 자동 감지, 인덱스로 거른 헤드 로드, 유도된 설정, `NoEmbeddedMtpHead` 거부가 첫 실제 실행에서 모두 동작했다. 부족한 것은 런타임 버그가 아니라 검증(qualification)이었다. 타깃에서 유도한 헤드 설정이 타깃 자신의 해석과 같다는 증거가 없었고, 실제 공개 레이아웃을 돌려 본 테스트가 없었고, 이 계열의 B=1 게이트는 고정되어 있지 않았고, 문서는 헤드를 여전히 "감지되지만 검증되지 않음"으로 적고 있었다.

이 PR은 테스트, 설정 거부 두 개, 로그 수정, 문서, 실제 체크포인트 증거를 추가한다. 시험한 두 빌드 모두 classic 디코딩과 바이트 단위로 같은 출력을 냈다. 처리량은 한 호스트에서만 측정했고 참고용이다.

## 1. 변경 내용

- **설정 테스트** (`src/models/qwen4_moe_mtp_config_tests.rs`). 커밋된 `Qwen/Qwen4-35B-A3B` `config.json`에서 헤드 설정을 유도한다. 전문가 수, top-k, `hc_lowrank`, 인덱서 형태, `norm_topk_prob`, rope는 타깃 자신의 해석과 같아야 하고, 설정을 바꾸면 각각 따라 움직여야 한다. FP8 `quantization_config`는 블록 128과 mxfp8 전문가를 만들고, 블록 64는 거부된다. oQ `mtp.*` 오버라이드는 접두어를 뗀 이름, `mode` 키, 공유 전문가의 그룹 128을 유지한다.
- **거부 두 개** (`qwen4_exp_mtp_config.rs`). 헤드는 `mtp_use_dedicated_embeddings: true`와 null이 아닌 `mtp.mtp_use_hidden_state_from_layer`를 이름을 들어 거부한다. 둘 다 헤드에 잘못된 임베딩이나 은닉 상태를 먹이기 때문이다. 값이 없거나 `false`, `null`이면 계속 허용한다. 검사는 `Qwen4ExpMtpConfig::from_json` 안에서 실행되어 분리 디렉터리 경로와 내장 헤드 경로가 모두 거친다. 그 외의 값은 문자열 `"true"`를 포함해 모두 거부한다(fail closed). 공개된 모든 설정(`Qwen/Qwen4-35B-A3B`, `-FP8`, `-oQ4e-mtp`, `-4bit`, `-4bit-text`, Qwen3.8-Flash-Next 타깃과 드래프터)은 통과한다.
- **체크포인트 테스트** (`src/models/qwen4_moe_mtp_checkpoint_tests.rs`, 기본은 ignored). 공개 레이아웃마다 헤드만 로드하고, `-4bit` 빌드가 `NoEmbeddedMtpHead`로 거부되는지 확인한다. `MLXCEL_REQUIRE_MODELS=1`로 실행하면 체크포인트가 없을 때 건너뛰지 않고 실패한다.
- **GPU 세대 게이트 테스트.** `qwen4_exp` / `qwen4_moe` 타깃은 배치를 지원하므로 B=1 MTP 게이트(#1217)의 기본값은 Apple GPU 세대 13, 14(M1, M2)에서 꺼짐, 세대 15(M3)부터 켜짐이다. 적응형 프로파일이 모호하면 이 기본값으로 돌아간다. `--draft-model`이 없으면 드래프터를 아예 찾지 않으므로 기본 실행은 드래프트하지 않는다. `generate`의 명시적 `--draft-model`이나 서버의 `MLXCEL_ENABLE_MTP_B1=1`은 여전히 MTP를 강제한다. 게이트는 범용이다. `MtpPolicy::initialize`와 `mtp_b1_should_run`이 로드된 모델에서 `supports_batching()`을 읽는다.
- **문구.** 자동 감지 로그에 `model_type`을 넣었다. `src/main.rs`와 `src/bin/mlx_server.rs`의 `--draft-model` 도움말, `docs/supported-models.md`의 새 MTP 행, `docs/mtp-policy-api.md`의 문장이 `qwen4_moe`를 다룬다. 거부 또는 범위 밖 줄에서는 "감지되지만 검증되지 않음" 절만 지웠다. 같은 문장을 고치는 #3785와 겹치지 않도록 그 줄의 수정은 이것뿐이다. 두 문서 모두 저장소에 한국어 대응본이 없다.

## 2. 검증 매트릭스

모든 실행: M1 Ultra, 128 GB (Apple GPU 세대 13). `mlxcel generate -m <dir> --draft-model <dir> -n 256 --temp 0 --show-reasoning`, `--draft-kind` 없음. 영어, 코드, 한국어 프롬프트에서 독립 classic 실행과 바이트 단위로 비교했다.

| 빌드 | 프로브 | 수락률 영/코드/한 | MTP tok/s | Classic tok/s | 저장된 헤드 |
|---|---|---|---|---|---|
| `Qwen4-35B-A3B-FP8` | 블록 4에서 통과 | 0.354 / 0.569 / 0.346 | 11.97 / 15.84 / 12.11 | 19.28 / 20.32 / 20.59 | 텐서 1565개, 912,139,776 B |
| `oQ4e-mtp` | `qmv_wide`에서 실패, 끄면 통과 | 0.424 / 0.622 / 0.390 | 41.13 / 55.14 / 41.21 | 45.11 / 44.54 / 44.61 | 텐서 76개, 510,062,208 B |

- 두 빌드 모두 세 프롬프트에서 출력이 classic과 바이트 단위로 같다.
- tok/s 열은 M1 한정이며 참고용이다. M1은 MTP에 불리한 호스트로 알려져 있다. Qwen 3.8 27B는 자체 헤드로 M1에서 0.98x, 같은 수락률에서 M5 Max는 1.63x, M3 Ultra는 1.67x다(`docs/benchmarks.md`). 4토큰 검증의 MoE 전문가 합집합이 이 비용을 더 키운다. 측정 중 호스트에서 다른 빌드가 돌고 있었으므로 한가한 호스트의 벤치마크가 아니다. 이 PR은 M3나 M5에서 빨라진다거나 느려진다는 주장을 하지 않는다.
- `oQ4e-mtp`는 FP8 빌드의 `tokenizer-compat` 토크나이저로 실행했다. 그 `tiktoken.model`은 CRLF 차이를 제외하면 같다.
- 최대 메모리: FP8 75.5 GB(classic 68.0 GB), oQ4e 36.0 GB(35.2 GB).
- 공식 bf16 빌드의 헤드만 로드: 텐서 31개, 1,717,249,536 B, 합쳐진 `gate_up_proj`는 로드 시 분리.
- 서버: `mlxcel-server --model-draft <dir>`의 스트리밍 chat은 헤드가 드래프트한 응답에서 classic `generate`와 같은 바이트(추론과 본문)를 두 빌드, 세 프롬프트 모두에서 냈다.
- 적응형 정책: 프로파일링 요청 4개 뒤 DECLINE으로 정착한다. FP8은 검증 라운드 141.3 ms, classic 스텝 52.7 ms, 추정 속도 향상 0.73으로 거부 구간이다. oQ4e는 추정 1.14로 모호 구간이며 정적 기본값(꺼짐)으로 돌아간다.
- `Qwen4-35B-A3B-4bit-text`에서 `--draft-kind mtp`는 `NoEmbeddedMtpHead` 메시지로 거부된다. 종류를 주지 않으면 이 디렉터리는 기본 대체 경로로 해석된다.

## 3. 음성 대조군

헤드에 들어가는 타깃 스트림을 0으로 만드는 커밋되지 않은 패치를 적용하면 영어 수락률이 FP8에서 0.354에서 0.007로, oQ4e에서 0.424에서 0.005로 떨어지고 출력은 그대로다. 수락률이 헤드가 받는 실제 타깃 스트림에 의존한다는 것, 그리고 헤드 입력이 틀려도 검증이 정확하므로 손해는 속도이지 정확성이 아니라는 것을 보여 준다.

## 4. 테스트

- `cargo test --profile test-fast --features metal,accelerate --lib qwen4_moe -- --test-threads=1`: 23 통과, 2 ignored.
- `--lib qwen4_exp_mtp`: 20 통과(게이트 테스트 포함).
- ignored 상태인 헤드 로드 테스트 2개는 `MLXCEL_REQUIRE_MODELS=1`로 통과한다.
- clippy와 fmt는 깨끗하다.

## 5. 리뷰 결과

구현 리뷰에서 차단 이슈는 없었다. PR에서 고친 것: 게이트 테스트 주석이 M1과 M2를 한 세대로 묶었으나 실제로는 13과 14다. M3, M5 처리량 주장으로 읽히던 주석은 거부 구간 규칙으로 고쳐 썼다. 새 거부가 두 개 있으므로 PR 본문은 "디코드 경로는 바뀌지 않음"으로 바꿨다. 보안과 성능 리뷰에서는 CRITICAL, HIGH, MEDIUM 항목이 없었다. LOW 두 개는 남겼다. 거부 메시지가 문제의 JSON 값을 길이 제한 없이 넣는데, 이웃한 `mtp_num_hidden_layers`와 `block_size` 오류도 이미 그렇게 한다. 객체가 아닌 `text_config.mtp`는 은닉 상태 검사를 건너뛰는데, 공개된 설정 중 그런 형태는 없다.

## 6. 보류 항목

- `oQ4e-mtp` 빌드는 tiktoken 모델만 제공하므로 FP8 빌드의 토크나이저가 필요하다. 네이티브 토크나이저는 #3770에서 추적한다.
- bf16 전체 타깃 실행(공유 128 GB 호스트에서 93 GB). bf16 빌드에서는 헤드만 로드했다.
- Apple GPU 세대 15 이상(M3, M4, M5)의 처리량. 측정 전까지 문서는 M1 수치를 M1 한정으로 적는다.

## 7. 후속 과제

- 드래프터 없는 classic `mlxcel-server`는 코드 프롬프트에서 오프라인 classic `generate`와 출력이 다르다. 두 빌드 모두 그렇고, MTP 서버는 `generate`와 일치한다. MTP와 무관한 차이이며 여기서는 다시 실행하지 않았다. classic 서버 경로를 따로 살펴봐야 한다.
- MTP 버스트 뒤에는 프롬프트 캐시 스냅샷 기부(donation)를 건너뛴다. 이 PR에서는 바꾸지 않았다.
