# 기술 보고서: PR #3865 - Granite Docling을 upstream fixture와 실제 체크포인트로 검증

**작성일**: 2026-12-10
**상태**: 작성 시점에 열린 draft (#3229 종료 예정)
**언어**: Rust, JSON
**위험도**: 낮음 (테스트, fixture, 로더 개선 1건. 수치 경로 변경 없음)

## 요약

`granite_docling` 런타임은 #3640에서 들어왔지만, upstream과 일치함을 증명하는 #3229의 인수 항목은 남아 있었다. 이 PR은 두 체크포인트의 공개 `config.json`을 fixture로 커밋하고, config 검증을 테스트 가능한 `parse_config`로 분리하며, `dense_*` 타일 그리드, `pixel_shuffle`, sine-cosine 테이블을 mlx-vlm 4a59281a 기준으로 검증하고, 작은 모델 end-to-end 테스트를 추가한다. 또한 GB10에서 실제 체크포인트를 비교했다. 500M은 생성 id 566개 전부 token-exact이고, 2B는 564개 중 562개가 일치하며 유일한 차이는 이후 다시 정렬되는 bf16 동점이다. 로더는 사용하지 않는 `connector.fine.*` 텐서를 더 이상 materialize하지 않는다.

## 1. 문제 정의

#3640은 vision tower, coarse connector, 공용 Granite 디코더로의 DeepStack 주입을 제공했지만 검증은 대부분 자기 일관성에 의존했다. #3229를 닫으려면 다음 네 가지가 필요했다.

- 실제 공개 config를 읽는 테스트가 없어서, 한 리비전에서 폭, 깊이, tap 목록, `rope_theta`가 틀려도 통과할 수 있었다. 2B와 500M은 모든 값이 다르다 (text 2048x24 대 1024x28, vision 1152x27 대 768x12, scale factor 2 대 4, 타일당 256 대 64 토큰, taps [8,16,24] 대 [3,7,10]).
- 타일 그리드 규칙, `pixel_shuffle`, 위치 테이블에 upstream 구현의 기준값이 없었다.
- 이미지 위치가 텍스트와 같은 디코더 상태 머신을 거친다는 것을 보이는 테스트가 없었다. chunked prefill, feature-cache hit, DeepStack이 실제로 사용되는지가 해당한다.
- 실제 페이지에서 mlx-vlm과 생성 id를 비교한 적이 없었고, 2B의 tied `lm_head`를 버려도 손실이 없다는 주장이 확인되지 않았다.

가장 위험한 함정은 `rope_theta`다. 최상위 값은 null이고 실제 1e7은 `text_config.rope_parameters`에 있으며, upstream `config.py`의 기본값 1e4는 이 체크포인트에 맞지 않는다.

## 2. 기술적 선택과 그 이유

### 2.1 #3640의 모듈 배치 유지

#3229는 `src/vision/connectors/`를 제안했다. tower와 coarse connector는 `src/vision/granite_docling_tower.rs`에 그대로 둔다. 옮기면 이 PR에 불필요한 파일이 바뀌고 테스트 추가분이 묻힌다. 대가는 이슈 본문과 배치가 다르다는 점이며 PR 본문에 명시했다.

### 2.2 로더에서 `parse_config` 분리

검증은 원래 디스크에 가중치가 있어야 하는 로드 경로 안에서 실행되었다. `parse_config`는 JSON을 받아 검증된 config를 반환하므로, 실제 config 두 개를 `tests/fixtures/granite_docling/ref/` (2B, rev 1188de9c)와 `ref-500m/` (rev 5c755096)에 커밋하고 필드별로 단언할 수 있다. 잘못된 입력 세 가지는 로드 에러로 테스트한다. `out_hidden_size`가 text 폭과 다른 경우, density router가 있는데 `use_fine_route`가 없는 경우, `scale_factor`가 패치 그리드를 나누지 못하는 경우다.

### 2.3 fixture는 mlxcel이 아니라 oracle에서 생성

`connector_reference.json`은 mlx-vlm 4a59281a `vision.py`에서 만들었다 (scale 2와 4의 pixel_shuffle, sine-cosine 테이블). `dense_*` 그리드는 페이지 크기 8종에 대해 각 공개 `processor_config.json`과 `get_tile_grid`로 검증한다. mlxcel이 만든 fixture는 현재 동작을 고정할 뿐이다.

### 2.4 upstream `TestModels.granite_docling`을 따른 작은 end-to-end 모델

실제 tower, tap 2개, 작은 디코더로 체크포인트 없이 확인한다. chunked prefill [1, 3, 5]가 한 번의 prefill과 같고, feature-cache hit이 같은 logits를 주며, DeepStack을 0으로 하면 이미지 위치 logits이 달라진다 (tap이 실제로 사용된다는 증거). 일반 Granite 디코더에 토큰 경로, tap 없는 경로, 전부 0인 tap을 넣으면 logits가 비트 단위로 같으며, 추가 임베딩 채널이 쓰이지 않을 때 영향이 없음을 보인다.

### 2.5 `connector.fine.*` 미적재

fine route는 범위 밖이다. 로더는 해당 텐서를 읽지 않으므로 메모리가 줄고, 아무도 읽지 않는 텐서에 대한 암묵적 의존이 사라진다. 2B의 tied `lm_head`는 기존처럼 버리며, 아래의 bitwise 확인이 그 근거다.

## 3. 실제 체크포인트 결과

환경: GB10 CUDA, `MLX_ENABLE_TF32=0`, 페이지 `docling_technical_report_p1.png` (512x512 타일 13개), 프롬프트 `<doclang>`, greedy, `-n 4096`, id는 `MLXCEL_PRINT_TOKEN_IDS`로 비교. Oracle은 Blaizzy/mlx-vlm 4a59281a, mlx 0.32.5.

| 확인 항목 | 500M | 2B |
|-----------|------|----|
| 프롬프트 id | 일치 (872) | 일치 (3368) |
| 생성 id (EOS 제외) | 566/566 일치 | 562/564 일치 |

- **2B의 차이**는 step 116의 "Lokesh" 대 "Lohesh"다. mlx-vlm 자체의 bf16 forward도 두 후보에 17.375를 주므로 argmax는 평가 순서가 결정하는 동점이다. f32에서는 oracle 토큰이 0.17 앞선다. 이후 id는 모두 다시 정렬되며, 이는 동점의 특징이고 실제 수치 버그라면 나타나지 않는 양상이다. reduction-order 계약(#932)과 일치한다. op별 동일 입력 parity와 greedy 정확성이 게이트이고 누적 drift는 기록만 한다.
- **서버 출력 = CLI 출력.** `image_url` data URL을 쓴 `mlxcel-server`가 두 번의 요청 모두 CLI 출력(564 토큰)과 정확히 같았다.
- **Tied head.** 2B의 `lm_head.weight`는 `model.text_model.embed_tokens.weight`와 비트 단위로 같다 (274,022,400개 중 차이 0). 따라서 `tie_word_embeddings`에서 버려도 손실이 없다.

## 4. 변경 요약

| 항목 | 값 |
|------|----|
| 변경 파일 | 8 (커밋 719480aea) |
| 추가/삭제 | +967 / -5 |
| 새 fixture | config 2개, connector reference JSON 1개 |
| 테스트 | `granite_docling` 필터 23개 통과 (`MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER` 기반 토크나이저 fixture 테스트 3개 포함), `docling` 22개, `granite` 98개 통과 |
| 게이트 | clippy `--lib --tests -D warnings`, `cargo fmt --check`, `check_used_by.py` 통과, `mlxcel arch --json`에 `granite_docling` 표시 |

변경 영역: `src/loading/vlm_granite_docling.rs` (parse_config 분리, fine 텐서 생략), `src/vision/granite_docling_tests.rs`, `src/vision/granite_docling_tower_tests.rs`, `src/vision/processors/granite_docling_tests.rs`, `tests/fixtures/granite_docling/`, `docs/supported-models.md` 한 줄.

## 5. 후속 조치와 미검증 영역

- 실제 체크포인트 end-to-end 실행은 페이지 한 장뿐이다. 표나 다단 레이아웃은 같은 코드를 지나지만 id 단위로 비교하지 않았다.
- step 116의 동점은 oracle 자체 점수로 논증했을 뿐 테스트로 고정되지 않았다. 이후 f32 기준 실행으로 fixture를 만들면 논증이 검증으로 바뀐다.
- fine route, density router, mtp head, tool calling은 범위 밖이며 해당 텐서는 에러 없이 로드되거나 버려진다.
- 관련: #3640 (포팅), #3229 (이 이슈), #932 (reduction-order 계약).
