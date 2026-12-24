# 기술 보고서: PR #3906 - SenseNova-Loop-9B 4-bit 및 길이가 다른 배치 디코드 검증

**작성일**: 2026-12-13
**상태**: 작성 시점에 열린 draft (#3899 종료 예정)
**언어**: Rust, Markdown
**위험도**: 낮음 (단위 테스트 2개 추가, 런타임 변경 없음)

## 요약

PR #3866은 `sensenova_loop`를 추가하면서 두 가지 검증을 남겼다. 양자화 체크포인트, 그리고 프롬프트 길이가 다른 행이 하나의 네이티브 디코드 스텝을 공유하는 경우다. 이 PR은 런타임 코드를 바꾸지 않고 둘 다 닫는다. `mlx_vlm.convert -q` 가중치 레이아웃과 길이가 다른 배치 디코드를 단위 테스트로 확인했고, 실제 4-bit 체크포인트를 GB10에서 mlx-vlm과 비교했다. 4-bit teacher-forced trace의 결정적 불일치는 이미지 0/42, 텍스트 3/3231로, #3866의 bf16 범위(0/47, 2/3298) 안이다. 텍스트 이상치 1건과 bf16 프롬프트 캐시 토큰 뒤바뀜 1건은 후속 과제로 기록한다.

## 1. 문제 정의

### 1.1 배경

PR #3866은 bf16 체크포인트와 길이가 같은 배치 행만 검증했다. 이슈 #3899는 4-bit 체크포인트 실행과, 프롬프트 길이가 다른 행의 배치 디코드를 요구한다.

### 1.2 기존 문제점

- **양자화 arm 없음.** 양자화된 mHC 라우터는 거부되므로, 변환된 레이아웃에서 라우터는 float32로 남고 나머지만 양자화됨을 보여야 했다.
- **길이가 다른 배치 없음.** #3866의 배치 확인은 길이가 같은 행만 썼다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| `prepare_text_weights`가 양자화 plane이나 라우터를 잘못 처리 | 높음 | 낮음 |
| 길이가 다른 행이 공유 스텝에서 단독 디코드와 달라짐 | 높음 | 낮음 |

## 2. 기술 검토

### 2.1 보안

런타임 변경이 없으므로 새로운 공격면이 없다.

### 2.2 성능

처리량 비교는 하지 않았다. GB10에서 4-bit 체크포인트 로드는 2.4초, 4.70 GB였다. 서버에서 96 토큰짜리 요청 2개를 동시에 보내면 192 토큰을 95 디코드 스텝에 처리했고 `n_busy_slots_per_decode`는 2였다.

### 2.3 호환성 및 의존성

- **호환성 파괴**: 없음.
- **새 의존성**: 없음.
- **모델 저장소(저장소 밖)**: `~/models-101/mlx/SenseNova-Loop-9B-4bit` (5.6 GB, affine 4-bit, group 64), `manifest.tsv` 행 `vlm qwen3_5 6 101 sensenova_loop`, 두 호스트의 링크를 재생성했다.

### 2.4 코드 품질

새 테스트는 `src/models/sensenova_loop_batch_tests.rs`에 있고, `sensenova_loop_tests.rs`가 더 커지지 않도록 `#[path]`로 하위 모듈에 연결했다.

## 3. 기술적 결정

### 3.1 검증만 수행, 런타임 변경 없음

**맥락:** 두 공백 모두 로더나 배치 경로의 버그를 숨기고 있을 수 있었다.

**근거:** 테스트와 실제 체크포인트 trace에서 bf16 범위를 벗어나는 불일치가 없어 코드 변경이 필요하지 않았다.

### 3.2 trace 통과 기준

**근거:** 결정적 불일치(상위 2개 logit 차이가 2.0 이상)가 #3866 bf16 기준선의 범위 안에 있고 identity plan arm(182/3298)과 멀어야 한다.

## 4. 구현 상세

### 4.1 아키텍처 변경

없음.

### 4.2 주요 코드 변경

- `quantized_non_router_weights_load_beside_float32_routers`: `mlx_vlm.convert -q` 레이아웃에서 `prepare_text_weights`가 양자화 plane을 저장된 그대로 두고 bf16 라우터를 값 그대로 float32로 변환함을 확인한다.
- `unequal_length_rows_prefilled_alone_decode_together_like_the_solo_rows`: 길이 5와 9의 프롬프트를 `tiny_model(true, true)`에서 각각 단독 prefill한 뒤 3 스텝 배치 디코드하면 단독 행과 1e-5 이내로 일치한다.
- `src/models/sensenova_loop_tests.rs`: 하위 모듈을 연결하는 4줄.

### 4.3 데이터 모델 변경

없음.

## 5. 학습 포인트

### 5.1 양자화에서도 라우터는 float32

**개념:** 변환기는 라우터 텐서 96개를 모두 F32로 저장하고 sidecar가 없으므로, 양자화 로드 경로에 라우터 역양자화가 필요 없다.

**적용:** 단위 테스트가 이 레이아웃을 고정하므로, 변환기가 바뀌면 테스트 실패로 드러난다.

### 5.2 복원된 snapshot은 캡처 조건에 좌우된다

**개념:** 다른 행이 활성인 동안 캡처한 prefix snapshot은 단독으로 캡처한 것과 다를 수 있다.

**적용:** 후속 과제 2번 참고.

## 6. 추가 학습

| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| Teacher-forced trace | 위치별 logit을 기준 구현과 비교 | 통과 기준 |
| Decided position | 상위 2개 logit 차이가 2.0 이상 | 실제 오류와 bf16 동점을 구분 |

관련: 이슈 #3899, PR #3866과 그 보고서, 이슈 #3217.

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 2 |
| 추가 줄 | +145 |
| 삭제 줄 | 0 |
| 추가 테스트 | 2 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|-----|------|
| 테스트 | 2 | 양자화 sanitize, 길이가 다른 배치 디코드 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `0d8cbe119` | test | cover SenseNova-Loop quantized sanitize and unequal-length decode |

## 8. 후속 조치

### 필수
- [ ] 차단 항목 없음.

### 모니터링 필요
- 텍스트 trace 이상치: chunk 3 위치 853에서 결정적 불일치 1건(mlxcel log-likelihood가 6.5 벗어남, dNLL 6.5)이 있으나 조사하지 않았다. 같은 정답 토큰은 다른 15개 위치에서는 동일하게 채점된다.
- bf16 프롬프트 캐시: 두 행이 동시에 실행되는 동안 캡처된 35 토큰 prefix snapshot을 순차 요청이 복원했을 때, 상위 2개 차이가 0.125 nat인 지점에서 토큰 하나가 뒤바뀌었다. 요청이 스스로 캡처한 snapshot은 정확히 복원된다. 서버 프롬프트 캐시 후속 과제로 별도 등록한다.

### 향후 개선
- 262,144 토큰 초과 no-YaRN arm: KV는 들어가지만(270k에서 약 15.5 GB) mlx-vlm 기준 구현이 bf16 logits 130 GB를 요구해 GB10의 121 GB를 넘는다. 청크 캐시 기준 구현은 새 도구가 필요하고 GPU 잠금을 수 시간 점유하므로 실행하지 않았다.
- 실제 left-padded 배치와 비디오 입력은 범위 밖이다.

## 부록

### A. 테스트 결과

`cargo test --profile test-fast --features cuda -p mlxcel --lib sensenova -- --test-threads=1`: 36개 통과. Clippy `-D warnings`(lib과 tests), `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` 모두 통과.

### B. 실제 체크포인트 검증

GB10, `--profile test-fast --features cuda`, 양쪽 모두 `MLX_ENABLE_TF32=0`. mlx-vlm `4a59281a`(`mlx` 0.32.5)로 auto_map을 제거한 임시 복사본을 변환했다.

| arm | top-1 | 결정적 (차이 >= 2.0) | perplexity |
|---|---|---|---|
| 이미지, "Describe the image.", 274 토큰 (id 동일, #3866은 277) | 2 / 128 | 0 / 42 | +0.30% |
| 텍스트, `docs/benchmarks.md`, `2048 4 8 6144` | 487 / 8192 | 3 / 3231 | -0.16% |

결정적 텍스트 불일치 중 2건은 차이가 2.0이고 기준 구현의 선택이 2위 또는 3위다. 나머지 1건이 후속 과제의 이상치다.

서버(`models/SenseNova-Loop-9B-4bit`, thinking off, temperature 0): 이미지 응답(프롬프트 277 토큰)과 텍스트 응답(23 토큰) 모두 일관되고 올바랐다. 20, 42 토큰 프롬프트를 각각 96 토큰씩 동시 실행한 뒤 순차 실행하면 출력이 동일했다. bf16에서 `--no-prompt-cache`로 같은 시험을 해도 동일했고 B=2에서 95 스텝이었다.

### C. 참고

PR #3866 보고서 `3866-sensenova-loop-9b-vlm-support-20261210`, mlx-vlm `4a59281a`.
