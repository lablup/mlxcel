# 기술 보고서: PR #3716 - feat(decision): LFM3 d1 결정 모델 추가

**작성일**: 2026-12-03
**상태**: 구현 완료, 열린 PR (머지 전, #3218 종료)
**언어**: Rust, Markdown
**위험도**: 중간

---

## 요약

LiquidAI의 LFM3 기반 d1 체크포인트인 `d1-2B`와 `d1-Omni-2B`는 `lfm3_vl`, `lfm3_omni` 모델 타입을 공유하고 `D1Model`을 선언한다. 이 PR 이전에는 생성 로더가 이들을 올바르게 거부했지만, 이들을 받아 답할 경로가 없었다. 이 PR은 #2343의 typed decision API 뒤에 두 개의 `DecisionModel` 구현을 추가한다. 설정 검증, System One ChatML 프롬프트, 옵션 별칭, set 패킹과 set 어텐션 마스크, 버킷 캘리브레이션, 옵션 readout이 그 내용이다. #3208의 LFM3-VL 타워·프로젝터와 #3216의 LFM3-Omni 오디오 스택을 재사용하고, 생성 경로를 바꾸지 않은 채 `Lfm3Model`에 hidden-only 마스크 forward를 더한다. bf16 체크포인트 검증에서 실제 결함 두 건을 찾아 여기서 고쳤다. upstream의 set 마스크가 층을 넘으면 제공하지 않는 질문 간 격리를 단언한 테스트, 그리고 raw-HF 합성곱 커널을 relayout하지 않아 d1-Omni 오디오 경로를 중단시킨 LFM3-Audio 다운샘플러다. 실체크포인트에서 d1-2B와 d1-Omni 모두 테스트 이미지를 정확히 읽었고, d1-Omni는 음성 클립과 톤 클립을 큰 차이로 구분했으며, 환불 예제는 0.9863으로 true를 냈다.

---

## 1. 문제 정의

### 1.1 배경

d1은 텍스트·이미지·오디오 상태에 대해 이름 붙은 `choice`, `score`, `bool` 질문을 질문 그룹당 한 번의 forward로 답하고 답 슬롯에서 확률을 읽는다. 디코딩은 하지 않는다. `LiquidAI/d1-2B`는 LFM3-VL 백본과 이미지를, `LiquidAI/d1-Omni-2B`는 LFM3-Omni 백본과 이미지·오디오를 쓴다. 둘 다 `architectures: ["D1Model"]`을 선언하며 생성 로더로 실행되면 안 된다.

### 1.2 기존 문제

- **문제 1**: 두 체크포인트를 받는 decision 분기가 없어 `mlxcel decide`가 decision 체크포인트가 아니라고 보고했다.
- **문제 2**: d1 설정 키(`d1_attention`, `d1_set_size`, `d1_codes`, `d1_numbers`, `d1_vision_max_pixels`, `d1_box_edges`, `d1_prompt`)와 캘리브레이션 버킷을 파싱하는 코드가 없었다.
- **문제 3**: set 어텐션 마스크는 층 종류별 additive 마스크를 받는 hidden-only forward가 필요했고, 생성 forward로는 전달할 수 없었다.
- **문제 4**: 실체크포인트 검증에서 LFM3-Audio 로더의 공백이 드러났다. raw-HF 합성곱 커널을 OIHW에서 OHWI로 relayout하지 않아 d1-Omni 오디오 인코더가 첫 합성곱에서 중단됐다.

### 1.3 위험 평가

| 위험 | 영향 | 가능성 |
|------|------|--------|
| set 마스크를 잘못된 층 종류에 적용 | 높음 | 중간 |
| 옵션 별칭이 한 토큰에서 충돌 | 높음 | 중간 |
| 캘리브레이션 버킷 선택 오류 | 중간 | 중간 |
| raw-HF 오디오 커널이 잘못된 레이아웃 유지 | 높음 | 중간(발견) |
| d1 체크포인트가 생성 경로에 도달 | 중간 | 낮음 |

---

## 2. 기술 검토

### 2.1 보안

네트워크 인증 표면을 추가하지 않는다. 설정 검증은 문제 키와 값을 댄다. `causal` `d1_attention`은 로드에서 거부한다. 한 토큰에서 충돌하는 옵션 코드는 upstream fallback 풀로 대체하고, 토큰 공백은 범위 밖 읽기 대신 내부 오류가 된다. 오디오 코드는 코드북 임베딩 전에 범위를 검사한다. 공유 계층은 여전히 상태·미디어·질문 유형·criteria를 `predict` 전에 검증한다.

**점검 항목:**
- [x] 입력 검증 (설정 키, set 크기, 캘리브레이션 버킷, 토큰 공백)
- [x] 인증·인가 표면 추가 없음
- [x] 데이터 암호화 표면 변경 없음
- [x] 오류는 키·개수·범위를 말하고 상태·미디어 내용은 로그하지 않음

**발견 사항:** 새 표면에는 없음. 오디오 로더 공백은 위에 기록했다.

### 2.2 성능

그룹은 순차 실행하며, 이 이슈는 다중 행 prefill 배치를 요구하지 않는다. 미디어는 요청당 한 번 인코딩한다. 처리량 수치는 주장하지 않는다.

### 2.3 호환성과 의존성

- **호환성 파괴**: 없음. `DecisionKind` 두 개와 로더 진입점 두 개를 추가하며 생성 동작은 그대로다.
- **새 의존성**: 없음.
- **지원 환경**: spark-102의 CUDA에서 검증했다. Metal과 Apple Silicon은 검증하지 않았다. 오디오 relayout은 MLX 변환에서 멱등이다.

### 2.4 코드 품질

- **테스트 커버리지**: `d1_lfm3` 47개와 decision 230개가 통과하고, `lfm3_tests` 13개(3 ignored)가 통과한다. set 마스크 행렬을 직접 테스트하고, 1층 모델 테스트로 그룹 격리를 고정하며, 설정·프롬프트·별칭·패킹·캘리브레이션·readout에 각각 테스트가 있다.
- **복잡도**: 모듈을 관심사별로 나눴고, 미디어 인코딩은 LFM3-VL·LFM3-Omni 타입을 복사하지 않고 재사용한다.
- **기술 부채**: 프롬프트·캘리브레이션 관찰 1건이 후속 작업에 남았다.

---

## 3. 기술 결정

### 3.1 부모 미디어 인코더 재사용

d1-2B는 `Lfm3VlModel`, d1-Omni는 `Lfm3OmniModel`을 로드하고, 결정 모듈이 그 타워·프로젝터·오디오 인코더를 가져간다. 두 번째 복사본은 생성 경로와 갈라지는 첫 지점이 된다.

### 3.2 `Lfm3Model`의 hidden-only 마스크 forward

`forward_hidden_with_layer_masks`는 층 종류별 additive 마스크를 선택적으로 받는다. full-attention 층은 set 마스크를, sliding 층은 윈도우 인과를, 합성곱 층은 인과를 유지해 upstream `set_masks`와 맞춘다. 생성 forward는 건드리지 않는다.

### 3.3 격리 테스트는 1층 모델

set 마스크는 state가 모든 질문을 읽고 모든 질문이 state를 읽도록 허용한다. 따라서 두 층 이상에서는 state가 앞선 질문에서 뒤 질문으로 가는 채널이 되고, 이는 upstream 자체 동작이다. 모델 출력 격리 테스트는 그런 채널이 없는 1층 모델을 쓰고, 다중 그룹 경우의 마스크 행렬은 직접 단언한다.

### 3.4 raw-HF 오디오 커널을 로드에서 relayout

MLX 변환은 이미 `(O, kh, kw, I)`와 2차원 `lin_out`을 갖는다. raw HF 내보내기는 `(O, I, kh, kw)`와 1x1 `lin_out`을 갖는다. sanitizer가 모양으로 레이아웃을 판별해 필요할 때만 전치·재형성하므로 두 레이아웃이 모두 로드되고 규칙은 멱등이다.

---

## 4. 구현 세부

### 4.1 아키텍처 변경

```
이전: lfm3_vl / lfm3_omni + D1Model -> 생성에서 거부, decision 경로 없음

이후:  detection "lfm3_vl" | "lfm3_omni" + D1Model 표식
          -> decision/loader.rs: D1Lfm3Vl | D1Lfm3Omni
          -> decision/d1_lfm3/ (config, prompt, pack, readout, calibration, media)
               -> vision/lfm3_vl.rs (타워와 프로젝터)
               -> models/lfm3_omni.rs (오디오 인코더와 프로젝터)
               -> models/lfm3.rs (forward_hidden_with_layer_masks)
```

### 4.2 주요 코드 변경

**파일: `src/decision/d1_lfm3/pack.rs`**: `pack_set`이 질문을 `d1_set_size`로 묶고, `full_set_mask`가 `(q < s) | (k < s) | (g[q] == g[k])`를 만든다.

**파일: `src/decision/d1_lfm3/prompt.rs`**: ChatML 접두와 질문별 접미, 옵션 코드, 단일 토큰 별칭과 fallback 풀.

**파일: `src/decision/d1_lfm3/readout.rs`**: tied head의 옵션 logits를 f32로 계산하고, 최적 형태 점수, 캘리브레이션, softmax를 적용한다.

**파일: `src/decision/d1_lfm3/media.rs`**: 토크나이저, 이미지 픽셀 상한, 이미지·오디오 인코더.

**파일: `src/models/lfm3.rs`**: `Lfm3LayerMasks`와 `forward_hidden_with_layer_masks`.

**파일: `src/audio/lfm3_audio/mod.rs`**: `relayout_audio_convs`, 멱등 다운샘플러 relayout.

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 지점

### 5.1 set 마스크는 질문별 격리가 아니다

**개념:** 한 층에서는 마스크가 앞선 질문을 뒤 질문에서 막는다. 다층 스택에서는 state가 설계상 질문 사이 정보를 나르므로, 모델 출력 격리 단언은 1층에서만 성립한다.

**적용:** 통합 테스트는 full-attention 1층을 쓰고, 다중 그룹 모양의 마스크 행렬은 직접 테스트한다.

### 5.2 레이아웃 판별은 모양 기반이어야 한다

**개념:** 같은 체크포인트 패밀리가 raw HF와 MLX 변환이라는 두 레이아웃으로 배포된다. 키 접두에 묶인 변환은 이름이 바뀐 정규 레이아웃을 놓치고, 모양 기반 변환은 둘 다 잡으며 멱등이다.

**적용:** 오디오 다운샘플러 relayout은 키 접두가 아니라 가중치 모양을 본다.

---

## 6. 추가 학습

### 주요 용어

| 용어 | 설명 | 이 PR에서의 의미 |
|------|------|------------------|
| set 어텐션 | 패킹된 질문 그룹 위의 full-attention 마스크 | d1의 한 번 readout |
| 답 슬롯 | 접미의 마지막 토큰 | 확률을 읽는 위치 |
| 옵션 별칭 | 옵션 코드별 단일 토큰 | readout 주소 |
| 캘리브레이션 버킷 | 질문 모양별 온도 | softmax 스케일 |

### 관련 PR·이슈

- 이슈 #2343 / PR #3247: typed decision API.
- 이슈 #3282: LFM2-VL 위의 d1-3B, 구현 선례.
- 이슈 #3208 / PR #3605: d1-2B의 LFM3-VL 백본.
- 이슈 #3216 / PR #3621: d1-Omni-2B의 LFM3-Omni 백본.
- Blaizzy/mlx-vlm PR #2611 (`29e033ae`): upstream 참조 구현.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 27 |
| 추가 줄 | +3314 |
| 삭제 줄 | -10 |
| 추가 테스트 | `d1_lfm3` 47개와 set 마스크 테스트 |

### 범주별 변경

| 범주 | 개수 | 요약 |
|------|------|------|
| 결정 런타임 | 12 | config, prompt, pack, readout, calibration, media, 테스트 |
| 모델 forward | 3 | 마스크 hidden forward와 테스트 |
| 로딩과 등록 | 6 | decision 로더 분기, LFM3-VL·LFM3-Omni 결정 진입점 |
| 오디오 로더 수정 | 1 | 멱등 다운샘플러 relayout |
| 문서와 NOTICE | 3 | decisions, supported models, 출처 표기 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `6520e23b4` | feat | feat(decision): add LFM3 d1 decision models |
| `c42961de3` | fix | fix(models): relayout raw-HF LFM3 audio downsampler convs |

---

## 8. 후속 작업

### 필수

- [ ] Apple Silicon에서 mlx-vlm 대비 수치 parity 픽스처를 생성한다. README 티켓 예제를 `set_size` 16과 1로, COCO 두 고양이 그림, d1-Omni 오디오 클립 하나를 확률 1e-4 이내로 비교한다.
- [ ] `POST /v1/decisions`를 HTTP로 종단 검증한다.
- [ ] Apple Silicon에서 Metal을 검증한다.

### 모니터링

- d1-Omni의 직접 bool 질문은 두 테스트 클립 모두 0.5 근처인데 3지 선택은 분리한다. 실제 사용자가 단순 예/아니오 질문에 캘리브레이션 버킷이나 프롬프트 힌트를 필요로 하는지 지켜본다.

### 향후 개선

- 다중 선택, typed read, 추정, box, 비디오, 음성 질문은 범위 밖이며 거부한다.

---

## 부록: 검증

```bash
cargo test --profile test-fast --features cuda --lib decision -- --test-threads=1   # 230 통과
cargo test --profile test-fast --features cuda --lib d1_lfm3 -- --test-threads=1    # 47 통과
cargo test --profile test-fast --features cuda --lib lfm3_tests -- --test-threads=1 # 13 통과, 3 ignored
cargo clippy --profile test-fast --lib --tests -- -D warnings
cargo fmt --all -- --check
```

bf16 체크포인트를 CUDA와 `gpu-lock`에서 확인한 결과:

- d1-2B bool: 환불 예제가 0.9863으로 true를 냈다.
- d1-2B 이미지 선택: `square` 0.9979 대 `circle` 0.0021.
- d1-Omni 이미지 선택: `square` 0.9858.
- d1-Omni 오디오 선택(`speech.flac`): `speech` 0.7505, `music` 0.1436, `silence` 0.1059.
- d1-Omni 오디오 선택(`tone.flac`): `silence` 0.7163, `speech` 0.1759, `music` 0.1078.
- d1-2B 오디오는 공유 게이트가 거부하고, `generate -m models/d1-2b`는 d1 거부 메시지로 실패한다.
