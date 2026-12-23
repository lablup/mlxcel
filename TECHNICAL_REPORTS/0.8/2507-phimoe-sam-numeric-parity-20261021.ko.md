# 기술 보고서: PR #2507 - PhiMoE norm 엡실론 키와 SAM antialiased bicubic a

**작성일**: 2026-10-21
**상태**: 완료
**언어**: Rust
**위험도**: 낮음

---

## 요약

#2465를 종결한다. 기존 모델 PR들이 남긴 두 개의 수치 패리티 갭을 닫는다. PhiMoE가 이제 체크포인트의 `rms_norm_eps` 표기를 반영하고(Phi-3.5-MoE 체크포인트는 norm 엡실론을 `rms_norm_eps: 1e-5`로 표기하지만 `ModelArgs`는 `layer_norm_eps`만 읽어 체크포인트 값이 무시되고 잘못된 엡실론으로 실행되었다), SAM 비전 인코더의 antialiased bicubic 리사이즈가 Keys의 `-0.75` 대신 ATen의 `a = -0.5`를 사용한다. 두 수정 모두 실제 파싱·전처리 경로에 반영되었고 커밋된 torch 생성 픽스처로 테스트를 고정했다.

---

## 1. 문제 정의

### 1.1 배경

0.4.0 릴리스 스윕에서 발견된(PR #2457) 문제와 당시 bit-identical 확인 시 잔여로 남긴(PR #2459) 두 개의 수치 패리티 갭을 하나의 PR과 한 번의 검증 패스로 해결한다.

### 1.2 기존 문제점

- **PhiMoE 엡실론**: `phimoe::ModelArgs`는 `layer_norm_eps`(기본 1e-6)를 선언했지만 Phi-3.5-MoE 체크포인트는 `rms_norm_eps: 1e-5`로 표기한다. 체크포인트 값이 조용히 무시되었고(serde는 알 수 없는 필드를 버린다), 모든 LayerNorm 블록이 1e-5 대신 1e-6으로 실행되었다.
- **SAM 리사이즈 계수**: `resample_matrix.rs`의 antialiased bicubic 리사이즈가 `a = -0.75`(Keys, OpenCV 호환)를 썼지만 ATen의 antialiased 커널과 mlx-vlm은 `a = -0.5`를 쓴다. SAM 그리드 리샘플이 참조 전처리와 달라졌다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| PhiMoE norm이 참조 체크포인트와 다른 엡실론 | Low (1e-5 vs 1e-6 norm 스케일) | High (모든 Phi-3.5-MoE 체크포인트) |
| SAM 전처리가 mlx-vlm/torch와 불일치 | Low (수치 패리티) | High (모든 SAM 이미지) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

보안상 문제가 없다. serde alias는 기존 f32 필드의 두 번째 표기를 허용할 뿐이며, 적대적 JSON 입력에도 패닉이 발생하지 않는다(NaN/Infinity 리터럴은 serde 파싱 에러를 반환하고, 범위 밖 숫자는 패닉 없이 처리되며, 한 설정에 양쪽 표기가 모두 있으면 serde duplicate-field 에러를 반환한다). 공유·가변 상태도 없다(모든 변경 줄에서 static/once_cell/OnceLock/Mutex/RwLock이 발견되지 않았다). 커밋된 `generate_reference.py`는 문서 전용이라 테스트가 실행하지 않으며, 픽스처 JSON은 `include_str!`로 `#[cfg(test)]` 테스트 전용으로 제한된다.

### 2.2 성능 관점

핫 경로에는 변화가 없다. `interp_matrix`는 토큰당이 아니라 모델 로드 시 행렬을 생성할 때만 실행되며, 계수 변경은 비교 두 개뿐이다. PhiMoE의 엡실론은 LayerNorm 생성 시 한 번 읽는다(phimoe.rs:514/524/614). 픽스처는 테스트 전용으로만 포함되므로 프로덕션 바이너리에 영향이 없다.

### 2.3 호환성/의존성 관점

- **호환성 깨짐**: 없다. 필드 이름(`layer_norm_eps`)을 유지하므로 세 곳의 `LayerNorm::new` 호출 지점이 그대로 유지되고, 기존 표기도 계속 파싱되며, 두 키 모두 없으면 1e-6을 사용한다.
- **새 의존성**: 없다.

### 2.4 코드 품질 관점

- 테스트 결과는 phimoe 15개 통과(체크포인트 표기 픽스처, 기존 표기 수용, 키 부재 시 기본값 테스트 추가), resample_matrix 9개 통과(torch AA 행렬 패리티에 16→24 업샘플 포함, torch 직접 2-D AA 대비 SAM 그리드 패리티, 비 antialiased bit-identical 고정, rows-sum-to-one 테스트 추가), deepseekocr 22개 통과다. resample 필터는 수정 전 코드에서 9개 중 3개가 실패했다.
- 수정 전 main 재현 결과, 체크포인트 표기 config 테스트는 main에서 실패하며(알 수 없는 키가 무시되어 1e-6 사용), `-0.75` 계수는 커밋된 픽스처 대비 1.1e-02(다운샘플)에서 3.6e-02(업샘플)만큼 벗어난다.

---

## 3. 기술적 선택과 그 이유

### 3.1 체크포인트 표기의 serde alias

**컨텍스트:** `ModelArgs`는 원격 파생 경로(`impl_rope_lifting_deserialize!`) 뒤에 있다. 이 매크로는 rope 키를 JSON Value에서 들어올린 뒤 serde로 위임한다.

**선택:** 기존 필드에 `#[serde(default = "default_layer_norm_eps", alias = "rms_norm_eps")]`를 적용했다. alias는 원격 파생 위임을 통과하고(serde derive는 필드 속성을 처리한다), 필드 이름이 유지되어 호출 지점이 변하지 않으며, 기본값은 어느 키도 없을 때만 적용된다. 한 설정에 양쪽 표기가 있는 것은 serde Err인데, 어떤 체크포인트도 만들지 않는 형태라 수용한다.

### 3.2 다운샘플일 때만이 아니라 antialiased면 항상 a = -0.5

**컨텍스트:** 이슈는 `-0.5`를 `scale > 1`(스트레치 서포트 경로)에 게이트할 것을 제안했다.

**선택:** 근거를 확인한 뒤 방향을 조정했다. torch 2.14.1은 antialiased 커널에서 업샘플과 다운샘플 모두 `a = -0.5`를 쓴다. 커밋된 픽스처 기준 16→24 업샘플에서 `a=-0.5`는 torch와 6.1e-07 이내인 반면 `-0.75`는 3.6e-02 벗어나며, 16→5 다운샘플에서는 1.0e-07 대 1.1e-02 차이를 보인다. 이슈의 Implementation Notes도 업샘플 계수를 확인해 일치시키도록 지시했다. antialias로 업샘플하는 프로덕션 호출자는 없으므로(SAM은 1024→64 다운샘플) AA-다운샘플 경로 외에 기존 동작 변화는 없다. 서포트는 PIL/ATen과 동일하게 다운샘플일 때만 확장한다(`filterscale = max(scale, 1.0)`).

### 3.3 비 antialiased 경로 불변

public `cubic()`는 여전히 `cubic_convolution(x, -0.75)`로 위임한다. kimi_vl의 MoonViT 에지 복제 그리드는 byte-identical을 유지하며, 기존 `moonvit_bicubic_matrix_is_bit_identical`과 신규 `nonantialiased_cubic_matrix_is_unchanged`(16→5, 16→8 bit 단위 및 같은 크기 항등)로 고정했다.

---

## 4. 구현 상세

**파일: `src/models/phimoe.rs`**: `layer_norm_eps`에 `alias = "rms_norm_eps"`를 추가하고, 모듈 문서에 체크포인트 표기(mlx-lm `phimoe.py`가 읽는 키)를 기록했다.

**파일: `src/vision/encoders/resample_matrix.rs`**: `interp_matrix`가 `kernel == Cubic && antialias`일 때 `a = -0.5`, 그 외에는 `-0.75`를 선택하도록 수정하고 모듈 문서를 갱신했다.

**테스트**: `src/models/phimoe_tests.rs`(신규 테스트 2개 및 체크포인트 표기 픽스처), `src/vision/encoders/resample_matrix_tests.rs`(`include_str!` 픽스처를 사용하는 신규 테스트 3개)를 추가했다.

**픽스처**: `tests/fixtures/deepseekocr_sam/{reference.json, generate_reference.py}`에 16→5/8/24 AA cubic 행렬과 (5,5), (5,7), (24,24) SAM 그리드 리샘플 참조값을 추가했다. 교차 검증에서 mlx-vlm 대 torch 최대 절대 차이는 9.76e-07, separable 대 직접 2-D 차이는 2.38e-07이다. torch 2.14.1+cpu와 mlx-vlm 0.7.8(커밋 73d366ecf9...)로 생성했다.

---

## 5. 검증

| 검사 | 결과 |
|---|---|
| cargo test phimoe (--test-threads=1) | 15 통과 / 0 실패 |
| cargo test resample_matrix (--test-threads=1) | 9 통과 / 0 실패 (수정 전 3/9 실패) |
| cargo test deepseekocr (--test-threads=1) | 22 통과 / 0 실패 |
| cargo fmt --all -- --check | 통과 |
| 대상 범위 clippy (lib+tests, -D warnings) | 경고 없음 |
| 풀 게이트 (161 바이너리, HEAD 6ec45810) | build 0, clippy 0, doc 0, contract 0; 바이너리 통과 (mllama_parity 7/1 = 알려진 #2467 flake, 재실행 통과) |
| mlx-lm 오라클 vs 수정 mlxcel (phi-3.5-moe-4bit) | 둘 다 "Paris."로 시작하며 토큰 3에서 갈라짐 (오라클 CPU mlx 0.32.4 대 mlxcel CUDA 간 크로스 디바이스 수치 경로 차이로, #932 계약대로 기록하며 token-exact 주장이 아님) |
| 대조 (결정적) | rms_norm_eps를 지운 설정으로 실행한 수정 mlxcel이 동일 16토큰 스트림을 생성하며, 엡실론이 이 프롬프트의 생성을 바꾸지 않으므로 수정은 유닛 테스트로 증명함 |
| 보안 검토 | 이상 없음, 모든 심각도 0건 |

업스트림 전제 검증 결과, mlx-community/Phi-3.5-MoE-instruct-4bit config.json은 실제로 `rms_norm_eps: 1e-05`로 표기한다.

---

## 6. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 6 |
| 추가 | +3526 (픽스처 ~3.4k) |
| 삭제 | -16 |

### 관련 커밋

| 해시 | 타입 | 메시지 |
|------|------|--------|
| `6ec45810` | fix | fix(models): PhiMoE norm epsilon key and SAM antialiased bicubic a |

---

## 7. 후속 조치

### 모니터링 필요

- 이 PR의 릴리스 모니터링 항목이 없다.
- 로컬 gitignored 체크포인트 복사본 `models/mlx/phi-3.5-moe-4bit/config.json`에는 업스트림과 달리 `rms_norm_eps`가 빠져 있어 로컬 모델 실행 시 alias 경로를 거치지 않지만, 커밋된 테스트 커버리지는 해당 경로를 거친다.

### 향후 개선 사항

- 이 PR에서 보류된 항목이 없다.

---

## 부록

### A. 리뷰 판정

pr-reviewer는 6개 검토 항목 전부 PASS(지적 0건, 선행 머지로 인한 줄 이동 인용만 존재)로 판정했다. pr-security-checker는 CRITICAL/HIGH/MEDIUM/LOW 전부 0건으로 이상 없음 판정을 내렸다(serde alias는 적대적 JSON에도 패닉이 발생하지 않고, 공유 상태가 없으며, 재정규화 합이 양수임을 테스트로 검증했고, 픽스처는 테스트 전용으로 제한된다). pr-finalizer는 갭 없이 완료했으며, PR 본문의 모든 주장을 독립 재현했다(커밋된 픽스처 대비 순수 Python f32 프로브, 업스트림 config 조회, 대상 범위 clippy exit 0).
