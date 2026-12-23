# 기술 보고서: PR #3844 - Qwen4-35B-A3B 4비트 품질 손실을 믹서 가중치로 귀속

**작성일**: 2026-12-09
**상태**: 작성 시점에 draft로 열려 있음 (#3795 종료 예정)
**언어**: Rust, Python, Markdown
**위험도**: 낮음 (로드 시 로그 한 줄 추가; 가중치, 커널, 수치 경로 변경 없음)

## 요약

Qwen4-35B-A3B의 공개 4비트 빌드는 bf16 모델 대비 품질 손실이 크지만(perplexity 16.437 대 9.721), 이 PR 이전에는 어느 구성요소가 원인인지 말할 방법이 저장소에 없었다. 이 PR은 구성요소별 양자화 스크립트를 추가하고 bf16 기준 ablation을 수행해, 하이퍼커넥션 믹서(G5 그룹)가 손실 대부분을 차지함을 확인한다. 믹서는 4비트에서 0.2 GB에 불과하며, 이것만 8비트/그룹 64로 되돌려도 보정 arm의 결정 위치 불일치 17건 중 16건이 사라진다. 로더는 그 정도로 거칠게 양자화된 믹서를 만나면 한 번 경고를 남기고, 양자화 스크립트의 기본 레시피는 G5를 4비트/그룹 32로 유지하며, `docs/supported-models.md`에 수치와 권장 사항(메모리가 허용하면 FP8, 아니면 `-oQ4e-mtp`)을 기록한다.

## 1. 문제 정의

`mlx-community/Qwen4-35B-A3B-4bit`와 `-4bit-text`는 문장은 자연스럽게 생성하지만 bf16 모델과 결정 위치 439곳 중 17곳에서 다르고 perplexity는 +69%다. #3768에서 추가된 FP8 빌드는 4비트 빌드와만 비교되었고(467곳 중 35곳 불일치) 문서에는 bf16 기준 trace가 아직 실행되지 않았다고 적혀 있었다. 이 비교로는 어느 쪽이 틀렸는지 알 수 없으므로, 4비트 손실은 원인이 귀속되지 않은 숫자였다.

이 규모의 모델 양자화는 대부분의 텐서에 하나의 `(bits, group_size)` 쌍을 쓰고 일부만 예외로 둔다. 어떤 텐서가 예외가 되느냐가 품질을 좌우하는데, 이 모델에는 구조가 서로 다른 구성요소 그룹이 여덟 개 있다(라우팅 전문가, n-gram 테이블, GatedDeltaNet 프로젝션, 임베딩과 헤드, 하이퍼커넥션 믹서, QSA 어텐션, 공유 전문가, PLE 프로젝션). 한 그룹씩 바꿔 볼 도구가 없었기 때문에 서드파티 레시피를 믿거나 추측하는 수밖에 없었다.

## 2. 기술적 선택과 그 이유

### 2.1 저장소 스크립트로 bf16 원본에서 arm을 생성

`scripts/quantize_qwen4_moe.py`는 bf16 Hugging Face 레이아웃 export를 소스 shard 단위로 읽어 affine 양자화 체크포인트를 쓴다. G1부터 G8까지 각각 `[bits, group_size]` 쌍 또는 `"dense"`를 받는다. 정확성에 중요한 두 가지가 있다.

- 전역 `quantization` 블록은 G1의 쌍을 담는다. 로더가 분리된 라우팅 전문가를 기본값으로 해석하기 때문이다. 나머지 양자화 모듈은 Hugging Face 모듈 경로를 키로 하는 override를 받는다.
- 복사한 config의 `text_config.quantization` 블록은 제거한다. 로더가 최상위 블록보다 이 블록을 우선하므로 남겨 두면 레시피가 조용히 무시된다.

비 Hugging Face 레이아웃, 입력 폭을 나누지 못하는 group size, 알 수 없는 그룹 이름, 이미 존재하는 출력 디렉터리는 거부한다. `mlx_lm.convert`로 양자화하는 대안은 레시피 옵션이 하나뿐이라 구성요소를 분리할 수 없어 목적에 맞지 않는다.

### 2.2 결정 위치 불일치로 측정하고 먼저 보정

프로토콜은 저장소의 teacher-forced logit trace(`examples/logit_trace`, `scripts/compare_logit_traces.py --decided 2`)이며, 고정된 리비전의 `docs/architecture.md`에서 256 폭 forward로 1024개 위치를 본다. 표를 신뢰할 수 있게 하는 통제가 세 가지 있다.

- 하네스 통제: 같은 고정 바이너리로 `-4bit-text`를 다시 trace했을 때 저장된 trace와 1024곳 중 차이 0건.
- 보정: 모든 그룹을 4/64로 둔 스크립트 arm은 결정 불일치 439곳 중 17건, perplexity 16.244로, 공개 빌드의 17건과 16.437에 대응한다. 허용 범위(17 ± 4, perplexity 10% 이내)에 들어오므로 스크립트의 4/64 arm이 공개 빌드의 대용으로 타당하고, 단일 그룹 복원 결과를 이와 비교할 수 있다.
- 기준 스케일: `-oQ4e-mtp`의 n-gram `weight_scale`은 1.0이므로 그 행은 레시피만 비교한다.

### 2.3 한 그룹씩 복원하고 역방향 arm도 실행

각 그룹을 8/64로 두고 나머지는 4/64로 유지했다. 보정 대비 회복된 결정 불일치는 G5 16, G6 5, G4 3, G2와 G3 각 2, G1과 G8 0, G7 -1이다. G5를 8/64로 두면 439곳 중 1건, perplexity 10.391(+6.9%)이다. G1 역방향 arm(전문가만 4/64, 나머지 dense)은 0/439, +1.8%로, 가중치 106 GB 중 64 GB를 차지하는 부분이 손실의 원인이 아님을 보여 준다. G5 단독으로 단일 그룹 50% 기준을 넘으므로 조합 arm은 실행하지 않았다.

### 2.4 기본 레시피는 8/64가 아니라 G5 4/32

G5를 4/32로 두면 439곳 중 2건, +8.5%로 8/64와 결정 위치 한 곳 차이이며 0.15 GB 더 작다. 그래서 스크립트 기본 레시피는 G5에 4/32, 나머지에 4/64를 쓰고, `--recipe` 없이 만든 빌드가 해당 행을 그대로 재현한다. 결정 위치 439곳에서 한 곳 차이는 노이즈 범위이므로, 이는 4/32가 8/64와 같다는 주장이 아니라 측정으로 구분되지 않는 차이보다 크기를 택한 결정이다.

### 2.5 가중치를 다시 쓰지 않고 로드 시 경고

`src/models/qwen4_exp_quant_advice.rs`에 순수 함수 `coarse_hyper_connection_warning(model_type, quantization, weight_keys)`가 있고, `load_qwen4_exp_vlm`이 분리 inject 상속 이후 프로세스당 한 번만 로그하는 래퍼를 호출한다. 설계 요점은 다음과 같다.

- sanitize된 텍스트 가중치에 `.scales` 키가 있으면 해당 믹서가 양자화된 것으로 본다. 믹서 scale이 없는 dense와 FP8 체크포인트는 경고하지 않는다.
- 쌍은 `QuantizationTable::for_module`이 해석한 값이며, mlx-lm 레이아웃에서 분리된 `block_inject_weight`가 mix-down에서 상속한 쌍도 포함한다. mix-down이 8비트면 경고가 없고 4/64면 둘 다 경고한다.
- "거칠다"의 기준은 4비트에서 group size 64 이상이거나 4비트 미만이다. 4비트 미만은 3/32가 측정된 4/64보다 거칠기 때문에 리뷰에서 추가되었다.
- 모델 타입을 `qwen4_moe`와 `qwen4_moe_text`로 제한하므로 `qwen4_exp` 체크포인트는 영향이 없다.

로드 시 믹서를 재양자화하는 방안은 기각했다. 사용자가 요청한 수치를 바꾸고, 문제를 파일 속에 숨기며, 4비트 파일이 이미 버린 정밀도를 복구할 수 없기 때문이다.

### 2.6 권장 사항은 문서로

`docs/supported-models.md`는 오래된 "bf16 reference trace is not yet run" 문장을 bf16 대비 FP8 결과(0/439, perplexity 9.669)로 바꾸고, ablation 표와 권장 사항을 추가한다. 57 GB가 맞으면 FP8, 아니면 4비트 빌드 중 bf16에 가장 가까웠던 `-oQ4e-mtp`(2/439, +0.44%), 29.5 GB가 중요하면 스크립트 빌드를 쓰도록 안내하고, 품질에 민감한 용도에는 `-4bit`와 `-4bit-text`를 피하라고 적는다.

## 3. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 7 |
| 추가 줄 | 921 |
| 삭제 줄 | 2 |
| 커밋 | 6 |

| 파일 | 역할 |
|---|---|
| `scripts/quantize_qwen4_moe.py` (신규) | bf16 export용 그룹별 affine 양자화 스크립트 |
| `scripts/quantize_qwen4_moe_test.py` (신규) | 실제 키 이름을 쓰는 합성 체크포인트 테스트 9개, 스크립트보다 먼저 작성 |
| `src/models/qwen4_exp_quant_advice.rs` (신규) | 순수 판정 함수와 프로세스당 1회 로거 |
| `src/models/qwen4_exp.rs` | 모듈 등록 |
| `src/loading/vlm_qwen4_exp.rs` | 분리 inject 상속 이후 advice 호출 |
| `src/models/qwen4_exp_load_tests.rs` | `coarse_hyper_connection_quantization_warns_at_load`와 관련 케이스 |
| `docs/supported-models.md` | bf16 기준 수치, ablation 표, 권장 사항 |

## 4. 검증

| 확인 | 결과 |
|---|---|
| `python3 scripts/quantize_qwen4_moe_test.py` | 9개 통과 |
| `qwen4_exp::load_tests` | 8개 통과. 새 테스트는 `-4bit-text`와 3/32 config에서 경고하고, 기본 레시피, 8/64, FP8, `qwen4_exp`에서는 조용하며, main에서는 컴파일되지 않는다 |
| clippy(`-D warnings`), `cargo fmt --check`, `verify-used-by`, `verify-env-var-docs`, `verify-kernel-dtype-keys`, `verify-versions` | 통과 |
| 실제 체크포인트 | 모든 ablation arm을 스크립트로 만들어 trace함. 기본 레시피 arm이 G5 4/32 행을 재현함. 릴리스 빌드가 `-4bit-text`에서 경고를 남기고(4/64 믹서 가중치 242개) Paris로 답함. 기본 레시피 arm과 `-oQ4e-mtp`는 경고 없이 Paris로 답함 |

## 5. 한계와 남은 항목

- 모든 수치는 텍스트 하나(`docs/architecture.md`), 1024 위치 창 하나, 호스트 하나에서 나왔다. 결정 위치 439곳에서 한두 곳 차이는 노이즈이므로 G5 4/32 대 8/64, G1 대 G8은 구분되지 않는다.
- 단일 그룹 복원과 G1 역방향 arm만 실행했다. 그룹 간 상호작용은 검증하지 않았으며, G5 단독으로 기준을 넘었기 때문에 허용되었다.
- G2 역방향 arm(전문가 dense, 테이블 4/64)은 피크 약 95 GB가 필요하고 다른 작업이 메모리를 함께 쓰고 있어 실행하지 못했다. 따라서 n-gram 테이블 단독 비용은 측정되지 않았고, 문서에도 미실행으로 기록했다.
- G5를 복원한 뒤에도 남는 perplexity 차이(10.39 대 9.72)는 다른 그룹도 조금씩 기여함을 뜻한다. 순위는 각 그룹이 회복할 수 있는 정도를 보여 줄 뿐 G5가 유일한 원인이라는 뜻은 아니다.
- Python 테스트는 `mlx`가 있는 `python3`로 수동 실행하며 CI 작업이 없으므로, 양자화 스크립트가 CI 실패 없이 퇴행할 수 있다.
- 경고는 텍스트 전용 빌드도 처리하는 Qwen4-Exp VLM 로더 경로에만 있다. 이후 `qwen4_moe`용 로더가 하나 더 생기면 같은 호출이 필요하다.
