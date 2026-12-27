# PR #4564 — 독립 FP4 연산 및 실행 경로 증거

2026-12-27 · Python, Rust 및 CUDA C++ · 초안 PR · 런타임 위험 낮음 · #4538

## 요약

이 PR은 FP4 정확성 주장을 반증 가능한 형태로 만든다. 프로덕션 디코더를 호출하지 않는 연산 오라클을 추가하고, CUDA 테스트가 실제로 만든 패킹 결과를 백엔드 경계에서 읽으며, 로드 시점의 선택 대신 작업을 성공적으로 등록한 커널을 기록한다. 진단 기능은 명시적으로 켜야 하며 기본 추론 수치에는 영향을 주지 않는다.

## 문제 정의

강제 W4A4 실행과 자동 실행이 같더라도 두 실행이 같은 폴백을 탔거나 같은 연산 오류를 공유했을 수 있다. 기존 fused MoE 기준 구현은 프로덕션 코드로 가중치를 역양자화하고 호스트에서 더 넓은 타입으로 누적했다. 따라서 디코더 오류나 누적 정밀도 계약 불일치가 구현과 기준 구현의 일치로 가려질 수 있었다. 로짓 비교 도구도 NaN과 무한대를 명시적으로 거부하지 않았다.

이 상태에서는 하드웨어 검증이 잘못 통과하거나, 품질 변화를 W4A4 때문이라고 잘못 해석하거나, 후보 결과를 본 뒤 허용 오차를 넓힐 위험이 있었다. 로드 로그는 요청 의도만 보여 주며 dense, routed, static gated MLP 커널의 실제 실행을 증명하지 못했다.

## 기술적 선택과 그 이유

- `scripts/fp4_reference.py`는 Python 표준 라이브러리만 사용한다. E2M1, E4M3, E8M0를 직접 인코딩·디코딩하고 NVFP4 block-16 및 tensor scale, MXFP4 block-32 scale을 적용한다. 각 누적 단계는 FP32로 반올림하고 마지막에 선언된 출력 dtype으로 변환한다.
- Rust fused MoE 테스트는 실제 MLX 양자화기가 만든 가중치와 scale 바이트를 읽어 독립적으로 디코딩한다. 프로덕션 역양자화 함수를 공유하지 않으므로 저장 형식과 커널 연산 사이의 인계 지점을 직접 검사한다.
- `MLXCEL_FP4_TRACE=1`은 디스패치 지점이 작업을 수락하거나 등록한 뒤에만 JSON을 출력한다. `requested_mode`와 `effective_mode`를 구분하고 format, operation, shape, device, kernel, fallback reason을 함께 기록한다.
- trace는 format/kernel 조합별 첫 기록만 남긴다. 기능을 끄면 hot path에는 캐시된 boolean 검사 한 번만 추가되며 메모리 할당, atomic 연산, 장치 조회, 동기화가 없다.
- 검사 민감도도 계약에 포함했다. scale block 교환과 강제 폴백은 반드시 실패해야 한다. 연산 허용 오차는 후보 평가 전에 `gamma(K) * sum(abs(a_i * w_i))`와 출력 dtype 1 ULP의 합으로 고정한다.

## 구현 및 변경 요약

| 영역 | 변경 내용 |
|------|-----------|
| 독립 오라클 | 0, 부호, round-to-even tie, clipping, scale 극값, K tail, expert 순서 변경을 포함하는 정확한 NVFP4/MXFP4 벡터 추가 |
| 백엔드 기준 구현 | strict fused MoE 오라클의 프로덕션 가중치 역양자화를 실제 패킹 바이트의 수동 디코딩과 FP32 누적으로 교체 |
| 실행 경로 증거 | 성공한 dense, gather/routed, fused routed, static gated MLP CUDA 디스패치에 제한된 stderr JSON 추가 |
| 품질 비교 | 불일치율이나 perplexity를 계산하기 전에 NLL 및 상위 로짓의 비유한 값을 거부 |
| 문서 | context 512, teacher-forced token 256, top-8, width 1/4/32, decided-position margin 2.0의 고정 비교 절차 추가 |

한 커밋(`1be353403`)에서 11개 파일을 변경해 1,083줄을 추가하고 24줄을 삭제했다. 새 패키지 의존성, 서비스 엔드포인트, 체크포인트 변환은 없다. CUDA에 opt-in 진단 기능만 추가하며 Metal과 ROCm 동작은 바뀌지 않는다.

## 검증과 학습 포인트

Python 테스트 19건이 통과했다. NVFP4와 MXFP4의 scale-swap 명령은 의도대로 실패했다. 독립 C++ probe는 `-Wall -Wextra -Werror`로 빌드됐고 stdout을 출력하지 않았으며 W4A4 기록과 강제 W4A16 폴백 기록을 모두 검증했다.

NVIDIA GB10(`sm_121`)에서 GPU lock을 사용한 fused MoE 오라클 테스트가 통과했고, 커밋된 validator가 다음 실제 실행 경로를 승인했다.

```json
{"format":"nvfp4","op":"routed_moe","requested_mode":"w4a4","effective_mode":"w4a4","device":"sm_121","kernel":"fused_moe_sm12x","fallback_reason":null}
```

핵심 교훈은 세 종류의 증거가 서로 다른 질문에 답한다는 점이다. 로드 정책은 요청한 경로를, 디스패치 이후 기록은 실제 실행 경로를, 독립 연산 오라클은 패킹 값을 올바르게 해석했는지를 보여 준다. Negative control은 각 검사가 보호한다고 주장하는 오류를 실제로 감지할 수 있음을 입증한다.

## 후속 작업과 한계

실제 체크포인트의 paired trace, SM10x dense/static 실행, Metal, ROCm은 이 PR에서 실행하지 않았다. 커밋된 절차는 후속 측정에서 비유한 값 개수, decided-position 불일치, 기준 선택 토큰의 로짓 오차 percentile, perplexity 변화를 각각 보고하도록 규정한다. 이 PR은 검증 기반을 제공하며 모델 품질이나 처리량 향상을 주장하지 않는다.

전역 선택 의미는 [PR #4559](4559-fp4-activation-policy-20261227.ko.md)에 정리되어 있다. 소비 경로 목록과 rollout 경계는 [`docs/fp4-execution.md`](../../docs/fp4-execution.md)에 있다. 나머지 검증 범위는 epic #4534에서 계속 추적한다.
