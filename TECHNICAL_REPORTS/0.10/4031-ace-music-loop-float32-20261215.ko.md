# PR #4031 - CUDA에서 ACE-Music 반복 진입 시 float32 hidden state 유지

**작성일**: 2026-12-15
**상태**: 완료 (#4007을 닫음; B200과 ROCm은 실행하지 않음)
**언어**: Rust
**위험도**: Low (ACE-Music만 쓰는 모듈 하나; bf16 hidden state에는 변화 없음)

## 요약

ACE-Music 언어 모델의 반복 경계는 float32 hidden state를 bf16 가중치와 곱했습니다. CUDA dtype overlay는 이 곱을 bf16으로 처리하므로, float32로 실행하는 모델은 첫 반복 진입에서 정밀도를 잃었고 CUDA에서 일치 테스트 두 건이 실패했습니다(#4007). 이제 경계는 bf16 피연산자를 float32 hidden state와 만나기 전에 넓힙니다. 공개된 8비트 체크포인트는 bf16 hidden state로 실행되므로 새 cast를 하나도 거치지 않습니다.

## 1. 문제

upstream MLX는 bf16과 float32를 float32로 승격합니다. CUDA overlay(`src/lib/mlxcelverse/overlays/cuda/mlx/dtype.cpp`)는 bf16을 줍니다. `src/models/loop_boundary.rs`의 `BoundaryPass::apply`는 세 곱셈에서 승격에 의존했습니다: hidden state와 projection, 투영된 벡터와 scale, 반복되는 state와 decay. 그래서 CUDA에서는 첫 반복 진입부터 모든 방문의 state가 bf16이었고, float32 디코드 테스트의 최대 오차는 허용치 0.00002에 대해 0.15625였습니다. Metal에서는 테스트가 통과하므로 #3952에서는 드러나지 않았습니다.

## 2. 수정

- write 벡터를 계산하기 전에 `projection`과 `scale`을 float32로 바꾸고, 이후 진입에서 hidden state와 곱하기 전에 `decay`를 바꿉니다. 곱이 이미 반올림된 뒤이므로 결과를 되돌리는 것은 늦습니다.
- 초기 테이블과 `decay`의 곱은 기준 구현처럼 bf16으로 두고, 직교화도 그대로 retained state의 dtype을 반환합니다. write 벡터를 더하기 전에 retained 부분만 넓힙니다.
- hidden state가 float32가 아니면 아무것도 cast하지 않습니다.

| 선택지 | 결과 |
|---|---|
| 경계 가중치를 float32로 보관 | 채택 안 함: 기준 구현이 bf16으로 하는 초기 테이블 계산이 바뀌고, projection이 메모리에 하나 더 남음 |
| 주입된 state를 float32로 되돌림 | 채택 안 함: 이미 반올림된 뒤임 |
| **채택: forward마다 피연산자를 넓힘** | 정확하며, Metal에서 MLX가 넣는 cast와 같음 |

비용은 CUDA에서 float32로 실행하는 모델의 forward마다 projection cast 한 번입니다. 측정하지는 않았습니다.

## 3. 검증

**CUDA, 작성자 보고 (GB10).** #4007의 두 테스트는 수정 전 실패하고 수정 후 통과합니다. 일치 테스트와 경계 테스트 14건이 모두 통과하며 float32 최대 오차는 0.0000057입니다. 8비트 체크포인트에서는 depth 1~3의 방문 state 96개와 logits가 수정 전후 바이트 단위로 같습니다. CUDA 전체 워크스페이스 실행에는 실패가 있으며, 작성자가 수정하지 않은 base에서도 같은 실패를 재현했습니다.

**Metal, 이번 리뷰에서 실행 (M3 Ultra, 표준 빌드, main `4799f0f65` 병합).**

- #4007의 두 테스트와 새 테스트를 포함해 일치, 반복, 경계 테스트 30건이 통과합니다.
- 8비트 체크포인트를 ACE-Music 자체 구현과 비교하면 depth 1, 2, 3에서, 그리고 depth 2의 6,134토큰 전체에서 logits가 같습니다(오차 0).
- `models::qwen3_5`와 `musicgen` 테스트 231건이 통과하고(37건 제외), `-D warnings` clippy, `cargo fmt --check`, 계약 테스트도 통과합니다.

**새 테스트.** `float32_hidden_keeps_its_low_bits_across_bf16_entries`는 bf16이 담지 못하는 하위 비트를 가진 입력으로, 첫 진입과 이후 진입의 값과 dtype을 정확히 확인합니다. overlay 규칙이 있는 백엔드에서만 실패할 수 있으므로 Metal은 이 수정을 지켜 주지 못합니다.

**실행하지 않은 것.** 이슈가 보고된 B200, ROCm, 처리량 측정.

## 4. 배운 점

암묵적 승격에 기대어 float32를 유지하는 코드는 Metal에서는 맞고 CUDA에서는 틀립니다. #4034가 gated-delta step에서 같은 종류의 오류를 고쳤습니다. 결과가 아니라 피연산자를 cast해야 합니다.

## 5. 파일

| 파일 | 변경 |
|---|---|
| `src/models/loop_boundary.rs` | float32 hidden state일 때 bf16 피연산자를 넓힘 |
| `src/models/loop_boundary_tests.rs` | 새 정밀도 테스트, 공용 bf16 경계 헬퍼 |
