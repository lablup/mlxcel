# PR #4409 - Ministral 배율 계산에서 원래 문맥 길이 0 거부

**날짜**: 2026-12-24
**상태**: 완료 (#4402 종료)
**언어**: Rust
**위험도**: 낮음 (로드할 때 검사만 추가함. 올바른 설정의 계산값은 그대로임)

## 요약

`original_max_position_embeddings`가 0인 Ministral 3이나 Mistral 4 설정은 오류 없이 로드된 뒤 NaN을 계산했습니다. 이제 해당 키를 알려 주는 로드 오류가 납니다. 이런 값을 가진 공개 체크포인트는 알려진 것이 없습니다.

## 1. 문제

두 모델은 query에 `1 + beta * ln(1 + floor(pos / original_max_position_embeddings))`를 곱합니다. 나누는 값이 0이면 위치 0에서는 NaN, 그 뒤 모든 위치에서는 무한대가 됩니다. Ministral 3에서는 beta가 0이어도 0과 무한대의 곱이 NaN이 되어 같은 문제가 생겼습니다. Mistral 3 비전 모델이 쓰는 Llama 3 경로는 이런 설정을 이미 거부하고 있었습니다(#4358).

## 2. 기술적 결정

| 주제 | 결정 | 이유 |
|---|---|---|
| 검사 위치 | 각 모델의 `from_weights_with_prefix` 생성자 | Nemotron 임베딩, 판정, 확산 모델과 ERNIE-Image 텍스트 인코더를 포함한 모든 로드 경로가 이곳을 지납니다 |
| 검사 내용 | Llama 3 경로와 공유하는 `Llama4QueryScale::check` | 모든 경로가 같은 설정을 거부합니다 |
| beta가 0인 경우 | 배율은 정확히 1이며, 일반 rope에서는 0을 허용 | 이때는 그 값을 쓰지 않습니다 |
| Ministral 3의 YaRN | beta가 0이어도 거부 | YaRN은 원래 문맥 길이의 로그를 계산합니다 |
| Mistral 4의 수식 | 별도로 두던 사본을 제거 | 두 수식이 똑같았습니다 |

**바꾸지 않은 것**: 최상위 형식의 `rope_scaling`과 `rope_parameters`가 함께 있는 설정입니다. PR #4378 보고서는 이때 beta가 사라지는 것을 알려진 한계로 적었지만, 잘못된 판단이었습니다. transformers의 `convert_rope_params_to_dict`도 안쪽 블록을 통째로 대체하며, mlxcel은 의도적으로 이를 따릅니다(#4245).

## 3. 검증

- 새 테스트 3개는 수정 전에 실패했습니다. 배율이 `[NaN, NaN, NaN]`이었고 두 모델 모두 그대로 로드됐습니다.
- gfx1151(ROCm 10.0.0)에서 전체 로컬 ROCm 게이트를 한 단계씩 실행해 모두 통과했습니다. 정적 검사, clippy, 스모크 테스트를 포함하며, 테스트 바이너리 231개에서 22,086개 통과, 0개 실패, 700개 무시입니다. Nemotron Decision 8B처럼 이 호스트에 체크포인트가 없는 테스트는 건너뜁니다.
- 실행하지 않은 것: Metal과 CUDA입니다. 백엔드 코드가 없는 호스트 측 Rust 변경입니다.
