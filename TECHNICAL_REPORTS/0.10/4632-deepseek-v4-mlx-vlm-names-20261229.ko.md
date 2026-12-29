# 기술 보고서: PR #4632 - mlx-vlm으로 저장한 DeepSeek-V4와 MIR 체크포인트

**작성일**: 2026-12-29
**상태**: 완료, 머지 전 보고서 기록
**언어**: Rust, 문서
**위험도**: 중간 (DeepSeek-V4, V4.1, MIR을 로드할 때마다 거치는 텐서 이름 변환이 바뀌고, 로드 시점의 거부 조건 세 가지가 추가됨)

## 요약

`kwonhan/MIR-11B-preview-MLX-BF16`처럼 mlx-vlm으로 저장한 DeepSeek-V4와 MIR 체크포인트를 이제 로드할 수 있다. 이전에는 이 변환본의 텐서 1,108개가 모두 누락되었다고 보고되었다. 이름이나 양자화 설정이 모호한 체크포인트는 이제 로드 시점에 거부한다.

## 1. 원인

mlx-vlm은 DeepSeek-V4 모델의 모든 텐서를 `language_model.model.*` 또는 `language_model.lm_head.*`로 저장하고, 레이어별 양자화 경로에도 같은 접두사를 붙인다. MIR이 함께 쓰는 DeepSeek-V4 로더는 접두사가 없는 이름만 알고 있었다. DeepSeek-V4.1은 텐서 이름의 접두사는 이미 제거하고 있었지만, 양자화 설정은 접두사 없는 경로에서만 찾았다.

## 2. 공용 헬퍼

| 헬퍼 | 역할 | 사용처 |
|---|---|---|
| `strip_mlx_vlm_prefix` | 다른 이름 변환에 앞서 `language_model.`을 제거 | DeepSeek-V4, V4.1 sanitizer |
| `insert_unique` | 이름을 바꾼 텐서를 넣되, 이미 쓰인 이름이면 실패 | DeepSeek-V4, V4.1 sanitizer |
| `QuantizationV4::override_for` | 접두사가 없는 경로와 있는 경로에서 모듈의 설정을 찾고, 설정이 담긴 첫 항목을 사용 | DeepSeek-V4, V4.1 설정 |
| `QuantizationV4::check_override_names` | 두 표기가 서로 다른 설정을 선언한 모듈을 거부 | DeepSeek-V4, V4.1 설정 |
| `LimitedSwitchGlu::check_input_widths` | 전문가(expert) 스택의 입력 폭이 설정과 맞는지 확인 | DeepSeek-V4, V4.1 MoE |

DeepSeek-V4와 MIR의 두 로드 경로는 같은 sanitizer를 거친다. DeepSeek-V4.1은 자체 정의 대신 V4의 `QuantOverride` 타입을 사용한다.

## 3. 새로 거부하는 경우

세 가지 모두 DeepSeek-V4, V4.1, MIR에 적용한다.

1. **한 이름에 텐서가 두 개인 경우.** 접두사를 제거한 뒤, 이름을 바꾼 뒤, 전문가를 쌓은 뒤, `.scale`을 `.scales`로 바꾼 뒤 중 어느 단계에서 이름이 같아지든 거부한다. 이전에는 해시 맵의 순서에 따라 어느 텐서를 쓸지 정해졌다. 오류 메시지의 텐서 이름은 이스케이프하고 길이를 줄여 출력한다.
2. **한 모듈에 서로 다른 양자화 설정이 두 개인 경우.** 접두사가 있는 경로와 없는 경로에 각각 적힌 설정이 다르면 거부한다.
3. **전문가 양자화 설정의 입력 폭이 다른 경우.** 64/4(group size와 bits)로 저장한 plane에 32/8을 지정하면 압축된 크기가 같아서 로드 검사를 통과했고, 첫 forward의 `gather_qmm`에서 프로세스가 abort되었다.

## 4. 검증

공개된 변환본으로 M3 Ultra에서 확인했다.

- 텐서 1,108개가 `lablup/MIR-11B-preview`의 텐서와 바이트 단위로 같다. 이름, 샤드 구성, 쌓인 형태의 shape만 다르다.
- `ar`, `linear_speculative`, `diffusion` 모두 두 체크포인트에서 같은 48토큰 greedy 답변을 출력한다.
- 원본 체크포인트의 복사본에 이 이름을 붙이면 `main`은 거부하고 이 브랜치는 로드한다.

테스트는 작은 모델을 비양자화와 양자화 상태로 만들어 두 가지 이름 표기의 logit을 비교하고, 세 가지 거부 조건과 접두사가 붙은 MTP 텐서의 제거를 확인한다. `deepseek-v4-flash-4bit`와 `DeepSeek-V4.1-Flash-MLX-2bit`는 구현 검토 때 로드해 답변을 확인했다.

### mlx-vlm 양자화 변환본

`lablup/MIR-11B-preview`를 mlx-vlm 0.8.6으로 로컬에서 변환했다(`mlx_vlm convert -q --q-bits 4 --q-group-size 64`). 이 명령에는 mlx-vlm의 DeepSeek-V4 레시피가 적용된다. routed expert는 MXFP4, shared expert와 어텐션은 MXFP8(둘 다 group size 32)이고, 나머지는 group size 64의 affine 4-bit다. 결과물은 가중치당 평균 6.77비트, 약 10GB이며, 설정 파일에는 모든 레이어별 설정이 `language_model.model.layers.N...` 아래에 적혀 있다. `2dcc896e9`로 빌드한 바이너리가 이 변환본을 로드해(상주 메모리 9.34GB) 세 모드 모두에서 답변한다. 체크포인트는 로컬에만 있고 공개하지 않았다.

M3 Ultra에서 `scripts/bench_mir_modes.py`의 프롬프트로 128토큰을 생성한 디코드 속도는 다음과 같다.

| `ar`, tok/s | 코드 | 영어 | 한국어 |
|---|---:|---:|---:|
| 4-bit | 37.5 | 37.1 | 37.5 |
| BF16 | 23.2 | 23.4 | 22.5 |

- `linear_speculative`는 코드와 한국어 프롬프트에서 `ar`와 같은 토큰 ID를 냈고, 영어 프롬프트에서는 107번째 토큰부터 달라졌다. 원인은 확인하지 않았다.
- 블록 디퓨전은 코드 프롬프트에서 반복 루프에 빠졌다. 서로 다른 4-gram의 비율이 BF16은 90%인데 4-bit는 24%였다.

## 5. 한계와 남은 점

- 양자화 변환본의 logit은 레퍼런스와 비교하지 않았다. 이 변환본에서 `linear_speculative`가 갈라진 원인과 블록 디퓨전의 반복 루프는 규명하지 않았다.
- mlx-vlm은 DeepSeek-V4.1의 override 경로를 `layers.N.ffn...` 형태로 쓰는데, V4.1 로더는 이 경로를 찾지 않는다.
- CUDA와 ROCm에서는 실행하지 않았다.
- 이전부터 있었고 이번에 바꾸지 않은 점: 0차원이거나 shape가 잘못된 레거시 `.scale` 또는 전문가 plane은 DeepSeek-V4의 이름 변환 중에 여전히 프로세스를 abort시킬 수 있다. DSpark drafter 로더와 DeepSeek-V4.1의 오프로드 engram 테이블은 이름이 겹치면 여전히 둘 중 하나만 남긴다.
