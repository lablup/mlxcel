# 기술 보고서: PR #4596 - 품질 예산 안에서 정밀도 탐색 계획 세우기

**작성일**: 2026-12-29
**상태**: 완료, 머지 전 보고서 기록 (#4587을 닫음)
**언어**: Rust, 문서
**위험도**: 낮음 (계획만 출력하는 새 `tune` 모드이며, 추가된 타입을 읽는 런타임 코드는 아직 없음)

## 요약

`mlxcel tune --precision --dry-run -m MODEL`은 NVFP4나 MXFP4 체크포인트에서 FP4 활성값 정밀도 탐색이 어떻게 진행될지 출력한다. 이 장치에서 W4A4로 실행할 수 있는 부분, 실행할 수 없는 부분과 그 이유, 기준 실행, 시작 후보, 워크로드를 보여 준다. `--dry-run`이 없으면 입력만 검사하고 오류로 끝난다. 런타임, 품질 검사, 탐색은 에픽 #4586의 뒤 이슈가 맡기 때문이다. 이 PR은 그 이슈들이 함께 쓸 후보, 예산, 보고서 타입도 확정한다.

## 1. 문제 정의

W4A4는 일부 단계에서 W4A16보다 빠르지만 모든 단계에서 수치를 바꾼다. GPT-OSS 20B에서 두 가지 W4A4 배치는 같은 코퍼스에서 perplexity를 각각 8.45%와 1.80% 높였다. 프로세스 전체에 적용되는 스위치로는 단계, 레이어 범위, 허용할 손실을 표현할 수 없고, 뒤따르는 네 이슈가 저마다 정의를 만들어야 했다.

## 2. 측정 결과

성능과 품질은 측정하지 않았다. GB10(sm_121)에서 dry run으로 체크포인트 14개를 분류했다.

| 체크포인트 | W4A4 가능 | 제외 |
|---|---|---|
| gpt-oss-20b-mxfp4-q4, gpt-oss-20b-mxfp4 | routed 72개 | 없음 |
| gpt-oss-120b-mxfp4-q4 | routed 108개 | 없음 |
| minicpm-v-4.6-mxfp4 | dense 96개 | 없음 |
| gemma-4-26b-a4b-it-nvfp4 | routed 11520개 | 없음 |
| qwen3-30b-a3b-nvfp4 | routed 18432개 | dense 192개, 정적 활성값용 커널 없음 |
| laguna-xs-2.1-nvfp4 | dense 117개 | routed 29952개, 동적 활성값용 커널 없음 |
| olmoe-1b-7b-0924-nvfp4-gs | dense 65개 | routed 48개 커널 없음, 라우팅 점수 16개, 임베딩 1개 |
| nvidia-nemotron-3-nano-30b-a3b-nvfp4 | dense 80개 | routed 5888개, 이 아키텍처에는 routed 경로 없음 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | dense 82개 | routed 82개, 커널 없음 |
| Qwen4-35B-A3B-NVFP4 | 없음 | routed 30720개, 이 아키텍처에는 routed 경로 없음 |
| NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 | 없음 | dense 139개, 정적 활성값용 커널 없음 |
| qwen3-8b-nvfp4 | 없음 | dense 252개, 정적 활성값용 커널 없음 |
| gemma-4-31b-it-nvfp4 | 없음 | gated MLP 180개, 커널이 sm_100에만 있음 |

GPT-OSS 20B의 dry run을 추적해 보니 11.2GB 샤드에서 약 88KB만 읽었다. 다른 프로그램을 실행하지 않았고, 파일을 쓰지 않았으며, CUDA 할당 함수를 호출하지 않았다.

## 3. 기술적 결정

| 선택지 | 평가 |
|---|---|
| 예산으로 `2`나 `0.02`를 허용 | 기각: 둘 다 100배 차이 나는 두 값으로 읽힐 수 있다. 퍼센트 기호를 필수로 했다 |
| 기본 예산이나 기본 코퍼스 | 기각: 모델 하나와 코퍼스 하나로는 숫자를 정할 수 없고, 기본 텍스트로 얻은 결과는 재현할 수 없다 |
| `--include-numeric`도 함께 요구 | 기각: `--precision`에는 다른 뜻이 없으므로 이 옵션 자체가 동의다 |
| **채택: 엄격한 문서** | 모르는 필드, 값, 스키마가 있으면 정밀도 문서 전체를 거부한다. 일부만 이해한 파일이 연산을 바꾸는 일이 없다 |
| serde_json의 `float_roundtrip` 활성화 | 기각: 워크스페이스 전체의 숫자 파싱이 바뀐다. 대신 측정값을 유효숫자 12자리로 쓰며, 첫 기록 이후에는 값이 변하지 않는다 |
| 모든 연산에 행 범위 목록 하나 | 리뷰에서 교체: dense 커널과 routed 커널은 이득이 나는 행 수가 달라서 #4591의 결과를 저장할 수 없었다 |
| routed NVFP4 projection을 하나씩 판정 | 리뷰에서 교체: 통합 어댑터는 보정값이 모두 있는 완전한 레이어만 받고, Gemma 4, Qwen3-MoE, Qwen3-VL-MoE만 이를 호출한다. 항상 W4A16으로 실행되는 Qwen4가 가능하다고 표시됐었다 |
| 튜너 전용 적격성 표 | 기각: 런타임이 쓰는 메타데이터, 정책, 커널 레지스트리 코드를 그대로 호출한다 |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-core/src/autotune/precision/` | 후보, 예산, 측정, 보고서 타입 |
| `src/lib/mlxcel-core/src/fp4_policy.rs` | 형식, 모드, 연산 enum에 serde 추가 |
| `src/lib/mlxcel-core/src/weights.rs` | 헤더에서 이름, dtype, shape을 읽는 `safetensors_metas_from_dir` |
| `src/models/fp4_inventory.rs` | 체크포인트의 FP4 projection 분류 |
| `src/models/switch_layers.rs` | routed NVFP4 어댑터를 호출하는 모델 계열 목록 |
| `src/models/sanitize.rs` | 분류에 쓸 함수 두 개를 분리. `hf_quant_config.json`에도 다른 설정 파일과 같은 크기 제한을 적용 |
| `src/commands/tune.rs`, `tune_precision.rs` | 옵션, 입력 검사, 계획 출력 |

## 5. 검증

- 단위 테스트는 보고서 왕복 변환, 거부해야 할 스키마와 값, 알 수 없는 단계, 퍼센트 표기, 충돌하는 옵션, 기존 `tune` 호출, 지원하지 않는 백엔드, 잘못된 설정, 디렉터리를 바꾸지 않는 dry run을 다룬다.
- 품질 옵션을 검사한 첫 테스트는 엉뚱한 이유로 통과했다. clap은 `requires`의 대상이 이미 지정된 옵션과 충돌하면 그 요구를 무시한다. 그래서 `--serving -m X --max-ppl-increase 2%`는 예산을 무시한 채 serving 탐색을 실행했다. 테스트에는 `-m`이 빠져 있어 그 오류로 실패했을 뿐이었다. 이제 품질 옵션마다 충돌을 직접 선언하고, 테스트는 모든 조합을 확인한다.
- `tune`, FP4 메타데이터, 정책, 커널 판정, 가중치 로더, `sanitize`의 테스트가 GB10 CUDA 빌드에서 통과했다.

## 6. 주의 사항과 후속 작업

- 적격성은 메타데이터로 판단한다. 공용 FP4 어댑터를 거치지 않는 아키텍처는 여전히 W4A16으로 실행되며, 이는 실행 추적으로만 확인할 수 있다.
- GB10에서는 모든 `mlxcel` 명령이 시작할 때 CUDA 컨텍스트를 연다. NVML이 메모리 크기를 알려 주지 않아 MLX가 `cudaMemGetInfo`를 쓰기 때문이다. dry run도 이 동작을 그대로 따르며 추가로 할당하지 않는다.
- routed MXFP4 레이어는 체크포인트의 FP4 선언을 읽지 않는다. 그래서 W4A4를 강제하면 계획에서 제외된 전문가에도 적용된다. 이 차이는 #4589에서 해결해야 한다.
- 보고서에는 체크포인트와 장치 정보가 없다. 결과를 적용하기 전에 #4588이 이 정보를 추가한다.
- Metal, ROCm, sm_100 장치에서는 실행하지 않았다. sm_100 판정은 가상의 장치 정보를 쓴 테스트로 확인했고, Metal과 ROCm은 "CUDA 장치가 아님"으로 처리되는 경우만 확인했다.
