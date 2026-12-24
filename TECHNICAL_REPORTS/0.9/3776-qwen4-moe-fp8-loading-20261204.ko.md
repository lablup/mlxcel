# 기술 보고서: PR #3776 - qwen4_exp 경로에서 Qwen4-35B-A3B FP8 체크포인트 로드

**작성일**: 2026-12-04
**상태**: 머지됨 (`7a066edc4`, #3768 종료)
**언어**: Rust (`qwen4_exp` FP8 pass, sanitize, PLE lookup, MTP drafter, expert streaming, prepare 명령, 공유 vendor FP8 경로), Markdown (문서)
**위험도**: 중간. n-gram 테이블의 scale이 틀리거나 expert 재구성이 틀리면 에러 없이 로드되고 출력만 나빠지므로, 결정은 단위 테스트와 negative-control trace로 고정했다. FP8 바이트를 직접 읽는 모든 경로(expert streaming, `prepare-expert-stream`, `prepare-external-ple`)는 이름을 밝혀 거부한다. FP8이 아닌 체크포인트는 영향이 없고, 다만 `apply_ngram_weight_scale`이 적용할 곳이 없는 1이 아닌 scale을 이제 거부한다.

## 요약

`Qwen/Qwen4-35B-A3B-FP8`(리비전 `7e689cc8`)은 모든 routed expert를 expert별 E4M3 텐서와 128x128 블록마다 F32 `weight_scale_inv` 하나로 저장하고, PLE n-gram 테이블은 E4M3 row shard 128개와 텐서 단위 `ngram_embedding.weight_scale` 하나로 저장한다. 나머지는 bf16이다. #3772 이후 `qwen4_moe` 경로는 `weight_scale_inv` 체크포인트를 모두 이름을 밝혀 거부했다.

이 PR은 이 빌드를 대략 FP8 크기로 로드한다. expert는 Qwen3.5 FP8 로더와 공유하는 vendor block 경로를 통해 projection 하나씩 MLX 네이티브 mxfp8로 재양자화한다. n-gram 테이블은 scale을 곱하지 않은 값에서 mxfp8로 재양자화하고, 텐서 단위 scale은 테이블에 접어 넣지 않고 조회한 행에 곱한다. 내장 MTP head도 같은 pass를 거친다.

## 1. 문제 정의

- **Expert 레이아웃.** 기존 vendor block FP8 경로(`requantize_block_fp8_weights`)는 weight map 전체를 한 번에 변환한다. 쌓기 전의 expert별 텐서 256개 x projection 3개 x 40층에 그대로 적용하면, 층마다 expert별 plane과 쌓인 `switch_mlp` plane이 함께 상주해 FP8 크기로 로드하는 의미가 없어진다.
- **n-gram 테이블 scale.** 테이블의 `weight_scale`은 2의 거듭제곱이 아니다(공개 빌드에서 약 0.0051). mxfp8로 재양자화하기 전에 이를 E4M3 값에 접어 넣으면 모든 원소가 한 번 더 반올림된다. 또 #3772의 `apply_ngram_weight_scale`은 float가 아닌 테이블 텐서를 조용히 건너뛰었으므로, 원시 FP8 행을 scale 없이 로드했을 것이다.
- **바이트를 직접 읽는 경로.** SSD expert streaming, `prepare-expert-stream`, `prepare-external-ple`은 체크포인트 바이트를 직접 읽는다. 이 빌드에서 그 바이트는 packed expert나 float 행이 아니라 E4M3다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| 감지 | `qwen4_exp::fp8::detect`가 텐서를 읽기 전에 `quantization_config`(`quant_method: fp8`, E4M3, `weight_block_size: [128, 128]`)를 읽는다. 다른 블록 크기나 형식은 이름을 밝혀 거부한다. `text_config_source`는 mxfp8 `quantization` 블록을 텍스트 설정에만 병합하고, vision tower는 dense로 남긴다. |
| Expert | `src/models/fp8_block.rs`에서 `requantize_block_fp8_weights`로부터 `requantize_block_fp8_pair`를 분리했다. `requantize_expert_projection`이 projection 하나의 expert들을 변환하고, `realize_stacked`가 다음 projection 전에 쌓인 plane을 평가한다. |
| n-gram 테이블 | `convert_ngram_tables`가 E4M3 part를 하나씩 디코드하고 mxfp8로 양자화해 평가한 뒤 다음으로 넘어간다. 테이블의 `weight_scale`은 소비되어 로더 내부 키 `.fp8_row_scale`로 기록되고, `ShardedEmbedding::lookup`이 모은 행에 이를 곱한다. |
| 잔여 검사 | `reject_raw_fp8`가 sanitize 뒤에 남은 `.weight_scale_inv`나 `.scales` 없는 `uint8` `.weight`를 거부한다. |
| MTP head | `Qwen4ExpMtpDrafter::sanitize_weights`가 설정의 `fp8_block`을 받아 같은 expert pass를 돌리고 `reject_raw_fp8`를 실행한다. |
| 거부 | FP8 빌드에서 `MLXCEL_EXPERT_STREAM=1`은 로드 에러이고 `auto`는 상주로 남는다. 메모리 preflight는 이를 streaming으로 세지 않는다. `prepare-expert-stream`과 `prepare-external-ple`은 FP8을 거부한다. |
| 진단 | `MLXCEL_QWEN4_SKIP_NGRAM_SCALE=1`(설정 시 경고)은 FP8 테이블을 scale 없이 로드한다. negative-control trace arm용이다. |
| 공유 수정 | `apply_ngram_weight_scale`은 1이 아닌 scale이 곱할 float 텐서를 찾지 못하면 건너뛰지 않고 `WeightScaleNotApplied`를 반환한다. |
| 문서 | `docs/supported-models.md`의 "FP8 거부" 문장을 FP8 항목으로 바꿨고, `docs/environment-variables.md`에 skip 스위치 행과 FP8은 streaming하지 않는다는 내용을 추가했다. |

## 3. 기술적 선택과 그 이유

### 3.1 공유 vendor 경로로 projection 하나씩

Qwen3.5 vendor 경로를 재사용하면 모든 vendor block FP8 체크포인트가 재구성 함수 하나(`reconstruct_block_fp8_tensor`)와 mxfp8 양자화 함수 하나(`quantize_reconstructed_fp8_to_mxfp8`)를 공유한다. 분리된 `requantize_block_fp8_pair`는 양자화 전에 E4M3 바이트와 sidecar를 버리므로, 쌍마다 남는 일시 메모리는 f32 재구성 하나뿐이다. projection마다 쌓인 plane을 평가하면 층별 최고점이 제한된다. 기록된 로드 최고점은 상주 56.71 GB 대비 58.05 GB(MLX)이며, 보안 리뷰는 약 31k개의 projection별 평가를 묶어 더 큰 일시 메모리를 쓸 이유가 없다고 판단했다.

### 3.2 테이블은 scale 없이 재양자화하고, scale은 행마다 적용

mxfp8은 32개 묶음마다 E8M0(2의 거듭제곱) scale을 저장하고, MLX는 그 묶음 scale을 올림한다. E4M3 값을 2의 거듭제곱으로 나눈 값은 다시 E4M3로 표현되므로, scale을 곱하지 않은 값을 재양자화하면 vendor의 반올림이 정확히 보존된다. 2의 거듭제곱이 아닌 scale을 먼저 접어 넣으면 그렇지 않다. 그래서 scale은 테이블 shard를 읽는 유일한 곳인 `ShardedEmbedding::lookup`에서 조회마다 한 번 적용되며, 이 함수는 `PleRowStore` 구현 하나를 통해서만 호출된다. 외부 `ple_storage` 테이블은 여전히 1이 아닌 scale을 거부하고, MTP head에는 PLE가 없다.

FP8 pass가 scale을 소비하므로 `apply_ngram_weight_scale`은 이를 보지 못한다. 같은 PR에서 이 함수도 보강해, float 텐서 없이 남은 1이 아닌 scale은 scale 없는 테이블로 조용히 로드되지 않고 이름 있는 에러가 된다.

### 3.3 바이트를 읽는 경로에 FP8을 가르치지 않고 거부

Expert streaming은 체크포인트의 packed expert를 slot arena로 읽는데, 이 빌드에서는 그 바이트가 E4M3다. streaming용 재양자화기를 추가하는 대신 FP8 빌드는 항상 상주한다. `=1`은 이름을 밝혀 거부하고 `auto`는 상주로 결정된다. `prepare-expert-stream`과 `prepare-external-ple`도 같은 이유로 거부한다(row 파일은 텐서 단위 scale을 담을 수도 없다).

### 3.4 진단 스위치의 범위를 FP8 테이블로 한정

`MLXCEL_QWEN4_SKIP_NGRAM_SCALE`의 첫 버전은 FP8 pass 뒤에 모든 n-gram `weight_scale`을 지웠으므로, dense와 affine 테이블의 scale도 없앴고 `ple_storage`가 있으면 1이 아닌 scale 거부도 우회했다. `560cec5`가 그 `retain`을 지웠다. 이제 스위치는 FP8 테이블에만 영향을 주며, `retain`을 되살리면 실패하는 테스트 두 개가 있다. `1`, `0`, 미설정 외의 값은 로드 에러다.

## 4. 검증 (PR 본문과 리뷰 코멘트 기준)

M1 Ultra 128 GB, release 빌드, `Qwen/Qwen4-35B-A3B-FP8` 리비전 `7e689cc8`.

- `mlxcel generate -p "The capital of France is" -n 64 --temp 0`은 `Paris.`라고 답한다. `--reasoning-effort off`에서는 `The capital of France is **Paris**.`. 로드 53.4초, 상주 56.71 GB, 로드 중 MLX 최고점 58.05 GB, 프로세스 최고 footprint 67.5 GB, 디코드 약 19 tok/s.
- 리뷰 수정 후 재실행: 같은 답, 로드 58.9초, 상주 56.71 GB, MLX 로드 최고점 58.33 GB, footprint 67.5 GB, 17.8 tok/s. 주 trace arm은 35 / 467을 그대로 재현했다.
- 내장 MTP head를 drafter로 사용(`--draft-model`을 같은 디렉터리로, `--draft-kind mtp`, `--temp 0`): `Paris`라고 답하고, 수락률 0.778(draft 9개 중 7개), 프로세스 최고 footprint 74.7 GB.
- `docs/architecture.md` 위 teacher-forced logit trace, 256 폭 forward로 1024 위치, 참조 `mlx-community/Qwen4-35B-A3B-4bit-text`(perplexity 16.437):

| 후보 | 결정된 불일치 (gap >= 2) | Perplexity |
|---|---|---|
| FP8 | 35 / 467 (7.5%) | 9.669 |
| FP8, `MLXCEL_QWEN4_SKIP_NGRAM_SCALE=1` | 460 / 467 (98.5%) | 1.67e6 |

참조가 다른 양자화본이므로 주 arm은 FP8의 정확성만큼 4-bit 빌드의 손실도 함께 잰다. FP8 perplexity가 41% 낮은 것은 FP8이 원본에 더 가까운 모델이라는 점과 맞는다. skip arm은 테이블 scale이 결과를 좌우함을 보여 준다. 이슈의 수락 기준에 있는 bf16 trace는 bf16 체크포인트를 받지 않아 아직 남아 있다.

단위 테스트는 `sanitize_weights_with`를 통해 실행한다. FP8 MoE 블록 대 역양자화한 참조 블록(mxfp8 허용 오차 안의 forward, dense router와 shared expert), F32 sidecar의 비트 단위 재구성, n-gram scale이 한 번만 적용되고 skip control은 실패함, MTP head pass, 거부 경우들, `prepare-external-ple`, streaming, shard 바이트로 고정한 메모리 추정이 대상이다. `qwen4_exp` 테스트는 구현 리뷰 시점 274개, `560cec5` 이후 279개가 통과했고, clippy(lib, tests)와 fmt는 깨끗하다.

## 5. 기술적 검토 사항

리뷰 기록은 PR 코멘트(구현 리뷰, 2차 리뷰, 보안과 성능 리뷰)에 있다. GitHub review 객체는 없다.

| 지적 사항 | 심각도 | 머지 시점 상태 |
|---|---|---|
| `env var docs`와 `python tooling tests` CI 작업 실패: `MLXCEL_QWEN4_SKIP_NGRAM_SCALE` 문서 누락 | HIGH | 수정 (`eb60ec5`) |
| `MLXCEL_EXPERT_STREAM=1` 거부 메시지가 문자열 줄 이음을 잃어 중간에 공백이 이어졌다 | LOW | 수정, 테스트로 고정 (`eb60ec5`) |
| `fp8_block`과 `require_native_mxfp8`의 `Used by:` 주석에 Qwen4-Exp 호출자가 없었다 | LOW | 수정 (`eb60ec5`) |
| skip 스위치가 dense와 affine 테이블 scale도 지우고 외부 테이블 거부를 우회했다 | MEDIUM | 수정 (`560cec5`) |
| `.fp8_row_scale`이 예약되지 않아, 그 접미사의 체크포인트 텐서가 테이블 scale을 바꿀 수 있었고 원소가 여럿이면 scalar reshape까지 갔다 | LOW | 수정: sanitize 입구에서 거부, `ngram_row_scale`이 유한하고 0이 아닌 scalar인지 검사 (`560cec5`) |
| expert별 pass가 설정된 expert를 모두 조회했고, sidecar만 없는 expert는 stacking shape 에러로 실패했다 | LOW | 수정: 첫 부재 expert에서 멈추고 누락된 sidecar를 명시 (`560cec5`) |
| expert별 pass가 네이티브 mxfp8 지원을 확인하지 않았다 | LOW | 수정: 첫 expert 전에 확인 (`560cec5`) |
| VLM 로더의 양자화 판정이 `quantization` 키만 보므로, 이 빌드는 비양자화 경로를 타고 dense bf16 텐서(BF16 n-gram `weight_scale` 포함)가 로드 시 f16으로 변환된다 | MEDIUM | 의도적으로 미해결: Qwen3.5 FP8 VLM 경로에도 있던 동작이고 바꾸면 수치가 달라진다. 공개 scale은 f16에서 정확하며, 범위를 벗어난 scale은 이름 있는 로드 에러다 |
| `reconstruct_block_fp8_tensor`가 패딩된 크기를 i32로 계산한다 | LOW | 미해결: `i32::MAX`에서 127 이내의 차원만 넘치며, safetensors로는 그런 텐서를 만들 수 없다 |
| 로드 시 expert projection 평가 약 31k회 | LOW | 미해결, 참고 사항 |

## 6. 알려진 한계

- 메모리 추정은 shard 바이트를 세므로, mxfp8 scale plane(32개 값마다 1바이트)만큼 약 3% 낮다. 이 차이는 런타임 여유분에 맡긴다.
- 로드 시 일반적인 "bf16 weights" 안내가 출력된다. 위에 적은 비양자화 경로의 부수 효과다.
- bf16 참조 trace가 없다. trace 참조는 4-bit 빌드뿐이다.
- FP8 빌드는 SSD expert streaming을 쓸 수 없으므로 상주 footprint(약 57 GB)가 하한이다.

## 7. 학습 포인트

- 텐서 단위 scale이 2의 거듭제곱이 아니고 대상 형식의 묶음 scale은 2의 거듭제곱이라면, 저장 값은 scale 없이 두고 읽는 곳에서 scale을 적용한다. 반올림이 두 번이 아니라 한 번이 되고, scale을 적용하는 곳도 하나로 유지된다.
- 로더 내부 키 규약(`.fp8_row_scale`)도 입력 표면이다. 체크포인트 입력에서 그 접미사를 예약하지 않으면, 조작된 체크포인트가 로더가 신뢰하는 값을 주입할 수 있다.
- 진단 스위치는 자신이 다루는 결정 하나로 범위를 한정해야 한다. 관련 없는 경로까지 닿는 스위치는 거부를 우회하는 수단이 된다.
