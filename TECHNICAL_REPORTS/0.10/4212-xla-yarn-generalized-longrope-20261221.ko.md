# PR #4212 - OpenXLA 이미터의 YaRN 및 일반화된 LongRoPE 스케일링

**날짜**: 2026-12-21
**상태**: 완료 (#4195 해결, 에픽 #4202의 일부)
**언어**: Rust (`mlxcel-core`, OpenXLA StableHLO 이미터, MLX 모델 RoPE 헬퍼, 테스트)
**위험도**: 중간 (이전에 거부되던 체크포인트의 컴파일 그래프에 새 RoPE 테이블이 들어감. MLX 경로는 산술을 유지하되 공유 모듈을 호출하도록 바뀜)

## 요약

OpenXLA 이미터는 plain RoPE, llama3 스케일링, Phi4MM의 항상-long LongRoPE 테이블만 받아들이고 나머지는 이름을 밝혀 거부했습니다. 그래서 OLMo 3.1(yarn)과 Phi-3.5-mini(short/long 두 테이블을 가진 longrope)는 RoPE 하나 때문에 거부되었습니다. 이 PR은 `RopeScaling::Yarn`을 추가하고, `RopeScaling::LongRope`가 선택적 short 테이블을 갖도록 일반화하며, RoPE 키를 읽기 전에 transformers 5의 `rope_parameters` 블록을 끌어올리고, `rope_scaling` 리더를 별도 모듈로 옮깁니다. YaRN과 LongRoPE 테이블 산술은 MLX에 의존하지 않는 하나의 모듈 `mlxcel_core::rope_scaling_math`에 모였고, MLX 모델과 이미터가 모두 이를 호출하므로 두 백엔드가 같은 공식을 따로 유도해 들고 있지 않게 되었습니다. GB10 IREE CUDA에서 Phi-3.5-mini 4-bit는 HF fp32 오라클과 토큰 단위로 일치하고, 공격적인 YaRN 설정을 주입한 Qwen3-0.6B도 일치합니다. OLMo 3.1 32B는 이제 설정을 파싱하고 YaRN 테이블을 만들지만, IREE 가중치 로더에서 다른 샤드에 저장된 양자화 보조 텐서 때문에 멈추며, 이 문제는 #4191에서 추적합니다.

## 1. 문제 정의

`emitter/config.rs`의 `Config::from_json_str`은 `rope_type`을 인라인으로 매칭했고 `yarn`에는 오류("yarn is a follow-up")를 돌려주었습니다. LongRoPE는 Phi4MM 형태로만 존재했습니다. `long_factor` 테이블 하나를 모든 컨텍스트에서 쓰고, 진폭은 기본값 `sqrt(1 + ln(M/L) / ln(L))`입니다. 여기서 세 가지 공백이 생겼습니다.

- YaRN 체크포인트(OLMo 3.1, DeepSeek 계열 `mscale` 설정, ministral-3)를 이미트할 수 없었습니다.
- Phi-3.5-mini는 `short_factor`, `long_factor`, `short_mscale` / `long_mscale`을 선언합니다. 이를 Phi4MM처럼 다루면 짧은 컨텍스트에서도 long 테이블을 쓰게 되어 HF와 어긋납니다.
- transformers 5 설정은 RoPE 키를 `rope_parameters` 아래(평면 형태 또는 레이어 타입별 블록)에 둘 수 있습니다. 이미터는 최상위 `rope_theta` / `rope_scaling`만 읽었기 때문에 ministral-3가 잘못된 base의 plain RoPE로 보였습니다.

MLX 쪽에는 이미 YaRN(`rope_utils::yarn_rope_setup`, `arcee::transformers_yarn_attention_factor`)과 LongRoPE(`phi3::SuRopeTable`, `phi3::default_su_scale`)가 있었습니다. 이미터 안에 각 공식을 한 벌 더 작성하면 따로 어긋날 수 있는 구현이 두 개 생깁니다.

## 2. 변경 요약

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-core/src/rope_scaling_math.rs` (신규) | MLX 비의존 YaRN/LongRoPE 산술: `yarn_get_mscale`, `transformers_yarn_attention_factor`, `yarn_find_correction_dim`, 클램프 및 선택적 truncate가 적용된 보정 구간, `YarnTableParams` + `yarn_divisors`(램프와 외삽 혼합), `longrope_divisors`, `longrope_default_scale`. 값은 MLX RoPE 커널이 받는 주파수 제수(divisor) 형태입니다. |
| `src/lib/mlxcel-core/src/rope_scaling_math_tests.rs` (신규) | 공유 산술을 고정합니다. |
| `src/models/rope_utils.rs`, `src/models/arcee.rs`, `src/models/phi3.rs` | 로컬 사본을 지우고 공유 함수를 호출하거나 재노출합니다. 산술과 정밀도(YaRN은 f32, LongRoPE는 f64 후 f32 캐스트)는 그대로입니다. |
| `src/lib/mlxcel-xla/src/emitter/rope_config.rs` (신규) | `Config::from_json_str`에서 옮겨 온 `rope_scaling_from_json(scaling, &RopeContext)`와 `yarn_from_json`, `longrope_from_json`, `phi4mm_longrope_from_json`. 필드 단위 검증과 이름을 밝히는 오류. |
| `src/lib/mlxcel-xla/src/emitter/config.rs` | 새 `RopeScaling::Yarn { factor, orig_ctx, beta_fast, beta_slow, truncate, attention_factor }`, `LongRope`에 `short: Option<LongRopeShort>` 추가. RoPE 키를 읽기 전에 복제한 설정에서 `rope_parameters`를 끌어올림. M-RoPE 섹션과 yarn/longrope의 조합은 거부. |
| `src/lib/mlxcel-xla/src/emitter/rope.rs` | `inv_freq_for(rope, d, theta, capacity)`가 스킴별로 분기하고 공유 제수의 역수를 취합니다. `longrope_table`은 컴파일된 용량으로 short/long을 고르고, `attention_factor_for`가 LongRoPE 전용 진폭 분기를 대체하여 YaRN의 attention factor도 같은 방식으로 cos/sin 테이블에 곱해집니다. `llama3_inv_freq`는 `&Config` 대신 명시적인 폭과 base를 받습니다. |
| `src/lib/mlxcel-xla/src/emitter/rope_hf_reference.rs`, `rope_tests.rs` (신규) | 로컬 체크포인트의 `config.json`으로 계산한 transformers 5.12.1 기준값과 이에 대한 테스트. |
| `src/lib/mlxcel-xla/src/emitter/mod.rs`, `validation.rs` | 모듈 등록. OLMo3 거부 테스트가 `from_json_accepts_yarn_olmo3`로 바뀜. 후속 작업 목록 문서 주석에서 "OLMo3 yarn" 제거. |

## 3. 기술적 선택과 그 이유

### 공유는 제수로, 역수는 이미터 경계에서

MLX RoPE 커널은 주파수 제수(`freqs`)를 받고, 이미터는 `inv_freq`를 만들어 컴파일 시점에 cos/sin 테이블을 계산합니다. 공유 모듈은 MLX 경로가 원래 만들던 제수를 돌려주므로 MLX 호출부는 함수 호출 하나만 바뀝니다. 이미터는 `1 / divisor`로 변환합니다. `inv_freq`를 공유하는 대안은 MLX 경로의 부동소수점 연산 순서를 바꾸어 기존 골든을 위험하게 만들 뿐 얻는 것이 없었습니다.

YaRN 테이블은 transformers와 MLX 경로처럼 공유 함수 안에서 f32로 계산되고, 이미터에서만 f64로 넓혀집니다. 이미터에서 처음부터 f64로 계산하면 더 정밀하겠지만 마지막 비트에서 HF 오라클과 달라지며, 테스트는 HF 값과 비교합니다.

### HF 대체값 의미를 그대로 재현

`yarn_from_json`은 `_compute_yarn_parameters`를 따릅니다. `factor`가 없으면 `max_position_embeddings / original`, 원래 컨텍스트가 없으면 `max_position_embeddings`, `beta_fast` / `beta_slow`의 기본값은 32 / 1이고, Python의 `beta_fast or 32`가 0을 미설정으로 취급하므로 명시적인 `0.0`도 기본값으로 바뀝니다. attention factor는 선언된 `attention_factor`, 그다음 `mscale`과 `mscale_all_dim`이 모두 0이 아니면 그 비율, 그 외에는 `0.1 ln(factor) + 1`입니다. 따라서 대체값에 의존하는 설정도 HF가 만드는 것과 같은 테이블을 이미트합니다.

### LongRoPE: 컴파일된 용량으로 short/long 선택

HF는 forward마다 현재 시퀀스 길이에 따라 LongRoPE 테이블을 바꿉니다. 이미터의 테이블은 그래프 상수이므로 선택은 컴파일 시점에 이루어져야 합니다. 이 PR은 그래프의 컨텍스트 용량을 기준으로 삼습니다. `capacity <= original_max_position_embeddings`이면 short 테이블, 넘으면 long 테이블입니다. vmfb 캐시 키에 용량이 이미 들어 있으므로 short 테이블 아티팩트와 long 테이블 아티팩트가 섞이지 않습니다. 기본 서빙 버킷은 4096에서 끝나므로 Phi-3.5(원래 컨텍스트 4096)는 short 테이블에 머물며, 이는 HF가 그 범위에 들어오는 모든 시퀀스에 쓰는 테이블입니다. Phi4MM은 레퍼런스가 그렇게 하므로 항상-long 테이블과 진폭을 유지합니다.

그 결과, 원래 컨텍스트보다 큰 용량으로 컴파일된 그래프는 짧은 프롬프트에서도 long 테이블을 씁니다. HF라면 이때 short 테이블을 씁니다. 그래프 안에서 전환하려면 두 테이블과 위치에 따른 select가 필요하며, 이는 이슈가 요구한 범위보다 큰 변경입니다.

### `rope_parameters` 끌어올리기는 복사본에서

끌어올리기는 MLX 설정이 이미 쓰는 `mlxcel_core::rope_parameters::lift_rope_parameters`를 복제한 JSON 값에 적용합니다. 초기 패밀리 리더(Falcon-H1, Qwen3-Next, recurrent 계열)는 끌어올리기 전에 실행되어 원래 설정을 그대로 봅니다. 이들은 자기 블록을 스스로 파싱하며, 그 입력을 바꾸는 것은 이슈 범위 밖이었습니다.

### M-RoPE와 YaRN/LongRoPE 조합 거부

M-RoPE 경로는 각도를 그래프 안에서 만들고 attention factor를 적용하지 않습니다. `mrope_section` 옆의 yarn/longrope를 받아들이면 factor가 조용히 빠지므로 리더가 이 조합을 이름을 밝혀 거부합니다.

### 리더를 별도 모듈로

`rope_scaling` 파싱을 `emitter/rope_config.rs`로 옮긴 것은 설정 읽기를 백엔드 중립 모델 스펙 크레이트로 옮기는 #4203의 준비입니다. 이 모듈은 `Config` 전체가 아니라 작은 `RopeContext`(모델 타입, 회전 폭, 두 컨텍스트 크기, Phi4MM 플래그)를 받으므로 한 단위로 옮길 수 있습니다.

### 테이블을 만드는 곳의 f32 오버플로 검사

YaRN 테이블은 f32로 계산되므로 `positive`는 f64에서는 유한하지만 f32에서 오버플로하는 값을 거부합니다. 이 검사가 없으면 아주 큰 `factor`가 검증을 통과해, 필드 이름을 밝히는 설정 오류 대신 유한하지 않은 테이블 항목이 만들어집니다.

## 4. 검증

- `emitter::rope_tests`는 `inv_freq`와 attention factor를 transformers 5.12.1 값과 비교합니다. 대상은 olmo-3.1-32b(yarn, 선언된 attention factor), deepseek-v2-lite(64폭 회전 헤드 위의 yarn, `mscale_all_dim`), ministral-3(`rope_parameters`만 존재), phi-3.5-mini(용량 256과 4096에서 short 테이블, 8192에서 long)입니다. 레이어별 `rope_parameters` 끌어올리기, `short_factor` 없는 LongRoPE, YaRN factor 대체값, 이름을 밝히는 거부도 다룹니다.
- `cargo test -p mlxcel-xla --profile test-fast --lib`: main 병합 후 645개 통과(바이트 단위 `validation::tests` 골든 포함). MLX `rope_utils`, `arcee`, `phi3`, `yarn`, `k2_horizon`, `rope_overrides`, `phimoe`, `longrope` 필터: CUDA에서 230개 통과.
- GB10, IREE CUDA: `phi-3.5-mini-instruct-4bit`가 `scripts/xla/validate_arch.sh`의 게이트 1과 2를 통과합니다(40토큰에 걸쳐 HF fp32 오라클과 토큰 일치, 모든 배치 요청이 단일 시퀀스 기준과 동일). `MLXCEL_BACKEND=xla`에서 `mlxcel generate`와 `mlxcel-server` chat completions가 일관된 답을 냅니다.
- YaRN 종단 검증: `{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32}` 블록을 주입한 `qwen3-0.6b-4bit`(attention factor 1.139, 대부분의 쌍이 보간됨)가 40토큰에 걸쳐 HF fp32 오라클과 토큰 일치하며, 출력 텍스트가 스케일링 없는 체크포인트와 달라 스케일링이 실제로 적용됨을 보여 줍니다.

## 5. 알려진 한계

- **OLMo 3.1은 아직 로드되지 않습니다.** `olmo-3.1-32b-think-4bit`는 설정을 파싱하고 YaRN 테이블을 만든 뒤 `upload_weights_with_sink`(`src/lib/mlxcel-xla/src/iree.rs`)에서 실패합니다. `model.layers.37.mlp.up_proj.biases`는 샤드 3에, 그 `.weight`와 `.scales`는 샤드 2에 있는데, IREE 로더는 양자화 보조 텐서를 가중치와 같은 샤드에서만 찾습니다. `olmo3-32b-4bit`도 같은 배치입니다. MLX 로더는 인덱스로 해석하므로 영향이 없습니다. 이 문제는 #4191에 범위 추가로 등록되어 추적되며, 두 체크포인트에 대한 수용 기준과 다른 샤드의 보조 텐서에 대한 단위 테스트를 포함합니다. 그것이 들어가기 전까지는 주입한 Qwen3 설정 외에 실제 체크포인트로 IREE에서 YaRN을 검증한 사례가 없습니다.
- **LongRoPE 테이블 선택은 위치 단위가 아니라 그래프 단위입니다.** 원래 컨텍스트보다 큰 용량으로 컴파일된 그래프는 짧은 프롬프트에도 long 테이블을 씁니다(3절 참고).
- **초기 패밀리 리더는 `rope_parameters`를 보지 않습니다.** Falcon-H1, Qwen3-Next, recurrent 계열은 끌어올리지 않은 설정에서 RoPE를 읽습니다.
- **M-RoPE와 yarn/longrope의 조합은 지원이 아니라 거부입니다.**
