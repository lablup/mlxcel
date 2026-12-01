# PR #3601: Prism Hadamard Qwen3.5(prism_hadamard_qwen35) 지원 추가

**작성일**: 2026-12-01
**상태**: PR 열림(draft), 아직 병합되지 않음. 실제 2B 체크포인트로 검증했으나 27B 팩과 실제 text-only 팩은 검증하지 못함.
**리뷰어**: -
**언어**: Rust
**위험도**: Medium

## 요약

Prism의 Ternary Bonsai 2 팩(`model_type: prism_hadamard_qwen35`)은 구조상 기존 Qwen3.5와 같지만, 2-bit affine 가중치의 입력 축에 부호가 있는(signed) 블록 단위 정규화 Walsh-Hadamard 회전이 접혀 들어가 있다. mlxcel에는 이 회전을 표현할 방법이 없어 해당 팩을 로드할 수 없었다. 이 PR은 `mlxcel_core`에 회전과 manifest 모듈을 추가하고, packed matmul 주위에서 회전을 적용하는 `UnifiedLinear` / `UnifiedEmbedding` 변형 두 개, text-only(schema 1)와 비전-언어(schema 2) 팩 레이아웃에 대한 로더 및 감지 연결, 테스트 스위트를 더한다. 기존 모델에는 의도적으로 무영향이다. 기존 Qwen3.5 체크포인트에서 teacher-forced logit trace를 변경 전 바이너리와 비교해 1024개 위치 중 0개가 불일치했고, 실제 2B 팩은 일관된 텍스트를 생성하고 이미지 프롬프트에 답하며 greedy raw-prompt 완성에서 공개된 `mlx-vlm`과 일치했다.

## 1. 문제 정의

### 1.1 배경

Prism은 Ternary Bonsai 2 체크포인트를 회전된 2-bit 포맷으로 배포한다. 텐서는 group size 128의 평범한 MLX 2-bit affine 가중치이지만, 각 packed projection의 입력 축이 양자화 전에 signed blockwise Hadamard 행렬로 곱해져 있다. 추론 시에는 양자화 matmul 전에 활성값에 같은 회전을 적용해야 하고, 회전된 기저에 행이 저장된 입력 임베딩 테이블은 lookup 이후 역회전해야 한다. 업스트림 `mlx-lm`(ml-explore/mlx-lm#1941)과 `mlx-vlm`(Blaizzy/mlx-vlm#2293)이 이를 구현하며, 이슈 #2378이 text 레이아웃과 VLM 레이아웃을 함께 다룬다.

### 1.2 기존 문제점

- **감지 분기 없음**: `qwen3_5`는 가중치 probing으로 text와 VLM을 구분하며(`src/models/detection.rs:871`), `prism_hadamard_qwen35`에 대한 분기가 없었다.
- **회전 레이어 타입 없음**: `UnifiedLinear`에는 `Quantized`와 `Regular`만 있었다. 워크스페이스의 약 21개 지점이 `UnifiedLinear::Quantized`를 직접 분해하므로(fused QKV, MLA absorb, MoE stacking, 컴파일 MLP, 비전 진단), 변형 추가는 여러 모듈에 걸친 변경이다.
- **조용한 오답 위험**: 회전된 plane을 일반 affine으로 읽으면 오류 없이 로드되고 잘못된 출력을 낸다. 업스트림 자체 테스트는 sign을 무시할 때 logit 오차가 0.17%에서 133%로 커진다고 보고한다. 따라서 모든 불일치는 조용한 fallback이 아니라 이름이 붙은 로드 오류여야 한다.
- **회전은 한 곳에만**: f32 캐스팅과 sign 배치(정방향 변환 전에 sign을 곱하고, 역방향은 변환 후에 곱함)가 업스트림과 정확히 같아야 수치가 어긋나지 않는다.

### 1.3 위험성 평가

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| 회전 plane이 오류 없이 일반 affine으로 로드됨 | 높음(조용한 오답) | 명시적 검사가 없으면 높음 |
| 새 `UnifiedLinear` 변형이 exhaustive match나 fused fast path를 깨뜨림 | 높음(컴파일 실패 또는 회전 없는 fast path) | 중간 |
| 새 변형 등록이 기존 모델을 교란함 | 높음(무관한 family 회귀) | 낮지만 반드시 증명해야 함 |
| tensor/pipeline parallelism이 sign을 잘못 샤딩함 | 높음(랭크별 잘못된 기저) | 처리하지 않으면 중간 |

## 2. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 28개 |
| 추가 라인 | +1685 |
| 삭제 라인 | -37 |
| 추가 테스트 | `prism_hadamard_tests.rs`에 신규 테스트 12개 |

### 영역별 변경

| 영역 | 파일 | 요약 |
|------|------|------|
| 코어 회전과 manifest | `src/lib/mlxcel-core/src/hadamard.rs`(신규), `lib.rs` | manifest 파싱/검증, `prism_hadamard_rotate`, thread-local staging scope, sign 및 폭 검증 |
| 코어 레이어 | `layers.rs`, `mla/absorb.rs` | `UnifiedLinear::HadamardQuantized`, `UnifiedEmbedding::HadamardQuantized`, `forward`의 회전, `dequantized_weight`, fused 소비자 opt-out |
| 로딩과 감지 | `qwen3_5.rs`, `loading/vlm_qwen.rs`, `loading/special.rs`, `detection.rs`, `models/mod.rs` | tied output 정규화, staged 생성, adapter/VLM 경로, schema 기반 라우팅 |
| 병렬 처리 가드 | `distributed/tensor_parallel/llama_runtime.rs`, `qwen3_5.rs`(stage 모델) | sign을 샤딩할 수 없는 경로를 이름 있는 오류로 거부 |
| exhaustive match 갱신 | `decision/clef.rs`, `vision/encoders/qwen3_vl.rs`, `vision/encoders/qwen2_5_vl.rs`, `vision/dense/sam3/linear.rs`, `models/{ernie4_5_moe,lfm2_embedding_head,lille_130m_shapes,nemotron_h,talkie_shapes}.rs`, drafter 파일 | match를 exhaustive하게 유지하고, 회전을 무시할 fast path는 fallback 또는 거부 |
| 테스트와 문서 | `prism_hadamard_tests.rs`(신규), `docs/supported-models.md` | 회전 왕복, 회전 linear 대 dense 비교, block-0, manifest/sign 위반, tied head, 감지, scope, sidecar |

## 3. 기술적 선택과 그 이유

### 3.1 Qwen3.5 전용 enum이 아니라 세 번째 `UnifiedLinear` / `UnifiedEmbedding` 변형

회전은 `qwen3_5.rs`의 모든 packed projection과 tied 임베딩에 도달해야 한다. Qwen3.5 전용 linear enum을 두면 4200줄 파일의 수십 개 필드 타입을 한 family 때문에 바꿔야 하고, 모든 로더와 fast path가 이미 소비하는 공유 레이어 타입에서 벗어난다. `HadamardQuantized { weight, block, signs }`를 추가하면 변경이 레이어 경계에 머문다. 로더가 manifest에서 경로를 claim해 변형을 만들고, `qwen3_5.rs`의 projection 호출 지점은 하나도 바뀌지 않는다.

대가는 워크스페이스의 모든 exhaustive `UnifiedLinear` / `UnifiedEmbedding` match에 arm을 추가해야 한다는 점이며, 이 PR은 전부 갱신한다. packed triple을 `quantized_matmul`로 넘기려고 `Quantized`를 분해하는 fused 소비자(fused QKV, MLA absorption, MoE stacking, 컴파일 MLP, decision head)는 `quantized_weight()` / `as_quantized_weight()` / fused-QKV probe에서 `None`을 돌려받아 회전을 적용하는 일반 `forward`로 내려간다. 여기서 `Some`을 돌려주면 회전이 빠지고 잘못된 기저로 조용히 디코딩된다.

### 3.2 manifest를 호출 지점마다 넘기지 않고 thread-local staged scope 사용

로더에는 manifest가 있지만 레이어 생성자는 모델 생성 깊숙이 있고 다른 family와 공유된다. `hadamard::stage(&manifest)`가 RAII scope를 push하고, `UnifiedLinear::from_weights`와 `UnifiedEmbedding::from_weights`가 가장 안쪽 scope에만 `claim(prefix, kind)`를 호출한다. `HadamardScope::finish()`는 packed 레이어가 하나도 claim하지 않은 manifest 경로를 모두 열거하며 로드를 실패시키고, 생성이 중간에 반환되면 `Drop`이 scope를 조용히 pop하므로 실패한 로드가 다음 로드에 오래된 claim을 남기지 않는다. 이 방식은 모델 파일을 바꾸지 않으면서, manifest가 linear나 embedding이 아닌 모듈을 가리키는 경우를 조용한 미회전 레이어가 아니라 로드 오류로 만든다.

### 3.3 회전은 `ops::wht_scaled` 위에서 한 번만, 업스트림 sign 배치 그대로

`prism_hadamard_rotate(x, block, signs, inverse)`는 f32로 캐스팅하고, 정방향이면 변환 전에 `signs`를 곱하고 역방향이면 변환 후에 곱한 뒤, `[-1, block]`으로 reshape하여 `scale = 1/sqrt(block)`로 `wht_scaled`를 실행하고, 다시 reshape 후 입력 dtype으로 캐스팅한다. `block == 0`은 복사본을 돌려준다. sign 배치는 업스트림과 정확히 같다. 정방향은 `H diag(signs) x`, 역방향은 `H^{-1} y` 후 `signs`를 곱하며, 정규화 Hadamard 행렬이 대칭이고 직교이므로 두 방향이 일관된다. tied head도 같은 변환을 반대 방향으로 읽으므로 head와 임베딩 역회전이 서로 맞는다.

### 3.4 claim되었지만 packed가 아닌 경로와 종류 불일치는 이름 있는 오류, 일반 affine fallback 금지

두 생성자 모두 `scales` 존재 여부로 분기를 정하기 전에 manifest 레코드를 claim한다. manifest가 packed가 아닌 경로를 가리키면 생성자가 dense 레이어를 회전된 행으로 만들지 않고 오류를 낸다. claim된 packed linear에 `bias`, `global_scale` sidecar, 또는 runtime LoRA 항이 있으면 거부한다. 회전된 `forward`는 앞의 둘을 적용하지 않고, 회전은 lookup이 LoRA를 적용하는 방식과 교환되지 않기 때문이다. `block > 0`은 정확히 입력 폭 길이의 f32 sign 벡터를 요구하며 원소는 -1 또는 +1이어야 한다(NaN은 제곱이 1과 같지 않아 실패). 폭은 128 원소 양자화 그룹의 배수여야 하고, block이 0이 아니면 block으로 나누어져야 한다. `rotation_signs()`는 `block > 0`이면 `signs`가 `Some`이라는 불변식을 한 곳에 모은다. 이를 어긴 수작업 변형은 회전을 조용히 건너뛰지 않고 명확한 메시지로 panic한다.

### 3.5 tied head 의미

팩은 `tied_output: true`를 설정하며, 세 로더 모두 파싱된 text config에서 `tie_word_embeddings: true`를 강제한다(text config에 키가 없으면 top-level 값을 상속). 임베딩 lookup은 선택된 행을 dequantize하고 float16으로 캐스팅한 뒤 역회전한다. tied head에 쓰이는 `UnifiedEmbedding::as_linear`는 입력을 정방향 회전한 뒤 packed matmul을 수행한다. `dequantized_weight()`는 유효 dense 행렬을 돌려주며, linear의 경우 행에 역회전을 적용한 `W H diag(signs)`로 정방향 경로가 계산하는 값과 같다.

### 3.6 감지를 위한 schema 분리와 명시적 fallback

`manifest_from_config`는 `model_type == prism_hadamard_qwen35`일 때만 동작한다. 단독 `schema_version`은 의도적으로 트리거가 아니어서, 향후 이 키를 우연히 담은 비-Prism Qwen3.5 config가 로드에 실패하지 않는다. `schema_version`이 없으면 2로 간주하며(업스트림 mlx-lm과 동일), 1 또는 2여야 한다. 감지는 schema 1을 text 모델(`ModelType::Qwen35`), schema 2를 VLM(`ModelType::Qwen35VLM`)으로 라우팅하고, schema가 없으면 기존 vision-weight probe로 fallback한다. 검증은 schema 1에 `tensor_namespace` `mlx-lm-text`, schema 2에 `mlx-vlm-qwen3_5`를 요구하고, `gdn_activation_layout: grouped`와 (schema 2) `base_model_type: qwen3_5`를 요구한다. layout과 base 필드가 존재하되 타입이 틀리면 기본값으로 넘기지 않고 이름 있는 오류로 처리한다.

### 3.7 회전을 지킬 수 없는 경로의 명시적 거부

tensor parallelism과 pipeline-parallel stage는 Prism 팩을 이름 있는 오류로 거부한다. sign 벡터는 샤딩되지 않고, pipeline stage는 manifest의 일부만 claim하므로 랭크별/단계별 회전은 잘못된 기저로 디코딩된다. 이를 오류로 만들어 분산 로드가 조용히 잘못된 출력을 내지 않게 한다. `loading/special.rs`의 adapter 로드는 이제 manifest를 파싱하고 `from_weights_with_hadamard`로 생성하여, 이전에 회전되지 않은 plane을 읽던 경로를 막는다.

## 4. 구현 상세

### 4.1 코어 모듈(`src/lib/mlxcel-core/src/hadamard.rs`)

- `manifest_from_config(config) -> Result<Option<HadamardManifest>, String>`이 팩 계약을 검증하고 비-Prism config에는 `Ok(None)`을 돌려준다.
- `stage(&manifest)`, `HadamardScope::finish()`, `claim(prefix, kind)`가 RAII scope를 구현한다.
- `load_signs(weights, prefix, block, in_features)`가 dtype, shape, -1/+1 제약을 검증한다.
- `prism_hadamard_rotate(x, block, signs, inverse)`가 유일한 회전 구현이다.

### 4.2 회전 레이어(`src/lib/mlxcel-core/src/layers.rs`)

linear의 `forward`는 입력을 정방향 회전한 뒤 null bias 포인터와 packed plane으로 `ffi::quantized_linear_forward`를 호출하며, global-scale, dense-bias, prefill dense-GEMM 경로를 의도적으로 건너뛴다. embedding 변형은 `QuantizedEmbedding`에 `block`과 선택적 `signs`를 더해 보관한다. `check_input_width`, `is_quantized`, `weight`, `clone_shared`, 메타데이터 헬퍼는 `Quantized`처럼 packed plane을 읽고, `set_lora_named`와 `select_lora(Some(..))`는 변형을 거부하며, `has_active_runtime_lora`는 로드 시 LoRA 항을 이미 거부했으므로 `false`다.

### 4.3 로더와 감지

`Qwen35Model::load_impl`과 VLM 로더 `load_qwen3_5_vlm_with_variant`는 강제 tied output이 파싱된 config에 반영되도록 text config보다 먼저 top-level manifest를 파싱하고, 생성 구간에 정확히 scope를 stage한 뒤, manifest 경로가 하나라도 claim되지 않으면 로드를 실패시킨다. Qwen3.5 pipeline stage 모델과 tensor-parallel Qwen3.5 런타임은 Prism 팩을 거부한다.

### 4.4 exhaustive match 갱신

`mla/absorb.rs`는 회전된 `kv_b_proj`에 오류를 낸다(absorption identity가 회전을 전달하지 않음). `vision/encoders/qwen3_vl.rs`는 IREE host-dequant 제어에서 오류를 내고, `vision/encoders/qwen2_5_vl.rs`는 global scale도 bias도 받지 않는다(이미 `dequantized_weight()`를 쓴 matmul이므로). `decision/clef.rs`는 회전된 `lm_head`에 대해 회전된 기저의 행을 gather하지 않고 거부한다. 나머지 모델/비전 파일은 match를 exhaustive하게 유지하려고 arm만 추가한다.

## 5. 검증

### 5.1 실제로 실행한 검증

아래 내용은 모두 PR 본문에 보고되었다.

| 검사 | 결과 |
|------|------|
| `cargo check --lib --tests`(워크스페이스와 `mlxcel-core`) | 통과 |
| `cargo test --lib models::prism_hadamard` | 12개 통과 |
| `cargo test --lib models::qwen3_5` | 58개 통과, 22개 무시(기존 무시) |
| `cargo clippy --lib --tests -- -D warnings` | 통과 |
| `cargo fmt --check` | 통과 |
| 실제 체크포인트 로드 `mlx-community/Ternary-Bonsai-2-2B-2bit`(1.1 GB, schema 2, manifest 151 레코드) | 0.17초에 로드, 상주 0.50 GB |
| 2B 팩에서 `mlxcel generate --temp 0 --show-reasoning` | 243 tok/s로 일관된 추론 생성 |
| 같은 모델 `--image`, Qwen3.5 VLM 경로 | 주황-빨강 사각형을 정확히 설명 |
| 공개 `mlx-vlm`(mlx 0.32.5)과 greedy 일치, raw prompt 64 토큰 | CLI 끝 개행을 제외하고 동일 |
| 무영향성: `models/qwen3.5-4b-4bit`에서 teacher-forced logit trace(4 chunk x 256 위치), 변경 전 `main`과 비교 | 1024개 중 0개 불일치, logit delta 0.0000, perplexity 동일 |
| sign 무시 음성 대조 | 151개 sign 벡터를 전부 1로 바꾸면 greedy 프롬프트가 비일관 출력이 됨 |
| `mlxcel-server` text 및 `image_url`, `/v1/chat/completions` | 둘 다 올바른 콘텐츠 반환 |

단위 테스트는 회전 왕복(역변환이 항등이고 norm 보존), 같은 packed plane으로 만든 dense matmul과 회전 linear 비교, `block == 0` 경로, tied head(lookup 및 projection), 각 manifest/sign 위반, schema-1/schema-2/schema 없음 감지, scope를 통한 미claim 경로, `dequantized_weight`가 역회전과 같음, bias와 global scale, runtime LoRA 거부를 다룬다.

### 5.2 검증하지 못한 것

- 27B 팩(`prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`). 하드웨어가 없었다.
- 실제 schema-1(text-only) 팩. 공개된 것이 없어 schema 1은 synthetic manifest 테스트와 감지 테스트로만 다룬다.
- `xla-diagnostics`와 `xla-diagnostics-cpu` feature 빌드. 이 환경에서 빌드할 수 없어 새 arm 두 개는 코드 검토로만 확인했다.
- 무영향성 trace는 이슈가 지목한 `mlx-community/Qwen3.5-2B-MLX-8bit` 대신 로컬 `models/qwen3.5-4b-4bit` 체크포인트를 사용했다(전자는 스토어에 없음).
- 채팅 템플릿 parity: mlxcel은 팩 템플릿을 thinking 활성으로 렌더링하지만 `mlx_vlm.prompt_utils.apply_chat_template`은 그렇게 하지 않아, 이 비교는 산술이 아니라 프롬프트 구성에서 달라진다. 통제된 비교는 raw-prompt 쪽이다.

## 6. 학습 포인트

### 6.1 입력 축에 접힌 회전 양자화

Ternary 계열 양자화는 활성값과 가중치를 이상치가 퍼지는 기저로 회전한 뒤 그 기저에서 양자화하면 품질을 높일 수 있다. 이 팩은 회전을 projection의 입력 축에 접어 넣으므로 저장된 가중치는 `W H diag(signs)`이고, 추론은 `(W H diag(signs)) x`를 계산하되 `x`를 먼저 회전해야 한다. 정상적으로 dequantize해서 곱하면 안 된다. 같은 변환이 코드베이스에서 반대 방향으로 두 번 나타난다. packed matmul 전 활성값에는 정방향, 테이블 자체가 회전된 기저에 있으므로 임베딩 행에는 역방향이다.

### 6.2 sign이 결과를 좌우하는 이유

Walsh-Hadamard 변환만으로는 충분하지 않고, 모듈별 sign 벡터가 각 블록을 무작위화하여 양자화 오차를 한 곳에 몰리지 않게 퍼뜨린다. 151개 sign 벡터를 전부 1로 바꾸자 일관된 완성이 비일관 출력이 된 음성 대조가 구체적 증거다. 그래서 누락되거나 잘못된 sign 벡터를 무시하는 것은 미관 문제가 아니라 정확성 버그이며, 로드가 `block > 0` 모듈에 유효한 f32 `[-1, +1]` 벡터를 요구하는 이유다.

### 6.3 stage되고 claim되는 생성 상태

thread-local RAII scope를 쓰면 로더가 시그니처나 모델 파일을 바꾸지 않고 공유 생성자에 구성을 전달할 수 있다. 중요한 부분은 `finish()`와 `Drop`의 분리다. `finish()`는 stage된 모든 레코드가 claim되었는지 검사하고, `Drop`은 실패한 생성이 조기 반환하면 scope를 조용히 버린다. 이 구분 덕분에 실패한 로드가 다음 로드를 오염시키지 않고, "어떤 레이어도 claim하지 않은 manifest 경로"가 이름 있는 오류가 된다.

## 7. 후속 조치

### 완료 필요

- [ ] 리뷰 후 병합. 현재 PR은 draft 상태다.
- [ ] 실제 schema-1 text-only 팩이 공개되면 검증.
- [ ] 27B 팩을 감당할 수 있는 하드웨어에서 검증.
- [ ] `xla-diagnostics` feature를 지원 환경에서 빌드하고 새 arm 두 개를 실행.

### 향후 개선 사항

- 프롬프트 구성이 업스트림과 정렬되면 채팅 템플릿 호출까지 parity 검사를 확장.
- 이 팩에 tensor/pipeline parallelism이 필요해지면 sign 벡터와 단계별 manifest를 샤딩하여 병렬 경로가 거부 대신 회전을 지키게 한다.

## 부록: 관련 자료

- 이슈 #2378: Prism Hadamard Qwen3.5 지원 추가.
- 업스트림 `mlx-lm` `prism_hadamard_qwen35.py`(ml-explore/mlx-lm#1941).
- 업스트림 `mlx-vlm/models/prism_hadamard_qwen35`(Blaizzy/mlx-vlm#2293).
- `src/lib/mlxcel-core/src/hadamard.rs`, `src/lib/mlxcel-core/src/layers.rs`, `src/models/qwen3_5.rs`, `src/models/detection.rs`, `src/models/prism_hadamard_tests.rs`.
