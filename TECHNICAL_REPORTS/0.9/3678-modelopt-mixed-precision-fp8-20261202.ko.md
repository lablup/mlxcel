# 기술 리포트: PR #3678 - feat: load ModelOpt MIXED_PRECISION FP8 layers as mxfp8

**작성일**: 2026-12-02
**상태**: 검토 중 (open PR, #3201 close 예정)
**언어**: Rust, Markdown
**위험도**: 중간

---

## 요약

NVIDIA의 ModelOpt `MIXED_PRECISION` export는 일부 linear를 NVFP4로, 나머지를 per-tensor FP8로 저장하며, mlxcel은 기존에 첫 attention projection에 도달하기 전에 FP8 항목을 거부했다. 이 PR은 FP8 layer를 분류하고, 공유 E4M3 decoder로 device에서 각 텐서를 재구성한 뒤 MLX-native `mxfp8`로 requantize한다. NVFP4 layer는 기존 triplet repack을 그대로 유지한다. 또한 `UnifiedLinear::from_weights`가 bias-free plane의 block-float layout을 packed width와 scale group의 비율로 추론하도록 하여, mixed export가 선언하는 단일 `group_size` / `bits` 쌍이 서로 다른 algorithm을 쓰는 plane들에 하나의 algorithm을 강제하지 않게 했다.

이 변경은 FP8 절반에서 정확하며 독립 numpy OCP E4M3 decode와 대조해 검증했다. 다만 이것만으로 검증 체크포인트의 기본 end-to-end 실행이 정상화되지는 않는다. 기존의 기본 NVFP4 transcode 경로가 해당 체크포인트 자체 plane에서 MLX Metal `nvfp4` `quantized_matmul`의 `inf`를 반환하기 때문이다. 정상 동작 실행에는 dense-native NVFP4 repack flag가 필요했고, overflow는 별도 수정이 필요하다.

---

## 1. 문제 정의

### 1.1 배경

ModelOpt `MIXED_PRECISION`은 per-layer format을 `config_groups`가 아니라 `quantized_layers`에 기록한다. NVFP4 항목은 기존 repack이 이미 처리하는 `{weight, weight_scale, weight_scale_2}` triplet을 저장한다. FP8 항목은 full `[out, in]` shape의 E4M3 code, 텐서 전체에 하나인 f32 scalar `weight_scale`, 하나의 `input_scale`을 저장하며 `weight_scale_2`가 없다. NVIDIA의 자체 `*NVFP4*` Hub release 대부분이 이 mixed layout을 쓰며, `nvidia/Qwen3.6-35B-A3B-NVFP4`(FP8 130개, NVFP4 161개 항목)와 검증에 사용한 `PhaniPendela/Qwen3.5-4B-W4A16-NVFP4`(FP8 104개, NVFP4 97개 linear)가 여기 해당한다.

### 1.2 기존 문제점

- **Detector가 FP8을 거부**: `is_modelopt_nvfp4`는 `NVFP4` / `W4A16_NVFP4`만 받아들였고(#3437 이후 `MXFP8` 추가), `{"quant_algo": "FP8"}` 항목이 하나라도 있으면 mixed declaration 전체를 load할 수 없었다.
- **Per-tensor FP8 경로 부재**: vendor FP8 경로는 128x128 block scale을 기대하고, compressed-tensors 경로는 `strategy: "tensor"`를 의도적으로 거부했다. 실제 weight는 `e4m3(byte) * weight_scale`인데 이 scalar를 적용하는 경로가 없었다.
- **Export 전체에 하나인 선언 쌍**: ModelOpt export는 흔히 `group_size` / `bits` 쌍을 하나만 선언하거나 아예 선언하지 않는다. FP8 절반이 `mxfp8`(group 32, 8 bits)이 되고 NVFP4 plane은 group 16, 4 bits로 남으면, 선언 쌍을 신뢰하는 loader가 한 plane을 다른 plane의 algorithm으로 읽는다. 첫 attention projection에서 보이던 "Unsupported packed weight" 실패가 이것이다.
- **한 경로에서 declaration이 유실됨**: `sanitize.rs`의 `hf_quant_config.json` 재작성은 평범한 NVFP4 declaration을 합성하면서 `quantized_layers`를 버렸다. 그래서 mixed 체크포인트가 일반 NVFP4로 읽히고 per-layer pre-pass가 실행되지 않았다.

### 1.3 위험성 평가

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| FP8 byte가 decode되지 않은 채 forward pass에 도달해 유창하지만 틀린 출력 생성 | 높음 | 이 PR 이후 낮음; layout 일치와 scalar 검사가 이름을 밝혀 실패 |
| Mixed export의 plane을 잘못된 block-float algorithm으로 읽음 | 높음 | 낮음; shape-ratio 추론은 `SwitchLinear`가 이미 쓰는 규칙 |
| 재구성으로 load peak 메모리 증가 | 중간 | 낮음; 텐서 하나씩 처리하고 quantization 전에 원본 byte와 scale을 버림 |
| 검증 체크포인트에서 기본 NVFP4 경로를 계속 사용할 수 없음 | 높음 | 별도 overflow 수정 전까지 확실 |
| `mxfp8` native가 없는 backend에서 첫 forward pass 중 abort | 중간 | 낮음; 변환 전에 capability table을 조회 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

이 변경은 체크포인트 텐서와 JSON declaration을 파싱한다. 네트워크, 인증, 명령 실행 표면은 추가하지 않는다. 재구성 helper는 선언된 layout과 shape가 맞지 않는 scale을 broadcast하지 않고 거부한다. `tensor` scale은 정확히 한 element여야 하고, channel 또는 block scale은 기존 shape 검사를 유지한다. 이는 정확성 guard이며, 잘못 pair된 scale을 조용히 broadcast하면 오류 없이 틀린 logit이 나오기 때문이다. 로그는 layer entry 수, 변환한 텐서 수, 경과 millisecond만 기록하고 weight 값은 남기지 않는다.

### 2.2 성능 관점

FP8 절반은 weight당 8 bit를 유지한다. 거부된 선택지 (a)인 bf16 decode는 이 절반의 weight 메모리를 두 배로 만든다. 재구성은 텐서 하나씩 수행한다. `requantize_fp8_layers`는 weight map에서 raw E4M3 텐서와 scale을 제거하고, f32로 재구성한 뒤 원본을 drop하며, packed plane과 scale을 quantize하고 eval한 뒤 다음 텐서로 넘어간다. 따라서 peak에는 네 가지 표현이 모두 아니라 재구성과 packed 결과만 남는다. 변환 대상은 기존 FP8 경로가 이미 사용하고 forward pass가 native로 실행하는 MLX `mxfp8`이다. PR에는 throughput 측정이 없으며, load 시점의 `tracing::info`는 entry 수, 텐서 수, 경과 시간만 보고한다.

### 2.3 호환성/의존성 관점

- **호환성 파괴**: CLI 또는 server API에는 없음.
- **신규 의존성**: 없음.
- **동작 변경**: compressed-tensors `strategy: "tensor"`가 거부 대신 허용된다. `UnifiedLinear::from_weights`는 uint8 scale을 가진 bias-free plane에서 caller가 선언한 쌍보다 shape 비율을 우선한다. Floating-point scale을 쓰는 affine plane은 ratio helper가 `None`을 반환하므로 영향받지 않는다.
- **Backend gate**: 모든 FP8 경로가 `GpuBackendKind::quant_mode_support(QuantMode::Mxfp8)`를 읽는 `require_native_mxfp8`를 호출한다. 현재 Metal, CUDA, ROCm, CPU-only 경로 모두 `Native`이므로 결과는 바뀌지 않는다. 대신 미래 backend가 `ConvertTo` 또는 `Unsupported`를 보고하면 첫 forward pass가 아니라 load 시점에 backend 이름을 밝혀 실패한다.

### 2.4 코드 품질 관점

Per-tensor 재구성과 `mxfp8` requantization을 ModelOpt 경로에 복사하지 않고 공유 helper(`reconstruct_tensor_fp8_tensor`, `quantize_reconstructed_fp8_to_mxfp8`)로 추출하여, compressed-tensors와 ModelOpt 경로가 target layout, no-biases guard, per-tensor `eval`의 정의를 하나만 갖게 했다. 테스트 파일도 함께 늘었다. 새 test function 5개, 새 per-tensor fixture arm, `FP8`이 거부 집합에서 허용 집합으로 이동한 데 따른 기대값 갱신이 포함된다.

---

## 3. 기술적 선택과 그 이유

### 3.1 FP8을 bf16도 NVFP4도 아닌 mxfp8로 requantize

**컨텍스트:**
FP8 절반을 MLX가 실행할 수 있는 표현으로 바꿔야 했다. issue는 (a) 체크포인트의 float dtype으로 decode, (b) `mxfp8`로 requantize 두 가지를 제시했다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| (a) bf16으로 decode | 정확하고 단순 | FP8 절반의 weight 메모리가 두 배; tree가 compressed-tensors FP8에서 이미 이 방식을 거부 |
| NVFP4로 requantize | Blackwell 처리량을 위한 단일 4-bit format | attention projection의 mantissa를 3 bit에서 1 bit로 떨어뜨려 NVIDIA의 format 선택을 되돌림 |
| **선택: (b) mxfp8로 requantize** | 8-bit tensor-core format과 e4m3 mantissa 유지; e8m0 block scaling은 power-of-two rescale; 기존 경로와 측정된 오차 bound 재사용; 메모리 두 배 아님 | per-tensor scale이 `mxfp8`의 per-block E8M0 exponent에 정확히 대응하지 않음; 손실은 제한적이며 측정 가능 |

**선택 이유:**
`mxfp8`는 tree의 두 FP8 경로가 이미 사용하는 target이므로, 새 경로가 그 decoder, 오차 bound, forward 동작을 공유한다. NVFP4는 NVIDIA가 attention에 선택한 mantissa를 버리므로 제외했다. bf16은 메모리 때문에 제외했다. 체크포인트를 8 bit로 배포하는 의미가 사라지기 때문이다.

**트레이드오프:**
재구성은 lossless가 아니다. Block maximum을 최상위 E4M3 step에 매핑하므로 각 값은 32-element group 안에서 최대 half E4M3 step만큼 이동한다. 이 손실은 7장에서 독립 reference와 대조해 측정한다.

### 3.2 설정 path가 아니라 layout으로 FP8 텐서 찾기

**컨텍스트:**
Declaration은 layer path를 나열하지만 config path가 항상 텐서 이름은 아니다. MoE export는 expert 그룹 전체(`nvidia/Qwen3.6-35B-A3B-NVFP4`에서는 expert 256개)에 대해 `experts` 항목을 하나만 나열하고, VLM loader는 파일과 weight map 사이에서 key를 rename한다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| `plan.fp8` path를 순회하며 텐서 조회 | 단순 | per-expert 확장과 rename된 VLM key를 놓침; 텐서가 없는 path의 의미가 모호 |
| **선택: weight map에서 FP8 layout을 scan** | per-expert 항목과 rename된 key를 모두 포함; 구조상 MXFP8, NVFP4와 겹치지 않음 | Declaration은 format 존재만 알려주므로 layout predicate가 실질 계약이 됨 |

**선택 이유:**
이 declaration에서 FP8 텐서는 정확히 `uint8` weight, `uint8`이 아닌 scalar `weight_scale`, 그리고 `weight_scale_2` 부재라는 조건을 만족한다. NVFP4 triplet은 `weight_scale_2`를 갖고, MXFP8 layer는 2-D E8M0 byte plane을 갖는다. 기존 FP8 경로도 같은 `weight_scale_2` 불변식으로 두 layout을 분리한다. 조건에 맞는 텐서가 decode되지 않으면 raw byte 상태로 모델에 도달하지 않고 load가 실패한다.

**트레이드오프:**
Layout predicate를 format과 계속 맞춰야 한다. 테스트는 구성한 FP8 plane, 그리고 그 옆의 MXFP8과 NVFP4 shape로 이를 고정한다.

### 3.3 Packed width와 scale group 비율로 plane의 block-float layout 추론

**컨텍스트:**
MLX는 행마다 `bits * in / 32` word를 pack하고 `in / group_size` scale을 저장한다. 따라서 `words / groups = bits * group_size / 32`이다. 실행 가능한 bias-free mode 세 가지의 비율은 서로 다르다. NVFP4(4-bit, group 16)는 2, MXFP4(4-bit, group 32)는 4, MXFP8(8-bit, group 32)는 8이다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| 모든 family loader에 per-layer mode를 전달 | 명시적 | 각 family config reader가 mixed-precision map을 알아야 함; VLM과 MoE 경로마다 별도 배선 필요 |
| **선택: `UnifiedLinear::from_weights`에서 plane shape로 추론** | 공유 규칙 하나; `UnifiedLinear`를 만드는 모든 family에 적용; `SwitchLinear`가 expert plane에 쓰던 방식과 동일 | 선언보다 shape를 신뢰하므로 비율이 mode를 유일하게 식별할 때만 안전 |

**선택 이유:**
`SwitchLinear`가 expert plane에 적용하는 규칙을 dense projection으로 올린 것이다. FP8 절반이 `mxfp8`가 되고 이웃이 NVFP4가 된 뒤에도 family별 변경 없이 각 layer를 자기 algorithm에 유지한다.

**트레이드오프:**
Bias-free plane에서 선언 쌍과 shape가 어긋나면 이제 shape가 우선한다. 이는 의도된 동작이며 MLX가 plane을 저장하는 방식과 일치한다. 실행 가능한 mode가 없는 비율이나 floating-point affine scale은 기존 선언 쌍 추론으로 fallback한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
Before
  hf_quant_config.json -> modelopt_quantization_config (quantized_layers 유실)
      -> is_modelopt_nvfp4 (FP8 거부) -> NVFP4 triplet repack만 수행

After
  hf_quant_config.json -> modelopt_quantization_config (quantized_layers 전달)
      -> is_modelopt_nvfp4 -> mixed_precision_layers
              |-> NVFP4 항목: 기존 triplet repack (sanitize.rs, 변경 없음)
              |-> MXFP8 항목: byte view로 mxfp8 (raon1_mini opt-in, 변경 없음)
              `-> FP8 항목: layout scan -> E4M3 decode * scalar scale
                                -> mxfp8로 quantize (텐서당 eval 1회)
  UnifiedLinear::from_weights -> infer_plane_block_float_layout (words/groups)
                                -> from_weights_with_mode(nvfp4 | mxfp4 | mxfp8)
```

### 4.2 주요 코드 변경

**파일: `src/models/modelopt_mixed_precision.rs`**

`mixed_precision_layers`가 전체 classifier로서 `mixed_precision_mxfp8_layers`를 대체하고 `MixedPrecisionLayers { nvfp4, mxfp8, fp8 }`를 반환한다. Group 16의 `NVFP4` / `W4A16_NVFP4`, group 32의 `MXFP8`, group 1(또는 group 미선언)의 `FP8`을 허용하고, NVFP4 layer가 최소 하나 있어야 하며, 그 밖의 algorithm(예: `W4A8_NVFP4_FP8`)은 계속 이름을 밝혀 오류를 낸다. `repack_mixed_precision_mxfp8_layers`는 `repack_mixed_precision_layers`가 되어 기존 byte-preserving MXFP8 rewrite를 수행한 뒤 새 `requantize_fp8_layers`를 호출한다. FP8 pass는 실패 보고를 결정적으로 만들기 위해 prefix를 정렬하고, `require_native_mxfp8`를 확인한 뒤 텐서마다 `reconstruct_tensor_fp8_tensor`와 `quantize_reconstructed_fp8_to_mxfp8`를 호출하고, `weight_scale`과 `input_scale`을 제거하며 `.scales`를 삽입한다.

**파일: `src/models/fp8_ct.rs`**

`Fp8CtScaleLayout::Tensor`를 추가하고 `ct_weights_layout`에서 `strategy: "tensor"`를 허용하며, `reconstruct_tensor_fp8_tensor`를 추가한다. 이 함수는 E4M3 byte를 decode하고 정확히 한 element인 scale을 곱한다. 기존 inline quantize, no-biases 검사, `eval` 블록은 `quantize_reconstructed_fp8_to_mxfp8`로 추출되어 ModelOpt 경로와 공유된다.

**파일: `src/models/fp8_block.rs`**

`require_native_mxfp8(what)`를 추가한다. `QuantModeSupport::Native`는 `Ok`, `ConvertTo(target)`는 FP8 체크포인트용 변환이 구현되지 않았다는 이름 있는 오류, `Unsupported`는 이름 있는 오류로 매핑한다. Vendor block 경로와 compressed-tensors 경로가 변환 전에 이를 호출한다.

**파일: `src/lib/mlxcel-core/src/layers.rs`**

`infer_plane_block_float_layout`를 추가한다. 비율 2는 `("nvfp4", 16, 4)`, 4는 `("mxfp4", 32, 4)`, 8은 `("mxfp8", 32, 8)`을 반환하고, floating-point scale, degenerate shape, 실행 가능한 mode가 없는 비율에는 `None`을 반환한다. `UnifiedLinear::from_weights`는 bias-free plane에서 이를 먼저 조회하므로, shape가 algorithm을 식별할 때 caller의 선언 쌍이 더 이상 algorithm을 결정하지 않는다.

**파일: `src/models/sanitize.rs`**

`modelopt_quantization_config`가 `hf_quant_config.json`의 `quantized_layers`를 합성 declaration으로 복사한다. 이것이 없으면 mixed-precision detector가 일반 NVFP4 export를 보고 per-layer MXFP8 rewrite와 새 FP8 pass를 모두 건너뛰었다.

### 4.3 데이터 모델 변경

없음. 변경은 load 시점의 in-memory `WeightMap`에서 일어난다. FP8 텐서의 `{p}.weight`(uint8 E4M3)와 `{p}.weight_scale`(f32 scalar), `{p}.input_scale`이 `{p}.weight`(packed uint32)와 `{p}.scales`(uint8 E8M0)로 대체된다.

---

## 5. 학습 포인트

### 5.1 Block-float layout 산술

**개념:**
MLX는 bias-free quantized plane을 packed word와 byte scale plane으로 저장한다. 입력 `in`개인 행에 대해 `bits * in / 32`개의 32-bit word와 `in / group_size`개의 scale을 쓴다. 관측된 두 폭을 나누면 `bits * group_size / 32`가 된다.

**이 PR에서의 적용:**
비율은 NVFP4가 2, MXFP4가 4, MXFP8이 8이며, 이것이 MLX가 실행하는 유일한 bias-free mode이므로 config 조회 없이 plane을 식별한다. 테스트는 폭 256 plane을 세 가지로 만들어 세 비율과 `None` 두 경우를 모두 확인한다.

### 5.2 세 가지 FP8 표기, 하나의 target

**개념:**
같은 E4M3 byte가 세 가지 sidecar layout으로 나타난다. Vendor `fp8` block scale, compressed-tensors `float-quantized`의 channel/block/tensor scale, ModelOpt per-tensor scale이다. MLX에는 float8 dtype이 없으므로 세 경우 모두 `uint8`과 forward pass가 적용할 수 없는 scale로 도착한다.

**이 PR에서의 적용:**
세 경우 모두 device E4M3 lookup table로 재구성되어 `mxfp8`로 수렴한다. 새 코드는 네 번째 경로를 추가하지 않고 기존 decoder와 quantizer를 재사용한다.

### 5.3 Build feature보다 capability table

**개념:**
`GpuBackendKind::quant_mode_support`는 backend가 quantization mode를 실행할 수 있는지 답하는 유일한 장소다. Build feature로 결정하는 loader는 backend의 실제 지원과 어긋난다.

**이 PR에서의 적용:**
모든 FP8 경로가 table에 `mxfp8`를 묻는다. 현재 shipping backend에서는 no-op이지만, 미래의 미지원 backend를 forward pass abort 대신 backend 이름을 밝힌 load 시점 오류로 바꾼다.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 이 PR에서의 관련성 |
|--------|------|--------------------|
| NVFP4 | E2M1 4-bit float weight, group 16의 E4M3 block scale, per-tensor f32 scale | 모든 mixed-precision export의 나머지 절반; 기존 repack 유지 |
| MXFP8 | OCP microscaling format: E4M3 값, group 32의 E8M0 power-of-two block scale | 모든 FP8 경로의 변환 target |
| E4M3 | exponent 4 bit, mantissa 3 bit의 8-bit float | FP8 weight와 NVFP4 block scale의 code format |
| E8M0 | exponent만 있는 8-bit scale | MXFP8의 block multiplier; power-of-two rescale |
| `weight_scale_2` | NVFP4 triplet 옆의 ModelOpt per-tensor f32 scale | NVFP4, MXFP8, FP8 layout을 분리하는 key |
| Packed-width ratio | `bits * group_size / 32`, 관측값은 `words / groups` | Shape만으로 bias-free plane의 algorithm 식별 |

### 관련 기술/프레임워크

- **MLX**: array 및 quantization runtime, `quantize`, `quantized_matmul`, Metal/CUDA custom kernel 포함. https://github.com/ml-explore/mlx
- **mlx-lm / mlx-vlm**: weight naming과 quantization 관례의 reference loader. https://github.com/ml-explore/mlx-lm 및 https://github.com/Neywa-Labs/mlx-vlm
- **NVIDIA Model Optimizer**(구 TensorRT Model Optimizer): `hf_quant_config.json`과 `MIXED_PRECISION` declaration의 producer. https://github.com/NVIDIA/Model-Optimizer
- **OCP Microscaling Formats (MX) v1.0**: MXFP4, MXFP8, NVFP4의 배경 specification. https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf

### 관련 PR/이슈

- [lablup/mlxcel#3201](https://github.com/lablup/mlxcel/issues/3201): 요청과 option (b) 구현 결정. 이 PR이 close한다.
- [lablup/mlxcel#3437](https://github.com/lablup/mlxcel/issues/3437): `raon1_mini`용 byte-preserving MXFP8 rewrite를 추가한 선행 ModelOpt mixed-precision 작업.
- [lablup/mlxcel#1806](https://github.com/lablup/mlxcel/issues/1806): `require_native_mxfp8`가 조회하는 backend quantization capability table.
- [lablup/mlxcel#2351](https://github.com/lablup/mlxcel/issues/2351): `sanitize.rs`의 ModelOpt NVFP4 triplet repack.
- [lablup/mlxcel#3195](https://github.com/lablup/mlxcel/issues/3195) 및 [lablup/mlxcel#3196](https://github.com/lablup/mlxcel/pull/3196): per-expert NVFP4 tensor-scale stacking. 이미 merge되어 이 PR이 재사용한다.
- [lablup/mlxcel#2842](https://github.com/lablup/mlxcel/pull/2842): 이 PR이 decoder와 `mxfp8` target을 공유하는 compressed-tensors FP8 경로.
- [lablup/mlxcel#1807](https://github.com/lablup/mlxcel/issues/1807) 및 [lablup/mlxcel#1808](https://github.com/lablup/mlxcel/issues/1808): capability table에 기록된 ROCm `mxfp4` / `mxfp8` kernel evidence.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 10 |
| 추가 line | +619 |
| 삭제 line | -94 |
| 추가 test | test function 5개, 새 fixture arm, 기대값 갱신 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|-----|------|
| 기능 | 5 | FP8 분류, layout 기반 재구성, 공유 `mxfp8` quantizer, tensor-scale compressed-tensors 경로, per-plane layout 추론 |
| 정확성 | 2 | `weight_scale_2` 분리 불변식을 경로 판별자로 유지; broadcast 대신 scalar shape 거부 |
| Backend 정책 | 1 | 모든 FP8 경로에 capability table 기반 `require_native_mxfp8` 적용 |
| 테스트 | 4 파일 | FP8 및 layout 테스트 추가; detector 기대값을 거부에서 허용으로 이동 |

### 관련 커밋

| Hash | Type | Message |
|------|------|---------|
| `dfc6c895f` | feat | `feat(quant): load ModelOpt MIXED_PRECISION FP8 layers as mxfp8` |

---

## 8. 후속 조치

### 완료 필요

- [ ] **기본 Metal NVFP4 overflow를 별도 변경으로 수정한다.** 기본 ModelOpt NVFP4 transcode 경로가 `PhaniPendela/Qwen3.5-4B-W4A16-NVFP4`에서 activation 크기 `|x| <= 20`일 때 MLX Metal `nvfp4` `quantized_matmul`의 `inf`를 반환하며, 출력의 약 4분의 1이 해당한다. 로컬 debug build에서 FP8 절반을 우회해도 재현되므로 이 PR이 도입한 것도, 해결한 것도 아니다. 원인은 ModelOpt parameterization이다. 최대 448의 block scale과 약 1e-4의 per-tensor scale을 곱하는데, f16 kernel이 per-tensor scale을 적용하기 전에 곱한다. 후보 수정은 load 시 `weight_scale_2`를 block scale에 fold하거나 float32로 누적하는 것이다. 그 전까지 검증 실행에는 `MLXCEL_NVFP4_DENSE_REPACK=1 MLXCEL_NVFP4_NATIVE_REPACK=1`이 필요하다.
- [ ] NVFP4 overflow 수정으로 기본 경로가 사용 가능해지면 두 번째 family(예: MoE인 `nvidia/Qwen3.6-35B-A3B-NVFP4`)를 검증한다.

### 모니터링 필요

- Release 후 ModelOpt 체크포인트에서 `mxfp8` 또는 `Unsupported packed weight`를 지목하는 load 실패를 관찰한다. FP8 layer에 대해 `UnifiedLinear`를 만들지 않는 family config reader가 있으면 여기서 드러난다.
- Per-tensor 변환은 `entries`, `tensors`, `elapsed_ms`를 로그로 남긴다. `entries`가 `tensors`보다 훨씬 크면 layout scan과 declaration이 불일치한다는 뜻이다.

### 향후 개선 사항

- Capability table 결정을 공유 pre-pass로 모아 세 FP8 경로가 어긋나지 않게 한다.
- 다른 mixed-precision algorithm(`W4A8_NVFP4_FP8`, AWQ variant)이 지원될 경우 동일한 requantization helper를 재사용할 수 있는지 검토한다.

---

## 부록

### A. 테스트 결과

| 검사 | 결과 | 검증 방식 |
|------|------|-----------|
| 변경 module 대상 unit test | 71 passed, 추가로 `mxfp` runtime test 11개 | 구현 실행에서 보고됨; PR body에는 재기술되지 않음 |
| Core `layers::` module | 125 passed, 1 ignored | 구현 실행에서 보고됨; 저장된 `core-gate-3201.log`가 실행 중간에 끝나 최종 summary를 다시 읽을 수 없었음 |
| 독립 numpy OCP E4M3 reference | 텐서 7개, 78,643,200 element; half-E4M3-step bound 대비 최악 오차 0.901528; 전체 relative RMS 2.5209%; 최악 텐서 3.3041%; PASS | 이 리포트를 위해 `/tmp/val3201/compare.py`를 Apple M1 Ultra에서 4.9 GB 체크포인트에 다시 실행해 재검증; element 수가 저장된 `mxfp8` 출력 텐서 크기(f32 314,572,800 byte)와 정확히 일치 |
| End-to-end `mlxcel generate` | `MLXCEL_NVFP4_DENSE_REPACK=1 MLXCEL_NVFP4_NATIVE_REPACK=1`에서 정상 문장 생성; 기본 NVFP4 경로는 token 0으로 퇴화 | PR body의 주장; GPU와 4.9 GB 체크포인트가 필요해 이 리포트에서는 재실행하지 않음 |

독립 reference는 원본 E4M3 byte를 OCP 준수 table로 decode하고 Rust loader가 만든 `mxfp8` plane과 비교하므로, reference와 구현이 공유하는 정의는 E4M3 code table 하나뿐이다. 비교 대상은 layer 0 linear-attention projection과 layer 3 full-attention projection이다(텐서 7개: `in_proj_qkv`, `in_proj_z`, `out_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`).

### B. 성능 벤치마크

Throughput 또는 latency 측정은 포함되지 않는다. 변경은 load 시점 변환만 건드리고, forward pass는 기존과 같은 `mxfp8` 및 NVFP4 kernel을 사용한다. PR이 보고하는 것은 load 시점 동작이며 decode 속도가 아니다.

### C. 참고 자료

- Pull request: https://github.com/lablup/mlxcel/pull/3678
- Issue: https://github.com/lablup/mlxcel/issues/3201
- 검증 체크포인트: https://huggingface.co/PhaniPendela/Qwen3.5-4B-W4A16-NVFP4
- MLX quantization 구현: https://github.com/ml-explore/mlx/blob/main/python/mlx/nn/layers/quantized.py
- MLX-LM: https://github.com/ml-explore/mlx-lm
- MLX-VLM: https://github.com/Neywa-Labs/mlx-vlm
- NVIDIA Model Optimizer: https://github.com/NVIDIA/Model-Optimizer
