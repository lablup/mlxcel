# PR #4296 - OpenXLA에서 quantize된 GraniteMoE export 지원

**날짜**: 2026-12-23

**상태**: 완료, 머지 전 보고서 기록 (#4252를 닫음, epic #4242의 일부)

**언어**: Rust (mlxcel-xla, mlxcel-model-spec, MLX loader), Markdown (문서)

**위험도**: 중간 (두 backend가 GraniteMoE expert bank layout을 고르는 방식이 바뀜)

## 요약

OpenXLA는 quantize된 GraniteMoE checkpoint를 모두 거부했습니다. reader가 원본 release의 fused gate/up expert bank만 알았고, 이 bank는 packed 상태에서는 나눌 수 없기 때문입니다. `mlx_lm.convert` export는 나눈 bank를 stacked `switch_mlp` tensor로 저장하며, 이제 OpenXLA가 이 형태를 지원합니다.

기본 4-bit export는 실행되지만 expert bank가 load할 때 f32로 dequantize됩니다. 모든 expert projection의 bit 수가 같아야 packed 상태를 유지합니다.

## 1. 문제 정의

### 1.1 배경

MLX backend는 이미 quantize된 GraniteMoE를 지원했습니다. #4196의 OpenXLA port는 bf16 checkpoint만 다뤘습니다.

### 1.2 근본 원인

OpenXLA reader는 fused `block_sparse_moe.input_linear` / `output_linear` 쌍만 읽었고, config가 quantize되어 있으면 error를 반환했습니다. 공용 MoE code는 stacked bank를 이미 처리하지만 stacked `switch_mlp` layout은 읽지 않았습니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| 두 backend가 한 checkpoint에서 서로 다른 bank layout을 고름 | 높음 (잘못된 출력) | 낮음. 둘 다 `granitemoe_bank`를 사용함 |
| 전에는 load되던 directory가 거부됨 | 중간 | 낮음. index가 잘못되었거나 bank가 불완전하거나 섞여 있어야 함 |

## 2. 기술적 검토 사항

### 2.1 호환성 관점

- quantize된 fused bank는 계속 거부하며, 오류 메시지가 지원하는 export 형식을 알려 줍니다. layer마다 layout이 섞였거나 bank가 불완전하면 해당 layer를 지목해 거부합니다.
- layout 검사는 config를 읽을 때 tensor header를 읽습니다. index가 오래되어 존재하지 않는 shard를 가리키는 fused checkpoint는 이제 이 단계에서 거부됩니다. weight loader의 directory scan fallback까지 가지 않습니다. `model.safetensors`와 index가 모두 없는 directory는 검사를 건너뜁니다.
- 한 layer에 두 bank가 모두 온전히 있으면 MLX loader는 이제 `switch_mlp`를 읽습니다. 전에는 `input_linear`를 읽었습니다. PR 작성자가 아는 한 그런 checkpoint는 없습니다.

### 2.2 성능 관점

PR에는 메모리, 처리량, load 시간 수치가 없습니다. bit 수가 섞인 bank는 f32로 dequantize되고, 균일한 bank는 packed 상태를 유지한다는 점만 적혀 있습니다.

## 3. 기술적 선택과 그 이유

### 3.1 layout은 tensor 이름으로, 한 곳에서 결정

`mlxcel_model_spec::fused_gate_up::granitemoe_bank`는 `switch_mlp` projection 세 개가 모두 있으면 stacked layout을, 아니고 `input_linear`가 있으면 fused layout을 반환합니다. OpenXLA loader와 MLX sanitizer가 같은 함수를 호출합니다.

### 3.2 quantize된 fused bank는 layout을 확인한 뒤 거부

config 텍스트만으로는 layout을 알 수 없습니다. `Config::from_json`은 config를 읽고 checkpoint에서 bank layout을 가져온 뒤 quantize된 fused bank를 거부합니다. `from_json_str`은 여전히 거부합니다. recurrent state 조회는 이 거부보다 앞 단계에서 config를 읽으므로, OpenXLA가 새로 지원하는 model에도 답합니다.

### 3.3 이 PR에서는 섞인 bit 수를 packing하지 않음

mlx-lm은 이 계열의 expert `down_proj`를 8 bit로 두고 `gate_proj` / `up_proj`는 4 bit로 만듭니다. packed bank는 최상위 bit 수만 처리하므로, 이런 export는 해당 tensor 이름을 알리는 메시지와 함께 load할 때 dequantize됩니다.

## 4. 구현 상세

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-model-spec/src/fused_gate_up.rs` | 공용 layout 규칙인 `GraniteMoeBank`와 `granitemoe_bank` |
| `src/lib/mlxcel-xla/src/emitter/moe_families.rs` | `adopt_granitemoe_bank`, `refuse_quantized_fused_bank` |
| `src/lib/mlxcel-xla/src/emitter/config.rs`, `lib.rs` | `read_checked`로 config 읽기와 layout에 따른 거부를 분리 |
| `src/lib/mlxcel-xla/src/emitter/quant_plan.rs`, `mla_config.rs` | config probe와 quantization 검사가 반복하던 weight 존재 확인을 `checkpoint_header_if_present`로 대체 |
| `src/models/granitemoe.rs` | MLX sanitizer는 `granitemoe_bank`가 fused로 판정할 때만 fused bank를 나눔 |

## 5. 검증

PR 본문에 기록된 내용입니다.

**Checkpoint:** 공개된 GraniteMoE MLX export는 없으며, issue에 적힌 `mlx-community` 4-bit 이름도 존재하지 않습니다. `granite-3.1-1b-a400m-instruct`를 mlx-lm 0.32.2로 로컬에서 변환했습니다. 한 번은 기본 predicate(4/8 bit)로, 한 번은 전체 4 bit로 변환했습니다. 둘 다 model store에 넣지 않았습니다.

GB10, CUDA, greedy, 최대 32 token, prompt 2개를 chat template 적용과 미적용으로 실행했습니다. 기준은 CPU에서 f32로 실행한 mlx-lm입니다.

| Checkpoint | XLA = f32 기준 | XLA = MLX | MLX와 처음 갈라진 지점 |
|---|---|---|---|
| 4-bit 기본 (f32 bank) | 4개 중 4개 | 4개 중 4개 | 없음 |
| 4-bit 균일 (packed bank) | 4개 중 4개 | 4개 중 3개 | step 25, margin 0.25 |
| bf16 원본 | 4개 중 4개 | 4개 중 2개 | step 14 (margin 0.03), step 29 (margin 0.23) |

margin은 f32 기준에서 MLX가 고른 token이 최상위 logit보다 얼마나 낮은지를 뜻합니다. 세 지점 모두 OpenXLA는 기준과 같은 token을 골랐습니다. epic의 near-tie 기준은 0.05입니다. 0.03인 경우는 기준 안에 들지만, 0.25와 0.23은 기준을 넘으므로 이 정의로는 near-tie가 아닙니다.

server의 continuous batching에서 각 4-bit export에 raw prompt 요청 4개를 동시에 보내면 CLI와 같은 텍스트가 나옵니다.

**Test:** 새 test는 main의 code에서 실패하며, 기존 기대값은 바뀌지 않았습니다. emitter test와 MLX GraniteMoE test는 통과합니다. Clippy는 `iree`를 켠 `mlxcel-xla`와, `cuda,xla-iree,test-utils --all-targets`를 켠 root crate에서 경고가 없습니다(후자는 main 머지 전에 실행). main(#4294)을 머지한 뒤 checkpoint 실행을 반복했고 출력은 같았습니다.

## 6. 학습 포인트

- quantize된 export는 bit 수가 섞여 있을 수 있습니다. 최상위 bit 수의 "4-bit"를 지원해도 기본 4-bit GraniteMoE bank는 packed 상태가 되지 않습니다.
- tensor 이름에 의존하는 검사는 config 텍스트만으로는 할 수 없으므로, 텍스트만 가진 호출자에게는 별도 경로가 필요합니다.

## 7. 후속 조치와 주의 사항

- issue에 적힌 4-bit checkpoint는 구할 수 없습니다. 결과는 mlx-lm으로 로컬에서 변환한 export에서 얻었습니다.
- mlx-lm의 기본 export는 bank의 bit 수가 섞여 있어 load할 때 f32로 dequantize됩니다. 섞인 bit 수의 packing은 이 PR 범위가 아닙니다.
- index가 오래된 fused checkpoint는 이제 거부됩니다.
- MLX와 갈라진 세 지점 중 두 곳의 margin(0.25, 0.23)은 near-tie 기준 0.05를 넘습니다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 10 (이 보고서 제외) |
| 추가 줄 | +356 |
| 삭제 줄 | -44 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `684e4d504` | feat | serve quantized GraniteMoE exports on OpenXLA |
| `7a212cf4a` | fix | tighten the GraniteMoE bank layout checks |
| `324c6359e` | merge | origin/main |
