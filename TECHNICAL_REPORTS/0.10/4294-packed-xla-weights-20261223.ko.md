# PR #4294 - OpenXLA에서 f32 scale, K=V, layer별 weight를 packed로 유지

**날짜**: 2026-12-23

**상태**: 완료, 머지 전 보고서 기록 (#4250을 닫음, epic #4242의 일부)

**언어**: Rust (mlxcel-xla), Markdown (OpenXLA 문서)

**위험도**: 중간 (Metal이 아닌 환경에서 Gemma 4 E2B / E4B embedding table과 f32 scale expert bank의 기본 load 경로가 바뀜)

## 요약

OpenXLA backend에서 세 종류의 affine weight는 형태에 맞는 device packed 경로가 있는데도 load할 때 f32로 dequantize되었습니다. f32 scale expert bank(LFM2-MoE), K=V layer가 있는 Gemma 4 projection, Gemma 4 E2B / E4B의 `embed_tokens_per_layer` table입니다. 이제 셋 모두 packed 상태를 유지합니다.

GB10에서 device 메모리 최대 사용량은 LFM2-8B가 31.9에서 8.0 GiB로, E2B가 20.0에서 7.2 GiB로, E4B가 25.0에서 13.0 GiB로 줄었습니다. 반면 31B에서 opt-in인 `packed` projection을 쓰면 device 메모리를 더 씁니다(63.3 GiB에서 81.3 GiB).

## 1. 문제 정의

### 1.1 배경

load할 때 dequantize하면 host와 device 메모리, load 시간이 더 듭니다. expert bank에서는 masked-dense dispatch까지 강제되어 모든 token에 대해 모든 expert를 실행합니다.

### 1.2 근본 원인

| Weight | load할 때 dequantize된 이유 |
|---|---|
| LFM2-8B expert bank | packed 경로가 f16과 bf16 scale·bias만 받는데, 이 checkpoint는 f32로 저장함 |
| `MLXCEL_XLA_QUANT=packed`의 Gemma 4 projection | K=V layer에는 `v_proj`가 없어, layer별 attention table이 있으면 packing을 껐음 |
| `embed_tokens_per_layer` (E2B / E4B) | `embed`처럼 f32 table로 선언함: E2B 약 9.4 GB, E4B 약 11.3 GB |

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| graph 안의 dequant가 load 시 dequant와 다름 | 높음 (잘못된 출력) | 낮음. CI가 두 경로를 값으로 비교하고, checkpoint 5개에서 greedy 텍스트가 일치함 |
| `packed`가 큰 dense model의 device 메모리를 늘림 | 중간 | 31B에서 관찰됨. `packed`는 계속 opt-in |

## 2. 기술적 검토 사항

### 2.1 호환성 관점

- `packed`는 single-sequence engine만 읽습니다. projection 하나라도 bit 수가 다르거나 quantize되지 않았으면 전체를 dequantize합니다. 문서에 이를 명시했습니다.
- dense Gemma 4를 `metal`에서 `MLXCEL_XLA_QUANT=packed`로 실행하면 이제 Llama처럼 load 단계에서 거부합니다. 이전에는 dequantize해서 load했습니다.
- E2B / E4B table은 Metal이 아니면 별도 설정 없이 packed 상태를 유지합니다.

### 2.2 성능 관점

PR에는 메모리 최대 사용량만 기록되어 있습니다(5절). 처리량과 load 시간은 보고하지 않았습니다.

## 3. 기술적 선택과 그 이유

### 3.1 K=V layer는 packed key projection을 value로 읽기

K=V layer는 `v_proj` operand를 선언하지 않습니다. 이로써 layer별 attention table 때문에 packing을 끌 이유가 없어졌고, `MLXCEL_XLA_QUANT=packed`와 `native`가 이런 table도 지원합니다.

### 3.2 embedding row를 먼저 모은 뒤 dequantize

각 graph는 자신의 token에 해당하는 row만 dequantize합니다. table이 packing할 수 있는 형태로 저장되어 있지 않거나 Metal이면 이전처럼 load할 때 dequantize합니다.

### 3.3 결정 단계와 operand type을 하나로 통일

두 engine은 table과 expert bank의 packing 여부를 한 단계(`resolve_packed_parts`)에서 정하므로, emit한 graph 인자와 upload한 buffer가 같은 flag에서 나옵니다. operand type도 둘 다 `StoredWeight` 하나를 씁니다.

## 4. 구현 상세

source 경로는 모두 `src/lib/mlxcel-xla/src/` 아래입니다.

| 파일 | 변경 |
|---|---|
| `emitter/quant_scale.rs`, `emitter/builder.rs` | `QuantScaleDtype::F32` 추가. f32 metadata는 `dequant_affine`에서 widening convert를 생략 |
| `emitter/config.rs` | layer별 attention table이 있어도 packing 허용. `packed_ple` flag 추가 |
| `emitter/moe.rs`, `emitter/moe_packed.rs` | 공용 `StoredWeight` operand. 일반 matrix의 row gather |
| `iree_packed_ple.rs` (신규), `iree.rs` | packed table 여부를 정하는 loader 로직. `resolve_packed_parts` 안에서 실행 |
| `emitter/packed_layer_tests.rs` (신규), `emitter/hlo_eval_tests.rs` | packed graph와 dequantize graph 전체의 값 비교 |

## 5. 검증

PR 본문에 기록된 내용입니다.

**실제 checkpoint:** GB10, `MLXCEL_XLA_DEVICE=cuda`, greedy, 최대 48 token. "이전"은 LFM2, E2B, E4B는 `fb7f615a3`이고, 31B와 26B는 같은 build에서 `MLXCEL_XLA_QUANT`를 설정하지 않은 실행입니다. 모든 실행에서 전후 텍스트가 같습니다. 비교 대상은 텍스트이며 token id가 아닙니다.

| Checkpoint | host RSS 최대 이전 | 이후 | device 메모리 최대 이전 | 이후 |
|---|---|---|---|---|
| `lfm2-8b-a1b-4bit` | 6.2 GiB | 5.4 GiB | 31.9 GiB | 8.0 GiB |
| `gemma-4-e2b-it-4bit` | 19.5 GiB | 5.3 GiB | 20.0 GiB | 7.2 GiB |
| `gemma-4-e4b-it-4bit` | 23.4 GiB | 8.5 GiB | 25.0 GiB | 13.0 GiB |
| `gemma-4-31b-it-4bit`, `packed` | 17.1 GiB | 17.1 GiB | 63.3 GiB | 81.3 GiB |
| `gemma-4-26b-a4b-it-4bit`, `packed` | 14.0 GiB | 14.0 GiB | 20.1 GiB | 20.1 GiB |

- LFM2의 dequantize 경고는 사라졌습니다.
- 31B는 `packed`에서 device 최대 사용량이 더 높습니다. graph가 projection을 f32 임시 값으로 dequantize하기 때문입니다.
- 26B 실행은 K=V 변경을 거치지 않습니다. issue의 요구대로 `packed`는 MoE config를 제외하므로, bank는 원래 packed였고 projection은 dequantize된 상태로 남습니다.
- 로컬의 Gemma 4는 모두 bf16으로 저장되어 있고 `native`는 bf16을 거부하므로, f16 scale로 만든 임시 E2B 사본에서도 `packed`와 `native`를 실행했습니다. 텍스트는 bf16 checkpoint와 같습니다.

**Test:** test 전용 HLO evaluator가 이제 graph 전체를 실행하므로, CI는 f16, bf16, f32 metadata에 대해 packed와 dequantize의 prefill, single decode, ragged decode를 값으로 비교합니다. 세 동작을 각각 되돌리면 해당 test가 실패합니다. `iree` feature의 library test는 GB10에서 `MLXCEL_REQUIRE_IREE=1`로 통과합니다. Metal과 HIP는 실행하지 않았습니다.

**바뀐 기대값:**

- `wrapper_quantization_reaches_the_decoder`: K=V config가 이제 packing을 지원합니다.
- `unsupported_metadata_dtype_is_rejected`: F32를 받게 되어 지원하지 않는 예시를 F64로 바꿨습니다.
- `gemma4_e2b_cuda_decode_compiles`: production이 emit하는 packed table graph를 compile합니다.

## 6. 학습 포인트

- weight를 packed로 두면 상주 메모리는 줄지만, 최대 사용량에는 graph가 dequantize하며 만드는 f32 임시 값도 포함됩니다. 31B에서는 최대 사용량이 늘었습니다.
- checkpoint 실행이 통과해도 바뀐 code를 거치지 않았을 수 있습니다. MoE config가 `packed`에서 제외되는 26B 실행이 그런 경우입니다.

## 7. 후속 조치와 주의 사항

- 31B는 `packed`를 켜면 끈 경우보다 device 메모리를 더 씁니다. `packed`는 계속 opt-in입니다.
- 26B 실행은 K=V 변경의 근거가 되지 않습니다.
- Metal과 HIP는 실행하지 않았습니다.
- `metal`에서 `packed`를 켠 dense Gemma 4는 이제 load 단계에서 거부합니다.
- 실제 checkpoint 비교는 생성된 텍스트를 대상으로 했으며 token id는 비교하지 않았습니다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 21 (이 보고서 제외) |
| 추가 줄 | +1020 |
| 삭제 줄 | -161 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `b9589422d` | update | keep f32-scale, K=V and per-layer weights packed |
| `9d3106758` | update | share one packed operand and one resolve step |
| `72781ea22` | test | compile the packed E2B table from the config-only asset |
| `6aaeeef74`, `aa6ec6832`, `642881cf0` | merge | origin/main |
