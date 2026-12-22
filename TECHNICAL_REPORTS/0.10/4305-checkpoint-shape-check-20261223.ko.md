# PR #4305 - OpenXLA에서 weight를 확장하기 전에 tensor shape를 config와 대조

**날짜**: 2026-12-23

**상태**: 완료, 머지 전 보고서 기록 (#4272를 닫음, epic #4242의 일부)

**언어**: Rust (mlxcel-xla), Markdown (mlxcel-xla README)

**위험도**: 중간 (OpenXLA backend의 모든 language model load에 거부 조건이 새로 생김)

## 요약

OpenXLA weight loader는 checkpoint의 모든 tensor를 safetensors header에 적힌 크기 그대로 f32로 확장했고, 그 크기를 `config.json`과 비교하지 않았습니다. 이제는 header만 읽어 모든 language model tensor를 graph가 선언한 shape와 비교하고, 맞지 않으면 restack, 확장, upload를 하기 전에 tensor 이름을 밝혀 거부합니다.

로컬 model 저장소의 header sweep(352개 디렉터리)에서는 165개를 검사하고 187개를 건너뛰었으며, 거부한 것은 없습니다. 성능은 측정하지 않았습니다.

## 1. 문제 정의

### 1.1 위협

작은 config와 큰 tensor를 짝지은 로컬 checkpoint를 누군가 만들 수 있습니다. 그러면 load에 드는 메모리를 config가 아니라 tensor가 정하게 되고, load가 메모리를 소진할 수 있습니다. #4243의 host 메모리 guard는 MoE expert bank 크기를 config에서 계산하므로 이를 잡지 못하고, #4244는 config의 dimension만 제한할 뿐 tensor는 보지 않습니다. 결과는 checkpoint를 load하는 기계의 서비스 거부(DoS)입니다.

### 1.2 악의 없는 불일치

의도 없이 config와 어긋난 checkpoint도 이름을 밝혀 거부되지 않고, compile된 뒤 일부가 upload되었습니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| 기대 shape가 틀려 정상 checkpoint를 거부함 | 높음 (model이 load되지 않음) | 검사한 범위에서는 낮음. sweep의 165개 중 거부 없음. 건너뛴 187개는 근거가 되지 않음 |
| 새 packing flag가 선언 shape를 바꿈 | 높음 (정상 checkpoint 거부) | 3.4절의 규칙을 지키는지에 달려 있음 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

| 문제 | 심각도 | 상태 |
|---|---|---|
| header의 tensor 크기를 config와 비교하지 않고 f32로 확장함 | load하는 기계의 서비스 거부 | 수정 |
| SSM model check(`load_host_weights`)가 host 메모리 guard를 거치지 않음 | 낮음 | 수정 |
| Gemma 3n audio loader가 decode한 뒤에 shape를 비교함 | 낮음 | 수정 |
| raw packed 경로에서 float weight가 있으면, load가 실패하기 전에 검사하지 않은 companion이 device에 올라갈 수 있었음 | 작업 중 발견 | 수정. upload가 float weight를 먼저 거부함 |

### 2.2 호환성 관점

tensor가 config와 맞지 않는 checkpoint는 이제 load 단계에서 tensor 이름, 실제 shape, config가 뜻하는 shape를 알리며 실패합니다. 개발자 도구인 SSM model check는 f16이면 들어갈 model도 거부할 수 있습니다(3.3절).

## 3. 기술적 선택과 그 이유

### 3.1 기대 shape는 emitter의 인자 선언에서 가져오기

`graph_weight_shapes`는 graph가 weight 인자에 선언한 shape를 읽어 `weight_specs`와 순서대로 짝짓습니다(Gemma 3n은 `gemma3n_graph_weight_shapes`). packing flag를 모두 끄고 layout을 `OutIn`으로 둔 config 사본을 쓰므로, 얻는 값은 checkpoint의 논리 shape입니다.

family별 shape 목록은 만들지 않았습니다. 그런 목록은 emitter가 이미 선언한 내용을 반복하고, 새 family마다 늘려야 하며, graph와 어긋날 수 있습니다. 선언을 원본으로 삼으면 새 family도 shape 코드 없이 검사됩니다.

### 3.2 검사는 config reader가 아니라 upload에 한 곳만 두기

검사는 language model weight를 읽는 유일한 함수인 `upload_weights_with_sink`에서, 이름을 확정한 뒤에 호출합니다. `Config::from_json`에서 검사하는 방안은 채택하지 않았습니다. Gemma 3n은 이 경로를 거치지 않고, 그쪽 header reader는 loader와 다른 파일을 고를 수 있습니다.

### 3.3 SSM model check에는 기존 host 메모리 guard를 재사용

`load_host_weights`는 모든 weight를 f32로 host 메모리에 둡니다. 두 번째 guard를 만들지 않고, tied head의 두 번째 사본까지 더한 총량을 새 사유 `F32BankReason::ModelCheck`와 함께 기존 `refuse_unfittable_f32_bank`에 넘깁니다. shape 검사가 있으므로 config에서 계산한 총량이 실제 할당 크기와 같아집니다. 다만 이 총량은 f16 graph에서도 projection을 f32로 세므로, f16이면 들어갈 model을 거부할 수 있습니다.

### 3.4 앞으로 추가할 packing flag의 규칙

graph가 weight에 선언하는 내용을 바꾸는 packing flag는 `graph_weight_shapes`에서 반드시 꺼야 합니다. 그러지 않으면 기대 shape가 논리 shape가 아니라 packed 형태가 됩니다. 실제로 작업 중에 겪었습니다. main에서 #4294가 `packed_ple`을 추가했고, 이 branch에서 그 flag를 끄는 수정이 필요했습니다(`6108776ae`). unit test `expected_shapes_are_logical_whatever_the_packing_decision`이 기존 flag를 켜고 확인하므로, 새 flag도 여기에 추가해야 합니다.

## 4. 구현 상세

source 경로는 모두 `src/lib/mlxcel-xla/src/` 아래입니다.

### 4.1 비교 규칙 (`checkpoint_shapes.rs`)

| 저장 형태 | 비교 내용 |
|---|---|
| Float tensor | header shape가 선언 shape와 같은지 확인. 통째로 읽는 tensor에는 `whole_graph_shape`의 layout 변환을 먼저 적용 |
| Packed `U32` tensor | 공용 `QuantPlan`으로 spec을 확정하고, 마지막 축을 overflow를 확인하는 연산으로 unpack한 뒤 논리 shape를 비교 |
| Packed tensor의 companion | `.scales`와 `.biases`는 group shape여야 함. `.global_scale`은 값 하나, stacked bank는 expert당 하나 |
| row, expert row, element band로 나눠 읽는 fused tensor | band들이 해당 축을 0부터 빈틈과 겹침 없이 채우고 나머지 축이 같아야 하며, tensor는 그렇게 채운 shape와 정확히 같아야 함 |
| expert별 tensor | `Shards::header_or_restack`이 data를 복사하지 않고 stack한 dtype과 shape를 반환. expert 수, 중복, 동일 shape 검사는 restack과 같음 |
| 여러 spec이 가리키는 tensor (tied head) | spec마다 각각 검사 |

### 4.2 그 밖의 변경

| 파일 | 변경 |
|---|---|
| `emitter/model.rs`, `emitter/gemma3n_schema.rs` | `graph_weight_shapes`와 Gemma 3n용 원본 |
| `iree.rs` | 이름 확정 과정을 `language_shard_paths`와 `resolve_checkpoint_names`로 분리. upload loop 전에 검사 실행. raw packed 경로의 float weight 거부. `load_host_weights`에 guard 적용 |
| `checkpoint_shards.rs` | header만 읽는 expert별 stack |
| `gemma3n_audio_runtime.rs` | decode 전에 논리 shape와 companion shape를 비교 |
| `iree_packed_experts.rs` | `ModelCheck` 사유 추가와 module 주석 갱신 |

`whole_graph_shape`와 그 test는 `iree.rs`에서 내용 변경 없이 옮겼습니다.

Gemma 3n audio tower는 loader가 따로 있어 upload의 검사를 거치지 않습니다. 그래서 `decode_weight`가 header에서 논리 shape를 계산하고, torch conv 방향은 이전처럼 허용하며, 맞지 않으면 data를 읽기 전에 거부합니다.

## 5. 검증

PR 본문에 기록된 내용입니다.

- 로컬 model 저장소의 header sweep은 352개 디렉터리 중 165개 검사, 187개 건너뜀, 거부 0개입니다. 건너뛴 것은 config reader나 name resolver가 자체적으로 거부한 경우(대부분 이 backend가 읽지 않는 architecture)와, `model.safetensors.index.json`이 실제로 없는 shard 이름을 가리키는 디렉터리 5개(`molmo2-4b`, Qwen3-VL 8B와 32B의 4-bit 변환본)입니다. 변환 과정에서 shard는 새로 쓰고 index는 원본 것을 남겨 둔 경우로, tensor 파일은 온전합니다. 이 PR 이전에도 이 backend는 이 디렉터리들을 열지 못했습니다.
- GB10(OpenXLA CUDA)에서 gpt-oss-20b mxfp4, Llama 4 Scout, DeepSeek-V2-Lite, LFM2-8B-A1B, Granite 4.0 H Tiny, Gemma 4 E2B, Gemma 3n E2B가 모두 프랑스의 수도는 Paris라고 답했습니다. Granite는 `mlxcel-server`를 통해서도 같았습니다.
- main을 마지막으로 merge하기 전에 Gemma 3n E2B가 audio tower를 load해 audio prompt에 답했고, SSM model check를 mamba2-130m에서 실행했습니다. 둘 다 그 merge 뒤에는 다시 실행하지 않았습니다. audio prompt는 test tone이었으므로 load가 되는 것만 보여 주며 품질은 보여 주지 않습니다.
- config의 `intermediate_size`를 절반으로 줄인 Llama 3.2 1B는 거부합니다. `checkpoint tensor model.layers.0.mlp.down_proj.weight has shape [2048, 8192] (stored [2048, 1024] as 4-bit U32), config.json implies [2048, 4096]`
- `mlxcel-xla` lib test는 `iree` feature를 켠 경우와 끈 경우 모두 통과하고(897개와 836개), clippy는 crate와 root의 `cuda,xla-iree,test-utils` build 모두 경고가 없습니다.

golden과 기존 test의 기대값은 바뀌지 않았습니다.

## 6. 학습 포인트

- safetensors header에는 dtype과 shape가 적혀 있으므로, data를 읽기 전에 tensor가 확장될 크기를 알 수 있습니다.
- graph를 선언하는 코드에서 기대값을 가져오면 표를 하나 더 관리하지 않아도 됩니다. 대신 현재 packing 결정이 고른 형태가 아니라 논리 형태를 요청해야 합니다.

## 7. 후속 조치와 주의 사항

- audio prompt와 SSM model check는 main의 마지막 merge 전에 실행했고 다시 실행하지 않았습니다.
- sweep은 352개 중 187개 디렉터리를 건너뛰었으므로, 이들에 대해서는 알 수 있는 것이 없습니다.
- model check의 총량 계산 때문에 f16이면 들어갈 model이 거부될 수 있습니다.
- 성능은 측정하지 않았습니다.
- 새 packing flag는 `graph_weight_shapes`에서 꺼야 합니다(3.4절).
- 전체 메모리 대신 가용 메모리와 비교하는 것, config와 tensor가 일치하는 dense model의 메모리 guard, MLX backend의 loader는 #4272의 범위 밖입니다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 14 (이 보고서 제외) |
| 추가 줄 | +1508 |
| 삭제 줄 | -181 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `f1ca48c10` | fix | check tensor shapes against config before widening |
| `5ec78af3b` | fix | refuse a float weight on the raw packed path |
| `9ab565efa` | test | build the packed-path fixture from the unpacked weight list |
| `6108776ae` | fix | take logical shapes for the packed per-layer table |
| `3b6a0d058`, `d61c6eab6` | merge | origin/main |
