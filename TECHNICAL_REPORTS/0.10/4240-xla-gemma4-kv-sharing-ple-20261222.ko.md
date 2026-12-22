# PR #4240 - OpenXLA의 Gemma 4 E2B/E4B KV sharing과 per-layer input embedding

**날짜**: 2026-12-22
**상태**: 완료, 머지 전 보고서 기록 (#4234를 닫음, epic #4202의 일부)
**언어**: Rust (공유 spec crate, OpenXLA emitter, config reader, weight 목록, IREE runtime, MLX Gemma 4 모델), C (IREE shim), MLIR golden
**위험도**: 중간 (공유 attention core, cache 축, shim의 bundle 계약에 새 분기가 추가됨. 기존 golden은 모두 바이트 단위로 동일하고, Gemma 3n graph는 코드를 옮기기 전에 고정함)

## 요약

OpenXLA emitter는 Gemma 4 E2B와 E4B text 디코더를 거부했습니다. 두 모델의 마지막 layer들은 자기 K/V를 projection하지 않고 앞쪽 layer의 K/V를 읽고, 모든 layer는 per-layer input embedding(PLE)을 gate를 거쳐 출력에 더하며, E2B는 shared layer의 MLP 폭을 두 배로 씁니다. 이 PR은 세 가지를 모두 공유 dense attention core에서 emit하여 `gemma-4-e2b-it-4bit`와 `gemma-4-e4b-it-4bit`가 `MLXCEL_BACKEND=xla`의 generate와 serve에서 동작하게 합니다.

KV donor 규칙과 PLE 연산 순서는 이미 Gemma 3n emitter 안에 있었습니다. 먼저 수정 전 emitter로 Gemma 3n tiny golden을 고정한 뒤 두 로직을 복사하지 않고 공유 helper로 추출했으며, 그 golden은 head에서도 바뀌지 않았습니다. GB10의 CUDA에서 두 checkpoint 모두 MLX backend와 같은 greedy 텍스트를 냅니다. 처리량은 측정하지 않았습니다.

## 1. 문제 정의

### 1.1 배경

Gemma 4 E2B(35 layer)와 E4B(42 layer)는 Gemma 4의 소형 text 디코더입니다. #4236이 sliding과 full layer가 섞인 Gemma 4를 위해 per-layer attention table을 추가했지만, `gemma4_config.rs`의 reader는 여전히 `num_kv_shared_layers > 0` 또는 `hidden_size_per_layer_input > 0`인 config를 거부했고, 공개된 두 checkpoint는 둘 다 해당합니다.

### 1.2 기존 문제점

| 기능 | E2B | E4B | 이전 emitter 상태 |
|---|---|---|---|
| KV sharing (`num_kv_shared_layers`) | 35 중 20 layer | 42 중 18 layer | 거부 |
| Per-layer input embedding (`hidden_size_per_layer_input`, `vocab_size_per_layer_input`) | 256, 262144 행 | 256, 262144 행 | 거부 |
| `use_double_wide_mlp` | true (shared layer는 2 x 6144) | false | layer별 MLP 폭 없음 |

KV-shared layer에는 `k_proj`, `v_proj`, `k_norm`이 없습니다. 이 layer는 같은 attention 종류(sliding 또는 full)의 마지막 unshared layer가 cache에 쓴 K/V를 읽습니다. Gemma 3n도 같은 규칙과 같은 PLE head, gate를 쓰며, Gemma 3n emitter는 두 로직을 BF16 연산으로 따로 갖고 있었습니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| donor 규칙이나 PLE 연산 순서의 두 번째 사본이 첫 번째와 어긋남 | 높음 (한 family에서 조용히 틀린 출력) | 중간 |
| Gemma 3n 코드를 옮기면서 BF16 rounding 경계가 바뀜 | 높음 | 고정된 golden이 없으면 중간 |
| shared layer가 다르게 회전되거나 mask된 slab을 읽음 | 높음 | 낮음, 다만 validator만 막아 줌 |
| 잘못된 config가 터무니없는 PLE table 크기를 요구하거나 MLP 폭이 overflow | 중간 (load 시 crash 또는 거대한 할당) | 낮음 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

config는 신뢰할 수 없는 입력입니다. 리뷰에서 CRITICAL이나 HIGH는 나오지 않았습니다. 리뷰 중 세 검사를 강화했고, 각각 unit test가 있으며 golden은 바뀌지 않았습니다.

| 발견 사항 | 심각도 | 상태 |
|---|---|---|
| `Gemma4Geometry::mlp_intermediate_size`가 `intermediate_size`를 일반 곱셈으로 두 배 해서 큰 값이면 overflow | LOW | 수정: `checked_mul`과 layer 이름이 담긴 오류, `src/models/gemma4.rs`도 이 오류를 전파 (이전에는 `let _ =`로 값을 버림) |
| `validate_layer_attn`이 head shape만 맞는 donor를 받아들임 | LOW | 수정: donor는 `AttnKind`와 RoPE table도 같아야 하므로, shared layer가 다른 table로 회전된 key를 읽을 수 없음 |
| `emit_prefill_embeddings_deepstack_diagnostics_with`가 PLE config를 거부하지 않음 | LOW | 수정: 다른 embeddings entry처럼 `reject_per_layer_input`을 호출 |

reader는 `num_kv_shared_layers >= num_hidden_layers`, 같은 종류의 unshared layer가 없는 shared layer, `vocab_size_per_layer_input` 없는 `hidden_size_per_layer_input > 0`도 필드 이름과 함께 거부합니다. `validate_layer_extras`는 `n_layers * width`를 `MAX_PER_LAYER_INPUT_WIDTH = 1 << 20`으로 제한하고(E4B는 42 x 256 = 10752), graph가 i32 token id로 gather하므로 PLE vocab이 i32에 들어가야 하며, `layer_mlp_widths`는 layer마다 0이 아닌 항목을 하나씩 가져야 합니다. 범위를 벗어난 token id는 PLE table 밖을 읽지 않고 0번 행을 읽습니다.

### 2.2 성능 관점

측정하지 않았습니다. epic은 마지막에 한 번 측정합니다. 비용이 있다는 것은 알지만 측정되지 않은 선택이 두 가지 있습니다.

- per-layer input이 있는 decode는 `--iree-dispatch-creation-enable-aggressive-fusion` 없이 compile합니다(3.4절).
- `embed_tokens_per_layer`는 f32 table입니다. E2B는 262144 x 35 x 256 x 4 byte로 약 9.4 GB, E4B는 262144 x 42 x 256 x 4 byte로 약 11.3 GB입니다.

반대로 KV-shared layer는 query만 계산하고, cache는 layer마다 slab을 두지 않고 E2B(35 layer)에 15개, E4B(42 layer)에 24개만 할당합니다.

### 2.3 호환성/의존성 관점

- **Breaking change**: 없음. `kv_source`가 없는 table은 layer마다 slab을 하나씩 유지하므로 기존 golden은 모두 바이트 단위로 같습니다. `assets/` 아래에서 새 fixture 디렉터리 두 개 외에는 바뀐 파일이 없습니다.
- **Gemma 3n**: golden 네 개(`prefill`, `prefill_embeddings_ple`, `decode`, `decode_ragged_logits_b4`)를 수정 전 emitter로 먼저 commit했고, head에서도 그대로입니다(`git diff 674f29e01 HEAD -- assets/gemma3n-tiny`가 비어 있음).
- **MLX backend**: `src/models/gemma4.rs`는 이 PR이 바꾼 `gemma4_layout.rs`를 읽습니다. E2B와 E4B의 두 prompt greedy 출력은 2b2fd3f90 binary와 이 branch 사이에서 바이트 단위로 같습니다.
- **새 의존성**: 없음.

### 2.4 코드 품질 관점

- donor 규칙과 PLE 연산 순서는 각각 구현이 하나이고 두 family가 함께 읽습니다(3.1, 3.2절).
- prefill과 decode golden이 있는 새 fixture `assets/gemma4-e2b-tiny/`를 `REGISTERED`와 `DENSE_FAMILY_FIXTURES`에 등록했습니다.
- 기술 부채: f32 PLE table, 그리고 load 시 dequantize되는 4-bit projection(#4236과 동일).

## 3. 기술적 선택과 그 이유

### 3.1 Gemma 3n golden을 먼저 고정하고 추출

**컨텍스트:** Gemma 3n은 donor 규칙과 PLE head, gate를 자체 emitter 안에서 BF16과 전용 projection, norm kernel로 구현하고 있었습니다. Gemma 4는 같은 로직을 dense core의 precision으로 필요로 합니다.

| 선택지 | 장점 | 단점 |
|---|---|---|
| Gemma 3n 로직을 dense core로 복사 | Gemma 3n에 위험 없음 | 일치해야 하는 규칙이 두 벌 |
| 기준선 없이 새 helper로 둘 다 재작성 | 한 벌 | Gemma 3n의 rounding 변화를 알아챌 수 없음 |
| **선택: Gemma 3n golden을 먼저 고정한 뒤 추출** | 한 벌이고, 이동이 바이트 단위로 같음이 증명됨 | 큰 golden commit (MLIR 13,213줄) |

**선택 이유:** commit `674f29e01`은 수정 전 emitter로 Gemma 3n `tiny()` config의 token prefill, prepared-embeddings prefill, single decode, ragged decode를 emit하고 바이트 비교 test를 둡니다. 이어지는 `64bbfca25`의 추출은 네 개를 모두 같게 유지해야 했고, 실제로 유지했습니다.

### 3.2 공유 helper 두 개

- `mlxcel_model_spec::kv_sharing`이 donor 규칙을 갖습니다. `first_kv_shared_layer(n_layers, num_kv_shared_layers)`와, `first_shared` 아래에서 같은 종류인 마지막 layer를 돌려주는 `kv_donor(first_shared, same_kind)`입니다. `Gemma4Geometry::kv_shared_source`(MLX 모델과 XLA table이 함께 읽음)와 Gemma 3n cache map이 둘 다 이를 호출합니다.
- `emitter/ple.rs`가 input head(`input_head`)와 layer별 gate(`layer_gate`)의 연산 순서를 갖습니다. 연산의 carrier는 `PleOps` trait(`scalar`, `round`, `inv_sqrt2`, `linear`, `projection_norm`, `gelu_mul`, `gate_norm`)입니다. Gemma 3n은 BF16 연산을 넘기고(`gemma3n_emit_ops.rs`의 `Gemma3nPleOps`, `round`가 모든 activation을 BF16으로 고정), dense core는 `DenseOps`(`model_ple.rs`, `round`는 항등이고 projection은 layout을 따름)를 넘깁니다.

**트레이드오프:** 한 계산이 두 파일에 나뉘지만, reference와 일치해야 하는 연산 순서는 한 번만 쓰입니다.

### 3.3 KV-shared attention은 donor slab을 읽고 아무것도 쓰지 않음

`kv_source`가 있는 `LayerAttn` 행은 prefill, single decode, ragged decode 모두에서 `emitter/model_kv_share.rs`를 거칩니다. 이 layer는 자기 query만 projection, norm, 회전하고, donor의 slab(이미 norm과 회전을 거친 key와 norm된 value를 가짐)을 읽고, 자기 mask를 적용하며, cache에는 아무것도 쓰지 않습니다. 따라서 sliding shared layer는 donor slab 위에서 자기 window를 유지합니다.

donor의 index가 더 낮습니다. decode graph에서는 donor가 현재 token의 K/V를 쓴 뒤 shared layer가 같은 step 안에서 slab을 읽으므로, 현재 token이 보입니다. prefill에서는 donor의 블록 전체가 이미 cache tensor에 있습니다.

cache 축은 K/V를 소유한 layer만 셉니다. `Config::attn_layer_count`가 slab 수를, `Config::attn_layer_index`가 shared layer를 donor의 slab으로 대응시킵니다. E2B는 35 layer에 15 slab, E4B는 42 layer에 24 slab입니다. shared layer는 `k_proj`, `v_proj`, `k_norm`을 선언하지 않으므로 weight 목록에서 빠지며, 이것이 없는 unshared layer는 여전히 tensor 이름과 함께 실패합니다.

#4239와 merge한 뒤 shared query 경로는 `layer_qk_norm(li)`로 normalize하므로, #4239의 `weightless`와 `rope_layers_only` 규칙이 소유 layer와 똑같이 적용됩니다. 같은 merge에서 `table_flattens_cache`가 어떤 row shape를 고르든 소유 layer마다 slab 하나를 유지합니다.

### 3.4 PLE decode는 IREE 기본 flag로 compile

**컨텍스트:** tiny fixture는 어느 쪽으로도 compile되었지만, 실제 E2B decode는 CUDA에서 `[1536]` reduction에 대해 `'func.func' op failed to distribute`(IREE 3.14.0)로 실패했습니다. scale된 input embedding이 첫 layer의 RMSNorm과 PLE projection에 함께 쓰이고, aggressive fusion이 이 다중 사용 producer를 RMSNorm reduction dispatch 안으로 끌어와 reduce되지 않은 두 번째 결과로 만들며, `VectorDistribute` pipeline은 이를 분배하지 못합니다.

**결정:** `decode_compile_flags`는 `per_layer_input`이 있으면 `AGGRESSIVE_FUSION_FLAG`를 붙이지 않습니다. #3363에서 Gemma 3n decode가 받은 처리와 같습니다. `decode_flags_tests::gemma4_e2b_cuda_decode_compiles`가 checkpoint 자체 config의 single-row와 ragged decode를 production flag로 compile합니다.

**트레이드오프:** aggressive fusion으로 얻었을 이득을 잃습니다. 그 비용은 측정하지 않았습니다.

### 3.5 C shim의 embeddings-entry kind 2

**컨텍스트:** `csrc/xla_iree.c`는 recurrent state가 없는 모든 bundle에 embeddings prefill module을 요구했습니다. PLE graph는 per-layer input을 만들려면 token id가 필요한데 embeddings entry는 token id를 받지 않으므로, emitter는 PLE config의 그 entry를 거부합니다.

**결정:** `prefill_embeddings_kind`에 값 2가 추가됩니다(0은 일반, 1은 Gemma 3n의 `prefill_embeddings_ple.main`). kind 2 bundle은 embeddings module을 가지면 안 되고, module이 없는 bundle에서 `xla_llama_prefill_embeddings`를 호출하면 이름과 함께 실패합니다. `iree.rs`의 `RuntimeConfig::prefill_embeddings_kind`는 `per_layer_input`이 있는 dense config에 2를 고릅니다.

### 3.6 layer별 MLP 폭은 다를 때만 저장

`Config::layer_mlp_widths`는 `Gemma4LayerFacts::mlp_intermediate`에서 오고, 어떤 layer가 `intermediate_size`와 다를 때만 저장됩니다. `Config::layer_inter(li)`는 전역 `inter`로 fallback하므로 균일한 family는 바뀌지 않습니다.

## 4. 구현 상세

```
[token ids] -> embed (scaled) ----------------------------+
      |                                                    |
      +-> ple::input_head (embed_tokens_per_layer,         |
      |    per_layer_model_projection, projection norm)    |
      |        -> ple [rows, layers, width]                |
      v                                                    v
 layer li: attention (own K/V, or model_kv_share reading donor slab)
           -> FFN residual -> + ple::layer_gate(ple[li]) -> * layer scalar
```

| 파일 | 변경 |
|---|---|
| `mlxcel-model-spec/src/kv_sharing.rs` | Gemma 4와 Gemma 3n이 공유하는 donor 규칙 |
| `mlxcel-model-spec/src/gemma4_layout.rs` | `kv_shared_source`가 규칙을 읽음, checked `mlp_intermediate_size` |
| `mlxcel-xla/src/emitter/ple.rs` | `PleOps` 뒤의 PLE 연산 순서 |
| `emitter/model_ple.rs` | dense core의 `PleOps`, PLE weight 선언 |
| `emitter/model_kv_share.rs` | shared layer의 query 전용 attention |
| `emitter/layer_attn.rs` | `kv_source`, donor 검증, `validate_layer_extras`, `reject_per_layer_input`, `layer_inter` |
| `emitter/model.rs` | slab 대응, shared layer 분기, token prefill과 두 decode의 PLE head, FFN residual 뒤이자 layer scalar 앞의 gate |
| `emitter/gemma4_config.rs` | 거부를 config 읽기로 대체 |
| `emitter/gemma3n*.rs` | `Gemma3nPleOps`로 공유 규칙과 연산 순서를 읽음 |
| `weights.rs` | shared layer는 `k_proj`, `v_proj`, `k_norm` 생략, PLE tensor 선언 |
| `iree.rs`, `csrc/xla_iree.c` | PLE decode의 기본 fusion, embeddings-entry kind 2 |
| `src/models/gemma4.rs` | checked MLP 폭 오류 전파 |

## 5. 검증

모두 GB10, `MLXCEL_XLA_DEVICE=cuda`, `--max-tokens 64 --temp 0`이며 PR 본문에 기록된 내용입니다.

**Unit과 golden test**는 main `4eba87223`과 merge한 tree에서 실행했습니다(`--profile test-fast`). `mlxcel-xla`를 `emitter::gemma4`, `emitter::gemma3n`, `emitter::layer_attn`, `emitter::moe`, `emitter::llama4`, `validation`, `weights`로 거른 결과 175 통과, 12 ignored이며 `emit_all_reproduces_registered_goldens`를 포함합니다. `mlxcel-model-spec`은 107 + 3 통과입니다. IREE 환경에서 `decode_flags_tests` 8 통과, `cargo clippy -p mlxcel-xla --release --features iree --lib --tests -- -D warnings`는 경고가 없습니다.

**실제 checkpoint:**

| 대상 | 결과 |
|---|---|
| `gemma-4-e2b-it-4bit`, generate | 정상 텍스트, MLX backend와 같은 64 token, "Reply with the single word: yes"는 `yes` 후 종료 |
| `gemma-4-e4b-it-4bit`, generate | 정상 텍스트, MLX backend와 같은 텍스트, France prompt는 `Paris` 후 종료 |
| 둘 다, `mlxcel-server` (순차 2개, 동시 2개 요청) | `finish_reason: stop`, 동시 실행 텍스트가 순차 실행과 같음 |
| 둘 다, `scripts/xla/validate_arch.sh --device cuda --skip-structural` | exit 0: f32 `local-task` continuation 대비 token-exact(40 token), `B_max = 4`에서 8 요청 serve reference-exact |
| XLA CUDA의 `gemma-3n-e4b-it-4bit` | 이전(2b2fd3f90)과 이후가 바이트 단위로 같음 |
| MLX backend, E2B와 E4B, 두 prompt | 이전과 이후가 바이트 단위로 같음 |

이 host에는 Hugging Face oracle venv가 없어서 `validate_arch`는 스크립트의 XLA f32 CPU fallback을 oracle로 썼습니다. 이는 CUDA graph를 같은 emitter의 f32 graph와 비교하는 것이지 독립 구현과 비교하는 것이 아니며, 독립 reference는 MLX backend 텍스트와의 일치입니다. structural gate는 `validation` test에서 따로 실행했습니다.

실제 checkpoint 실행은 처음 2b2fd3f90에서 했습니다. main과의 merge와 리뷰 수정 후 E4B generate, Gemma 3n generate, E2B `validate_arch.sh`, 두 모델의 MLX greedy를 다시 실행했고 같은 텍스트가 나왔습니다. server 실행은 merge 후 반복하지 않았습니다.

## 6. 변경된 test 기대값

둘 다 이 PR이 없애는 거부를 확인하던 것입니다.

- `layouts_not_served_yet_are_refused_by_name`: `num_kv_shared_layers`와 `hidden_size_per_layer_input` case를 제거했습니다.
- `malformed_tables_are_refused_by_layer`: 마지막 `#4234` assertion을 `kv_source`가 있는 K=V table의 거부로 바꿨습니다.

## 7. 학습 포인트

- refactor 전에 수정 전 코드로 golden을 고정하면 "이동이 동작을 보존한다"는 주장이 바이트 비교가 됩니다. 여기서는 Gemma 3n의 네 graph 종류와 BF16 rounding까지 덮었습니다.
- 연산만 담는 trait(`PleOps`)로 precision이 다른 두 family가 연산 순서 하나를 공유할 수 있습니다.
- tiny fixture는 실제 shape가 실패하는 flag로도 compile될 수 있습니다. `[1536]` reduction fusion 실패는 checkpoint에서만 나타났으므로, 그 guard test는 checkpoint 자체 config를 읽습니다.
- KV-shared layer는 한 decode step 안의 연산 순서에 의존합니다. donor의 write가 shared layer의 read보다 먼저여야 하고, emit된 graph에서는 donor index가 더 낮다는 점이 이를 보장합니다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 40 |
| 추가 줄 | +16,521 (그중 약 14,650줄이 MLIR golden) |
| 삭제 줄 | -218 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `674f29e01` | test | freeze Gemma 3n tiny goldens before the PLE extraction |
| `64bbfca25` | refactor | share the Gemma 3n KV donor rule and PLE op order |
| `f5d221d02` | feat | Gemma 4 E2B/E4B KV sharing and per-layer input embeddings |
| `95f318e82` | docs | describe Gemma 4 E2B/E4B KV sharing and per-layer inputs |
| `8a021d889` | fix | load and compile the per-layer-input bundle on CUDA |
| `15ef2d4b7` | fix | tighten Gemma 4 KV-share and per-layer input checks |
| `e96258bdb` | merge | origin/main (#4238, #4239) |

## 9. 후속 조치와 주의 사항

- `embed_tokens_per_layer`는 load 시 f32로 dequantize되어 약 9.4 GB(E2B), 11.3 GB(E4B)를 씁니다. packed gather로 대부분을 줄일 수 있습니다.
- aggressive fusion 없이 PLE decode를 compile하는 속도 비용은 측정하지 않았습니다. epic 마지막 측정에 E2B와 E4B를 포함해야 합니다.
- `gemma4_e2b_cuda_decode_compiles`는 checkpoint나 CUDA 지원 `iree-compile`이 없으면 바로 반환하므로, CI에서는 아무것도 compile하지 않고 통과합니다(사실상 skip). fusion 회귀는 checkpoint가 있는 host에서만 지켜집니다.
- `validate_arch`는 Hugging Face가 아닌 XLA f32 fallback과 비교했습니다. HF oracle venv로 실행하면 독립 검증이 하나 더 생깁니다.
- text 전용입니다. vision과 audio tower, 이들이 필요로 하는 prepared-embeddings prefill, `*-assistant-*` checkpoint는 MLX backend에 남습니다.
- packed 경로가 stored table을 다루지 않으므로 4-bit projection은 load 시 dequantize됩니다(#4236과 동일).
