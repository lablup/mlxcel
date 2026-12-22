# PR #4208 - MoE hidden을 한 번만 강등해 f16 decode 그래프가 IREE에서 컴파일되도록 수정

**날짜**: 2026-12-21
**상태**: 완료 (#4189 종료, 에픽 #4202의 일부)
**언어**: Rust (OpenXLA StableHLO emitter, emitter 테스트)
**위험도**: 낮음 (f32 그래프는 바이트 단위로 동일하고, f16 MoE 그래프는 convert가 reshape나 broadcast 앞으로 옮겨진 부분만 바뀌며 이는 정확히 같은 계산입니다)

## 요약

IREE CUDA에서 OpenXLA emitter가 GPU 기본 정밀도(F16)로 만든 softmax 라우팅 MoE decode 그래프는 모두 "failed to legalize unresolved source materialization" 오류로 컴파일에 실패했습니다. Mixtral, Qwen1.5-MoE, Qwen3-MoE, OLMoE가 모두 해당됩니다. MoE 블록이 같은 f32 hidden을 여러 dot에 넘겼고, `Builder::dot_general`은 dot마다 따로 f16으로 변환했습니다. 그중 하나는 hidden을 `[1, H]`로 reshape하고 expert 배치로 broadcast한 뒤의 변환이었고, IREE는 이 패턴을 legalize하지 못했습니다. 이 PR은 피연산자 단위 강등을 `Builder::dot_operand`로 분리하고, `moe::moe_block`이 router, expert dispatch, shared expert가 읽기 전에 hidden을 한 번만 강등하도록 바꿉니다. 이제 f16 단일 토큰 MoE decode가 컴파일되고, 실제 4비트 MoE 체크포인트 세 개가 GB10의 XLA 백엔드에서 일관된 텍스트를 생성합니다. f16 decode 경로는 처음부터 컴파일된 적이 없었습니다. 그동안 MoE 검증이 늘 f32로만 돌았기 때문입니다.

## 1. 문제 정의

단일 토큰 decode MoE 블록은 attention 뒤의 hidden을 `[H] -> [1, H]`로 reshape한 뒤 여러 번 축약합니다.

- router dot (`linear_seq(hn, router)`)
- `[1, H] -> [E, 1, H]`(masked-dense) 또는 `[1, top_k, H]`(packed bank) broadcast 뒤의 routed expert
- 있는 경우 shared expert와 그 `expert_gate` dot

`Precision::F16`에서 `dot_general`은 축약 직전에 f32 피연산자를 f16으로 강등했으므로, f32 값 하나에 독립적인 `stablehlo.convert`가 여러 개 붙었고 그중 하나는 broadcast 위에 있었습니다. IREE는 broadcast의 convert를 접으면서 unit dim을 없애고, 그 결과 남은 `unrealized_conversion_cast` 체인 `tensor<1xHxf32> -> tensor<1xHxf16> -> tensor<Hxf16>`을 해소할 conversion callback이 없습니다. ragged decode와 prefill은 그 위치에 unit dim이 없어서 컴파일됐습니다.

이슈는 router dot을 f32로 만드는 방안을 제안했지만, 축소 그래프로 확인해 보니 그것만으로는 부족했습니다. router를 f32로 두어도 shared expert dot이 reshape된 hidden을 여전히 변환하면 같은 오류가 납니다. 원인은 router 정밀도가 아니라 한 값에 대한 중복 convert입니다.

## 2. Bisect

이슈가 지목한 후보는 IREE 3.14 업그레이드(#3718), packed expert bank(#3588), grouped routing(#3411) 세 가지였고, 어느 것도 원인이 아니었습니다.

- #3718 이전에 고정되어 있던 IREE 3.12.0rc20260721 컴파일러도 축소 그래프와 main이 만든 Mixtral(dequantized bank), Qwen1.5-MoE decode 그래프를 같은 오류로 거부합니다.
- 실패하는 op는 `aec5eb1a6^`(#3411), `abd81b0f7^`(#3588), `0d6e2a3c3^`, `12059e78e`(#559)에서 똑같이 생성됩니다. packed bank가 없는 softmax 라우팅의 dequantized Mixtral도 실패하므로 #3588과 #3411은 제외됩니다.

원인은 MoE primitive(`12059e78e`, #559)와 f16 GPU 기본값(`df9001a9a`, #557)의 조합까지 거슬러 올라갑니다. MoE 검증은 늘 f32에서 돌았습니다. golden은 f32 바이트 비교이고, local-task는 기본이 f32이며, Jamba와 Nemotron-H는 recurrent host를 f32로 고정합니다. f16 decode 그래프를 실제로 컴파일하는 테스트는 없었습니다.

## 3. 변경 요약

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-xla/src/emitter/builder.rs` | 새 `Builder::dot_operand(x)`: 그래프가 matmul을 강등하고 `x`가 f32이면 정밀도의 dot 타입으로 변환하고, 아니면 op 없이 `x`를 그대로 돌려줍니다. `dot_general`은 인라인 match 대신 두 피연산자를 이 함수로 강등합니다. |
| `src/lib/mlxcel-xla/src/emitter/moe.rs` | `moe_block`이 처음에 `hn = b.dot_operand(hn)`을 한 번 다시 바인딩합니다. router, 두 expert dispatch 경로(`selected_experts`, `chunked_experts`), shared expert, `expert_gate`가 모두 좁은 값을 읽습니다. |
| `src/lib/mlxcel-xla/src/emitter/moe_compile_tests.rs` | 새 테스트 `moe_f16_graphs_compile`: 작은 MoE fixture 네 개의 F16 decode, ragged decode, prefill 그래프를 만들어 llvm-cpu에서, 그리고 호스트와 컴파일러가 지원하면 CUDA에서 `iree-compile`로 컴파일합니다. |
| `src/lib/mlxcel-xla/src/emitter/mod.rs` | 테스트 모듈을 등록합니다. |

## 4. 기술적 선택과 그 이유

| 주제 | 결정 | 이유 |
|---|---|---|
| 수정 위치 | 모델별이 아니라 공용 `moe_block`에서 한 번 | 모든 softmax MoE 계열이 이 블록을 지납니다. 모델별로 고치면 다음 계열이 또 깨집니다. |
| 수정 방법 | hidden을 앞에서 한 번 강등 | 한 번 변환한 뒤 f16 값을 reshape, broadcast하면 IREE가 legalize할 수 있는 그래프가 됩니다. convert는 reshape, broadcast와 정확히 교환되므로 수치가 바뀌지 않습니다. |
| router 정밀도 | main과 동일 (f16 입력, f32 누산) | f32 router만으로는 실패가 고쳐지지 않습니다. `dot_general`이 이미 router 입력을 강등했으므로 미리 강등한 값을 넘겨도 같은 계산입니다. f32 router는 별도의 수치 변경입니다. |
| f32 사본 없음 | f32 사본을 남기지 않고 `hn`을 다시 바인딩 | 블록 안에서 hidden의 쓰임은 모두 dot 피연산자이거나 dot으로 가는 broadcast입니다. 라우팅은 `dot_general`이 f32로 내놓는 logits만 읽습니다. |
| 규칙 하나 | `dot_general` 자신이 `dot_operand`를 호출 | 강등 규칙이 한 곳에만 있으므로, 미리 강등하는 호출자와 `dot_general` 자체의 강등이 어긋날 수 없고, 이미 좁은 피연산자는 그대로 지나갑니다. |
| 테스트 위치 | emitter 안, `MLXCEL_XLA_IREE_COMPILE`로 게이트 | IREE 런타임 없이 컴파일러만 필요하므로 `iree` feature 없이 돌고, llvm-cpu 타깃으로 GPU 없이 실패를 재현합니다. |
| decode 컴파일 플래그 | decode에는 기본 타깃 플래그만 | `iree::decode_compile_flags`가 softmax MoE에 주는 플래그(aggressive fusion 없음, #3349)와 같아서, 프로덕션이 컴파일하는 것을 그대로 컴파일합니다. |

배제한 대안: f32 router dot(위에서 보인 대로 불충분), 생성된 MLIR 텍스트 패치, MoE decode를 f32로 낮추기(모든 MoE 모델에서 f16 matmul 처리량을 포기하게 됨).

## 5. 검증

- iree-compile 3.14로 llvm-cpu와 CUDA에서 `moe_f16_graphs_compile` 실행: 수정을 되돌리면 단일 토큰 decode 그래프 8개가 모두 legalization 오류로 실패하고 ragged와 prefill은 컴파일됩니다. 수정 후에는 그래프 24개가 모두 컴파일됩니다.
- `cargo test -p mlxcel-xla --lib emitter::`는 379개 통과(packed, Jamba, Nemotron-H golden 포함). `validation::`는 qwen2, qwen3, olmoe MoE를 포함한 등록 golden이 바이트 단위로 일치하며 통과했습니다. 기존 기대값은 하나도 바뀌지 않았습니다.
- `cargo clippy -p mlxcel-xla --lib --tests -- -D warnings`는 경고 없음.
- GB10, IREE 3.14 CUDA, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, `--temp 0`의 실제 체크포인트: qwen3-30b-a3b-4bit의 `generate`와 `serve`(continuous batching, 용량 256과 4096의 ragged decode, `/v1/chat/completions` HTTP 200에 같은 텍스트), qwen1.5-moe-a2.7b-chat-4bit(shared expert 경로), mixtral-8x7b-instruct-v0.1-4bit 모두 일관된 답을 냈습니다.

## 6. 알려진 한계

- **expert별 체크포인트 레이아웃.** mlx-community의 Mixtral과 Qwen1.5-MoE 체크포인트는 expert별 텐서(`block_sparse_moe.experts.N.w1`, `mlp.experts.N.gate_proj`)를 저장하지만, XLA 로더는 쌓인 `switch_mlp` 레이아웃만 읽습니다. 컴파일이 고쳐지자 "dense checkpoint is missing 96 (72) graph weight(s)"로 로드 단계에서 멈춥니다. 컴파일 실패가 이 문제를 가리고 있었습니다. 위 Mixtral, Qwen1.5-MoE 실행은 mlx-lm의 sanitize와 같은 방식으로 다시 쌓은 사본을 썼습니다. #4191(공용 텐서 레이아웃 해석기)의 범위에 추가해 추적하며 이 PR에서는 고치지 않습니다.
- **OLMoE NVFP4.** olmoe-1b-7b-0924-nvfp4-gs는 수용 기준 대상이 아니었습니다. XLA 로더가 `mode: nvfp4`를 affine으로 잘못 읽으며, 이는 에픽 #4202의 다른 이슈가 맡습니다. 작은 fixture는 새 테스트에서 컴파일됩니다.
- **테스트 게이트.** 컴파일 테스트는 `MLXCEL_XLA_IREE_COMPILE`이 없으면 조용히 건너뛰므로, 컴파일러를 제공하는 CI job과 호스트에서만 보호가 됩니다. golden만으로는 여전히 f16 legalization 회귀를 잡지 못합니다.
- **패턴의 범위.** 이번 수정은 MoE 블록에 한정됩니다. 다른 emitter 위치에서도 f32 값 하나가 unit dim reshape와 broadcast를 거쳐 여러 dot으로 가면 같은 IREE 동작에 걸릴 수 있습니다. 현재 그렇게 실패하는 곳은 알려져 있지 않습니다.
