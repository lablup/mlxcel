# PR #3609: chunked WKV7 스캔과 token-shift 상태를 갖춘 OpenXLA 백엔드용 RWKV7

**작성일**: 2026-12-01
**리뷰어**: -
**상태**: PR open (closes #3355, epic #564). `.keep-reports`에 따라 커밋되는 pre-merge 리포트. 실제 체크포인트는 IREE `hip`(gfx1151)에서, 커밋된 합성 fixture는 IREE `local-task`에서 검증. CUDA 실행은 없음.
**언어**: Rust, Python, Bash
**위험도**: Medium

## 요약

RWKV7(`model_type: "rwkv7"`)은 attention이 없다. 토큰 mixer는 WKV7 generalized delta rule로 갱신되는 head별 행렬 상태이고, 두 개의 token-shift 벡터와 layer 0이 seed하는 value residual이 모든 이후 layer에서 다시 섞인다. OpenXLA emitter에는 이 중 어느 것도 표현할 방법이 없었고 `from_json_str`은 이 family를 거부했다. 이 PR은 전체 경로를 추가한다. 모든 block에 `MixerKind::Rwkv7`과 `WeightScheme::Rwkv7`, fla-hub config reader, WKV7 커널(`emitter/ssm_rwkv7.rs`), layer 배선(`emitter/model_rwkv7.rs`), 가중치 이름의 lock-step, 커밋된 byte-exact golden, 두 개의 수치 게이트가 그것이다.

prefill은 prompt 행마다 recurrence 스텝을 하나씩 unroll하지 않는다. 한 스텝은 `M_t = diag(w_t) + a_t b_t^T`인 affine map `S -> S M_t + v_t k_t^T`이므로, 행 chunk는 affine 쌍의 inclusive scan이고 합성 규칙은 `(A1 A2, B1 A2 + B2)`이다. chunk 32는 32번의 순차 스텝 대신 `log2(32) = 5`번의 doubling 스텝을 쓰고, 각 스텝은 `[rows, heads, head_dim, head_dim]` 크기의 batched 곱 두 번이다. 패딩 행은 항등원 `(I, 0)`을 합성해 상태와 token shift를 모두 그대로 둔다. 그래서 하나의 그래프가 모든 `real_len`을 처리한다. 상태 ABI는 f32 텐서 세 개이며 순서가 고정된다. `wkv_s [L, H, hd, hd]`, `shift_attn [L, hidden]`, `shift_ffn [L, hidden]`이다.

`hip`에서 revision `7450ee04eb9c66baa7161b7a5c0fe09e5b2817d8`의 `fla-hub/rwkv7-0.1B-g1`로 `scripts/xla/validate_arch.sh`가 exit 0으로 끝났다. 구조 게이트가 통과했고, 게이트 1은 40개 oracle id를 모두 맞춰 `RESULT: TOKEN-EXACT PASS`를, 게이트 2는 `RESULT: REFERENCE-EXACT PASS`와 `BENCH device=hip B=4 N=8 tok_s=85.367 pass=true`를 출력했다. 공용 CLI/server harness는 `CLI/HF ORACLE: 40/40 TOKEN-EXACT PASS`와 `SERVER/CLI: 8/8 EXACT-TEXT AND TOKEN-COUNT PASS (['nonstream', 'sse'])`를 보고했다. 저장소 안에서 재현되는 float64 연산자 게이트는 `3e-4` 허용오차에 대해 `synthetic: tokens exact; worst ragged |logit delta| 1.192e-7`을 출력하며 GPU도 체크포인트도 필요로 하지 않는다.

이 PR이 확립하지 못한 것은 5절에 정리했다. 실제 체크포인트 게이트는 WKV7 chunk 경계를 넘지 않고(prompt 5 token, chunk 32), CUDA나 Apple silicon 실행이 없고, ignored original-checkpoint 테스트를 따로 실행하지 않았고, oracle은 HF의 Triton 경로가 아니라 MLX eager 모델이다.

## 1. 문제 정의

### 1.1 배경

epic #564는 SSM, hybrid, recurrent family를 OpenXLA/IREE 백엔드로 가져온다. #3340이 recurrent family의 batching을 가능하게 하는 per-slot 상태 carry를 세웠고, #3338과 #3339가 Mamba2와 chunked scan을 다뤘다. RWKV7은 다른 recurrence다. head마다 `S`가 `[head_dim, head_dim]` 행렬일 때:

```
S_t = S_{t-1} diag(w_t) + (S_{t-1} a_t) b_t^T + v_t k_t^T
y_t = S_t r_t
```

`w`는 decay `exp(-0.606531 * sigmoid(w_lora(tanh(...))))`, `a`는 `-l2norm(k * k_k)`, `b`는 같은 정규화 key에 vector-valued in-context learning rate `iclr = sigmoid(a_lora(...))`를 곱한 값, `r`은 receptance다. block은 token-shift 상태도 갖는다. 직전 token의 정규화된 time-mix 입력과 channel-mix 입력이며, 각각 6개와 1개의 학습 벡터로 섞인다. layer 0은 추가로 `v_first`를 seed하고, 이후 모든 layer는 `v_lora`를 통해 이를 자기 value에 섞는다.

상태는 KV cache도 아니고 Mamba2의 `[H, P, N]` 상태도 아니다. head별 행렬이며 rank-one과 대각 갱신으로 전진하고, 계약은 chunked prefill이 f32에서 token별 recurrence와 정확히 같은 상태와 출력 행을 내는 것이다.

### 1.2 기존 문제점

- **vector learning rate를 가진 행렬값 recurrence가 없다.** `emitter/ssm.rs`와 `ssm_scan.rs`는 `[T, H, P, N]` 위의 selective scan을 구현한다. `S a b^T`로 갱신되고 `r`로 읽는 상태를 표현하지 못하며, `a` / `b` 피연산자는 스칼라가 아니라 token별 `[heads, head_dim]` 벡터다.
- **recurrent ABI에 token-shift 상태가 없다.** 기존 recurrent family는 mixer에서 파생된 상태 텐서 한두 개만 전달한다. RWKV7은 두 block 각각에 직전 token의 정규화 입력이 필요하고, 다른 family는 이를 보관하지 않는다.
- **config reader가 family를 거부했다.** `Config::from_json`에 `model_type == "rwkv7"` 분기가 없었고, fla-hub layout에는 함정이 둘 있다. WKV head 수는 `hidden_size / head_dim`(0.1B에서 12)인데 HF의 `num_heads` 필드는 32로 다른 값이다. 또 체크포인트의 norm 텐서는 bias를 갖지만(`norm_bias: true`) MLX eager 레퍼런스는 이를 읽지 않는다.
- **CPU에서 쓸 수 있는 HF oracle이 없다.** HF `modeling_rwkv7.py`는 time mix를 `fla` Triton 커널로 보낸다. CPU 전용 oracle 환경에서는 실행되지 않으므로 whole-model 레퍼런스는 mlxcel 자체 MLX eager 모델이어야 하고, 이슈의 사용자 결정이 이를 허용한다.
- **bf16 체크포인트와 f32 그래프의 불일치.** XLA loader는 bf16을 f32로 정확히 widening하지만, oracle도 같은 f32 값에서 기록해야 token-exact 비교가 의미를 갖는다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| RWKV7이 OpenXLA 백엔드에서 계속 실행 불가 | High | 확실 |
| 후속 family 작업(이 PR이 막고 있는 이슈들)이 자체 recurrence를 발명해 MLX 레퍼런스와 어긋남 | High | 게이트된 커널이 없으면 높음 |
| 행별 unrolled recurrence로 prefill 그래프가 prompt와 context capacity에 따라 커짐 | High | chunked 형태가 없으면 높음 |
| token-shift 상태를 빠뜨리거나 prefill과 decode에서 다르게 재계산해 유창하지만 틀린 continuation을 생성 | High | Medium |
| chunk 경계나 padding 버그가 짧은 prompt 게이트를 통과하고 긴 prompt에서 실패 | High | Medium |

## 2. 변경 요약

| 영역 | 파일 | 변경 |
|---|---|---|
| 커널 | `src/lib/mlxcel-xla/src/emitter/ssm_rwkv7.rs` (신규) | `wkv7_step`, `wkv7_prefill`(chunked affine scan), `project_time_mix`, `group_norm`, `finish_time_mix`, `channel_mix`, `prefill_block`, `step_block`, `Rwkv7MixerW` / `LoraW` 가중치 구조체 |
| config | `src/lib/mlxcel-xla/src/emitter/rwkv7_config.rs` (신규) | `Rwkv7Config`, `from_json`, `validate_checkpoint`, decay / L2 / group-norm 상수, `RWKV7_DEFAULT_CHUNK = 32` |
| 모델 배선 | `src/lib/mlxcel-xla/src/emitter/model_rwkv7.rs` (신규) | `Rwkv7LayerState` / `Rwkv7State`(`split`, `split_rows`, `join`, `join_rows`), `take_layer_weights`, `emit_block` |
| emitter 연결부 | `emitter/config.rs`, `emitter/mod.rs`, `emitter/model.rs`, `emitter/recurrent_config.rs`, `emitter/recurrent_checkpoint.rs`, `emitter/model_recurrent.rs` | `WeightScheme::Rwkv7`, `MixerKind::Rwkv7`, `Config::rwkv7`, 상태 텐서 스펙, 체크포인트 검증, 새 모듈로의 dispatch |
| 가중치 | `src/weights.rs`, `src/weight_names.rs`, `src/iree.rs` | `push_rwkv7_layer_specs`, `Rwkv7` scheme 이름, loader의 `x_*` `[1,1,H]` -> `[H]` squeeze |
| golden | `src/lib/mlxcel-xla/assets/rwkv7/` | `config.json`, `decode.mlir`, `prefill.mlir`, `decode_ragged_logits_b4.mlir`, `validation.rs`에 등록 |
| 테스트 | `emitter/rwkv7_tests.rs`, `tests/xla_rwkv7.rs` | 단위/emit 테스트 8개, ignored end-to-end 게이트 2개 |
| oracle | `spike/openxla/rwkv7_oracle.py`, `spike/openxla/rwkv7_mlx_oracle.py` | 합성 fixture를 쓰는 독립 float64 레퍼런스, MLX eager 40-token oracle 기록기 |
| 증거 | `spike/openxla/rwkv7_reference/` | `mlx-eager-oracle.json`, `synthetic-fixture/`, `local-task-synthetic.log`, `hip-validate-arch.log`, `hip-cli-server.log`, `hip-cli-server/`(39개 파일) |
| 도구와 문서 | `scripts/ci/check_env_var_docs.py`, `docs/supported-models.md` | fixture 제작용으로 `MLXCEL_FREEZE_RWKV7` allowlist, XLA 백엔드의 RWKV7 문서화 |

68개 파일, +8977 / -5. 줄 수의 대부분은 커밋된 golden 세 개(671 + 1326 + 638줄)와 `hip-cli-server/`의 요청/응답 캡처다.

### 2.1 emitter가 재현하는 수식

**한 스텝.** `wkv7_step`은 상태와 모든 피연산자를 f32로 캐스팅한 뒤 `w`를 열 축으로 broadcast해 `S diag(w)`를 만들고, `v k^T`와 `(S a) b^T`를 해당 head별 벡터의 broadcast로 만들고, `y = S' r`을 읽는다. `S'`는 갱신 후 상태이며 `src/models/rwkv7.rs`와 같다. `mm4`, `mv4`, `mm3`는 모두 `dot_general_keep_f32`를 거치므로 좁은 그래프가 recurrence를 낮출 수 없다.

**prefill.** `wkv7_prefill`은 prompt를 `chunk_size` 크기의 정적 chunk로 자른다. chunk마다 쌍 `(M_t = diag(w_t) + a_t b_t^T, B_t = v_t k_t^T)`을 만든 뒤 inclusive scan을 돌린다. 앞선 `(A1, B1)`과 뒤의 `(A2, B2)`를 합성하면 `(A1 A2, B1 A2 + B2)`이다. 스캔은 `log2(rows)`번의 doubling 스텝이고 각 스텝은 `[rows, heads, hd, hd]` batched 곱 두 번이다. 출력은 prefix 행렬과 누적 `B`를 따로 사용한다. `y_t = S_in (A_t r_t) + B_t r_t`이므로 행별 상태를 물질화하지 않고 matvec 두 번으로 끝난다. chunk 간 carry는 chunk당 `mm3` 한 번이며 `S <- S M_last + B_last`이다.

**padding.** `real_len` 이상인 행은 `select`로 `M = I`, `B = 0`을 받아 항등원을 합성하고 상태를 바꾸지 않는다. 반환되는 token shift는 `dynamic_slice`로 `real_len - 1` 행에서 가져오고, `real_len == 0`이면 호출자의 입력을 유지하는 `select`가 붙는다. 그래서 prefill 그래프 하나가 상태에 대한 별도 마스킹 패스 없이 모든 실제 길이를 처리한다.

**block의 나머지.** `project_time_mix`는 레퍼런스를 연산 단위로 따른다. token shift, 6개 mix 벡터에 대한 `x + (prev - x) * x_*`, 네 개의 projection, activation 없는 `a_lora`, sigmoid를 쓰는 `g_lora`, tanh를 쓰는 `w_lora`, `exp(-0.606531 * sigmoid(.))` decay, `eps 1e-7`의 L2 정규화 key, `k_k` 스케일링, `k_a` key 보정이다. `finish_time_mix`는 `eps 6.4e-4`의 `LayerNormPerHead`, `r_k` 항, sigmoid gate, `o_proj`를 적용한다. channel mix는 token-shifted `value(relu(key(xx))^2)`이다. layer 0은 bias 없는 `pre_norm`을 갖고 `v_first`를 seed하며 `v_lora`가 없다. 이후 layer는 `v_first`를 요구하고 `sigmoid(v_lora(...))`로 섞는다.

### 2.2 config와 가중치 계약

`rwkv7_config::from_json`은 fla-hub 표기를 읽는다. `decay_low_rank_dim`, `a_low_rank_dim`, `v_low_rank_dim`, `gate_low_rank_dim`, `head_dim`, `norm_eps`, `tie_word_embeddings`, 그리고 선택적인 비-HF 키 `xla_chunk_size`다. `n_q = n_kv = 0`으로 두어 `has_kv_cache()`가 false이고, 모든 layer에 `WeightScheme::Rwkv7`을 설정한다. 세 변형은 추측하지 않고 parse 시점에 거부한다. affine quantization(검증된 packed 경로 없음), `sqrelu` / `relu2`가 아닌 `hidden_act`(channel mix가 `relu^2`), 양의 2의 거듭제곱이 아닌 `xla_chunk_size`(스캔이 2의 거듭제곱으로 shift)다. 이어 `validate_checkpoint`가 safetensors 헤더와 모든 텐서 shape을 대조한다. 허용되는 shift-vector 표기 `[1,1,H]`와 `[H]`, layer 0에만 있는 `pre_norm`, layer 0에 없는 `v_lora`도 포함한다.

`weights::push_rwkv7_layer_specs`와 `rwkv7::take_layer_weights`는 순서가 byte 단위로 같아야 하는 손으로 쓴 두 목록이다. `rwkv7_weight_order_is_lock_step_with_the_checkpoint_names`가 전체 순서를 단언하므로, 재배열은 모델 load가 아니라 단위 테스트에서 실패한다. 사용되지 않는 `*.bias` norm 텐서는 MLX 레퍼런스도 읽지 않으므로 읽지 않는다.

### 2.3 상태 ABI

`Config::state_tensors()`는 그래프 인자 순서대로 정확히 세 스펙을 반환한다.

| 순서 | 이름 | 차원 | 원소 |
|---|---|---|---|
| 0 | `wkv_s` | `[L, H, hd, hd]` | F32 |
| 1 | `shift_attn` | `[L, hidden]` | F32 |
| 2 | `shift_ffn` | `[L, hidden]` | F32 |

prefill은 (없는) KV 결과 뒤에서 세 텐서를 받고 반환한다. 단일 시퀀스 decode는 `@state_import`로 seed된 `util.global`에 보관하며, emit 테스트가 이를 단언하고 `@kv_import`와 `kcache`의 부재도 확인한다. ragged decode는 `[B, ...]`로 받고 반환한다. `step_block`은 `[B, H]` 행 위에서 돌고 각 행이 자기 상태를 전진시키므로 continuous batching에 slot별 특수 처리가 필요 없다. `RecurrentLayers`는 `rwkv7: Option<Rwkv7State>` 필드를 얻어 split/join을 위임하고, Mamba 경로는 그대로 둔다.

## 3. 기술적 선택과 그 이유

### 3.1 행별 recurrence 대신 chunked affine 스캔

**컨텍스트.** 이슈는 chunked prefill을 요구하고, 수치 목표가 더 작은 chunk를 강제할 수 있다고 경고한다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|---|---|---|
| prompt 행마다 recurrence 스텝 하나 | 코드가 가장 단순하고 구성상 정확 | 비용이 capacity에 따라 증가. 4096행 prompt는 layer당 4096번 unroll |
| gated delta rule처럼 triangular solve를 쓰는 chunk | #3352 기계를 재사용 | 여기서 WKV7 갱신은 이미 affine map이므로 solve는 일을 줄이지 않고 더함 |
| **선택: 정적 chunk 안의 affine 쌍 inclusive scan** | chunk당 `log2(chunk)` doubling 스텝, 각각 `[rows, heads, hd, hd]` batched 곱 두 번. 패딩 행은 항등원 | chunk 크기가 artifact 정체성의 일부. chunk를 채우지 않는 `real_len`은 패딩 행 비용을 냄 |

**선택 이유.** `(S a) b^T`는 `S (a b^T)`와 같으므로 스텝 전체가 `S`에 대해 affine이고, affine map은 결합 법칙이 성립한다. prefix 성질 덕분에 행별 상태를 물질화하지 않고도 각 행의 transition 행렬을 얻고, 출력 읽기가 matvec 두 번이 된다. chunk가 정적인 이유는 스캔의 2의 거듭제곱 shift 구조를 unroll해야 하고, 정적 chunk가 기존 golden/cache 정체성 규칙 아래에서 artifact를 byte 단위로 고정하기 때문이다. 기본값 32는 5번의 doubling 스텝과 chunk당 11번의 batched 곱(스캔 10번 + carry 1번)을 한정한다.

**트레이드오프.** 5-token prefill은 32행 chunk로 패딩되고 5개 유효 행을 위해 11번의 곱을 한다. `xla_chunk_size`가 탈출구지만 값을 바꾸면 그래프 바이트와 cache key가 바뀐다. 이슈에 기록된 fallback은 수치 목표를 놓쳤을 때 더 작은 chunk를 쓰는 것이다. chunk 4에서 측정된 worst logit delta `1.192e-7`은 그 fallback을 필요로 하지 않았다.

### 3.2 token shift를 재계산이 아니라 전달 상태로

**컨텍스트.** time mix와 channel mix 모두 직전 token의 정규화 입력이 필요하고, decode 스텝은 현재 token에서 이를 복원할 수 없다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|---|---|---|
| token window cache에서 재계산 | 새 상태 텐서 불필요 | layer별 직전 token의 pre-norm activation을 보관해야 하므로 상태가 늘어남 |
| 현재 activation과 `x_*` 벡터만으로 유도 | ABI가 가장 저렴 | 구성상 틀림. shift는 직전 token의 정규화 값이지 현재 token의 함수가 아님 |
| **선택: 명시적 `[L, hidden]` f32 상태 텐서 두 개** | 정확하고 layer당 행 하나. 추가 의존성 없음 | 총 세 텐서. prefill이 마지막 실제 행을 써야 함 |

**선택 이유.** MLX 레퍼런스가 block별로 마지막 정규화 행을 보관하므로 port도 같은 값을 보관한다. `dynamic_slice`로 `real_len - 1` 행에서 쓰고 `real_len == 0`이면 입력을 유지하면, 새 token이 없는 slot에 대한 패딩 prefill이 멱등이 된다. ragged decode는 slot별로 이를 전달하므로 slot 재활용이 정확해진다.

**트레이드오프.** layer당 예산은 WKV 행렬 상태 위에 `2 * hidden` f32이고, 8-텐서 `XLA_MAX_STATE` 예산에는 아직 여유가 있다. 세 텐서라는 것은 `join`에서 layer당 `dynamic_update_slice`가 세 번이라는 뜻이며, 이는 그래프에는 나타나지만 정확성에는 영향이 없다.

### 3.3 whole-model oracle은 MLX eager, 그 아래에 float64 연산자 oracle

**컨텍스트.** HF의 RWKV7 remote code는 `fla` Triton 커널을 요구하고 CPU oracle 환경에서 실행되지 않는다. 이슈의 사용자 결정은 바로 이 경우에 mlxcel 자체 MLX eager 모델을 oracle로 허용한다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|---|---|---|
| CPU에서 HF remote code | 가장 독립적 | Triton 커널이 필요해 실행 불가 |
| mlxcel MLX eager만 사용 | 프로젝트 자체 빌드에서 재현 가능 | port와 레퍼런스 구현을 공유하므로 레퍼런스 버그가 보이지 않음 |
| **선택: 실제 체크포인트는 MLX eager, 연산자 게이트에는 독립 float64 재구현** | 실제 체크포인트 게이트는 프로젝트가 신뢰하는 모델을 씀. fixture 게이트는 emitter를 별도 구현과 대조 | float64 oracle도 `src/models/rwkv7.rs`에서 작성했으므로 독립 코드이지 독립 명세는 아님 |

**선택 이유.** `rwkv7_mlx_oracle.py`는 production CLI를 `MLXCEL_BACKEND=mlx`, temperature 0, `--no-chat-template`로 실행하고 `prompt_ids` / `ref_token_ids`를 기존 `oracle_continuation.py` 형태로 기록하므로 `xla_oracle_check`와 `xla_batch_bench`가 그대로 소비한다. `rwkv7_oracle.py`는 두 번째 층이다. MLX 레퍼런스에서 forward를 float64로 다시 구현하고, fla-hub 텐서 이름 그대로의 작은 체크포인트를 쓰고, 단계별 logit과 함께 7개의 greedy 궤적을 기록한다. fixture는 `hidden/head_dim`이 2인데도 `num_heads: 5`를 일부러 써서 reader의 "HF `num_heads` 무시" 규칙을 검사하고, `chunk_size: 4`에 5행 prompt를 넣어 recurrence가 chunk 경계를 넘게 한다.

**트레이드오프.** emitter와 MLX 레퍼런스가 같은 의미 오해를 공유하면 두 whole-model 게이트가 모두 통과한다. float64 oracle의 독립 코드만이 부분적인 검사이고, 그것도 같은 소스에서 작성했다. 이 사실은 덮지 않고 한계로 기록한다. 합성 fixture는 작은 shape만 고정하며 12-head, 64-wide production 형상은 아니다.

### 3.4 f32 고정과 oracle을 위한 정확한 bf16→f32 widening

**컨텍스트.** 체크포인트는 bf16이고 XLA loader는 f32로 정확히 widening한다. token 비교가 의미를 가지려면 MLX oracle도 같은 값에서 실행되어야 한다.

**결정.** RWKV7의 `Config::pins_f32_precision()`은 true다. 모든 contraction이 `dot_general_keep_f32`를 쓰고 상태 텐서는 f32다. oracle은 bf16 체크포인트가 아니라 `models/hf/rwkv7-0.1b-f32`, 즉 byte 단위로 같은 bf16→f32 widening에서 기록했다.

**트레이드오프.** RWKV7에 bf16이나 f16 상주 가중치 경로는 없다. quantization은 이 가중치 layout에 검증된 packed 경로가 없어 parse 시점에 거부된다. 좁은 그래프는 후속 작업이며 숨은 가정이 아니다.

### 3.5 레퍼런스가 보증할 수 없는 변형은 거부

**컨텍스트.** fla-hub layout에는 레퍼런스가 쓰지 않는 필드와 emitter가 구현하지 않은 변형이 있다.

**결정.** reader는 HF의 `num_heads`를 무시하고(레퍼런스와 같음) `*.bias` norm 텐서를 무시하며(레퍼런스와 같음), quantization, 비-`sqrelu` activation, 2의 거듭제곱이 아닌 chunk, 0 차원, `head_dim`의 배수가 아닌 `hidden_size`, 양수가 아닌 `norm_eps`를 거부한다. 이어 체크포인트 validator가 읽을 모든 텐서를 대조하며, layer 0에만 있는 `pre_norm`과 layer 0에 없는 `v_lora`도 포함한다.

**트레이드오프.** 미래의 quantized 또는 f16 경로에서 실행될 체크포인트가 오늘은 크게 실패한다. 이는 의도된 동작이다. 조용한 wrong-FFN이나 wrong-decay 실패는 parse 오류보다 진단 비용이 훨씬 크다.

### 3.6 가중치 목록과 emitter 목록을 테스트로 lock-step 유지

**컨텍스트.** emitter는 위치로 가중치 인자를 선언하고 loader는 정확히 같은 텐서를 같은 순서로 push해야 한다.

**결정.** `push_rwkv7_layer_specs`와 `rwkv7::take_layer_weights`는 별도 함수다(loader를 IREE runtime 없이 테스트할 수 있게). 그리고 단위 테스트가 작은 체크포인트의 전체 이름 순서를 단언한다. `x_*` shift 벡터는 `iree.rs::whole_graph_shape`에서 `[1,1,H]`에서 `[H]`로 squeeze한다. 그래프는 rank-1 인자를 선언하는데 fla-hub export는 연속 바이트가 같은 rank-3 텐서로 저장하기 때문이다.

**트레이드오프.** squeeze는 기존 conv1d와 SSM transpose처럼 이름 패턴 기반이다. 범위가 좁고(`model.layers.*.attn.x_*`) 체크포인트 validator가 덮지만, 여전히 선언된 스펙이 아니라 loader 경계의 shape 규칙이다.

## 4. 검증

### 4.1 단위, emit, golden 테스트

`emitter/rwkv7_tests.rs`는 8개 테스트를 추가한다. schedule과 상태 ABI(세 mixer, KV cache 없음, 세 상태 스펙, recurrent 그래프 거부), fla-hub 표기(`hidden/head_dim`에서 12 head, HF `num_heads: 32` 무시), 거부 사례, 전체 가중치 순서, prefill / decode / ragged에 세 상태 텐서가 threaded되고 `scatter`, `stablehlo.while`, `custom_call`이 없음, chunk 크기가 op 수에 미치는 영향, packed 스펙 거부, gated golden 재동결이다. `tests/xla_rwkv7.rs`는 ignored end-to-end 게이트 두 개(합성 parity, original-checkpoint oracle)를 추가한다.

PR 본문은 `cargo test -p mlxcel-xla --lib`가 602 passed, 0 failed, 23 ignored이고 기존 golden이 모두 byte-identical이라고 보고한다. `cargo clippy -p mlxcel-xla --all-targets --features iree -- -D warnings`는 exit 0, `cargo fmt --check`는 clean, `make verify-env-var-docs`(unittest 15개), `make verify-versions`, `make verify-kernel-dtype-keys`는 통과다. 커밋된 `hip-validate-arch.log`는 구조 게이트 자체를 보여준다. `10 passed; 0 failed; 0 ignored; 0 measured; 615 filtered out`, `[structural] PASS`. 10과 615를 합치면 전체 lib 실행과 같은 625개다.

커밋된 golden은 production 그래프가 아니라 작은 shape artifact다. 합성 config는 `hidden 8`, `inter 16`, layer 3, `head_dim 4`, `vocab 40`, `xla_chunk_size 128`이고 context capacity 256으로 emit되어 chunk 두 개다. 파일에서 센 값은 `decode.mlir` 671줄 / `stablehlo.*` op 663개 / `dot_general` 47개, `prefill.mlir` 1326줄 / 1340 op / `dot_general` 149개, `decode_ragged_logits_b4.mlir` 638줄 / 654 op / `dot_general` 47개다. 이들은 그래프 정체성을 고정하지 성능을 고정하지 않는다.

### 4.2 저장소 내부 float64 게이트

```
python spike/openxla/rwkv7_oracle.py --out /tmp/rwkv7-synthetic-fixture
MLXCEL_RWKV7_FIXTURES=/tmp/rwkv7-synthetic-fixture \
MLXCEL_XLA_PRECISION=f32 \
cargo test --features xla-iree,test-utils --test xla_rwkv7 -- --ignored rwkv7_synthetic_parity
```

커밋된 로그(`local-task-synthetic.log`)의 끝은 다음과 같다.

```
synthetic: tokens exact; worst ragged |logit delta| 1.192e-7
test rwkv7_synthetic_parity ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.04s
```

테스트는 logit별로 `3e-4`(`tests/xla_rwkv7.rs`의 `TOL`)를 허용하고 모든 스텝에서 argmax 동일성도 단언한다. fixture는 `chunk_size 4`로 prompt 길이 1, 2, 3, 4, 5, 2, 7을 다루므로 한 사례가 chunk 경계를 넘고, 단일 시퀀스 경로와 ragged prefill+decode 경로를 모두 돌며 마지막에 slot 재활용 패스를 수행한다. 이 게이트는 GPU도 체크포인트도 필요로 하지 않는다.

### 4.3 `hip`의 실제 체크포인트 게이트

`scripts/xla/validate_arch.sh --model models/hf/rwkv7-0.1b --device hip --oracle spike/openxla/rwkv7_reference/mlx-eager-oracle.json --batch 4 --requests 8 --maxcap 24`가 exit 0으로 끝났다. 테스트한 두 바이너리는 브랜치에서 재빌드했고, fixture 재동결 후의 재빌드도 같은 해시를 냈다.

```
aed05e626031c5a71cbd5b24c88b3fa7bd15572aa07ab93264dce54bf878af56  target/release/mlxcel
8ddc85656ad240c4da111a7a4914f5cc7bf8bab729ad086b981edea364b5e89f  target/release/mlxcel-server
```

게이트 1:

```
device = hip, prompt = 5 tokens, reference = 40 tokens
RESULT: TOKEN-EXACT PASS (OpenXLA greedy == HF oracle)
```

oracle prompt는 `The capital of France is`, id는 `[510, 5347, 273, 6181, 310]`이고 40개 continuation이 모두 정확히 일치한다.

```
[3600, 1704, 3600, 1704, 35985, 1704, 1704, 43241, 53792, 1704, 1704, 1704,
 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704,
 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704,
 1704, 1704, 1704, 1704]
```

게이트 2(`xla_batch_bench`, slot `B_max = 4`, 요청 `N = 8`, full prompt 5, `eos = [0]`):

```
phase 2: 46 pump steps, 8 requests served, 170 tokens
throughput: 85.37 tok/s batched (vs 66.01 tok/s sequential baseline, 1.3x)
RESULT: REFERENCE-EXACT PASS (every request matches its single-seq reference)
BENCH	device=hip	B=4	N=8	tok_s=85.367	pass=true
```

스크립트는 `structural (byte-exact) : PASS`, `token-exact single-seq : PASS`, `serve reference-exact : PASS`, `RESULT: PASS (both execution gates)`로 끝난다.

게이트 1 메시지의 "HF oracle" 표기는 `xla_oracle_check`가 레퍼런스 인자를 그렇게 부르기 때문이고, 파일은 이슈의 사용자 결정이 요구하는 MLX eager oracle이다. 표기는 형식적이지만 로그를 읽을 때 알아둘 만하다.

### 4.4 CLI와 동시 server

Falcon-H1과 Jamba에도 쓰인 공용 `spike/openxla/falcon_h1_cli_server_check.py` harness가 보고했다.

```
CLI/HF ORACLE: 40/40 TOKEN-EXACT PASS
...
SERVER/CLI: 8/8 EXACT-TEXT AND TOKEN-COUNT PASS (['nonstream', 'sse'])
```

non-streaming 4개와 SSE 4개 completion을 동시에 보냈고, 모두 별도 CLI 레퍼런스와 표시 텍스트 및 token 수가 일치했다. `provenance.json`은 `head 45ee31712`, `device hip`, `precision f32`, `server_ctx_size 2048`, `context_capacity_override 256`, `max_batch_size 4`, 체크포인트 revision, 위 두 바이너리 해시를 기록한다. `hip-cli-server/`의 39개 파일이 요청/응답 본문, server 로그, exit 기록을 보관한다.

### 4.5 재현 입력

| 항목 | 값 |
|---|---|
| 체크포인트 | `fla-hub/rwkv7-0.1B-g1`, revision `7450ee04eb9c66baa7161b7a5c0fe09e5b2817d8`, bf16, 399 텐서 |
| oracle 기록 모델 | `models/hf/rwkv7-0.1b-f32`, byte 단위로 같은 bf16→f32 widening |
| tokenizer | 체크포인트에 없어 `SmerkyG/RWKV7-Goose-0.1B-Pile-HF`의 `tokenizer.json`을 추가. 양쪽이 같은 id 시퀀스를 쓰도록 함께 사용 |
| 기준 commit | `45ee31712`(바이너리 provenance와 증거 디렉터리 모두) |
| 디바이스 | ROCm gfx1151(Strix Halo), IREE `hip` |

## 5. 한계

- **CUDA 실행이 없다.** 이슈의 필수 target은 `hip`이고 실제 체크포인트 게이트는 이 디바이스에서만 돌았다. CUDA, Metal, Apple silicon 결과는 없으며 `local-task` 결과는 작은 합성 fixture만 다룬다.
- **실제 체크포인트 게이트는 WKV7 chunk 경계를 넘지 않는다.** 게이트 1의 prompt는 5 token이고 기본 chunk는 32이므로 실제 체크포인트는 부분 chunk 하나만 실행한다. chunk 경계 합성은 합성 fixture(`chunk_size 4`, 5행 prompt), slot 재활용 패스, emit 테스트가 덮지만 0.1B 체크포인트가 덮지는 않는다. 생성된 40 token은 40번의 순차 decode 스텝이지 chunked prefill이 아니다.
- **ignored original-checkpoint 테스트를 따로 실행하지 않았다.** `rwkv7_original_checkpoint_oracle_tokens`는 ignored이며 `MLXCEL_RWKV7_MODEL`과 `MLXCEL_RWKV7_ORACLE`을 요구한다. 40/40 증거는 `validate_arch.sh` 게이트 1(`xla_oracle_check`)에서 나왔고 이는 같은 oracle을 소비하는 다른 harness다. ROCm 호스트에서 ignored 테스트를 별도로 실행한 기록은 없다.
- **`cargo test -p mlxcel-xla --lib --features iree`는 이 환경에서 link되지 않는다.** 로컬 toolchain의 기존 조건이며 이 PR의 실패가 아니다. 실행한 테스트는 기본 feature lib 테스트와 feature-gated `xla_rwkv7` integration 테스트다.
- **golden은 한 번 재동결했다.** IREE verifier shape 수정 후 다시 생성했으므로 커밋된 바이트는 수정 후 그래프다. 이후 재빌드가 같은 바이너리 해시를 냈으므로 기록된 실행은 그 코드를 고정하지만, 동결 이력은 golden이 최종 그래프 형태에 대한 증거일 뿐임을 뜻한다.
- **tokenizer는 제3자 것이다.** 체크포인트에 `tokenizer.json`이 없어 `SmerkyG/RWKV7-Goose-0.1B-Pile-HF`의 RWKV world tokenizer를 추가했다. 게이트는 token id 시퀀스를 비교하므로 tokenizer 불일치는 게이트를 실패시켰을 것이지만, tokenizer는 체크포인트 자체의 provenance가 아니다.
- **whole-model oracle은 MLX eager 모델이다.** HF의 Triton 경로는 CPU에서 돌지 않는다. MLX 레퍼런스와 XLA emitter가 같은 의미 오류를 공유하면 게이트 1, 게이트 2, CLI/server 비교가 모두 통과한다. float64 연산자 oracle은 독립 코드지만 같은 레퍼런스에서 작성했다.
- **production 형상은 수치적으로 게이트되지 않는다.** float64 fixture는 `hidden 8`, `head_dim 4`이고 golden도 같은 작은 shape다. 0.1B 체크포인트(`hidden 768`, `head_dim 64`, head 12, layer 12)는 token만 게이트되고 logit delta는 측정하지 않았다.
- **1회 측정.** `85.367 tok/s`는 `B=4`, `N=8`의 `xla_batch_bench` 단일 실행이고 `1.3x`는 그 실행 자체의 순차 baseline 대비다. 반복, warmup, 분산이 보고되지 않으므로 회귀나 scaling 주장을 읽어서는 안 된다.
- **좁은 정밀도나 quantized 경로가 없다.** f32만 지원하고 quantization은 parse 시점에 거부된다. f16이나 packed-weight 경로는 자체 수치 게이트가 필요하다.
- **chunk 크기는 artifact 정체성이다.** `xla_chunk_size`를 바꾸면 emit 바이트와 cache key가 바뀐다. 기본값 32는 0.1B 체크포인트로 tuning하지 않았고, 측정한 chunk 크기 변화는 합성 fixture의 4뿐이다.

## 6. 학습 포인트

- **affine recurrence는 합성되므로 prefix 스캔이 순차 루프를 대체한다.** `S -> S M + B`는 합성에 닫혀 있다. `(A1, B1)` 다음 `(A2, B2)`는 `(A1 A2, B1 A2 + B2)`다. 그래서 token별 루프가 `log2(chunk)`번의 doubling 스텝, 즉 `[rows, heads, hd, hd]` batched 곱으로 바뀐다. 전제는 상태 갱신이 affine이라는 것이고, `(S a) b^T = S (a b^T)`이므로 여기서 성립한다.
- **항등원이 padding을 공짜로 만든다.** 패딩 행은 `(I, 0)`을 기여하므로 스캔에서 no-op이고 `iota < real_len`에 대한 `select` 하나로 충분하다. 별도의 마스킹 상태 갱신이 필요 없다.
- **token shift는 상태이고 decode 스텝은 이를 복원할 수 없다.** 직전 token의 정규화 activation은 현재 token의 함수가 아니다. block이 이를 보관하면 prefill과 decode가 하나의 정의를 공유하고, slot 재활용은 특수 사례가 아니라 상태 reset이 된다.
- **token별 value residual은 상태가 아니다.** `v_first`는 한 그래프 빌드 안에서 layer 0에서 마지막 layer로 전달되고 호출마다 초기화된다. 이를 상태로 모델링하면 요청 사이에 값이 새어 나간다. 구현은 이를 build 시점 값으로 `Rwkv7State.v_first`에 둔다.
- **HF 경로가 실행되지 않을 때는 oracle을 계층화한다.** token용 oracle(MLX eager, 기존 harness가 소비)과 logit용 oracle(독립 float64, 저장소 내부 테스트가 소비)을 분리하면 "모델이 올바른 token을 내는가"와 "연산자가 산술적으로 맞는가"가 나뉘고, 두 번째는 GPU 없이 돈다.
- **dtype이 다르면 같은 것끼리 비교한다.** XLA loader는 bf16을 f32로 정확히 widening하므로 oracle은 같은 체크포인트의 f32 widening에서 기록했다. bf16에서 기록했다면 서로 다른 반올림을 비교하게 되어 token-exact 게이트가 무의미해졌을 것이다.
- **손으로 쓴 두 가중치 목록에는 규율이 아니라 테스트가 필요하다.** emitter의 인자 순서와 loader의 텐서 순서는 타입 수준 연결이 없는 별도 코드 경로다. 순서 있는 이름 단언 하나가 재배열을 잡고, 그렇지 않으면 모델이 load되고 엉터리를 생성하는 형태로 드러났을 것이다.

## 7. 관련 작업

- #3352 / PR #3607 및 `TECHNICAL_REPORTS/0.9/3607-gated-delta-rule-xla-20261201.ko.md`: chunked gated delta-rule primitive. RWKV7의 recurrence도 행렬값 delta rule이지만 갱신이 이미 affine이므로 이 PR은 triangular solve 대신 affine 스캔을 쓴다.
- #3340: 이 PR이 재사용하는 per-slot recurrent 상태 carry와 `[B, ...]` ragged 상태 ABI.
- #3338 / #3339: Mamba2 mixer와 chunked SSD 스캔. 정적 chunk recurrence와 probe/oracle 패턴의 가장 가까운 선례.
- #3355: 이슈. 모든 수용 기준이 위에서 인용한 수치와 함께 체크되어 있다.
- #3357, #3358: 이 PR이 막고 있는 이슈.
- `spike/openxla/SSM_HYBRID_DESIGN.md`: epic 수준 설계 기록.
- `src/models/rwkv7.rs`: emitter가 연산 단위로 따르는 MLX eager 레퍼런스.

## 8. 후속 조치

- ROCm 호스트에서 `rwkv7_original_checkpoint_oracle_tokens`를 자체 기록 실행으로 돌려, ignored 게이트가 `validate_arch.sh`와 분리된 증거를 갖게 한다.
- 긴 prompt 실제 체크포인트 게이트(32 token 초과, 가능하면 64 초과)를 추가해 production 형상이 최소 하나의 chunk 경계를 넘고 chunk 간 carry가 실제 가중치에서 실행되게 한다.
- 실제 체크포인트에서 token 동일성뿐 아니라 logit delta 게이트를 기록해, 근접한 recurrence 오류가 greedy argmax 뒤에 숨지 못하게 한다.
- CUDA target을 쓸 수 있게 되면 CUDA 실행을 추가한다. 오늘 검증된 디바이스는 `hip`뿐이다.
- RWKV7에 f16이나 packed-weight 경로가 필요한지 결정하고, 필요하면 자체 수치 게이트를 붙인다.
- 0.1B 체크포인트에서 `xla_chunk_size`(16, 32, 64)를 측정한 뒤 32를 안전한 기본값 이상으로 취급한다.
- #3341의 prompt-cache guard를 유지한다. recurrent 모델은 XLA 경로에서 prompt cache나 APC를 쓸 수 없고 RWKV7도 예외가 아니다.
