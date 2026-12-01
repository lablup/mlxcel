# PR #3606: XLA 백엔드에 RecurrentGemma RG-LRU와 sliding attention 추가

**날짜**: 2026-12-01
**상태**: Open PR (#3356 close, 에픽 #564의 한 단위). 머지 전 리포트이며 브랜치에 커밋 2개, 아직 merge commit 없음
**리뷰어**: -
**언어**: Rust, StableHLO
**위험도**: 중간 (OpenXLA 경로에 새 아키텍처를 추가하고, 기존 모든 SSM 계열이 지나는 스레딩 코드를 리팩터링한다. MLX 백엔드는 변경하지 않는다)

## 요약

이 PR은 RecurrentGemma(Griffin)를 OpenXLA/IREE 백엔드에서 로드, 생성, 서빙할 수 있게 한다. config 리더가 HF의 `block_types` 스케줄을 기존 per-layer mixer 계약에 매핑하고, 새 RG-LRU mixer는 #3348의 diagonal scan을 `N = 1`로 재사용한다. attention 레이어는 attention 레이어만으로 압축된 KV cache 위에서 local sliding-window attention을 쓰고, 모든 블록은 `intermediate_size // 2` 크기의 공용 gated GELU MLP로 끝난다.

또한 recurrent state 스레딩을 "`SsmConfig`의 하드코딩된 슬라이스 shape"에서 "`Config::state_tensors()`가 선언한 것"으로 일반화해, RG-LRU와 Mamba 계열이 하나의 코드 경로를 공유한다. 기존 hybrid fixture 4개의 커밋된 golden은 그대로이고, 새 아키텍처는 synthetic tiny fixture로 byte-exact 구조 게이트에 합류한다.

## 1. 문제 정의

### 1.1 배경

에픽 #564는 OpenXLA/IREE 이미터(`src/lib/mlxcel-xla`)를 attention-only 및 dense hybrid 모델에서 SSM, hybrid, recurrent 아키텍처로 확장한다. RecurrentGemma는 그중 recurrence가 Mamba식 selective scan이 아닌 첫 계열이다. gated linear recurrence(RG-LRU)와 local sliding-window attention을 교차 배치하고, state는 diagonal f32 recurrence와 depthwise conv tail로 구성된다.

이 PR 전에는 `Config::from_json_str`이 `model_type = "recurrent_gemma"`를 거부해서 백엔드가 checkpoint를 아예 로드하지 못했다. 의미론의 기준 구현은 `src/models/recurrent_gemma.rs`의 MLX 구현이었다.

### 1.2 기존 문제점

- **config 리더 없음**: `from_json_str`에 `recurrent_gemma` 분기가 없었고, `block_types`를 `Config::layer_mixers`로 매핑하는 코드도 없었다.
- **mixer 없음**: recurrent 경로가 `SsmMixerW`로 분기하는데, variant는 Mamba2, Mamba1, PLaMo 2뿐이었다.
- **스레딩이 한 계열을 전제**: `RecurrentLayers`가 `SsmConfig`의 `n_heads`, `head_dim`, `state_size`, `conv_dim`으로 state 텐서를 슬라이스했다. state ABI가 다른 두 번째 recurrent 계열은 별도 스레딩 경로 없이는 재사용할 수 없었다.
- **checkpoint와의 shape 계약 없음**: recurrent checkpoint 검증기가 SSM dim만 알아서, RecurrentGemma 로드 시 텐서 이름이나 shape 불일치를 조기에 잡지 못했다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| 스레딩 리팩터링이 기존 Mamba 계열의 방출 그래프를 바꾼다 | 높음 | 낮음 (golden을 byte 비교하고, 기존 recurrent fixture 4개가 계속 게이트한다) |
| HF 의미론 세부(embedding scale, position-0 reset, partial RoPE)가 틀린다 | 높음 (crash가 아니라 조용한 logit drift) | real-checkpoint 게이트를 재현하기 전까지 중간 |
| sliding window를 원래 layer index가 아니라 압축된 KV row index에 적용한다 | 높음 | 낮음 (코드가 원래 index로 `is_sliding_layer`를 평가하고, 스케줄은 테스트가 덮는다) |
| real-checkpoint 수치 검증이 주장만 있고 저장소에서 재현되지 않는다 | 중간 | 존재함 (6절) |

## 2. 변경 요약

21개 파일, +4807 / -94. 추가분의 약 3분의 2는 커밋된 StableHLO golden이다.

| 영역 | 파일 | 변경 |
|------|------|------|
| config 리더와 디스패치 | `emitter/recurrent_gemma_config.rs` (신규), `emitter/config.rs`, `emitter/recurrent_config.rs`, `emitter/mod.rs` | `recurrent_gemma` 파싱, `MixerKind::RgLru` / `Attention` 스케줄 구성, `head_dim`, rotary 폭, sliding window, embedding normalizer 유도 |
| RG-LRU mixer | `emitter/ssm_rglru.rs` (신규), `emitter/ssm.rs`, `emitter/model.rs`, `emitter/model_recurrent.rs` | `SsmMixerW::RgLru` 추가, prefill/decode mixer, `state_tensors()` 기반 범용 state 슬라이싱 |
| 로더와 checkpoint 검사 | `weights.rs`, `weight_names.rs`, `emitter/recurrent_checkpoint.rs`, `emitter/recurrent_gemma_checkpoint.rs` (신규) | HF 가중치 이름, `push_rglru_layer_specs`, 텐서별 shape 교차 검사 |
| fixture와 게이트 | `assets/recurrent_gemma/config.json` + `.mlir` golden 4개 (신규), `validation.rs` | synthetic tiny fixture, 구조 게이트 등록 |
| 테스트 | `emitter/recurrent_gemma_tests.rs` (신규) | 테스트 10개, 1개는 ignore(real checkpoint) |
| 문서와 CI | `src/lib/mlxcel-xla/README.md`, `scripts/ci/check_env_var_docs.py` | 아키텍처 설명, 테스트 전용 환경변수 2개 allowlist 등록 |

커밋:

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `9dfcbc914` | feat | `feat(xla): add RecurrentGemma RG-LRU and sliding attention (#3356)` |
| `fff294324` | fix | `fix(ci): allowlist the RecurrentGemma XLA test env vars` |

## 3. 기술적 선택과 그 이유

### 3.1 RG-LRU 커널을 새로 쓰지 않고 #3348 diagonal scan을 `N = 1`로 재사용

**컨텍스트**: RG-LRU는 `h_t = exp(log_a_t) * h_{t-1} + sqrt(1 - exp(2 log_a_t)) * (i_t * x_t)`이고, 여기서 `log_a_t = -8 * r_t * softplus(recurrent_param)`이다. state는 diagonal이며 `lru_width` 채널마다 f32 값 하나다.

**고려한 대안**:

| 대안 | 장점 | 단점 |
|------|------|------|
| RecurrentGemma 전용 스캔을 새로 unroll | 방정식에 맞춤 | 스캔 코드 중복, 새 lowering 위험, 공유 테스트 없음 |
| `stablehlo.while` 루프 | 일반적 | 확립된 lowering 계약이 아니고, 구조 게이트가 `stablehlo.while`을 금지 |
| **선택: `diag_scan_prefill` / `diag_scan_step`을 `N = 1`로 사용** | 이미 lowering되고 chunked, f16 경로에서도 f32 유지, Mamba1이 쓰는 동일 코드 | reset과 padding을 `log_a` predicate로 표현해야 함 |

**선택 이유**: 스캔은 정확히 `h' = exp(log_a) * h + bx`를 계산하므로, RG-LRU는 `bx = i_t * conv(x_t) * sqrt(1 - exp(2 log_a))`를 고르는 문제로 줄어든다. prefill 형태는 프롬프트를 chunk로 나눠 SSM 경로와 같은 방식으로 operand 크기를 제한한다.

**트레이드오프**: HF가 position 0에서 분기하는 부분과 padded row는 그래프의 제어 흐름이 아니다. 둘 다 decay 값에 접어 넣는다(5.2절). 식이 하나로 유지되는 대신, 경계 row의 정확성이 두 상수(`log_a = -1e4`는 reset, `log_a = 0`은 padding)에 의존하므로 이후 읽는 사람에게 반드시 설명해야 한다.

### 3.2 `Config::state_tensors()`를 통한 recurrent 스레딩 일반화

**컨텍스트**: `RecurrentLayers::split`과 `split_rows`가 `SsmConfig`에서 읽은 shape와 Mamba1 대 Mamba2/PLaMo 2를 가르는 `match ssm.kind`로 `h_all`, `conv_all`을 슬라이스했다.

**고려한 대안**:

| 대안 | 장점 | 단점 |
|------|------|------|
| `ssm` match 옆에 `if c.rglru.is_some()` 분기 추가 | diff 최소 | 슬라이싱 로직이 세 벌이 되고, 다음 recurrent 계열에서 같은 문제가 반복됨 |
| **선택: `Config::state_tensors()`에서 lead dim 유도** | 모든 recurrent 계열이 하나의 스레딩 경로 사용, state ABI 선언이 단일 출처 유지 | 이미 출시된 계열이 공유하는 코드를 건드리므로 그 golden이 회귀 테스트가 됨 |

**선택 이유**: `state_tensors()`는 이미 권위 있는 ABI다. 모든 recurrent state의 이름, dims, 원소 타입을 선언하며 그래프 시그니처와 런타임이 이를 사용한다. `spec.dims[1..]`로 슬라이스하면 가중치와 스레딩이 하나의 선언에서 파생된다. 기존 Mamba fixture는 계속 byte-exact 게이트를 통과한다.

**트레이드오프**: 새 계열 PR의 영향 범위가 조금 넓어진다. `state_tensors()` 호출이 그래프 구성 경로에 들어가 필드 읽기 대신 계산되지만, 이는 빌드 시점 비용이다.

### 3.3 HF의 파생 dim을 이미터가 아니라 config 리더에서 처리

**컨텍스트**: RecurrentGemma의 HF config와 모듈은 여러 곳에서 필드 이름과 실제 사용이 어긋난다.

**결정**: 파생은 이미터가 아니라 리더가 적용한다.

- `head_dim = hidden_size / num_attention_heads`, 저장된 값이 있어도 덮어쓴다.
- `inter = intermediate_size / 2`이며 `RecurrentGemmaMlp`와 같다.
- `rotary_dim = int(head_dim * partial_rotary_factor)`이며 positive, even, `head_dim` 이하인지 검증한다.
- embedding normalizer는 `sqrt(hidden_size)`를 bf16으로 반올림한 값(`bf16_round`, round-half-to-even)이다. HF가 `normalizer` 버퍼를 bfloat16으로 보관하고 사용 시 변환하기 때문이다.
- `embeddings_scale_by_sqrt_dim`은 타입만 검사하고 분기하지 않는다. 공개 checkpoint에 플래그가 있어도 HF forward는 항상 scale을 적용한다.
- `tie_word_embeddings` 기본값은 `true`이고, 공개 checkpoint는 `lm_head.weight`를 포함하지 않는다.

**트레이드오프**: 이 유도들은 리더를 transformers 5.x 동작에 고정한다. HF가 `embeddings_scale_by_sqrt_dim`을 실제로 존중하기 시작하면 리더는 조용히 예전 의미론을 유지한다. 코드 주석에 근거를 남겨 다음 포팅이 출발점으로 삼게 했다.

### 3.4 sliding window는 원래 layer index로, KV는 attention 레이어로 압축

**컨텍스트**: hybrid 계약은 KV cache를 `[B, L_attn, S, nkv, d]`로 잡아 attention 레이어마다 row 하나를 둔다. RecurrentGemma는 모든 attention 레이어를 local로 표시하고, recurrent 레이어는 KV가 없다.

**결정**: `rglru` config의 `Config::is_sliding_layer(li)`는 해당 레이어 mixer가 attention일 때만 true이며, 원래 layer index로 평가한다. `attn_layer_index(li)`가 그 레이어를 압축된 KV row로 매핑한다. tiny fixture가 둘 다 검증한다. 레이어 1, 3은 attention이며 local이고, 레이어 0, 2는 recurrent이며 KV row가 없다.

**트레이드오프**: local과 global attention이 섞인 RecurrentGemma 변형이 나오면 이 지점에 스케줄 인식 규칙이 필요하다. 현재 checkpoint는 모든 attention 레이어가 같은 window를 쓰므로 단순 predicate가 정확하다.

## 4. 구현 상세

### 4.1 데이터 흐름

```
config.json
  └─ recurrent_gemma_from_json          (recurrent_gemma_config.rs)
       ├─ mixer_schedule(block_types)   -> Vec<MixerKind>  [RgLru, Attention, ...]
       ├─ RgLruConfig { lru_width, n_heads, conv_kernel, chunk_size }
       └─ Config { embed_scale, norm_one_plus, mlp_geglu, rope Plain,
                   rotary_dim, sliding_window, WeightScheme::RecurrentGemma }

emit_transformer_layer (model.rs)
  ├─ Attention 레이어 -> 기존 attention 경로, is_sliding_layer로 local mask
  └─ RgLru 레이어     -> emit_recurrent_mixer (model_recurrent.rs)
                          └─ rglru_mixer_prefill / rglru_mixer_step (ssm_rglru.rs)
                               ├─ linear_x/linear_y + bias, gelu_pytorch_tanh
                               ├─ depthwise causal conv (ssm.rs 헬퍼)
                               ├─ per-head sigmoid gate, batched f32 dot_general 하나
                               └─ diag_scan_prefill / diag_scan_step (N = 1)

state ABI (Config::state_tensors)
  rglru_h    [L_rec, lru_width, 1]                f32
  rglru_conv [L_rec, conv1d_width - 1, lru_width] f32
```

### 4.2 주요 코드 변경

**`emitter/recurrent_gemma_config.rs` (신규, 452줄)**: `mixer_schedule`은 `block_types`와 checkpoint가 쓰는 `_block_types`를 모두 받고, `recurrent`와 `attention` 외의 이름은 거부한다. 수치 필드를 모두 검증한다. dim은 양수, `lru_width`는 heads로 나누어짐, `num_key_value_heads`는 heads를 나눔, `rms_norm_eps`와 `logits_soft_cap`은 유한한 양수, partial-rotary factor는 `[0, 1]`, window는 양수다. 이 계열의 quantization은 거부한다.

**`emitter/ssm_rglru.rs` (신규, 278줄)**: `rglru_mixer_prefill`은 전달된 conv tail과 `linear_x(x)`를 concat하고 depthwise causal conv를 수행한 뒤 두 gate를 적용한다. `log_a`와 `bx`를 만들고 padding과 row 0에서 `log_a`를 덮어쓴 다음 `diag_scan_prefill`을 호출한다. `rglru_mixer_step`은 배치 row 하나에 대해 같은 일을 `diag_scan_step`으로 한다. `gate_and_project`는 scan 출력에 GELU branch를 곱한 뒤 `linear_out`을 적용한다.

**`emitter/model_recurrent.rs`**: `lead_dims`, `slice_row`, `slice_row_rows`가 계열별 슬라이싱을 대체한다. `take_rglru_mixer_weights`는 recurrent 레이어마다 13개 텐서를 로더가 선언한 순서 그대로 읽는다. `emit_recurrent_mixer`는 세 레이아웃(padded prefill, 단일 decode row, ragged batch) 모두에 `SsmMixerW::RgLru` arm을 얻는다.

**`weights.rs` / `weight_names.rs`**: `WeightScheme::RecurrentGemma`가 `temporal_pre_norm`, `channel_pre_norm`, `mlp_block.*`, `temporal_block.*` 이름을 정의한다. `push_rglru_layer_specs`는 일반 norm과 MLP 뒤에 mixer 텐서를 붙인다. o_proj와 MLP bias 경로는 다른 계열을 바꾸지 않고 `mlp_block`/`temporal_block`만 특수 처리한다.

**`emitter/recurrent_gemma_checkpoint.rs` (신규)**: 모든 레이어를 돌며 그래프가 읽을 모든 텐서 shape를 검사한다. attention 레이어면 attention 블록을, 아니면 RG-LRU 블록을 검사한다. depthwise conv는 torch의 `[C, 1, K]`와 MLX 변환의 `[C, K, 1]`을 모두 허용한다.

**`validation.rs`**: tiny fixture와 네 가지 graph flavor(sample decode, sample prefill, logits prefill, `b_max = 4` ragged logits)로 `RECURRENT_GEMMA`를 등록한다. golden은 총 3173줄이다.

### 4.3 가중치 순서 계약

이미터 인자 순서, `weight_names`, `weight_specs_q`가 같다는 것을 `rglru_weight_args_are_lock_step_with_the_checkpoint_names`와 `weight_spec_whole_projection_kinds_are_consistent`가 단언한다. 다른 hybrid가 쓰는 lock-step 관례와 같으며, 텐서가 빠지거나 순서가 바뀌면 조용한 오독 대신 로드 시점 실패가 된다.

## 5. 검증과 결과

### 5.1 커밋된 게이트

- `recurrent_gemma_config.rs`와 `recurrent_gemma_tests.rs`에 새 테스트 함수 14개, 그중 1개는 real checkpoint용 `#[ignore]`.
- 구조 게이트: tiny fixture가 기대하는 state 텐서, 압축된 KV, 가중치 인자 순서, local window 상수를 방출하고 `scatter`, `stablehlo.while`, `stablehlo.custom_call`을 포함하지 않아야 한다.
- f32 고정을 모든 precision에서 단언한다. ragged 그래프에서 f32, f16, bf16 모두 `rglru_h`와 `rglru_conv`가 `f32`로 남는다.
- 기존 golden: 이 PR에서 다른 아키텍처의 `.mlir` 파일은 바뀌지 않았고, 기존 fixture는 계속 byte 단위로 게이트한다.
- CI allowlist: `MLXCEL_FREEZE_RECURRENT_GEMMA`와 `MLXCEL_RECURRENTGEMMA_MODEL`은 테스트 전용이라 `check_env_var_docs.py`에 추가했다. Falcon-H1, PLaMo 2, Jamba, Nemotron-H 항목과 같은 방식이다.

### 5.2 스캔에 접어 넣은 HF 의미론

| 경우 | 그래프에 넣는 값 | 효과 |
|------|------------------|------|
| Position 0 | `log_a = -1e4` | `exp(log_a) = 0` (state reset), `sqrt(1 - exp(2 log_a)) = 1` (단위 입력) |
| Padded prefill row | `log_a = 0` | decay 1 (state 유지), multiplier 0 (입력항 0) |
| 실제 row | `log_a = -8 * r * softplus(param)` | 정상 recurrence |

두 override는 채널 축으로 broadcast된 row predicate이며 스캔 전에 `select`로 적용된다. 따라서 하나의 decay 값이 state carry와 입력 multiplier를 동시에 결정한다.

### 5.3 PR에 보고됐지만 저장소에서 재현할 수 없는 결과

PR 본문은 `cargo test -p mlxcel-xla --lib recurrent_gemma`와 `emitter::`가 360 passed라고 보고하고, gfx1151에서 `scripts/xla/validate_arch.sh --model models/hf/recurrentgemma-2b --device hip --batch 4 --requests 8 --maxcap 24 --skip-structural`로 단일 시퀀스 token-exact(HF fp32 oracle 대비 40 토큰)와 ragged serve reference-exact(4 slot에 8 request)를 통과했다고 보고한다. 이 실행은 커밋된 산출물을 남기지 않았고 게이트 대상 checkpoint는 라이선스 제한이 있어, 이후 리뷰어가 diff만으로 재도출할 수 없다.

## 6. 한계

- **커밋된 end-to-end CLI/server 게이트 없음**: 독립 `*_cli_server_check.py` HTTP/SSE 실행과 별도 synthetic-CLI oracle은 실행하지 않았다. PR은 hip real-checkpoint 게이트가 같은 엔진을 더 강하게 덮는다고 주장하는데, 합리적이지만 이 저장소가 재실행할 수 있는 검사는 아니다.
- **검증 호스트에서 구조 pre-gate 생략**: halo에서 로컬로 통과했다는 이유로 생략했다. 커밋된 golden이 그 대체물이다.
- **quantization 없음**: quantized `recurrent_gemma` config는 파싱 단계에서 거부되고 `supports_packed_quant`가 `rglru`를 제외하므로 4-bit checkpoint는 로드되지 않는다. 조용한 fallback이 아니라 의도적인 v1 범위 제한이다.
- **HF 버전 결합**: embedding scale 동작과 `head_dim` override는 transformers 5.x를 따른다. 파생 필드가 다른 exporter로 만든 checkpoint는 텐서 shape가 우연히 맞으면 통과하지만 다른 의미론으로 학습된 모델일 수 있다.
- **성능 측정 없음**: XLA 경로의 prefill/decode 처리량을 보고하지 않아 f32 고정과 per-head gate contraction의 비용을 알 수 없다.
- **prompt cache**: recurrence는 token-prefix hash로 재구성할 수 없어 이 계열은 prompt cache나 APC를 붙이면 안 된다. 가드는 #3341이며, 이 PR은 `has_recurrent_state`만 상속한다.

## 7. 학습 포인트

### 7.1 diagonal linear recurrence로서의 RG-LRU

**개념**: RG-LRU는 채널마다 스칼라 state 하나를 두고, 데이터 의존 decay와 정규화된 입력으로 갱신한다. `log_a`가 음수라 decay가 제한되고, `sqrt(1 - exp(2 log_a))` 항이 decay가 1에 가까울 때 state 분산이 폭주하지 않게 한다.

**이 PR에서의 적용**: recurrence를 `log_a`와 `bx`로 표현해 Mamba1과 같은 chunked 스캔에 넘긴다. 경계 조건(reset, padding)이 루프가 아니라 입력의 일부가 된다.

### 7.2 경계 조건을 제어 흐름이 아니라 데이터로

**개념**: 가속기 그래프에서 위치별 분기는 비싸고 lifting되지 않는 경우가 많다. 스캔 안의 `if`보다 decay 상수를 정하는 편이 싸다.

**이 PR에서의 적용**: `log_a = -1e4`는 f32에서 `exp(log_a)`와 `exp(2 log_a)`를 0으로 underflow시켜 HF position-0 분기의 단위 multiplier와 zero decay를 동시에 만든다. `log_a = 0`은 단위 decay와 zero multiplier를 만들어 padded row에서 state를 바꾸지 않는다. predicate마다 `select` 하나면 된다.

**예시**:

```rust
let neutral = splat(b, 0.0, &[t, d]);
log_a = b.select(&pad, &neutral, &log_a);
let reset = splat(b, RESET_LOG_A, &[t, d]);
log_a = b.select(&first, &reset, &log_a);
```

### 7.3 하나의 state 선언, 여러 소비자

**개념**: state ABI를 한 번 선언하고 로더, 그래프 시그니처, 스레딩 코드, 런타임이 함께 소비하면 네 곳이 일치한다.

**이 PR에서의 적용**: `Config::state_tensors()`가 선언이고, `lead_dims`와 두 slice 헬퍼가 이를 레이어별 view로 바꾼다. 계열 추가는 새 스레딩 경로가 아니라 `state_tensors()` arm과 mixer 추가가 된다.

## 8. 관련 항목

| 항목 | 관계 |
|------|------|
| #564 | 에픽: OpenXLA 백엔드의 SSM, hybrid, recurrent 아키텍처 |
| #3356 | 이 PR이 close하는 이슈. 방정식, state ABI, 수용 기준을 담음 |
| #3348 | 여기서 `N = 1`로 재사용한 diagonal scan(`diag_scan_prefill` / `diag_scan_step`) |
| #3344 | hybrid 계약(`layer_mixers`, `layer_has_ffn`, 압축 KV, 스레딩 state) |
| #3340 | recurrent state의 f32 precision 고정 |
| #3341 | recurrent config의 prompt-cache 가드 |
| #3357, #3358 | 이 PR이 unblock하는 단위 |
| #3338, #3347, #3349 | recurrent 스레딩을 확립한 Mamba2, PLaMo 2, Jamba 포팅 |

## 부록: 용어

| 용어 | 의미 |
|------|------|
| RG-LRU | RecurrentGemma의 토큰 mixer인 Recurrent Gated Linear Recurrent Unit |
| Griffin | RecurrentGemma 뒤의 모델 계열 논문 |
| `block_types` | HF의 레이어별 `recurrent` / `attention` 블록 주기 |
| 압축 KV | 모델 레이어가 아니라 attention 레이어마다 row 하나를 두는 KV cache |
| diagonal scan | diagonal recurrence에 대한 prefix scan, 여기서는 `N = 1` |
| `TemporalBlock` | RG-LRU mixer 또는 local attention 블록을 담는 HF 모듈 |
