# PR #4258 - OpenXLA reader의 config 차원 상한과 overflow 검사

**날짜**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4244를 닫음, epic #4242의 일부)
**언어**: Rust (OpenXLA emitter와 config reader)
**위험도**: 중간 (모든 family reader의 결과가 검증을 한 번 더 거침. local checkpoint config 352개는 main과 똑같이 parse됨)

## 요약

OpenXLA config reader들은 신뢰할 수 없는 `config.json`의 차원을 일반 `usize`로 곱했습니다. release build는 조용히 wrap하므로, 터무니없는 config가 문제를 알려 주는 거부 대신 잘못된 shape나 끝없이 커지는 graph로 emitter에 도달할 수 있었습니다.

이 PR은 `Config::from_json_str`이 weight를 읽기 전에 모든 family reader의 결과에 실행하는 공유 pass `Config::validate_dimensions`를 추가하고, emitter가 unroll하는 개수에 상한을 두며, prefill chunk 크기 계산을 checked 연산으로 바꿉니다. 기존 기대값과 golden은 바뀌지 않았습니다. 성능은 측정하지 않았습니다.

## 1. 문제 정의

### 1.1 배경

`config.json`은 checkpoint에서 오는 신뢰할 수 없는 입력입니다. 그 안의 개수와 폭이 emitter와 loader의 graph shape, weight read, per-layer 배열, unroll loop의 크기를 정합니다. issue #4244는 이 값들에 상한이 없거나 검사 없이 곱해지는 곳 여섯 군데를 정리했습니다.

### 1.2 기존 문제점

| #4244의 항목 | 이전 상태 |
|---|---|
| Expert 수와 top-k | `check_counts`에 상한 없음 |
| `prefill_chunk_experts` | 일반 `usize` 연산이 wrap하면 chunk가 bank 전체가 되고, Llama 4 routing의 `[N, H]` scaled input 항이 없음 |
| MLA 차원 | `q_head_dim`, `cache_dim`, head별 곱을 검사 없이 더하고 곱함 |
| Query head와 KV head 수 | dense reader가 나누어떨어지는지와 KV 0을 검사하지 않음 |
| `ShortConvConfig::validate` | `kernel >= 2`와 `channels > 0`만 검사 |
| Per-layer attention table | query head 0, 그리고 회전하는 행의 rotary 폭 0을 받아들임 |

issue는 모든 family reader가 이미 `check_counts`를 호출한다고 적었지만 사실이 아니었습니다. Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE reader는 아무것도 검사하지 않았고, Qwen3-Next, Jamba, Nemotron-H, Kimi-Linear는 상한 없는 자체 사본을 갖고 있었습니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| wrap된 곱이 잘못된 graph shape를 만듦 | 높음 | 낮음, 잘못되었거나 악의적인 config가 필요 |
| 상한 없는 expert, top-k, group 수가 끝없이 큰 graph를 만듦 | 중간 (load 시 멈춤 또는 거대한 할당) | 낮음 |
| 새 상한이 실제 checkpoint를 거부 | 높음 | 낮음, local config 전체로 확인 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

신뢰할 수 없는 파일의 입력 검증입니다. 모든 거부는 config parsing이 돌려주는 `Err(String)`입니다.

| 차원 | 규칙 |
|---|---|
| `num_hidden_layers` | 양수여야 함 (상한 1024는 기존에 있었음) |
| `num_attention_heads`, `num_key_value_heads` | 둘 다 양수이고 앞의 값이 뒤의 값의 배수 |
| Head 크기 | 1 이상 `MAX_LAYER_HEAD_DIM`(16384) 이하이며 `3 * n_q * head_dim`이 `usize`에 들어감 |
| Expert 수, token당 expert 수, expert group 수 | 각각 최대 4096, 64, 64 |
| MLA | 폭은 0이 아니고, `kv_lora_rank`는 i32에 들어가며, 합과 head별 곱을 검사 |
| Short conv | `conv_L_cache`는 최대 64, `3 * channels`와 `(kernel - 1) * channels`를 검사 |
| MLP, expert bank, shared expert, embedding, delta conv | 원소 수가 `usize`에 들어가야 함 |
| Per-layer table 밖의 rotary 폭 | 회전하는 attention layer가 있는 config에서 양의 짝수이며 head 크기 이하 |
| Per-layer table | query head 0과 회전하는 행의 rotary 폭 0을 거부 |

공유 pass의 첫 version 이후 리뷰에서 발견한 문제입니다.

| 발견 사항 | 상태 |
|---|---|
| grouped sigmoid router가 expert group 2048개를 선언할 수 있었고, emitter는 `topk_group * n_group`번의 선택 step을 unroll함 | 수정: `MAX_EXPERT_GROUPS = 64` |
| MLP, expert bank, shared expert, embedding, delta conv 원소 수에 제한이 없었고, layer 0개나 table 밖의 rotary 폭 0 또는 홀수를 받아들임 | 수정 |
| Gemma 3n이 검사하지 않은 layer 수로 per-layer 배열 크기를 정함 | 수정: `check_layer_count`를 먼저 호출 |
| Kimi-Linear가 overflow한 shared expert 폭을 expert 하나의 폭으로 대체함 | 수정: 거부 |

### 2.2 성능 관점

측정하지 않았습니다. 검사는 config parsing 때 한 번 실행됩니다. `prefill_chunk_experts`는 이제 input을 scale하는 router가 expert마다 만드는 scaled input을 예산에 넣습니다. Llama 4 Scout는 기본 예산에서 이미 chunk당 expert 하나로 동작하므로 graph가 바뀌지 않습니다.

### 2.3 호환성/의존성 관점

- **동작 변화**: 위 범위를 벗어난 config는 이제 parsing에서 거부됩니다.
- **실제 config**: local model store의 모든 `config.json`(지원 여부와 무관하게 checkpoint 352개)이 `from_json_str`과 `from_json` 양쪽에서 main과 같은 `Config` 또는 같은 오류를 냅니다.
- **새 의존성**: 없음. `MlaConfig::validate`는 `mlxcel_core::mla::MlaGeometry::check`의 검사를 그 crate에 의존하지 않고 따라 구현합니다.

### 2.4 코드 품질 관점

- family마다 있던 head와 expert 수 검사 사본이 공유 helper를 호출합니다.
- test 17개를 추가했습니다. 검사를 끄면 여섯 항목 모두의 새 test가 실패합니다.

## 3. 기술적 선택과 그 이유

### 3.1 reader별 검사 대신 공유 pass 하나

**컨텍스트:** reader마다 검사가 달랐습니다. 일부는 head와 expert 수를 자체 사본으로 검사했고 일부는 아무것도 검사하지 않았습니다.

| 선택지 | 장점 | 단점 |
|---|---|---|
| reader마다 빠진 검사를 추가 | 오류가 parsing 코드 옆에 남음 | MoE reader 네 개처럼 새 reader가 빠뜨릴 수 있음 |
| **선택: 모든 reader 결과에 `validate_dimensions` 실행** | 모든 `from_json_str` 결과가 지나는 한 곳 | reader 뒤에 실행되므로, 차원에서 값을 먼저 유도하는 reader는 helper를 직접 호출해야 함 |

**선택 이유:** `from_json_str`은 이제 dispatch(`read_json_str`) 뒤에 `validate_dimensions`를 실행하는 wrapper이므로, family reader는 자체 호출 없이도 검사를 받습니다. reader가 `check_attention_dims`나 `check_counts`를 직접 호출하는 것은 차원에서 값을 먼저 유도하거나 오류에 family 이름을 담을 때뿐입니다. `validate_layer_attn`과 `validate_layer_extras`는 dense reader에서 이 pass로 옮겼습니다.

Gemma 3n은 진입점이 따로 있어 `check_layer_count`와 `check_attention_dims`를 직접 호출합니다. attention이 없는 family는 검사할 head가 없습니다.

### 3.2 오류는 family별 config key를 가리킴

family마다 expert 수의 이름이 다릅니다(`num_local_experts`, `moe_num_experts`, `n_routed_experts` 등). `count_keys(family)`가 family를 key에 대응시키므로, 거부 메시지는 그 family의 `config.json`에 있는 key를 가리킵니다.

### 3.3 prefill 크기가 overflow하면 chunk당 expert 하나

`prefill_chunk_experts`는 expert당 byte 수를 `checked_mul`과 `checked_add`로 계산하고, overflow하면 graph가 emit할 수 있는 가장 작은 chunk인 1을 돌려줍니다.

## 4. 구현 상세

```
from_json_str -> read_json_str (family reader) -> Config::validate_dimensions
                                                  -> layers, heads, rotary width
                                                  -> MLA, MoE, MLP, embedding, short conv
                                                  -> validate_layer_attn, validate_layer_extras
```

| 파일 | 변경 |
|---|---|
| `emitter/config_bounds.rs` (신규) | `check_attention_heads`, `check_attention_dims`, `Config::validate_dimensions` |
| `emitter/config.rs` | `MlaConfig::validate`, reader dispatch를 감싸는 wrapper |
| `emitter/moe_families.rs` | `MAX_EXPERTS`, `MAX_TOP_K`, `MAX_EXPERT_GROUPS`, family별 key 이름 |
| `emitter/moe_packed.rs` | scaled input 항을 포함한 checked chunk 예산 |
| `emitter/ssm_short_conv.rs` | `MAX_SHORT_CONV_KERNEL`, 폭의 checked 연산 |
| `emitter/delta.rs` | delta short conv 폭의 checked 연산 |
| `emitter/layer_attn.rs` | 공유 head 검사, 회전하는 행의 rotary 폭 0 거부 |
| `emitter/mla_config.rs` | 첫 덧셈 전에 `MlaConfig::validate` |
| `emitter/gemma3n.rs` | 자체 진입점의 layer 수와 attention 검사 |
| Family reader (`falcon_h1`, `jamba`, `kimi_linear`, `lfm2`, `molmo_vision`, `nemotron_h`, `plamo2`, `qwen3_next`, `recurrent_gemma`) | 자체 사본을 공유 helper로 대체 |

## 5. 검증

PR 본문에 기록된 내용입니다.

- `cargo test -p mlxcel-xla --lib`: 802 통과. 기존 기대값과 golden은 바뀌지 않았습니다.
- `cargo clippy -p mlxcel-xla --release --features iree --lib --tests -- -D warnings`는 경고가 없습니다.
- 2.3절의 config 352개 비교.

**실제 checkpoint**는 GB10, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, greedy, prompt "The capital of France is"로 실행했습니다.

| Checkpoint | 결과 |
|---|---|
| `deepseek-v2-lite-4bit` | load 성공, " Paris", 일찍 종료해서 두 문장 prompt도 실행했고 정상 답변 |
| `gpt-oss-20b-mxfp4` | load 성공, 정상 답변 |
| `llama-4-scout-17b-16e-instruct-4bit` | "Paris.", 일찍 종료해서 두 문장 prompt도 실행했고 정상 답변 |
| `lfm2-8b-a1b-4bit` | "The capital of France is **Paris**." |
| `gemma-4-e2b-it-4bit` | load 성공, 정상 답변 |

실제 checkpoint 실행은 main과의 마지막 merge 전 tree에서 했습니다. crate test와 clippy는 merge 후 다시 실행했습니다.

## 6. 학습 포인트

- release build에서 검사 없는 `usize` 곱은 아무 신호 없이 wrap하므로, 신뢰할 수 없는 차원의 상한은 첫 곱셈 전인 parsing 단계에 두어야 합니다.
- unroll loop를 구동하는 개수에는 자체 상한이 필요합니다. 다른 개수와 비교만 하면 graph가 config를 따라 커집니다.
- 모든 호출자가 이미 공유 검사를 실행한다는 주장은 확인할 가치가 있습니다. MoE reader 네 개는 `check_counts`를 호출하지 않았습니다.

## 7. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 25 (이 보고서 제외) |
| 추가 줄 | +879 |
| 삭제 줄 | -115 |
| 추가 test | 17 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `c23102bd3` | fix | bound and overflow-check config dimensions in readers |
| `df66f4e47` | fix | close the dimension gaps found in review |

branch에는 origin/main merge commit 세 개(`0c6ea9344`, `d15ad94bc`, `a0db8ee46`)도 있습니다.

## 8. 후속 조치와 주의 사항

- 성능은 측정하지 않았습니다.
- 실제 checkpoint 실행은 main과의 마지막 merge 후 반복하지 않았습니다.
- config 352개 비교는 local model store만 다룹니다. 그 밖의 공개 config가 상한을 넘으면 key와 값이 담긴 오류로 거부됩니다.
