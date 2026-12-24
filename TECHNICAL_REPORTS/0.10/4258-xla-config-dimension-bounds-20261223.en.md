# Technical Report: PR #4258 - Bounds and overflow checks on config dimensions in the OpenXLA readers

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4244, part of epic #4242)
**Languages**: Rust (OpenXLA emitter and config readers)
**Risk Level**: Medium (every family reader's result now passes one more validation; 352 local checkpoint configs parse identically to main)

## Executive Summary

The OpenXLA config readers multiplied dimensions from an untrusted `config.json` as plain `usize`. Release builds wrap silently, so an absurd config could reach the emitter as a wrong shape or an unbounded graph instead of a refusal that names the problem.

This PR adds one shared pass, `Config::validate_dimensions`, that `Config::from_json_str` runs on the result of every family reader before any weight is read, adds upper bounds on the counts the emitter unrolls, and makes the prefill chunk size arithmetic checked. No existing expectation or golden changed. No performance was measured.

## 1. Problem Statement

### 1.1 Background

`config.json` comes from the checkpoint and is untrusted. Its counts and widths size graph shapes, weight reads, per-layer arrays and unrolled loops in the emitter and the loader. Issue #4244 listed six places where those values were unbounded or multiplied without checks.

### 1.2 Existing Issues

| Item in #4244 | State before |
|---|---|
| Expert count and top-k | `check_counts` had no upper bound |
| `prefill_chunk_experts` | Plain `usize` math that wraps to a whole-bank chunk, and no term for the `[N, H]` scaled input of Llama 4 routing |
| MLA dimensions | `q_head_dim`, `cache_dim` and the per-head products added and multiplied unchecked |
| Query and KV head counts | The dense reader did not check divisibility or a zero KV count |
| `ShortConvConfig::validate` | Checked `kernel >= 2` and `channels > 0` only |
| Per-layer attention table | Accepted zero query heads, and a zero rotary width on a rotating row |

The issue stated that every family reader already called `check_counts`. That did not hold: the Mixtral, Qwen2-MoE, Qwen3-MoE and OLMoE readers checked nothing, and Qwen3-Next, Jamba, Nemotron-H and Kimi-Linear had their own copies without an upper bound.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| A wrapped product produces a wrong graph shape | High | Low, needs a malformed or hostile config |
| An unbounded expert, top-k or group count produces an unbounded graph | Medium (load-time hang or huge allocation) | Low |
| A new bound refuses a real checkpoint | High | Low, checked against every local config |

## 2. Technical Review

### 2.1 Security

The change is input validation of an untrusted file. Every refusal is an `Err(String)` returned from config parsing.

| Dimension | Rule |
|---|---|
| `num_hidden_layers` | Must be positive (the upper bound of 1024 already existed) |
| `num_attention_heads`, `num_key_value_heads` | Both positive, and the first a multiple of the second |
| Head size | 1 to `MAX_LAYER_HEAD_DIM` (16384), with `3 * n_q * head_dim` fitting a `usize` |
| Experts, experts per token, expert groups | At most 4096, 64 and 64 |
| MLA | Non-zero widths, `kv_lora_rank` fits an i32, sums and per-head products checked |
| Short conv | `conv_L_cache` at most 64, `3 * channels` and `(kernel - 1) * channels` checked |
| MLP, expert bank, shared expert, embedding, delta conv | Element counts must fit a `usize` |
| Rotary width outside the per-layer table | Positive, even, at most the head size, on a config with rotating attention layers |
| Per-layer table | Zero query heads and a zero rotary width on a rotating row are refused |

Issues found in review, after the first version of the shared pass:

| Issue | Status |
|---|---|
| A grouped sigmoid router could declare 2048 expert groups, and the emitter unrolls `topk_group * n_group` selection steps | Fixed: `MAX_EXPERT_GROUPS = 64` |
| MLP, expert-bank, shared-expert, embedding and delta-conv element counts were unbounded, and zero layers or a zero or odd rotary width outside the table were accepted | Fixed |
| Gemma 3n sized its per-layer arrays from an unchecked layer count | Fixed: it calls `check_layer_count` first |
| Kimi-Linear replaced an overflowing shared-expert width with one expert's width | Fixed: refused |

### 2.2 Performance

Not measured. The checks run once at config parsing. `prefill_chunk_experts` now budgets the scaled input that an input-scaling router makes per expert; Llama 4 Scout already runs one expert per chunk at the default budget, so its graph is unchanged.

### 2.3 Compatibility & Dependencies

- **Behavior change**: a config outside the bounds above is now refused at parsing.
- **Real configs**: every `config.json` under the local model store (352 checkpoints, supported or not) gives the same parsed `Config` or the same error as on main, through both `from_json_str` and `from_json`.
- **New dependencies**: none. `MlaConfig::validate` mirrors the checks of `mlxcel_core::mla::MlaGeometry::check` without depending on that crate for it.

### 2.4 Code Quality

- The per-family copies of the head and expert-count checks now call shared helpers.
- 17 tests added. With the checks disabled, the new tests for all six items fail.

## 3. Technical Decisions

### 3.1 One shared pass instead of per-reader checks

**Context:** the readers disagreed: some checked heads and expert counts with their own copies, and some checked nothing.

| Option | Pros | Cons |
|---|---|---|
| Add the missing check to each reader | Errors stay next to the parsing | A new reader can omit it, as four MoE readers did |
| **Chosen: `validate_dimensions` on every reader's result** | One place that each `from_json_str` result passes | It runs after the reader, so a reader that derives a value first still has to call a helper |

**Rationale:** `from_json_str` is now a wrapper around the dispatch (`read_json_str`) followed by `validate_dimensions`, so family readers are covered without a call of their own. A reader calls `check_attention_dims` or `check_counts` itself only where it derives a value from the dimensions first, or to name its family in the error. `validate_layer_attn` and `validate_layer_extras` moved from the dense reader into this pass.

Gemma 3n has its own entry point, so it calls `check_layer_count` and `check_attention_dims` itself. Attention-free families have no heads to check.

### 3.2 Errors name each family's config key

Families spell the expert count differently (`num_local_experts`, `moe_num_experts`, `n_routed_experts` and others). `count_keys(family)` maps the family to its keys, so a refusal points at the key in that family's `config.json`.

### 3.3 An overflowing prefill size takes one expert per chunk

`prefill_chunk_experts` computes the per-expert bytes with `checked_mul` and `checked_add` and returns 1 on overflow, the smallest chunk the graph can emit.

## 4. Implementation Details

```
from_json_str -> read_json_str (family reader) -> Config::validate_dimensions
                                                  -> layers, heads, rotary width
                                                  -> MLA, MoE, MLP, embedding, short conv
                                                  -> validate_layer_attn, validate_layer_extras
```

| File | Change |
|---|---|
| `emitter/config_bounds.rs` (new) | `check_attention_heads`, `check_attention_dims`, `Config::validate_dimensions` |
| `emitter/config.rs` | `MlaConfig::validate`, wrapper around the reader dispatch |
| `emitter/moe_families.rs` | `MAX_EXPERTS`, `MAX_TOP_K`, `MAX_EXPERT_GROUPS`, per-family key names |
| `emitter/moe_packed.rs` | Checked chunk budget with the scaled input term |
| `emitter/ssm_short_conv.rs` | `MAX_SHORT_CONV_KERNEL`, checked widths |
| `emitter/delta.rs` | Checked delta short-conv width |
| `emitter/layer_attn.rs` | Shared head check, zero rotary width on a rotating row |
| `emitter/mla_config.rs` | `MlaConfig::validate` before the first sum |
| `emitter/gemma3n.rs` | Layer-count and attention checks at its own entry point |
| Family readers (`falcon_h1`, `jamba`, `kimi_linear`, `lfm2`, `molmo_vision`, `nemotron_h`, `plamo2`, `qwen3_next`, `recurrent_gemma`) | Local copies replaced by the shared helpers |

## 5. Verification

As recorded in the PR body.

- `cargo test -p mlxcel-xla --lib`: 802 passed. No existing expectation or golden changed.
- `cargo clippy -p mlxcel-xla --release --features iree --lib --tests -- -D warnings` is clean.
- The 352-config comparison in section 2.3.

**Real checkpoints** on GB10, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, greedy, prompt "The capital of France is":

| Checkpoint | Result |
|---|---|
| `deepseek-v2-lite-4bit` | Loads; " Paris"; stopped early, so a two-sentence prompt was also run, with a coherent answer |
| `gpt-oss-20b-mxfp4` | Loads and answers coherently |
| `llama-4-scout-17b-16e-instruct-4bit` | "Paris."; stopped early, so a two-sentence prompt was also run, with a coherent answer |
| `lfm2-8b-a1b-4bit` | "The capital of France is **Paris**." |
| `gemma-4-e2b-it-4bit` | Loads and answers coherently |

The real-checkpoint runs used the tree before the last merge with main. The crate tests and clippy were repeated after it.

## 6. Learning Points

- In a release build an unchecked `usize` product wraps without any signal, so bounds on untrusted dimensions belong at parsing, before the first multiplication.
- A count that drives an unrolled loop needs an upper bound of its own. A check that only compares it with another count lets the graph grow with the config.
- A claim that every caller already runs a shared check is worth verifying: four MoE readers did not call `check_counts`.

## 7. Change Summary

| Item | Value |
|---|---|
| Files changed | 25 (before this report) |
| Lines added | +879 |
| Lines deleted | -115 |
| Tests added | 17 |

| Hash | Type | Message |
|---|---|---|
| `c23102bd3` | fix | bound and overflow-check config dimensions in readers |
| `df66f4e47` | fix | close the dimension gaps found in review |

The branch also carries three merges of origin/main (`0c6ea9344`, `d15ad94bc`, `a0db8ee46`).

## 8. Follow-up Actions and Caveats

- No performance was measured.
- The real-checkpoint runs were not repeated after the last merge with main.
- The 352-config comparison covers the local model store only; a released config outside it that exceeds a bound would be refused with the key and value in the error.
