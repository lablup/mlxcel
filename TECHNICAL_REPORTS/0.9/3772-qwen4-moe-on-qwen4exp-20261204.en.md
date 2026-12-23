# Technical Report: PR #3772 - Support Qwen4-35B-A3B (qwen4_moe) on the qwen4_exp path

**Date**: 2026-12-04
**Status**: Merged (`f680e62a2`, closes #3767)
**Languages**: Rust (`qwen4_exp` loader, layout detection, config, server chat path, tokenizer), Python (fixture generator, mlx-vlm logit trace arm), Markdown (docs), JSON and safetensors fixtures
**Risk Level**: Medium. The load decision that matters most, whether the zero-centered norms are stored as `w` or as `1 + w`, is made from tensor key layout, and a wrong decision produces fluent output with no error. Ambiguous layouts are refused by name instead of guessed, and the decision is covered by fixtures in both upstream layouts and by real-checkpoint traces. The server change touches only Qwen4 requests whose message text spells a control token.

## Summary

Qwen4-35B-A3B declares `model_type: qwen4_moe` (text config `qwen4_moe_text`), which mlxcel did not recognize, although it is the same architecture mlxcel already serves as `qwen4_exp` (Qwen3.8-Flash-Next). transformers defines every `Qwen4Moe*` class as a subclass of the matching `Qwen4Exp*` class and mlx-vlm's `qwen4_moe` reuses the `qwen4_exp` model unchanged (Neywa-Labs/mlx-vlm#2897). The work was therefore not a new model but three surrounding problems: the type alias had to reach every gate that compared the literal `qwen4_exp`; the public checkpoints store the same model in three tensor layouts that no config field distinguishes; and the official repository ships no `tokenizer.json` at the root and a chat template whose semantics differ from Qwen3.8.

This PR routes the alias through one list, decides norm storage from the key layout as mlx-lm's `sanitize` does, loads the mlx-lm layout (merged block inject, per-head n-gram tables, 2-D patch embedding, `weight_scale`), loads text-only builds, falls back to `tokenizer-compat/`, and on the server encodes a request by data segment when its message text spells a control token. At merge the FP8 checkpoint was still refused by name; #3776 lifted that.

## 1. Problem statement

- **Type gates.** Detection, `mlxcel arch`, prompt-cache snapshot sizing, SSD expert streaming, `prepare-expert-stream` and embedded MTP head detection each compared the literal `qwen4_exp`, so `qwen4_moe` failed at the first of them.
- **Norm storage.** Eight norm weight suffixes (`q_norm`, `k_norm`, `hc_norm`, `norm_key`, `norm_query` and others) are zero-centered: the model applies `1 + w`. The Hugging Face and mlx-vlm layouts store `w`; the mlx-lm converter (ml-explore/mlx-lm#2140, ml-explore/mlx-lm#2141, unmerged) folds them and stores `1 + w`. Before this PR only an `optiq_vision` marker triggered the unfold, so an mlx-lm conversion would have been read as `w` and run as `1 + (1 + w)` with no error. The reverted arm in the validation table below shows what that costs.
- **Other mlx-lm layout differences.** `block_inject_weight` merged into `input_mix_weight_down` (`hc_lowrank + hc_count` rows), one n-gram table per head instead of row shards with the hash-state tensors dropped, the vision tower under `model.vision_tower.*` with a 2-D patch embedding, and an `ngram_embedding.weight_scale`.
- **Tokenizer and template.** The official repository's reference tokenizer is remote Python over `tiktoken.model`; a `tokenizer-compat/` directory carries a `tokenizer.json` and template. The template's `enable_thinking` is tri-state, so the server's default explicit `true` conflicts with `reasoning_effort="off"`. And the reference tokenizer treats message text as data: a `<think>` typed by a user is characters, not a control token, which the flat render-then-tokenize path did not reproduce.

## 2. Change summary

| Area | Change |
|---|---|
| Alias list | `QWEN4_EXP_FAMILY_MODEL_TYPES` in `mlxcel-core` backs detection, registry aliases, snapshot sizing, SSD expert streaming and `prepare-expert-stream`, and embedded MTP head detection. `SNAPSHOT_FAMILY` (a persisted tag) and the tensor-parallel name map are not gates and stay unchanged. |
| Config | `qwen4_moe` defaults follow mlx-vlm's config class: `norm_topk_prob` absent means true, `output_gate_type` defaults from `hidden_act`, absent `rope_parameters` keys take Qwen4 defaults. A `qwen4_exp` config keeps its stricter contract. |
| Layout detection | New `src/models/qwen4_exp_layout.rs`: `detect_norm_storage`, `unfold_zero_centered_norms`, `split_merged_block_inject`, `apply_ngram_weight_scale`, and the `Qwen4ExpLayoutError` variants. |
| Loader | `src/loading/vlm_qwen4_exp.rs` and `qwen4_exp_sanitize.rs` apply the layout decisions; a checkpoint without `vision_config` loads text-only through the same wrapper; `model.vision_tower.*` maps to the tower with its patch embedding restored. |
| PLE | Per-head n-gram tables are read as the same logical table the row shards build, with the hash state derived from the config. |
| Tokenizer | Root `tokenizer.json` wins; otherwise `tokenizer-compat/tokenizer.json` and its template. `--lang-bias` hashes the same resolved file. |
| Server | New `src/server/qwen4_chat_segments.rs` (data-segment encoder) wired through `chat_request.rs`, `chat_template.rs`, `routes/chat.rs`, `state.rs`; the disaggregated router names the Qwen4 case in its refusal of pre-rendered prompt ids. |
| Fixtures and tools | `tests/fixtures/qwen4_moe/` (tiny float32 model in both upstream layouts, reference logits, configs, template, generator); `scripts/qwen4_moe_mlx_vlm_logit_trace.py`; `MLXCEL_QWEN4_NORM_STORAGE` documented in `docs/environment-variables.md`. |

## 3. Technical decisions

### 3.1 Norm storage from the key prefix, refusal where the evidence conflicts

The rule is the one mlx-lm's `sanitize` uses (`fold` in [`mlx_lm/models/qwen4_exp/checkpoint.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen4_exp/checkpoint.py)): `model.language_model.*` and `language_model.*` hold `w`, bare `model.*` holds `1 + w`, and an `optiq_vision` block still marks a folded conversion. A config field would be better evidence, but none exists, and the converter that wrote the mlx-lm checkpoints is the authority on what it wrote.

Three layouts where the rule cannot decide are named errors rather than guesses:

- `AmbiguousNormLayout`: norms under two prefixes.
- `ConflictingNormLayout`: bare `model.*` keys beside tensors only an unconverted Hugging Face text export carries. A text-only Hugging Face export also has bare keys but stores `w`, so without this check the prefix rule would have subtracted one from raw norms silently. The evidence is keyed on `mlp.experts.*` and `ngram_embedding.shard_*`. It is deliberately not keyed on the n-gram hash-state tensors, because the OptiQ Qwen3.8-Flash-Next build also stores those under bare `model.*`, and a markerless OptiQ text-only build would otherwise be refused (review follow-up in `92ad4a1`).
- `PerHeadTablesUnderMlxVlmPrefix`: `language_model.*` beside per-head n-gram tables, where mlx-lm reads that prefix as `w` only beside `shards.K` and the two references disagree.

The refusal messages point at `MLXCEL_QWEN4_NORM_STORAGE=zero_centered|folded`, which skips detection and reads the norms as stated. It is the escape hatch for a checkpoint the detector refuses and the negative-control arm in the traces.

### 3.2 Bring the mlx-lm layout back to the model's layout at load

The model code keeps one tensor layout. The merged mix-down is split by row count, with the inject inheriting the mix-down's quantization pair. Per-head tables are read as the same logical table, so the lookup path is shared with the row-shard layout. `weight_scale` is multiplied into the dense table, or into the scales and biases of a quantized one. Malformed inputs are refused before any mutation: a NaN, infinite or zero `weight_scale` (`WeightScaleInvalid`), merged mix-down sidecars of the wrong rank or row count (`MixDownSidecarShape`), patch-embed config dimensions that overflow (checked arithmetic), and a non-unit scale over an external `ple_storage` table.

### 3.3 Data-segment encoding on the server, fail closed

When a Qwen4 chat request's message text spells a control token, the server renders the template with each piece of message text wrapped in a sentinel pair, then encodes the template scaffolding with added-vocabulary matching and the marked text without it. This reproduces the 36 token ids of the worked example in the checkpoint's [`README-tokenizer.md`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md). The sentinel choice took three review commits to get right:

- `81dcb1d`: the pair is chosen per request from the 32 noncharacters U+FDD0..U+FDEF so that it occurs in no message text, tool definition or kwarg (before this, typing U+FDD0 sent the request back to flat encoding), and control spellings are detected over each message's joined content (before this, `<thi` + `nk>` in two content parts escaped). Multipart assistant content is trimmed only at its rendered edges, matching the template's `| trim`.
- `44f3b0e`: the candidate list starts from the default pair, clearing a dead-code lint.
- `bcdbd74`: the pair is checked against the whole serialized message list, because unmarked fields such as a historical tool call's name and arguments are also rendered and could still unbalance the split.

Once a control spelling is found, every failure on this path is a 400, never a fallback to flat tokenization (`92ad4a1`), and a request that exhausts all 32 candidates is refused. Such a conversation also gets no next-turn prompt-cache warm-up, mirroring the Kimi K3 opt-out, because the warm-up probe is tokenized flat and could never match the segment-encoded ids.

### 3.4 Leave the tri-state `enable_thinking` undefined

The server does not pass an explicit `enable_thinking=true` for this template, since the template treats that as conflicting with `reasoning_effort="off"`. Unknown efforts (`medium`, valid for Qwen3.8) and conflicting pairs return 400 with the template's own message.

## 4. Validation (from the PR body and docs)

Fixtures: one tiny float32 model written by mlx-vlm `bb224121` (Hugging Face layout) and by the ml-explore/mlx-lm#2141 converter at `9e1accb` (mlx-lm layout) matches mlx-vlm's logits for a 40-token prefill and 8 decode steps within `1e-5` relative in both layouts. The negative control with fold detection skipped misses by more than 1000 times that, in both directions. A test asserts both fixture layouts sanitize to the same tensor set.

Real checkpoints, M1 Ultra 128 GB. `generate` ran on a release build of `2510318c3`; traces and server on `--profile test-fast` builds. The PR body states that the later review commits change error cases, the segment path and input checks, not the load or forward path for valid checkpoints.

- `mlx-community/Qwen4-35B-A3B-4bit-text`: loads in 10.8 s cold at 29.5 GB, about 45 tok/s. `-p "The capital of France is" -n 64 --temp 0` spends all 64 tokens in the reasoning channel at the default `high` effort; `-n 256` ends with `Paris.`; `--reasoning-effort off` answers `The capital of France is **Paris**.` in 29 tokens.
- Teacher-forced logit trace over `docs/architecture.md`, 1024 positions in 256-wide forwards:

| Reference | Candidate | Decided top-1 disagreements | Perplexity |
|---|---|---|---|
| mlx-lm PR head | mlxcel | 1 / 476 | 16.154 vs 16.437 (+1.75%) |
| mlx-lm PR head | mlxcel, `MLXCEL_QWEN4_NORM_STORAGE=zero_centered` | 471 / 476 | 1.65e6 |
| mlx-vlm | mlxcel | 0 / 469 | 16.508 vs 16.437 (-0.43%) |
| mlx-vlm | mlx-lm PR head | 2 / 469 | 16.508 vs 16.154 (-2.14%) |

The mlx-lm arm and the reverted arm test the fold decision. The mlx-vlm arm tests the arithmetic; mlx-vlm cannot read this layout, so `scripts/qwen4_moe_mlx_vlm_logit_trace.py` converts the tensors in memory. The gap between mlxcel and mlx-lm is the gap between the two references. The `docs/supported-models.md` entry reports the reverted arm against mlx-vlm instead (463 of 469 decided).

- Long context, one 2560-token forward over `docs/CONTINUOUS_BATCHING.md`: against mlx-vlm 0 / 1016 decided (+1.26%), and 0 / 211 on the 508 positions past token 2051 where the sparse QSA branch runs (+1.74%; mlx-lm against mlx-vlm there is +2.83%). Against mlx-lm 1 / 1021 (+1.21%). A 4,053-token prompt is summarized and a code word planted at its end is recalled.
- `mlxcel-server`: a streaming request with a tool declared returns reasoning deltas, then `get_weather {"city":"Paris","days":3}` with `finish_reason: tool_calls`; the follow-up with the tool result is answered; `medium` and a conflicting `enable_thinking` return 400.
- `mlx-community/Qwen4-35B-A3B-4bit` describes `tests/fixtures/test_image_shapes.png` correctly; the text-only build refuses the same request by name.
- There is no unread-tensor warning in the loader, so completeness was checked another way: the key patterns of both real indexes equal the mlx-lm fixture's (modulo quantization sidecars).
- Workspace gate: two failures in files the PR does not touch (`deepseek_v41_fakequant_tests::fp4_e4m3_scale_ties_round_to_the_even_grid_point`, `mlxcel-core` `ffi_tests::metal_few_row_dense_matmul_matches_single_rows`), present before the review commits.

## 5. Technical review findings

The review record is in PR comments (an implementation review, a follow-up, and a security and performance review); there are no GitHub review objects.

| Finding | Severity | Status at merge |
|---|---|---|
| Sentinel characters in message text sent the request back to flat encoding | HIGH | Fixed (`81dcb1d`, `bcdbd74`) |
| Control spellings checked per content part, so a split `<think>` escaped | HIGH | Fixed (`81dcb1d`) |
| Multipart assistant content lost the template's outer trim filter once marked | MEDIUM | Fixed (`81dcb1d`) |
| `language_model.*` beside per-head tables read as `w` silently | MEDIUM | Fixed: `PerHeadTablesUnderMlxVlmPrefix` |
| n-gram hash-state tensors counted as Hugging Face-only evidence would refuse a markerless OptiQ build | MEDIUM | Fixed (`92ad4a1`) |
| `--lang-bias` hashed a root `tokenizer.json` the official layout lacks | MEDIUM | Fixed (`92ad4a1`) |
| Segment-encoding errors other than template refusal fell back to flat tokenization | MEDIUM | Fixed: request error (`92ad4a1`) |
| Next-turn prompt-cache warm-up ran a useless flat prefill for segmented conversations | MEDIUM | Fixed: skipped (`92ad4a1`) |
| Requests with media or an assistant prefill, and `mlxcel generate`, still tokenize flat; historical tool-call names and arguments are rendered as scaffold | MEDIUM | Open, documented limitation |
| `apply_ngram_weight_scale` accepted NaN, infinite or zero scale | LOW | Fixed: `WeightScaleInvalid` |
| `split_merged_block_inject` sliced sidecars without checking rank and rows | LOW | Fixed: `MixDownSidecarShape` |
| `restore_mlx_lm_patch_embed` multiplied config values without overflow checks | LOW | Fixed: checked arithmetic |
| `apply_ngram_weight_scale` skipped non-float table tensors silently | LOW | Open at merge; #3776 made it a named error (`WeightScaleNotApplied`) |
| A flat `qwen4_moe_text` config would fail in `qwen35_vl_token_ids`; the embedded MTP config needs a nested `text_config` | LOW | Open; no published checkpoint is flat |
| Orphan comment about a flat config's `eos_token_id` in `text_config_from_full` | LOW | Open |
| Every Qwen4 request serializes the message list, tools and kwargs before the spelling check; the `plain` tokenizer is built lazily by reserializing the vocabulary | LOW | Open |

## 6. Not done at merge

- The official bf16 checkpoint (113 GB) and `oQ4e-mtp` were not run on real weights; their layouts are covered by fixtures and key-layout tests only. `oQ4e-mtp` ships only a tiktoken model, so it had no loadable tokenizer at merge.
- The reference tokenizer's segment boundaries inside the tools block and tool-call bodies, and the response-side split on control-token ids, are not reproduced. A reply that itself spells `<think>` routes what follows to the reasoning channel.
- The embedded MTP head of a `qwen4_moe` checkpoint was detected but not qualified as a drafter (later qualified by #3786).
- No Qwen3.8-Flash-Next checkpoint was re-run on real weights; its fixture suite passes.
- `prepare-external-ple` reads row shards only, so it does not accept the per-head layout.

## 7. Learning points

- When no config field records a layout, take the evidence the producer's own converter uses, and refuse the cases where two producers' rules disagree. A guess that is right for one producer is silently wrong for the other, and the zero-centered norm error does not show up as broken text.
- A negative control that reverts the decision (the `zero_centered` arm, the skipped-fold fixture) is what makes a passing parity test mean something: 1 of 476 disagreements is only informative next to 471 of 476.
- Marking user text with sentinels is only sound if the sentinels cannot appear anywhere the template renders, including fields that are not themselves marked. Choosing per request against the whole serialized input, and failing closed, closes that class.
