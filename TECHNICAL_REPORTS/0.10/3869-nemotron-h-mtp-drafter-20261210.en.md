# Technical Report: PR #3869 - Run the Nemotron-H bundled MTP head as a speculative drafter

**Date**: 2026-12-10
**Status**: Needs Follow-up (open draft at the time of writing; closes #3260)
**Languages**: Rust
**Risk Level**: Medium (new speculative path, plus a change to NVFP4 weight loading that the plain target also uses)

## Executive Summary

Nemotron 3.5 Super VL checkpoints carry a two-block MTP head (`mtp.*`, 26 tensors). This PR runs it as a speculative drafter: pass the checkpoint again as `--draft-model` (`mlxcel generate`) or `--model-draft` (`mlxcel-server`). On the real `nativ-community` NVFP4 120B pack, temperature-0 output is byte-identical with and without the drafter, on the CLI and on the server, and 75.5 to 77.5 percent of drafted tokens are accepted at block size 4. It is not a speed-up: decode is slower with the drafter (8.6 to 9.0 tok/s against 12.9 tok/s) because the verify forward runs one decode step per block position. The PR also fixes target loading for MLX-layout NVFP4 packs, where the per-tensor scale `weight_scale_2` was silently ignored.

---

## 1. Problem Statement

### 1.1 Background

#3260 asks for the bundled head to be used as a drafter, with the same checkpoint passed as target and draft. mlxcel had no Nemotron-H MTP draft model, no `MtpTarget` adapter for the family, and no verify forward that can roll back Mamba-2 conv and SSM state to an accepted prefix. `NemotronHModel::sanitize_weights` dropped every `mtp.*` tensor, and no Nemotron-H family was in `mtp_target_family_supported`.

### 1.2 Existing Issues

- **Recurrent state cannot be trimmed.** Attention KV is rolled back by dropping rows. A Mamba layer's conv window and SSM state are a running summary, so rejecting a draft needs the state as it was after the last accepted position.
- **Byte identity is the contract.** Speculative decoding in mlxcel must produce the same bytes as classic decode (#1201). A Nemotron-H Mamba mixer uses a fused single-step kernel at T = 1 and the chunked SSD scan at T > 1, and the two do not agree bit for bit.
- **The NVFP4 pack was loaded wrongly.** The MLX-layout pack stores each NVFP4 plane's per-tensor multiplier as `weight_scale_2`. The loaders read `global_scale` (dense) or `inv_global_scale` (per expert), so the multiplier was dropped and every such layer ran off by that factor. With the rename disabled the target alone generates unrelated tokens ("2 inferang2 h t1 T natural Polish2 ...").

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Drafter changes output bytes | High | Low (gated by a measured probe, checked on the real pack) |
| Untrusted head tensors (wrong `eh_proj` shape, wrong scale count, huge block size) crash or corrupt | Medium | Medium (refused at load, one error per field) |
| NVFP4 rename changes loading of other packs | Medium | Low (only planes with uint8 `scales` and no `weight_scale`; ModelOpt-layout planes untouched) |
| Users enable the drafter expecting a speed-up | Medium | High (stated in the PR body and here) |

---

## 2. Technical Review

### 2.1 Security

Head tensors come from a checkpoint directory the user supplies, so shape and count are validated at load rather than trusted.

- `eh_proj` must be `[hidden, 2*hidden]` (only the output dimension is checked when it is quantized).
- A dense NVFP4 `weight_scale_2` must hold exactly one element.
- `block_size` is limited to 2..=16, the `raon_dflash2` cap.
- Wrong `num_nextn_predict_layers`, a layer pattern containing anything but `*` and `E`, and a target with another `hidden_size` or `vocab_size` are refused by field name.

| Issue | Severity | Status |
|-------|----------|--------|
| Unchecked `eh_proj` shape, scale count and block size | Medium | Fixed in `b7272b7c5` |

### 2.2 Performance

Measured on GB10 with the nativ-community NVFP4 120B pack, `Write a quicksort in Python.`, 256 tokens, temperature 0.

| Area | Classic | With drafter |
|------|---------|--------------|
| Decode throughput | 12.9 tok/s | 8.6 to 9.0 tok/s |
| Acceptance at block size 4 (CLI) | - | 178 of 233 (0.764), 179 of 231 (0.775) |
| Acceptance at block size 4 (server) | - | 176 of 233 (0.755) |
| Resident memory after load | 71.82 GiB | +1.65 GiB for the head |

Acceptance is healthy. The slowdown is structural: each round runs one full decode step per position in `[bonus] ++ draft` (`forward_speculative`, with an `eval` per step so the graph is the same one classic decode builds), so a block of 4 costs about 4 target steps plus the draft, and the expected gain from skipping steps is smaller than that cost. Memory is measured with other builds running on the host; the lowest available host memory was 9.3 GB during the CLI runs.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. A Nemotron-H conversion without head tensors keeps its previous drafter resolution.
- **New Dependencies**: none.
- **Compatibility**: CUDA (GB10) only was run. Metal, image requests with a drafter configured and the native `nvidia/...-NVFP4` pack were not.

### 2.4 Code Quality

- **Test Coverage**: 112 `nemotron_h` lib tests, 4 `drafter_loader`, 74 `speculative_burst`, 358 `mlxcel-core drafter::`, all passing on GB10.
- **Technical Debt**: increased by one item, the per-position verify loop, which is the main follow-up.

---

## 3. Technical Decisions

### 3.1 Verify as a chain of decode steps, not one batched block

**Context:** The issue (following Neywa-Labs/mlx-vlm#2145) describes a verify forward that runs the block of L tokens through every layer once and records per-token Mamba state. In mlxcel the fused T = 1 kernel and the chunked SSD scan at T > 1 give different bits, so a batched block cannot be byte-identical to the decode chain.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Batched block verify (as the issue) | Fewer weight reads per round, the actual speed-up | Not byte-identical to classic decode; breaks the #1201 contract |
| Batched block behind `MLXCEL_MTP_ALLOW_INEXACT` | Fast | Opt-in only; the default would stay unusable |
| **Chosen: one T = 1 step per position, state snapshot after each** | Byte-identical by construction; rollback is a state restore plus KV trim | Slower than classic decode |

**Rationale:** Correctness first. The exactness probe (`probe_block_chain_exactness`) compares verify logits to the single-token chain over random prompts, rejects and rolls back every other block, and caches the answer per (model, block width) through `mtp_exactness_gate`. With verify defined as the chain it passes trivially on this checkpoint, and the real-checkpoint comparison shows identical text.

**Trade-offs:** The drafter works and is exact, but is a net loss for throughput until verify is batched. Batching only the sub-operations that are bit-identical across T (behind the probe) is the obvious follow-up.

### 3.2 Reuse the target's blocks for the head

**Context:** The head is an attention block and a LatentMoE block, the same block types the target builds.

**Rationale:** The block builder is extracted from `NemotronHModel::from_weights` so the head reuses the target's block construction, expert stacking and NVFP4 loading rather than copying them. The head is loaded through the safetensors index with only `mtp.*` / `language_model.mtp.*` tensors read, so target shards are not read whole.

**Trade-offs:** `nemotron_h.rs` takes a 601-line refactor in a PR that otherwise adds new files.

### 3.3 Put the NVFP4 scale rename in shared `sanitize_weights`

**Context:** The head's own NVFP4 planes need the same rename as the target's.

**Rationale:** `adopt_mlx_nvfp4_tensor_scales` runs inside `NemotronHModel::sanitize_weights`, which the text model, the Omni wrapper and the drafter all load through. It converts `weight_scale_2` to float32 and stores it as `{plane}.global_scale` (dense) or a flat `{plane}.inv_global_scale` (stacked experts, 3-D weight). It errors if both names exist for one plane. ModelOpt-layout planes (`weight_scale` beside `weight_scale_2`) are left to the NVFP4 repack.

**Trade-offs:** The fix reaches the plain target on this pack, so it is a behavior change outside the drafter path. It is the reason the target gives a coherent answer at all.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
Nemotron-H target  (mtp.* dropped; not an MTP target)

[After]
Nemotron-H target <-> NemotronHMtpTargetAdapter (text model and Omni wrapper)
   |  prefill with post-norm_f hidden
   |  verify: one T=1 step per position, Mamba state snapshot per position
   |  rollback: restore conv+SSM state at kept length, trim attention KV
   v
NemotronHMtpDraftModel (eh_proj, enorm/hnorm, attention block, LatentMoE block, final_layernorm)
   shares embeddings and lm_head with the target
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/models/nemotron_h_mtp_hooks.rs` | Target hooks: prefill keeping hidden, `forward_speculative`, rollback, block-vs-chain exactness probe |
| `src/models/nemotron_h_mtp_drafter.rs`, `nemotron_h_mtp_config.rs` | Drafter and config; split `nemotron_h_mtp` directory or `nemotron_h_omni` / `nemotron_h_nano_omni` / `nemotron_h` checkpoint |
| `src/models/nemotron_h_mtp_target.rs` | `MtpTarget` adapter; B = 1, tree rounds refused by name |
| `src/models/nemotron_h.rs` | Block builder extracted; `adopt_mlx_nvfp4_tensor_scales` in `sanitize_weights` |
| `src/lib/mlxcel-core/src/drafter/mod.rs` | `nemotron_h_mtp` and Nemotron-H checkpoints with head tensors resolve to `Mtp`, refused with `BinaryCrateDrafter` in core |
| `src/server/batch/speculative_burst.rs`, `scheduler.rs`, `src/commands/generate.rs`, `src/bin/speculative_bench.rs`, `src/models/drafter_loader.rs` | Wiring into the burst gate, scheduler slice path, `run_offline_mtp`, bench and the drafter factory |

Reason for the rename, in one line: the loader reads `global_scale` or `inv_global_scale`, the pack ships `weight_scale_2`, same meaning (`y = (x @ W^T) * s2`).

### 4.3 Data Model Changes

None. Weight-map keys are renamed in memory at load; nothing is written.

---

## 5. Learning Points

### 5.1 Why Mamba rollback needs per-position state

**Concept:** An SSM layer folds all past tokens into a fixed-size state. Unlike a KV cache it cannot be shortened, so a speculative verifier must keep the state after every position it might need to return to.

**Application in this PR:** `forward_speculative` snapshots each Mamba layer's conv window and SSM state before the block and after each position. `rollback_speculative(keep)` restores the snapshot for `keep` and trims attention caches by `block_len - keep` rows. The toy-model test `mamba_rollback_matches_shorter_forward` checks that rolling back to every `n = 0..=4` equals a plain forward over the first `n` tokens (1e-5).

### 5.2 Two kernels, two answers

**Concept:** Mathematically equal kernels (fused single-step recurrence, chunked parallel scan) differ in floating-point association. Greedy decoding turns tiny logit differences into different tokens once two candidates are close.

**Application in this PR:** This is why verify is a chain. Any later batching has to be validated with the same exactness probe, per sub-operation.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| MTP head | Multi-token-prediction block bundled with the checkpoint | The drafter being run |
| `weight_scale_2` / `global_scale` / `inv_global_scale` | NVFP4 per-tensor post-matmul multiplier under three names | The loading fix |
| SSD scan | Chunked state-space-duality scan Mamba-2 uses at T > 1 | Source of the non-identity with the T = 1 kernel |

### Related PRs/Issues
- Issue #3260: this work; closed by the PR.
- Issue #3258: `nemotron_h_omni` loading, the blocker for the real pack.
- Issue #2917: the target-checkpoint MTP pattern followed here (Qwen4Exp).
- Issue #1201: MTP byte-identity contract.
- Issue #3201: native `nvidia/...-NVFP4` pack loading, not covered here.
- Upstream: Neywa-Labs/mlx-vlm#2528 (drafter), #2145 (target verify and Mamba replay).

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 23 |
| Lines added | +3736 |
| Lines deleted | -253 |
| Tests added | 112 `nemotron_h` lib tests pass in total; new files `nemotron_h_mtp_drafter_tests.rs` (605 lines), `nemotron_h_mtp_target_tests.rs` (220 lines), plus additions to `nemotron_h_tests.rs` (365 lines) and `speculative_burst_tests.rs` |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 6 | Drafter, config, hooks, target adapter, core detection, wiring |
| Security | 1 | Load-time validation of head tensors |
| Correctness | 1 | NVFP4 `weight_scale_2` rename |
| Documentation | 2 | `docs/supported-models.md`, `docs/mtp-policy-api.md` |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `a730684e7` | feat | run the Nemotron-H bundled MTP head as a drafter |
| `b7272b7c5` | fix | validate MTP head shape, scale count and block size |
| `244ad2ec6` | merge | origin/main into the branch |

---

## 8. Follow-up Actions

### Required
- [ ] Batched verify: run the sub-operations that are bit-identical across T as one block, keep the rest per position, and gate it with `probe_block_chain_exactness`. Without it the drafter is a net slowdown.

### Monitoring Required
- Decode tok/s with and without the drafter on any checkpoint that enables it; the drafter should not be recommended until a batched verify lands.

### Future Improvements
- Drafter prefill is not chunked, so a long prompt prefills the head in one pass.
- Prompt-cache reuse after an MTP burst is unverified on the real checkpoint. Two chained raw completions matched the classic server's text, but neither server reused cached tokens on turn 2 (`cached_tokens` 0, 0 snapshot hits), so the adopted-prefix path ran only in the toy-model unit test.
- Not run: Metal, image requests with a drafter configured, the native `nvidia/...-NVFP4` pack (#3201).

---

## Appendix

### A. Test Results
- `cargo test --profile test-fast --features cuda -p mlxcel --lib nemotron_h`: 112 passed, including `mamba_rollback_matches_shorter_forward`, `mtp_head_loads_only_mtp_tensors`, `native_layout_drops_kv_scales_and_stacks_experts`, `refuses_wrong_pattern_and_depth`, `refuses_an_eh_proj_of_the_wrong_shape`, `dense_nvfp4_tensor_scale_must_hold_one_element`, `block_size_is_capped`.
- `drafter_loader` 4 passed, `speculative_burst` 74 passed, `-p mlxcel-core drafter::` 358 passed.
- clippy `-D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_cross_repo_refs.py` clean.
- CLI, real pack: text identical with and without `--draft-model`, as specified and with `--show-reasoning`.
- Server, real pack: one temperature-0 `/v1/chat/completions` request, identical `reasoning_content` (1057 characters) and empty `content`; the request ran on the scheduler slice path.

### B. Performance Benchmarks
See section 2.2. Single prompt, single host, other builds running; treat the tok/s figures as indicative of direction (drafter slower), not as a precise ratio.

### C. References
- Issue #3260 and the PR body of #3869.
- Neywa-Labs/mlx-vlm#2528, #2145.
