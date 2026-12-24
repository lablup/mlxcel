# Technical Report: PR #3936 - Default the Nemotron-H B=1 MTP burst on for CUDA

**Date**: 2026-12-13
**Status**: Needs Follow-up (open at the time of writing; closes #3929; measured on GB10 sm_121 only; the cause of a last-two-token difference after the adaptive profiling window without `MLXCEL_SDPA_DETERMINISTIC=1` is not isolated)
**Languages**: Rust, Markdown
**Risk Level**: Medium (a default changes: a server launched with a Nemotron-H drafter on CUDA now runs the speculative burst where it ran classic decode; every persisted MTP hint on every host is invalidated once)

## Executive Summary

After PR #3924 made the Mellum and Nemotron-H MTP block verify byte-identical and batched, a default `mlxcel-server --model-draft` on GB10 still ran classic decode for both pairings. Two things kept it there: the hint store under `~/.cache/mlxcel/mtp-policy/` held v3 `decline` verdicts settled before the batched verify existed, and the static gate `mtp_b1_default` declines every batch-capable target off Apple Silicon, which is what an ambiguous adaptive profile and `MLXCEL_MTP_ADAPTIVE=0` fall back to. This PR bumps the hint format from v3 to v4, so every old verdict is ignored and the pairing re-profiles once, and gives `mtp_b1_default` a fourth input, `verify_batches_weight_reads`: a batch-capable target whose proven verify plan reads the dense projections and the LM head once per block defaults on. The input is answered by a family match that returns `true` only for Nemotron-H (and its Nano Omni VLM wrapper), so Mellum, which proves the same plan, keeps declining. Through the server on GB10, the Nemotron 3.5 Super NVFP4 pack at block 4 forced on measured 1.74x to 1.78x classic decode on a code prompt and 1.56x to 1.67x on prose, and the adaptive policy on a fresh store settles it to enable (estimate 1.71 to 1.75 against the 1.5 floor). Mellum block 2 stayed within host noise of classic and settles to the static decline. Under `MLXCEL_SDPA_DETERMINISTIC=1` output is byte-identical to a classic server on the chat and completion routes.

---

## 1. Problem Statement

### 1.1 Background

PR #3924 (#3912) added the `gemv_rows` kernel so the Mellum and Nemotron-H verify forwards could batch dense projections, the router gate product and the LM head while staying byte-identical to classic decode. `speculative_bench` at B = 1 then measured Nemotron 3.5 Super block 4 at 1.64x to 1.71x classic on `Write a quicksort in Python.` and 1.30x to 1.39x on the default prompt, and Mellum 2.1 12B block 2 level with classic. The #3924 report left two follow-ups: rerun `mlxcel-server --model-draft`, and re-measure the `MLXCEL_ENABLE_MTP_B1` default for the server, which declined the B = 1 burst on this host unless the variable was set (#3878 record). Issue #3929 asked for that measurement and for the gate change the data supports, per family or per hardware.

### 1.2 Existing Issues

- **Stale persisted verdicts.** The adaptive policy (#333) persists one enable/decline verdict per (target, drafter, hardware, block size) pairing. On this host both pairings had v3 hints saying `decline`, settled before the batched verify, and a default launch read them back without profiling.
- **A static gate with no CUDA path for batch-capable targets.** `mtp_b1_default` returns `true` for non-batchable targets and, for batch-capable ones, `wide_quantized_projections()`, which is Apple GPU generation 15 and later and always false on CUDA. Both Mellum and Nemotron-H report `supports_batching() == true`, so the static answer on GB10 was decline for both.
- **The static gate decides more than it looks.** It is the whole decision with `MLXCEL_MTP_ADAPTIVE=0`, and it is what `MtpPolicy` falls back to when a profiling window lands in the ambiguous band. Nemotron's estimate clears the 1.5 enable floor by only about 0.2, so a lower-acceptance workload can drop into that band and hit the static decline.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| The burst produces different text from classic decode on the default path | High | Low under `MLXCEL_SDPA_DETERMINISTIC=1` (byte-identical in every measured arm); without it, servers that ran the adaptive profiling window differ from classic at positions 255 and 256 of the Nemotron code prompt, cause not isolated (see 2.4) |
| `MLXCEL_GEMV_ROWS=0` alone does not stop the burst | Medium | Medium (a persisted adaptive `enable` carries no plan and is reused, so the burst runs on the slower per-row plan; this host's store now holds v4 `enable` for Nemotron; `MLXCEL_ENABLE_MTP_B1=0` is the reliable off switch) |
| A host that serves a lower plan rung (`ROW_ROUTER` or `ROW_ROPE`) defaults on unmeasured | Medium | Low to medium (`batches_weight_reads()` is true for both; only `BATCHED` was served and measured on GB10; other CUDA parts were not run) |
| The Nemotron-H Nano Omni VLM wrapper defaults on unmeasured | Medium | Medium (it is in the family match; only the Nemotron 3.5 Super text pack was measured) |
| Every pairing on every host re-profiles once after upgrade | Low | Certain (the version bump is global, Apple hosts included; a profiling window costs a few requests) |
| Burst chat turns store a decode-written snapshot (#3934) | Medium | Higher than before (the burst now runs by default for Nemotron-H when a drafter is configured) |

---

## 2. Technical Review

### 2.1 Why the default launch declined

| Cause | Evidence | Fix in this PR |
|---|---|---|
| v3 `decline` hints from before #3924 | The host's store held them for both pairings; a default launch ran classic decode unless `MLXCEL_ENABLE_MTP_B1=1` | `HINT_VERSION` 3 to 4: `PolicyStore::load` already returns `None` on a version mismatch (covered by the existing `load_returns_none_on_version_mismatch`), so v3 files trigger a re-profile |
| Static gate declines batch-capable targets on CUDA | `wide_quantized_projections()` is false off Apple Silicon | `mtp_b1_default(env, batching, wide, verify_batches_weight_reads)` returns `wide || verify_batches_weight_reads` for batch-capable targets |

With an empty store the adaptive policy settles as follows, the same in every round:

| Pairing | Accepted per round | Classic step | Estimate | Zone | Verdict |
|---|---|---|---|---|---|
| Nemotron 3.5 Super NVFP4, block 4 | 2.12 | 78.2 to 79.3 ms | 1.71, 1.73, 1.75 | Enable | enable |
| Mellum 2.1 12B, block 2 | 0.70 | 23.9 to 25.7 ms | 1.18, 1.20, 1.20 | Ambiguous | decline (static default) |

So the v4 bump alone fixes Nemotron on this host. The static-default change covers the cases the bump does not: `MLXCEL_MTP_ADAPTIVE=0`, and a Nemotron workload whose estimate falls into the ambiguous band.

### 2.2 How the per-family input is computed

- `BlockVerifyPlan::batches_weight_reads()` is `projections && head`. It is true for `BATCHED`, `ROW_ROUTER` and `ROW_ROPE`, false for `ROW_PROJECTIONS` and `ROWS` (pinned by `proven_plan_reports_whether_the_block_batches_weight_reads`).
- `BlockVerifyWidths::proven_plan(width)` returns the served plan only when the block verify is enabled (`MLXCEL_MTP_VERIFY_BLOCK` not off) and the width's verdict is `Proven`; otherwise `None`, meaning the decode-step chain runs.
- `NemotronHModel::mtp_verify_batches_weight_reads(block)` combines the two. `speculative_burst::mtp_verify_batches_weight_reads(model, block)` dispatches to it for `LoadedModel::NemotronH` and `NemotronHNanoOmniVLM` and returns `false` for every other family, Mellum included.
- Two read sites. `BatchScheduler::with_mtp_policy` reads it once at attach, after `mtp_capable_target` has run the exactness gate at the served width, passes it to `MtpPolicy::with_verify_batches_weight_reads`, and also uses it for the `adaptive_disabled` snapshot's `mtp_enabled`. `BatchScheduler::mtp_b1_should_run` reads it per request when no adaptive policy is attached (`MLXCEL_MTP_ADAPTIVE=0`); the read is a cell lookup with no per-token cost.
- Because the input follows the served plan, `MLXCEL_GEMV_ROWS=0` (the gate falls back to `ROW_PROJECTIONS`) or `MLXCEL_MTP_VERIFY_BLOCK=0` (no plan) makes the static default decline again. Verified on the server: with `MLXCEL_MTP_ADAPTIVE=0 MLXCEL_GEMV_ROWS=0` the endpoint reports `mtp_enabled: false` and both prompts decode classically at 12.0 and 12.6 tok/s. That covers the static default only. A persisted adaptive `enable` is reused under either switch.

### 2.3 Performance

Protocol, from the record: GB10, mlxcel `85a9a7f0e` (main after #3924, before this PR's change), `test-fast --features cuda`, each arm its own `mlxcel-server` with its own `MLXCEL_CACHE_DIR`, arms `classic`, `on` (`MLXCEL_ENABLE_MTP_B1=1`), `off` (drafter loaded, `=0`), `adaptive` (four profiling requests first) and `null` (a second classic server), arm order rotated by round, three rounds, 256 tokens, temperature 0, default attention, tok/s from the server's `predicted_per_second`. Every drafter-served row reports `draft_n`. This sweep measures the forced and adaptive arms that the new default selects; the patched default itself was validated in one round (below).

Nemotron 3.5 Super NVFP4, block 4, tok/s by round:

| Arm | Code | Prose |
|---|---|---|
| Classic | 12.9, -, 12.8 | 13.1, -, 13.0 |
| Classic again (null arm) | 12.4, 12.3, 12.5 | 13.1, 12.3, 12.6 |
| Drafter, switch `0` | 12.4, 12.7, 11.9 | 11.2, 13.1, 12.1 |
| Drafter, switch `1` | 22.3, 21.9, 22.0 | 20.8, 19.2, 21.4 |
| Drafter, adaptive | 20.9, 21.4, 21.6 | 20.8, 19.8, 20.6 |

Against the mean of the round's classic servers the forced burst is 1.74x to 1.78x on code and 1.56x to 1.67x on prose; adaptive is 1.65x to 1.74x on code and 1.59x to 1.61x on prose. The round 2 classic server was killed during warmup by host memory pressure from another job; the null arm covers that round. In rounds 1 and 3 the two classic servers differ by at most 0.5 tok/s, and the null arm's own spread across rounds is at most 0.8 tok/s. Acceptance: 76 to 77 percent on code, 69 to 71 percent on prose.

Mellum 2.1 12B, block 2:

| Arm | Code | Prose |
|---|---|---|
| Classic | 34.5, 41.2, 37.2 | 37.7, 42.2, 38.4 |
| Classic again (null arm) | 42.6, 39.2, 40.3 | 43.3, 40.2, 41.8 |
| Drafter, switch `0` | 41.7, 41.0, 41.6 | 42.4, 41.3, 41.0 |
| Drafter, switch `1` | 45.0, 44.8, 42.0 | 43.9, 43.6, 40.3 |
| Drafter, adaptive (declined) | 42.1, 37.0, 41.2 | 43.4, 38.0, 41.9 |

The forced burst is ahead of the switch-off arm in five of six pairs by 1 to 10 percent and behind once by 2 percent, while the two classic servers differ by up to 8.1 tok/s in a round. That does not separate from host noise, which is why Mellum is outside the family match.

After the change, one round, no environment overrides, the real hint store still holding the two v3 verdicts: Nemotron ignored its v3 hint, profiled (`profiling`, then `settled` / `enable`, estimate 1.72) and wrote a v4 hint; code and prose ran at 20.8 and 20.4 tok/s; a restart loaded the persisted `enable` without profiling (21.3 and 20.1); with `MLXCEL_MTP_ADAPTIVE=0` the endpoint reported `adaptive_disabled` with `mtp_enabled: true` (it was `false` before) and the burst ran at 21.5 and 21.1. Mellum profiled and settled to decline, and its static default stays `false`. The host's mtp-policy store now holds v4 hints.

### 2.4 Output identity

- With `MLXCEL_SDPA_DETERMINISTIC=1`: classic, forced-on, adaptive after settling and a second classic server return byte-identical text on `/v1/chat/completions` and `/v1/completions`, both prompts, 256 tokens, both pairings. Drafter-served arms carry `draft_n` (Nemotron: 179 of 231 accepted on code, 167 of 265 on prose). The Mellum adaptive server had settled to decline, so its rows compare classic against classic. The post-change default launch (restored `enable`) was also byte-identical to classic on both routes.
- Without the switch: every Mellum response is byte-identical across all 15 throughput servers. On Nemotron prose the context passes 256 tokens and two classic servers already disagree (#2128), so identity is undecidable there. On Nemotron code every classic, null, `0` and `1` server agrees, but the three adaptive servers differ from them in the last two tokens. The split follows whether the process ran the adaptive profiling window: a restart that loaded the persisted verdict, the `MLXCEL_MTP_ADAPTIVE=0` server and a classic server replaying the same warmup and profiling prompts all return the classic text. The cause is not isolated. Since the first default launch of each pairing runs that window, this now sits on the default path for a fresh store.

### 2.5 Compatibility & Dependencies

- **Behavior change**: on CUDA, a Nemotron-H target with `--model-draft` now runs the B = 1 burst by default (adaptive enable, or static enable when adaptive is off or ambiguous). Apple GPU generation 15 and later is unaffected (already on); non-batchable targets are unaffected (already on). Mellum and every other batch-capable family on CUDA still decline. Apple generation 13 with a Nemotron-H target would follow the proven plan as well; that combination was not run.
- **Hint store**: format v4. Every v3 hint on every host is ignored once and its pairing re-profiles.
- **API**: `GET /v1/internal/mtp-policy` reports `mtp_enabled: true` under `adaptive_disabled` for Nemotron-H when the plan is proven (`docs/mtp-policy-api.md`).
- **Switches**: `MLXCEL_ENABLE_MTP_B1=0` always off, `=1` always on (Mellum opt-in). `MLXCEL_GEMV_ROWS=0` and `MLXCEL_MTP_VERIFY_BLOCK=0` remove the static exception only.
- **New Dependencies**: none.
- **Not run**: Metal, CUDA parts other than sm_121, the streaming routes with a drafter, Mellum on prompts long enough for its exactness probe to cross 256 tokens, the Nemotron-H Nano Omni VLM.

### 2.6 Code Quality

- **Test Coverage**: `mtp_b1_default_follows_batched_verify_off_apple` (static decision off Apple: on with the plan, off without it, env override wins both ways, the new input never revokes an existing on path); `ambiguous_profile_enables_with_batched_verify_off_apple` (a measured ambiguous profile settles to enable with the flag and decline without it); `proven_plan_reports_whether_the_block_batches_weight_reads` (rung mapping, unproven and declined widths, a narrower plan proven later removes the property). Existing `mtp_b1_default` call sites in tests gain `false`. v3 rejection relies on the existing version-mismatch test; there is no v3-specific test.
- **Orchestrator gate**: passed on b53fe0dc2 (head merged with main; GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; filters mtp_policy 66, speculative_burst 76, mtp_block_verify 9, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 7, speculative_exactness 28 passed (342 total), 0 failed, 8 ignored; contract checks and `cargo fmt --check` green
- **Technical Debt**: the property is computed from the plan, but eligibility is a hard-coded family match. Adding a family means editing `mtp_verify_batches_weight_reads`, and the docs comment records why Mellum is excluded.

---

## 3. Technical Decisions

### 3.1 Per-family gate, keyed on the served plan

**Context:** The issue offered a per-family or per-hardware change. The hardware split already exists (`wide_quantized_projections`) and has no CUDA meaning.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Only bump the hint version | Fixes this host's default launch for Nemotron | `MLXCEL_MTP_ADAPTIVE=0` and an ambiguous Nemotron profile still decline a pairing measured 1.56x to 1.78x |
| Per-hardware: enable batch-capable targets on CUDA | One predicate | Mellum would default on at no measurable gain, and every other batch-capable family on CUDA would default on unmeasured |
| **Chosen: v4 bump plus a per-family input that reads the proven plan** | Defaults on only where the measurement supports it; turns off with the plan | Family allowlist to maintain; lower plan rungs and the VLM wrapper inherit it unmeasured |

**Rationale:** The speed-up comes from the verify reading each dense weight once per block, so the input asks the plan for exactly that rather than asking for a model name alone. Mellum proves the same plan but does not win at block 2, so the family match is what keeps it out.

**Trade-offs:** The plan check narrows the allowlist but does not prove profit on every host that proves the plan.

### 3.2 Invalidate every v3 hint rather than only Nemotron-H's

**Context:** Only Nemotron-H verdicts on CUDA were known to be stale.

**Rationale:** The hint carries no plan or code-era marker, so a version bump is the only existing mechanism to retire a verdict, and it already has a tested load path. The cost is one profiling window per pairing on every host.

**Trade-offs:** Hints are still not keyed on the plan, which is why a persisted `enable` outlives `MLXCEL_GEMV_ROWS=0` (see 8).

### 3.3 Compute the input at attach, after the exactness gate

**Context:** `proven_plan` is `None` until the gate has run at the width.

**Rationale:** `with_mtp_policy` already runs `mtp_capable_target` at attach, so the input is read right after it and stored in the policy. The static path without a policy reads it per request through the same helper.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
B=1 decision, batch-capable target:
  env MLXCEL_ENABLE_MTP_B1 set -> env
  adaptive: enable / decline zones -> estimate; ambiguous -> static
  static = wide_quantized_projections (false on CUDA) -> decline
  persisted v3 verdict reused on restart

[After]
  env MLXCEL_ENABLE_MTP_B1 set -> env (unchanged)
  adaptive: same zones; v3 hints ignored, v4 written
  static = wide_quantized_projections || verify_batches_weight_reads
           verify_batches_weight_reads = family is Nemotron-H
                                         && proven_plan(block).batches_weight_reads()
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/server/batch/speculative_burst.rs` | `mtp_b1_default` and `mtp_b1_burst_enabled` take `verify_batches_weight_reads`; new `mtp_verify_batches_weight_reads(model, block)`; doc comments with the measurement and switch scope |
| `src/server/batch/mtp_policy.rs` | `HINT_VERSION` 4; `verify_batches_weight_reads` field and `with_verify_batches_weight_reads`; `static_default` passes it |
| `src/server/batch/scheduler/config.rs` | Read the input at attach and feed the policy and the `adaptive_disabled` snapshot |
| `src/server/batch/scheduler/prefill.rs` | `mtp_b1_should_run` reads the input per request on the static path |
| `src/models/mtp_block_verify.rs`, `nemotron_h_mtp_probe.rs` | `batches_weight_reads`, `proven_plan`, `NemotronHModel::mtp_verify_batches_weight_reads` |
| Tests: `mtp_block_verify_tests.rs`, `mtp_policy_tests.rs`, `speculative_burst.rs` tests, `qwen4_moe_mtp_checkpoint_tests.rs` | New tests in 2.6; call sites updated |
| `docs/environment-variables.md`, `docs/mtp-policy-api.md`, `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` | v4 hints, the Nemotron-H default and switch scope, the "Server B = 1 default, issue #3929" section |

### 4.3 Data Model Changes

Persisted hint `version` field 3 to 4; schema otherwise unchanged.

---

## 5. Learning Points

### 5.1 A persisted verdict outlives the code that earned it

**Concept:** A cached measurement is only valid for the code era that produced it.

**Application in this PR:** The #3924 speed-up was invisible to default launches because v3 verdicts from before it were reused. The record's protocol avoided this by giving every arm its own `MLXCEL_CACHE_DIR`; the fix retires the old era with a version bump. The same gap remains in the other direction: a v4 `enable` does not know which plan earned it.

### 5.2 The fallback is a decision too

**Concept:** A static default that only "applies when adaptive is off" also decides every ambiguous adaptive window.

**Application in this PR:** Nemotron's estimate sits 0.2 above the enable floor, so the static default was one workload shift away from deciding it. The PR treats the static path as an explicit decision and validates it on its own (`MLXCEL_MTP_ADAPTIVE=0`, with and without `MLXCEL_GEMV_ROWS=0`).

### 5.3 Byte identity has to be scoped to its conditions

**Concept:** "Byte-identical" claims depend on the attention kernel's determinism at the context length.

**Application in this PR:** The claim holds under `MLXCEL_SDPA_DETERMINISTIC=1`. Without it, two classic servers already disagree on long Nemotron contexts, and a profiled adaptive server differs on the last two tokens of a short one for a reason not yet found.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `mtp_b1_default` | Static B = 1 MTP decision core | Gains the per-family input |
| `MtpPolicy` / hint store | Adaptive profiling and persisted verdicts (#333) | v4 format; ambiguous windows fall back to the static default |
| `BlockVerifyPlan::batches_weight_reads` | Plan property: projections and LM head read once per block | What the static default keys on |
| `MLXCEL_ENABLE_MTP_B1` | Manual override, both directions | The reliable off switch |
| `MLXCEL_GEMV_ROWS`, `MLXCEL_MTP_VERIFY_BLOCK` | Kill switches for the batched plan | Remove the static exception, not a persisted enable |
| `MLXCEL_SDPA_DETERMINISTIC=1` | Deterministic decode SDPA on CUDA | Condition of the byte-identity results |

### Related PRs/Issues
- Issue #3929: this work.
- Issue #3912, PR #3924: the `gemv_rows` batched verify this default relies on.
- Issue #3878, PR #3911: block verify, plan ladder, probe; the earlier server decline record.
- Issue #333: adaptive MTP policy. Issue #736: measured estimator. Issue #165, #1217: static per-hardware gate.
- Issue #1201: MTP byte-identity contract. Issue #2128: long-context decode SDPA non-determinism.
- Issue #3934: burst chat turns storing a decode-written snapshot, more relevant now that the burst runs by default for Nemotron-H.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 12 |
| Lines added | +417 |
| Lines deleted | -32 |
| Tests added | 3 (`mtp_b1_default_follows_batched_verify_off_apple`, `ambiguous_profile_enables_with_batched_verify_off_apple`, `proven_plan_reports_whether_the_block_batches_weight_reads`) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Behavior | 1 | Nemotron-H B = 1 burst defaults on off Apple Silicon when the batched plan is proven |
| Persistence | 1 | Hint format v3 to v4 |
| Tests | 3 | Static gate, adaptive ambiguous case, plan property |
| Documentation | 3 | Environment variables, policy API, benchmark record section |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `2ff87480a` | update | default the Nemotron-H B=1 MTP burst on for CUDA |
| `3a2360dbc` | docs | record the post-change MTP default validation on GB10 |
| `b1587ca58` | docs | scope the Nemotron-H MTP kill switches to the static default |

The branch also carries a merge of main (`b53fe0dc2`), not described here.

---

## 8. Follow-up Actions

### Required
- [ ] Isolate the last-two-token difference on the Nemotron code prompt between servers that ran the adaptive profiling window and classic servers, without `MLXCEL_SDPA_DETERMINISTIC=1`. It is on the default path for a fresh store.
- [ ] Resolve #3934 (burst chat turns storing a decode-written snapshot), now reached by default for Nemotron-H with a drafter.
- [ ] Decide whether a persisted verdict should record the plan it was earned under, so `MLXCEL_GEMV_ROWS=0` or `MLXCEL_MTP_VERIFY_BLOCK=0` also retires an adaptive `enable`. Until then, operators use `MLXCEL_ENABLE_MTP_B1=0`.

### Monitoring Required
- First launches after upgrade re-profile every pairing; watch the settled verdicts at `GET /v1/internal/mtp-policy`.
- Any host whose gate serves `ROW_ROUTER` or `ROW_ROPE` for Nemotron-H defaults on without a measurement.

### Future Improvements
- Measure on CUDA parts other than sm_121, on Metal (including Apple generation 13 with a Nemotron-H target), the streaming routes with a drafter, the Nemotron-H Nano Omni VLM, and long-prompt Mellum.
- Revisit Mellum if a later change lowers its per-token expert traffic.

---

## Appendix

### A. Test Results
- From the PR body, on GB10: `server::batch::mtp_policy::tests` (56), `speculative_burst::tests::mtp_b1*` (4), `models::mtp_block_verify::tests` (4), the qwen4_moe static-gate test (1); `cargo clippy --profile test-fast --features cuda -p mlxcel --lib --tests -- -D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` clean.
- Real-checkpoint server sweeps and post-change default launch as in 2.3 and 2.4.
- Orchestrator gate: passed on b53fe0dc2 (head merged with main; GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; filters mtp_policy 66, speculative_burst 76, mtp_block_verify 9, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 7, speculative_exactness 28 passed (342 total), 0 failed, 8 ignored; contract checks and `cargo fmt --check` green

### B. Performance Benchmarks
See 2.3 and `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` ("Server B = 1 default, issue #3929"). Single shared host; sibling build and test jobs ran alongside, which the null arm measures.

### C. References
- Issue #3929, the PR body of #3936, the benchmark record above, and the #3924 report (`TECHNICAL_REPORTS/0.10/3924-mtp-verify-dense-gemv-rows-20261213.en.md`).
