# Technical Report: PR #3622 - test(xla): validate Phase 4 families on IREE-CUDA

**Date**: 2026-12-01
**Reviewer**: -
**Status**: Completed (validation unit; PR open, closes #3357)
**Languages**: Python, Bash (measurement tooling); no Rust change
**Risk Level**: Low

---

## Executive Summary

This PR validates five Phase 4 recurrent families on the IREE CUDA HAL of a GB10 host: Qwen3.5-0.8B, synthetic Qwen3-Next, synthetic Kimi-Linear, RWKV7 0.1B, and RecurrentGemma-2B. All five pass the token-exact and serve reference-exact gates, the gated delta-rule probe passes 11 of 11 cases in both gate modes with a worst max-abs of 7.75e-7 against a 5e-5 tolerance, and none of 2,326 dumped dispatch files from uncached production compiles contains `iree_linalg_ext.scatter`. No lowering fix was needed, so the PR lands no Rust change at all: only measurement tooling, a CUDA section in `FINDINGS_ssm.md`, and the committed evidence under `spike/openxla/cuda_phase4_reference/`.

---

## 1. Problem Statement

### 1.1 Background

Epic #564 moved the OpenXLA/IREE backend through SSM, hybrid, MoE and gated delta-rule work. Earlier units had already run on CUDA (`#3342` for the Mamba2 scan, `#3350` for the Phase 3 hybrids, `#3585` for the packed MoE expert bank), and `#3585` found and fixed a real CUDA-only defect in the grouped sigmoid router. The Phase 4 families, which use the matrix-valued delta rule rather than the selective scan, had gates on `llvm-cpu` and `hip` but no CUDA evidence at all.

Issue #3357 asked for exactly that evidence: run every Phase 4 family through the same `validate_arch` gate on the CUDA HAL, run the delta probe in both gate modes, and check whether the production graphs lower without `scatter`. The unit also inherited a specific concern from #3352: the chunked delta rule contains a fixed 64-step forward substitution, and the issue asked whether that graph still compiles at capacity 4096 on CUDA.

### 1.2 Existing Issues

- **No CUDA execution evidence for the Phase 4 families**: Qwen3.5, Qwen3-Next, Kimi-Linear, RWKV7 and RecurrentGemma were only proven on `local-task` and `hip`.
- **Delta lowering measured only on `llvm-cpu` and `rocm`**: the #3352 lowering table had no CUDA row, so the backend that ships on GB10 was the one without compile-time data.
- **No scatter audit of production CUDA dumps**: earlier units counted dispatches, not whether a dispatch contains `iree_linalg_ext.scatter`, so a scattered lowering could have passed the token-exact gate unnoticed.
- **Mixed oracle availability**: Kimi-Linear and RWKV7 have no HF reference that runs on CPU, so they use mlxcel's own MLX eager model. RecurrentGemma's gated licence was accepted on this account, which is what allowed its real checkpoint to run here.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A Phase 4 family silently fails or diverges on CUDA in production | High | Medium without this gate |
| A scattered lowering passes correctness but costs GPU performance | Medium | Medium |
| The 64-step delta substitution makes capacity-4096 compiles impractical on CUDA | Medium | Low, now measured |
| A lowering fix is made that regresses ROCm while fixing CUDA | High | Low, avoided by landing no lowering change |

---

## 2. Technical Review

### 2.1 Security

This unit executes local checkpoints and local oracles and adds no network, input-parsing, or authentication surface. The only security-adjacent decision is licensing: `google/recurrentgemma-2b` is gated, the licence was accepted on this account, and the real checkpoint was therefore used rather than a substitute. No checkpoint bytes or licence material are committed; the evidence directory holds logs, timings and oracle continuations only.

### 2.2 Performance

Throughput at B=1 (sequential baseline) and B=4 (batched), generation only over the same 8 requests (170 tokens), from the committed `validate_arch` logs:

| family | checkpoint | B=1 tok/s | B=4 tok/s | batched / sequential |
|---|---|---|---|---|
| Qwen3.5 | `Qwen/Qwen3.5-0.8B` @ `2fc06364` | 26.5 | 25.1 | 0.9x |
| Qwen3-Next | synthetic tiny | 453.2 | 476.2 | 1.1x |
| Kimi-Linear | synthetic tiny (MLX oracle) | 563.6 | 621.0 | 1.1x |
| RWKV7 | `fla-hub/rwkv7-0.1B-g1` @ `7450ee04` | 50.7 | 59.8 | 1.2x |
| RecurrentGemma | `google/recurrentgemma-2b` @ `3620f4ca` | 10.5 | 8.1 | 0.8x |

Batching pays on CUDA for the small recurrent graphs and costs on RecurrentGemma-2B. On the real Qwen3.5-0.8B checkpoint, CUDA is at parity with the hip measurements recorded by the earlier unit: 26.5 vs 29.4 tok/s sequential, and 25.1 vs 18.0 tok/s at B=4, so batching helps CUDA (0.9x) where it hurts hip (0.6x). On the tiny synthetic and 0.1B families CUDA decode is slower than hip (Kimi-Linear 621 vs 2115 tok/s at B=4, RWKV7 59.8 vs 85.4, Qwen3-Next 476 vs 1906 at hip's `--maxcap 12`), which tracks the small-graph launch path rather than the recurrent math.

Uncached compile time per module at capacity 256, measured by the dump wrapper, so it includes dump overhead:

| family | prefill | decode | prefill_logits | decode_ragged_logits B=4 |
|--------|--------:|-------:|---------------:|-------------------------:|
| Qwen3.5 | 20.6 | 5.4 | 21.2 | 7.1 |
| Qwen3-Next | 7.1 | 2.6 | 7.1 | 4.7 |
| Kimi-Linear | 16.7 | 3.5 | 9.5 | 4.0 |
| RWKV7 | 16.8 | 4.5 | 17.5 | 4.6 |
| RecurrentGemma | 11.8 | 8.4 | 13.8 | 15.9 |

Delta lowering at capacity 256 and 4096 on CUDA, uncached, tiny probe dims:

| gate | capacity | ops | dispatches | compile s / peak RSS MiB | transient MiB | error |
|------|---------:|----:|-----------:|-------------------------:|--------------:|------:|
| scalar | 256 | 597 | 115 | 3.81 / 184.2 | 1.0 | 5.96e-7 |
| per_channel | 256 | 601 | 116 | 2.20 / 188.0 | 6.7 | 3.87e-7 |
| scalar | 4096 | 1917 | 475 | 17.61 / 327.1 | 15.3 | 2.32e-6 |
| per_channel | 4096 | 1921 | 476 | 22.02 / 323.0 | 107.2 | 8.34e-7 |

The 64-step substitution the issue flagged as a compile risk does not materialize. The capacity-4096 graph compiles in 17.6 to 22.0 s on CUDA, in line with `llvm-cpu` (22.0 to 24.6 s) and far slower than ROCm (6.4 to 6.6 s). The op and dispatch counts are target-independent and match the earlier table, and the CUDA transient plan equals the other backends' plan.

### 2.3 Compatibility and Dependencies

- **Breaking changes**: none. The only production-adjacent change is additive: `delta_lowering_measure.py` gains a `cuda` target and a `device_target` mapping, leaving the `llvm-cpu` and `rocm` paths intact.
- **New dependencies**: none. The unit uses the pinned IREE `3.12.0rc20260721` (`@ dc9601f8`, LLVM 24.0.0git), the existing `spike/openxla/.venv` (torch 2.12.1+cpu, transformers 5.12.1), and the existing `gpu-lock` and `validate_arch.sh`.
- **Compatibility**: NVIDIA GB10, `sm_121`, driver 580.178.04, kernel 7.0.0-1019-nvidia, 121 GiB unified memory, base commit `fc4a1a2be`. ROCm gates and the registered goldens are untouched, which is the point of landing no lowering change.

### 2.4 Code Quality

- **Test coverage**: the structural byte-exact pre-gate ran once, unlocked, as `cargo test -p mlxcel-xla --lib validation::tests` (10 passed, 0 failed). The four contract gates `verify-env-var-docs`, `verify-used-by`, `verify-versions` and `verify-kernel-dtype-keys` pass.
- **Code complexity**: the four new or changed scripts are small and single-purpose: a compile wrapper, a scatter counter, a gate driver, and the `cuda` target in the existing lowering tool.
- **Technical debt**: unchanged in production code. The unit deliberately reuses `validate_arch.sh` rather than building a parallel harness, so the CUDA evidence exercises the same gate path as the fused families.

---

## 3. Technical Decisions

### 3.1 Land evidence, not a lowering change

**Context:** The unit could have responded to any CUDA failure by changing the emitter or the lowering. It found no failure to respond to.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Change the lowering to avoid `scatter` preemptively | Might help an unexercised path | No evidence it is needed; risks a ROCm regression and invalidates goldens |
| **Chosen: measure first, land only tooling and evidence** | No production risk; ROCm and goldens untouched; future failures have a baseline | The evidence must be reproducible and complete, so the artifact set is large |

**Rationale:** All five families compiled and ran unmodified for the CUDA target, the delta probe passed in both modes, and no production dump contained `scatter`. A change with no failing test to justify it would have been speculative and would have widened the regression surface for no measured gain.

**Trade-offs:** The PR is large in bytes (107 files, +7,964 / -11) but almost all of it is logs, JSON and oracle data. A reader who only reads the diff stat may mistake it for a code change; the change summary below makes the split explicit.

### 3.2 Uncached compiles behind a forwarding wrapper

**Context:** Compile time is only meaningful if every module is compiled fresh, and the scatter audit needs the executable sources of the production graphs, not a hand-written probe.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Time a warm cache | Fast to run | Reports cache hits, not compile time |
| Rebuild a separate probe graph for dumps | Simple | Does not prove what production actually compiles |
| **Chosen: fresh absolute `MLXCEL_CACHE_DIR` plus a wrapper that only appends a dump flag** | Measures the real production modules uncached | Adds dump overhead to the timing; costs disk |

**Rationale:** `iree_dump_wrapper.sh` forwards every backend flag unchanged and adds only `--iree-hal-dump-executable-sources-to=<module>`. The backend names its input `<tag>-c<capacity>-<hash>.mlir`, so each module's dump lands in its own directory and dumps cannot overwrite each other. The wrapper also appends one JSON line per invocation with module, elapsed time and exit status, which is what produces the compile-time table instead of an estimate.

**Trade-offs:** The recorded seconds include the dump overhead, so they are upper bounds. The tooling comments call this out rather than subtracting an unmeasured constant.

### 3.3 Audit `scatter` per module at the executable-source level

**Context:** `scatter` is legal on CUDA, so it cannot be caught by correctness. It has to be found in the compiled dispatches.

**Rationale:** `scatter_summary.py` counts `iree_linalg_ext.scatter` in every executable-source file of each of the four production modules (prefill, decode, prefill_logits, ragged B=4). The result is a per-module count, not a single family verdict, so a future regression points at the module that introduced it.

**Trade-offs:** The audit sees executable sources, not the final device binary, so it proves the lowering does not request `scatter` rather than that no backend pass introduces one later. The earlier units used the same contract, so the CUDA row is comparable.

### 3.4 Oracle per family, including a gated checkpoint

**Context:** Kimi-Linear and RWKV7 have no HF reference that runs on CPU at these shapes.

**Rationale:** Qwen3.5, Qwen3-Next and RecurrentGemma use HF transformers fp32 continuations; Kimi-Linear and RWKV7 use mlxcel's own MLX eager model, the substitute approved in #3352. For RecurrentGemma the gated licence was accepted, so the real `google/recurrentgemma-2b` checkpoint ran and its fp32 oracle is committed as `recurrent_gemma-oracle.json`. The recorded oracle makes the gate rerunnable without a live HF fetch.

**Trade-offs:** The MLX-eager oracles are not independent references, so for Kimi-Linear and RWKV7 the gate is mlxcel-XLA against mlxcel-MLX, not against an external implementation.

### 3.5 Reuse `validate_arch.sh` rather than a bespoke harness

**Context:** A family gate needs a token-exact stream, a batched serve check, and throughput.

**Rationale:** `scripts/xla/validate_arch.sh --device cuda --batch 4 --requests 8 --maxcap 24` already produces all three and is the same entry point the hip unit used. `cuda_phase4_gates.sh` only orchestrates it once per family with a fresh cache and the dump wrapper, so the CUDA evidence is directly comparable to the ROCm evidence.

**Trade-offs:** The harness reports text and token counts, not server-side token IDs, so the Qwen3.5 serve gate is exact-text plus token-count parity rather than ID parity. The committed `result.json` records that boundary explicitly.

---

## 4. Implementation Details

### 4.1 Tooling

| Path | Change |
|---|---|
| `spike/openxla/delta_lowering_measure.py` | Adds a `cuda` target and a `device_target()` mapping so `--targets cuda --devices cuda` runs the existing lowering measurement on the CUDA HAL. Additive to the `llvm-cpu` and `rocm` paths. |
| `spike/openxla/iree_dump_wrapper.sh` | Forwards every `iree-compile` flag unchanged, appends `--iree-hal-dump-executable-sources-to` per module, and logs one JSON timing row per invocation. |
| `spike/openxla/scatter_summary.py` | Counts `iree_linalg_ext.scatter` per executable-source module and writes a per-module JSON summary. |
| `spike/openxla/cuda_phase4_gates.sh` | Drives the delta gate and one `validate_arch` pass per family with a fresh absolute cache, the dump wrapper and the scatter summary. |

### 4.2 Evidence layout

`spike/openxla/cuda_phase4_reference/` holds `provenance.json` (host, driver, kernel, IREE commit, base commit, checkpoints and revisions, oracle environments, gate commands), the per-family `validate_arch` logs and `compile-times-*.jsonl`, the per-family `scatter-summary-*.json`, `delta-cuda.log` and its per-case JSON, `delta-lowering-cuda.json` and `.log`, the Kimi probe logs, the RWKV7 synthetic parity log, the RecurrentGemma fp32 oracle, and the Qwen3.5 CLI/server evidence under `server/`.

### 4.3 Reproduce

```bash
eval "$(scripts/iree/setup-cuda.sh --env)"
cargo build --release --features xla-iree --bin mlxcel --bin mlxcel-server \
  --example xla_ssm_probe --example xla_oracle_check --example xla_batch_bench
cargo test -p mlxcel-xla --lib validation::tests    # structural gate, unlocked
gpu-lock run --tag xla-ssm -- spike/openxla/cuda_phase4_gates.sh OUT_DIR
```

The driver runs `delta_gate.sh OUT_DIR/delta-cuda cuda` and then one `validate_arch.sh` pass per family. Every GPU command stays under `gpu-lock`; the structural cargo test is deliberately outside it, because a build wrapped in the lock is held by the sccache daemon.

---

## 5. Learning Points

### 5.1 Executable-source dumps as a lowering audit

**Concept:** `iree-compile` can dump the executable-source modules it produces, which are the dispatch-level programs after lowering. Counting an op there answers "did the lowering use this op", which correctness gates cannot answer for a legal-but-slow op such as `scatter`.

**Application in this PR:** The wrapper appends the dump flag to every production compile, each module gets its own directory keyed by the backend's `<tag>-c<capacity>` input name, and `scatter_summary.py` aggregates per module. The result is 0 of 642 (Qwen3.5), 0 of 526 (Qwen3-Next), 0 of 474 (Kimi-Linear), 0 of 334 (RWKV7) and 0 of 350 (RecurrentGemma), 2,326 files in total.

**Common Use Cases:**
- Auditing a specific op (`scatter`, `gather`, `reduce_window`) in real production graphs.
- Comparing two targets' lowering of the same StableHLO input.
- Attaching a dispatch count and transient plan to a compile-time record.

### 5.2 Launch-bound small models are not throughput gates

**Concept:** A tiny recurrent graph spends most of each step in launch overhead, so its token rate tracks host and driver scheduling more than the model math.

**Application in this PR:** The first pass, before the cache path was made absolute, measured Qwen3-Next at 704.5 tok/s sequential while the committed pass measured 453.2 tok/s for the same graph. The FINDINGS section records the first pass explicitly and treats the small-model figures as ranges. Only Qwen3.5-0.8B repeats within 3%, which is why the CUDA-versus-hip comparison is made on that checkpoint.

**Common Use Cases:**
- Deciding which model is allowed to support a performance claim.
- Reporting a sweep as paired ranges rather than single values.
- Separating a correctness gate from a throughput observation.

### 5.3 Compile-time noise needs a discarded pass on record

**Concept:** Host noise moves single uncached compiles by factors, so a compile-time table needs its outliers disclosed rather than smoothed.

**Application in this PR:** One Kimi-Linear prefill compiled in 8.3 s in a discarded pass and 16.7 s in the committed pass. The committed table keeps 16.7 s and the text names the 8.3 s pass, so a reader does not treat the table as a tight measurement.

**Common Use Cases:**
- Any compile-time or throughput table produced on a shared host.
- A/B comparisons where a null arm establishes the method floor.
- Reproducibility records that must distinguish measurement noise from a code effect.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `iree_linalg_ext.scatter` | IREE dialect op that writes indexed elements into a tensor | The op this unit audits for; legal on CUDA but a performance risk |
| executable source | The dispatch-level module an IREE backend produces from StableHLO | What the dumps count, closer to the device program than the input graph |
| delta rule | Matrix-valued linear-attention recurrence with a per-step correction | The recurrence behind Qwen3.5, Qwen3-Next and Kimi-Linear |
| chunked forward substitution | Fixed 64-step solve of the intra-chunk delta system | The graph whose capacity-4096 compile time the issue asked about |
| `validate_arch.sh` | Shared per-model gate: structural, token-exact, serve reference-exact, throughput | The reused harness that makes CUDA and hip results comparable |

### Related Technologies and Frameworks

- **IREE**: OpenXLA's compiler and runtime. This unit targets its CUDA HAL on `sm_121`.
- **OpenXLA / StableHLO**: the graph dialect the mlxcel XLA emitter produces.
- **MLX**: the eager implementation used as the oracle for Kimi-Linear and RWKV7.

### Related PRs and Issues

- Issue #3357: validate the Phase 4 families on IREE-CUDA. Closed by this PR.
- Issue #3352: the gated delta-rule primitive and its `llvm-cpu`/`rocm` lowering table.
- Issue #3350: Phase 3 hybrids on IREE-CUDA, the template for the family table.
- Issue #3585: packed MoE expert bank, which fixed the signed i32 router reduction on CUDA.
- Epic #564: the OpenXLA/IREE backend program.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 107 |
| Lines added | +7,964 |
| Lines deleted | -11 |
| Rust source changed | 0 |
| New or changed scripts | 4 |
| Evidence files | 102 (logs, JSON, oracle data, provenance) |
| Dispatch files audited | 2,326 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Performance measurement | 4 | `cuda` target in the lowering tool, dump wrapper, scatter summary, gate driver |
| Documentation | 1 | CUDA section in `FINDINGS_ssm.md` |
| Evidence | 102 | Family logs, compile timings, scatter summaries, delta probe and lowering rows, oracles and provenance |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `b806994` | test | test(xla): validate Phase 4 families on IREE-CUDA |

---

## 8. Follow-up Actions and Limits

### Required

- [ ] None for this unit. No production code changed and no registered gate moved.

### Limits

- No ROCm or hip gate ran here: this host has no ROCm device, so the CUDA results extend the hip results recorded by the earlier units rather than re-measuring them.
- The Kimi-Linear 48B-A3B checkpoint was not used. Its f32 load does not fit, so the synthetic tiny checkpoint and the `kimi_prod` probe dimensions remained the subject.
- No separate RWKV7 CLI/server shared-harness gate ran, and no RecurrentGemma CLI/server gate ran. The Qwen3.5 CLI/server gate is the only end-to-end serve evidence in this unit.
- The tiny synthetic and 0.1B families are launch-bound and their throughput varies run to run. Qwen3-Next measured 453 to 704 tok/s across passes, so those figures should be read as ranges, not precise values.
- Compile times are host-noisy: one Kimi-Linear prefill measured 8.3 s in a discarded pass and 16.7 s in the committed one.
- The production-width per-channel transient of 12.4 GiB recorded by the Kimi-Linear unit remains unaddressed. This unit retests the tiny-dim probe only and does not reduce or re-measure that transient at production width.

### Monitoring Required

- None. No production path changed, so no runtime metric moves because of this PR.

### Future Improvements

- A RWKV7 and RecurrentGemma CLI/server gate, to match the Qwen3.5 serve evidence.
- A ROCm rerun of the same driver on a host with a ROCm device, to close the cross-backend table.
- A chunk-size or `Dk`-blocking change that bounds the per-channel 12.4 GiB production transient (the follow-up already recorded under #3354).

---

## Appendix

### A. Test Results

| Gate | Result |
|------|--------|
| delta probe, `cuda`, both modes | PASS, 11/11 cases, worst max-abs 7.75e-7 vs 5e-5 |
| Qwen3.5 `validate_arch` | token-exact PASS, serve reference-exact PASS |
| Qwen3-Next `validate_arch` | token-exact PASS, serve reference-exact PASS |
| Kimi-Linear `validate_arch` | token-exact PASS, serve reference-exact PASS |
| RWKV7 `validate_arch` | token-exact PASS, serve reference-exact PASS (MLX oracle) |
| RecurrentGemma `validate_arch` | token-exact PASS, serve reference-exact PASS |
| RWKV7 synthetic parity, CUDA | 1 passed, 6.05 s |
| Qwen3.5 CLI versus HF oracle | 40/40 token-exact |
| Qwen3.5 concurrent server | 8/8 exact text and token count (non-stream and SSE) |
| Structural byte-exact | 10 passed, 0 failed |
| Contract gates | `verify-env-var-docs`, `verify-used-by`, `verify-versions`, `verify-kernel-dtype-keys` all pass |

### B. Performance Benchmarks

The throughput and compile-time tables are in section 2.2. Delta probe values per case are in `spike/openxla/cuda_phase4_reference/delta-cuda.log`; the lowering rows are in `delta-lowering-cuda.json`. Kimi-Linear probe dimensions against hip:

| dims | mode | CUDA worst | hip worst |
|------|------|-----------:|----------:|
| `kda` (`Hv 4`, `Dk 16`) | decode B=3 | 1.79e-7 | 1.19e-7 |
| `kda` | prefill 256, real_len 200 | 3.58e-7 | 3.58e-7 |
| `kimi_prod` (`Hv 32`, `Dk 128`) | decode B=3 | 1.19e-7 | 1.19e-7 |
| `kimi_prod` | prefill 256, real_len 200 | 2.83e-7 | 2.68e-7 |

### C. References

- `spike/openxla/FINDINGS_ssm.md`, section "Phase 4 families on IREE-CUDA (issue #3357)".
- `spike/openxla/cuda_phase4_reference/provenance.json`.
- `spike/openxla/cuda_phase4_reference/delta-cuda.log`, `delta-lowering-cuda.json`, `scatter-summary-*.json`, `compile-times-*.jsonl`.
- `spike/openxla/cuda_phase4_reference/server/result.json` for the Qwen3.5 serve evidence.
- Issue #3357 and epic #564.
