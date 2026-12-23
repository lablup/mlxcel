# Technical Report: PR #3607 - A gated delta-rule primitive for the OpenXLA backend, gated against HF fp32

**Date**: 2026-12-01
**Status**: PR open (closes #3352, epic #564). Validated on IREE `local-task` (llvm-cpu on a GB10 host) and `hip` (gfx1151). Not reachable from any model graph: wiring is #3353 and #3354.
**Languages**: Rust, Python, Bash
**Risk Level**: Low

## Executive Summary

Qwen3-Next / Qwen3.5 (GatedDeltaNet) and Kimi-Linear (KDA) carry a matrix-valued delta-rule state instead of the selective scan that `emitter/ssm.rs` implements, and the OpenXLA emitter had no way to express that recurrence. This PR adds the primitive as `emitter/delta.rs` and `emitter/delta_chunk.rs`: one decode step following HF `torch_recurrent_gated_delta_rule`, and a chunk-64 prefill following HF `torch_chunk_gated_delta_rule`, both in f32, with a scalar and a per-channel gate mode.

The prefill's `(I + T)[Wv | R]` triangular system is solved by a fixed 64-step forward substitution that is vectorized across chunks and heads, so the substitution cost does not grow with the prompt. The prompt length only adds a 22-op inter-chunk scan step per chunk: 597 StableHLO ops and 115 dispatches at capacity 256, 1917 and 475 at 4096 (scalar gate). All 11 gate cases pass on both devices against fp32 references at a `5e-5` tolerance, worst max-abs `9.54e-7` (hip, per-channel full prefill).

The one measurement that changes a plan is the per-channel transient at 4096: 107.2 MiB against 15.3 MiB for scalar, all of it the `[chunks, Hv, 64, 64, Dk]` ratio tensor. The PR records that the per-channel chunk form should be revisited before it is wired at a production `Dk`.

## 1. Problem Statement

### 1.1 Background

Epic #564 brings SSM, hybrid and recurrent families to the OpenXLA/IREE backend. #3360 and its follow-ups proved the Mamba2 mixer and the chunked SSD scan, which covers the state-space families. The delta-rule families are a different recurrence:

```
S_t = exp(g_t) * S_{t-1}          # decay, scalar per head or per key channel
kv  = k_t^T S_t                   # read through the key
d   = (v_t - kv) * beta_t         # correction by the value
S_t = S_t + k_t outer d           # rank-one update
o_t = q_t^T S_t                   # read through the query
```

`S` is `[Hv, Dk, Dv]` per head, not a per-feature vector, so the Mamba2 scan is not reusable at any level: the "delta" is a rank-one correction to a matrix, and the chunked form needs a triangular solve.

### 1.2 Existing gaps

- **No matrix-valued recurrent primitive.** `emitter/ssm.rs` exposes `selective_scan_step` / `selective_scan_prefill` over `[T, H, P, N]`; the delta rule needs contractions along `Dk` and `Dv` that the scan does not have.
- **No triangular solve.** The builder has no `while` op. A chunked delta rule needs `(I + T) X = B` for a unit lower triangular `T`, and an unrolled solve is the only form the builder can express.
- **The issue's own open risk.** #3352 flagged "graph size of the unrolled 64-step substitution per layer; measure at 4096" as the thing that could make the form unusable, and required the measurement before the primitive was committed to.
- **A numeric reference problem.** Per-channel KDA has no chunked reference in Transformers, so the gate cannot lean on HF alone for that mode.

### 1.3 Risk of not addressing it

| Risk | Impact | Likelihood |
|------|--------|------------|
| Delta-rule families (Qwen3-Next, Qwen3.5, Kimi-Linear) cannot run on the OpenXLA backend | High | Certain |
| The model wiring in #3353 / #3354 invents its own recurrence and diverges from HF | High | High without a gated primitive |
| The 64-step unroll is discovered to be too large only after it is inside a full model graph | High | Medium |
| Per-channel memory blows up at a production `Dk` after integration | Medium | Medium (now measured, see section 5) |

## 2. Change Summary

| File | Change |
|---|---|
| `src/lib/mlxcel-xla/src/emitter/delta.rs` (new) | `DeltaGate {Scalar, PerChannel}`, `DeltaConfig` with `validate`, `DELTA_DEFAULT_CHUNK = 64`, `delta_step`, `delta_prefill` |
| `src/lib/mlxcel-xla/src/emitter/delta_chunk.rs` (new) | chunk-layout helpers (`into_chunks`, `into_chunks_gate`, `mask_rows`, `pad_rows`, `slice_last`, `squeeze_chunk`), `scalar_ratio`, `per_channel_ratio`, `solve_chunk_system` |
| `src/lib/mlxcel-xla/src/emitter/delta_tests.rs` (new) | 6 emit-level tests: config validation, gate and state shapes, optional L2 norm, op growth, partial final chunk, refusal to emit |
| `src/lib/mlxcel-xla/src/emitter/model.rs` | `emit_delta_probe`, `emit_delta_probe_with`, `delta_probe_arg` |
| `src/lib/mlxcel-xla/src/emitter/mod.rs` | module wiring, re-exports, the ignored `dump_delta_probe_for_execution_check` |
| `src/lib/mlxcel-xla/src/delta_probe.rs` (new) | `DeltaProbeSpec`, `DeltaProbeInputs` / `Outputs`, `run_delta_probe` over the auxiliary IREE ABI, 2 tests |
| `src/lib/mlxcel-xla/src/lib.rs`, `cache_dir.rs` | public probe exports; `XlaCache::DeltaProbe` (`delta-probe`) |
| `examples/xla_ssm_probe.rs` | `--kernel delta` (`spec_from_delta_meta`, `run_delta`) next to the SSM path |
| `spike/openxla/delta_oracle.py` (new) | fp32 reference: HF recurrent and chunked for scalar, a naive recurrence for per-channel; emit inputs, check results |
| `spike/openxla/delta_gate.sh` (new) | the 11 acceptance cases over every requested device |
| `spike/openxla/delta_lowering_measure.py` (new) | ops, dispatches, compile time and RSS, transient, and error per gate and capacity |
| `spike/openxla/FINDINGS_ssm.md` | addendum: design, lowering tables, acceptance tables, notes for #3353/#3354 |
| `scripts/ci/check_env_var_docs.py` | allowlists `MLXCEL_DELTA_GATE`, `MLXCEL_DELTA_MODE`, `MLXCEL_DELTA_T` as test-only dump variables |

14 files, +2056 / -14, in two commits (`bded75b58` the primitive and probe, `63d2d35cd` the CI allowlist).

### 2.1 The math the emitter reproduces

**Decode.** `delta_step` maps every input to f32, applies HF's optional per-head L2 norm (`eps = 1e-6`) and `q *= 1/sqrt(Dk)`, then runs the recurrence above with one `dot_general_keep_f32` per contraction. `o` is read from the state *after* the update, matching HF's recurrent path. The scalar gate broadcasts `[B,Hv]` over both `Dk` and `Dv`; the per-channel gate broadcasts `[B,Hv,Dk]` over `Dv` only. That broadcast difference is the entire code difference between the modes in the step.

**Prefill.** `delta_prefill` builds three things before any state is scanned:

1. Pad `T` to whole chunks, reshape to `[chunks, Hv, 64, *]`, and take the inclusive cumsum of the log gate along the chunk axis with `prefix_add`. The decay is `gamma = exp(L)`.
2. The intra-chunk `(I + T)` matrix, masked to the strict lower triangle and multiplied by `beta` (row) as the solve starts. The same `exp(L_r - L_j)` ratio matrix also forms `Pmat`, the `q k^T` product the output needs.
3. The right-hand sides `[beta*V | beta*gamma*K]` concatenated on the feature axis.

`solve_chunk_system` then runs 64 steps. Step `r` slices the finished row `r`, broadcasts it over all rows, multiplies by column `r` of the strict-lower weight matrix, and subtracts. Because the update is applied to every row at once, the whole substitution is a fixed 64-step unroll with each step vectorized over `chunks` and `Hv`. The final `[Wv | R]` split is two slices.

The inter-chunk pair `(kd, gamma_last)` and the output operators `(Pmat, qeff)` are then scanned chunk by chunk: 4 `dot_general_keep_f32` calls per chunk (correction `R S`, `qeff S`, `Pmat v_new`, `kd^T v_new`), a `concatenate` of the per-chunk outputs, a final `transpose` to `[T,Hv,Dv]`, and a slice when the padded length exceeds `real_len`. Each of those is one `stablehlo` op in the graph, which is where the 22 ops and 6 dispatches per additional chunk come from.

**State layout.** The carried state is `[Hv, Dk, Dv]`, key-major, the order the design record fixes, and both model-side tensors are f32: `delta_s [L, Hv, Dk, Dv]` then `delta_conv [L, K-1, conv_dim]`. Every contraction inside the primitive goes through `dot_general_keep_f32`, so an f16 graph still runs the recurrence in f32, the same rule #3360 applied to the scan.

**Padding.** `real_len` is a scalar graph input (a deviation from the signature sketched in #3352, which had no such argument). All five activations are zeroed for `t >= real_len` with `select(iota < real_len, x, 0)`, and the gate is explicitly `g = 0` and `beta = 0`, so a padded row has decay 1, no update, and no way for an arbitrary padding value to leak a NaN into the recurrence.

## 3. Technical Decisions

### 3.1 Chunk-64 forward substitution instead of a per-row unroll

**Context.** The issue requires the chunked form and warns that the 64-step unroll may be too large once a layer is wired in.

**Alternatives considered:**

| Option | Pros | Cons |
|---|---|---|
| Per-row chunked scan (one step per prompt row) | Smallest per-step graph | `T` steps at capacity; 4096 rows is 4096 unrolled steps, the form #3360 already rejected at 783 dispatches for 256 |
| Exact inverse of `(I + T)` per chunk | One matmul per chunk | Needs an inverse op or a log-depth elimination; no such op lowers on every backend, and f32 error would be worse |
| **Chosen: fixed 64-step forward substitution, vectorized over chunks and heads** | Op count flat in `T` except the inter-chunk scan; each step is one slice, two broadcasts, multiply, subtract | 64 sequential steps per graph, about 509 ops fixed |

**Rationale.** The substitution is `O(chunk)` by construction rather than `O(T)`, and the measured growth is exactly the inter-chunk scan: 597 ops at 4 chunks and 1917 at 64 chunks, a difference of 1320 = 22 x 60, and the same 6 dispatches per chunk (475 - 115 = 360 = 6 x 60). The emit test `delta_prefill_graph_grows_by_the_inter_chunk_scan_only` asserts the 4-dot-per-chunk slope directly, so a future refactor that reintroduces a per-row unroll fails a unit test rather than a benchmark.

**Trade-offs.** ROCm compiles the 4096 graph in 6.61 s because it is a long straight-line sequence of small dispatches; llvm-cpu needs 24.62 s. The 64-step solve is real work even for a one-row prompt, and padding a short prompt to a whole 64-row chunk is not free. Both are the price of a capacity-independent cost.

### 3.2 Two gate modes, and the ratio tensor as the per-channel lever

Scalar and per-channel differ in the gate shape (`[T,Hv]` versus `[T,Hv,Dk]`) and in the intra-chunk contraction:

- **Scalar** forms `kk = K K^T` and `qk = Q K^T` with two rank-4 `dot_general`s (`[chunks,Hv,64,64]`), then multiplies both by the `[chunks,Hv,64,64]` ratio. This is 597 ops / 115 dispatches at 256.
- **Per-channel** cannot fold the key channels into a single contraction, because each channel has its own decay. It broadcasts `K` to `[chunks,Hv,64,64,Dk]`, builds the ratio at the same rank, multiplies, and reduces over `Dk` with `reduce_add`. That is +4 ops and +1 dispatch at 256 (601 / 116), but the rank-5 tensors are the memory lever: 107.2 MiB transient at 4096 against 15.3 MiB for scalar.

The PR does not optimize this away. It records the cost and states the conclusion for the model work: the per-channel chunk form should be revisited before it is wired at a production `Dk`. That is a deliberate deferral, not an oversight, and it is the reason the finding is in `FINDINGS_ssm.md` under "Notes for #3353/#3354" as well as in the lowering table.

### 3.3 f32 everywhere in the primitive

Both forms cast every activation and the state to f32 on entry and use `dot_general_keep_f32`, so the graph precision cannot demote the recurrence. The probe is emitted with `Precision::F32` unconditionally, and `delta_probe.rs` says why: the HF fp32 gate is the contract this unit promises. An f16 path is explicitly left to #3353, which would first have to decide what happens to the per-channel ratio and to state precision. This mirrors #3360's decision and keeps the delta goldens meaningful.

### 3.4 A probe rather than a model path

The deliverable is a one-layer graph with no weights, `main(unit, q, k, v, g, beta, [real_len,] s) -> (o, s)`, plus a runner. That keeps the numeric gate sharp: nothing but the primitive sits between the inputs and the outputs, so a max-abs failure points at the recurrence and not at a projection or a norm. The auxiliary IREE ABI requires at least one resident weight, so the probe carries an unused `[1]` slot named `delta.unit`; the primitive itself is weightless.

Two details in the runner are worth recording:

- The prefill form inserts the scalar `real_len` between `beta` and the state, so the argument order is not the same as the decode form. `run_delta_probe` builds the argument list with that insertion, and the example's `run_delta` rejects a `meta.json` whose `real_len` exceeds `rows`.
- The graph dump is gated behind an ignored test and three environment variables (`MLXCEL_DUMP_OUT`, `MLXCEL_DELTA_GATE`, `MLXCEL_DELTA_MODE`, `MLXCEL_DELTA_T`), matching the SSM probe's dump. The second commit allowlists those names in `scripts/ci/check_env_var_docs.py`, so the environment-variable documentation check does not flag test-only variables that are not documented for users.

### 3.5 Prefix sums instead of a difference of cumsums

The chunk decay ratio is `exp(L_r - L_j)` with `L` the inclusive log-gate cumsum, which is the same difference-of-prefix-sums form #3360 called out as a cancellation risk. Here the ratio is masked below the diagonal and exponentiated, and the Mamba2 `exp_segsum` precedent applies: the mask removes the above-diagonal region where the difference can be positive before the exponent. The addendum states the same choice ("the inclusive log-gate cumsum is `prefix_add`, the same shifted-add form the Mamba2 scan uses, no `reduce_window`"), which keeps the graph free of `reduce_window` and preserves the lowerability set that the emit test enforces (no `scatter`, no `stablehlo.while`, no `custom_call`, no `reduce_window`).

### 3.6 Validation before `config.json` can supply the dims

`DeltaConfig::validate` rejects zero dims, a `n_v_heads` that is not a positive multiple of `n_k_heads`, `chunk == 0`, `chunk > 256`, `conv_kernel < 2`, and a state shape that overflows `usize` (checked with `checked_mul`, so a wrapped product cannot satisfy the head-repeat condition). The probe spec additionally rejects zero rows and rows that do not fit i32, and the emitter panics rather than emitting an invalid graph. Since #3353 and #3354 will take these numbers from a checkpoint's `config.json`, the checks are placed before first use, not after.

## 4. Verification

### 4.1 Unit and emit tests

Six tests in `emitter/delta_tests.rs` cover config validation (including the overflow path), both gate shapes and both state ranks, the optional L2 norm (asserted by the presence or absence of `stablehlo.rsqrt`), the 4-dot-per-chunk growth, a 130-row prefill padding to 3 chunks, and refusal to emit for a zero-row or invalid config. Two more in `delta_probe.rs` cover the four spec combinations and three rejection cases. The PR body reports `cargo test --profile test-fast -p mlxcel-xla --lib` at 602 passed with the dense goldens unchanged, `cargo clippy -p mlxcel-xla --lib --tests -- -D warnings` clean, and `cargo fmt --all -- --check` clean.

### 4.2 Numeric gate

`spike/openxla/delta_gate.sh` runs 11 cases on each device. Scalar prefill is checked against both HF `torch_chunk_gated_delta_rule` and HF `torch_recurrent_gated_delta_rule` (the two agree, and the table shows the worse of the pair); scalar decode against the recurrent form; per-channel against the naive fp32 recurrence in `delta_oracle.py`, because Transformers has no per-channel chunk reference. Tolerance `5e-5`. Max-abs errors, quoted from the `FINDINGS_ssm.md` addendum:

| case | gate | o local-task | S local-task | o hip | S hip |
|------|------|-------------:|-------------:|------:|------:|
| decode, B=1 | scalar | 1.49e-8 | 1.19e-7 | 1.49e-8 | 2.38e-7 |
| decode, B=3 | scalar | 2.98e-8 | 1.79e-7 | 2.98e-8 | 1.19e-7 |
| decode, B=1 | per_channel | 1.12e-8 | 1.19e-7 | 1.49e-8 | 1.19e-7 |
| decode, B=3 | per_channel | 5.96e-8 | 1.19e-7 | 5.96e-8 | 1.19e-7 |
| prefill, real_len 100 < 256 | scalar | 5.36e-7 | 5.36e-7 | 5.36e-7 | 5.36e-7 |
| prefill, real_len = 256 | scalar | 5.66e-7 | 8.05e-7 | 6.26e-7 | 8.05e-7 |
| prefill, capacity 250, real_len 197 (not a 64 multiple) | scalar | 5.36e-7 | 2.38e-7 | 4.77e-7 | 3.58e-7 |
| prefill, real_len 150, seed 11 (carried input state) | scalar | 5.07e-7 | 3.58e-7 | 5.66e-7 | 4.77e-7 |
| prefill, real_len 100 < 256 | per_channel | 2.38e-7 | 4.17e-7 | 2.38e-7 | 5.36e-7 |
| prefill, real_len = 256 | per_channel | 2.38e-7 | 8.34e-7 | 2.68e-7 | 9.54e-7 |
| prefill, capacity 250, real_len 197 (not a 64 multiple) | per_channel | 2.38e-7 | 4.02e-7 | 3.58e-7 | 5.07e-7 |

Both gates report `DELTA GATE: PASS`, 11/11 per device, worst max-abs `9.54e-7` (hip, per-channel full prefill) against the `5e-5` bar. Decode errors are two orders below prefill, which is what the shapes predict: a decode step is one recurrence, a prefill accumulates 64-row chunks through the solve.

The carried-state case (`seed 11`, `real_len 150`) is the one that would catch a chunk-level decay or state-carry error that a zero-`s0` case cannot see, the gap review found on #3360. The `capacity 250, real_len 197` case exercises a padded final chunk that is not a multiple of 64, and the 100-versus-256 pair separates "padded rows are inert" from "the full chunk is live".

### 4.3 Lowering

Tiny probe dims (`Hk 2`, `Hv 4`, `Dk 8`, `Dv 8`), `real_len = capacity - capacity/8`. Compile columns are the emitted graph compiled directly by `iree-compile`, `seconds / peak compiler RSS MiB`, uncached. Transient is the device scratch IREE plans for one call. Error is the max-abs against the fp32 reference, worst over `o` and the final `S`:

| gate | capacity | ops | dispatches | llvm-cpu compile | rocm compile | transient MiB | err local-task | err hip |
|------|---------:|----:|-----------:|-----------------:|-------------:|--------------:|---------------:|--------:|
| scalar | 256 | 597 | 115 | 4.41 / 176.5 | 1.20 / 203.8 | 1.0 | 5.66e-7 | 6.26e-7 |
| scalar | 4096 | 1917 | 475 | 24.62 / 251.3 | 6.61 / 268.8 | 15.3 | 2.32e-6 | 2.62e-6 |
| per_channel | 256 | 601 | 116 | 4.80 / 184.5 | 1.20 / 204.0 | 6.7 | 3.58e-7 | 4.77e-7 |
| per_channel | 4096 | 1921 | 476 | 22.01 / 256.0 | 6.40 / 268.0 | 107.2 | 5.96e-7 | 5.96e-7 |

The addendum's reading, which the arithmetic supports: the 64-step substitution is the fixed part (about 509 of the 597 ops at 256), and capacity adds 22 ops per chunk, 4 of them `dot_general`s plus slicing. The graph is therefore bounded, and the growth that does happen is the `T/64` sequential inter-chunk scan. This is the opposite profile from the Mamba2 chunked SSD, which is 157 ops flat in `T` because its carry is one matrix contraction rather than a per-chunk loop.

The error columns also move the right way: 256 to 4096 grows from 5.66e-7 to 2.32e-6 (scalar), still an order of magnitude under the bar, while the per-channel error stays flat because its intra-chunk work is already fully per-channel at both capacities.

## 5. Limits

- **Not integrated, by design.** No model graph calls `delta_step` or `delta_prefill`; `config.json` parsing, weight specs and the layer around the conv are #3353 and #3354. Every number here is a probe number.
- **Probe dims are tiny.** `Hv 4`, `Dk 8`, `Dv 8`. Absolute compile times, dispatch counts and transients do not predict a real layer, and the production-`Dk` conclusion (the ratio tensor multiplying by 16) is an extrapolation from the shape, not a measurement. `delta_oracle.py` carries a second preset (`kda`: `Hk 4`, `Hv 4`, `Dk 16`, `Dv 16`) that the reported gate does not use.
- **The 107.2 MiB transient is planned device scratch, not tensor payload.** The `[64,4,64,64,8]` ratio tensor is 32 MiB of f32 by its shape, so IREE plans about 3.3x the tensor size in transient at that capacity. A production gate must be measured, not scaled.
- **Per-channel has no HF chunked reference.** Transformers has no per-channel chunk implementation, so both forms of that mode are checked against `delta_oracle.py`'s own naive recurrence. A shared bug between the emitter's chunk form and that oracle would not be caught by this gate; the scalar mode's agreement with two independent HF paths is what anchors the shared chunk machinery.
- **Only f32 was exercised.** There is no f16 path, and the PR states that an f16 path first has to decide the per-channel ratio and state precision. The `Precision::F32` probe is not evidence about a narrow graph.
- **Two devices.** IREE `local-task` (llvm-cpu, on a GB10 host) and `hip` (gfx1151, Strix Halo, 31 GiB unified memory). CUDA was not measured. The addendum does not restate the toolchain version; the file-level Setup section names `iree-rocm-3.12.0rc20260721` for the work it records, and the delta addendum does not override it.
- **Run time is not reported.** `delta_lowering_measure.py` records `run_seconds_<device>` per row, and the example prints compile and run seconds, but neither the PR body nor the addendum reports latency. No throughput claim should be read into this report.
- **One-shot measurements.** Each lowering row is a single compile and a single run; there is no repeat, warmup or variance estimate. Peak RSS and compile seconds are single samples.
- **The `real_len` argument deviates from the issue's signature.** #3352 sketched `delta_prefill` without a `real_len` input; the implementation adds the scalar so padded rows can be masked in-graph. The design consequence is that the caller must pass the live length, which #3353 has to do.

## 6. Learning Points

- **A triangular solve can be a fixed unroll if it is vectorized across rows.** The usual reason to avoid an unrolled solve is that it is `O(C)` steps of `O(C)` work each. Broadcasting the finished row and its column over all rows turns each step into one multiply-subtract on the whole `[chunks, Hv, C, Dv+Dk]` tensor, so the step count is fixed at `C` and the width comes from the batch. The graph then grows with the number of *chunks* only, at 22 ops per chunk.
- **The per-chunk carry is where a chunked recurrence actually costs.** Both this primitive and the Mamba2 SSD hide the intra-chunk work in parallel matrix products; they differ in the carry, one contraction for Mamba2 (because its state is linear in a scalar decay) versus a 4-dot sequential loop here (because the delta rule's state update depends on the corrected values). That difference is the whole op-count profile.
- **Gate modes cost memory before they cost compute.** Per-channel adds 4 ops and 1 dispatch but 7x the transient at 4096, because the ratio has to be materialized at rank 5 to keep the channel axes separate. When a mode's extra work is a broadcast-and-reduce rather than a contraction, look at the transient first.
- **A probe with no weights makes the numeric gate interpretable.** With nothing but the recurrence between inputs and outputs, a max-abs failure is a recurrence failure. The cost is one unused `[1]` weight slot to satisfy the auxiliary ABI, which is cheaper than debugging a layer.
- **Padding belongs at the input, expressed as a decay of 1 and an update of 0.** Zeroing the activations as well means arbitrary padding cannot produce a NaN even though `exp` of a large positive gate could. The oracle writes the same mask, so the gate checks the masking and not just the arithmetic.

## 7. Related Work

- #3360 / `TECHNICAL_REPORTS/0.9/3360-xla-ssm-scan-primitive-20261124.en.md`: the Mamba2 mixer, the chunked SSD and the probe/oracle pattern this PR follows. The `exp_segsum` cancellation lesson and the "carried state across more than two chunks" gate gap are both applied here.
- #3352: the issue. Acceptance criteria are checked off in the issue body with the numbers from this PR.
- #3353, #3354: the model wiring that consumes `DeltaConfig`, `delta_step` and `delta_prefill`, plus the state-order and `validate` notes recorded in the addendum.
- `spike/openxla/SSM_HYBRID_DESIGN.md`: the epic-level design record; `FINDINGS_ssm.md` now carries the delta-rule measurements next to the scan's.

## 8. Follow-up

- Measure the per-channel form at a production `Dk` before wiring it, and decide whether the chunk form needs a different ratio layout (the 107.2 MiB transient at `Dk 8` is the reason).
- Decide the f16 story in #3353: the per-channel ratio and the state precision are the two open questions.
- Rerun the gate at the `kda` preset to widen the dimension coverage beyond `Dk 8`.
- Record the toolchain version in the delta addendum's own Setup when the table is next regenerated, so the numbers are self-describing.
