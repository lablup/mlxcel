# Technical Report: PR #3434 - Replace the reduce_window cumsum in the Mamba2 SSD scan

**Date**: 2026-11-26
**Status**: Merged (`db3a2314`, closes #3343, part of epic #564). Validated on IREE-Metal (Apple M1 Ultra), IREE-CUDA (GB10) and IREE-ROCm (gfx1151) at head `f3c771e3`, plus a docs-only follow-up
**Languages**: Rust, Python, StableHLO/MLIR
**Risk Level**: Medium (changes the prefill graph of every recurrent family on every backend)

## Executive Summary

#3343 asked for the Mamba2 SSM path to be validated on IREE-Metal. The first run showed that the production chunked SSD prefill was broken on Metal: `y` came back NaN and the final state `h` was off by 0.74 against a reference maximum of 0.10, while `local-task` passed on the same inputs. The cause is an IREE-Metal miscompile of a prefix-sum `stablehlo.reduce_window`. The PR replaces both prefix sums in the chunked scan with a log-depth f32 chain of `slice`, `pad` and `add`, on every device. Every f32 gate on Metal is now exact, the f16 path has one documented near-tie, and CUDA and ROCm re-validation passed with the same results as before. The price is about 22 to 26% of a single SSM layer's prefill on CUDA and about 3% of a whole-model prefill on ROCm; decode is unaffected.

## 1. Problem Statement

### 1.1 Background

Epic #564 brings SSM and hybrid architectures to the OpenXLA/IREE backend. The Mamba2 path was validated on ROCm (#3339, #3340) and CUDA (#3342). Metal is a separate lowering target (`metal-spirv`), cannot lower bf16, and is the device where f16 is the realistic reduced precision.

### 1.2 What failed

With the single-layer probe at the real 130M mixer dimensions (`examples/xla_ssm_probe.rs` against `spike/openxla/ssm_oracle.py`):

| case | `local-task` f32 | `metal` f32 | `metal` f16 |
|---|---|---|---|
| decode B=1 | pass | pass | f16 rounding only |
| padded prefill 224/256 | pass (`y` 3.3e-6) | `y` NaN, `h` 0.742 | `y`, `h` NaN |
| full prefill 256/256 | pass | `h` 0.811 | `y` 3.311, `h` 8.7e28 |
| prefill shorter than `K-1` | pass | `h` 1.1e-2 | `h` 1.9e-2 |

The `associative` and `sequential` scan forms passed on Metal with the same inputs, which confined the defect to the chunked SSD lowering.

### 1.3 Root cause

The first hypothesis was the `-inf` mask in `exp_segsum` (Metal codegen assuming no infinities). It was wrong: replacing `-inf` with `-1e30`, or taking `exp` before the mask, left the Metal error identical (`h` 7.422e-1 to four digits), and the fixed graph still carries the `-inf` select and passes.

Bisecting intermediates with `iree-run-module` on `local-task` and `metal` showed the input to the first `reduce_window` matching to 2.5e-7 and its output off by 1.4. IREE rewrites a left-padded prefix-sum `reduce_window` into `iree_linalg_ext.scan` (visible with `--compile-to=input`), and IREE-Metal returns unrelated values for that op on any tensor of rank 2 or more. A standalone module with no mlxcel code reproduces it: rank 1 is correct at widths 8 and 128, while `[3,3]`, `[128,4]`, `[4,128]`, `[2,128,4]`, `[2,4,128]` and `[4,3,3]` are wrong on every axis (max-abs 1.5 to 28). Which stage inside IREE-Metal breaks was not determined; the emitted SPIR-V for `[3,3]` looks correct.

## 2. Change Summary

| Area | Change |
|---|---|
| `emitter/ssm_scan.rs` | New `shift_along` and `prefix_add`: an inclusive f32 prefix sum built from `ceil(log2(len))` levels of shift (slice + pad) and add. Used for the per-chunk cumulative decay `acum` and for the masked segment sum inside `exp_segsum` (intra-chunk and chunk-level). |
| `emitter/builder.rs` | `Builder::reduce_window_prefix_add` removed (no other caller). |
| `emitter/ssm.rs` | Doc references updated. |
| `emitter/ssm_tests.rs` | `ssm_prefill_never_emits_reduce_window`, `prefix_add_is_a_log_depth_f32_shift_chain`, and `reduce_window` added to the `assert_lowerable` ban list. |
| `assets/nemotron_h/*`, `assets/falcon_h1/*` | Prefill goldens regenerated deliberately (the hybrids share the scan). Only the expected replacement changed: per graph 6 `reduce_window` removed, 32 slice/pad levels added. Mamba1 goldens byte-identical. |
| `spike/openxla/oracle_continuation.py` | Opt-in `--top2`: records the oracle's top-1 minus top-2 logit gap per step. Default output unchanged. |
| `spike/openxla/near_tie_check.py`, `test_near_tie_check.py` | Judges a stream by its first divergence: 0 exact, 3 near-tie, 1 mismatch, 2 usage error (empty stream, malformed oracle, a text divergence inside a word, a non-local tokenizer path). 12 unit tests, no model needed. |
| `examples/xla_oracle_check.rs` | Prints the gap at the first divergence; exit status stays strict. |
| `spike/openxla/FINDINGS_ssm.md`, READMEs | IREE-Metal section, CUDA/ROCm re-validation section, near-tie tooling docs. |

15 files, +2771/-1852, almost all of it the four regenerated goldens.

## 3. Technical Decisions

### 3.1 A shifted-add chain instead of `reduce_window`

`prefix_add` is a Hillis-Steele inclusive scan: at step `s = 1, 2, 4, ...` the running sums are added to a copy shifted by `s` along the scan axis, with zeros filling the vacated positions. It uses only `slice`, `pad` and `add`, ops that lower correctly on every IREE target, and it keeps the f32 accumulation the recurrence requires (it asserts an f32 input). At the production chunk size 128 that is 7 levels for `acum`, 7 for the intra-chunk segment sum and `ceil(log2(nc+1))` for the chunk-level one (6 at capacity 4096). Length 1 emits no levels.

The `exp_segsum` formulation is unchanged: it still builds HF's `segment_sum` as a masked prefix sum rather than a difference of prefix sums, so near-diagonal entries carry no cancellation error.

### 3.2 Device-agnostic rather than gated to Metal

A Metal-only gate would have kept the other backends byte-identical and needed no re-validation. The PR applies the new form everywhere instead: one code path for every device, the previously validated numerics differ only in summation order, and the cost was measured rather than assumed. A form that is bitwise-identical to the old fold would have needed O(Q^3) pooling or a 128-step unroll, neither acceptable. The user chose the device-agnostic form and had CUDA and ROCm re-validated before merge. If CUDA prefill throughput becomes a target, gating the shifted-add form to `metal` and restoring `reduce_window` elsewhere is the known alternative.

### 3.3 The f16 near-tie rule as tooling, not as a looser gate

The issue's f16 criterion is "every divergence from the oracle is at a near-tie (top-2 logit gap below 0.01)". No existing tool reported logit gaps. Rather than relax `xla_oracle_check` or `validate_arch.sh`, the PR keeps every existing exit status strict and adds a separate judge. Only the first divergence counts, because every later token is conditioned on a different prefix. Text input cannot show token boundaries, so a divergence inside a word is reported as ambiguous and the tool asks for token ids.

## 4. Results

### 4.1 Metal (Apple M1 Ultra, IREE 3.12.0rc20260721)

| gate | f32 | f16 |
|---|---|---|
| probe, real dims, 5 cases incl. 3584/4096 | all within 5e-5 (worst `y` 1.5e-6, `h` 2.0e-6) | no NaN, `y` 7.7e-4 to 1.6e-3, within 1% of `local-task` f16 |
| `ssm_gate.sh` tiny mixer | 6/11 before, 11/11 after | f32 tolerance does not apply |
| `validate_arch.sh --batch 4 --requests 8 --maxcap 24` | exit 0 | exit 0 with `--skip-structural` |
| CLI 40 tokens, 5 prompts | 5/5 token-exact | 4/5 exact, one near-tie (token 14, gap 0.004593) |
| server, 4 concurrent `/v1/completions` | 4/4 equal CLI | 3/4 equal CLI, 4/4 exact against the oracle |

The emitted f16 graph keeps all scan contractions and all prefix-sum adds in f32; only `in_proj` and `out_proj` see f16 operands.

### 4.2 CUDA and ROCm re-validation

Both backends passed every Mamba2, Nemotron-H and Falcon-H1 gate with results equal to the earlier records (`ssm_gate.sh` 11/11, `validate_arch.sh` exit 0, CLI token-exact, server equal to CLI). Probe `y` errors on CUDA are identical to the #3342 table; `h` moves in the last bits.

| backend | prefill at capacity 4096 | before | after |
|---|---|---:|---:|
| `cuda` | single layer, warm median | 0.073 s (merge-base) / 0.076 s (main) | 0.089 s / 0.096 s (+22 to 26%) |
| `hip` | single layer | 0.089 to 0.092 s | 0.094 to 0.096 s (+4%) |
| `hip` | whole model, 3584 tokens | 3.51 s | 3.63 s (+3.2%) |

Decode logits are bitwise identical between the arms.

## 5. Limits and Open Items

- The IREE-Metal miscompile itself is not reported upstream, and the failing stage inside IREE was not identified. A standalone `[3,3]` reproducer exists and would make a compact upstream report. Any other emitter path that uses a prefix-sum `reduce_window` on rank 2 or more is exposed to the same bug on Metal; the SSM scan was the only caller at merge time.
- The CUDA prefill cost (+22 to 26% per layer) is accepted, not optimized.
- The workspace gate on the Mac host has two failing root-crate Metal byte-identity tests (`deepseek_v2::verify_tests::without_the_scope_a_block_differs_from_the_chain_on_metal`, `inkling2::speculative::tests::the_verify_block_matches_the_chain_on_metal`). They fail identically on `main` and the failing test binary does not link `mlxcel-xla`, so they are independent of this PR; they are not yet tracked in an issue.
- #3429 (IREE v3.14.0 bump) is sequenced after this PR so the Metal results here serve as its old-pin baseline. That re-qualification should re-check whether v3.14.0 still miscompiles the rank-2 scan.

## 6. Learning Points

- Check the cheapest discriminating experiment before building on a hypothesis. The `-inf` theory was plausible and fit the NaN, but a one-line substitution (`-1e30`) left the error unchanged to four digits and ended it.
- Comparing intermediates of the same StableHLO across two IREE targets with `iree-run-module` localizes a backend miscompile quickly: the first op whose input agrees and whose output does not is the culprit.
- A probe that passes in three of its scan forms and fails in one points at the lowering of a specific op, not at the math.
- When a backend-specific bug is fixed device-agnostically, the cost lands on every backend; measure it there before merging, as was done here on CUDA and ROCm.

## Related Commits

- `995f2bb1` fix(xla): replace the reduce_window cumsum in the Mamba2 SSD scan
- `babf2d12` test(xla): report the oracle top-2 logit gap at a first divergence
- `20c05816` docs(xla): record the Mamba2 IREE-Metal validation
- `44ac2d17` docs(xla): name the hybrids that share the SSD prefix sum
- `417c5e45` fix(xla): harden near-tie text matching and correct Metal f16 findings row
- `f3c771e3` fix(xla): harden near_tie_check inputs and document the near-tie tooling
- `7a736a82` docs(xla): record CUDA and ROCm re-validation of the SSD prefix sum
- `d06e1dd5` test(xla): add the main-based CUDA prefill timing for the SSD scan
- Squash merge: `db3a2314`

## Verification

- `make verify` on the Mac host: every check passes except the two pre-existing root-crate tests above (17045 passed, 2 failed; both also fail on `main`).
- Remote CI at `f3c771e3`: success, including `OpenXLA feature compile`. Later commits touched only `FINDINGS_ssm.md`.
- `cargo test --profile test-fast -p mlxcel-xla --lib` for `emitter::ssm`, `emitter::recurrent`, `validation::tests`; `cargo clippy -p mlxcel-xla --lib --tests -- -D warnings`; `cargo clippy --features xla-iree --example xla_oracle_check -- -D warnings`; `python3 -m unittest spike/openxla/test_near_tie_check.py`.
- Device evidence: PR #3434 comments for ROCm (gfx1151) and CUDA (GB10), and `spike/openxla/FINDINGS_ssm.md`.
