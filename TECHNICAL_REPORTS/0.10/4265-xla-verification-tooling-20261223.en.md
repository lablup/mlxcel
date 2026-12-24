# PR #4265 - OpenXLA verification tooling: what the oracle gate may conclude from a divergence

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4248, part of epic #4242)
**Languages**: Rust (`mlxcel-xla`, the oracle and trajectory examples, tokenizer), Python (HF oracle, near-tie judge), shell (`validate_arch.sh`, `setup-oracle.sh`), C (IREE shim), CI
**Risk Level**: Medium (the pass/fail rule of the OpenXLA oracle gate changes, and IREE tool startup and the KV readback change)

## Executive Summary

The OpenXLA gates could report a self-comparison as an oracle pass, and called every token mismatch a failure without showing its logit margin. This PR makes the gate name its oracle, judge each divergence from the logits of both sides, and treats Hugging Face (HF) as a reference that can itself be wrong. It also stops IREE tools from outliving a killed parent with the GPU lock and lets the test readback see KV-shared layers. No performance was measured.

## 1. Problem Statement

### 1.1 Background

`scripts/xla/validate_arch.sh` gate 1 compares the single-sequence OpenXLA greedy stream with a recorded reference. Issue #4248 collected the gaps found during #4202 and #4240 that made gate results weaker than they looked or left the GPU lock stuck.

### 1.2 Existing Issues

- Without the oracle venv, the script fell back to an XLA f32 continuation with one log line, so gate 1 compared XLA with XLA and could not catch a wrong graph.
- A mismatch was reported without the margin. The margins never reached the gate because the script did not pass `--top2`.
- The gate prompt was tokenized without the BOS that serving adds, so both sides of Gemma 4 repeated one word.
- `oracle_continuation.py` could not load Gemma 4 MLX checkpoints, and a failed HF load left the dequantized copy behind (20 GB for E2B).
- An orphaned `iree-compile` kept the inherited `gpu-lock` flock.
- The selected-KV readback refused a bundle with KV-shared layers.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| A wrong graph passes the gate (self-comparison, repeating reference, weak near-tie rule) | High | Medium |
| A correct graph is reported as defective because two logits swapped places | Medium (wasted investigation) | High at reduced precision |
| A killed gate leaves the GPU lock held | Medium (later runs block) | Medium |

## 2. The Near-Tie Rule

### 2.1 The rule

The rule lives in `src/lib/mlxcel-xla/src/divergence.rs` (`judge_divergence`), and `spike/openxla/near_tie_check.py` mirrors it.

- **Near-tie**: both sides have the same two best tokens, those are the two that were picked, and both top-1 minus top-2 margins are below `--near-tie-margin`. The default is 0.05 logits, about three f16 rounding steps at a logit of 16 to 32. The candidate-set rule comes from epic #566.
- **Final-logit cap**: Gemma 4 applies `cap * tanh(x / cap)` with cap 30 to its final logits, which shrinks margins. The cap is undone on both sides (`cap * atanh(x / cap)`) before the margins are compared. Logits so close to the cap that one rounding step spans the margin are not accepted as a tie.
- **Not judged**: a side recorded no usable logits for the step. This fails the gate.
- **Needs analysis**: everything else, including NaN. This fails the gate, and it is not a statement that either side is wrong. The candidate lists, the checkpoint's own modeling code and the MLX path have to be compared first.

Exit status of `xla_oracle_check`: 0 token-exact, 3 diverged at near-ties only (passes), 1 needs analysis or not judged, 4 the reference repeats itself (passes with a WEAK label, fails with `--require-hf-oracle`).

### 2.2 Why the first version of the rule was unsafe

An independent review found two problems before the merge. Commit `8f3fcf18f` fixes both.

1. **Only the OpenXLA margin was judged.** A step was a near-tie when both tokens were in OpenXLA's top two and OpenXLA's margin was below the threshold. The reference's candidates and margin were printed but did not affect the verdict. A defect that lifts a token from far behind to level with the correct one produces exactly that picture on the defective side, so it passed. The rule now needs the same top-2 set and a small margin on both sides.
2. **The single-sequence engine stopped being checked after the first near-tie.** The gate compares the single-sequence engine's stream with the reference. After the first mismatch, the later steps were judged by a replay through the logits-returning graphs (the server's engine), using that engine's own argmax. A defect in the single-sequence engine at any later step was not seen, and the run could end with the near-tie pass status. Now `follow_reference` restarts the single-sequence engine behind the reference's own token after every divergence, so every step is compared.

The general point: a tolerance rule must require evidence from both sides, and excusing one mismatch must not end the comparison.

### 2.3 Limits

These are listed in `spike/openxla/README.md`.

- The logits used for judging come from the server's engine, whose f16 values can differ in the last bits from the single-sequence engine that is compared. The single-sequence engine's own margin is not seen, so a step where HF and the server engine both tie can pass while the single-sequence engine is further off.
- A restart checks the next step by prefill, which shortens continuous decoding. The gate prints the longest unbroken decode run (39 for 40 steps without a divergence). The verdict does not depend on it.
- On platforms other than Linux, an IREE compiler still outlives a killed gate.
- On Linux the compiler can still outlive it when `iree-compile` comes from a Debian `dist-packages` layout, is set through `IREE_TOOL_PATH`, or is a wrapper such as `iree_dump_wrapper.sh`. The GPU lock is released in these cases. Tools that `native_qmv.rs` (hipcc) and `examples/xla_gemma3n_sscp_conv_oracle.rs` start with a plain `Command` can outlive it too, and they keep the lock until they exit.
- SIGHUP (a closed terminal) stops `oracle_continuation.py` without cleanup and leaves the dequantized f32 copy in the temporary directory.

## 3. Other Changes

| Area | Change |
|---|---|
| `validate_arch.sh` | The summary names the oracle (`hf`, `xla-f32 self-comparison`, or reused file). `--require-hf-oracle` (or `MLXCEL_REQUIRE_HF_ORACLE=1`) exits 2 before any build when HF is unavailable. The default prompt is a chat-template question when the checkpoint has a template. |
| Reused oracle | A file that records another model name or token count is refused. With `--require-hf-oracle`, so is one that does not record both. `ReferenceStream` refuses a `token_count` that differs from the stream length. |
| Prompt ids | One BOS rule on every side, the one serving uses. `near_tie_check.py` exits 2 when a trajectory dump recorded other prompt ids, because mlxcel and transformers can render one chat template differently. |
| `oracle_continuation.py` | Loads Gemma 4 MLX checkpoints (maps the text tensors, re-fuses the 26B-A4B experts), stops if HF did not receive a text weight, removes its temporary copy on failure, and always records the top five logits. |
| `setup-oracle.sh` | Creates or reports the locked uv environment. |
| IREE tools | Start through `tool_process::tool_command`. On Linux they die with their parent and inherit no descriptor such as the `gpu-lock` flock. The wheel's `iree-compile` is a Python script that runs the compiler as a child, which clears the parent-death signal, so the binary is started directly. |
| KV readback | A KV-shared layer returns its donor's cache row, and `read_slot_kv` reads any prefilled slot. |
| CI | Runs the two `spike/openxla` Python suites. The PR body states that the Rust verdict and `tool_process` tests run in the `iree` lib test step that #4267 adds. |

## 4. Verification

As recorded in the PR body, on spark-102 (GB10, CUDA). No performance was measured.

- `gemma-4-e2b-it-4bit` with `--single-only --require-hf-oracle` prints `oracle: hf` and compares all 40 steps. One step differs and is a near-tie: OpenXLA margin 0.0236, HF margin 0.0074, same two candidates. `near_tie_check.py` gives the same verdict on an `xla_traj_dump` stream.
- Unit tests cover fixture oracles with a swapped near-tie token, a random token, and a defect behind a near-tie.
- 12B (6 layers) and 26B-A4B (2 layers) truncations are token-exact over 24 tokens, with their saturated final-logit cap removed. All Gemma 4 sizes match HF's tensor names and shapes at full depth.
- E2B layer 20 returns layer 13's K/V row.
- After `kill -9` during a compile under `gpu-lock run`, the lock was free and the compiler gone within 0.5 s.
- `mlxcel-xla` IREE library tests: 858 passed.

Full-size 12B and 26B-A4B were not compared with HF, because their f32 copies do not fit on the disk.

### 4.1 Changed test expectations

- The `near_tie_check.py` judge tests asserted the old rule (the oracle's margin alone, below 0.01).
- `test_the_summary_names_the_oracle` in `tests/test_validate_arch.py` asserted that `--require-hf-oracle` accepts a reused file with only `oracle_kind`. That now exits 2, so its file records the model name and length.

## 5. Learning Points

- A reference implementation is evidence, not truth. A mismatch that is not a near-tie is a case to analyze, and the report has to carry both candidate lists for that.
- A margin measured after a saturating output function is not comparable with a fixed threshold until the function is undone.
- A passing token-identity check proves little when the reference repeats one word, so the gate has to judge the reference too.
- `PR_SET_PDEATHSIG` does not carry across a fork, so a script wrapper in front of a tool defeats it.

## 6. Change Summary

| Item | Value |
|---|---|
| Files changed | 48 |
| Lines added | +2,971 |
| Lines deleted | -343 |

| Hash | Type | Message |
|---|---|---|
| `060dfd304` | chore | close the OpenXLA verification tooling gaps |
| `344be9dc3` | fix | start the wheel's IREE compiler binary directly |
| `bbec27ccc` | test | rename the tool-process helper variable |
| `8f3fcf18f` | fix | judge gate divergences from the logits of both sides |
| `b3c2487c7` | fix | refuse a near-tie check across different prompts |
| `70b6ed741` | fix | remove the arch check's temp copy and document the limits |
| `41e4026f5` | fix | require model and length on a required oracle |

The branch also carries two merges of `origin/main` (`1f7ec4fd0`, `095d45e83`).

## 7. Follow-up Actions and Caveats

- Compare full-size 12B and 26B-A4B with HF on a host with enough disk and memory for the f32 copies.
- The limits in section 2.3 remain open.
