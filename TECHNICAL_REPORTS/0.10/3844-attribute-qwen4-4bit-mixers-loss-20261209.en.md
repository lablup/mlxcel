# Technical Report: PR #3844 - Attribute the Qwen4-35B-A3B 4-bit loss to its mixers

**Date**: 2026-12-09
**Status**: Open draft at the time of writing (closes #3795)
**Languages**: Rust, Python, Markdown
**Risk Level**: Low (one load-time log line; no change to any weight, kernel or numeric path)

## Executive Summary

The public 4-bit builds of Qwen4-35B-A3B lose a lot of quality against the bf16 model (perplexity 16.437 against 9.721), and until this PR the repository had no way to say which component caused it. The PR adds a per-component quantizer, runs an ablation against the bf16 reference, and finds that the hyper-connection mixers (group G5) account for almost all of it: they are 0.2 GB at 4 bits, and restoring them alone to 8 bits with group size 64 removes 16 of the calibration arm's 17 decided disagreements. The loader now logs a one-time warning when it sees mixers quantized that coarsely, the quantizer's default recipe keeps G5 at 4 bits with group size 32, and `docs/supported-models.md` records the numbers and a recommendation (FP8 when it fits, otherwise `-oQ4e-mtp`).

## 1. Problem Statement

`mlx-community/Qwen4-35B-A3B-4bit` and `-4bit-text` decode fluent text but disagree with the bf16 model on 17 of 439 decided positions and sit at +69% perplexity. The FP8 build, added in #3768, had only been compared against the 4-bit build (35 of 467 disagreements), and the docs said the bf16 reference trace had not been run. That comparison cannot tell a reader which side is wrong, so the 4-bit loss was an unattributed number.

Quantizing a model of this size uses one `(bits, group_size)` pair for most tensors and a few exceptions. Which tensors are the exceptions decides the quality, and the model has eight structurally different component groups (routed experts, n-gram table, GatedDeltaNet projections, embeddings and head, hyper-connection mixers, QSA attention, shared expert, PLE projections). With no tool that varies one group at a time, the only options were to trust a third-party recipe or to guess.

## 2. Technical Decisions

### 2.1 Build the arms from the bf16 export with a repository script

`scripts/quantize_qwen4_moe.py` reads the bf16 Hugging Face-layout export one source shard at a time and writes an affine-quantized checkpoint. Each of G1 to G8 takes a `[bits, group_size]` pair or `"dense"`. Two details matter for correctness:

- The global `quantization` block carries G1's pair, because the loader resolves the split routed experts through the default. Every other quantized module gets an override keyed by its Hugging Face module path.
- A `text_config.quantization` block in the copied config is dropped, because the loader prefers it over the top-level block and would silently ignore the recipe.

It refuses a non-Hugging Face layout, a group size that does not divide an input width, an unknown group name and an existing output directory. The alternative, quantizing through `mlx_lm.convert`, offers one recipe knob and cannot isolate a component, which is the point of the exercise.

### 2.2 Measure with decided-position disagreement, and calibrate first

The protocol is the repository's teacher-forced logit trace (`examples/logit_trace`, `scripts/compare_logit_traces.py --decided 2`) over `docs/architecture.md` at a pinned revision, 1024 positions in 256-wide forwards. Three controls make the table readable:

- Harness control: the same pinned binary re-traced `-4bit-text` with 0 of 1024 differences from the stored trace.
- Calibration: the script with every group at 4/64 gives 17 of 439 decided disagreements and perplexity 16.244, against the public build's 17 and 16.437. That is the stated tolerance (17 plus or minus 4, perplexity within 10%), so the script's 4/64 arm is a fair stand-in for the public build and the single-group restores are comparable to it.
- Reference scale: the `-oQ4e-mtp` n-gram `weight_scale` is 1.0, so its row compares recipes only.

### 2.3 Restore one group at a time, plus reverse arms

Each group was set to 8/64 with the rest at 4/64. Decided disagreements recovered relative to calibration: G5 16, G6 5, G4 3, G2 and G3 2 each, G1 and G8 0, G7 -1. G5 at 8/64 gives 1 of 439 and perplexity 10.391 (+6.9%). The reverse arm for G1 (experts at 4/64, everything else dense) gives 0 of 439 and +1.8%, which shows the bulk of the weights, 64 of the 106 GB, is not where the loss comes from. Since G5 alone clears the 50% single-group threshold, no combined arm was run.

### 2.4 Default recipe: G5 at 4/32, not 8/64

G5 at 4/32 lands at 2 of 439 and +8.5%, one decided position from 8/64, and is 0.15 GB smaller. The script's default recipe therefore uses 4/32 for G5 and 4/64 elsewhere, and a build made with no `--recipe` reproduces that row exactly. The one-position gap is inside noise for 439 decided positions, so this is a choice of size over a distinction the measurement cannot resolve, not a claim that 4/32 equals 8/64.

### 2.5 Warn at load, do not rewrite weights

`src/models/qwen4_exp_quant_advice.rs` holds a pure function, `coarse_hyper_connection_warning(model_type, quantization, weight_keys)`, and `load_qwen4_exp_vlm` calls a once-per-process wrapper after the split injects are inherited. Design points:

- A mixer counts as quantized when its `.scales` key is present in the sanitized text weights, so dense and FP8 checkpoints, which store no mixer scales, never warn.
- The pair is whatever `QuantizationTable::for_module` resolves, which includes the pair a split `block_inject_weight` inherits from its mix-down in the mlx-lm layout. An 8-bit mix-down does not warn, a 4/64 one warns for both.
- "Coarse" is 4 bits with group size 64 or larger, or any width below 4 bits. The below-4 case was added in review, since 3/32 is coarser than the measured 4/64.
- The model type is gated to `qwen4_moe` and `qwen4_moe_text`, so `qwen4_exp` checkpoints are untouched.

Re-quantizing the mixers at load was rejected: it would change the numbers the user asked for, hide the problem in the file, and it cannot recover precision that the 4-bit file already discarded.

### 2.6 Documentation as the recommendation

`docs/supported-models.md` replaces the stale "bf16 reference trace is not yet run" sentence with FP8 against bf16 (0 of 439, perplexity 9.669), adds the ablation table, and states the recommendation: FP8 when its 57 GB fits, otherwise `-oQ4e-mtp`, which measured closest to bf16 of the 4-bit builds (2 of 439, +0.44%), or a build from the script where 29.5 GB matters. It also marks `-4bit` and `-4bit-text` as unsuitable for quality-sensitive work.

## 3. Change Summary

| Item | Value |
|---|---|
| Files changed | 7 |
| Lines added | 921 |
| Lines deleted | 2 |
| Commits | 6 |

| File | Role |
|---|---|
| `scripts/quantize_qwen4_moe.py` (new) | Per-group affine quantizer for the bf16 export |
| `scripts/quantize_qwen4_moe_test.py` (new) | 9 tests on a synthetic checkpoint with real key names, written before the script |
| `src/models/qwen4_exp_quant_advice.rs` (new) | Pure decision function and once-per-process logger |
| `src/models/qwen4_exp.rs` | Registers the module |
| `src/loading/vlm_qwen4_exp.rs` | Calls the advice after split-inject inheritance |
| `src/models/qwen4_exp_load_tests.rs` | `coarse_hyper_connection_quantization_warns_at_load` and its cases |
| `docs/supported-models.md` | bf16-referenced numbers, ablation table, recommendation |

## 4. Verification

| Check | Result |
|---|---|
| `python3 scripts/quantize_qwen4_moe_test.py` | 9 tests pass |
| `qwen4_exp::load_tests` | 8 pass; the new test warns for `-4bit-text` and a 3/32 config, and stays silent for the default recipe, 8/64, FP8 and `qwen4_exp`; it does not compile on main |
| clippy with `-D warnings`, `cargo fmt --check`, `verify-used-by`, `verify-env-var-docs`, `verify-kernel-dtype-keys`, `verify-versions` | Pass |
| Real checkpoints | Every ablation arm built by the script and traced; the default-recipe arm reproduces the G5 4/32 row; a release build logs the warning on `-4bit-text` (242 mixer weights at 4/64) and answers Paris; the default-recipe arm and `-oQ4e-mtp` answer Paris with no warning |

## 5. Limits and Open Items

- Every number comes from one text (`docs/architecture.md`), one 1024-position window and one host. 439 decided positions make differences of one or two positions noise, so G5 4/32 against 8/64 and G1 against G8 are not separable.
- Only single-group restores and the G1 reverse arm were run. Interactions between groups are untested; G5 clearing the threshold alone is what made that acceptable.
- The G2 reverse arm (experts dense, table at 4/64) needs about 95 GB at its peak and was not run because other workloads shared the memory. The n-gram table's cost on its own is therefore unmeasured. The docs record it as not run.
- The perplexity gap that remains with G5 restored (10.39 against 9.72) shows other groups still contribute a little; the ranking says how much each could recover, not that G5 is the only cause.
- The Python test file is run by hand with a `python3` that has `mlx`; no CI job runs it, so the quantizer can regress without a red check.
- The warning only exists on the Qwen4-Exp VLM loader path, which also serves text-only builds. Any future second loader for `qwen4_moe` would need the same call.
