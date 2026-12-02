# Technical Report: PR #3673 - feat: load a Qwen 3.5 base checkpoint's bundled MTP head

**Date**: 2026-12-02
**Status**: Completed
**Languages**: Rust, Markdown documentation
**Risk Level**: Low

---

## Executive Summary

A dense Qwen 3.5 / 3.6 / 3.8 base checkpoint can now be passed as its own speculative-decoding drafter. `resolve_drafter_kind` detects the checkpoint's inline MTP head from the config or from `mtp.*` tensor presence, and `Qwen35MtpDraftModel::from_base_checkpoint` builds the existing drafter from only the head tensors through the index-filtered loader. Base families that declare a head but have no built-in runtime are refused by name instead of failing inside the Gemma 4 assistant loader, which used to blame the wrong family.

---

## 1. Problem Statement

### 1.1 Background

Qwen 3.5 / 3.6 / 3.8 ships its multi-token prediction (MTP) head inside the target checkpoint rather than as a separate companion model. In the raw Hugging Face layout the head is 15 tensors under a root `mtp.` prefix (`mtp.fc.weight`, `mtp.layers.0.*`), and the config declares its depth as `mtp_num_hidden_layers`, either at the root or under `text_config` depending on the export. `Qwen/Qwen3.5-0.8B` is the reference case: 15 head tensors and `text_config.mtp_num_hidden_layers: 1`.

mlxcel could only decode with that head after it had been split into a separate directory whose `model_type` is `qwen3_5_mtp`. The repository has a splitter only for the GLM-4.7-Flash layout (`glm4_moe_lite`, [`split_mtp.rs`](../../src/lib/mlxcel-surgery/src/ops/split_mtp.rs)), so a raw Qwen base checkpoint had no supported path to speculative decoding at all. Upstream mlx-vlm already loads the bundled head when the base checkpoint is passed as the draft model ([Neywa-Labs/mlx-vlm#2457](https://github.com/Neywa-Labs/mlx-vlm/pull/2457)) and detects native MTP from `num_nextn_predict_layers` ([Neywa-Labs/mlx-vlm#2120](https://github.com/Neywa-Labs/mlx-vlm/pull/2120)); its splitter also registers the text-only aliases ([Neywa-Labs/mlx-vlm#2677](https://github.com/Neywa-Labs/mlx-vlm/pull/2677)).

### 1.2 Existing Issues

- **Resolver blind spot**: `drafter_kind_by_model_type()` has no entry for `qwen3_5`, `qwen3_5_text`, `deepseek_v3` or the MoE aliases. An unknown drafter directory fell through to `DEFAULT_DRAFTER_KIND` (DFlash) and then failed inside the DFlash loader.
- **Wrong-family error**: the `Mtp` arm of core `load_drafter` dispatched unknown `model_type` values into `Gemma4AssistantDraftModel::from_path`. A Qwen or DeepSeek base checkpoint therefore produced a Gemma 4 weight-inventory error that named neither the actual family nor the actual problem.
- **Missing splitter**: `mlxcel split-mtp` handles `glm4_moe_lite` only, so the documented separate-directory route was unavailable for Qwen 3.5 heads.
- **Coupled changes**: detection alone would route a base checkpoint into a loader that cannot build it, and the loader alone was unreachable because resolution never selected `Mtp`. Both had to land together.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| The generic rule captures a future family that adds a family-specific arm below it | Medium | Low |
| An unknown drafter directory that happens to carry `mtp.*`-prefixed tensors resolves to MTP | Medium | Low |
| A user of `deepseek_v3`, `glm4_moe_lite` or `qwen3_5_moe` now sees a named refusal where a Gemma inventory error appeared before | Low | High (intended) |
| Resolution now reads safetensors headers for unknown directories, so a corrupt shard surfaces at resolve time instead of load time | Low | Low |
| The base-head path has no CI real-checkpoint coverage (the real test is `#[ignore]`) | Medium | Medium |

---

## 2. Technical Review

### 2.1 Security

**Checklist:**
- [x] Input validation: the new surface is the drafter directory's `config.json` and safetensors index. Detection parses leniently (a missing or malformed config answers `false`); construction parses strictly and rejects a wrong `model_type`, a missing `text_config`, or a missing head.
- [ ] Authentication/Authorization: not applicable, this is a local inference runtime.
- [ ] Data encryption: not applicable.
- [x] Logging: the load path logs the drafter directory, tensor count, resident bytes and GiB. No prompt or weight contents are logged.

**Issues Found:**

| Issue | Severity | Status |
|-------|----------|--------|
| None | - | - |

### 2.2 Performance

The change adds no arithmetic and does not touch the round loop, kernels, sampling or cache handling. Its only runtime cost is at drafter load.

**Performance Impact:**

| Area | Before | After | Effect |
|------|--------|-------|--------|
| Loading a raw base checkpoint as drafter | Not supported without a split directory | Opens the checkpoint index and the shard(s) that hold `mtp.*` tensors | Target shard data is not read a second time |
| Resident drafter memory | Reloading the target through a full loader (not possible before) | Head tensors only | The logged resident size is the head's |
| Steady-state decode | Unchanged | Unchanged | Same MTP round loop as the split drafter |

Acceptance was measured; decode throughput for this specific base-head pairing was not. See Appendix B.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: No CLI or API removal. `DrafterError` is `#[non_exhaustive]`, so adding `NoBundledDrafterRuntime` does not break downstream `match` expressions that already handle a wildcard.
- **Behavior change**: `deepseek_v3`, `glm4_moe_lite`, `qwen3_5_moe` and `qwen3_5_moe_text` passed as a drafter now fail with a named error and a family-specific hint instead of a Gemma 4 assistant inventory error. `glm4_moe_lite` points at `mlxcel split-mtp`; the MoE Qwen families tell the operator to serve without `--draft-model`.
- **New Dependencies**: None.
- **Compatibility**: `--draft-model` / `--model-draft` and `--draft-kind` keep their existing semantics. An explicit `--draft-kind` still wins over auto-detection and still warns on a mismatch, including when the explicit choice is wrong.

### 2.4 Code Quality

- **Test Coverage**: 13 tests added (one `#[ignore]` real-checkpoint test), covering detection from config and tensors, refusal by family, the `from_base_checkpoint` inventory, head-less and text-only fixtures, and a regression guard for `qwen4_exp`.
- **Code Complexity**: `drafter/mod.rs` grows by 288 lines, most of it the detection helpers, the refusal hints and tests. The new model constructor is about 110 lines including documentation.
- **Technical Debt**: Slight decrease. The YaRN installation is extracted into `install_qwen35_mtp_yarn`, shared by the split and base load paths instead of being duplicated.

---

## 3. Technical Decisions

### 3.1 Detect in the resolver with a generic rule after the family-specific arms

**Context:**
A base checkpoint must resolve to `DrafterKind::Mtp` before any loader runs, because `mlxcel generate`, the server drafter slot and `speculative_bench` all call `resolve_drafter_kind` first. Several families already have dedicated detection arms, and `qwen4_exp` deliberately keeps an older resolution for a head-less conversion.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| A: Add `qwen3_5`, `qwen3_5_text`, `deepseek_v3` and the MoE aliases to `drafter_kind_by_model_type()` | Simple lookup | A model type is not a drafter kind. It would also map MoE aliases to `Mtp`, bypass the `qwen4_exp` special case, and hide the fact that no runtime exists for some of those families |
| B: Detect inside each caller | No resolver change | Three call sites would duplicate the rule, and the loader could still be entered directly |
| **Chosen: C: a generic rule after every family-specific arm** | One implementation, preserves all existing precedence, works for every caller | Requires ordering discipline as new families are added |

**Rationale:**
The rule is gated on `kind.is_none()` (an explicit choice wins), `expected.is_none()` (a directory already mapped by the kind map is skipped) and `model_type != "qwen4_exp"`. It then resolves to `Mtp` when `config_declares_mtp_layers()` or `has_native_mtp_tensors()` is true. Because it sits after the Gemma 4 kind-map path, Inkling, Inkling 2 DSpark and `qwen4_exp`, a family with its own bundled drafter is never captured. The code comment records that issue #3262's DeepSeek-V4.1 DSpark arm must be inserted above this block, and added to the exclusion if it can fall through.

**Trade-offs:**
Ordering is now part of the contract, and the contract is enforced by a code comment rather than by the type system. The regression test for `qwen4_exp` is the guard that the rule does not creep upward. Detection also probes tensor headers when the config declares nothing, so an unknown directory with a corrupt safetensors shard now fails during resolution rather than later in a loader.

### 3.2 Build the head from an index-filtered load

**Context:**
The base checkpoint is also the target. Loading it a second time through the normal model loader would read every shard twice and make the drafter resident at target size, which defeats the point of a small head.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| A: Call the existing `from_path` on the base checkpoint | No new loader code | `from_path` expects a split directory; the target tensors would fail its strict inventory, and every shard would be read |
| B: Pass the already-loaded target weights into the drafter | Zero duplicate read | Changes `load_drafter`'s path-only interface and all three callers, and couples the drafter's dtype and quantization policy to the target's loaded state |
| **Chosen: C: `load_weights_from_dir_index_filtered(path, is_native_mtp_tensor_name)`** | Reads only head tensors, keeps the existing interface, keeps the drafter's own policy | Opens the index and head shard(s) again, which is cheap compared with the target |

**Rationale:**
`from_base_checkpoint` then runs exactly the split path's pipeline: `sanitize_weights` (strip `mtp.` and apply the +1.0 RMSNorm shift to head norms), `quantize_dense_projections`, `apply_drafter_load_dtype_policy`, and `from_weights` with its strict inventory check. An empty selection returns `NoEmbeddedMtpHead` by name instead of failing on missing weights. The index-filtered loader opens only shards that map at least one kept tensor, and also scans any safetensors file absent from the index while filtering to kept names.

**Trade-offs:**
The constructor depends on the checkpoint carrying a usable index or a small set of shards. A monolithic shard that stores the head next to the target would be opened whole (the names are still filtered), so the "not loaded twice" guarantee is strongest for indexed multi-shard checkpoints, which is the published layout.

### 3.3 Treat a text-only root as the text config

**Context:**
The multimodal `qwen3_5` export puts text geometry and `mtp_num_hidden_layers` under `text_config`. The text-only `qwen3_5_text` export has no nested block: its root config is the text config. Upstream registered both as splitter inputs in [Neywa-Labs/mlx-vlm#2677](https://github.com/Neywa-Labs/mlx-vlm/pull/2677).

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| A: Require `text_config` for every layout | One code path | Rejects the text-only export |
| B: Parse the root as a drafter config | Slightly less mapping code | The root's `model_type` is `qwen3_5_text` and it carries target-only fields; the drafter's inventory and validation would reject it |
| **Chosen: C: parse `text_config` for `qwen3_5`, parse the root for `qwen3_5_text`** | Both layouts work, strict validation retained | One explicit branch |

**Rationale:**
`base_config` reads the root `model_type` first and rejects anything outside `QWEN35_BASE_MODEL_TYPES`, so the branch cannot be reached for an unrelated checkpoint. It then deserializes only `Qwen35MtpTextConfig`, not the whole file, and builds `Qwen35MtpConfig` with `block_size: None` so `normalize()` derives `mtp_num_hidden_layers + 2`. For the 0.8B checkpoint (one layer) that is block 3, the same width the split path derives.

**Trade-offs:**
The branch is keyed on the literal string `"qwen3_5_text"` in addition to the constant list. A future text-only alias would need both the list and the branch updated; the list is the single place the loader validates against, which limits the blast radius.

### 3.4 Refuse head-bearing families without a runtime by name

**Context:**
`deepseek_v3`, `glm4_moe_lite` and the MoE Qwen aliases declare an MTP depth but have no bundled runtime. The dense-only drafter refuses MoE text configs in `normalize()`. Falling through to the Gemma 4 loader produced an error about the wrong family.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| A: Leave the Gemma 4 fallback | No new code | Misleading error, and it hides a real capability gap |
| B: Attempt a generic MTP load for every family | One path | The dense decoder layer cannot execute a MoE head; it would fail later with a shape or inventory error |
| **Chosen: C: `DrafterError::NoBundledDrafterRuntime { model_type, hint }`** | Names the family and the remedy at the earliest point | One more error variant |

**Rationale:**
The refusal exists in two places. The MoE aliases have an explicit arm in the `Mtp` dispatch. Other base families reach the `_` fallback, which refuses only when `config_declares_mtp_layers(path)` is true. That condition preserves the pre-existing Gemma path for hand-rolled Gemma fixtures that declare no MTP depth. Hints are per family: `glm4_moe_lite` points at `mlxcel split-mtp`, the MoE Qwen families say to serve without `--draft-model`.

**Trade-offs:**
`deepseek_v3` with an explicit `--draft-kind mtp` and no declared depth still falls into the Gemma loader, because the code cannot distinguish a mislabeled fixture from a real base checkpoint. That is deliberate: explicit kinds keep priority.

### 3.5 Install YaRN in the binary crate for both load paths

**Context:**
The Qwen 3.5 MTP drafter needs a YaRN rotation table when `rope_parameters` declares one (issue #3479). The table builder lives in the binary crate (`models::qwen3_5::qwen35_yarn`), below which core cannot reach, so core's constructor cannot install it.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| A: Let the base path skip YaRN | No wiring | A base checkpoint with YaRN scaling would draft with the wrong rotation |
| B: Duplicate the install block in the base arm | Local change | Two copies of the same config lookup and setter |
| **Chosen: C: extract `install_qwen35_mtp_yarn` and call it from both arms** | One implementation, split path unchanged | A small refactor outside the strict scope |

**Rationale:**
`src/models/drafter_loader.rs` already intercepts `QWEN35_MTP_MODEL_TYPE` before delegating to core exactly so it can install YaRN. The new base arm does the same through the shared helper. Any caller that reaches core's `load_drafter` directly, which today means tests, gets the model without the table; every binary caller goes through the wrapper.

**Trade-offs:**
The split between "core builds the model" and "binary finishes it" is now used by two paths, which makes the layering more visible but no simpler. Core's `from_base_checkpoint` remains usable on its own for tests and for future non-YaRN configurations.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
base checkpoint --resolve_drafter_kind--> (no kind-map entry)
                --> DEFAULT_DRAFTER_KIND (DFlash)
                --> DFlash loader: unsupported model type

base checkpoint --resolve_drafter_kind with --draft-kind mtp--> Mtp
                --> core load_drafter: unknown model_type
                --> Gemma4AssistantDraftModel: wrong-family inventory error

[After]
base checkpoint --resolve_drafter_kind--> generic bundled-MTP rule
                (config depth OR mtp.* tensors)
                --> DrafterKind::Mtp
                --> qwen3_5 / qwen3_5_text:
                      from_base_checkpoint
                        -> index-filtered mtp.* load
                        -> sanitize / quantize / dtype policy
                        -> Qwen35MtpDraftModel
                      (binary wrapper installs YaRN)
                --> qwen3_5_moe / qwen3_5_moe_text:
                      NoBundledDrafterRuntime (named hint)
                --> any other declared head:
                      NoBundledDrafterRuntime (named hint)
```

### 4.2 Key Code Changes

**File: [`src/lib/mlxcel-core/src/drafter/mod.rs`](../../src/lib/mlxcel-core/src/drafter/mod.rs)**

```rust
if kind.is_none()
    && expected.is_none()
    && model_type.as_deref() != Some(QWEN4_EXP_MODEL_TYPE)
    && (config_declares_mtp_layers(model_path) || has_native_mtp_tensors(model_path)?)
{
    tracing::info!(/* ... */ "Auto-detected a base checkpoint's bundled MTP head ...");
    return Ok(DrafterKind::Mtp);
}
```

**Reason for change:** place the generic probe after every family-specific arm, skip anything the kind map already classifies, and preserve the `qwen4_exp` special case. `config_declares_mtp_layers` reads `mtp_num_hidden_layers` or `num_nextn_predict_layers` at the root or under `text_config`; `has_native_mtp_tensors` reads safetensors headers through `dir_has_tensor_name`.

```rust
Some(mt) if QWEN35_BASE_MODEL_TYPES.contains(&mt) => {
    let model = qwen3_5_mtp::Qwen35MtpDraftModel::from_base_checkpoint(path)?;
    Ok((Box::new(model), resolved))
}
Some(mt) if QWEN35_MOE_BASE_MODEL_TYPES.contains(&mt) => {
    Err(no_bundled_drafter_runtime(mt))
}
```

**Reason for change:** dispatch on the drafter's own `model_type` inside the `Mtp` arm, before the Gemma 4 fallback.

**File: [`src/lib/mlxcel-core/src/drafter/qwen3_5_mtp/model.rs`](../../src/lib/mlxcel-core/src/drafter/qwen3_5_mtp/model.rs)**

```rust
let config = Self::base_config(path)?;
let mut weights = crate::weights::load_weights_from_dir_index_filtered(
    path,
    crate::drafter::is_native_mtp_tensor_name,
)?;
if weights.is_empty() {
    return Err(DrafterError::NoEmbeddedMtpHead { path: path.display().to_string() });
}
Self::sanitize_weights(&mut weights);
Self::quantize_dense_projections(&mut weights, &config)?;
apply_drafter_load_dtype_policy(&mut weights);
```

**Reason for change:** build the head from the inline tensors with the same post-processing as the split path, while never materializing the target's tensors.

**File: [`src/models/drafter_loader.rs`](../../src/models/drafter_loader.rs)**

```rust
Some(mt) if QWEN35_BASE_MODEL_TYPES.contains(&mt) => {
    let model = install_qwen35_mtp_yarn(Qwen35MtpDraftModel::from_base_checkpoint(path)?)?;
    return Ok((Box::new(model), resolved));
}
```

**Reason for change:** apply the YaRN table the base config declares, through the helper now shared with the split path.

### 4.3 Data Model Changes

Not applicable. No schema, serialization format or checkpoint layout is changed. The code consumes the existing raw Hugging Face `mtp.*` layout.

---

## 5. Learning Points

### 5.1 Multi-token prediction as a self-drafter

**Concept:**
In speculative decoding a small drafter proposes several tokens and the target verifies them in one forward. MTP makes the target family supply that drafter as an extra head, trained to predict future positions from the target's hidden state. Because the head is part of the same checkpoint, the pairing is exact by construction: no tokenizer or vocabulary mismatch is possible.

**Application in this PR:**
The head is loaded from the target directory and attached to the existing `Qwen35MtpDraftModel`. The target decides every accepted position, so the drafter can only affect speed and acceptance, not the sampled stream.

**Common Use Cases:**
- Serving a family whose conversion keeps the head (raw base checkpoints).
- Pairing with a published split head when a quantized conversion dropped `mtp.*`, as the mlx-community Qwen targets do.
- Refusing the pairing early when the family's head is MoE and the runtime is dense-only.

### 5.2 Index-filtered checkpoint loading

**Concept:**
A sharded safetensors checkpoint ships `model.safetensors.index.json`, which maps every tensor name to a shard file. A loader that wants a subset can consult the index, collect the shards that hold at least one wanted name, and open only those. The tensor data of the other shards is never read.

**Application in this PR:**
`load_weights_from_dir_index_filtered(dir, is_native_mtp_tensor_name)` is the whole mechanism behind "the target is not loaded twice". The test fixture makes the guarantee observable: the `mtp.*` tensors live in a valid `mtp.safetensors`, while the target tensors are mapped to `target.safetensors`, which contains the bytes `not safetensors`. A loader that touched the target shard would fail.

**Common Use Cases:**
- Loading an embedded head, adapter or extra module from a full checkpoint.
- Inspecting a checkpoint without paying its full I/O cost.
- Keeping a drafter's resident memory equal to the drafter's own weights.

### 5.3 Resolver precedence and explicit user choice

**Concept:**
`resolve_drafter_kind` has four layers: an explicit `--draft-kind`, a static `model_type` map, family-specific probes (Inkling, Inkling 2 DSpark, `qwen4_exp`), and a default. The new generic probe is a fifth layer inserted before the default but after every specific probe.

**Application in this PR:**
The ordering is what keeps the change from regressing existing auto-detection. The `qwen4_exp` test is the concrete guard: a `qwen4_exp` config that declares `mtp_num_hidden_layers` but has no head tensors must still resolve to the old default, because its dedicated arm intentionally does so.

**Common Use Cases:**
- Adding a capability without changing the meaning of existing flags.
- Keeping an explicit operator choice authoritative even when it is wrong, with a warning.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| MTP | Multi-token prediction head, used as a speculative drafter | The feature this PR enables |
| Acceptance rate | Accepted draft tokens divided by proposed draft tokens | The main quality signal in Appendix B |
| Block size | Tokens a draft round verifies, bonus included | Derived as `mtp_num_hidden_layers + 2`, 3 for the 0.8B checkpoint |
| Index-filtered load | Reading only the shards that hold wanted tensors | Keeps the target from being loaded twice |
| `model_type` | Hugging Face config field | Drives resolver and loader dispatch |
| YaRN | Rotary scaling declared in `rope_parameters` | Installed by the binary wrapper for both load paths |
| `NoBundledDrafterRuntime` | New named refusal | Replaces the misleading Gemma 4 loader error |

### Related Technologies/Frameworks

- **MLX**: Apple Silicon array framework that the runtime is built on.
  - Official docs: https://ml-explore.github.io/mlx/
- **mlx-vlm**: Upstream Python reference for the drafter behavior and splitter registration.
  - Repository: https://github.com/Neywa-Labs/mlx-vlm
  - Bundled Qwen 3.5 MTP README: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/qwen3_5_mtp/README.md
  - MTP splitter registry: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/mtp_split.py
- **safetensors**: The checkpoint format and its shard index.
  - Repository: https://github.com/huggingface/safetensors

### Related PRs/Issues

- Issue #2400: the request and acceptance criteria for bundled Qwen 3.5 MTP loading, including the text-only scope extension.
- [Neywa-Labs/mlx-vlm#2457](https://github.com/Neywa-Labs/mlx-vlm/pull/2457): loads bundled drafters directly in the upstream CLI and server.
- [Neywa-Labs/mlx-vlm#2120](https://github.com/Neywa-Labs/mlx-vlm/pull/2120): detects native MTP from `num_nextn_predict_layers`.
- [Neywa-Labs/mlx-vlm#2677](https://github.com/Neywa-Labs/mlx-vlm/pull/2677): registers the `qwen3_5_text` and `qwen3_5_moe_text` aliases.
- PR #3479: applies YaRN rope scaling in the Qwen 3.5 MTP drafter layer; this PR reuses that helper for the base path.
- PR #2917: uses a `qwen4_exp` checkpoint's own head as the drafter; the generic rule deliberately excludes that model type.
- Issue #3262: the DeepSeek-V4.1 bundled DSpark drafter; its arm must be inserted above the generic rule.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 8 |
| Lines added | +649 |
| Lines deleted | -12 |
| Tests added | 13 (1 `#[ignore]` real-checkpoint test) |
| Focused test run | 348 passed, 0 failed, 2 ignored |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 3 files | Generic resolver rule, `NoBundledDrafterRuntime`, `from_base_checkpoint`, binary YaRN wiring |
| Tests | 2 files | 9 resolver/refusal tests in `drafter/mod.rs`, 4 loader tests in `qwen3_5_mtp/tests.rs` |
| Documentation | 3 files | `supported-models.md`, `speculative-acceptance.md`, `benchmarks.md` |
| CLI help | 1 file | `mlx_server.rs` `--model-draft` description |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `0082665b1` | feat | load a Qwen 3.5 base checkpoint's bundled MTP head |

---

## 8. Follow-up Actions

### Required

- [ ] Add real-checkpoint coverage for the base-head path. The `real_base_checkpoint_loads_the_bundled_head` test is `#[ignore]` and needs `MLXCEL_TEST_QWEN35_MTP_BASE`; without a job that sets it, CI never exercises a real base checkpoint.
- [ ] Measure decode throughput for the base-head pairing on at least one target host. The PR records acceptance and byte-identity, not tokens per second.
- [ ] When implementing issue #3262, insert the DeepSeek-V4.1 DSpark arm above the generic bundled-MTP rule and add its model type to the exclusion if it can fall through.

### Monitoring Required

- The drafter load log line reports `tensors` and `resident_gib` for the base path. Watch it to confirm the resident size is the head's, not the target's.
- The CLI prints acceptance and draft-forward counters on stderr. An acceptance rate near zero on a base pairing indicates a wrong head layout or a rope mismatch.

### Future Improvements

- Add a `qwen3_5` splitter to `mlxcel split-mtp` for conversions that drop `mtp.*`. This PR removes the need for a split directory when the head is present, not the need for one when it is absent.
- Support bundled MoE Qwen heads once a drafter that can execute the MoE decoder layer exists. Today `qwen3_5_moe` and `qwen3_5_moe_text` are refused by name.
- Record the head's resident size for the 0.8B pairing in the documentation or a benchmark note, alongside the existing 27B measurements.

---

## Appendix

### A. Test Results

| Command | Result |
|---------|--------|
| `cargo test --profile test-fast -p mlxcel-core drafter::` | 348 passed, 0 failed, 2 ignored, 2310 filtered out |
| `cargo fmt --check` | Passes |
| `cargo clippy -p mlxcel-core --lib --tests -- -D warnings` | Passes |

The focused run was repeated for this report and reproduced the PR's 348/0/2 result. The repository-wide root clippy is blocked by pre-existing lints in `src/vision/dense/preprocess.rs` and `src/vision/encoders/qwen3_vl_tests.rs`, which this change does not touch; clippy on the touched root files reports nothing.

New tests:

| Test | What it proves |
|------|----------------|
| `qwen35_base_config_with_mtp_layers_resolves_to_mtp` | Detection from `text_config.mtp_num_hidden_layers` |
| `deepseek_v3_config_with_num_nextn_predict_layers_resolves_to_mtp` | Generic config key, not just the Qwen key |
| `qwen35_text_root_config_with_mtp_layers_resolves_to_mtp` | Text-only root layout |
| `bundled_mtp_tensor_presence_alone_resolves_to_mtp` | Tensor presence without a config declaration |
| `plain_dflash_dir_still_resolves_to_dflash` | The DFlash default is untouched |
| `qwen4_exp_config_declaring_mtp_depth_without_tensors_keeps_the_old_resolution` | The generic rule does not capture `qwen4_exp` |
| `load_refuses_deepseek_v3_bundled_head_by_name` | Named refusal, no mention of Gemma |
| `load_refuses_qwen35_moe_text_bundled_head_by_name` | MoE alias refusal |
| `load_refuses_glm4_moe_lite_target_with_the_split_mtp_hint` | Refusal carries the `split-mtp` hint |
| `from_base_checkpoint_loads_only_mtp_tensors_and_matches_the_split_inventory` | Head-only load and inventory equality, with a deliberately invalid target shard |
| `from_base_checkpoint_reads_a_text_only_root_as_its_text_config` | Both base layouts build the same sanitized inventory |
| `from_base_checkpoint_refuses_a_head_less_conversion` | Declared depth without tensors returns `NoEmbeddedMtpHead` |
| `real_base_checkpoint_loads_the_bundled_head` (`#[ignore]`) | Real `Qwen/Qwen3.5-0.8B` load, run by hand |

### B. Performance Benchmarks

| Run | Result |
|-----|--------|
| Offline CLI, `Qwen/Qwen3.5-0.8B` as `-m` and `--draft-model`, greedy 128 tokens | 51 MTP rounds, 152 proposed, 77 accepted, acceptance 0.507; 258-character completion byte-identical to the run without `--draft-model` |
| Server, `--model` and `--model-draft` on the same directory | 128 tokens in 33 rounds, 95 accepted draft tokens, acceptance 0.969 |
| Host | Not recorded in the PR description |
| Decode throughput | Not measured for this pairing |

The title prompt was `Write a quicksort in Python.` at temperature 0. Byte-identity is the exactness contract for the MTP path: the target verifies every position, so a correct head pairing cannot change the greedy stream.

### C. References

- [Qwen 3.5 MTP bundled-head behavior in mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/qwen3_5_mtp/README.md)
- [mlx-vlm MTP splitter registry](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/mtp_split.py)
- [MLX documentation](https://ml-explore.github.io/mlx/)
- [safetensors](https://github.com/huggingface/safetensors)
- Repository docs: [`docs/speculative-acceptance.md`](../../docs/speculative-acceptance.md), [`docs/supported-models.md`](../../docs/supported-models.md), [`docs/benchmarks.md`](../../docs/benchmarks.md)
