# Code Modification Guidelines

## File Size and Module Structure

Guidance for when a file should stay as one unit, when to extract a helpers file, and when to split into a directory module. This section is the authoritative source for the numeric thresholds. Anything else that cites them, including agent-facing tooling under `.claude/skills/`, should link here rather than restate them, so the numbers cannot drift apart.

A feature that is self-contained and small is fine as a single file, for example `src/models/dbrx.rs` (a complete model in about 600 lines) or `src/distributed/heartbeat.rs` (a complete feature in about 310 lines). Beyond that, apply the following thresholds.

| Size | Action |
|------|--------|
| Under 800 lines | Fine as a single file |
| 800 to 1,200 lines | Acceptable for complex models; consider extracting a helpers file |
| 1,200+ lines | Extract helpers into `<name>_helpers.rs` |
| 1,500+ lines | Strongly consider splitting into a directory module |
| 2,000+ lines with no helpers file | Anti-pattern; extract `<name>_helpers.rs` |

These are guidelines, not gates. The reasons a file is allowed past them matter more than the numbers:

- `src/models/nemotron_h.rs` (about 2,900 lines, no helpers file) is a documented exception. It is a hybrid Mamba plus Transformer model, and splitting it would break the layer-interleaving logic that makes it one thing.
- `src/models/llama4.rs` (about 1,860 lines) shows the 1,200+ row applied: MoE, iGQA and ChunkedKV are tightly coupled, so the model itself stayed one file, and the mask construction and weight loading that were separable moved out to `src/models/llama4_helpers.rs`. Under `src/models/` the only other such extractions are `gemma3n_helpers.rs` and `qwen3_next_helpers.rs`.

Several files sit well past these numbers with no recorded justification: `src/models/gemma4.rs` (about 6,700 lines) and `src/models/qwen3_5.rs` (about 3,500 lines) have no helpers file, and `src/models/gemma3n.rs` is about 5,600 lines. Read those as debt rather than as precedent. The largest file in the tree is not evidence of what the project permits, and it is not a number you can cite in a review.

Line counts drift as models are edited, so treat every figure above as approximate and check the file rather than trusting a number quoted anywhere, this section included.

### Inline tests versus a sibling `_tests.rs` file

Keep tests inline in `#[cfg(test)] mod tests { ... }` while they stay short and tightly coupled to the module, roughly under 100 lines. Once a module's tests grow past that, and by 200 lines at the latest, move them to a sibling file (`config.rs` gets `config_tests.rs`), wired in with `#[cfg(test)] mod config_tests;` or a `#[path = "config_tests.rs"] mod config_tests;` attribute.

### Naming

| Pattern | Example | When |
|---------|---------|------|
| `<name>_helpers.rs` | `gemma3n_helpers.rs` | Extracted helpers for a large model |
| `<name>_tests.rs` | `config_tests.rs` | Sibling test file, once inline tests outgrow the module |

## Shared Function Comments

When modifying shared/common functions that multiple models depend on (e.g., attention implementations, normalization, KV cache, activation functions), **always add or update comments** indicating which models use that function.

**Format:**
```rust
// Used by: Llama, Qwen, Gemma2, Gemma3
fn repeat_kv(keys: &MlxArray, values: &MlxArray, n_rep: i32) -> ... {
    ...
}
```

**Why this matters:**
- Prevents regression when fixing one model from breaking others
- Makes it clear which models need retesting after changes
- Helps future developers understand the impact of modifications

**When to update:**
1. When adding a new model that uses an existing shared function
2. When modifying a shared function's behavior
3. When discovering that a function is used by a model not listed

**When the caller list is too long to enumerate:**

Past roughly a dozen callers, a hand-written roster is wrong by the next release and nobody repairs it. Do not enumerate in that case. Write a rule that says *why* a caller is on the list, name a few representatives per group, name the families that are deliberately absent, and close with the `grep` one-liner that regenerates the exact set:

```rust
/// Used by: decoders that materialize an explicit prefill mask instead of
/// leaving `mask: None` for fused SDPA to apply causality itself. At this
/// commit that is N non-test files under `src/models`, in four groups.
/// (groups and representatives ...)
///
/// Not used by the mainstream dense decoders (Llama3, Mixtral, Gemma2 and
/// similar): they pass `mask: None` for `seq_len > 1`, so they are unaffected
/// by changes here.
///
/// The caller set is too large to enumerate by name without going stale, so
/// the groups above are a summary. Regenerate the exact list with
/// `grep -rln '\bcreate_causal_mask(' src/models --include='*.rs' | grep -v 'tests\.rs$'`.
pub fn create_causal_mask(size: i32, offset: i32) -> UniquePtr<MlxArray> {
```

`create_causal_mask` in `utils.rs` is the worked example. The "not used by" half carries as much weight as the list: it is what stops a contributor from assuming a shared helper still covers a family that moved off it several releases ago. Derive every list by running the grep at the current commit, never from memory, and use `///` doc comments rather than `//` on public items so the annotation survives into rustdoc. The check described under Enforcement below re-runs that grep, so keep the one-liner in the shape shown.

**Key shared components to track:**
- `src/lib/mlxcel-core/src/layers.rs` - KVCache, Attention, Normalization
- `src/lib/mlxcel-core/src/batched_decode.rs` - shared native batched split attention
- `src/lib/mlxcel-core/src/utils.rs` - create_causal_mask, softcap, repeat_kv
- Model-specific attention variants in `src/models/*.rs`

**Enforcement:**

`make verify-used-by` (part of `make verify` and `make verify-rocm`, and the `used-by annotations` CI job) runs [`scripts/ci/check_used_by.py`](../scripts/ci/check_used_by.py) over every top-level `pub fn` in `src/lib/mlxcel-core/src/utils.rs` and `src/lib/mlxcel-core/src/layers.rs`. The functions are read from those two files rather than kept in a list, so a new helper is covered when it is added. Methods, `pub(crate)` functions and the other files above are not checked yet. An unannotated function with at most five external caller files also passes rule 1. Once it has an annotation, rule 3 covers every caller.

The check works from the call sites, not from the prose. A file is a caller when, outside test code, it imports the function by name or alias, names it by a path that resolves to it through the file's own `use` declarations (`utils::softcap(..)` after `use mlxcel_core::utils;`), or uses its bare name under a glob import of its module. Passing the function as a value counts. A file that only contains the identifier is not a caller: 74 files contain the string `softcap`, and exactly one of them calls `utils.rs::softcap`. The others have a `softcap: f32` parameter, define an unrelated `softcap_logits`, or, in `src/lib/mlxcel-xla/src/emitter/model.rs`, have a private `fn softcap` of their own. For the same reason `mlxcel_core::silu(..)` is not a call to `utils.rs::silu`: the crate root re-exports the raw FFI function of that name. Test code is not counted, and a file is test code when a `#[cfg(test)] mod` declares it, not when its name says so.

Five rules are enforced:

1. **Absence.** A function with more than 5 caller files outside its own module needs a `Used by:` annotation. There are no grandfathered exceptions.
2. **Form.** The annotation is a line of the function's doc block that starts with `Used by:`, in a `///` doc comment, and it runs to the end of that doc block. A `//` comment on a public item fails.
3. **Every caller of an annotated function is accounted for**, including a helper with just one caller. Each one must be named by the annotation or listed by its regenerating command:
   - *Named* means a path (`recurrent_gemma.rs`, or `src/vision/dense` for everything under a directory) or a family name. A family name matches a file when, with case and `_`, `-`, `.` ignored and a space before a digit closed up, it equals the file stem or the stem up to one of its underscores: `Qwen 3.5` names `qwen3_5.rs`, `MiMoV2` names `mimo_v2_flash.rs`, `DeepSeek` names every `deepseek_*.rs`, and `Gemma` does not name `gemma3.rs`. The name of the directory a file sits in works the same way (`Inkling` for `inkling_layer/attention.rs`). A lower-case dictionary word is never a name.
   - *Listed* means the annotation closes with the one-liner from the section above, in exactly this shape, and the check re-runs it: `grep -rln '\bNAME(' DIR --include='*.rs'`, optionally followed by `| grep -v 'PATTERN'` stages. `DIR` is `src` or a directory below it, and the pattern has to contain the function's name.
4. **A recorded count is true.** If an annotation with a `grep -rln` command states the size of the set as `N files` or `N non-test files`, N must be the number of files that command lists at this commit. The count is optional. Leave it out if you would rather not update it with every new caller.
5. **"Not used by" is true.** A paragraph that starts with `Not used by` must not name a file that calls the function.

So a roster is allowed at any length as long as it is complete, and an annotation that stops enumerating has to carry the command. Either way a new call to a shared helper fails CI until the annotation records it, which is the first item under "When to update" above. When the check fails, run `python3 scripts/ci/check_used_by.py --report`: it prints every function with its caller files and says how each one is accounted for.

Rule 3 is the one that would have caught the annotation behind issue #1110. Run against the tree before PR #1121, the check reports 41 of `create_causal_mask`'s 48 caller files as unaccounted for. A check for absence passes that file, because the annotation was there. When the check landed it failed seven annotations on `main` for the same reason, and they were fixed in that change: `array_to_vec_f32` named none of its 32 callers, and `layers.rs::attention` named Llama3, Qwen3, Gemma2 and Gemma3, none of which calls it directly.

What it does not catch, so that nobody reads a green check as more than it is:

- A roster that still names a family which has stopped calling the function passes, unless the name sits in a `Not used by` paragraph. Prose does not say which of its names are claims: the `softplus` annotation names eight families in order to say they call the raw FFI function instead. Only additions are caught mechanically, so removals still depend on review.
- Re-exporting a scoped function with `pub use` (including restricted visibility) fails at the re-export, and so does re-exporting its module (`pub use mlxcel_core::utils;`, or a glob of it) or an ancestor of that module (`pub use mlxcel_core::*;`). Import the function at the caller so the checker can resolve its path.
- Under a glob import, a local that shadows a scoped function through a `for`, `match`, closure or tuple pattern and is then used as a value counts as a use of the function. This fails closed: rename the binding.

[`scripts/ci/check_used_by_test.sh`](../scripts/ci/check_used_by_test.sh), run by the same target and CI job, builds a small synthetic workspace and asserts the checker's verdict on each case: an absent annotation above the threshold, the pre-#1121 roster verbatim, a correct roster that then loses a caller, a drifted count, a contradicted "not used by", and the `softcap` look-alikes. The script's module docstring records why this design was chosen over the alternatives issue #1141 listed. Read the script rather than trusting this section.

## Text Users See

Help, errors, warnings, log lines and `/metrics` descriptions never carry an issue or PR number: say what the number stood for, and keep the reference in a code comment. clap prints the doc comments of its argument types as help, so the rule covers those too. `make verify-user-text-refs` checks it.

In the command line tools, print a diagnostic with `cli_notice!` and a progress or summary line with `cli_status!` (`src/cli/style.rs`) instead of `eprintln!` and `println!`. They color the label or dim the line when the stream takes color, and leave the text alone otherwise. Do not route generated text or JSON through them.

## Bridge Helpers Return the Input Dtype

A helper in `src/lib/mlxcel-core/cpp/mlx_cxx_bridge.cpp` must return the dtype it was given. It may compute in something wider, and several deliberately do, but it casts back before it returns.

```cpp
auto result = mlx::core::multiply(a.inner, scale);          // f32, because the constants are
return std::make_unique<MlxArray>(
    mlx::core::astype(result, a.inner.dtype()));            // hand back what came in
```

**Why this matters:**

`mlx::core::array(0.5f)` is a f32 scalar, so any binary op against a f16 or bf16 input promotes, and the helper hands back f32. Nothing about the result is wrong: it is the same value at higher precision, so parity checks, output diffs and unit tests all pass. What breaks is throughput, in a different file. The widened activation joins the residual stream at the first MLP, the hidden state stays f32 for every layer after it, and each of those matmuls promotes its own half-precision weight to f32 to match the operand. Decode is bandwidth-bound, so the model reads roughly twice the weight bytes plus the cast traffic.

On 2026-09-08 that had `gpt_bigcode-santacoder` at 28% of mlx-lm and `pythia-1b` at 31% on M1 Ultra, and `recurrent_gemma` at a fifth on M5 Max, with `starcoder2-3b-4bit` at 100% beside them for the single reason that its GELU took `compiled_gelu`, which had always cast back.

The rule is per function, not a set of call sites to keep in sync. Promotion *inside* a helper is free: `mx.compile` fuses it and the widened values never leave a register, which is why rewriting `compiled_gelu_topk`'s internal scalars moves `gemma3n-e4b-bf16` by 0.7%, inside noise. Only promotion that escapes the helper costs anything. A helper whose return value is its whole result may equally build the scalar in the input dtype from the start, as `gelu_tanh_approx` and `relu` do; that saves an intermediate and is the same guarantee.

Do not audit this by grep. The restore can live in a callee: `compiled_softcap_sdpa_gqa` reads as a violation and is not one, because its fallback branch restores inside `softcap_sdpa_graph`.

**Enforcement:**

`activation_helpers_return_the_input_dtype` in [`src/lib/mlxcel-core/src/ffi_tests.rs`](../src/lib/mlxcel-core/src/ffi_tests.rs) calls each exported activation with f16, bf16 and f32 and asserts the dtype survives. Add new activation helpers to it.

## One Checkpoint, One Dtype

A load-time dtype policy must leave a checkpoint holding a single floating-point dtype. Keeping part of a model in one dtype and converting the rest is the same promotion defect as the section above, one layer up, and it is the harder of the two to find.

**Why this matters:**

MLX promotes f16 met with bf16 to f32. A policy that keeps some tensors bf16 and converts their neighbours to f16 therefore inserts a promotion at every boundary between the two, and those boundaries are wherever the kept set happens to end. No helper is wrong, every activation returns the dtype it was given, and the enforcement test above passes.

Gemma3n was in this state. The policy kept the language MLP bf16, for a real reason (forcing it to f16 measured 3x worse), and converted everything else. On M5 Max with `gemma3n-e4b-bf16`, a 273-token prompt with an image and 128 generated, loading the checkpoint uniformly bf16 instead moved decode from 38.02 to 47.48 tok/s and prefill from 2143 to 2371, taking decode from 78% of mlx-vlm to 97%.

**How to find it:**

Start with the exception surface, which is small and enumerable even though the defect is not. Every split is created by a keep predicate passed to `convert_bf16_weights_with_keep`, so those call sites are the entire candidate list. What separates a safe predicate from a splitting one is *what* it keeps, not whether it is constant:

- **Quantization sidecars are safe.** `convert_dense_bf16_for_host`, which the VLM loaders share, keeps exactly `key.ends_with(".scales") || key.ends_with(".biases")`. Those feed `quantized_matmul` directly and never meet a dense weight on a general matmul path, which is why the 4-bit Gemma3n variants were healthy at 135% and 138% while the bf16 one sat at 98%.
- **Anything else splits dense weights.** `gemma3n_bf16_key` was the only predicate that did, keeping the language MLP while its neighbours converted. It is now a constant `true`.

So the check is: does this predicate keep a tensor that a general matmul will multiply against a converted one? If yes, it needs a measurement, not an argument.

Once that list is clean, the defect itself has no call site and a static audit returns nothing. The remaining symptom is positional. Compare within one machine and one family, and look for a single checkpoint sitting far below its siblings. On M1 Ultra the three Gemma3n rows read 138%, 135% and 98% of the reference; the 37-point drop is the whole signal, and it is only legible once you know the 4-bit variants skip conversion entirely and were therefore uniform all along. Read as three independent numbers, that table says "the bf16 checkpoint is slower", which is unremarkable and was in fact passed over.

**Do not apply the function-layer fix here.** The two layers look identical at the call site and the wrong fix is actively destructive. Restoring the input dtype inside `RMSNormAct2d::forward` in [`src/vision/encoders/gemma3n.rs`](../src/vision/encoders/gemma3n.rs) is correct by the rule above and matches mlx-vlm's `rms_norm2d` line for line, but while the tower still loaded f16 it clipped the deep blocks: 10 of 184 norm calls take inputs above the f16 ceiling of 65504, peaking at 213055, so `gemma3n-e4b-bf16` answered "blue" for blue, green and purple alike. The f32 that the audit flagged as a leak was the only thing supplying the range. That restore became both safe and worth 1.04x prefill after the load policy was fixed, and not before. When a boundary restore breaks a model, the dtype being restored to is the thing to check.

**Do not generalize the win to the dtype.** Uniform bf16 helped here because it removed a mixture, not because bf16 is faster. Run the control: on families with no forced-bf16 subset the two dtypes land within noise on the same hardware, measured at `qwen2.5-0.5b-bf16` 401.8 against 397.3 tok/s and `llama-3.1-8b-bf16` 33.07 against 33.02. M3 and later keep every family in bf16 for its range, not for speed.

Positional diagnosis needs siblings. A family shipping one checkpoint has nothing to sit below, so the drop is invisible and the comparison has to be against the reference implementation instead. `MLXCEL_KEEP_BF16` loads any checkpoint uniformly bf16, `MLXCEL_BF16_TO_F16` selects f16 on M3 and later, and the pair is the A/B for that case and for confirming a suspected split before changing a policy. See [`docs/environment-variables.md`](environment-variables.md).

**Enforcement:**

No automated gate, unlike the section above. The obvious invariant, one float dtype per checkpoint, is wrong as stated: a quantized checkpoint keeps bf16 scales and biases against u32 planes by design, so asserting the naive rule would fire on every 4-bit model, the healthy Gemma3n ones included. The invariant that matters is that two float dtypes never meet on a *general* matmul, which is a property of the graph rather than of the weight map and is not available at load time.

What is available is the predicate rule above, and it is mechanical enough to check: a keep predicate may name only `.scales` and `.biases`. The remaining call sites keep other tensors only for a model-specific reason stated beside them. A source check in the shape of [`scripts/ci/check_kernel_dtype_keys.py`](../scripts/ci/check_kernel_dtype_keys.py) could enforce it, and has not been written. Until it is, review the candidate list when a predicate changes.

## JIT Kernel Cache Keys

Every `template_args` list passed to a `cuda_kernel` launch must name the dtype of each input whose dtype can vary:

```cpp
std::vector<std::pair<std::string, TemplateArg>> template_args = {
    {"Dim", dim},
    {"KVType", k_pool.dtype()},   // keys the cache, not read by the kernel body
};
```

**Why this matters:**

MLX generates a custom kernel's buffer parameter types from the runtime dtypes of its inputs. Metal folds those dtypes into the kernel name. CUDA names a kernel `"custom_kernel_" + name + template_arguments_hash(template_args)`, and before upstream ml-explore/mlx#4273 `cu::get_jit_module` memoised the compiled module under exactly that name in a process-global map, invoking the source builder only on a cache miss. At the current pin (81ba1c6a) CUDA keys the module by that name plus a hash of the generated source, and the ROCm overlay does the same since #2149, so on today's backends the key already covers the dtypes.

Under a name-only key with int-only template args, the first dtype to compile is served to every later dtype at the same geometry. That call reads its buffers through the wrong pointer type and returns numbers unrelated to its inputs. Nothing throws, and macOS never sees it. Issues #1053 and #1054 are two symptoms; the sampler was affected in production, because `gumbel_max_sample_accepts` admits f32, f16 and bf16 at one `NumSplits`.

The entry may stay unreferenced by the kernel body. Its job is the cache key, and it is kept as defense in depth: a re-vendored ROCm fork, a pin bump or a new backend can bring a name-only key back. Do not remove it as dead code.

**Enforcement:**

`make verify-kernel-dtype-keys` (part of `make verify` and `make verify-rocm`, and the `kernel dtype keys` CI job) runs [`scripts/ci/check_kernel_dtype_keys.py`](../scripts/ci/check_kernel_dtype_keys.py). ROCm's `fast::hip_kernel` names its kernel the same way CUDA does (`src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/custom_kernel.cpp`), so HIP launches are held to the same rule. A file is in scope when it calls `cuda_kernel(` or `hip_kernel(` outside a comment, rather than by a hand-maintained list, so a Metal-only launcher is out of scope until someone adds a CUDA or HIP port to it, at which point the check starts applying on its own.

That token rule alone is invisible, and a refactor can empty it: a launch that moves into a header or a shared helper takes its file's `template_args` out of scope, and a check over nothing still prints OK. So the scope is fail-closed (#1875). Every C, C++, CUDA, HIP and Objective-C++ source and header that git tracks or would track is scanned, not only `*.cpp` in two directories (`.gitignore`d build output and local `references/` checkouts, which contain MLX's own launchers, stay out); the output reports how many files are in scope next to how many were scanned; and the in-scope set is pinned in the script's `EXPECTED_IN_SCOPE`. A pinned file that stops launching or disappears fails the check, with a message saying which of the two happened, and so does a new launcher file that is not pinned, or an empty scope. When you add, move or retire a launch, update the pin in the same change. [`scripts/ci/check_kernel_dtype_keys_test.sh`](../scripts/ci/check_kernel_dtype_keys_test.sh), run by the same target and CI job, moves launches out of scope in a throwaway copy and asserts the checker rejects each case. Two limits remain. Only named `std::vector<...TemplateArg>` initialisers are read, so a launch that passes `template_args` inline is in scope with nothing to check; and a launch reached without a direct call in the file (a function pointer, or a macro defined elsewhere) does not bring that file into scope. Read the script rather than trusting this section.

## HashMap Iteration Order

When a `HashMap` or `HashSet` iteration result becomes ordered state, or feeds a consumer that is sensitive to order, the ordering has to be established explicitly at the point of iteration:

```rust
// Wrong. `entries` comes out of a HashMap, so its order is arbitrary, and
// `sort_by_key` is stable, so any two entries tied on `last_accessed` keep
// that arbitrary order.
let mut entries: Vec<_> = self.allocations.values().collect();
entries.sort_by_key(|a| a.last_accessed);

// Right. The id component makes the key a TOTAL order, so the stable sort is
// never asked to break a tie and hash order cannot reach the result.
let mut entries: Vec<_> = self.allocations.values().collect();
entries.sort_by_key(|a| (a.last_accessed, a.sequence_id));
```

**Why this matters:**

`RandomState` seeds each map *instance*, not the process. The common mental model, "HashMap iteration order is randomized per run", is wrong in the direction that matters: it implies a fixed binary on a fixed machine sees a fixed order, and it does not. Two maps built from identical input, in the same function, microseconds apart, iterate differently.

Measured on this repository's Linux box with `rustc -O` (1.97.1): build ten `HashMap<&str, u32>` instances from the same five keys inside one process, record each map's `.keys()` order, and count the distinct orders. Over 200 processes, 127 produced 10 distinct orders out of 10, 62 produced 9, and 11 produced 8. Not one process out of 200 had the ten maps agree. The exact split moves between measurement runs, because the experiment is itself random. What does not move is that the ten never agree.

The result is a probabilistic defect, so a green test run is not evidence. `cargo check` is clean, clippy is clean, and the tests pass most of the time.

**Order-sensitive consumers.** The iteration is only a problem once something downstream cares about position. These all care:

- Positional indexing, including round-robin selection by index.
- `min_by_key` and `max_by_key`, which tie-break on input order in opposite directions. `min_by_key` and `min_by` return the **first** minimum; `max_by_key` and `max_by` return the **last** maximum. A fix therefore has to face the tie component the right way for the call it is fixing, and two arms of one policy can need opposite directions.
- A prefix: `take(n)`, or an early `break`, or an early `return` out of the loop.
- A loop-carried accumulator, such as a seed advanced once per element.
- Anything documented as a priority order, whether or not the current consumer reads it that way.

The consumer is frequently in another module from the iteration, which is why this survives review: the accessor that returns the unordered list looks unremarkable on its own.

### A sort is not automatically a fix

This is the least obvious part of the rule and the part that costs the most to rediscover. `slice::sort_by_key` and `slice::sort_by` are **stable**: elements that compare equal keep their input order. When the input came out of a `HashMap`, that retained order is hash order. So a sort does not make a `HashMap`-derived list deterministic unless the sort key is a **total order** over the elements, meaning no two distinct elements can compare equal.

Three of the eight instances below sorted their candidate list and were still nondeterministic for exactly this reason. A reader who saw the sort reasonably concluded the result was pinned. It was not.

`sort_unstable_by` is not the remedy either. It does not preserve input order, but it does not define one; it substitutes a different arbitrary tie order, and the outcome is still not reproducible.

The remedy is to make the key total by appending something unique to each element. All three forms below are correct and the choice between them is stylistic:

```rust
// Tuple key. Cheapest when the unique component is Copy.
entries.sort_by_key(|a| (a.last_accessed, a.sequence_id));

// Comparator with `then_with`. Preferred when the unique component is a
// String, since `sort_by_key` would force a clone into the tuple.
completed.sort_by(|(key_a, t_a), (key_b, t_b)| t_a.cmp(t_b).then_with(|| key_a.cmp(key_b)));

// Sort on the unique component alone, when the policy key is not needed.
nodes.sort_by(|a, b| a.config.id.cmp(&b.config.id));
```

Add a comment at the call site naming the unique component as the thing that makes the key total. Without it the component reads as redundant and the next reader simplifies it away.

### Testing the fix

Every fix in this family needed a test shaped a particular way, and a test that misses any of these three points passes against the unfixed code:

1. **Build a fresh map inside each iteration, and loop at least 32 times.** Because `RandomState` seeds per instance, probing one map repeatedly measures nothing; the map has to be rebuilt. The in-tree loop counts are `ORDER_RESOLVE_ITERATIONS = 32` (`src/lang_bias.rs:774`), `ITERATIONS = 64` (`src/vision/detection/rt_detr_v2/sanitize.rs:388`), `ORDER_ITERATIONS = 64` (`src/distributed/registry_tests.rs:271`) and `SELECTION_ITERATIONS = 32` (`src/distributed/disaggregated/request_router_tests.rs:865`).
2. **Construct an actual tie.** Distinct keys already give a total order, so a test built from distinct keys passes without the fix and proves nothing. The tie is the thing under test.
3. **Write equal timestamps in deliberately.** `Instant::now()` resolves to nanoseconds on the platforms this project targets, so two entries stamped by two separate calls effectively never collide. A test that stamps entries with `Instant::now()` and expects them to tie will never construct the case it is trying to cover.

The reason for the loop is that the pre-fix failure rate is well under 100 percent. PR #1281's new test failed on **27 of 64** freshly built maps against the unfixed function. A single-shot version of that test would have passed on the majority of runs and shipped nothing. PR #1269's three ordering tests first failed at iteration 0, iteration 0 and iteration 2.

Validate the test by running it against the unfixed code first. If it does not fail there, it is not testing the defect.

### Choosing BTreeMap instead

`BTreeMap` and `BTreeSet` have a defined iteration order, so switching the container is the structural fix and removes the whole class at that site. It costs O(1) `get` for O(log n), so it is the right move where lookups are not hot and the wrong one where they are. #1519 is the worked example of this direction: the responses and conversation stores keep a `BTreeSet<LruKey>` index beside their `HashMap` and evict its first element, so the map is never iterated to choose a victim (see the enforcement notes below). #1277 is the worked example of the other direction: the registry's node map is read on the primary request path, so it kept its `HashMap` and the four accessors sort on the node id instead.

**The eight instances.** These were found in one review sweep between 2026-08-20 and 2026-08-22, across six modules, with no part of the toolchain flagging any of them:

- **#1265** (PR #1266). Four `filled_weights` test fixtures walked a `WeightMap` and advanced one LCG seed per key, so every process built a different synthetic model. A loop-carried accumulator, with no sort and no index anywhere in sight. Before the cause was found it had already put two wrong conclusions into a tracked file, both since withdrawn in place at `Makefile:713-725`.
- **#1267** (PR #1269). `LangBiasYamlConfig::bias` was `Option<HashMap<String, BiasValueStr>>` feeding `LangBiasSet.ordered`, which is documented as the priority order and consumed first-language-wins. A multi-CJK YAML config therefore assigned different biases to shared Han tokens on every run, and the schema example in the doc comment is itself a three-CJK config, so copying it was enough to trigger this.
- **#1276** (PR #1281). `needs_sanitize` returned from inside a `weights.keys()` walk on the first marker it saw, so a checkpoint carrying both marker families got a coin-flip layout verdict. The wrong direction is the expensive one: re-running the sanitize pipeline over already-MLX weights double-transposes conv weights into a shape-valid tensor that nothing downstream can flag.
- **#1277** (PR #1284). Four registry accessors (`all_nodes`, `nodes_with_role`, `peer_addresses`, `topology_summary`) returned `HashMap` values unordered into consumers that index positionally or tie-break on input order, reaching node selection on the primary request path.
- **#1286** (PR #1288). Three eviction paths, in `src/distributed/tensor_parallel/cache_manager.rs`, `src/distributed/pipeline/cache_manager.rs` and `src/distributed/request_tracker.rs`. All three sorted their candidate list and were still nondeterministic, which is the case the stable-sort subsection above exists for.
- **#1293** (PR #1301). `BatchScheduler::select_eviction_victim` chose the preemption victim with `max_by_key` on `generated_tokens.len()` under `LongestFirst` and `min_by` on priority-then-length under `LowestPriority`, both over `ActiveBatch::iter_sequences`, which is `HashMap::values`. The only one of the eight whose tie is reachable through ordinary state rather than through a coarsening of the key: sequences admitted together decode in lockstep and therefore share a token count, and both `PreemptionPolicy::LongestFirst` and `RequestPriority::Normal` are the shipped defaults. Nothing was corrupted, since any tied-longest sequence does satisfy the policy, but two identically configured workers under identical load preempted different requests and an operator could not reproduce the choice from the batch state. Fixed by appending `seq_id`, facing opposite ways in the two arms because `max_by_key` takes the last maximum and `min_by` the first minimum.

**Enforcement:**

There is no `make verify-*` target, no CI job and no script for this rule. That is a measured decision rather than an omission, taken in #1287, and the numbers behind it are recorded here so the next person does not re-derive them. Two candidate checks in the shape of [`scripts/ci/check_kernel_dtype_keys.py`](../scripts/ci/check_kernel_dtype_keys.py) were prototyped and run over every `.rs` file under `src/` (1,248 files in the tree #1287 measured; the count has since passed 2,000, and the figures below are from that measurement, not a re-run), against the tree of the time and against the reconstructed pre-fix tree of each of the first five fixes above (#1293 was found after the measurement ran):

- **`min_by_key` / `max_by_key` on an unordered-map receiver.** Four flags on the tree of the time and zero false positives: the LRU eviction sites in `src/server/prompt_cache/store.rs` (two, in `evict_oldest` and `evict_oldest_snapshot`), `src/server/responses_store.rs` and `src/server/conversation_store.rs`. It catches **0 of the 8** instances above. Every reconstructed pre-fix tree produced those same four flags and nothing else, because none of the seven then known used `min_by_key` or `max_by_key`. #1293 does use `max_by_key` and was missed anyway, for the reason recorded at the end of this section. The four were also not live defects: all four keys were `std::time::Instant`, and each writer computed `Instant::now()` once per call and stamped a single entry with it, so at nanosecond resolution the tie was not reachable. They were true positives for the lint and zero live bugs. The distinction matters: saying the check found four bugs would be false, and the rule would lose its credibility the first time somebody checked. Gating on this would have meant suppressing four of four findings on the day it landed, and a suppression does not re-arm on the change that would make the pattern real, which is the key becoming coarser. The pattern is genuinely fragile and worth knowing about; it is not worth a gate. All four sites have since been closed structurally, which strengthens the decision rather than weakening it. PR #1299 gave the two `prompt_cache/store.rs` calls a total order by appending the entry digest to the `Instant` key, `(slot.entry.last_used(), *digest.as_bytes())` at `src/server/prompt_cache/store.rs:356` and `:381`, the tuple-key form from the remedy subsection, with a call-site comment naming the digest as the component that makes the key total. PR #1519 removed the scans from the two stores altogether: `responses_store.rs` and `conversation_store.rs` keep a `BTreeSet<LruKey>` index beside their map and evict `lru.iter().next()`, where `LruKey` (`src/server/store_budget.rs:67-86`) orders on `Instant`, then a per-store sequence number, then the id, so no `HashMap` iteration reaches the victim choice. Re-run today, the check would still flag the two `store.rs` calls, because a regex cannot see that the key is now total, which is the same limit the second candidate hits on the #1286 sites below, and it would flag nothing in the two stores: zero live bugs became zero flagged bugs plus two permanent false positives, which is the trajectory the decline predicted.
- **A `Vec` built from an unordered-map view and consumed order-sensitively.** Twenty-two flags on the current tree. It flags all three #1286 sites *after* PR #1288 fixed them, because the fix keeps the shape and changes only whether the sort key is total, a distinction no regex can draw. Its 3-of-8 catch rate held only against pre-fix trees; on any tree where the class has been fixed, those three become permanent false positives. It reaches none of the four separately filed instances, each for a different structural reason: #1265 is a loop-carried seed with no `Vec`, no sort and no index; #1267 iterates the map directly in a `for` and never calls `.keys()` or `.values()` at all; #1276 returns early out of a `for` with no `Vec` binding to bind a consumer to; and #1277's producer and its order-sensitive consumers are in different modules. A tree-wide scan for `type X = HashMap<...>` does remove the type-alias blind spot that `WeightMap` creates, so that one limit is fixable; the other three are not, at this level of analysis.

The general form is undecidable from the source alone, because whether an iteration order matters depends on a consumer that is often in another module. So this rule is enforced by review and by the testing rule above. Re-open the question if a future instance takes a shape either candidate would have caught.

That blind spot has already cost a finding, recorded here so the decision above stays honest rather than only favourable. #1293 is an eighth instance, in `BatchScheduler::select_eviction_victim`, and unlike the four latent ones its tie is reachable: it breaks on `generated_tokens.len()`, a small integer that sequences decoding in lockstep share routinely. Neither candidate check flagged it, because the receiver is a cross-module accessor method (`ActiveBatch::iter_sequences`) rather than a literal `.values()` on a map declared in the same file, which is exactly the limitation described above for #1277. A human sweep found it. That is the cost of the decline, and it is the number to weigh if the question is re-opened.
