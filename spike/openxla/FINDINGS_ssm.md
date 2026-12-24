# SSM scan findings: prefill lowering of the selective scan (issue #3337)

Epic #564, Phase 1, unit U1. Scope: a causal depthwise conv1d and a selective scan for the OpenXLA/IREE emitter (`src/lib/mlxcel-xla/src/emitter/ssm.rs`, `ssm_scan.rs`), one full Mamba2 mixer layer proven numerically against HF `Mamba2Mixer.torch_forward` in fp32, and a measured decision on how the whole-prompt (prefill) scan lowers. Design record: `SSM_HYBRID_DESIGN.md`.

## Verdict

Chunked SSD lowers, compiles in under a second on `llvm-cpu` and `rocm` (gfx1151) at both 256 and 4096 rows, has a graph size independent of the capacity (157 StableHLO ops, 31 to 33 dispatches), and matches HF fp32 to 7e-6 on `local-task` and `hip`. It is the chosen prefill form, with `chunk_size = 128`. No fallback is needed. The associative scan is correct but materializes `[T, H, P, N]` per level (9.2 GiB transient at 4096 for the 130m mixer). The sequential unroll grows linearly in ops and dispatches (783 dispatches at 256) and at 4096 (102476 ops) neither `llvm-cpu` nor `rocm` finished compiling within the 1200 s budget.

The scan stays f32 on the f16 path: every scan contraction goes through `Builder::dot_general_keep_f32`, and only in_proj, out_proj and the conv follow the graph precision.

## Forms measured

All three forms share the probe interface and the same mixer around the scan; only `selective_scan_prefill_form` differs.

- Chunked SSD (`SsmPrefillForm::ChunkedSsd`). Rows are grouped into chunks of `Q`. Within a chunk the scan is `(C B^T o L) (x dt)` as two batched `dot_general`s, where `L = exp(segsum(dt A))` is built as HF's `segment_sum` does: a masked prefix sum (originally `reduce_window_prefix_add`, a log-depth shifted-add chain since #3343, see the IREE-Metal section), then a `-inf` mask above the diagonal, so near-diagonal decays carry no cancellation error. Each chunk's own end state is a third `dot_general`. The carry across chunks is one more `dot_general` against the chunk-level `exp(segsum)` matrix `[H, nc+1, nc+1]` (HF's form) instead of the unrolled sequence the issue suggested: the same math with no unroll, so the op count stays flat in `T`. The fifth contraction reads `C` against the state entering each chunk.
- Associative (`SsmPrefillForm::Associative`). Hillis-Steele inclusive scan over `(exp(dt A), dt x outer B)` pairs: `log2(T)` levels of pad/slice shifts and elementwise combines on `[T, H, P, N]`.
- Sequential (`SsmPrefillForm::Sequential`). `T` unrolled decode steps (`selective_scan_step`), outputs placed with `dynamic_update_slice`.

None uses scatter or `while`.

## Setup

- Host: Strix Halo gfx1151, 31 GiB unified memory, ROCm IREE toolchain `iree-rocm-3.12.0rc20260721` (`scripts/iree/setup-rocm.sh --env`).
- Mixer: the `state-spaces/mamba2-130m` mixer dimensions (`hidden 768`, `d_inner 1536`, `H 24`, `P 64`, `N 128`, `G 1`, `K 4`, `conv_dim 1792`) with seeded random weights (HF init for `A_log` and `dt_bias`, perturbed), fp32.
- Prefill input: `real_len = capacity - capacity/8` (224 of 256, 3584 of 4096). The padded rows are random, not zero, so the check also proves padding does not advance the state.
- Reference: HF `Mamba2Mixer.torch_forward` (transformers 5.12.1, slow path, `chunk_size=32` so the 4096-row reference fits in memory; the HF chunk size does not change the math).
- Compile: the emitted graph compiled directly by `iree-compile`; wall time and peak RSS of that process, dispatch count and transient size from `--iree-scheduling-dump-statistics-format=json`.
- Error: max-abs over the live `y` rows, the final `h`, and the conv tail, after running the graph through the IREE shim (`examples/xla_ssm_probe.rs`).
- Run time: one invocation through the auxiliary ABI, first call included. Indicative only (no warmup, no repeats).
- Reproduce: `spike/openxla/ssm_lowering_measure.py` (see README).

## Measurements

Compile columns are `seconds / peak RSS MiB`. Error columns are max-abs `y`; the `h` and conv-tail errors are below 3e-7 and 2.2e-6 in every measured row. Transient is the device scratch IREE plans for one call.

### context_capacity 256

| form | ops | dispatches | llvm-cpu compile | rocm compile | transient MiB | err local-task | err hip | run local-task / hip (s) |
|------|----:|-----------:|-----------------:|-------------:|--------------:|---------------:|--------:|-------------------------:|
| chunked Q=64 | 157 | 33 | 0.6 / 174 | 0.8 / 210 | 21.8 | 5.2e-6 | 6.0e-6 | 0.012 / 0.008 |
| chunked Q=128 | 157 | 33 | 0.6 / 174 | 0.8 / 211 | 15.9 | 5.2e-6 | 6.0e-6 | 0.012 / 0.009 |
| chunked Q=256 | 157 | 31 | 0.6 / 175 | 0.8 / 214 | 26.4 | 5.2e-6 | 6.0e-6 | 0.015 / 0.009 |
| associative | 173 | 29 | 0.6 / 167 | 0.6 / 201 | 587.4 | 5.0e-6 | 6.0e-6 | 0.126 / 0.053 |
| sequential | 6476 | 783 | 11.8 / 248 | 12.4 / 307 | 11.6 | 5.2e-6 | 6.0e-6 | 0.026 / 0.010 |

### context_capacity 4096

| form | ops | dispatches | llvm-cpu compile | rocm compile | transient MiB | err local-task | err hip | run local-task / hip (s) |
|------|----:|-----------:|-----------------:|-------------:|--------------:|---------------:|--------:|-------------------------:|
| chunked Q=64 | 157 | 33 | 0.8 / 176 | 0.8 / 208 | 315.1 | 6.7e-6 | 6.0e-6 | 0.129 / 0.085 |
| chunked Q=128 | 157 | 33 | 0.6 / 174 | 0.8 / 209 | 241.9 | 6.7e-6 | 6.0e-6 | 0.125 / 0.088 |
| chunked Q=256 | 157 | 33 | 0.6 / 173 | 0.8 / 212 | 362.3 | 6.7e-6 | 6.0e-6 | 0.151 / 0.097 |
| associative | 213 | 37 | 0.6 / 167 | 0.6 / 201 | 9385.9 | 6.7e-6 | 6.0e-6 | 3.292 / 1.146 |
| sequential | 102476 | n/a | timeout > 1200 s / ~0.8 GiB at kill | timeout > 1200 s / ~0.8 GiB at kill | n/a | not run | not run | n/a |

## Decision

- Prefill form: chunked SSD. Its op and dispatch counts do not depend on `context_capacity`, it compiles in under a second on both targets at 4096, and its error sits at the fp32 noise floor of the HF slow path.
- `chunk_size = 128` (`SSM_DEFAULT_CHUNK_SIZE`). All three chunk sizes give the same error and the same op count. Q=128 has the smallest transient at 4096 (242 MiB, against 315 for Q=64, where the `[H, nc+1, nc+1]` carry matrix and the per-chunk states grow, and 362 for Q=256, where the `[nc, H, Q, Q]` decay matrices grow) and the best or near-best run time.
- Associative scan: rejected. Correct, but its `[T, H, P, N]` levels need 9.2 GiB of transient for one 130m layer at 4096, which does not fit a real model in 31 GiB of unified memory, and it is the slowest at run time.
- Sequential unroll: rejected. 41x the ops and 24x the dispatches of chunked at 256, and at 4096 it does not compile within 20 minutes on either target, against under a second for chunked SSD.
- f32 scan on the f16 path: kept. With `MLXCEL_XLA_PRECISION=f16` (in_proj, out_proj and the conv demoted to f16 inputs, the scan contractions kept f32 by `dot_general_keep_f32`), chunked Q=128 errors against HF fp32 are `y` 2.0e-3 / 1.9e-3 at 256 and 2.2e-3 / 2.1e-3 at 4096 (local-task / hip), `h` at most 6.0e-5, conv tail at most 7.5e-4. The conv-tail error is the f16 in_proj rounding alone, and the `y` error does not grow from 256 to 4096 rows, so the f32 recurrence adds no accumulated drift. A demoted-scan variant was not measured: the design calls for an f32 recurrence, and the measured f16-path error is already dominated by the projections, so there is no evidence that would justify dropping it.

## Acceptance results (tiny mixer, `spike/openxla/ssm_gate.sh`)

The gate runs every acceptance case on `local-task` and `hip` at capacity 256 with a small mixer that has `G = 2 < H = 4`, so the group broadcast is exercised. Max-abs error against HF fp32, tolerance 5e-5:

| case | y local-task | y hip | h (worst) | conv tail (worst) |
|------|-------------:|------:|----------:|------------------:|
| decode, B=1 | 3.0e-7 | 4.8e-7 | 3.0e-8 | 3.0e-7 |
| decode, B=3, linear biases | 4.8e-7 | 4.8e-7 | 1.2e-7 | 2.4e-7 |
| prefill, real_len 100 < 256 | 7.2e-7 | 7.2e-7 | 3.3e-9 | 1.8e-7 |
| prefill, real_len = 256 | 7.2e-7 | 8.3e-7 | 4.2e-9 | 1.8e-7 |
| prefill, real_len 2 < K-1 | 3.0e-7 | 6.0e-7 | 4.1e-10 | 3.0e-7 |
| prefill, real_len 0 | 0 | 0 | 0 | 0 |
| prefill, real_len 0 from a carried state | 0 | 0 | 0 | 0 |
| prefill, real_len 77 from a carried state, biases | 9.5e-7 | 8.3e-7 | 1.2e-6 | 3.6e-7 |
| prefill, real_len 200 from a carried state, chunk 64 (4 chunks) | 1.3e-6 | 1.1e-6 | 6.9e-7 | 3.6e-7 |
| prefill, real_len 100, dt clamped to [0.01, 0.05] | 6.3e-7 | 7.7e-7 | 2.9e-8 | 1.8e-7 |
| decode, B=2, dt clamped to [0.01, 0.05] | 4.8e-7 | 6.0e-7 | 6.0e-8 | 2.4e-7 |

The multi-chunk carried case is the one where the inter-chunk decay reaches `y`: with a zero `h0` and at most two chunks the state entering every chunk needs no decay, so only `h_T` would catch a wrong chunk-level decay matrix (zeroing it leaves `y` within 1e-6 on the other prefill cases but fails this one with `y` off by 1.05). The dt-clamp cases fail by 1.7e-2 / 1.9e-2 in `y` with the clamp removed; HF's default `time_step_limit` is `(0, inf)`, so no other case exercises it.

The carried-state cases have no HF prefill equivalent (HF prefill always starts from zero), so their reference is HF's own decode branch run token by token from the same `h0` and conv tail.

## Notes for #3338 and later units

- The probe signature is `emit_ssm_probe(c, hidden, t, mode)`: `SsmConfig` has no model width, so the probe takes `hidden` explicitly.
- `mamba2_mixer_prefill` uses `conv0` as the left context of both the conv and the tail slice, so a prefill that continues from a carried state is exact and `real_len = 0` returns `h0` and `conv0` unchanged. `conv1d_causal_prefill` and `conv1d_tail` keep their zero-padded fresh-sequence contract.
- On the f16 path the prefill conv uses `Builder::convolution`, so its operands and result are f16 before the f32 cast, while the decode step's conv is an f32 multiply-reduce. Switching the prefill to `convolution_f32_accumulate` (f16 operands, f32 result) does not compile: iree-compile rejects the depthwise (`feature_group_count = conv_dim`) mixed-type convolution with a `tensor.collapse_shape` type mismatch. If the prefill/decode conv rounding gap matters for #3338's f16 graphs, the fix is a K-tap shifted multiply-add in f32 rather than the convolution op.
- HF's cache keeps the last `K` pre-conv inputs (`[B, C, K]`); the emitter state keeps the last `K-1` (`[B, K-1, C]`), which is all the next step reads.

## Whole-model graphs (issue #3338)

`spike/openxla/ssm_model_check.py` runs the state-threaded token prefill of a whole checkpoint, loaded with the production config reader and weight loader, through the IREE shim (`examples/xla_ssm_model_check.rs`) and compares last-token logits with HF `Mamba2ForCausalLM` fp32. Each run checks three paths: one prefill of the whole prompt, the prompt split in two prefill calls that hand the returned state on, and the prompt fed token by token through the decode step (state in module globals). Tolerance 3e-2 max-abs and the same argmax.

| model | device | precision | whole | split | decode | argmax |
|-------|--------|-----------|------:|------:|-------:|--------|
| synthetic (2 layers, H=8, G=2, biased, untied), 40 tokens, capacity 128 | local-task | f32 | 1.7e-6 | 1.3e-6 | 1.7e-6 | same |
| same | hip | f32 | 1.8e-6 | 1.2e-6 | 1.0e-6 | same |
| `AntonV/mamba2-130m-hf` @ `05e8773f`, 200 tokens (two chunks), capacity 256 | local-task | f32 | 2.0e-4 | 1.7e-4 | 1.1e-4 | same |
| same | hip | f32 | 3.5e-4 | 3.9e-4 | 3.3e-4 | same |
| same | local-task | f16 | 4.3e-1 | 4.5e-1 | 3.7e-1 | same (top-5 same) |
| same | hip | f16 | 4.2e-1 | 4.4e-1 | 4.3e-1 | same (top-5 same) |

The f32 rows pass. The f16 rows (`MLXCEL_XLA_PRECISION=f16`: f16-resident projections and f16 contraction inputs, the scan and conv kept f32) miss the 3e-2 bar against HF fp32 by an order of magnitude, on logits spanning -3.4 to 16.7, while the argmax and top 5 match. Within f16, the paths agree far more closely than f16 agrees with fp32: whole prefill against decode differs by 6.6e-2 (local-task) and 4.2e-2 (hip), and whole against split by 3.8e-2 and 5.8e-2. The gap is projection rounding accumulated over 24 layers, not a prefill/decode mismatch. f16 is measured here, not gated; whether #3339 defaults Mamba2 to f16 on GPU should be decided on a token-level comparison.

The f16 drift is fully explained by projection rounding. Rounding every `nn.Linear` input and weight to f16 (f32 accumulate) inside HF's own fp32 forward reproduces it on the same 200 tokens: 0.44 max-abs with all projections, 0.39 with only `in_proj`, 0.026 with only `out_proj`, 0.010 with only the head; keeping the `dt` columns of `in_proj` in f32 still leaves 0.40, so the error enters through `x`, `B`, `C` and `z`, not the step size. Norms, softplus, the D skip and the residual stream are f32 in the graph on every precision path, so `residual_in_fp32` changes nothing there. In that simulation, 40 greedy tokens from five prompts (including "The capital of France is") match fp32 exactly. `hip` defaults to f16 (`default_precision`), which is the precision #3339's token-exact gate will run at unless it pins f32 the way MLA configs do in `effective_precision`.

The check runs the `InOut` projection layout by default (`--layout inout`), the layout `IreeLlama` always emits and uploads; `OutIn` gives the same numbers on both devices.

Compile time of one uncached `iree-compile` for mamba2-130m (24 layers), f32:

| target | capacity | prefill | decode |
|--------|---------:|--------:|-------:|
| llvm-cpu (local-task) | 256 | 2.5 s | 1.7 s |
| llvm-cpu (local-task) | 4096 | 2.6 s | 1.7 s |
| rocm gfx1151 (hip) | 256 | 2.5 s | 1.6 s |
| rocm gfx1151 (hip) | 4096 | 2.6 s | 1.6 s |

### Carry-over from #3337

- Dim cross-check: `Config::from_json` checks every SSM tensor of every layer (`in_proj` `[in_proj_dim, hidden]`, `out_proj`, `conv1d` `[conv_dim, 1, K]` or MLX `[conv_dim, K, 1]`, `dt_bias` / `A_log` / `D` `[H]`, the gated-norm weight `[d_inner]`, the embeddings and final norm, and `lm_head.weight` when the head is untied) against the safetensors headers before any graph is emitted, so a config cannot ask for state or graph shapes the checkpoint does not have. `tie_word_embeddings` follows the HF `Mamba2Config` default (false), so a config that omits it reads `lm_head.weight` and the check refuses a checkpoint without one.
- The check does not trust a header alone: every entry must occupy exactly `product(shape) * dtype` bytes inside the file's data section (as the loader's `SafeTensors::deserialize` requires), index shard names go through the loader's plain-file-name rule (`shard_path.rs`), and the per-layer state `H*P*N` may not exceed the layer's `in_proj` element count, since `H*P` and `G*N` are bounded separately but their product is not. `num_hidden_layers` is capped at 1024 at parse time for every config, dense included, because the mixer schedule is sized by it before any checkpoint is read.
- `real_len`: the runtime prefill already refuses a prompt over the capacity on the host (`prefill_padded`, and the shim rejects `real_len` outside `[0, capacity]`); the model-check runner refuses an empty or over-capacity prompt and out-of-vocabulary tokens before the call.
- Bounded carry: not needed yet. The chunk carry costs `H * nc^3` adds against `H * T * Q * (P + N)`-order within-chunk work; at the largest ladder capacity, 32768 (`nc = 256`), that is about 2% of the within-chunk work for mamba2-130m (P = 64, N = 128), and the crossover is near T = 185k to 230k depending on how the within-chunk ops are counted. Revisit if a context bucket beyond about 64k is enabled.
- f16 conv: the prefill conv is now K shifted f32 multiply-adds (the same arithmetic as the decode step) instead of `Builder::convolution`, so prefill and decode round the same way on the f16 path.


## Single-sequence runtime (issue #3339)

The shim now carries the state from `prefill.main` into `decode_step` (`@state_import`, once per request) and `MLXCEL_BACKEND=xla mlxcel generate` runs `AntonV/mamba2-130m-hf` @ `05e8773f`. Greedy ids for "The capital of France is", 40 tokens, compared with the HF fp32 oracle (`oracle_continuation.py`, which needed no change for Mamba2):

| device | precision | CLI (prefix prefill + decode) | `xla_oracle_check` (full prefill + decode) |
|--------|-----------|------------------------------:|-------------------------------------------:|
| hip | f16 (default) | 40/40 | 40/40 |
| hip | f32 | 40/40 | not run |
| local-task | f32 (default) | 40/40 | 40/40 |

A one-token prompt ("The", 10 tokens), which takes the state-reset path instead of a `real_len = 0` prefill, also matches the oracle on hip. The f16 drift measured above (0.42 max-abs on logits) did not move a greedy token here, so recurrent configs kept the per-device default precision rather than being pinned to f32 like MLA (superseded in #3340, below).

Refusals: a request refused in Rust or failed in the shim (including a failed state reset) drops the stored state, so a decode refuses until a prefill or reset succeeds. The KV-only entry points (ragged, slot, embeddings) refuse any recurrent state until #3340, and pure `mamba2` with `n_groups > 1` is refused. The CLI omits the `KV cache mode` banner for Mamba2 on xla.

## Per-slot state carry and serving (issue #3340)

The continuous-batching engine now carries each slot's Mamba2 state: the ragged decode takes and returns `[B, ...]` state, the shim keeps `sscache_b[]` per slot under the KV's `rg_valid` flag, and `mlxcel-server` serves `AntonV/mamba2-130m-hf` @ `05e8773f` on `hip`.

First measurement, before the precision pin:

| check | precision | result |
|-------|-----------|--------|
| `validate_arch.sh --batch 4 --requests 8 --maxcap 24` (structural, oracle, serve) | f16 (hip default then) | PASS |
| `xla_batch_bench`, oracle prompt, `--cancel 2` | f16 | PASS (2/2 cancelled) |
| `xla_batch_bench`, oracle prompt, `--buckets 256,512` | f16 | PASS |
| `xla_batch_bench`, B=8, 16 requests, 64-token prompt | f16 | PASS |
| `xla_batch_bench`, B=4, 8 requests, 64-token prompt | f16 | 7/8; request 6 differs from token 17 |
| same | f32 | PASS |
| server, 4 concurrent `/v1/completions` at temperature 0 vs `mlxcel generate` | f16 | 3/4 |
| same | f32 | 4/4 |

The two f16 differences are rounding between the batched (`[B, hidden]`) and single-sequence projections, not state handling: the same workloads are exact at f32. On the server prompt that differs ("In computer science, a linked list is"), the batched f16 stream equals the HF fp32 oracle and the f32 streams, and it is the single-sequence f16 decode that departs from the oracle after 16 tokens. The single-prompt check in #3339 did not catch this.

Decision: recurrent configs are now pinned to f32 on every device, like MLA, for both the single-sequence and the ragged bundles (`Config::pins_f32_precision`, `effective_precision` in `iree.rs`). An explicit `MLXCEL_XLA_PRECISION` still overrides the pin; f16 is not token-exact for recurrent models and is for measurement only. Re-run at the default precision (now f32) on `hip`:

| check | result |
|-------|--------|
| `mlxcel generate` 40 tokens vs HF fp32 oracle: "The capital of France is", "In computer science, a linked list is", "Once upon a time, in a small village by the sea,", "The three primary colors are", "Water boils at a temperature of" | 5/5 token-exact (and `xla_oracle_check` 5/5) |
| `validate_arch.sh --batch 4 --requests 8 --maxcap 24` | PASS (structural, token-exact, serve reference-exact; 123.7 tok/s batched vs 75.0 sequential) |
| `xla_batch_bench`, B=4, 8 requests, 64-token prompt | PASS (122.8 tok/s) |
| `xla_batch_bench`, oracle prompt, `--cancel 2` | PASS (2/2 cancelled; 122.5 tok/s) |
| `xla_batch_bench`, oracle prompt, `--buckets 256,512` | PASS (98.3 tok/s) |
| `xla_batch_bench`, B=8, 16 requests, 64-token prompt | PASS (108.7 tok/s) |
| server, 4 concurrent `/v1/completions` at temperature 0 vs `mlxcel generate` | 4/4 |

The pin costs throughput on this 130M model: the serve gate ran at 285.6 tok/s batched at f16 and 123.7 tok/s at f32.

## IREE-CUDA validation on GB10 (issue #3342)

Validation ran on `NVIDIA GB10` (`sm_121`, driver 580.178.04) from main at `fc10c852`, with IREE `3.12.0rc20260721` at `dc9601f` and `AntonV/mamba2-130m-hf` at `05e8773f`. Every GPU command ran through `gpu-lock run --tag xla-ssm`. Recurrent precision resolved to f32, matching the ROCm decision above.

The single-layer HF fp32 probe passed all four required boundaries at tolerance `5e-5`.

| case | rows / real length | compile s | run s | max-abs y | max-abs h | max-abs conv |
|------|-------------------:|----------:|------:|----------:|----------:|-------------:|
| decode step | 1 / 1 | 1.22 | 0.009 | 2.623e-6 | 2.384e-7 | 6.557e-7 |
| padded prefill | 256 / 224 | 1.82 | 0.009 | 2.503e-6 | 1.583e-7 | 5.960e-7 |
| full prefill | 256 / 256 | cached | 0.006 | 2.503e-6 | 1.118e-7 | 7.153e-7 |
| shorter than `K-1` | 256 / 2 | cached | 0.009 | 2.027e-6 | 1.118e-8 | 6.557e-7 |

The exact production StableHLO modules emitted at capacity 256 were recompiled uncached with `--iree-hal-dump-executable-sources-to`. The single-sequence decode and ragged decode compiles retained the production aggressive-fusion flag. None of the three dispatch dumps contains `iree_linalg_ext.scatter`.

| module | compile s | peak compiler RSS MiB | scatter count |
|--------|----------:|----------------------:|--------------:|
| prefill | 4.57 | 213.2 | 0 |
| decode | 3.18 | 214.9 | 0 |
| ragged decode B=4 | 4.72 | 185.1 | 0 |

`validate_arch.sh --batch 4 --requests 8 --maxcap 24` passed its structural, HF token-exact, and serve reference-exact gates. The CLI generated the required 40-token continuation at 140.70 tok/s and matched the HF fp32 oracle 40/40. The production continuous-batching runs remained reference-exact across slot recycling, cancellation, capacity routing, and both bundled batch widths.

| execution gate | result | decode throughput |
|----------------|--------|------------------:|
| CLI B=1, 40 tokens | HF token-exact 40/40 | 140.70 tok/s |
| B=4, 8 requests | reference-exact | 88.71 tok/s |
| B=4, cancel 2 | 2/2 cancelled and remaining streams reference-exact | 89.22 tok/s before cancellation pass |
| B=4, buckets 256 and 512 | both buckets routed and reference-exact | 77.00 tok/s |
| B=8, 16 requests | reference-exact | 81.36 tok/s |
| server, 4 concurrent `/v1/completions` | four 24-token streams equal their independent CLI references | 4/4 exact |

The server gate used four distinct prompts of 5, 8, 13, and 5 tokens with `--ctx-size 2048 --max-batch-size 4`. It disabled recurrent prefix caching as designed, compiled the 256 and 4096 capacity buckets, and loaded in 10.43 s. All responses finished by the requested length.

The existing chunked SSD lowering therefore needs no CUDA-specific change. This PR changes only the findings record, so it does not require another ROCm gate beyond the already recorded #3339 and #3340 runs.

## Mamba1 diagonal scan (issue #3348)

Mamba1 and Falcon-Mamba use the same f32 diagonal recurrence but do not use
Mamba2's SSD contraction. Prefill is partitioned at `chunk_size = 128` in
production. Each partition materializes at most `[128,D,N]` `log_a` and input
terms and carries only `[D,N]` between partitions, so the 4096-row capacity
never creates a `[4096,D,N]` value. Within a partition, a Hillis-Steele prefix
scan composes affine pairs `(a, u)` as `(a_r*a_l, u_r + a_r*u_l)` in
`ceil(log2(Q))` levels. This replaced an initial per-row unroll that emitted
62,156 lines / 5.35 MiB and did not compile inside a 180 s CPU budget at 4096.

The production-dimension (`D=1536`, `N=16`, `dt_rank=48`) capacity-4096 graph
is 3,116 lines / 320 KiB. Source and emitted-shape inspection find the chunk
shape `[128,1536,16]` and no `[4096,1536,16]` tensor. The structural regression
also caps the graph below 4,000 lines and 80 concatenations, so a per-row scan
or output assembly cannot silently return.

The independent reference is Transformers 5.12.1 on CPU (`torch==2.12.1+cpu`),
calling `MambaMixer.slow_forward` or `FalconMambaMixer.slow_forward` directly
with seeded fp32 weights. The XLA side ran through the real auxiliary ABI and
IREE `local-task` runtime. Tolerance is `5e-5`.

| case | rows / real length | compile s | run s | max-abs y | max-abs h | max-abs conv |
|------|-------------------:|----------:|------:|----------:|----------:|-------------:|
| Mamba1 padded prefill | 9 / 7 | 1.61 | <0.001 | 2.235e-8 | 9.313e-10 | 0 |
| Mamba1 full prefill (same compiled shape) | 9 / 9 | cached | 0.002 | 2.235e-8 | 1.863e-9 | 0 |
| Mamba1 decode, B=3 | 3 / 1 | 0.87 | <0.001 | 2.980e-8 | 5.960e-8 | 0 |
| Falcon-Mamba decode, B=3 | 3 / 1 | 1.01 | <0.001 | 5.960e-8 | 5.960e-8 | 0 |

At the real 130M mixer dimensions and capacity 4096 (`real_len=3584`), direct
`llvm-cpu` compilation completed in 10.64 s at 228.2 MiB peak compiler RSS.
The same graph through the IREE shim compiled in 9.96 s, ran on `local-task` in
0.862 s, and the whole process peaked at 331.1 MiB RSS. Against Transformers'
independent sequential Mamba slow path, max-abs errors were `y=3.427e-7`,
`h=1.246e-8`, and conv tail `0` (tolerance `5e-5`).

Whole-model CPU checks use the official
`state-spaces/mamba-130m-hf` revision
`1e76775f628fbf1350fbe4dbb3d971ba64af25a1` and a seeded two-layer
`FalconMambaForCausalLM` checkpoint. Each check compares whole prefill, split
prefill with carried state, and token-by-token decode against Transformers
5.12.1 fp32. All argmaxes match; the Mamba checkpoint's worst max-abs error is
`2.043e-3`, and Falcon-Mamba's is `4.768e-7` (whole-model tolerance `3e-2`).

Reproduce the padded Mamba1 row (after exporting the pinned IREE environment):

```bash
PY=/home/inureyes/Development/mlxcel/spike/openxla/.venv/bin/python
$PY spike/openxla/ssm_oracle.py --kind mamba1 --dims tiny \
  --emit-inputs /tmp/mamba1-prefill --mode prefill --capacity 9 \
  --real-len 7 --chunk-size 4
cargo run --features xla-iree --example xla_ssm_probe -- \
  --inputs /tmp/mamba1-prefill --device local-task --out /tmp/mamba1-out
$PY spike/openxla/ssm_oracle.py --check /tmp/mamba1-out
```

These are CPU execution results only. The required `hip` probe and whole-model
rows, CLI, server, cancellation, and slot-recycling evidence remain pending.

## IREE-Metal validation on macOS (issue #3343)

Validation ran on an Apple M1 Ultra (macOS 27.2) from main at `66bf600a` plus this change, with IREE `3.12.0rc20260721` at `dc9601f` and `AntonV/mamba2-130m-hf` at `05e8773f`. The oracle venv used plain `torch==2.12.1` with transformers 5.12.1, because the `+cpu` wheel pinned in `requirements.lock` does not exist for macOS arm64. `metal-spirv` cannot lower bf16, so every gate ran at f32 and at f16 (`MLXCEL_XLA_PRECISION=f16`).

### Root cause: `iree_linalg_ext.scan` on IREE-Metal

Before this change the production chunked prefill failed on `metal` at f32 while `local-task` passed on the same inputs: `y` was NaN and `h_T` was off by 0.74 against a reference maximum of 0.10 on the padded case. The associative and sequential forms passed on `metal`, and so did the decode step.

Running the probe's StableHLO through `iree-run-module` on both devices and comparing intermediates puts the first divergence at the first `stablehlo.reduce_window`, the per-chunk prefix sum of `dt A`. Its input matches `local-task` to 2.5e-7 and its output is off by 1.4, and every value downstream inherits that. IREE rewrites a left-padded prefix-sum `reduce_window` into `iree_linalg_ext.scan`, and the Metal target returns values unrelated to the input for that op on any tensor of rank 2 or more. A standalone module with one such `reduce_window` reproduces it without mlxcel: rank 1 is correct at widths 8 and 128, and `[3,3]`, `[128,4]`, `[4,128]`, `[2,128,4]`, `[2,4,128]` and `[4,3,3]` are wrong along every axis (max-abs error 1.5 to 28 on unit-normal input). The SPIR-V IREE emits for the `[3,3]` dispatch looks correct; it binds the input at 0 and the output at 2 and leaves the accumulator binding 1 unused. Which later stage breaks it (SPIRV-Cross, the argument-buffer binding, or the Metal compiler) was not determined.

The `-inf` mask in `exp_segsum` was the first suspect and is not the cause. Replacing `-inf` with a large finite value, or taking `exp` before the mask, left the Metal error unchanged to four digits, and the fixed graph still carries the `-inf` select.

### Fix

`ssm_scan.rs` no longer emits `reduce_window`. Both prefix sums of the chunked scan, the per-chunk `acum` and the masked segment sum inside `exp_segsum`, are built by `prefix_add`: `ceil(log2(len))` levels of `slice`, `pad` and `add` in f32 (7 levels at `Q = 128`). The masked-rows structure of `exp_segsum` is unchanged, so near-diagonal decays still carry no cancellation error. `Builder::reduce_window_prefix_add` had no other caller and was removed.

The form is device-agnostic, so the emitted StableHLO changes on every backend, not only on Metal. At the real mixer dimensions and capacity 256 the prefill probe goes from 191 to 237 lines: the 3 `reduce_window` ops (7, 7 and 2 levels) become 16 levels of `slice`, `pad` and `add`; nothing else moves, and the decode graphs are byte-identical. The summation is pairwise instead of a sequential fold, so prefill results move in the last bits. On `local-task` at f32 the output changes by at most 7.2e-7 (`y`) and 4.3e-7 (`h`) across the four cases below, the decode and `K-1` cases are bitwise identical, and the error against HF stays in the same order (3.34e-6 before, 3.58e-6 after on `y`). The `nemotron_h` and `falcon_h1` prefill goldens were regenerated because those hybrids share the scan; neither hybrid was executed here, and the Mamba1 goldens are unchanged. The `local-task` prefill probe run time at capacity 256 went from 0.016 to 0.020 s before to 0.023 to 0.025 s after. ROCm and CUDA were not re-run on this host.

### Single-layer probe

Real `mamba2-130m` mixer dimensions against the HF fp32 oracle, tolerance `5e-5`. Compile times are uncached; the three prefill cases share one compiled graph.

| case | rows / real length | device | precision | compile s | run s | max-abs y | max-abs h | max-abs conv |
|------|-------------------:|--------|-----------|----------:|------:|----------:|----------:|-------------:|
| decode step | 1 / 1 | metal | f32 | 0.89 | 0.013 | 1.431e-6 | 2.027e-6 | 3.576e-7 |
| padded prefill, before the fix | 256 / 224 | metal | f32 | 4.83 | 0.227 | NaN | 7.422e-1 | 0 |
| padded prefill | 256 / 224 | metal | f32 | 5.17 | 0.192 | 1.431e-6 | 5.662e-7 | 0 |
| full prefill, before the fix | 256 / 256 | metal | f32 | cached | 0.220 | NaN | 8.108e-1 | 0 |
| full prefill | 256 / 256 | metal | f32 | cached | 0.195 | 1.431e-6 | 3.465e-7 | 0 |
| shorter than `K-1`, before the fix | 256 / 2 | metal | f32 | cached | 0.236 | 7.257e-3 | 1.145e-2 | 0 |
| shorter than `K-1` | 256 / 2 | metal | f32 | cached | 0.196 | 8.345e-7 | 1.676e-8 | 0 |
| long prefill | 4096 / 3584 | metal | f32 | 5.38 | 0.336 | 1.490e-6 | 2.123e-7 | 0 |
| decode step | 1 / 1 | metal | f16 | 0.93 | 0.013 | 8.343e-4 | 1.559e-4 | 6.096e-4 |
| padded prefill, before the fix | 256 / 224 | metal | f16 | 4.84 | 0.210 | NaN | NaN | 6.557e-4 |
| full prefill, before the fix | 256 / 256 | metal | f16 | cached | 0.204 | 3.311 | 8.674e28 | 6.317e-4 |
| padded prefill | 256 / 224 | metal | f16 | 5.34 | 0.194 | 1.511e-3 | 2.684e-5 | 6.557e-4 |
| full prefill | 256 / 256 | metal | f16 | cached | 0.198 | 1.511e-3 | 2.347e-5 | 6.317e-4 |
| shorter than `K-1` | 256 / 2 | metal | f16 | cached | 0.203 | 7.685e-4 | 9.151e-6 | 6.514e-4 |
| long prefill | 4096 / 3584 | metal | f16 | 5.56 | 0.341 | 1.593e-3 | 3.846e-5 | 7.537e-4 |
| padded prefill, before the fix | 256 / 224 | local-task | f32 | cached | 0.020 | 3.338e-6 | 1.602e-7 | 0 |
| padded prefill | 256 / 224 | local-task | f32 | 1.44 | 0.023 | 3.576e-6 | 1.695e-7 | 0 |
| padded prefill | 256 / 224 | local-task | f16 | 1.13 | 0.019 | 1.511e-3 | 2.680e-5 | 6.562e-4 |

All f32 rows on `metal` pass after the fix. The f16 rows are above the f32 tolerance by design (f16 projections around an f32 scan); the fixed `metal` numbers are within 1% of the `local-task` f16 numbers on every case (for example `y` 7.685e-4 against 7.653e-4 on the `K-1` case) and carry no NaN.

`spike/openxla/ssm_gate.sh OUT local-task metal` (tiny mixer, 11 cases) at f32: `local-task` 11/11 before and after, `metal` 6/11 before (five of the six prefill cases with real rows failed, up to 1.97 on `y`) and 11/11 after, worst `y` 2.80e-6 and worst `h` 1.43e-6. At f16 the script reports FAIL on both devices because it applies the f32 tolerance; after the fix the worst `metal` errors are `y` 1.85e-3 and `h` 2.52e-5, matching `local-task` (1.85e-3 and 2.49e-5), against `h` errors up to 1.1e6 before.

### f32 scan on the f16 path

The capacity-256 probe emitted with `MLXCEL_XLA_PRECISION=f16` has `xf16` operands on exactly two contractions, `in_proj` (`256x768xf16` by `3352x768xf16`) and `out_proj` (`256x1536xf16` by `768x1536xf16`). The five scan contractions are f32 on both operands: `C B^T` (`2x128x1x128xf32`), the intra-chunk output (`2x24x128x128xf32` by `2x128x24x64xf32`), the chunk end states (`2x128x24x64xf32` by `2x128x24x128xf32`), the chunk carry (`24x3x3xf32` by `3x24x8192xf32`) and the off-diagonal output (`2x128x24x128xf32` by `2x24x64x128xf32`). All 16 prefix-sum adds are on `2x128x24xf32`, `2x24x128x128xf32` or `24x3x3xf32`. The production prefill graph that the f16 model gates compiled has 49 contractions with f16 operands (two projections per layer and the head), 120 f32-only contractions (five per layer), 384 f32 prefix-sum adds, and no `reduce_window`.

Recurrent configs pin f32 (`Config::pins_f32_precision`), and `metal` follows it: with `MLXCEL_XLA_PRECISION` unset the emitted prefill and decode graphs contain no `xf16`. Setting it to `f16` takes effect, as counted above.

### Model gates

Uncached `iree-compile` of the production graphs for `metal` (24 layers):

| module | f32 compile s | f16 compile s | peak compiler RSS MiB |
|--------|--------------:|--------------:|----------------------:|
| prefill, capacity 256 | 9.41 | 9.24 | 214 |
| prefill, capacity 4096 | 9.69 | 9.69 | 225 |
| decode (aggressive fusion) | 3.46 | 3.52 | 179 |
| ragged decode B=4 | 7.04 | 7.15 | 173 |

At f16 the server loaded both capacity buckets (256 and 4096) uncached in 18.6 s.

| gate | f32 | f16 |
|------|-----|-----|
| `validate_arch.sh --batch 4 --requests 8 --maxcap 24` | exit 0: structural, HF token-exact, serve reference-exact | exit 0 with `--skip-structural` (the goldens are f32 graphs): HF token-exact, serve reference-exact |
| B=4 batch bench inside it, 8 requests | 16.60 tok/s batched, 14.93 tok/s sequential baseline | 17.01 tok/s batched, 11.16 tok/s sequential baseline |
| `xla_oracle_check`, 40 tokens, five prompts | 5/5 token-exact | 4/5 token-exact, 1 near-tie |
| `mlxcel generate -n 40`, five prompts, B=1 | 5/5 token-exact, 49.3 to 53.9 tok/s | 4/5 token-exact, 1 near-tie, 53.9 to 56.6 tok/s |
| server, 4 concurrent `/v1/completions`, 24 tokens, temperature 0 | 4/4 equal their CLI streams and the oracle | 3/4 equal their CLI streams; 4/4 token-exact against the oracle |

The five prompts are the #3340 set: "The capital of France is", "In computer science, a linked list is", "Once upon a time, in a small village by the sea,", "The three primary colors are", "Water boils at a temperature of". The server ran with `--ctx-size 2048 --max-batch-size 4` on the first four (5, 8, 13 and 5 prompt tokens) and every response finished by length.

There is one f16 divergence from the oracle, and it is a near-tie. On "In computer science, a linked list is" the single-sequence f16 stream (`mlxcel generate` and `xla_oracle_check`) leaves the oracle at token 14: the oracle picks id 187 (a newline) and the stream picks the runner-up id 380, where the oracle's top-2 logit gap is 0.004593, below the 0.01 tolerance. The batched f16 stream for the same prompt (server) follows the oracle for all 24 tokens, which is why that one server stream differs from its CLI stream. This is the same prompt and the same batched versus single-sequence f16 rounding that #3340 recorded on `hip`; at f32 both paths are exact. The smallest top-2 gaps of the other four oracles over 40 tokens are 0.047, 0.057, 0.100 and 0.034, and no f16 stream diverged on them.

The gap came from the oracle JSON, and this verdict used the rule of that time, which looked at the oracle's margin only. Since issue #4248 a near-tie also needs the stream's own margin and the same two candidates, with a threshold of 0.05 on both sides, so `near_tie_check.py` needs the stream as an `xla_traj_dump` JSON.

Reproduce (after `eval "$(scripts/iree/setup-macos.sh --env)"`):

```bash
PY=spike/openxla/.venv/bin/python
M=models/hf/mamba2-130m
cargo build --release --features xla-iree --bin mlxcel --bin mlxcel-server \
  --example xla_ssm_probe --example xla_oracle_check --example xla_batch_bench --example xla_traj_dump

# probe, one case (set MLXCEL_XLA_PRECISION=f16 for the f16 rows)
$PY spike/openxla/ssm_oracle.py --emit-inputs out/padded/inputs --dims mamba2-130m \
  --mode prefill --capacity 256 --real-len 224
target/release/examples/xla_ssm_probe --inputs out/padded/inputs --device metal --out out/padded/metal
$PY spike/openxla/ssm_oracle.py --check out/padded/metal
spike/openxla/ssm_gate.sh out/gate local-task metal

# model gates
MLXCEL_XLA_PRECISION=f32 scripts/xla/validate_arch.sh --model $M --device metal --batch 4 --requests 8 --maxcap 24
MLXCEL_XLA_PRECISION=f16 scripts/xla/validate_arch.sh --model $M --device metal --batch 4 --requests 8 --maxcap 24 --skip-structural

# near-tie rule on one f16 stream
$PY spike/openxla/oracle_continuation.py --model $M --out out/oracle.json \
  --prompt "In computer science, a linked list is" --max-new 40
MLXCEL_XLA_PRECISION=f16 target/release/examples/xla_oracle_check --model $M --oracle out/oracle.json --device metal
MLXCEL_XLA_PRECISION=f16 MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=metal target/release/mlxcel generate \
  -m $M -p "In computer science, a linked list is" -n 40 > out/cli.txt
# exact or not; text carries no logits, so a divergence here is not judged
$PY spike/openxla/near_tie_check.py --oracle out/oracle.json --model $M --text-file out/cli.txt --mlxcel-cli
MLXCEL_XLA_PRECISION=f16 target/release/examples/xla_traj_dump --model $M --device metal \
  --prompt "In computer science, a linked list is" --max-new 40 --out out/f16.json
$PY spike/openxla/near_tie_check.py --oracle out/oracle.json --ids-json out/f16.json
```

## CUDA and ROCm re-validation of the shifted-add prefix sum (PR #3434)

The #3343 fix changes the prefill graph on every backend, so the CUDA and ROCm gates were re-run at PR head `f3c771e3` (merge-base `66bf600a`), both with IREE `3.12.0rc20260721` at `dc9601f`, oracle venv torch 2.12.1+cpu and transformers 5.12.1, and the default precision (the recurrent pin resolves f32). Checkpoints: `AntonV/mamba2-130m-hf` @ `05e8773f`, `nvidia/Nemotron-H-4B-Base-8K` @ `faba3b73`, `tiiuae/Falcon-H1-Tiny-90M-Instruct` @ `e6389502`. Every gate passed and matched the earlier records; there is no divergence to report. Full tables are in the PR comments ([ROCm](https://github.com/lablup/mlxcel/pull/3434#issuecomment-7179065910), [CUDA](https://github.com/lablup/mlxcel/pull/3434#issuecomment-7196616607)).

| model | gate | `cuda` (GB10, sm_121) | `hip` (gfx1151) |
|-------|------|-----------------------|-----------------|
| Mamba2 130M | `ssm_gate.sh` (tiny mixer, 11 cases) | 11/11, worst `y` 1.24e-6, `h` 1.19e-6 | 11/11, worst `y` 1.43e-6, `h` 1.19e-6 |
| | real-dimension probe (four cases) | `y` identical to the #3342 table; `h` moves in the last bits (padded 1.58e-7 to 3.95e-7) | not run separately (covered by the gate and the model checks) |
| | `validate_arch.sh --batch 4 --requests 8 --maxcap 24` | exit 0 (90.62 tok/s batched) | exit 0 (125.9 tok/s batched) |
| | CLI 40 tokens vs HF fp32 oracle | 40/40 | 5/5 prompts token-exact |
| | `xla_batch_bench` (cancel, buckets, B=8 rows of #3340) | not run | all PASS |
| | server, 4 concurrent `/v1/completions` | 8/8 equal CLI (non-streaming and SSE) | 4/4 equal CLI |
| Nemotron-H 4B | oracle check, batch bench, CLI, server | 40/40, reference-exact, 40/40, 8/8 | `validate_arch.sh` exit 0 (40/40), CLI 40/40, server 4/4 |
| Falcon-H1 Tiny 90M | `xla_falcon_h1`, `falcon_h1_cli_server_check.py` | 2/2, 40/40 and 8/8 | 2/2, 40/40 and 8/8 |

Prefill cost at capacity 4096 (real_len 3584, f32, fresh cache per arm):

| backend | measurement | before `66bf600a` | after `f3c771e3` |
|---------|-------------|------------------:|-----------------:|
| `cuda` | single-layer probe, warm run (median) | 0.073 s | 0.089 s (+22%) |
| `cuda` | single-layer probe, uncached compile | 1.59 to 1.70 s | 1.62 to 2.14 s (within noise) |
| `cuda` | same probe, before arm at main `d43915fa`, warm run (median) | 0.076 s | 0.096 s (+26%) |
| `cuda` | same probe, before arm at main `d43915fa`, uncached compile | 1.51 to 1.67 s | 1.75 to 1.88 s |
| `hip` | single-layer probe run | 0.089 to 0.092 s | 0.094 to 0.096 s (+4%) |
| `hip` | whole-model 3584-token prefill | 3.514 to 3.520 s (1019 tok/s) | 3.626 to 3.645 s (986 tok/s, +3.2%) |
| `hip` | whole-model uncached prefill compile | 2.52 s | 3.51 s |

Correctness is unchanged on both backends: the probe error against HF is identical, the two `hip` arms differ by at most 1.07e-4 on last-token logits with the same argmax, and decode logits are bitwise identical. The extra shifted-add passes over `[nc,H,q,q]` cost about 22 to 26% of a single SSM layer's prefill on CUDA (the main `d43915fa` rows were run after the merge-base pair; the Mamba2 scan and the probe are unchanged between the two bases, and the review's estimate of up to 7x the memory traffic on those passes does not show up as 7x wall time) and about 3% of a whole-model prefill on ROCm; decode is unaffected. The device-agnostic form is kept. If prefill throughput on CUDA becomes a target, gating the shifted-add form to `metal` and restoring `reduce_window` elsewhere is the known alternative.

## Phase 3 hybrids on IREE-CUDA (issue #3350)

Host `NVIDIA GB10` (`sm_121`, driver 580.178.04), main `4d09a1bd`, IREE `3.12.0rc20260721`, oracle venv torch 2.12.1+cpu and transformers 5.12.1, default precision (the recurrent pin resolves f32 for every family here). Each family ran `gpu-lock run --tag xla-ssm -- scripts/xla/validate_arch.sh --model <dir> --device cuda --batch 4 --requests 8 --maxcap 24` with a fresh `MLXCEL_CACHE_DIR`, so every module compiled uncached. Oracles: the HF fp32 continuations recorded by #3344, #3346 and #3349, the MLX eager oracle recorded by #3347 for Plamo2 (`--oracle`), and a fresh HF fp32 continuation for `mamba-130m-hf`. A wrapper around `iree-compile` added `--iree-hal-dump-executable-sources-to` to each production compile (flags otherwise unchanged).

| family | checkpoint | structural | token-exact (40) | serve reference-exact | B=1 tok/s | B=4 tok/s | scatter in dumps | peak RSS GiB | wall |
|--------|------------|------------|------------------|-----------------------|----------:|----------:|-----------------:|-------------:|-----:|
| Mamba1 | `state-spaces/mamba-130m-hf` | PASS | PASS | PASS | 47.2 | 56.3 | 0 of 6 modules | 1.1 | 2:24 |
| Nemotron-H | `nvidia/Nemotron-H-4B-Base-8K` @ `faba3b73` | PASS | PASS | PASS | 5.8 | 4.8 | 0 of 6 | 6.9 | 2:38 |
| Falcon-H1 | `tiiuae/Falcon-H1-Tiny-90M-Instruct` @ `e6389502` | PASS | PASS | PASS | 65.5 | 94.6 | 0 of 6 | 0.4 | 1:14 |
| Plamo2 | `pfnet/plamo-2-1b` @ `92c75fd6` | PASS | PASS (MLX oracle) | PASS | 19.8 | 16.2 | 0 of 6 | 4.3 | 1:19 |
| Jamba | `ai21labs/AI21-Jamba-Reasoning-3B` @ `75243704` | PASS | PASS | PASS | 6.5 | 5.4 | 0 of 6 | 4.8 | 2:45 |

B=1 is the bench's sequential single-sequence baseline and B=4 its batched rate, both generation only over the same 8 requests (170 tokens). Peak RSS is the largest process of the run (`/usr/bin/time -v`). Wall is the whole script, including the structural cargo test and the oracle.

Uncached compile time per module at capacity 256 (seconds, from the dump timestamps, so it includes the dump overhead):

| family | prefill | decode | prefill_logits | decode_ragged_logits B=4 |
|--------|--------:|-------:|---------------:|-------------------------:|
| Mamba1 | 4.6 to 5.8 | 2.6 to 2.8 | 4.8 | 3.5 |
| Nemotron-H | 6.6 to 6.8 | 4.2 to 4.5 | 6.4 | 6.7 |
| Falcon-H1 | 8.4 | 7.1 to 7.2 | 8.3 | 11.6 |
| Plamo2 | 4.7 to 4.8 | 4.2 to 4.3 | 4.6 | 5.1 |
| Jamba | 8.2 to 8.5 | 5.4 to 5.6 | 7.7 | 7.2 |

No lowering fix was needed. Batching does not pay on the three larger f32 models (Nemotron-H 4B, Plamo2 1B, Jamba 3B run at 0.8x the sequential rate), and Nemotron-H 4B and Jamba 3B decode far below the GB10 bandwidth bound for their f32 weights; neither is a gate here.

Nemotron-3-Nano-30B-A3B (`nvidia-nemotron-3-nano-30b-a3b-4bit`) was not run. Its f32 weights at load are 117.6 GiB, 111 GiB of them the MoE expert bank, which is f32-resident at every precision (`take_moe_weights`) and excluded from the packed path (`supports_packed_quant`), against 110 GiB available on GB10. The packed expert bank is #3585; the 30B gates follow it, with mlxcel's MLX eager model as the approved oracle in place of the f32 one that does not fit.

## Packed MoE expert bank on IREE-CUDA (issue #3585)

Host `NVIDIA GB10` (`sm_121`, driver 580.178.04), branch at `c7e4e97d`, IREE `3.12.0rc20260721`. Every GPU command ran under `gpu-lock`; every module compiled uncached into a fresh `MLXCEL_CACHE_DIR`.

### Design

The MoE expert bank of an MLX affine-quantized checkpoint stays packed on the device (`ui32` weights plus the checkpoint's f16 or bf16 scales and biases) and is dequantized in the graph. Decode graphs (single sequence, uniform batch, ragged) gather the top-k selected experts' rows and dequantize only those. Prefill graphs run the masked-dense combine over the bank in expert chunks (`MLXCEL_XLA_MOE_PREFILL_CHUNK`, default a 512 MiB f32 transient budget, 12 experts per chunk for the 30B at capacity 256). The gate is `MLXCEL_XLA_QUANT_EXPERTS` (default packed off Metal, `dequant` restores the f32 bank), resolved once by both loaders and mirrored by the emitter and the weight specs.

Prefill form. A gather-based prefill at capacity 256 would dequantize 256 x 6 expert slices per projection (about 61 GB of f32 per layer for the 30B), so prefill keeps the masked-dense form and bounds memory by chunking. Measured on a one-layer 30B-dims probe (n = 256, relu2): compile 2.81 s, run 1.79 s, device peak 1.84 GB (0.73 GB of it inputs) against about 5 GiB for one layer's whole f32 bank. The cost is compute: every one of the 128 experts runs over all 256 static positions, so a full-model prefill takes about 17.5 s at capacity 256 whatever the prompt length (CLI: wall minus load minus decode; teacher-forcing probe: 8 ragged slot prefills plus 6 decode steps in 142 s). The cost scales with the static capacity; at the server's 4096 bucket it would be roughly 16 times larger (extrapolated, not measured).

### Signed i32 reductions on CUDA (fixed here)

The first 30B decode probe hung on CUDA and ran on `local-task`. `compute-sanitizer` showed the expert gather reading 397,312 bytes before its allocation: the routing ids were `-1`. The grouped sigmoid router's first-index argmax reduced `select(mask, iota, i32::MAX)` with a signed `minimum`. On this IREE build, a minimal `stablehlo.reduce` over `[1, w]` i32 rows of `5, 6, ...` returns 5 for `w = 16` and `-1` for `w = 32, 64, 128` (f32 and ui32 `minimum` are correct at every width). A signed `maximum` with init `i32::MIN` over negative rows returns 0. The warp reduction pads with the unsigned identity once a row reaches 32 lanes. On main this made every Nemotron-H router with 32 or more experts pick expert `-1` on CUDA: a silently dropped pick on the dense path. The argmax now reduces the non-negative reversed rank `E - i` with `maximum` and init 0, which is exact under either identity. This changes the emitted sigmoid-router graph for every Nemotron-H MoE config, packed or not; no registered golden contained it, and the 8-expert fixtures below do not reach 32 lanes, so only the 30B exercises the fixed case. After the fix the 30B-dims decode probe matches `local-task` to 8.1e-6 (output scale 7.2).

### Fixtures

`spike/openxla/packed_moe_fixture.py` widens the seeded Jamba (softmax router, SwiGLU experts) and Nemotron-H (grouped sigmoid router, relu2 experts plus a shared expert) MoE fixtures to hidden 64, quantizes every routed and shared expert to MLX affine 4-bit (group 64, f16 scales), and writes an HF fp32 oracle over the exact dequantized weights. `scripts/xla/validate_arch.sh --device cuda --batch 4 --requests 8 --maxcap 24 --oracle <fixture oracle>`:

| fixture | `MLXCEL_XLA_QUANT_EXPERTS` | structural | token-exact (12) | serve reference-exact | B=1 tok/s | B=4 tok/s |
|---------|-----------|------------|------------------|-----------------------|----------:|----------:|
| Nemotron-H MoE q4 | packed | PASS | PASS | PASS | 800.3 | 870.6 |
| Nemotron-H MoE q4 | dequant | PASS | PASS | PASS | 1033.7 | 719.1 |
| Jamba MoE q4 | packed | PASS | PASS | PASS | 886.4 | 818.4 |
| Jamba MoE q4 | dequant | PASS | PASS | PASS | 776.0 | 579.5 |

The same four pass token-exact on `local-task` (Nemotron-H rerun after the routing change below), and the packed runs pass the serve gate there too (3895.9 and 6231.4 tok/s at B=4). Every packed compile carries `ui32` arguments; no dequant compile does. With `MLXCEL_XLA_MOE_PREFILL_CHUNK=3` (three chunks over 8 experts) the packed Nemotron-H fixture passes token-exact and serve on CUDA (B=4 756.1 tok/s), the only independent-oracle evidence for multi-chunk accumulation. The packed Jamba fixture's four production modules have no `iree_linalg_ext.scatter` in their dumps. Regressions with the path inert (no quantized MoE bank): `jamba-moe-tiny` (f32) and `AI21-Jamba-Reasoning-3B` (`num_experts = 1`) pass all three gates on CUDA; Jamba-3B runs at 6.5 tok/s B=1 and 5.4 tok/s B=4, the #3350 rates.

### Nemotron-3-Nano-30B-A3B 4-bit

Oracle: mlxcel's MLX eager model on CUDA (`--features cuda` release build, `Runtime device: NVIDIA GPU (CUDA)`), `generate -p 'The capital of France is' -n 40 --temp 0 --no-chat-template`, run to exit before any XLA run. Greedy generation stops at EOS after 16 tokens, so the oracle holds 16. This gate is mlxcel XLA against mlxcel MLX on the same 4-bit checkpoint, not an independent reference.

- Fit: 23,758,109,952 bytes uploaded (585 tensors) against 117.6 GiB for the f32 bank load. Host RSS peak 6.0 GB; system `MemAvailable` fell from 116.1 GB to a minimum of 90.1 GB across the batch bench and the CLI run (GB10 memory is unified).
- Token-exact: MISMATCH at index 5 (first 5 tokens equal). Teacher-forced to that step, MLX's bf16 logits tie exactly (3403 and 34315 both 24.375, margin 0.0, lower id wins); XLA picks 34315 over 3403 by 0.1007 on the decode path and 0.1007 on the prefill path. At that magnitude MLX's logits sit on a 0.125 grid, so the XLA margin is below MLX's resolution. Margins at steps 0 to 6 (MLX / XLA): 4.375 / 3.909, 0.625 / 0.651, 0.250 / 0.078, 3.000 / 2.980, 5.625 / 5.304, 0.000 / 0.101, 1.750 / 1.570, with the same top-1 except at step 5. XLA's prefill and decode paths agree to about 5e-5 at every step.
- Serve reference-exact (`xla_batch_bench --batch 4 --requests 8 --maxcap 24`): PASS, 170 tokens, 0.94 tok/s sequential and 0.96 tok/s batched, both dominated by prefill: derived from the prefill time above, about 140 s of the roughly 177 s of generation are the 8 prefills.
- CLI B=1, the task's command with the default request-sized capacity (it resolves to 256 for 5 + 40 tokens): ids equal the `xla_oracle_check` stream (diverging from the oracle at index 5 as above); 40 tokens of decode in 11.32 s, 3.54 tok/s (MLX on CUDA: 7.40 tok/s); wall 83 s, of which 54.2 s load (42.2 s compile). A second run pinned with `MLXCEL_XLA_CONTEXT_CAPACITY=256` gave the same ids and 3.56 tok/s.
- Uncached compile at capacity 256 (seconds, from dump timestamps): prefill 29.0, decode about 10.5, prefill_logits 26.9, decode_ragged_logits B=4 about 20. Weight upload about 11.6 s from the NFS-backed store.
- Scatter: 0 of 6 production modules (prefill, decode, prefill_logits, decode_ragged_logits B=4, and the CLI's prefill and decode) contain `iree_linalg_ext.scatter` in the executable-source dumps.

Throughput cause. In the production dumps the decode dequant does not fuse into the expert matvec: the gathered `[6, 623616]` words are unpacked (`3741696x8`) and scaled (`467712x64`) in separate elementwise dispatches that materialize the f32 `[6, 1856, 2688]` slice before `matvec_like_6x2688x1856`, and the shared expert is dequantized whole every step. Prefill does the same per chunk before `batch_matmul_12x256x2688x1856`. This is the dequant-then-matmul fusion gap recorded for the dense packed path (#574); a fused quantized matmul in IREE is the lever, not the emitter. No compile flag was tried beyond the production set.

Reproduce (paths are this host's):

```bash
eval "$(scripts/iree/setup-cuda.sh --env)"
M=models/nvidia-nemotron-3-nano-30b-a3b-4bit
O=nano30b-mlx-oracle.json   # mlxcel MLX on CUDA, see above
gpu-lock run --tag x -- target/release/examples/xla_oracle_check --model $M --oracle $O --device cuda
gpu-lock run --tag x -- target/release/examples/xla_batch_bench --model $M --prompts $O --device cuda --batch 4 --requests 8 --maxcap 24
```

## Gated delta-rule primitive (issue #3352)

Scope: the matrix-valued delta-rule recurrence that Qwen3-Next / Qwen3.5 (GatedDeltaNet) and Kimi-Linear (KDA) use in place of the selective scan (`src/lib/mlxcel-xla/src/emitter/delta.rs`, `delta_chunk.rs`), its one-layer probe (`emit_delta_probe`, `examples/xla_ssm_probe.rs --kernel delta`, `delta_oracle.py`, `delta_gate.sh`), and this record. Model wiring is #3353/#3354.

### Design

The one-step form follows HF `torch_recurrent_gated_delta_rule` in f32: optional per-head L2 norm on `q`/`k`, `q *= 1/sqrt(Dk)`, `S = S * exp(g)`, `kv = k^T S`, `delta = (v - kv) * beta`, `S += k outer delta`, `o = q^T S`. The state layout is `[Hv, Dk, Dv]` (key-major, the design record's order), so every contraction is `dot_general_keep_f32` and the recurrence stays f32 on any graph precision.

The whole-prompt form is the chunked delta rule at `chunk = 64`, mirroring HF `torch_chunk_gated_delta_rule` and MLX `gated_delta_chunked`. Chunks are batched: `[T,Hv,*] -> [chunks,Hv,64,*]`, the inclusive log-gate cumsum is `prefix_add` (the same shifted-add form the Mamba2 scan uses, no `reduce_window`), and `(I + T) [Wv | R] = [beta*V | beta*gamma*K]` is solved by a fixed 64-step forward substitution vectorized over chunks and heads (row `r` is finished, then its strictly-lower column is removed from every later row). The inter-chunk state is a sequential `T/64` scan, `S' = exp(L_last) S + kd^T v_new` with `kd = k * exp(L_last - L)`. Padded rows (`t >= real_len`, and the zero tail to a whole chunk) get `g = 0`, `beta = 0`, and zero activations, so they never advance the state. The gate modes differ only in the gate shape and the decay broadcast: `Scalar` (`g [.., Hv]`, one log-decay per head) multiplies the whole `Dk x Dv` slab, `PerChannel` (`g [.., Hv, Dk]`) multiplies each key-channel row. For the per-channel mode the intra-chunk matrix is `sum_d exp(L_r,d - L_j,d) k_r,d k_j,d`, built from a `[chunks,Hv,64,64,Dk]` ratio tensor; that tensor is the memory lever to watch when #3353/#3354 emit it at production `Dk`.

The probe's auxiliary module carries one unused `[1]` resident weight (`delta.unit`) because the probe ABI requires at least one; the primitive itself is weightless.

### Lowering at context_capacity 256 and 4096

Tiny probe dims (`Hk 2`, `Hv 4`, `Dk 8`, `Dv 8`), `real_len = capacity - capacity/8`. Compile columns are the emitted graph compiled directly by `iree-compile` (`seconds / peak compiler RSS MiB`), uncached; transient is the device scratch IREE plans for one call. Error is the max-abs against the fp32 reference (`delta_oracle.py`), worst over `o` and the final `S`.

| gate | capacity | ops | dispatches | llvm-cpu compile | rocm compile | transient MiB | err local-task | err hip |
|------|---------:|----:|-----------:|-----------------:|-------------:|--------------:|---------------:|--------:|
| scalar | 256 | 597 | 115 | 4.41 / 176.5 | 1.20 / 203.8 | 1.0 | 5.66e-7 | 6.26e-7 |
| scalar | 4096 | 1917 | 475 | 24.62 / 251.3 | 6.61 / 268.8 | 15.3 | 2.32e-6 | 2.62e-6 |
| per_channel | 256 | 601 | 116 | 4.80 / 184.5 | 1.20 / 204.0 | 6.7 | 3.58e-7 | 4.77e-7 |
| per_channel | 4096 | 1921 | 476 | 22.01 / 256.0 | 6.40 / 268.0 | 107.2 | 5.96e-7 | 5.96e-7 |

The 64-step substitution is the fixed part of the graph, about 509 ops of the 597 at 256; capacity only adds the 22-op inter-chunk scan step per chunk (4 `dot_general`s plus slicing), so 4 chunks give 597 and 64 chunks give 1917. This is the opposite profile from the Mamba2 chunked SSD (157 ops flat in `T`): the risk the issue flagged, "graph size of the unrolled 64-step substitution per layer, measure at 4096", is bounded, and the growth that does happen is the `T/64` sequential inter-chunk scan. ROCm compiles the 4096 graph in under 7 s because the graph is a long straight-line sequence of small dispatches; llvm-cpu needs 22 to 25 s. The per-channel 4096 transient is 107 MiB against 15 MiB for scalar, all of it the `[64,4,64,64,8]` ratio tensor; a production `Dk` multiplies that by 16, which is why the per-channel chunk form should be revisited before it is wired at full width.

Kimi-Linear's 48B-A3B KDA geometry (`Hk 32`, `Hv 32`, `Dk 128`, `Dv 128`, conv 4; `--dims kimi_prod`) was measured on `llvm-cpu` with the same script (issue #3354, raw rows in `kimi_linear_reference/delta-production-geometry.json`): 601 ops and 798.1 MiB transient at capacity 256, 1921 ops and 12,739.5 MiB (12.4 GiB) at capacity 4096, worst max-abs 3.58e-7 and 5.36e-7 against the fp32 reference. Correctness is not the problem at production width; the transient is. One KDA layer's prefill alone needs 12.4 GiB at 4096, which does not fit beside a 48B checkpoint on the 31 GiB host, so the chunk-64 form cannot be used at production width as it stands. The sanctioned fallbacks are a smaller `chunk` (transient grows about linearly in `chunk`: 32, 16 and 8 would land near 6.2, 3.1 and 1.5 GiB by the same ratio) or blocking the `Dk` axis of the ratio tensor; neither is implemented or validated here, and the primitive's probe has no `chunk` knob, so the Kimi-Linear wiring keeps MLX's chunk 64 and the limitation is recorded for the follow-up. The synthetic tiny checkpoint the runtime gates use is unaffected.

### Acceptance results

Every case of `spike/openxla/delta_gate.sh` on `local-task` (GB10 host, IREE llvm-cpu) and `hip` (gfx1151), tolerance `5e-5`. Scalar prefill is checked against both HF `torch_chunk_gated_delta_rule` and HF `torch_recurrent_gated_delta_rule`; the two agree, and the columns show the worse of the pair. Per-channel has no Transformers chunk reference, so it uses the naive fp32 recurrence in `delta_oracle.py`.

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

Both gates report `DELTA GATE: PASS` (11/11 cases per device), worst max-abs `9.54e-7` (hip, per-channel full) against the `5e-5` bar.

Reproduce the gate (build once with the backend's IREE env loaded):

```bash
eval "$(scripts/iree/setup-cuda.sh --env)"     # or setup-rocm.sh on the ROCm host
cargo build --release --features xla-iree --example xla_ssm_probe
PY=spike/openxla/.venv/bin/python
MLXCEL_ORACLE_PYTHON=$PY spike/openxla/delta_gate.sh /tmp/delta-gate-local local-task
# ROCm host, under the host-wide GPU lock:
MLXCEL_ORACLE_PYTHON=$PY scripts/rocm_gpu_guard.sh --hold -- \
    spike/openxla/delta_gate.sh /tmp/delta-gate-hip hip
```

Reproduce the lowering table (one backend at a time):

```bash
$PY spike/openxla/delta_lowering_measure.py --out /tmp/delta-lowering \
    --gates scalar,per_channel --capacities 256,4096 \
    --targets llvm-cpu --devices local-task      # or --targets rocm --devices hip
```

### Notes for #3353/#3354

- The primitive starts after the short causal conv; the model layer reuses `conv1d_causal_prefill`, `conv1d_tail` and `conv1d_causal_step` from `ssm.rs`. State order is `delta_s [L, Hv, Dk, Dv]` then `delta_conv [L, K-1, conv_dim]`, both f32.
- `DeltaConfig::validate` enforces the `Hv` multiple of `Hk` head repeat, positive dims, `chunk <= 256`, and `conv_kernel >= 2`; `n_k_heads` is not read by the primitive because the caller passes `q`/`k` already repeated to `Hv`.
- The probe computes f32 only. The HF fp32 gate is what this unit promises; an f16 path, if #3353 wants one, has to decide what happens to the per-channel ratio and the state precision first.

## Phase 4 families on IREE-CUDA (issue #3357)

Host `NVIDIA GB10` (`sm_121`, driver 580.178.04, kernel 7.0.0-1019-nvidia, 121 GiB unified memory), main `fc4a1a2be`, IREE `3.12.0rc20260721` (`@ dc9601f8`, LLVM 24.0.0git), oracle venv torch 2.12.1+cpu and transformers 5.12.1, default precision (the recurrent pin resolves f32 for every family here). Each family ran `gpu-lock run --tag xla-ssm -- scripts/xla/validate_arch.sh --model <dir> --device cuda --batch 4 --requests 8 --maxcap 24 [--oracle <json>]` with a fresh absolute `MLXCEL_CACHE_DIR`, so every module compiled uncached, and with `MLXCEL_XLA_IREE_COMPILE=spike/openxla/iree_dump_wrapper.sh`, which forwards every backend flag unchanged and adds only `--iree-hal-dump-executable-sources-to` to each production compile. The structural byte-exact pre-gate ran once, unlocked (`cargo test -p mlxcel-xla --lib validation::tests`, 10 passed, 0 failed). `spike/openxla/cuda_phase4_gates.sh` drives the runs; `spike/openxla/scatter_summary.py` counts `iree_linalg_ext.scatter` per module. Logs, per-module compile timings, the scatter summaries, the recorded oracle for RecurrentGemma and `provenance.json` are under `spike/openxla/cuda_phase4_reference/`.

| family | checkpoint | structural | token-exact | serve reference-exact | B=1 tok/s | B=4 tok/s | scatter in dumps | wall |
|--------|------------|------------|-------------|-----------------------|----------:|----------:|-----------------:|-----:|
| Qwen3.5 | `Qwen/Qwen3.5-0.8B` @ `2fc06364` | PASS | PASS | PASS | 26.5 | 25.1 | 0 of 642 files | 1:21 |
| Qwen3-Next | synthetic tiny | PASS | PASS | PASS | 453.2 | 476.2 | 0 of 526 | 0:25 |
| Kimi-Linear | synthetic tiny (MLX oracle) | PASS | PASS | PASS | 563.6 | 621.0 | 0 of 474 | 0:36 |
| RWKV7 | `fla-hub/rwkv7-0.1B-g1` @ `7450ee04` | PASS | PASS | PASS (MLX oracle) | 50.7 | 59.8 | 0 of 334 | 0:55 |
| RecurrentGemma | `google/recurrentgemma-2b` @ `3620f4ca` | PASS | PASS | PASS | 10.5 | 8.1 | 0 of 350 | 2:19 |

B=1 is the bench's sequential single-sequence baseline and B=4 its batched rate, both generation only over the same 8 requests (170 tokens). Wall is the whole `validate_arch` invocation, including the two engine loads and every compile. The scatter column counts the executable-source files that contain `iree_linalg_ext.scatter` against every dispatch file dumped for the family's four production modules (gate 1 and the batch engine). A first pass, before the cache path was made absolute, measured the same gates green with B=1/B=4 of 26.4/26.2 (Qwen3.5), 704.5/476.3 (Qwen3-Next), 730.2/652.1 (Kimi-Linear), 52.0/61.6 (RWKV7) and 11.1/8.4 (RecurrentGemma); the tiny synthetic and 0.1B families are launch-bound and vary run to run (Qwen3-Next's sequential baseline moved 453 to 704 tok/s), while the 0.8B model repeats within 3%.

Uncached compile time per module at capacity 256 (seconds, from the dump wrapper's per-invocation timing, so it includes the dump overhead):

| family | prefill | decode | prefill_logits | decode_ragged_logits B=4 |
|--------|--------:|-------:|---------------:|-------------------------:|
| Qwen3.5 | 20.6 | 5.4 | 21.2 | 7.1 |
| Qwen3-Next | 7.1 | 2.6 | 7.1 | 4.7 |
| Kimi-Linear | 16.7 | 3.5 | 9.5 | 4.0 |
| RWKV7 | 16.8 | 4.5 | 17.5 | 4.6 |
| RecurrentGemma | 11.8 | 8.4 | 13.8 | 15.9 |

No lowering fix was needed. Every Phase 4 graph compiled for the CUDA target and ran unmodified, so the ROCm gates and the registered goldens are untouched; the only code this unit lands is measurement tooling (`delta_lowering_measure.py` gained the `cuda` target, plus the dump wrapper, the scatter summary and the driver script). The 64-step forward substitution the issue flagged as a compile risk is not one: the delta lowering table below shows the capacity-4096 graph compiling in 17.6 to 22.0 s on CUDA, against 22.0 to 24.6 s for llvm-cpu and 6.4 to 6.6 s for ROCm.

### Delta probe on CUDA

Every case of `spike/openxla/delta_gate.sh` on `cuda`, tolerance `5e-5`, 11/11 pass (`DELTA GATE: PASS`). Scalar prefill is checked against both HF chunked and recurrent references; per-channel uses the naive fp32 recurrence. Values are the max-abs over every reference for that case.

| case | gate | o | S |
|------|------|---:|---:|
| decode, B=1 | scalar | 1.49e-8 | 1.19e-7 |
| decode, B=3 | scalar | 5.96e-8 | 1.79e-7 |
| decode, B=1 | per_channel | 1.49e-8 | 1.19e-7 |
| decode, B=3 | per_channel | 5.96e-8 | 1.19e-7 |
| prefill, real_len 100 < 256 | scalar | 4.77e-7 | 5.07e-7 |
| prefill, real_len = 256 | scalar | 5.96e-7 | 7.75e-7 |
| prefill, capacity 250, real_len 197 | scalar | 5.07e-7 | 1.79e-7 |
| prefill, real_len 150, seed 11 (carried state) | scalar | 5.36e-7 | 4.17e-7 |
| prefill, real_len 100 < 256 | per_channel | 2.53e-7 | 4.17e-7 |
| prefill, real_len = 256 | per_channel | 2.98e-7 | 7.75e-7 |
| prefill, capacity 250, real_len 197 | per_channel | 2.98e-7 | 5.36e-7 |

Worst max-abs is 7.75e-7 (scalar and per-channel full prefill), against the `5e-5` bar. Per-case compile at the tiny dims is 0.3 to 3.0 s and per-case run 0.007 to 0.016 s, from the probe's own timing.

`delta_lowering_measure.py --targets cuda --devices cuda` (tiny dims, `real_len = capacity - capacity/8`), uncached:

| gate | capacity | ops | dispatches | cuda compile s / peak RSS MiB | transient MiB | err cuda |
|------|---------:|----:|-----------:|------------------------------:|--------------:|---------:|
| scalar | 256 | 597 | 115 | 3.81 / 184.2 | 1.0 | 5.96e-7 |
| per_channel | 256 | 601 | 116 | 2.20 / 188.0 | 6.7 | 3.87e-7 |
| scalar | 4096 | 1917 | 475 | 17.61 / 327.1 | 15.3 | 2.32e-6 |
| per_channel | 4096 | 1921 | 476 | 22.02 / 323.0 | 107.2 | 8.34e-7 |

The other columns match the llvm-cpu and ROCm rows above: the op and dispatch counts are target-independent, and the CUDA transient plan equals the other backends'. Raw rows are in `cuda_phase4_reference/delta-lowering-cuda.json`.

Kimi-Linear's runtime probe dimensions, per-channel, on CUDA against the hip rows in `kimi_linear_reference/`:

| dims | mode | cuda worst | hip worst |
|------|------|-----------:|----------:|
| `kda` (`Hv 4`, `Dk 16`) | decode, B=3 | 1.79e-7 | 1.19e-7 |
| `kda` | prefill 256, real_len 200 | 3.58e-7 | 3.58e-7 |
| `kimi_prod` (`Hv 32`, `Dk 128`) | decode, B=3 | 1.19e-7 | 1.19e-7 |
| `kimi_prod` | prefill 256, real_len 200 | 2.83e-7 | 2.68e-7 |

Probe compiles were 0.8 to 5.5 s at these dimensions; the `kimi_prod` prefill plans 798 MiB of transient, the same as the llvm-cpu measurement.

### Throughput against hip

On the real Qwen3.5-0.8B checkpoint CUDA and hip are at parity: 26.5 vs 29.4 tok/s sequential and 25.1 vs 18.0 tok/s at B=4, so batching pays on CUDA (0.9x) where it costs on hip (0.6x). On the tiny synthetic and 0.1B models CUDA decode is slower than hip (Kimi-Linear 621 vs 2115 tok/s at B=4, RWKV7 59.8 vs 85.4, Qwen3-Next 476 vs 1906 at hip's `--maxcap 12`), which is the small-graph launch path rather than the recurrent math. Batching ranges from 1.2x the sequential rate (RWKV7) to 0.8x (RecurrentGemma 2B); none of these is a gate.

### Gates beyond validate_arch

- RWKV7 synthetic parity on CUDA: `MLXCEL_RWKV7_FIXTURES=spike/openxla/rwkv7_reference/synthetic-fixture MLXCEL_XLA_PRECISION=f32 cargo test --profile test-fast --features xla-iree,test-utils --test xla_rwkv7 -- --ignored rwkv7_synthetic_parity` passes (1 passed, 6.05 s), the same committed float64 fixture and per-case logits tolerance the hip unit ran. Log: `cuda_phase4_reference/rwkv7-synthetic-parity-cuda.log`.
- Qwen3.5 CLI and concurrent-server gate on CUDA (`spike/openxla/qwen3_5_cli_server_check.py --device cuda --bin-dir target/release`, the issue #3353 harness): `CLI/HF ORACLE: 40/40 TOKEN-EXACT PASS`, and 8/8 exact-text and token-count for four concurrent requests on both non-stream and SSE, each equal to its separate CLI reference (`result.json` `passed: true`). Evidence in `cuda_phase4_reference/server/`.
- The Kimi-Linear and RWKV7 oracles are mlxcel's own MLX eager model (the issue's approved substitute for HF code that cannot run on CPU); the Qwen3.5, Qwen3-Next and RecurrentGemma oracles are HF transformers fp32.
- Not run: any ROCm gate (there is no ROCm device on this host), the Kimi-Linear 48B-A3B checkpoint (its f32 load does not fit, as recorded under #3354), and the RWKV7 CLI/server harness. RecurrentGemma's gated licence is accepted on this account, so its real checkpoint ran.


## Phase 4 on IREE-Metal (issue #3358)

Apple M2 Pro, 19 GPU cores, 32 GB, macOS 27.2.1, IREE 3.14.0.
The CPU reference environment used torch 2.12.1 and transformers 5.12.1.
The final checks used the optimized `test-fast` examples on Metal.

### Delta rule

At capacity 256, IREE failed to legalize an `arith.select` with an `i1`
predicate and two `vector<4xf32>` operands. Three scalar prefills failed
to compile (`real_len` 100, 256 and 150). Capacity 250 and the per-channel
cases compiled. This happened even with no padding at run time.

Scalar prefill now expands the live predicate to an i32 mask (0 or -1).
A bitwise AND preserves live f32 elements and clears padding, including
NaNs. Triangular selects and delta decode are unchanged. The per-channel
gate uses the same mask, because its prefill failed the same way at a
capacity of exactly one chunk (see the M3 Ultra section below).

| Probe | Before | After | Worst absolute error after |
|---|---:|---:|---:|
| Scalar and per-channel decode, B=1 and B=3 | 4/4 | 4/4 | 2.38e-7 |
| Scalar prefill | 1/4 | 4/4 | 8.05e-7 |
| Per-channel prefill | 3/3 | 3/3 | 7.75e-7 |

Errors cover output and final state against all references used by
`delta_oracle.py` (tolerance 5e-5). The two precision settings gave identical
probe results because `DeltaProbeSpec::emit` explicitly uses f32. Of the eight
previously compiling cases, only the scalar prefill at capacity 250 changed
output (maximum absolute difference 4.47e-8). All eight final states were
byte-identical. On `local-task` all 11 outputs and final states matched
the previous build byte-for-byte.

### Whole models

Each batch check compared eight requests (170 generated tokens, B=4,
maximum cap 24) with the same requests served one at a time. Token counts
in the two middle columns compare single-sequence generation with the
reference, resuming from the reference after any divergence.

| Model and reference | f32 matches | f16 matches | Batch vs single f32 / f16 |
|---|---:|---:|---|
| Qwen3.5 0.8B `2fc06364`, HF | 40/40 | 40/40 | 8/8, 8/8 |
| Qwen3-Next tiny, HF | 16/16 | 16/16 | 8/8, 8/8 |
| Kimi-Linear tiny, MLX | 40/40 | 39/40 | 8/8, 8/8 |
| RWKV7 0.1B `7450ee04`, original MLX IDs | 40/40 | 40/40 | 8/8, 8/8 |
| RWKV7 0.1B, checkpoint vocabulary, MLX | 40/40 | 40/40 | 8/8, 8/8 |

- The original Qwen3.5 and RWKV7 continuations repeat, so the checker
  flags them as weak even on an exact match. For Qwen3.5, a fresh HF fp32
  chat reference also matched 40/40 in both settings. The chat message was
  `Give three tips for growing tomatoes on a sunny balcony. Use one short sentence per tip.`
- On Kimi-Linear the aggressively fused decode failed on a workgroup
  `memref<256xindex>` allocation in the MLA softmax. Using default fusion
  on Metal fixed compilation. At zero-based step 15 in f16, Metal chose
  97 over 92 (1.6871 vs 1.6855) and MLX chose 92 over 97 (1.6841 vs
  1.6819). The same two candidates led both lists and both gaps were
  below 0.01. This was the only near-tie. The generator now records the
  top five logits so the checker can judge both margins.
- RWKV7 encountered the scalar-predicate failure both when padding the
  scan with the identity and when retaining previous token shifts.
  With those selects fixed, f16 chose 3591 over 3600 on step 0 of the
  original reference. The Metal gap was 0.0057 and the MLX f32 gap was
  0.0233. Keeping the low-rank adapters in f32 restored those 40 tokens.
  The synthetic f32 check against the float64 reference matched tokens
  and measured a worst ragged logit error of 1.19e-7 on both Metal and
  `local-task`.
- Run GPU checks serially. In an earlier concurrent run an RWKV7 batch
  stopped early while MLX tests reported Metal command-buffer hangs.
- No RecurrentGemma run on this host (gated checkpoint, no authenticated
  access). No ROCm or CUDA execution. The Qwen3-Next and Kimi-Linear
  results cover the synthetic fixtures only.

### RWKV7 with the checkpoint vocabulary

The older `rwkv7_reference/mlx-eager-oracle.json` preserves the input IDs
used for cross-device comparisons. Those IDs, `[510, 5347, 273, 6181, 310]`,
do not encode the recorded text in this checkpoint's vocabulary.
For `rwkv7_reference/mlx-world-oracle.json`, encode the UTF-8 bytes of
`The capital of France is` by longest match in the
[checkpoint vocabulary](https://huggingface.co/fla-hub/rwkv7-0.1B-g1/blob/7450ee04eb9c66baa7161b7a5c0fe09e5b2817d8/rwkv_vocab_v20230424.txt),
without adding a BOS token. The resulting IDs are
`[6699, 51128, 4706, 44312, 4600]`. Load the BF16 checkpoint as f32 with
the MLX eager `Rwkv7::from_weights` path. Prefill those IDs, then feed back
each greedy choice, recording the top five scores and IDs for 40 steps.
This continuation contains 36 distinct IDs, compared with 5 in the older
one. The same eager path also reproduced the original 40 tokens.

With only the adapter fix, step 1 chose 5187 instead of 26528. The gaps
were 0.0194 on Metal and 0.0307 on MLX, both above the 0.01 limit.
The reference-following check matched 39/40, but free generation shared
only its first token with MLX. Widening only the key projection helped
this prompt but introduced a difference on a list continuation.

On the f16 path the key, value and receptance projections now feed the
recurrence in f32. Both projections around the squared ReLU in the channel
mix also compute in f32. Weight storage, the time-mix output projection and
the language model head retain their f16 policy. Both 40-token continuations
now match without forcing tokens. Six 64-token checks (the corrected
sentence, SQL, science, a list, primes and geography) matched at both
precisions.

There is a throughput cost. On the original prompt the diagnostic f16
batch run went from 5.45 to 2.09 tokens/s on this M2 Pro. The corrected
prompt measured 2.08 tokens/s in f16 and 2.22 in f32, versus 31.81
and 29.55 sequentially. These individual runs did not control for background load.

### Reproduction

Set `MLXCEL_ORACLE_PYTHON` to the reference environment's Python. Use
`qwen3_next_fixture.py` to create the Qwen3-Next model. Pair the models
with `qwen3_5_0.8b_oracle.json`, `qwen3_next_tiny_synthetic_oracle.json`,
`kimi_linear_reference/oracle.json` and both `rwkv7_reference/mlx-*-oracle.json`
files under `spike/openxla`. Set `MODEL` and `ORACLE` to one pair per run.

```bash
eval "$(bash scripts/iree/setup-macos.sh --env)"
export MLXCEL_XLA_DEVICE=metal
cargo build --profile test-fast --features metal,accelerate,xla-iree \
  --example xla_oracle_check --example xla_batch_bench --example xla_ssm_probe
cargo test --profile test-fast --features metal,accelerate,xla-iree \
  --test xla_delta_prefill -- --ignored --test-threads=1
for p in f32 f16
do
  export MLXCEL_XLA_PRECISION=$p
  target/test-fast/examples/xla_oracle_check --model "$MODEL" --device metal \
    --oracle "$ORACLE" --near-tie-margin 0.01
  target/test-fast/examples/xla_batch_bench --model "$MODEL" --device metal \
    --prompts "$ORACLE" --batch 4 --requests 8 --maxcap 24
done
```

For the delta gate, build the same probe with `--release` and run
`bash spike/openxla/delta_gate.sh target/delta-metal metal`. To use the
`test-fast` probe, change the script's `PROBE` path to
`target/test-fast/examples/xla_ssm_probe`. The oracle checker returns 3
for near-ties only and 4 for an exact but repetitive reference.

For both free-running RWKV7 regressions set `MODEL` to the 0.1B directory
and use the same IREE environment as above.

```bash
export MLXCEL_RWKV7_MODEL="$MODEL"
export MLXCEL_RWKV7_ORACLE="$PWD/spike/openxla/rwkv7_reference/mlx-eager-oracle.json"
for p in f32 f16
do
  MLXCEL_XLA_PRECISION="$p" cargo test --locked --profile test-fast \
    --features metal,accelerate,xla-iree,test-utils --test xla_rwkv7 -- \
    --ignored --test-threads=1 rwkv7_world_vocabulary_continuation rwkv7_original_checkpoint_oracle_tokens
done
```

### M3 Ultra check and RecurrentGemma

A second host (M3 Ultra) repeated these checks with the pip wheels of `iree-base-compiler` and `iree-base-runtime` 3.14.0. The emitted graphs were compiled with the production flags and driven from Python with the checkpoint weights, so this covers the graphs and the Metal runtime, not the Rust engine.

- Two more prefills hit the row-select failure. RecurrentGemma failed at every capacity tried (16 to 1024, including the default 256), and the Kimi-Linear per-channel gate failed at capacity 64, which is one chunk. Both now use the bit masks. `recurrent_prefills_compile_for_metal` compiles one failing case per family.
- RecurrentGemma has no real-checkpoint run on Metal. On the tiny fixture config with random weights, f32 and f16 on Metal matched the f32 `local-task` run for 32 of 32 tokens at capacities 64 and 256 (worst top-5 logit difference 4.8e-7 at f32, 7.9e-4 at f16), and four ragged rows equalled their single runs. On `local-task` the logits are byte-identical to the old select.
- The delta probe, Qwen3-Next tiny and Kimi-Linear tiny gave the results in the tables above, including the Kimi f16 near-tie at step 15.
- RWKV7 0.1B matched both references for 40 of 40 tokens at f32. At f16 it matched the original IDs for 40 of 40 and the checkpoint-vocabulary reference for 39 of 40. At zero-based step 4 Metal chose 154 over 35893 with a gap of 0.0014, where MLX chose 35893 with a gap of 0.0049. That is a near-tie, so the f16 test accepts a divergence only when both gaps are below 0.01.
- The f16 divergence at step 1 is not specific to Metal. Without the f32 mixer projections, `local-task` also chose 5187 there, with a gap of 0.0435.
- Computing the mixer in f32 adds no transient memory: the static plan of the RWKV7 0.1B f16 decode is 5,165,056 bytes before and after, and 121,212,928 bytes for the ragged decode at B=4, because the widening is fused into each projection. On Metal the median ragged step went from 344 to 761 ms at f16, against 707 to 712 ms at f32, which did not change. A single-sequence step takes about 14 ms, so the B=4 ragged decode was slow on Metal at either precision. The next section finds the cause and fixes it.

### Ragged decode speed (issue #4406)

Apple M3 Ultra, macOS 27.2.1, IREE 3.14.0, RWKV7 0.1B, context capacity 256. The Rust engine ran against the runtime that `scripts/iree/setup-macos.sh` builds, using a `test-fast` build. Other processes used the CPU during these runs, and a lock kept the GPU to one job at a time.

**Cause.** One dispatch held almost the whole four-row step: the key projection, a `4x768` by `768x768` matmul that runs once in each of the 12 layers. The key has three element-wise consumers. Aggressive fusion pulls two of them (`key * k_k` and `receptance * key`) into the matmul's dispatch, which then stores three results. The Metal pipeline distributes only one of the three. For the other two, each invocation computes a whole `4x256` tile of the product, although it needs four elements. The single-row step also fuses the key's consumers, but its vecmat takes a different pipeline (`SubgroupReduce`), which does not repeat the work.

| Four-row graph | Key projection dispatch | Its share of all dispatch time | Whole step |
|---|---:|---:|---:|
| f32, before | 59.9 ms x 12 | 97.4% | 703 ms |
| f16, before | 65.4 ms x 12 | 98.0% | 756 ms |
| f16 with the projections narrowed as before #4382 | 31.1 ms x 12 | 93.9% | 337 ms |
| f32, after | 0.1 ms x 12 | 5.6% | 16.0 ms |
| f16, after | not timed | not timed | 15.4 ms |

Dispatch times come from `iree-benchmark-module` on the modules that `--iree-hal-dump-executable-benchmarks-to` writes, one executable at a time. Step times use the same tool on the whole graph with zero inputs. One of about 90 executables, the `48x64x64` recurrence matvec, is missing from the dispatch times because its benchmark module does not finish compiling. The whole-step times include it. The third row is the current f16 graph with its projections rewritten to take f16 operands, not a build from before #4382.

The f16 slowdown from #4382 is in a projection that change moved to f32. The key projection took 412 ms longer per step and the whole step 419 ms. Both leads in the issue were wrong: a `4x768x768` matmul with a single result takes about 0.1 ms, and the `slow_memcpy` dispatches are not among the slow ones.

**Fix.** On Metal the ragged decode concatenates the key and receptance projections and slices them apart again, which fusion does not cross. The other forms tried at f32:

| Form | Step | Note |
|---|---:|---|
| concatenate and slice | 16.0 ms | 348 dispatches, one submission |
| default fusion for the whole graph | 15.9 ms | 410 dispatches; 19.7 ms at f16 against 15.4 |
| `optimization_barrier` on key and receptance | 33.5 ms | each barrier is a separate submission and wait |
| `optimization_barrier` on the key only | 711 ms | the same fusion moves to the receptance projection |

**Throughput** from `examples/xla_batch_bench.rs`, 8 requests and 170 tokens except in the 16-request row (342 tokens), in total tokens/s. Sequential runs were 65 to 67 tokens/s throughout.

| Prompt and batch | f32 before | f32 after | f16 before | f16 after |
|---|---:|---:|---:|---:|
| checkpoint vocabulary, B=4 | 5.02 | 80.1 | 4.70 | 82.6 |
| original IDs, B=4 | 5.03 | 78.7 | 4.70 | 82.9 |
| staggered lengths and `--cancel 2`, B=4 | 5.03 | 79.6 | 4.70 | 82.6 |
| staggered lengths, B=8, 8 requests | not run | 97.3 | not run | 98.5 |
| staggered lengths, B=8, 16 requests | not run | 99.4 | not run | 100.6 |

Every request matched its sequential run at f32 and at f16, with one exception that the change did not cause: at f16 with the checkpoint vocabulary all eight requests leave the sequential tokens at step 4, before and after. That step is the near-tie recorded in the M3 Ultra section above, where the sequential graph picks the other token. The ragged gap there is 0.0003.

Driven from Python with the checkpoint weights, the old and new four-row graphs gave bitwise equal logits and final states over 23 steps, at f32 and at f16, with rows at positions 5, 12, 15 and 23.

**Other recurrent families.** Qwen3.5 4B (4-bit checkpoint, f32 graph) uses the same ragged state code and does not have the problem: 11.7 tokens/s for four rows against 10.8 sequentially, 8/8 exact. No matmul in its ragged graph, or in that of Mamba2 at 130M dimensions, stores more than one result. In the tiny Kimi-Linear graph the expert router's matmul stores two, but both come from one operation, and IREE distributes them together. That one was read from the compiler output and not timed.
