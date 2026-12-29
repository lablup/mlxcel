# Technical Report: PR #4614 - Apply precision entries when a model starts

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4593)
**Languages**: Rust, C++, documentation
**Risk Level**: Medium (a start with a matching entry computes other numbers; without one nothing changes)

## Executive Summary

`mlxcel generate`, `mlxcel serve` and `mlxcel-server` look once for a measured FP4 precision entry when they load a model, and follow it until the model is freed. An explicit FP4 setting always wins. A start that could not follow the entry everywhere follows none and says why. Decode graph replay stays on under an entry. `mlxcel tune --precision` (#4615), merged while this was written, produces such entries. It measures with TF32 off, so a start follows them only with `MLX_ENABLE_TF32=0`.

## 1. Problem Statement

PR #4600 defined entries and their lookup, and PR #4608 a scope that runs one candidate on one thread. Nothing connected them to a start. Four things made that more than one call:

- W4A4 layouts are chosen while weights load, but a server knows its KV storage, which an entry is bound to, only afterwards.
- The trial scope turned decode graph replay off, which would have made decode slower on models that replay.
- Drafters, speech loops, block diffusion and partial-model roles run forwards that carry no phase, or not on one thread.
- KV computed at another precision could be restored from the external prefix store.

## 2. Measurements

GB10, `test-fast` build, one server start per value, warm-up request first, 128 generated tokens, configurations interleaved. The entries were invented for the test, so these rows show that an entry takes effect. They do not recommend one, and quality was not measured. Median (range), tokens per second:

| Checkpoint | Setting | Prefill | Decode |
|---|---|---|---|
| gpt-oss-20b-mxfp4-q4, 5 starts | no profile | 1955 (1594 to 1977) | 75.3 (72.0 to 79.5) |
| | entry, W4A4 in prefill only | 3936 (3871 to 3944) | 74.0 (70.7 to 76.7) |
| | `MLXCEL_FP4_MODE=w4a16` | 1961 (1946 to 1981) | 73.9 (73.3 to 74.1) |
| qwen3-30b-a3b-nvfp4, 3 starts | no profile | 2401 (2391 to 2401) | 57.9 (56.8 to 64.0) |
| | entry, W4A4 in prefill only | 5624 (5590 to 5624) | 55.5 (54.5 to 56.1) |
| | `MLXCEL_FP4_MODE=w4a16` | 2406 (2386 to 2408) | 56.3 (53.4 to 57.3) |
| Llama 3.2 1B, MXFP4 made for this test, 5 starts | no profile | 18686 (18529 to 19009) | 181.7 (181.4 to 182.5) |
| | entry | 25941 (25640 to 25941) | 183.3 (182.7 to 183.3) |
| | entry, `MLXCEL_DECODE_GRAPHS=0` | 26250 (20417 to 26250) | 150.3 (149.8 to 150.3) |

The last two rows are the cost of the earlier rule: without replay this model decodes 18% slower. The two mixture-of-experts checkpoints do not replay on a server with or without an entry.

The lookup itself, after the device was initialized, three processes each: 10.3 to 10.8 ms without an entry, 11.4 to 11.6 ms with one on gpt-oss-20b-mxfp4-q4, and 63 to 94 ms with one on qwen3-30b-a3b-nvfp4, which has 74,835 tensors. Repeated in one process it takes 0.01, 1 and 46 to 78 ms. Weights are never read, and nothing is looked up after the load.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Look up after the KV storage is settled | Rejected: weights would already have been laid out without the selection |
| Change the selection to W4A16 after the load when the storage differs | Rejected: what the load prepared would stay, and the start would not equal an unprofiled one |
| **Adopted: look up with the requested storage, check after the load, load again without the entry if it does not hold** | Costs a second load in a rare case, and leaves nothing behind |
| Keep replay off under an entry | Rejected: 18% of decode speed on a model that replays, for a case that can be compared |
| **Adopted: replay under a selection that is fixed for the life of the model** | Every step builds its nodes again, and a node now compares its mode and phase, so a graph of another precision does not match. Trials and traced runs still do not replay |
| Follow the entry for the target and not for a drafter | Rejected: both run on one thread, and two round loops run the target outside the engine |
| End the selection when a request changes adapters | Rejected: running sequences and cached KV would mix. A server that allows such requests follows no entry |
| Let an entry measured with an explicit FP4 setting win over that setting | Rejected: an explicit setting has to give exactly what it names |
| Refuse the external prefix store under an entry | Rejected: a key that names the selection is enough. Keys without one are unchanged |

## 4. Implementation

| File | Change |
|---|---|
| `src/precision_startup.rs` | Rules, precedence, notices and the load that may run twice |
| `src/server/model_worker.rs`, `src/commands/generate.rs` | The two workers and the command line use it |
| `src/lib/mlxcel-core/src/fp4_runtime.rs`, `engine/decode_graphs.rs` | A selection that lasts as long as the model, and replay under it |
| `src/lib/mlxcelverse/overlays/cuda/.../quantized.cpp` | Comparison of the mode and phase of a projection |
| `src/server/batch/scheduler/external_prefix.rs` | Selection in the key of stored KV |
| `src/server/memory_plan.rs` | The startup memory profile runs as prefill, once for each prefill precision |
| `src/commands/tune_show_precision.rs` | `--show-profile` explains precision by phase, rows, protected layers, workloads and quality |
| `tests/cuda_precision_profile_startup.rs` | Cold processes on real checkpoints |

## 5. Verification

- The cold-process test ran `generate` and `serve` on four checkpoints and passed on each: gpt-oss-20b-mxfp4-q4, qwen3-30b-a3b-nvfp4, minicpm-v-4.6-mxfp4 and the Llama above. It checks the kernels that ran, from the trace, and token ids. Explicit `w4a16` and `w4a4`, legacy controls next to `auto`, an entry for another build, device, checkpoint or KV storage, and `off` each equal the same start without a profile.
- With W4A4 in decode, the Llama server replayed 20 steps under `MLXCEL_DECODE_GRAPHS=verify`, which also evaluates each one, without a difference.
- Forced FP8 KV on MiniCPM-V, which keeps FP16, took the second load. Kernels and tokens then equaled a start without a profile.
- Single starts of the Llama covered both binaries, prompt lookup, idle sleep and wake, a draft model, a runtime adapter and `--surgery`. A RoPE override ran on qwen3-8b-nvfp4. KV stored under the entry was restored under the same entry (768 tokens) and not without a profile.
- One review pass covered correctness, precedence and isolation. It found no critical or high defect. It led to the W4A4 replay test, a refusal for speech output, a message for page models, adapters in the prefix key, no "applied" line after a failed load, and a memory profile for each prefill precision.
- Ten checks were broken together in one build: precedence of legacy controls, the undo after a load that does not fit, both sides of replay, the FP8 rule, runtime adapters, the two parts of the prefix key and the one for surgery among them. Ten unit tests failed, and the surgery start followed an entry it has to refuse. The RoPE check was broken too, but no test in that run exercised it.
- `mlxcel tune --precision` ran on the Llama with a 50% budget and three candidates, on text from the documentation. A start with `MLX_ENABLE_TF32=0` followed what it wrote, one without named that variable, and `MLXCEL_FP4_MODE=w4a16` turned it off. The run also showed that `--show-profile` paired the wrong measurements when a search repeats a shape, and printed 33117% for an increase of 13.3%. It now uses the same pooling as the budget check.

## 6. Caveats and Follow-ups

- `--no-batch` could not be tested with a request. It answers every `/completion` request with an error, with or without a profile, and a build from before this PR does the same. The model does load under the entry there.
- `--lora-fuse` with a matching adapter entry was tested only in unit tests, because fusing into FP4 weights is refused.
- The key of the external prefix store still does not name `MLXCEL_FP4_MODE`, nor scaled or multiple fused adapters without a selection. Both predate this PR.
- On dense layers with calibrated static scales, such as those of qwen3-8b-nvfp4, no W4A4 kernel applies, so an entry changes nothing there. The trace shows it.
- Nobody has decided whether an ordinary start should run with TF32 off, or the search measure with it on. Until then a user has to set the variable to benefit from a search.
- An image, audio or speech encoder has no phase and runs as W4A16 under an entry.
- Metal, ROCm, Windows and multi-host roles were not run. Multi-host and partial-model roles are covered by unit tests of the refusal only.
