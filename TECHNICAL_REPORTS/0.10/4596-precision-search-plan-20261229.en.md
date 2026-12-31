# Technical Report: PR #4596 - Plan precision searches within a quality budget

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4587)
**Languages**: Rust, documentation
**Risk Level**: Low (a new `tune` mode that only plans, and types that no runtime code reads yet)

## Executive Summary

`mlxcel tune --precision --dry-run -m MODEL` prints how a search for FP4 activation precision would run on an NVFP4 or MXFP4 checkpoint: what may run as W4A4 on this device, what may not and why, the baselines, the starting candidates and the workload. Without `--dry-run` the command checks its inputs and stops with an error, because the runtime, the quality gate and the search belong to later issues of epic #4586. The PR also fixes the candidate, budget and report types those issues share.

## 1. Problem Statement

W4A4 is faster than W4A16 in some phases and changes the numbers in all of them. On GPT-OSS 20B two W4A4 assignments raised perplexity by 8.45% and 1.80% on one corpus. A process-wide switch cannot express a phase, a layer range or an acceptable loss, and four later issues would each have needed their own definition of them.

## 2. Measurements

No performance or quality was measured. Dry runs on a GB10 (sm_121) classified 14 checkpoints:

| Checkpoint | May run as W4A4 | Excluded |
|---|---|---|
| gpt-oss-20b-mxfp4-q4, gpt-oss-20b-mxfp4 | 72 routed planes | none |
| gpt-oss-120b-mxfp4-q4 | 108 routed | none |
| minicpm-v-4.6-mxfp4 | 96 dense | none |
| gemma-4-26b-a4b-it-nvfp4 | 11520 routed | none |
| qwen3-30b-a3b-nvfp4 | 18432 routed | 192 dense, no kernel for static activations |
| laguna-xs-2.1-nvfp4 | 117 dense | 29952 routed, no kernel for dynamic activations |
| olmoe-1b-7b-0924-nvfp4-gs | 65 dense | 48 routed, no kernel; 16 routing scores; 1 embedding |
| nvidia-nemotron-3-nano-30b-a3b-nvfp4 | 80 dense | 5888 routed, the architecture has no routed path |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | 82 dense | 82 routed, no kernel |
| Qwen4-35B-A3B-NVFP4 | none | 30720 routed, the architecture has no routed path |
| NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 | none | 139 dense, no kernel for static activations |
| qwen3-8b-nvfp4 | none | 252 dense, no kernel for static activations |
| gemma-4-31b-it-nvfp4 | none | 180 gated MLP, the kernel exists only for sm_100 |

A traced dry run on GPT-OSS 20B read about 88 KB from 11.2 GB of shards. It started no other program, wrote no file and called no CUDA allocation function.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Accept `2` or `0.02` as a budget | Rejected: each can be read as two values that differ by a factor of 100. The percent sign is required |
| A default budget or corpus | Rejected: one model and one corpus do not support a number, and a default text would be a result nobody can reproduce |
| Require `--include-numeric` as well | Rejected: `--precision` has no other meaning, so it is the consent |
| **Adopted: strict documents** | An unknown field, value or schema refuses the whole precision document, so a partly understood file never changes arithmetic |
| Enable `float_roundtrip` in serde_json | Rejected: it changes number parsing in the whole workspace. Measured values are written with 12 significant digits instead, which is stable after the first write |
| One row list for all operations | Replaced in review: dense and routed kernels pay off from different row counts, and #4591 could not have stored that |
| Judge every routed NVFP4 plane alone | Replaced in review: the fused adapter takes complete, calibrated layers and only Gemma 4, Qwen3-MoE and Qwen3-VL-MoE call it. Qwen4 was listed as eligible although it always runs W4A16 |
| A separate eligibility table for the tuner | Rejected: the inventory calls the metadata, policy and kernel registry code that the runtime uses |

## 4. Implementation

| File | Change |
|---|---|
| `src/lib/mlxcel-core/src/autotune/precision/` | Candidate, budget, measurement and report types |
| `src/lib/mlxcel-core/src/fp4_policy.rs` | serde for the format, mode and operation enums |
| `src/lib/mlxcel-core/src/weights.rs` | `safetensors_metas_from_dir`, names, dtypes and shapes from the headers |
| `src/models/fp4_inventory.rs` | Classifies the FP4 projections of a checkpoint |
| `src/models/switch_layers.rs` | The list of families that call the routed NVFP4 adapter |
| `src/models/sanitize.rs` | Two helpers extracted for the inventory. `hf_quant_config.json` is read with the size limit of the other configuration files |
| `src/commands/tune.rs`, `tune_precision.rs` | Flags, input checks and the plan |

## 5. Verification

- Unit tests cover report round trips, refused schemas and values, unknown phases, percentages, conflicting flags, the existing `tune` invocations, unsupported backends, invalid configurations and a dry run that leaves its directory unchanged.
- The first test of the quality flags passed for the wrong reason. clap drops `requires` when its target conflicts with a flag that is present, so `--serving -m X --max-ppl-increase 2%` ran a serving search and ignored the budget. The test cases had no `-m` and failed on that instead. The flags now name the conflicts themselves, and the test covers every combination.
- The tests of `tune`, the FP4 metadata, policy and capability code, the weight loader and `sanitize` pass on the GB10 CUDA build.

## 6. Caveats and Follow-ups

- Eligibility comes from metadata. An architecture that bypasses the shared FP4 adapters still runs W4A16, and only an execution trace shows that.
- Every `mlxcel` command opens a CUDA context on GB10 when it starts, because NVML reports no memory size there and MLX falls back to `cudaMemGetInfo`. The dry run inherits this and adds no allocation.
- Routed MXFP4 layers do not read the checkpoint's FP4 declarations, so a forced W4A4 also reaches experts that the plan lists as excluded. #4589 has to close this gap.
- A report names neither checkpoint nor device. #4588 adds that identity before a result can be applied.
- Metal, ROCm and sm_100 devices were not run. The sm_100 verdicts are tested with a synthetic device description. For Metal and ROCm only the "not a CUDA device" verdict is tested.
