# Technical Report: PR #4271 - Host-memory guard on every f32 expert-bank load path on OpenXLA

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4243, part of #4242)
**Languages**: Rust (OpenXLA loader and emitter, integration test), Markdown docs
**Risk Level**: High (the issue is labeled `type:security` and `priority:high`: a checkpoint could drive the loader into exhausting host memory; the fix changes which loads are refused)

## Executive Summary

The OpenXLA loader compared a dequantized MoE expert bank with host memory only when the packed bank had been requested and failed, or when the top-level quantization was not affine. With `MLXCEL_XLA_QUANT_EXPERTS=dequant`, on Metal, or for an unquantized checkpoint it started allocating: about 410 GB of f32 for Llama 4 Scout 4-bit and 550 GB for the mixed 4/6-bit dots.llm1 export. This PR routes every outcome in which the bank becomes f32 through one guard, `refuse_unfittable_f32_bank`, in both engines, before a graph is compiled or a weight is read. No performance was measured. Metal hardware was not run.

## 1. Problem Statement

### 1.1 Background

#4196 and #4198 added a refusal for an expert bank whose f32 form would not fit host memory, but only on some paths. `resolve_packed_experts`, called by both the single-sequence and the ragged loader, returned early when the packed bank was not supported or not requested, so the check inside the packed fallback never ran.

### 1.2 Existing Issues

| Path to an f32 bank | Guarded before |
|---|---|
| Non-affine top-level quantization (mxfp4) | Yes |
| Packed bank requested and could not be used | Yes |
| `MLXCEL_XLA_QUANT_EXPERTS=dequant` | No |
| Metal (packed bank not available) | No |
| Unquantized (bf16/f16) checkpoint | No |

The mixed-width refusal of dots.llm1 was reached only through the packed-requested branch, so it was skipped on the same paths. In addition, the host size was read from `/proc/meminfo` only, so the guard could not fire on a macOS host.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| A large or untrusted checkpoint exhausts host memory at load | High | High on the unguarded paths |
| The guard refuses a load that would have worked | Medium | Low: it fires only when the bank exceeds total physical memory |

## 2. Technical Review

### 2.1 Security

The issue describes a host-memory exhaustion path reachable from an untrusted checkpoint that affects every MoE family. It is closed for the f32 expert bank on every load of either engine, within the limits of section 9: the comparison is with total physical memory, the size comes from `config.json`, packed banks are not checked, and the developer-only `load_host_weights` does not pass the guard.

### 2.2 Performance

Not measured. The refusal runs in the table of section 5 record time and peak memory of the refused load, not throughput.

### 2.3 Compatibility & Dependencies

- **Behavior change**: a checkpoint whose f32 bank exceeds physical memory is now refused on these paths, including on macOS, instead of being attempted. A bank that fits, or an unknown host size, loads as before.
- **API**: `packed_experts_requested` is removed. The loader reads the env value and passes it to `packed_experts_with_override`.
- **New dependencies**: none. The macOS host size comes from `mlxcel_core::host_memory`.

### 2.4 Code Quality

- Two refusal helpers are replaced by one reason enum and one guard.
- The decision function takes the env value and host size as arguments, so tests cover every path without changing the process environment or allocating a bank.
- `docs/environment-variables.md` and the `mlxcel-xla` README describe the guard and its limits.

## 3. Technical Decisions

### 3.1 The check belongs to the final bank decision

**Context:** the guard was attached to particular branches, so every other branch that produced an f32 bank skipped it.

| Option | Pros | Cons |
|---|---|---|
| Add a second guard in each family reader | Local to each family | Duplicates a size calculation that already exists centrally (rejected in the issue) |
| Add a check to each early return | Small diff | A new branch can skip it again |
| **Chosen: one `F32BankReason`, one guard** | Every f32 outcome passes the same function; the message still states why | The decision function is restructured |

`resolve_with_host` returns early only for a config without a MoE bank or when the bank stays packed. Every other outcome yields `NonAffine`, `Unquantized`, `NotRequested` or `CannotPack` and reaches the guard. A new way to end up with an f32 bank is a new variant. The bank size is still `Config::dequantized_expert_bank_bytes`.

### 3.2 The remedy follows the reason

When packing is switched off and the bank does not fit, the loader checks from the shard headers whether it could have stayed packed. If so, on a device that runs the packed bank, the message suggests unsetting the switch. If not, it names the blocking tensor, such as the 6-bit one in dots.llm1. The probe runs only when the bank exceeds host memory.

### 3.3 Total physical memory, not available memory

The issue specifies the total. Comparing with available memory would make the same checkpoint load or fail depending on the moment, so that is left as a separate decision. The cost is that a bank smaller than the total can still be OOM-killed on a busy host.

## 4. Implementation Details

```
resolve_packed_experts (env value, host size)
  -> no MoE bank: return
  -> packed requested and usable: keep packed, return
  -> otherwise: F32BankReason -> refuse_unfittable_f32_bank(reason, bank bytes, host bytes)
```

| File | Change |
|---|---|
| `src/lib/mlxcel-xla/src/iree_packed_experts.rs` | `F32BankReason`, single guard, `resolve_with_host`, `probe_packed_bank`, macOS host size, unit tests |
| `src/lib/mlxcel-xla/src/iree.rs` | `RuntimeConfig::supports_packed_experts` removed |
| `src/lib/mlxcel-xla/src/emitter/builder.rs`, `config.rs`, `mod.rs` | `packed_experts_requested` removed, exports and doc comments updated |
| `tests/xla_expert_bank_guard.rs` | Both engines refuse a multi-PiB bank with no weights present |
| `docs/environment-variables.md`, `src/lib/mlxcel-xla/README.md` | Guard behavior and limits |

## 5. Verification

As recorded in the PR body. Real checkpoints on GB10 (121.7 GiB), built with `--features cuda,xla-iree`, with `MLXCEL_XLA_QUANT_EXPERTS=dequant` and an 8 GB cgroup memory cap as a safety net:

| Checkpoint | Engine | Result | Time | Peak RSS |
|---|---|---|---|---|
| `llama-4-scout-17b-16e-instruct-4bit` | `mlxcel generate` | refused, 382.5 GiB | 1.35 s | 760 MB |
| `dots.llm1.inst-mixed-4-6bit` | `mlxcel generate` | refused, 511.1 GiB, names the 6-bit `experts.down_proj.weight` | 0.77 s | 527 MB |
| `llama-4-scout-17b-16e-instruct-4bit` | `mlxcel-server` (ragged) | refused, 382.5 GiB | 1.66 s | 968 MB |

Banks that fit still load and answer "Paris": `granite-3.1-1b-a400m-instruct` (unquantized), and `granite-4.0-h-tiny-4bit` both by default and with `dequant`.

Tests, none of which allocates an f32 bank:

- `iree::packed_experts` unit tests drive the decision for `cuda` with `dequant`, for `metal`, for an unquantized bank and for a mixed-width dots1 checkpoint. With the old early return restored, the four tests covering those paths fail.
- `tests/xla_expert_bank_guard.rs` loads a config with a multi-PiB bank and no weights through both engines. It is in the root crate because only the root build script links the IREE runtime.
- `an_unfittable_dequantized_bank_is_refused_by_name` and `an_unfittable_mxfp4_bank_is_refused_by_name` now call the single guard. Their asserted values are unchanged.

Not run: Metal hardware. The `metal` path is covered by unit tests with an injected host size.

## 7. Learning Points

- A resource limit attached to one branch of a decision does not cover the others. Attaching it to the decision's result, with the reason as data, makes each new path name itself to reach the same check.
- A guard that reads the host size from one platform's interface is inert elsewhere. The new test `the_host_memory_size_is_known` asserts that Linux and macOS both report it.
- Testing a refusal with a config and no weights means a missing guard fails on the absent weights instead of allocating.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 8 (before this report) |
| Lines added | +468 |
| Lines deleted | -107 |

| Hash | Type | Message |
|---|---|---|
| `4ecb49842` | fix | guard host memory on every f32 expert bank path |
| `eb998cb11` | fix | apply the expert bank guard on macOS hosts |
| `4c0274521` | test | gate the expert bank guard test on test-utils |
| `390e764c9` | docs | state that the bank guard compares total memory |
| `58fd8e875` | merge | origin/main into the branch |

## 9. Follow-up Actions and Caveats

- The guard compares the f32 bank with total physical memory, not with the memory available at load time. gpt-oss-20b mxfp4 needs about 71 GiB of f32 and passes on a 121.7 GiB host however busy it is.
- A bank that stays packed is not checked, because no f32 bank is created. Llama 4 Scout 4-bit with default settings (57 GB on disk) is in this group, so the guard does not prevent an OOM kill of that load on a busy host.
- The bank is sized from `config.json` without comparing tensor shapes. Most MoE families do not compare expert tensor shapes with the config before widening them, so a checkpoint that ships large tensors under a small declared bank is not caught. This predates the PR and applies to every tensor the loader widens.
- `load_host_weights`, used only by the developer SSM model check, reads weights without the guard.
- Metal was not run.
