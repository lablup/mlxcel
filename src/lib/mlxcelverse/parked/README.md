# Parked patches

Changes that were built, tested and measured but not merged, kept so a later change in the surrounding code can bring them back without redoing the work. Nothing in this directory is built or applied: `CMakeLists.txt` only reads `overlays/` and `kernels/`, and cargo never sees these files.

Each patch is a plain `git diff` from the repository root. Before reviving one, check it still applies, rebuild, and measure it again the way its report step did; the reason it was parked may no longer hold.

```bash
git apply --check src/lib/mlxcelverse/parked/<name>.patch
git apply src/lib/mlxcelverse/parked/<name>.patch
```

All of them applied cleanly to `40d30128`. When a patch stops applying after an unrelated change, rebase it (apply with `--3way` in a scratch worktree and regenerate the diff) or delete it here with a note in its report step; a patch that no longer applies and nobody rebases is not worth keeping.

| Patch | Switch | What it does | Measured (Gemma 4 31B NVFP4, B200) | Why parked | Revisit when |
|---|---|---|---|---|---|
| [`gemma4-merged-gate-up.patch`](gemma4-merged-gate-up.patch) | `MLXCEL_GEMMA_MERGED_GATE_UP` (on by default in the patch) | Stacks each dense MLP's NVFP4 gate and up planes into one at load (the projections become views of it) and runs one-token decode through one GEMV over both. Bit-identical; test `merged_gate_up_scaled_mlp_matches_unmerged_bit_for_bit`. | Microbenchmark 37.6 us for both against 44.2 us separately. Decode 91.2 to 91.4 tok/s on top of the Step 15 GEMV. | +0.2% decode for +1.9 GB load-time peak (38.6 to 40.4 GB) and a second compiled MLP entry point. | The GEMV gets cheaper per launch (fixed costs dominate), or a W4A4 MLP needs gate and up as one GEMM anyway. Report Step 15. |
| [`gemma4-qkv-norm-rope-prologue.patch`](gemma4-qkv-norm-rope-prologue.patch) | `MLXCEL_GEMMA_FUSED_QKV` | One CUDA kernel (`gemma_qkv_norm_rope`) for the per-head q/k/v RMSNorm, RoPE and the view copies of a single-token step, with MLX's rounding. Parity test against the separate ops. | Graphs off: decode 61.4 to 75.4 tok/s. Graphs on, warmup 200: 88.4 against 88.4. | CUDA graphs already hide the launches it removes, so no gain on the path that ships. | Graphs off becomes a supported mode (for example dynamic shapes in the server), or the prologue grows (paged KV write folded in). Report Step 14. |
| [`cuda-pdl-graph-edges.patch`](cuda-pdl-graph-edges.patch) | `MLXCEL_CUDA_PDL` (on in the patch), `MLXCEL_CUDA_PDL_SITES` bitmask (1 gemv, 2 Gemma norms, 4 SDPA split, 32 SDPA combine, 8 NVFP4 quant, 16 W4A4 GEMM) | Programmatic dependent launch in the CUDA command encoder: a launch site marks the next kernel, which gets a programmatic edge from its kernel predecessor in the graph (only when that is its single dependency), and the marked kernels issue `griddepcontrol.wait` (weights loaded before it) and `launch_dependents`. The W4A4 GEMMs are built with `CUTLASS_ENABLE_GDC_FOR_SM100`. Contains temporary debug switches (`MLXCEL_TMP_PDL_TRACE`, `MLXCEL_TMP_NO_GRAPH_UPDATE`). | W16 decode 98.3 to 98.6 against 100.3 to 101.0 tok/s; W4A4 108.5 to 109.5 against 108.0 to 108.8; prefill unchanged at 2048 tokens. | Wrong greedy output with some site combinations (norms alone; SDPA split with several predecessors; gemv plus combine under W4A4) although each kernel waits before reading its inputs and standalone graph tests of the same edge shapes are correct; the hazard was not found. | Someone finds the ordering the graph relies on implicitly, or MLX upstream adds PDL. Report Step 22. |

The cuBLASLt W4A4 decode patch (Report Step 12) left this directory when Step 17 merged its activation-quantization kernel with a CUTLASS GEMM in its place.
