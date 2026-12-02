# Parked patches

Changes that were built, tested and measured but not merged, kept so a later change in the surrounding code can bring them back without redoing the work. Nothing in this directory is built or applied: `CMakeLists.txt` only reads `overlays/` and `kernels/`, and cargo never sees these files.

Each patch is a plain `git diff` from the repository root. Before reviving one, check it still applies, rebuild, and measure it again the way its report step did; the reason it was parked may no longer hold.

```bash
git apply --check src/lib/mlxcelverse/parked/<name>.patch
git apply src/lib/mlxcelverse/parked/<name>.patch
```

All three applied cleanly to `40d30128`. When a patch stops applying after an unrelated change, rebase it (apply with `--3way` in a scratch worktree and regenerate the diff) or delete it here with a note in its report step; a patch that no longer applies and nobody rebases is not worth keeping.

| Patch | Switch | What it does | Measured (Gemma 4 31B NVFP4, B200) | Why parked | Revisit when |
|---|---|---|---|---|---|
| [`gemma4-merged-gate-up.patch`](gemma4-merged-gate-up.patch) | `MLXCEL_GEMMA_MERGED_GATE_UP` (on by default in the patch) | Stacks each dense MLP's NVFP4 gate and up planes into one at load (the projections become views of it) and runs one-token decode through one GEMV over both. Bit-identical; test `merged_gate_up_scaled_mlp_matches_unmerged_bit_for_bit`. | Microbenchmark 37.6 us for both against 44.2 us separately. Decode 91.2 to 91.4 tok/s on top of the Step 15 GEMV. | +0.2% decode for +1.9 GB load-time peak (38.6 to 40.4 GB) and a second compiled MLP entry point. | The GEMV gets cheaper per launch (fixed costs dominate), or a W4A4 MLP needs gate and up as one GEMM anyway. Report Step 15. |
| [`gemma4-qkv-norm-rope-prologue.patch`](gemma4-qkv-norm-rope-prologue.patch) | `MLXCEL_GEMMA_FUSED_QKV` | One CUDA kernel (`gemma_qkv_norm_rope`) for the per-head q/k/v RMSNorm, RoPE and the view copies of a single-token step, with MLX's rounding. Parity test against the separate ops. | Graphs off: decode 61.4 to 75.4 tok/s. Graphs on, warmup 200: 88.4 against 88.4. | CUDA graphs already hide the launches it removes, so no gain on the path that ships. | Graphs off becomes a supported mode (for example dynamic shapes in the server), or the prologue grows (paged KV write folded in). Report Step 14. |
| [`nvfp4-w4a4-decode-cublaslt.patch`](nvfp4-w4a4-decode-cublaslt.patch) | `MLXCEL_NVFP4_W4A4_DECODE` | W4A4 decode MLP: one kernel for amax, FP4 activation codes, tiled block scales and alpha; weight scales swizzled once and cached; cuBLASLt block-scaled GEMM. Changes numerics. | Kernel time per layer 76.9 to 68.0 us; graphs off 63.8 to 66.1 tok/s; graphs on 83.1 to 73.1 tok/s. | Each cuBLASLt call is stream-captured into a child graph on every step, which costs more than it saves. | There is an in-house tcgen05 block-scaled kernel that is a plain graph node; the quantization kernel here carries over. Report Step 12. |
