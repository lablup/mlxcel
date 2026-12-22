# SenseNova-Loop-9B row 2794: a bf16 split sensitivity (#3961)

The SenseNova-Loop-9B bf16 logit trace has one row whose top-1 depends on how the context is split into prefill pieces: corpus row 2794 (position 746 of chunk 1 in `logit_trace MODEL CORPUS 2048 4 8 6144`). This document records what was measured, which op amplifies the difference, and why there is no code change.

**Status: explained, no code change.** The row is ill-conditioned in the checkpoint itself. bf16 rounding differences between prefill widths, which every implementation has, reach the input of visit 10 (physical layer 10, a gated-delta layer) at a relative size of about 2e-2 to 7e-2, and visit 10 amplifies them about 20 times. In float32 the same splits agree. mlx-vlm shows the same behaviour with different splits flipping, and mlxcel's visit 10 reproduces mlx-vlm's visit 10 from the same input.

## The amplifying op

The flip runs through the query of key head 6 at the scored row. Its relative difference is already the largest of the 16 heads after the q projection (0.47 against 0.12 to 0.26 in mlx-vlm), and the depthwise causal conv raises it to 1.1 while no other head's difference grows. The conv leaves head 6 small (norm 0.68 from a projection of norm 10.3), and the L2 normalization of q then scales it to the same norm as every other head, so the difference enters the recurrence at full weight. Value heads 12 and 13 read the recurrent state through key head 6 (gated-delta output difference 3.2 and 2.7, against 0.04 to 0.34 for the other heads). The gated RMSNorm (`RMSNormGated`) divides each value head's readout by its RMS before the `silu(z)` gate; head 13's mean square (2e-7 to 2e-6) is the same order as the norm's eps (1e-6), so the head's output follows the direction of a readout the head-6 difference has turned. Head 13 carries 98 to 99 percent of the squared difference of the gated-norm output.

Swapping key head 6 alone makes it causal (mlx-vlm, END 4096). The flipped single forward with only head 6 of its L2-normalized q taken from the 2048 split scores 0.0012; with the other 15 heads taken from the split instead it stays flipped (6.27). In the other direction head 6 from the single forward moves the 2048 split from 0.0051 to 0.23, and the other 15 heads leave it at 0.0056.

Per-op relative L2 of the scored row, split vs one forward, in visit 10:

| Op | mlx-vlm bf16, 2048 split vs single (END 4096) | mlxcel bf16, 1025 split vs single (END 2795) | mlx-vlm float32, 2048 split vs single |
|---|---|---|---|
| visit input | 6.7e-2 | 2.5e-2 | 1.9e-6 |
| q projection, key head 6 | 0.47 | 0.15 | |
| conv + SiLU, key head 6 | 1.10 | 0.35 | |
| L2-normalized q (all heads) | 0.32 | 0.085 | 9.4e-6 |
| gated-delta output, value head 13 | 2.68 | 1.19 | |
| gated-delta output (all heads) | 0.61 | 0.16 | 1.9e-5 |
| gated RMSNorm output | 2.25 | 0.64 | 3.1e-5 |
| visit output | 1.57 | 0.57 | 3.4e-5 |
| final NLL (single, split) | 7.06, 0.0051 | 0.0021, 5.57 | 0.0047, 0.0047 |

Gated RMSNorm output norm of value head 13 at the scored row: flipped runs 1.6 to 2.9 (mlxcel 1.63, 2.88, 2.89; mlx-vlm 2.24), unflipped runs 7.3 to 17.2, float32 14.8. Every run measured falls on one side or the other.

The gain of visit 10 is about the same in bf16 and float32 (input to output about 24x and 18x). Only the size of the seed differs: float32 starts at 2e-6, bf16 at 2e-2 or more, and from there the bf16 difference saturates at order 1 and decides the token.

## What decides the row

Three controls, each run in both implementations (bf16, CUDA, `MLX_ENABLE_TF32=0`):

- **Same visit-10 input, different widths.** Replacing the split run's visit-10 input with the single forward's input removes the split's result: visit 10's outputs then differ by at most 4e-3 between widths, and the token follows the single forward (mlx-vlm: 6.66 and 5.77 for the 2048 and 1025 splits with the flipped single forward's input; mlxcel: 0.0012 and 0.0015 for the 1025 and 2561 splits with its unflipped single forward's input).
- **Single width, split's visit-10 input.** One forward fed the split run's visit-10 input lands on the split's result (mlx-vlm 0.0052 from the 2048 split; mlxcel 5.30 from the 1025 split). The width of visits 10 to 55 does not decide the row; the visit-10 input does.
- **mlx-vlm's visit-10 input in mlxcel.** With mlx-vlm's single-forward visit-10 input, mlxcel's visit 10 matches mlx-vlm's bit for bit through the projections, conv, SiLU and normalizations, within 2.2e-3 after the gated-delta recurrence (the decay gate `g` already differs by 3.4e-4, and the two use different recurrence kernels) and 4.7e-3 at the MLP. mlxcel then flips like mlx-vlm (NLL 6.44, top tokens 2310, 1584, 19524; mlx-vlm 7.06 with 1584, 1767, 2310).

The widths only seed the difference. Visits 0 to 9 carry it from 6e-4 at visit 0 to 6.7e-2 at visit 9 (mlx-vlm, 2048 split), through bf16 GEMM and attention kernels whose reduction order depends on the number of rows in the forward. Between implementations the seed is the same size: mlxcel's and mlx-vlm's single forwards differ by 2.9e-2 at the visit-10 input.

## Results per implementation and split

Scored row 2794, target token 1140, END 4096 is the trace's 4096-token span and END 2795 makes the row the last token:

| Implementation | END | single | 1025 | 2048 | 2561 |
|---|---|---|---|---|---|
| mlx-vlm 4a59281a, bf16 | 4096 | 7.06 | 0.0013 | 0.0051 | |
| mlx-vlm 4a59281a, bf16 | 2795 | 0.0017 | 0.0037 | 0.0032 (2049) | 0.0023 |
| mlx-vlm 4a59281a, float32 | 4096 | 0.0047 | 0.0047 | 0.0047 | |
| mlxcel main 4799f0f65, bf16 | 4096 | 0.0029 | 0.0037 | 0.0038 | |
| mlxcel main 4799f0f65, bf16 | 2795 | 0.0021 | 5.57 | | 4.87 |
| mlxcel main, `MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0` | 4096 | 0.0005 | 0.0050 | 0.0076 | |
| mlxcel main, `MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0` | 2795 | 0.0002 | 0.0010 | | 4.09 |

## Which commit moved the trace row

The trace's original flip (NLL 2.53 with the 2048 + 2048 split, reported after #3945) reproduces with the probe at `78efcb31b`, the parent of #3890, and is gone at #3890 itself (`a105316b1`). The commits between #3945 (`eeeadb5bf`) and `78efcb31b` change only the decode SDPA (#3949), benchmark scripts, a `serde_json` lockfile bump and documentation.

| Commit | END 4096: single, 2048, 1025 | END 2795: single, 1025, 2561 |
|---|---|---|
| `78efcb31b` (before #3890) | 0.0020, **2.53**, 0.0018 | 0.0017, **4.91**, **4.61** |
| `a105316b1` (#3890) | 0.0029, 0.0038, 0.0041 | 0.0021, **5.47**, **4.87** |
| `a105316b1`, `MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0` | 0.0005, 0.0076, 0.0066 | |
| `4799f0f65` (main) | 0.0029, 0.0038, 0.0037 | 0.0021, **5.57**, **4.87** |

#3890 changed both paths SenseNova's head-dim-256 full-attention prefill can take on GB10: a square bf16 prefill (one forward, or a first piece) now runs cuDNN, and the unfused fallback, which a cached piece such as the trace's second 2048 takes, now keeps its scores in float32 instead of bf16. The float32 scores are enough to remove the 2048-split flip: with the cuDNN extension switched off the split still scores 0.0076. Whether cuDNN alone would have removed it was not measured. It moved which splits flip; the 1025 and 2561 splits with the row last flip before and after it.

The float32 answer is the target (NLL 0.0047), so the flipped results are bf16 errors, not a better prediction. Which split flips moves with any change to a prefill kernel (the cuDNN switch moves the 1025 split from 5.57 to 0.0010 and leaves the 2561 split flipped), so neither prefill configuration measured makes the row stable in bf16.

## Why there is no code change

mlxcel's visit 10 computes what mlx-vlm's visit 10 computes from the same input, and both implementations flip on this row for some split. The amplification is a property of the checkpoint at this row (one query head whose difference the conv and the normalizations carry into a renormalized value head), not of a kernel. Running the model in float32 removes the flip by shrinking the seed; the controls above show that the visit-10 input alone decides the token, so a float32 visit 10 fed bf16 visits 0 to 9 would still receive the seed. Trace comparisons that count this row as a disagreement are counting a bf16 rounding outcome.

## Reproduce

```bash
cargo build --profile test-fast --features cuda --example split_row_probe
export MLX_ENABLE_TF32=0
git show fdca3e58d:docs/benchmarks.md > /tmp/corpus.md
CORPUS=/tmp/corpus.md
target/test-fast/examples/split_row_probe models/SenseNova-Loop-9B $CORPUS 2794 4096 - 2048 1025
target/test-fast/examples/split_row_probe models/SenseNova-Loop-9B $CORPUS 2794 2795 - 1025 2561
```

The per-op tables came from scratch instrumentation that is not in the tree: mlxcel recorded the scored row of each sub-op of visit 10 (hooks in `run_visits`, `MhcPair::forward_block` and `Qwen35GatedDeltaNet::forward_hidden_internal`) and could replace the visit-10 input with a recorded one; the mlx-vlm side, which also ran the head-6 swap, monkeypatched `DecoderLayer.__call__` and `Qwen3_5GatedDeltaNet.__call__` of `mlx_vlm.models.sensenova_loop` and `qwen3_5` the same way. Both ran on GB10 (CUDA).

Not run: Metal and ROCm.
