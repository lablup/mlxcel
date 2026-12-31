# MIR-11B-preview and Gemma 4 12B IT QAT on Apple M5 Max

MIR self-speculation at its default block of 8 decoded **30 to 51 tok/s**,
1.4× to 2.4× Gemma AR. It returned the token ids of MIR AR on code and Korean,
and left them after 12 tokens on English.

Median decode tok/s, bf16 checkpoints computed in bf16
(`MLXCEL_KEEP_BF16=1`), 384 generated tokens, with the share of distinct
4-token windows in parentheses:

| Checkpoint and mode | Code | English | Korean |
|---|---:|---:|---:|
| Gemma AR | 21.1 (84%) | 21.1 (95%) | 21.0 (99%) |
| MIR AR | 21.8 (88%) | 21.7 (91%) | 21.8 (77%) |
| MIR self-speculation, block 8 (default) | 51.3 (88%) | 30.0 (96%) | 32.0 (77%) |
| MIR self-speculation, block 16 | 50.3 (88%) | 25.4 (96%) | 29.1 (77%) |
| MIR block diffusion, block 8 | 19.6 (94%) | 21.4 (66%) | 25.2 (56%) |
| MIR block diffusion, block 16 (default) | 24.9 (33%) | 16.3 (91%) | 36.4 (26%) |

The block diffusion cells above 24 tok/s are repeated text, not a speedup. The
others were slower than MIR AR. EOS is suppressed, so an answer can run past its
natural end, which can add repetition. The two models use different tokenizers,
so a token can stand for different amounts of text.

Each cell is two runs, with a spread of at most 1.0% of the median. Computing in
f16 gave AR and self-speculation rates within 8% of these
([54 measurements](../../benchmarks/mir-modes-m5max-2026-12-30.csv)).

## Quantized checkpoints

MIR's NVFP4 export (12 GB, mostly 8-bit) against the NVFP4 (11.0 GB) and MXFP8
(12.6 GB) versions of Gemma, which bracket it in size. Self-speculation at its
default block of 6 decoded code 1.7× as fast as Gemma NVFP4 and matched it
within 4% on English and Korean.

| Checkpoint and mode | Code | English | Korean |
|---|---:|---:|---:|
| Gemma NVFP4 AR | 43.8 (83%) | 43.7 (96%) | 43.7 (98%) |
| Gemma MXFP8 AR | 38.4 (89%) | 38.5 (94%) | 38.4 (98%) |
| MIR AR | 38.0 (90%) | 38.0 (98%) | 38.0 (83%) |
| MIR self-speculation, block 6 (default) | 72.4 (86%) | 42.1 (93%) | 43.1 (83%) |
| MIR self-speculation, block 8 | 69.8 (90%) | 50.7 (58%) | 41.4 (83%) |
| MIR self-speculation, block 16 | 66.5 (90%) | 31.5 (97%) | 33.9 (83%) |
| MIR block diffusion, block 8 | 29.2 (88%) | 25.9 (96%) | 25.4 (94%) |
| MIR block diffusion, block 16 (default) | 33.3 (51%) | 21.4 (74%) | 36.0 (35%) |

Self-speculation at block 8 on English and block diffusion at block 16 partly
repeat text, so those rates are not speedups. On this export self-speculation can
leave the AR answer partway through: at block 6 it did so after 4 tokens on
code and 109 on English.

Each cell is two runs, with a spread of at most 1.4% of the median.

## Method

- MacBook Pro M5 Max, 128 GB, macOS 27.3.1, mlxcel 0.10.0-rc.1 with the
  change of [#4648](https://github.com/lablup/mlxcel/pull/4648), MLX `de54280a`.
- [lablup/MIR-11B-preview](https://huggingface.co/lablup/MIR-11B-preview/tree/3e77b7230d02d9443fd82522cff6bc0fad1bd6bc)
  and [mlx-community/gemma-4-12B-it-qat-bf16](https://huggingface.co/mlx-community/gemma-4-12B-it-qat-bf16/tree/9eada9196741f28a8e2b23c040fc564cbe37f070).
- [All 36 measurements](../../benchmarks/mir-modes-bf16-m5max-2026-12-31.csv), with
  the prompts, from:

  ```bash
  MLXCEL_KEEP_BF16=1 python3 scripts/bench_mir_modes.py ./target/release/mlxcel-bench-decode \
    models/mir-11b-preview --bench-decode \
    --baseline models/gemma-4-12b-it-qat-bf16 --blocks 8,16 --tokens 384 \
    --reps 2 --cooldown 45 --csv mir-modes.csv
  ```

- The quantized runs used the same build and cooldown,
  [MIR `nvfp4/`](https://huggingface.co/lablup/MIR-11B-preview/tree/3e77b7230d02d9443fd82522cff6bc0fad1bd6bc/nvfp4),
  [Gemma NVFP4](https://huggingface.co/mlx-community/gemma-4-12B-it-qat-nvfp4/tree/d551b4ea6dcb49a23e18a1932b2e41dc76ae9d7d)
  and [Gemma MXFP8](https://huggingface.co/mlx-community/gemma-4-12B-it-qat-mxfp8/tree/d8989284106d7dffb71f00823961d5e9220729cd).
  [All 48 measurements](../../benchmarks/mir-modes-quantized-m5max-2026-12-31.csv);
  the Gemma rows leave the fields that were not recorded empty.
- [What the rates count](../block-diffusion.md#speed-of-the-mir-modes): committed
  tokens only, without model loading or prompt processing.
