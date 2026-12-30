# MIR-11B-preview and Gemma 4 12B IT QAT on Apple M5 Max

MIR self-speculation at its default block of 8 decoded **28 to 50 tok/s**,
1.3× to 2.4× Gemma AR, and returned the token ids of MIR AR in every run.

Median decode tok/s, bf16, 384 generated tokens, with the share of distinct
4-token windows in parentheses:

| Checkpoint and mode | Code | English | Korean |
|---|---:|---:|---:|
| Gemma AR | 20.8 (84%) | 21.4 (95%) | 21.5 (97%) |
| MIR AR | 21.3 (88%) | 21.4 (97%) | 21.8 (77%) |
| MIR self-speculation, block 8 (default) | 50.0 (88%) | 27.9 (97%) | 32.7 (77%) |
| MIR self-speculation, block 16 | 50.4 (88%) | 24.0 (97%) | 29.0 (77%) |
| MIR block diffusion, block 8 | 19.5 (88%) | 18.1 (82%) | 35.0 (32%) |
| MIR block diffusion, block 16 (default) | 18.8 (89%) | 32.4 (34%) | 31.7 (33%) |

The block diffusion cells above 30 tok/s are repeated text, not a speedup. In
the other three it was slower than AR. EOS is suppressed, so an answer can run
past its natural end, which can add repetition. The two models use different
tokenizers, so a token can stand for different amounts of text.

Each cell is three runs. The spread was at most 3.8% of the median.

## Method

- MacBook Pro M5 Max, 128 GB, macOS 27.3.1, mlxcel 0.10.0-rc.1 at `109d82352`
  with the change of [#4646](https://github.com/lablup/mlxcel/pull/4646), MLX
  `de54280a`.
- [lablup/MIR-11B-preview](https://huggingface.co/lablup/MIR-11B-preview/tree/3e77b7230d02d9443fd82522cff6bc0fad1bd6bc)
  and [mlx-community/gemma-4-12B-it-qat-bf16](https://huggingface.co/mlx-community/gemma-4-12B-it-qat-bf16/tree/9eada9196741f28a8e2b23c040fc564cbe37f070).
- [All 54 measurements](../../benchmarks/mir-modes-m5max-2026-12-30.csv), with
  the prompts, from:

  ```bash
  python3 scripts/bench_mir_modes.py ./target/release/mlxcel-bench-decode \
    models/mir-11b-preview --bench-decode \
    --baseline models/gemma-4-12b-it-qat-bf16 --blocks 8,16 --tokens 384 \
    --reps 3 --cooldown 60 --csv mir-modes.csv
  ```

- [What the rates count](../block-diffusion.md#speed-of-the-mir-modes): committed
  tokens only, without model loading or prompt processing.
