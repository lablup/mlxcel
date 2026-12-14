# ROCm QMM defaults on gfx1151, 2026-12-15

Measurements behind three decisions that followed epic #3980: turn on
`MLX_ROCM_NVFP4_QMV_SMALL_ROWS` by default, keep `MLX_ROCM_QMV_DIRECT_ROWS`
off, and let `mlxcel tune --kernels --rocm-qmm` admit routes that change BF16
rounding when they are at least as accurate as the built-in rule.

Radeon 8060S (gfx1151), ROCm 10.1.0, release build of `3c37fb9d3` (serving)
and of this branch (examples and tuner). Every GPU command ran under
`scripts/rocm_gpu_guard.sh --hold`.

## NVFP4 small rows and affine direct rows

`serve_ab.py` starts `mlxcel serve --parallel AB_SLOTS` for each arm in a fresh
process and drives it with `serve_level` from `scripts/bench_rocm_pair.py`
(64-token prompts, greedy, `ignore_eos`, one warm-up round). Arms alternate
order per pair. The JSON files keep throughput, per-token latency and every
generated token id.

```bash
AB_MODEL=models/qwen3-4b-instruct-2507-nvfp4 AB_VAR=MLX_ROCM_NVFP4_QMV_SMALL_ROWS \
  AB_SLOTS=4 AB_CLIENTS=4 AB_PAIRS=5 AB_TAG=nvq4b-c4 python3 serve_ab.py "$out" direct
```

| File | Checkpoint | Switch | Clients | Result |
|---|---|---|---:|---|
| `serve_nvq4b-c2.json` | mlx-community/Qwen3-4B-Instruct-2507-nvfp4 | NVFP4 small rows | 2 | median 1.075x, streams identical |
| `serve_nvq4b-c4.json` | same | NVFP4 small rows | 4 | median 1.075x (1.026 to 1.121), streams identical |
| `serve_nvg31-c4.json` | mlx-community/gemma-4-31b-it-nvfp4 | NVFP4 small rows | 4 | 1.270x to 1.395x |
| `serve_direct.json` | mlx-community/Qwen3-8B-4bit | direct rows | 4 | 58.77 to 58.86 tok/s in both arms, streams identical |
| `serve_tr-e4b.json` | mlx-community/gemma-4-e4b-it-4bit | direct rows, under `rocprofv3 --kernel-trace` | 4 | 2 row copies off, 0 on, of about 152,000 dispatches |

`count_trace.py DIR` counts `strided_row_copy_kernel` and `qmv_wide_kernel`
dispatches in rocprofv3 result databases. A prompt-lookup run of Qwen3-8B
4-bit launched no row copies in either arm.

The NVIDIA ModelOpt build of Gemma 4 31B NVFP4 did not finish loading in 25
minutes: its F8_E4M3 block scales arrive decoded, so every layer takes the
single-threaded host transcode instead of the device path. The MLX-community
NVFP4 build loads directly.

## QMM route accuracy

`examples/qmm_route_error.rs` forces each route on real Qwen3-8B 4-bit weights
(layers 0, 17 and 35, all seven projections, rows 2 to 32, seeded activations
with eight 20x channels) and compares the BF16 product with the float32
product of the dequantized weights. `route_error.jsonl` has one line per
layer, projection, row count and route.

```bash
target/release/examples/qmm_route_error models/qwen3-8b-4bit 0,17,35 2,3,4,8,9,12,16,32
```

Relative RMS error against the exact product was 2.2e-3 for QMV and 1.7e-3
for WMMA and dequantization plus GEMM at every row count. The rule uses QMV up
to 8 rows and WMMA from 9.

## Model-level effect at nine rows

`examples/perplexity.rs` scored the WikiText-2 excerpt in nine-token chunks,
so every forward ran at nine rows, and wrote each row's log-probabilities
with `PPL_DUMP`. `kl.py DIR` compares the dumps.

```bash
MLXCEL_TUNING_PROFILE=$profile PPL_DUMP=lp_prof.bin target/release/examples/perplexity \
  models/qwen3-8b-4bit tests/fixtures/wikitext2_excerpt.txt 9 200
```

| Arm | Profile | KL from untuned, mean / p99 | Top-1 agreement | Perplexity |
|---|---|---|---:|---:|
| off2 | none | 0 / 0 (bitwise identical) | 100% | 273.43 |
| dqonly | `dqonly.json`: dequant + GEMM on the two 4096-input cells | 1.06e-3 / 5.3e-3 | 97.8% | 273.44 |
| allqmv | `allqmv.json`: QMV on every nine-row cell | 1.07e-3 / 5.2e-3 | 97.9% | 273.61 |
| prof | `../rocm_3996_gfx1151/full.json` | 1.11e-3 / 5.7e-3 | 98.7% | 273.77 |

The smallest per-product change (dequantization plus GEMM, 1.1e-4 from the
rule) moves the output distribution as much as the others, and `allqmv` is the
arithmetic an eight-row batch already gets. `perplexity.txt` has the summary
lines.

`serve_qmm.json` serves Qwen3-8B 4-bit with nine slots and nine clients, arms
off, profile and off again. Off against off already changed one or two of nine
greedy streams per round, and the profile changed the same number. Throughput
did not separate cleanly: the profile measured 22.2 to 25.9 tok/s, the off
arms 16.3 to 18.4 except one at 25.3.
