# Technical Report: PR #4634 - A MIR block length of 6 on quantized checkpoints

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge
**Languages**: Rust, Python (benchmark script), documentation
**Risk Level**: Low (changes the default draft length of one decode mode, on Apple GPUs with a quantized checkpoint only; the verification still decides every token)

## Executive Summary

MIR's `linear_speculative` mode now also accepts a block length of 6, and uses it by default on Apple GPUs when the checkpoint has any quantized weight. Any other checkpoint keeps 8 there, and CUDA and ROCm keep 16. On an M3 Ultra, 6 was 10% faster than 8 on a 4-bit checkpoint over 24 prompts. Block diffusion does not accept 6.

## 1. Behavior

| Mode | Lengths | Default on Apple GPUs | Default on CUDA and ROCm |
|---|---|---|---|
| `linear_speculative` | 6, 8, 16, 32 | 6 quantized, 8 otherwise | 16 |
| `diffusion` | 8, 16, 32 | 16 | 16 |

- A given `--diffusion-block-length` always wins over the default.
- MIR was trained with 8, 16 and 32. In block diffusion the drafted tokens are the answer, so 6 is refused there before the model loads, in `mlxcel generate`, `mlxcel serve` and `mlxcel-server`, router mode included. In self-speculation the causal pass decides every token, so the length changes the speed only.
- A checkpoint counts as quantized when any weight name ends in `.scales`.
- The server's startup log and `mlxcel generate --profile` name the block length in use.

## 2. Why the Length Depends on Quantization

A longer block gets more tokens accepted per round and costs more per pass. On a quantized checkpoint, reading the weights takes less of a pass, so the slots of a block weigh more and a shorter block pays. This is the explanation of the measured difference; the split of a pass between weight reads and slots was not measured separately.

## 3. Measurement History

All runs: M3 Ultra, greedy, 128 tokens.

1. **3 prompts, lengths 3 to 8.** Lengths 3, 4 and 5 were not clearly better than 6.
2. **12 prompts.** 6 was 11% faster than 8 on 4-bit and 4% faster on bf16.
3. **24 new prompts** (eight each of code, English and Korean), one run each in alternating order, on a build with the changes of #4631 and #4632:

| Prompts, tok/s | bf16, 8 | bf16, 6 | 4-bit, 8 | 4-bit, 6 |
|---|---:|---:|---:|---:|
| Code | 47.7 | 44.2 | 50.4 | 52.9 |
| English | 28.3 | 29.5 | 30.1 | 34.4 |
| Korean | 32.5 | 33.3 | 36.2 | 39.1 |
| All | 34.6 | 34.8 | 37.3 | 41.0 |
| Prompts where 6 is faster | | 13 of 24 | | 22 of 24 |

The third run confirmed the gain on 4-bit (10%) and did not confirm the one on bf16: the two lengths are level there, and code is 7% slower at 6. bf16 therefore keeps 8.

## 4. Self-speculation and `ar` at Near-ties

A related measurement used `examples/logit_trace` in contiguous mode, comparing one token per pass with 8 and with 16 per pass, over 640 positions each of English and Korean text.

| Checkpoint | Comparisons choosing another token | Largest top-two gap among them |
|---|---|---:|
| 4-bit | 26 of 2,560 | 0.16 |
| bf16 | 5 of 2,560 | 0.01 |

None was at a decided position (a gap of 2 or more). So 4-bit self-speculation can return other tokens than `ar` at near-ties. This is rounding between pass widths, and this PR does not change it.

## 5. Review Fixes

- The server's startup log printed only the flag, and `--profile` no length, although the default now depends on the weights.
- In router mode, block diffusion with a length of 6 started, loaded the checkpoint and answered every request with HTTP 500. The router now refuses it at startup.
- `scripts/bench_mir_modes.py --blocks 06` stopped at block diffusion because lengths were compared as text.
- Tests were added for the server refusal, for a block of 6 at the pooled-window boundaries and at the end of the token budget, and for quantization detection with affine and legacy-named modules.

## 6. Verification

- On `62e30c39d`, 592 affected tests pass (7 ignored), and fmt and workspace clippy pass.
- The default resolves to 6 with the 4-bit checkpoint in `mlxcel generate` and `mlxcel-server`, and to 8 with bf16.
- bf16 self-speculation at 6 returned the token IDs of `ar` on the three prompts of `scripts/bench_mir_modes.py`.

## 7. Limits

- The speed was measured on one 4-bit checkpoint (an mlx-vlm conversion with MXFP4 experts and MXFP8 attention), one M3 Ultra, 128 tokens, one run per prompt. Other quantizations and Apple chips were not measured.
- CUDA and ROCm were not run.
- A router load without a WebUI load profile still skips the other startup checks of the decode modes, such as `--max-batch-size` above 1. This is older than this PR and was read in the code only.
