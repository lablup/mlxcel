# PR #4461 - Compile more OpenXLA decode graphs for Metal

**Date**: 2026-12-25
**Status**: Complete (closes #4452)
**Languages**: Rust, Markdown, YAML
**Risk Level**: Medium (Metal only: some decodes change compile flags, and some models and context capacities are now refused)

## Executive Summary

IREE 3.14.0 cannot lower some of the dispatches its aggressive fusion creates for Metal, so several decode graphs failed to load with `failed to legalize operation 'memref.alloc'`. Those decodes now use the default fusion flags, chosen from graph features instead of model families. While checking the results, the work found sizes at which IREE computes wrong values on Metal without an error. A load now refuses them. This includes Gemma 4 31B, which main loads for single requests.

## 1. Fusion rule

`Config::metal_decode_needs_default_fusion` replaces the Kimi-Linear exclusion.

| Decode | Fails on main | Example |
|---|---|---|
| Key mask read by one attention layer | tiny fixtures at 4 and 8 rows, some at 1 | Cohere2, LFM2, Nemotron-H, PLaMo 2 |
| 4 or 8 rows, hidden size above 4096 or with an odd part above 32 | yes | Nemotron-Nano-9B-v2 |
| MoE with more than 56 experts, except odd multiples of 32 | yes | Gemma 4 26B-A4B |

The released Command R7B, LFM2, Nemotron-H-4B and PLaMo 2 1B decodes did not fail and keep aggressive fusion. The rule was derived from 59 widths and 27 expert counts, compiled with both flag sets, and it covers every failure among 1548 graphs.

## 2. Refusals

`Config::check_metal_buffers` runs on every load of either engine, on Metal only.

| Case | Limit | Example |
|---|---|---|
| Token or per-layer embedding, f32 | 4 GiB | Gemma 4 31B (5.25 GiB), Gemma 4 E2B (8.75 GiB) |
| K or V cache, f32 | 4 GiB | Gemma 4 12B, 4 rows of 4096 tokens; the server falls back to a smaller capacity |
| Stacked expert weight, f32 | 3 GiB | gpt-oss-120b (3.96 GiB) |
| Context capacity not a multiple of 16, for a prefill that runs in one pass | heads x capacity² over 2^27 | Llama 3.2 1B in one pass was wrong at 3000 and right at 3008 |

## 3. Design decisions

- **Refuse instead of answering wrong.** Gemma 4 31B misreads every token id from 199729 on. The compile fix alone would have turned its batch load error into wrong tokens. The message names the MLX backend and the CPU device.
- **Limits are measured.** Each comes from inputs that must give equal results, such as copies of one table row on both sides of the limit. The README has the full tables.
- **The capacity rule skips chunked prefills.** #4449 landed during review and runs most prefills 1024 tokens at a time, so their attention scores always span whole chunks. With the check off, Llama 3.2 1B then gave the right tokens at 2049, 2500, 3000 and 5793. The rule stays for the families that still prefill in one pass, such as MLA models and the Gemma 3 image mask.
- **One place for the device setup.** `ragged_runtime_config` reads the config, checks it and calls `set_ragged_device`, so a test now covers that call.

## 4. Results

Apple M3 Ultra, IREE 3.14.0, Metal.

- Gemma 4 26B-A4B 4-bit: main cannot load it. With the compile fix, four requests give the same tokens as one at a time, at 3.03 against 1.67 tok/s. This ran before the refusal commits.
- After merging #4449, whose Metal path had not been run: Llama 3.2 1B 4-bit gives the same tokens at 2048, 3008 and 4096 as on the CPU at 2048, for prompts of 30 to 1500 tokens, batched and one at a time. Capacity 8192, which exceeded the macOS GPU time limit before, now works, and so does Gemma 4 26B-A4B at 2048.
- Logits of the newly compiling 4-row graphs agree with IREE on the CPU (f32 relative error at most 2e-5).

## 5. Verification

The merge commit lists the final tests. Each new test fails with its rule disabled. No CI job runs the Metal compile tests, and `ci.yml` now says so. Not run: CUDA and ROCm hardware, whose flags do not change, and Nemotron-Nano-9B-v2 with real weights.

## 6. Open follow-ups

- MoE routers of 64 to 320 experts at a small top-k do not compile for Metal with either flag set: Nemotron-3-Nano-30B-A3B, GLM-4.7-Flash, DeepSeek-V2-Lite, GigaChat3.
- A long one-pass prefill can exceed the GPU time limit of macOS, as Gemma 4 26B-A4B does at a capacity of 1024.
- Gemma 4 31B, E2B and E4B need split or f16 tables to run on Metal.
- The PLaMo 2 1B prefill does not compile for Metal at 256 tokens.
