# Technical Report: PR #4167 - Seeded MTP sampling keyed by absolute position

**Date**: 2026-12-21
**Status**: Complete (closes #4154; Metal and ROCm verification follow up in #4168, MTP verify gaps in #4169)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes the output of seeded unfiltered MTP requests; every other request keeps main's path)

## Executive Summary

#4153 keyed seeded sampling by seed and absolute position so a seeded request draws the same tokens alone or in a batch, but MTP speculative decoding was left out. Investigation showed the issue's premise was wrong: MTP verify never read the global RNG at all. It took the argmax at every verify position whatever the sampler, and only the first bonus token was sampled, so a seeded sampled MTP request followed the argmax after its first token. Seeded, unfiltered MTP requests now sample every position with the keyed draw and accept a draft while it equals that draw.

## 1. Technical Decisions

- **Acceptance rule.** A draft is accepted while it equals the keyed draw at its position, the same rule DFlash's sampled verify uses. For identical logits the emitted tokens then equal plain keyed decode for any block width and any batch.
- **Positions.** `MtpTarget::verify_forward` takes the block's draw position (`prompt_len + emitted`), `verify_forward_batched` one per row (row prompt length plus emitted). Classic decode keys at `prompt_len + generated`, so the same token index gets the same key. `sampling_keyed::keyed_block_tokens` draws a `[B, K, V]` block, or returns `None` outside the keyed scope.
- **All seven targets.** gemma4 (B=1, rows, batched), glm4_moe_lite, inkling, mellum, nemotron_h, qwen3_5 and qwen4_exp draw the first bonus with `sample_token_optimized_at` at the prompt length and the verify block with the keyed draw; batched seeds use `sample_seed_rows_keyed`.
- **Scope gate.** The predicate is #4153's `keyed_draw_eligible` (seeded, temperature above 0, top-k 0, top-p 1, min-p 0). Keyed requests skip the #3425 classic-step fallback and tree rounds, which carry no draw position.

## 2. Changes during review

The review found no CRITICAL or HIGH issue. It qualified the CHANGELOG and `docs/CONTINUOUS_BATCHING.md`, which had claimed batch invariance unconditionally: keying fixes the draw, not the logits, and verify-forward logits differ from single-token decode by up to 0.44 nats on Gemma 4 12B, so a seeded MTP request can diverge from classic decode and from its own concurrent run. It added a test that fails if the keyed skip of the classic fallback is removed, and corrected three stale comments or log lines.

## 3. Verification

- Fixed-logit tests: a keyed MTP request emits plain keyed decode for block sizes 2 to 5, greedy and oracle drafters, with probe rounds and end tokens; a keyed row emits the same tokens alone and inside a ragged batched window; unkeyed samplers keep the argmax verify.
- Real model (gemma-4-12b-it-4bit with its assistant drafter, GB10): the branch samples non-argmax tokens at verify positions where main took the argmax; repeated and concurrent identical requests are deterministic; seeds 1 and 4 matched alone and concurrent, seed 3 diverged at token 56 with differing logprobs for the same candidates.
- Unkeyed paths against main with release binaries: greedy output byte-identical on Gemma 4 (MTP bursts running) and Qwen4-35B-A3B (classic path). Seeded filtered requests are not reproducible across fresh servers on main itself, so they could not serve as a comparison (recorded on #4169).
- Throughput, interleaved with a main-vs-main null arm, three rounds, concurrency 1, decode tok/s: seeded branch 26.7 to 28.0, main 24.4 to 26.5, null arm 26.5 to 26.9; greedy branch 28.9 to 30.1, main 26.9 to 27.3, null arm 26.7 to 29.7. Both within the null spread. Seeded MTP stays about 1.65x classic decode (16.3 to 16.7).
- Integrated gate on the merged branch (GB10, CUDA, `--test-threads=1`): mlxcel-core lib 2990 passed, root lib 16087 passed, the 7 ignored real-model MTP target tests and `tests/qwen38_mtp_chain_parity.rs` (7) passed, `tests/speculative_parity.rs` 13 of 14. The suites ran with the `honest` quantized-plane tests skipped and with one Gemma 4 batched parity test failing; all three fail identically on main (an unimplemented CUDA qmm shape and a scheduler-owned state panic) and are tracked separately. Clippy over lib, tests, examples and benches passes.

## 4. Known Limits

- Verify-forward and decode logits differ on real models, B>1 MTP windows did not form on the server, and unseeded or filtered sampled MTP still follows the argmax after the first token (#4169).
- MTP verify applies the token bias but not history penalties; with penalties a keyed MTP request matches plain decode only at its first token.
- A batched window needs one sampling config with an equal seed, so mixed seeded and unseeded rows cannot share a window.
- Only CUDA was tested; Metal and ROCm are #4168.
