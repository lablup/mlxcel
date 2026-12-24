# Technical Report: PR #3780 - DeepSeek V4.1 text generation

**Date**: 2026-12-04
**Status**: Completed
**Languages**: Rust
**Risk Level**: Low

## Conversation format and numerical changes

The MLX 2-bit conversion omitted its chat template. A plain CLI question therefore reached the decoder without the trained user and assistant markers. CLI and chat API requests now use the official template when the conversion omits it. The fallback selects direct answers by default and accepts explicit reasoning requests.

The decoder rounds linear inputs in FP8 blocks of 32 and applies each MoE routing weight before rounding the expert activation for its down projection. Local attention uses per-head sinks in the query dtype. Compressed attention combines window and pool scores with a shared normalizer. Window-sized prefill chunks retain the preceding keys required by their first query.

## Checkpoint results

On an M3 Ultra, the 2-bit checkpoint returned 파리 and stopped when asked for the capital of France in Korean. Given the same Sinkhorn question, ordinary and DSpark decoding agreed on all 128 greedy tokens. The chat API returned the same 614 bytes. Both mlxcel and mlx-vlm repeated parts of longer explanations and produced different continuations.

All 103 focused tests passed. The full local workspace run passed 18,844 tests. Its one Laya parity failure also occurred with the pre-change binary on the same checkpoint, with a score of 1.1712 against the fixture value of 1.1694.
