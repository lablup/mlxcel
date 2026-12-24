# Technical Report: PR #3809 - DeepSeek V4.1 Flash attention parity

**Date**: 2026-12-06
**Status**: Completed
**Languages**: Rust
**Risk Level**: Low

The target decoder now rounds each group of 32 activations before the grouped output projection. The flattened MLX Flash configurations also omit the native YaRN settings. When a matching export has neither rotary configuration field, compressed layers use a factor of 16, an original context of 65,536, and beta values of 32 and 1. Window-only layers continue to use ordinary RoPE.

All 105 focused tests passed. On an M3 Ultra, a 192-token greedy generation from the unmodified 2-bit pack matched a control using the native YaRN settings token for token. Offloading the Engram tables preserved all 192 tokens. Resident allocations after load fell from 218.81 to 161.58 GiB, with decode throughput of 6.02 and 5.67 tokens per second respectively in one run per mode. The Sinkhorn prompt still produced a repeated and incorrect explanation.
