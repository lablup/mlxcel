# Technical Report: PR #3638 - Loading Hugging Face InternVL 3.5 checkpoints

**Date**: 2026-12-01
**Status**: Completed
**Languages**: Rust
**Risk Level**: Low

PR #3638 · Issue #2393 · 2026-12-01

## Summary

The Hugging Face InternVL 3.5 layout combines an InternViT tower and pixel-shuffle projector with a Qwen3 text decoder. The `internvl` model type now routes image requests from the CLI and server through the existing InternVL runtime.

## Checkpoint compatibility

The older `internvl_chat` checkpoint stores a fused vision attention matrix and names the projector layers by index. In the HF layout the query, key and value matrices are separate and the projector uses named layers. The loader groups the three projections by layer and parameter, checks their shapes, and concatenates the rows in Q/K/V order. This applies to both weights and biases. Quantized vision tensors produce an error identifying the tensor. The decoder and projector retain their original quantization metadata.

## Numerical and prompt behavior

The HF tower and projector use tanh GELU. The projector uses the upstream LayerNorm epsilon of 1e-5. The existing InternVL Chat path keeps its exact GELU and checkpoint-specific epsilon. HF configuration validation rejects unsupported text backbones and vision normalization options before loading weights.

The processor uses checkpoint-defined tile limits. The loader checks the declared image sequence length against the feature grid and reads the image token ID from the model configuration. These values determine how many image placeholders the shared prompt builder inserts for each tile.

## Regression coverage

Tests exercise detection, Q/K/V row ordering, projector and decoder key mapping, and rejection of quantized vision tensors. A synthetic projector compares the two activation selections on identical input.

## Real-model validation

On the CPU backend, all 54 focused InternVL and LLM-jp-VL tests passed. With the published 1B 4-bit weights, the CLI and the in-process server both described two men in black suits on a sports field. Greedy decoding produced the same 64-token response.

The Rust trace and mlx-vlm expanded the image prompt to the same 271 token IDs. Tanh GELU matched the reference's top prediction at all 18 continuation positions, including all three with a reference logit gap of at least 2.0. Rebuilding with erf for both HF activation sites changed one prediction at a gap of 0.125 and retained all three decided predictions.
