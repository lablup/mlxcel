# Bundled DeepSeek-V4.1 DSpark decoding

[PR #3686](https://github.com/lablup/mlxcel/pull/3686) implements the text-generation path in [issue #3262](https://github.com/lablup/mlxcel/issues/3262). A checkpoint containing the final MTP stage's Markov head can serve as its own drafter. The CLI and server use the binary-side loader, and packed Markov factors and MoE expert weights retain their scales and biases. Each speculative verification step records the target cache so rejecting a suffix restores the state after the accepted prefix.

## Real-checkpoint validation

An M3 Ultra with 512 GB of unified memory loaded `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit`. Ordinary CLI generation, CLI with `--draft-model`, and server `/completion` with `--model-draft` used the raw prompt “Explain the Sinkhorn algorithm briefly.” at temperature zero. All three returned identical 128 token IDs and identical UTF-8 text. The CLI and server each accepted 8 of 15 proposed tokens over 119 rounds. In this single CLI run, ordinary generation reached 9.84 tokens/s and speculative generation reached 8.47 tokens/s.

The text contained substantial repetition. A separate mlx-vlm run on the same prompt IDs produced a different greedy sequence. The equivalence verified here is between mlxcel decoding modes. Image generation was outside this text test.

## Regression coverage

The checkpoint exposed a renamed engram projection, misaligned per-layer hash multipliers and negative padding at partial index blocks. Focused tests cover these cases and the grouped affine expert layout. The speculation tests also exercise partial acceptance, nested transactions and invalid commit lengths.
