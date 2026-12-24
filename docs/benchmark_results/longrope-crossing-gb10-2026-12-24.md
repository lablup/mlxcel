# Decode across the LongRoPE threshold, GB10 CUDA (2026-12-24)

Issue #4381. Phi-3.5 rotates a sequence of up to 4096 positions with a short table and a longer one with a long table. Decode that crossed position 4096 switched the new tokens to the long table and left the cached keys on the short one, and the text broke down at once. mlxcel now encodes the sequence again with the long table at the crossing. This page records why, what it costs, and what the full-model drafter gained.

## Host

NVIDIA GB10, `--features cuda`, `test-fast` profile. Before is main at `f175ae056`; after is this change merged with it. Every GPU command ran under `gpu-lock`. Metal and ROCm were not run.

## Cause and choice of fix

Teacher-forced mean negative log-likelihood per token, over natural text and code, by position. Lower is better. Each arm holds 4096 positions rotated with the short table and then goes on as named; `re-encode` uses the long table from position 0, so its rows below 4096 are what a prompt already over 4096 gets.

| Positions | Switch in place (before) | Re-encode (adopted) | Stay short | Re-rotate cached keys |
|---|---|---|---|---|
| `phi-3.5-mini-instruct-4bit`, 8 texts | | | | |
| 3584 to 4096 | 1.75 | 1.85 | 1.75 | 1.75 |
| 4096 to 4160 | 9.50 | 1.75 | 1.64 | 2.20 |
| 4160 to 4352 | 9.82 | 1.32 | 1.25 | 1.58 |
| 4352 to 5120 | 9.75 | 1.83 | 4.04 | 1.99 |
| 5120 to 6144 | 9.85 | 1.75 | 8.56 | 1.86 |
| 6144 to 8192 | 10.14 | 1.77 | 10.41 | 1.85 |
| 8192 to 12288 | 10.29 | 1.55 | 10.14 | 1.57 |
| `phi-3.5-moe-instruct-4bit`, 4 texts | | | | |
| 4096 to 4160 | 8.55 | 0.82 | 0.75 | 1.04 |
| 4352 to 5120 | 8.97 | 0.98 | 2.81 | 1.10 |
| 6144 to 8192 | 9.12 | 0.99 | 9.06 | 1.02 |
| `phi-3.5-vision-instruct-4bit`, text only, 4 texts | | | | |
| 4096 to 4160 | 6.15 | 1.64 | 1.62 | 1.69 |
| 4352 to 5120 | 7.23 | 1.88 | 1.87 | 1.88 |
| 6144 to 8192 | 7.69 | 1.68 | 1.70 | 1.70 |

- **Cause:** mixing the tables. The same tokens and weights read normally when all keys share the long table.
- **Staying short** is slightly better for the first 250 positions, then collapses on mini and MoE. On Vision it holds up to 8192, the longest length measured there.
- **Re-rotating** the cached keys avoids the prefill, but the values were computed with the short table. It is worse than re-encoding right after the crossing, and code continuations lost or repeated a few tokens there.
- **Choosing the table from prompt plus `max_tokens`** was not measured. It would change the output of every short reply that allows a long one.

## Text at the crossing

`phi-3.5-mini-instruct-4bit`, temperature 0, 128 tokens, 10 prompts of 4040 to 4092 tokens and two 3000-token controls (`longrope-crossing` prompts of #4371).

| Path | Before | After |
|---|---|---|
| `mlxcel generate` | 10 of 10 break down into punctuation, blank lines or repeated `if` | 10 of 10 coherent |
| `--prompt-lookup`, `MLXCEL_SDPA_DETERMINISTIC=1` | | identical to plain text on all 12 |
| `mlxcel-server`, one request at a time | 10 of 10 break down | 10 of 10 coherent |
| `mlxcel-server`, batch of 4, two rows cross | both crossing rows break down | all coherent |
| Controls | | byte-identical to before |

The server ran with paged KV (the default with `--parallel 4`), with dense KV and with `--draft-kind prompt-lookup`. In a five-turn chat whose third reply crosses 4096, that reply broke down before and is coherent now, and turn 4 reuses 4833 cached tokens where it reused none.

`phi-3.5-moe-instruct-4bit` (4060 and 4085 tokens) broke down before and is coherent now. `phi-3.5-vision-instruct-4bit` with an image and a long code prompt stopped in the middle of an identifier before and goes on now. `phi-4-multimodal-instruct` with an image broke down into digits and single letters before and is coherent now. Phi4 SigLIP was not run.

With `--context-shift` on a 2048-token window, Phi-3.5 mini text degrades before position 4096 with and without the change, so the quality of a re-encoded shifted window could not be judged; the run completed without error.

## Cost

The crossing row pauses for one prefill of 4096 tokens, once per sequence: 696 to 735 ms on Phi-3.5 mini in `mlxcel generate`, a longest token gap of 747 to 844 ms on the server, and 1.2 s when two rows cross together. The server runs one prefill chunk per tick, so the longest gap of the rows that do not cross stayed at 313 and 340 ms (314 and 330 ms before; it comes from other rows' prompt prefill). Single runs with an image paused 947 ms on Vision and 791 ms on Phi4MM.

## Full-model drafter

`FullModelDrafter` fed its context in chunks without announcing the whole length, so a context over 4096 tokens held keys from both tables. Drafter `phi-3.5-mini-instruct-4bit`, 256 tokens, temperature 0:

| Target | Prompt | Acceptance before | After | tok/s before | After |
|---|---|---|---|---|---|
| Phi-3.5 mini (drafts for itself) | code, 5305 tokens | 0.005 | 1.000 | 7.2 | 28.4 |
| | docs, 6904 tokens | 0.012 | 1.000 | 6.6 | 23.3 |
| | article, 5730 tokens | 0.009 | 1.000 | 7.0 | 25.6 |
| Phi-3.5 MoE | code, 5305 tokens | 0.004 | 0.531 | 4.1 | 10.8 |
| | docs, 6904 tokens | 0.005 | 0.665 | 3.9 | 10.5 |
| | article, 5730 tokens | 0.005 | 0.564 | 4.2 | 10.5 |
| | copy, 4057 tokens, crossing in decode | 0.046 | 0.971 | 5.3 | 12.9 |

Drafting for itself is a check, not a use case. The rates are single runs and only show the scale.

## Reproduce

```bash
cargo run --profile test-fast --features cuda --example longrope_crossing_probe -- models/phi-3.5-mini-instruct-4bit nll 12288 <text files>
cargo run --profile test-fast --features cuda --example longrope_crossing_probe -- models/phi-3.5-mini-instruct-4bit gen 256 <prompt files>
```

Per-text values, text hashes, server gaps, chat cache hits and drafter counts are in [data/longrope-crossing-gb10-2026-12-24](data/longrope-crossing-gb10-2026-12-24/).
