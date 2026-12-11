# GLM-5 Next step-grown sparse-layer caches (M3 Ultra, 2026-12-11)

Issue #3880. GLM-5 Next sparse layers used to concatenate their whole `[1, S, 512]` latent history on every decode token. They now write one row into a buffer grown in 256-token steps, in place when the layer's own last write produced the buffer (the #1959 proof). This file records decode throughput before and after on the real checkpoint.

Host: Apple M3 Ultra, 512 GB, Metal, up 19 days. Checkpoint: `models/GLM-5.3-Flash-4bit` (45 layers, 11 sparse with their own indexer, 34 KDA; about 198 GB resident). Before is `origin/main` at `dd7e845e5`; after is `4f42606ee` (the change itself; the follow-up commit only adds a state check in `LayerCache::take`). Both are release builds of `mlxcel-bench-decode`, run as `-p x -n 64 --warmup-tokens 8 --ignore-eos --prompt-tokens N`, greedy, one process per run, all runs serialized under the shared GPU lock in one window, in the order shown.

## Decode tok/s

| Prompt tokens | Run order | Before | After |
|---|---|---|---|
| 2048 | round 1 (B A A B) | 4.52, 4.55 | 4.55, 4.36 |
| 2048 | round 2 (A B A B) | 4.54, 4.53 | 4.53, 4.54 |
| 16384 | round 1 (B A A B) | 4.45, 4.50 | 4.53, 4.54 |

The 4.36 run at 2048 tokens overlapped two `cargo` builds from review agents (load average 13; every other run had a load average between 1 and 9). Round 2 ran with no other work on the host, and there the two builds match to within 0.01 tok/s.

At 16384 tokens both after runs are faster than both before runs: a mean of 4.535 against 4.475 tok/s, a gain of 1.3%. The MLX allocator cache after the measured pass was 14.6 GB after the change and 17.8 GB before it, in both 16k pairs, because the concatenation no longer leaves a superseded history buffer behind on every step. The phase peak was 211.76 GB after and 211.83 GB before.

## Reading

The gain is small because the copy was small next to the step: 11 layers x 16384 x 512 x 2 bytes is 176 MiB per token, about 0.2 ms of memory bandwidth against a 220 ms decode step dominated by the 288-expert MoE and the 34 KDA layers. The copy grows linearly with context, so the saving matters more at longer contexts than the ones measured here. Prefill was unchanged at both lengths (about 154 tok/s at 2048 and 142 tok/s at 16384).
