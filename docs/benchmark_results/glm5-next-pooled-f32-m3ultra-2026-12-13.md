# GLM-5 Next float32 pooled keys (M3 Ultra, 2026-12-13)

Issue #3895, a follow-up to [the step-grown caches](glm5-next-sparse-cache-m3ultra-2026-12-11.md). The pooled indexer scores every valid pool in float32, so with half-precision pools each decode token cast the whole pooled-key buffer. The buffer is now stored in float32 and only newly completed pools are cast. This file records 16k decode before and after on the real checkpoint.

Host: Apple M3 Ultra, 512 GB, Metal. Checkpoint: `models/GLM-5.3-Flash-4bit`. Before is `69ce1c988`; after is `4b58e9fdc`. Both are release builds of `mlxcel-bench-decode`, run as `-p x -n 64 --warmup-tokens 8 --ignore-eos --prompt-tokens 16384`, greedy, one process per run, serialized under the shared GPU lock, in the order shown.

## Decode tok/s at 16384 prompt tokens

| Round (order) | Load average at start | Before | After |
|---|---|---|---|
| 1 (B A A B A B B A) | 3 to 15 | 4.52, 4.53, 4.51, 4.57 | 4.41, 4.51, 4.55, 4.53 |
| 2 (A B B A) | 0.6 to 5 | 4.53, 4.51 | 4.52, 4.54 |
| Median, 6 runs each | | 4.52 | 4.52 |
| Mean, 6 runs each | | 4.53 | 4.51 |
| Range | | 4.51 to 4.57 | 4.41 to 4.55 |

Decode speed is unchanged. Round 1 ran under a high CPU load average, so round 2 repeated the comparison once the host was quiet, and there the two builds match to within 0.03 tok/s. The 4.41 run is the only one outside 4.51 to 4.57. Prefill averaged 141.4 tok/s before and 141.1 after, and the MLX phase peak was 211.76 GB in every run.

## Why the released checkpoint does not move

The cast was already a no-op on this checkpoint. Its `config.json` declares `bfloat16` and its norms are BF16, but the `scales` and `biases` of every quantized layer are F16. MLX promotes a bf16 and f16 pair to float32, so the sparse layers run in float32: reading the state slots on `69ce1c988` after a 600-token prefill and one decode token showed float32 for `latent`, `pool_key`, `pool_gate` and `pooled` on layers 3, 7 and 43. These runs therefore show that the change costs nothing here, not what it saves. The saving applies to a checkpoint whose activations stay in half precision, where the removed cast was about 2 MiB per indexer layer per token at 16k context; no such GLM-5 Next checkpoint was on this host to time.

The same promotion means `kv_arch` underestimates the sparse state of this checkpoint: the declared `bfloat16` sizes the latent at two bytes per element, and the runtime stores four. That is not changed here, because a declared dtype still decides the size.
