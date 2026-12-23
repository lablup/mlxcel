# Muse Glimmer assistant drafter with the request's sampler on M3 Ultra (2026-12-23)

Issue #4306. Until this change a request with the Muse Glimmer assistant drafter used its sampler for the first token only and printed the target's greedy continuation after it, so the sampled rows of [`muse-glimmer-drafter-backoff-m3ultra-2026-12-23.md`](muse-glimmer-drafter-backoff-m3ultra-2026-12-23.md) compared two different kinds of text. Now every token is drawn with the request's sampler, and the drafter proposes its argmax ([`speculative-acceptance.md`](../speculative-acceptance.md)). This record measures the speed and text of that rule.

Host: Mac Studio, M3 Ultra, 512 GB. Target `muse-glimmer-30b-4bit`, drafter `Muse-Glimmer-30B-assistant`, `mlxcel-server --parallel 4 --no-kv-unified -c 8192`, no `MLXCEL_MTP_ALLOW_INEXACT`. Each comparison ran both servers one after the other in one GPU-locked session. Aggregate tok/s over the whole request, prefill included, mean of all rounds. Equal length is 26 prompt tokens and 128 new ones on `/v1/completions`; mixed length is 69 to 74 prompt tokens and 256 new ones on `/v1/chat/completions`. Other builds ran on the host during part of the sessions.

## Unseeded requests against classic decode

Classic is the same binary without `--model-draft`. "Penalties" is `presence_penalty` 0.6 with `frequency_penalty` 0.2.

| Workload | B | Rounds | Classic | Drafter | Ratio |
|---|---|---|---|---|---|
| Equal length, temperature 0.7, top-k 40 | 1 | 5 | 34.79 | 38.12 | 1.10x |
| | 4 | 5 | 45.18 | 100.11 | 2.22x |
| Mixed length, temperature 0.7, top-k 40 | 1 | 4 | 35.54 | 46.67 | 1.31x |
| | 4 | 4 | 45.54 | 97.15 | 2.13x |
| Mixed length, temperature 0.7, top-k 40, penalties | 1 | 3 | 35.36 | 43.00 | 1.22x |
| | 4 | 3 | 43.91 | 91.63 | 2.09x |
| Mixed length, greedy with penalties | 1 | 3 | 36.08 | 48.70 | 1.35x |
| | 4 | 3 | 45.91 | 98.64 | 2.15x |
| Equal length, greedy | 1 | 3 | 34.84 | 47.34 | 1.36x |
| | 4 | 3 | 44.65 | 107.93 | 2.42x |
| Mixed length, greedy | 1 | 3 | 36.14 | 51.58 | 1.43x |
| | 4 | 3 | 43.31 | 106.21 | 2.45x |

The old rule measured 36.78 and 104.73 tok/s (equal length, B = 1 and 4) and 40.67 and 103.79 (mixed length) with temperature 0.7. That was another session and, after the first token, another text, so the differences (B = 1 faster, B = 4 slower by 4 to 6%) are not a clean comparison of the two rules. Two things did change: the draft is now the drafter's argmax instead of a sample, and every row is drawn on its own instead of by one argmax over the block. As before, most of the B = 4 gain is the classic step the rows share. A mixed-length sampled window of four 256-token requests took 25 to 28 drafted rounds and 192 to 202 classic steps.

## Seeded and greedy penalized requests against `always`

A greedy or seeded B = 1 burst runs its classic steps on the row-invariant kernel, so it is compared with a drafter-less server on the same kernel: `MLXCEL_GLIMMER_ROW_INVARIANT=always` with `--no-cache-prompt`. Temperature 0.7 and seed 4306 for the seeded rows. B = 1 ran 4 equal-length and 8 mixed-length prompts once each, B = 4 two rounds.

| Request | Lengths | B | Classic, `always` | Drafter | Ratio | Drafter text equal to classic |
|---|---|---|---|---|---|---|
| Seeded, no filter | equal | 1 | 30.07 | 39.66 | 1.32x | 4 of 4 |
| | | 4 | 35.08 | 105.48 | 3.01x | 8 of 8 |
| | mixed | 1 | 29.66 | 48.52 | 1.64x | 8 of 8 |
| | | 4 | 34.49 | 104.12 | 3.02x | 8 of 8 |
| Seeded, top-k 40 | equal | 1 | 29.34 | 41.34 | 1.41x | 4 of 4 |
| | | 4 | 34.38 | 99.43 | 2.89x | 0 of 8 |
| | mixed | 1 | 29.12 | 45.16 | 1.55x | 8 of 8 |
| | | 4 | 33.66 | 97.77 | 2.90x | 0 of 8 |
| Greedy, penalties | equal | 1 | 29.90 | 43.76 | 1.46x | 4 of 4 |
| | | 4 | 33.81 | 102.66 | 3.04x | 8 of 8 |
| | mixed | 1 | 29.59 | 49.00 | 1.66x | 8 of 8 |
| | | 4 | 33.92 | 100.66 | 2.97x | 8 of 8 |

The B = 4 rows with top-k 40 have no text to match. A classic batch shares one key sequence between such rows, so the classic server's own B = 4 text also differs from its B = 1 text (0 of 16). The drafter's window printed the same four equal-length texts in both rounds.

The slowest prompt was a seeded, unfiltered equal-length one at B = 1: 31.57 tok/s, 1.05x classic under `always` but 0.90x the 35 tok/s of default classic decode. The drafter had 15 of 102 proposals accepted there and the burst ran 78 classic steps, which cost what they cost under `always`. The earlier record describes that floor.

## Greedy requests before and after

A request without penalties stays on the block argmax. The server built from the commit before the change (`37e9248ff`) and the changed one, both with the drafter, 8 rounds at B = 1 and 4 at B = 4, median tok/s:

| Workload | B | Before | After |
|---|---|---|---|
| Equal length | 1 | 49.96 | 50.09 |
| | 4 | 107.25 | 107.20 |
| Mixed length | 1 | 50.53 | 50.33 |
| | 4 | 105.46 | 105.32 |

All 48 texts (24 equal-length, 24 mixed-length) were the same byte for byte. Medians are used here because each server had one B = 4 equal-length round (82.10 before, 71.76 after) in which a request arrived after the window had formed.

## Commands

```bash
mlxcel-server -m models/muse-glimmer-30b-4bit --model-draft models/Muse-Glimmer-30B-assistant \
  --port 18506 --parallel 4 --no-kv-unified -c 8192
MLXCEL_GLIMMER_ROW_INVARIANT=always mlxcel-server -m models/muse-glimmer-30b-4bit \
  --port 18506 --parallel 4 --no-kv-unified -c 8192 --no-cache-prompt
```

Greedy requests set `temperature` 0 and `top_k` 1. "No filter" sets `top_k` 0, `top_p` 1 and `min_p` 0, because the server's defaults are filters.
