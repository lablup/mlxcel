# Muse Glimmer drafter back-off and mixed-length windows on M3 Ultra (2026-12-23)

Issue #4260. After #4185 a Glimmer server with its assistant drafter beat classic decode on equal-length greedy requests, but three cases stayed slow: a B = 1 burst kept drafting when the drafts were rejected, concurrent requests with different prompt lengths ran one after another, and a window had no way to stop drafting. This record measures the three changes together.

Host: Mac Studio, M3 Ultra, 512 GB. Target `muse-glimmer-30b-4bit`, drafter `Muse-Glimmer-30B-assistant`, `mlxcel-server --parallel 4 --no-kv-unified -c 8192`, no `MLXCEL_MTP_ALLOW_INEXACT`. Classic is the same binary without `--model-draft`, run just before the drafter server in one GPU-locked session.

The server measurements used a release build of the code committed as `5d65c4243` (built from the working tree before that commit). The later commits `118b226ae` (token bias in sampled verify rows) and `2b2c5e56f` (memory and prompt-length bounds of a window) were not in it; [Final code](#final-code) repeats the main cells with them.

## Results

Aggregate tok/s over the whole request (prefill included), mean of all rounds. "Before" is the #4185 record of 2026-12-22.

| Workload | B | Classic | Drafter | Ratio | Drafter before |
|---|---|---|---|---|---|
| Equal length (26 tokens), greedy, 128 tokens, 4 rounds | 1 | 35.97 | 46.80 | 1.30x | 41.52 |
| | 2 | 42.23 | 72.87 | 1.73x | 58.26 |
| | 4 | 46.51 | 107.92 | 2.32x | 66.82 |
| Mixed length chat (69 to 74 tokens), greedy, 256 tokens, 4 rounds | 1 | 36.06 | 50.19 | 1.39x | 49.44 |
| | 2 | 42.28 | 76.65 | 1.81x | 47.16 |
| | 4 | 47.33 | 97.11 | 2.05x | 48.51 |
| Mixed length and budgets (256, 128, 192, 64), greedy, 3 rounds | 4 | 45.24 | 82.27 | 1.82x | |
| Random numbers, passwords, words, names; greedy, 256 tokens, 4 rounds | 1 | 36.03 | 55.94 | 1.55x | |
| | 4 | 47.72 | 112.07 | 2.35x | |
| Equal length, temperature 0.7, top-k 40, no seed, 5 rounds | 1 | 34.80 | 36.56 | 1.05x | 33.27 |
| | 4 | 44.82 | 96.15 | 2.15x | 52.17 |
| Mixed length chat, temperature 0.7, top-k 40, no seed, 4 rounds | 1 | 35.31 | 40.96 | 1.16x | |
| | 4 | 46.71 | 103.34 | 2.21x | |

The mixed-length "before" column used 8 chat prompts of the same kind on the same host. Two B = 4 cells contain a slow round (73.15 among 105 tok/s for mixed greedy, 62.88 among 104 for sampled): one of the four requests reached the scheduler after the window had formed and ran after it. The window takes the requests that are queued when it starts, as before.

The temperature 0.7 rows compare speed only, not the same kind of text. The assistant drafter runs under the argmax-against-argmax rule ([`speculative-acceptance.md`](../speculative-acceptance.md)): after a sampled first token its burst prints the target's greedy continuation, where classic decode samples every token. That was so before this change, at B = 1 and in windows. Issue #4306 changed it: every token now follows the request's sampler, so the temperature 0.7 drafter figures in this record are superseded by [`muse-glimmer-sampled-drafter-m3ultra-2026-12-23.md`](muse-glimmer-sampled-drafter-m3ultra-2026-12-23.md).

## Final code

The branch merged with `main` at `357ab3686` (merge `5d9b80d44`), same host, settings and prompts, 3 rounds per cell, mean tok/s:

| Workload | B | Classic | Drafter | Ratio |
|---|---|---|---|---|
| Equal length, greedy | 1 | 35.90 | 46.87 | 1.31x |
| | 2 | 42.18 | 72.54 | 1.72x |
| | 4 | 46.56 | 107.86 | 2.32x |
| Mixed length chat, greedy | 1 | 36.01 | 50.91 | 1.41x |
| | 2 | 42.81 | 76.55 | 1.79x |
| | 4 | 46.66 | 105.65 | 2.26x |
| Equal length, temperature 0.7, top-k 40 | 1 | 34.79 | 36.78 | 1.06x |
| | 4 | 45.60 | 104.73 | 2.30x |
| Mixed length chat, temperature 0.7, top-k 40 | 1 | 35.29 | 40.67 | 1.15x |
| | 4 | 46.31 | 103.79 | 2.24x |

The startup warm took 72.9 s. Greedy drafter text equalled `always` classic text in 7 of 7 equal-length and 17 of 17 mixed-length comparisons with `--no-cache-prompt` on the mixed-length classic server. With its prompt cache on, that classic server matched the drafter in 3 of 17 and its own cache-off text in 2 of 11; the drafter's text was the same with the cache on and off (17 of 17).

## Where the time goes

At B = 4 most of the gain is the shared classic step, not drafting. Glimmer's classic decode runs one forward per request, so four rows read every weight four times. A window reads it once, exactly, because the row-invariant product gives row r the bits of its own one-row product. With 4 rows the policy mixes both: a mixed-length window of four 256-token requests took 27 to 59 drafted rounds and 139 to 190 classic steps, a sampled one 14 to 29 drafted rounds and 202 to 222 classic steps. At B = 2 it drafts almost every round (102 to 118 drafted, 5 to 7 classic).

Median time of one exact forward from a 512-token prefill (`real_checkpoint_profile_of_the_verify_step`). "Stacked" is the #4185 window, which kept all rows in one cache of equal length:

| Rows x width | Stacked (#4185) | Separate caches |
|---|---|---|
| 1 x 1 | 33.23 ms | 33.22 ms |
| 1 x 4 | 35.57 ms | 36.05 ms |
| 2 x 4 | 35.85 ms | 43.29 ms |
| 4 x 1 | not measured | 35.56 ms |
| 4 x 4 | 57.90 ms | 74.04 ms |
| 4 x 8 | 108.62 ms | 128.58 ms |

Separate caches make a drafted window forward 18 to 28% slower, because each row runs its own attention. Per-row accepts and the shared classic step more than pay for it: equal-length prompts, the case the stacked window was built for, went from 58.26 to 72.87 tok/s at B = 2 and from 66.82 to 107.92 at B = 4.

With the policy off (`MLXCEL_DFLASH_ADAPTIVE_WIDTH=0`) the same server measured 41.55 (B = 1) and 95.29 (B = 4) tok/s on the equal-length prompts, and 49.50 and 96.71 on the mixed-length ones.

The first classic run of a burst is three steps, and timing it from the first read-back gave 17 ms for a step of about 29 ms, because the pipelined second step was already under way. That first version dropped a drafter that pays and ran the equal-length B = 1 case at 30.98 tok/s. The policy now divides the whole run's time by its steps.

## The kernel switch

Mean tok/s with the drafter:

| `MLXCEL_GLIMMER_ROW_INVARIANT` | Equal B = 1 | Equal B = 4 | Mixed B = 1 | Mixed B = 4 | Sampled B = 1 |
|---|---|---|---|---|---|
| unset | 46.80 | 107.92 | 50.19 | 97.11 | 36.56 |
| `always` | 46.79 | 108.20 | 50.20 | 105.50 | 33.23 |
| `0` | 35.88 | 79.62 | 38.90 | 80.32 | 35.76 |
| `always`, no drafter | 30.08 | 34.83 | 30.24 | 34.82 | |

## What is still slower than classic

A greedy or seeded B = 1 burst runs its classic steps on the row-invariant kernel, so that a switch decided by timing cannot change the text. Such a step costs what a classic step costs under `always`, not what it costs by default. In the first version above, 120 of 125 rounds of the equal-length request were classic steps, which gives the floor of this mode: 30.98 tok/s, 1.03x classic under `always` (30.08) and 0.86x default classic (35.97). None of the prompts measured here reaches it after the fix. An unseeded sampled burst takes `qmv` for its classic steps and has no such gap, except under `always`.

## Text

Greedy texts of every arm were compared byte for byte.

- A row of a window printed the text of the same request at B = 1 in all 14 comparisons (2 equal-length, 8 mixed-length, 4 random-list prompts).
- The drafter text equaled classic decode under `always` in 43 of 43 comparisons (7 equal-length, 20 mixed-length, 8 mixed-budget, 8 random-list), with each prompt prefilled cold.
- With the policy off the texts were the same (27 of 27), so where the policy switches does not show in the text.

The classic server needs `--no-cache-prompt` for the chat comparison. With the prompt cache on, its chat requests continue from the cached chat-template prefix, which splits the prefill at another row, and only 7 of 36 chat texts matched. The drafter burst always prefills cold. The cache changes classic text the same way without a drafter server in the picture; it is not a property of the drafter.

## Startup warm

`DFlash exactness warm finished` took 72.9 s, against 186.5 s before. Each probe row is prefilled once and rewound between widths and window sizes. The warm now also measures the shared classic step at every row count.

## Commands

```bash
mlxcel-server -m models/muse-glimmer-30b-4bit --model-draft models/Muse-Glimmer-30B-assistant \
  --port 18472 --parallel 4 --no-kv-unified -c 8192
MLXCEL_GLIMMER_ROW_INVARIANT=always mlxcel-server -m models/muse-glimmer-30b-4bit \
  --port 18491 --parallel 4 --no-kv-unified -c 8192 --no-cache-prompt
```

Equal-length requests went to `/v1/completions`, the others to `/v1/chat/completions`, all sent at the same moment, `temperature` 0 with `top_k` 1 for greedy.
