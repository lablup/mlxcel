# Batched DFlash for Muse Glimmer on M3 Ultra (2026-12-21)

Issue #4132. Concurrent text-only Muse Glimmer requests with the assistant drafter now share one batched DFlash window instead of running one B = 1 burst each.

## Setup

- Host: Apple M3 Ultra, 512 GB. Load average 3 to 11 during the runs (other agents built in parallel).
- Target `models/muse-glimmer-30b-4bit` (mlx-community/Muse-Glimmer-30B-4bit), drafter `models/Muse-Glimmer-30B-assistant`.
- `mlxcel-server --parallel 4 --no-kv-unified -c 8192`, the drafter passed with `--model-draft`.
- Client: B simultaneous `/v1/completions` requests (B = 1, 2, 4), `temperature 0`, `top_k 1`, `max_tokens 128`, four prompts (prose, science, code, history) padded to the same 21-token length so they share a window. Aggregate tok/s is completion tokens over wall time, median of three runs after a warm-up.

## Throughput (aggregate tok/s)

| Arm | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| Classic decode (no drafter) | 36.09 | 41.92 | 45.89 |
| B = 1 bursts, one per request (`MLXCEL_DFLASH_GLIMMER_BATCH=0`, `MLXCEL_MTP_ALLOW_INEXACT=1`) | 80.12 | 80.22 | 78.29 |
| Batched window, width 4 (`MLXCEL_MTP_ALLOW_INEXACT=1`) | 80.30 | 128.28 | 154.11 |
| Batched window, width 2 (`MLXCEL_MTP_ALLOW_INEXACT=1`, `MLXCEL_QMV_WIDE=0`, `MLXCEL_DFLASH_GLIMMER_BATCH_WIDTH=2`) | 64.33 | 64.35 | 69.90 |

The B = 1 column of the batched arms is the B = 1 burst (a single request forms no window). At width 4 the window runs 1.60x the serialized B = 1 bursts at B = 2 and 1.97x at B = 4, and 3.06x and 3.36x classic decode. Every window formed: the server logged one `DFlash batched diagnostics` line per B = 2 and B = 4 request group (B = 4, width 4: 34 rounds, 4 of them clamped, 460 tokens emitted, 372 committed accepts).

## Greedy parity

Every row's text at B = 2 and B = 4 equals the same prompt served alone by the classic server, in all three speculative arms above (`=` for each of the 2 and 4 rows).

## Exactness gate on this host

The batched window keeps the temperature-0 contract behind two gates: the B = 1 block-versus-chain probe at the window's width (its long draw is 2080 tokens, past the 2048-token sliding window) and a per-row batched probe that compares every row of a B-row block against that row's own single-token chain. On this M3 Ultra (`real_checkpoint_survey_of_batched_verify_exactness`, run with and without `MLXCEL_QMV_WIDE=0`):

- Width 3 and 4 differ from the chain already at one row, for short prompts, with or without `qmv_wide`. The projections are not the cause: width 2 at two rows is the same `M = 4` product and is exact.
- Width 2 is exact for short prompts at one, two and four rows once `qmv_wide` is off, and each row of the B-row block equals its own one-row block.
- Past the sliding window (the 2080-token draw) every width differs from the chain at one row.

So by default the window declined on this host when this record was taken, as the B = 1 burst did, and requests were served by classic decode. The speedups above need `MLXCEL_MTP_ALLOW_INEXACT=1`; the 128-token texts still matched classic decode, but the gate made no promise for them.

Update (issue #4172): the verify is now exact on this host. Row-wise attention removes the width-3 and width-4 kernel split, a re-anchored ring cursor removes the past-window difference, and 8-row projection chunks keep batched blocks on `qmv`. Every width from 2 to 4 passes both gates at 2, 3 and 4 rows, the long draws included, and the window engages without overrides at width 4. The exact verify needs `qmv_wide` off, which costs most of the speedup measured above: 33.84, 45.64 and 38.89 aggregate tok/s at B = 1, 2 and 4 against 36.43, 42.75 and 46.93 classic. Details are in `muse-glimmer-exact-verify-m3ultra-2026-12-21.md`.

## Commands

```bash
MLXCEL_DFLASH_GLIMMER_BATCH=1 MLXCEL_MTP_ALLOW_INEXACT=1 \
  mlxcel-server -m models/muse-glimmer-30b-4bit --model-draft models/Muse-Glimmer-30B-assistant \
  --port 18464 --parallel 4 --no-kv-unified -c 8192
MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-30b-4bit MLXCEL_QMV_WIDE=0 \
  cargo test --features metal,accelerate --profile test-fast --lib \
  real_checkpoint_survey_of_batched_verify_exactness -- --ignored --nocapture
```
