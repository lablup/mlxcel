# Muse Glimmer DFlash2 drafters on M3 Ultra (2026-12-21)

Issue #4133. Muse Glimmer 1.0 and 1.5 drafting with their `DFlash2DraftModel` drafters, against classic decode and, on 1.0, the DFlash (v1) assistant.

## Setup

- Host: Apple M3 Ultra, 512 GB, shared with other agents (load varied between runs).
- Glimmer 1.0: target `mlx-community/Muse-Glimmer-30B-4bit`, drafter `z-lab/Muse-Glimmer-30B-DFlash2` (bf16), v1 assistant `meta-models/Muse-Glimmer-30B-assistant`.
- Glimmer 1.5: target `meta-models/Muse-Glimmer-1.5-30B-INT4`, drafters `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (packed `fractional_q4`) and `kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` (MLX affine 4-bit, group 64).
- Two chat prompts, 256 new tokens, `--temp 0`: p1 asks for a Python ISO 8601 day-of-week function, p2 for three paragraphs on why the sky is blue. Both spend the budget in the reasoning channel.
- `mlxcel generate` numbers are single runs; server numbers are the second of two identical requests.

## Exactness gate

The block-versus-chain probe declines on this host at every width tried. At widths 4 and 8, position 0 of the verify block differs from the single-token chain in 215958 of 404096 logit bytes (203230 with `qmv_wide` off). At widths 12 and 16 it differs in 130173. That matches the Wave 0 finding for the v1 assistant (#4132). Without `MLXCEL_MTP_ALLOW_INEXACT=1`, `mlxcel generate --draft-model` exits with the probe verdict and the server declines to classic decode. Every number below was measured with the override.

Under the override the emitted tokens are still the target's verify argmaxes. The drafter only decides which tokens are verified together, so any divergence comes from the verify block's numerics and not from the drafter. On 1.0, 256-token output equals classic decode at widths 12 and 16 on both prompts, and at widths 2 and 10 on p2. At widths 3 to 8 it diverges after 431 to 845 characters, at a near tie (for example "like" against "e.g.,"). On 1.5 every width diverges after 143 to 307 characters.

## Glimmer 1.0, `mlxcel generate` (tok/s, accepted drafts per verify round)

| Width | p1 | p2 |
|---|---|---|
| classic | 36.90 | 37.27 |
| 2 | 36.51 (0.85) | 43.21 (0.88) |
| 3 | 47.65 (1.42) | 50.26 (1.49) |
| 4 | 59.39 (2.24) | 54.04 (1.90) |
| 6 | 71.61 (3.06) | 56.60 (2.08) |
| 8 | 75.99 (3.25) | 80.63 (3.57) |
| 10 | 68.18 (4.12) | 58.07 (3.27) |
| 12 | 52.95 (2.94) | 59.30 (3.41) |
| 16 | 54.08 (3.06) | 58.62 (3.41) |

Width 8 is the fastest on both prompts, so it is the default verify width of these drafters (`LAYER_OUTPUT_DEFAULT_VERIFY_WIDTH`).

## Glimmer 1.0, `mlxcel-server`, DFlash2 against the v1 assistant

| Drafter | p1 tok/s | p1 accepted per round | p2 tok/s | p2 accepted per round |
|---|---|---|---|---|
| v1 assistant (adaptive width, default ceiling 16) | 50.7 | 1.87 (166 / 89) | 46.2 | 1.61 (158 / 98) |
| DFlash2, `--draft-block-size 8` | 77.2 | 3.25 (195 / 60) | 82.7 | 3.57 (200 / 56) |
| DFlash2, `--draft-block-size 6` | 67.9 | 3.06 (193 / 63) | 55.5 | 2.08 (173 / 83) |

## Glimmer 1.5, `mlxcel generate`

| Width | p1 `fractional_q4` | p2 `fractional_q4` | p1 MLX 4-bit | p2 MLX 4-bit |
|---|---|---|---|---|
| classic | 24.47 | 24.67 | 24.47 | 24.67 |
| 3 | 29.09 (1.55) | 28.23 (1.38) | | |
| 4 | 51.80 (2.37) | 39.60 (1.53) | 51.06 (2.37) | 41.79 (1.66) |
| 6 | 64.52 (3.18) | 45.03 (1.90) | 64.87 (3.11) | 43.31 (1.72) |
| 8 | 65.86 (3.65) | 53.16 (2.66) | 66.12 (3.57) | 49.78 (2.40) |

### After #4130 and #4134 (1.5 as the VLM, Q4 global-layer KV)

Re-measured on the merged branch with the `fractional_q4` drafter at width 8. The 13 global layers now store Q4 KV ("fp16 applied to 39 of 52 layers").

| Front end | p1 | p2 |
|---|---|---|
| classic (`mlxcel generate`) | 24.48 | 24.47 |
| `mlxcel generate` | 58.77 (3.05) | 42.79 (1.91) |
| `mlxcel-server`, default width 8 | 59.4 (3.05, 192 / 63) | 42.9 (1.91, 168 / 88) |

The greedy text diverges from the earlier text-only runs after about 160 characters, so these runs verify a different continuation. Acceptance is lower on this text, and classic decode is unchanged.

## Commands

```bash
MLXCEL_MTP_ALLOW_INEXACT=1 mlxcel generate -m models/muse-glimmer-30b-4bit \
  -p "<prompt>" -n 256 --temp 0 --show-reasoning \
  --draft-model models/Muse-Glimmer-30B-DFlash2 --draft-block-size 8
MLXCEL_MTP_ALLOW_INEXACT=1 mlxcel generate -m models/muse-glimmer-1.5-30b-int4 \
  -p "<prompt>" -n 256 --temp 0 --show-reasoning \
  --draft-model models/Muse-Glimmer-1.5-30B-INT4-assistant --draft-block-size 8
MLXCEL_MTP_ALLOW_INEXACT=1 mlxcel-server -m models/muse-glimmer-30b-4bit \
  --model-draft models/Muse-Glimmer-30B-DFlash2 --draft-block-size 8
```
