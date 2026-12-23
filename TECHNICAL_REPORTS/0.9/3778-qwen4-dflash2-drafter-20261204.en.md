# Technical Report: PR #3778 - Serve the Qwen4-35B-A3B DFlash2 drafter on qwen4_exp targets

**Date**: 2026-12-04
**Status**: Open draft (closes #3771; review findings fixed, one acceptance criterion reported as unmet)
**Languages**: Rust (DFlash2 drafter config and attention in `mlxcel-core`, the `qwen4_exp` DFlash target, server DFlash dispatch), Markdown (`docs/supported-models.md`)
**Risk Level**: Medium. Output stays byte-identical to classic decode because every draft is verified, so a wrong capture or pairing costs acceptance and speed, not text. The risk is a silent slowdown: a mismatched drafter that binds without an error.

## Summary

`RadixArk/Qwen4-35B-A3B-Dflash2` (revision `cb9d9b2`) is a DFlash2 drafter exported by SpecForge for sglang. Its tensors match the Raon-1 mini DFlash2 port, but its `config.json` uses another layout, and its `fc` reads one mixed `hidden_size` row per tap layer instead of the four pre-mixer streams Raon reads. The PR generalizes the DFlash2 config parser to both layouts, adds a `MixedHiddenDFlash2` drafter family, implements `SpeculativeTarget` and `DFlashTargetModel` for `Qwen4ExpVLModel`, and wires it into the server DFlash burst. With `mlxcel-server -m <Qwen4-35B-A3B> --model-draft <drafter>`, the drafter is detected automatically and runs B = 1 at a default verify width of 3.

## 1. Problem Statement

Before this PR, every `DFlash2DraftModel` checkpoint was claimed by the Raon loader and failed to parse this config: it has no `swa_window_size`, `target_feature_size` or `target_streams_per_layer`, and it carries a top-level `is_causal: true` and `sliding_window`. `qwen4_exp` also had no DFlash target. Its only speculative paths were native MTP and prompt lookup.

Driving this drafter through the v1 DFlash loop is not an option: Neywa-Labs/mlx-vlm#2581 reports about 13% acceptance that way, against 83% with a DFlash2 implementation.

## 2. Technical Review

| Finding | Severity | Status |
|---|---|---|
| A plain-residual target with the same depth, width and vocabulary (Qwen3.5-35B-A3B: 40 layers, hidden 2048, vocabulary 248320) admitted the drafter, because the mixed-layout gate checked only those three numbers and Qwen3.5 has no family requirement | HIGH | Fixed: `validate_target` requires more than one residual stream for the mixed layout |
| `use_sliding_window: false`, and a non-default `rope_type`, `partial_rotary_factor` or `use_fope` in the `rope_scaling` alias, were silently ignored | MEDIUM | Fixed: refused by name at load |
| `// Used by:` on `mtp_exactness_allows` and `text_positions` did not name the new caller and loop | MEDIUM | Fixed |
| The parity helper `rel_diff` ignored NaN because `f32::max` drops it | LOW | Fixed: both sides must be finite |
| Every DFlash burst on a snapshot-reuse family logs a WARN that the prompt-cache donation was skipped, because the burst runs on its own caches. The guard is correct, and a follow-up request matched classic decode | LOW | Open (existing pattern shared with other model-owned DFlash targets) |
| The issue asks acceptance to drop visibly at each tap id -1 and +1. Measured: 2 to 4% lower, within prompt noise. Wrong layers (2.6x lower) and ±4 (15 to 20% lower) separate clearly, and the curve peaks at the real ids | Criterion | Reported in the PR body, not a code defect |

The capture matches upstream mlx-vlm `Qwen4ExpModel.__call__`: after layer `index`, `hyper_connection_mixer(hidden_states)`, where the mixer is `hc_norm` followed by the mix, with no final norm. That is the same `collapse` the logits use.

## 3. Technical Decisions

### 3.1 One parser, two layouts

The layout is chosen by the vendor fields. A config with `target_feature_size` or `target_streams_per_layer` is the pre-mixer stream layout, and any other config is the mixed layout. The Raon release config parses to the same values as before. The only new fields are `layout`, `causal` and `num_target_layers`, which is cross-checked against the taps.

### 3.2 `is_causal: true` runs a causal draft block

Upstream mlx-vlm rejects the key. sglang at the artifact's commit maps it to causal decoder attention. A/B acceptance could not separate causal from non-causal (345 vs 343 drafts at width 3), so the decision rests on the sglang source.

### 3.3 Pairing gate on the drafter side

The fix for the HIGH finding sits in the drafter's `validate_target`, not in the server's family table. Qwen 3.5 keeps its permissive family default, and every target that runs `validate_target_compat` gets the refusal as a named error before binding.

## 4. Implementation Details

- `src/models/qwen4_exp_dflash.rs`:
  - Burst caches, a prefill that follows the classic chunk and boundary plan, and a verify block in the decode-equivalent form.
  - `LayerTaps` records the mixer output at each tap layer on the one layer loop that every path runs.
  - Rollback goes through the verify output's own `SpeculativeCapture`, so each round is one cache transaction.
- `src/server/batch/dflash_target.rs` and `speculative_burst.rs`: the `Qwen4ExpVLModel` target, the `MixedHiddenDFlash2` family and the dispatch arms. The exactness gate reuses `mtp_exactness_allows`, since the verify block is the MTP verify forward plus side-branch captures.
- `raon_dflash2/attention.rs`: a sliding causal mask for the causal layout.

## 5. Change Summary

| Item | Value |
|---|---|
| Commits | `1db814d8b` (feature), `cfa1f3c63` (review fixes) |
| Tests run | `drafter::raon_dflash2` (18), `qwen4_exp::dflash` (3), `qwen4_exp::rollback` (10), `dflash_target` (10), `speculative_args` (46): all pass |
| Lints | `cargo clippy -p mlxcel-core -p mlxcel --lib --tests -D warnings` and `cargo fmt --check`: clean |

## 6. Follow-up Actions

- Acceptance is below the model card: 2.08 on English and 3.61 on code at width 8, against the card's 3.0 and 4.9 measured in sglang on an NVFP4 target. The capture reduction the serving sglang build uses is unconfirmed.
- The prompt-cache donation WARN after a DFlash burst could be lowered to debug for targets whose burst owns its caches.
- Offline `mlxcel generate` does not run this drafter.

## Appendix: prompt-cache check

The server ran with the prompt cache on (the default) and three completion requests:

1. A: a prompt.
2. B: A's prompt, plus A's output, plus a suffix.
3. C: B again.

The drafter arm produced the same A, B and C text as classic decode with `--no-cache-prompt`. Each burst skipped its donation through the attention-offset guard. Classic decode with the cache on differed on B, because a restored prefix splits the prefill at a different point, which the docs already describe as a possible near-tie flip.
