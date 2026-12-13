# Raon-1 mini batched DFlash2, precondition 1 (M3 Ultra, 2026-12-02)

Issue #3469 precondition 1 asks for a cheaper exact multi-row verify: a 2-row width-3 verify at or under 1.2x the 1-row verify. Precondition 2 (per-row token history) landed in PR #3589, so this document records the precondition-1 measurement and the decision it supports.

## Setup

- Host: Apple M3 Ultra, 512 GB, macOS 27.2.1, Metal backend.
- Build: `main` at `973db4882` plus the change set measured here, `cargo build --release --features metal,accelerate`.
- Checkpoint: `models/raon-1-mini` (KRAFTON/Raon-1-mini, 25 layers, MXFP8 routed experts, bf16 dense planes).
- Probe: `src/bin/raon_verify_probe.rs`. It prefills B rows of 64 tokens, then times the exact verify forward at width 3 and 5 against the native decode step, and compares every verify row with that row's own single-row decode chain. Rows carry different prompts and different blocks, so a batched forward that mixes rows shows up as a mismatch.
- Each row's width-3 verify is the cost the batched burst would pay per round; the issue's gate compares that at B = 2 with B = 1.
- Every command ran under `/usr/bin/lockf -k /Users/devops/Development/.mlxcel-gpu.lock`, both row-kernel arms interleaved inside one lock hold (`on`, `off`, `on`, `off`), 3 repetitions per cell, median reported. Two rounds ran back to back: 16:56, load averages 1.36 1.49 1.70, and 16:57, load averages 3.50 2.00 1.87 (KST).
- `MLXCEL_RAON_ROW_INVARIANT=1` selects the row-invariant matvec kernel for both the decode step and the verify block. Off is the shipping default, where a verify block forms each row alone.

## Verify cost

Round 1, kernel on (`MLXCEL_RAON_ROW_INVARIANT=1`):

| Rows | Decode step (ms) | Width 3 (ms) | Width 5 (ms) | Prefill equal to per-row | Verify equal to chain |
|---|---|---|---|---|---|
| 1 | 20.1 | 26.5 | 34.8 | yes | yes |
| 2 | 22.2 | 31.9 | 40.5 | no | no |
| 4 | 25.6 | 42.1 | 63.8 | no | no |

Round 1, kernel off (shipping default):

| Rows | Decode step (ms) | Width 3 (ms) | Width 5 (ms) | Prefill equal to per-row | Verify equal to chain |
|---|---|---|---|---|---|
| 1 | 20.1 | 32.2 | 47.9 | yes | yes |
| 2 | 22.7 | 46.3 | 68.1 | no | no |
| 4 | 26.4 | 74.4 | 63.8 | no | no |

Round 2 repeated the pattern within 0.5 ms per cell:

| Arm | 1-row width 3 | 2-row width 3 | Ratio (2-row / 1-row) |
|---|---|---|---|
| Kernel on, round 1 | 26.4 | 31.9 | 1.210x |
| Kernel on, round 2 | 26.2 | 32.0 | 1.218x |
| Kernel off, round 1 | 32.5 | 46.8 | 1.440x |
| Kernel off, round 2 | 32.5 | 46.8 | 1.437x |

The row kernel cuts the absolute verify cost by 17% at one row, 31% at two rows, and 44% at four rows. It also cuts the 2-row / 1-row ratio from 1.44x to 1.21x. The remaining margin is the genuinely per-row work: the second row's verify costs 5.5 ms against a 26.4 ms first row, and that work is the quantized MoE experts, the MLA and RDA recurrence and cache updates, and the per-position mixers, which cannot share their arithmetic across rows while each row must stay bit-identical to its own decode step.

The gate is at or under 1.2x. The measured 1.21x does not meet it, by about 1%. The gap is small and stable across two rounds, but it is not measurement noise: the ratio moved less than 0.01 between rounds.

Width 5 at four rows is 20 product rows, past the kernel's 16-row limit (`row_invariant::MAX_ROWS`). It falls back to the per-row form, which is why that cell reads the same 63.8 ms in both arms.

## Exactness at B > 1

At one row, every verify row equals its decode chain, with and without the kernel. At two and four rows the probe's comparison fails, and the prefill column says why: the `[B, L]` prefill does not produce the same last-row logits as B separate `[1, L]` prefills. The verifier's inputs therefore already differ before the verify runs, so these rows do not establish whether a B > 1 verify is exact. A B > 1 burst must prefill each row alone and merge the layer states, as the issue anticipated, and only then can the verify be compared row by row.

This is not a property of the row kernel: the kernel only changes products inside a verify block. Prefill is not a verify block, and a 128-row prefill takes the plain matmul path either way.

## Ceiling against classic batched decode

Taking the solo width-3 acceptance of section 3 of `raon-perf-m3ultra-2026-11-26.md` (2.14 tokens per verify on short prose) and charging the draft at about 2 ms per row per round:

| Rows | Verified tokens per round | Verify + draft (ms) | Ceiling (tok/s) | Classic batched decode (tok/s) |
|---|---|---|---|---|
| 2 | 4.28 | 31.9 + 4 = 35.9 | 119 | 90 (22.2 ms step) |
| 4 | 8.56 | 42.1 + 8 = 50.1 | 171 | 156 (25.6 ms step) |

The ceiling clears classic decode by about 32% at two rows and 9% at four rows. It omits three costs the issue already named: the uniform accept of a batched round (per-row accepts need per-row cache compaction for the MLA and RDA state), rows prefilled alone, and a batched drafter. The Raon DFlash2 drafter implements `draft_block` only, not `draft_block_batched`. At four rows the 9% ceiling leaves no room for those costs. The two-row case is the one with headroom.

## Decision

Do not flip `supports_batched()` for Raon-1 mini. Precondition 1 as written is not met (1.21x against a 1.2x gate), and the supporting work the gate was meant to justify is not small: a per-row prefill with per-row layer-state merge, a B > 1 verify whose exactness can then be measured, a batched drafter, per-row rollback over the MLA latent cache and the RDA state, and a window rule that rejects mixed reasoning efforts (the burst's caches carry one alpha). Laying those on a precondition that misses its own gate is the wrong order.

The row kernel is worth keeping regardless. It is a real 17 to 44% verify reduction behind `MLXCEL_RAON_ROW_INVARIANT=1`, this measurement brings mHC's selector product and the MoE router onto it (the RDA projections, SiTU MLPs and LM head already took it), and the B = 1 exactness probe still passes.

If the work is revisited, the first candidates are the ones with measured room: the quantized MoE expert products and the MLA per-position projections have no row-invariant path, and a 2-row verify that shares their weight reads is what would move the ratio below the gate.

## Reproduce

```bash
cargo build --release --features metal,accelerate --bin raon_verify_probe
/usr/bin/lockf -k /Users/devops/Development/.mlxcel-gpu.lock \
  /bin/sh -c 'for k in 1 0 1 0; do
    MLXCEL_RAON_ROW_INVARIANT=$k target/release/raon_verify_probe models/raon-1-mini 3
  done'
```
