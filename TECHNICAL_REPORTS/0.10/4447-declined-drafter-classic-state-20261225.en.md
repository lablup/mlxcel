# PR #4447 - A declined drafter leaves the server in the classic state

**Date**: 2026-12-25
**Status**: Complete (implements #4420)
**Languages**: Rust, Markdown
**Risk Level**: Low (one allocator cache clear at worker startup, only on servers started with a drafter)

## Executive Summary

A Muse Glimmer server on GB10 whose drafter the block-versus-chain exactness probe declined returned temperature-0 text that differed from a server started without a drafter on 3 of 12 target, prompt and drafter combinations. The cause is the buffers the startup probe frees into MLX's allocator cache: the cuDNN engine that serves the one-row decode attention from 256 cached positions rounds differently on the buffers that cache hands it. The worker now releases them before it serves. Over five fresh-server rounds on three targets, with both drafters, all 60 declined-drafter replies equal the classic server's reply. For Inkling 2 Mini, a session with a null arm puts the declined server's throughput inside the spread of two classic servers before and after this change, and its bytes equal classic.

## 1. Problem

After #4438 a worker whose DFlash pairing the probe declines drops the dispatch at startup, so its decode ticks are those of a server without a drafter. On GB10 the Muse Glimmer 1.0 targets still differed from classic on 3 of 12 combinations, the same way in every run: `muse-glimmer-30b-4bit` prose with both drafters and `muse-glimmer-30b-optiq-4bit` code with the assistant, diverging after 800 to 1100 of about 1150 characters. The issue named the startup exactness warm as the remaining difference between the two servers.

## 2. Root cause

### 2.1 Bisect

GB10, `muse-glimmer-30b-4bit`, the assistant drafter (`muse-glimmer-30b-assistant`, served block 16), the prompts and request sequence of the #4438 measurement (a 24-token warm-up, then a code and a prose prompt, `temperature: 0`, `max_tokens: 256`), one fresh server per arm. The knobs in rows 3 to 5 were a local patch used only for this bisect; they are not in the PR.

| Arm | Prose reply (MD5 of `choices[0].message`) | Code reply |
|---|---|---|
| Classic (no drafter), main | `9e29b88b` | `c8a574fd` |
| Declined drafter, main | `7baa87d3` | `c8a574fd` |
| Declined drafter, startup probe skipped | `9e29b88b` | `c8a574fd` |
| Declined drafter, probe chains released and allocator cache cleared after the probe | `9e29b88b` | `c8a574fd` |
| Classic, running the same probe (width 8) at startup | `7baa87d3` | `c8a574fd` |
| Classic, `MLXCEL_SDPA_DETERMINISTIC=1` | `35e9a4ce` | `c8a574fd` |
| Declined drafter, `MLXCEL_SDPA_DETERMINISTIC=1` | `35e9a4ce` | `c8a574fd` |
| Classic (no drafter), main, last arm of the session | `9e29b88b` | `c8a574fd` |

The two main-branch hashes are the same ones #4438 recorded for this cell in every one of its runs, so the failure reproduces exactly. Reading the rows:

- Without the probe the declined server is classic; a classic server that runs the probe becomes the declined server. The probe is the whole difference, and the tick route is not involved.
- Clearing the allocator cache after the probe restores the classic bytes with the probe's verdicts and model state left as they are, so the state that matters is the allocator's.
- With the deterministic decode attention (`sdpa_vector` instead of cuDNN for the one-row step) the two servers agree with each other. The sensitive kernel is the cuDNN decode attention.

### 2.2 Mechanism

From 256 cached positions, the one-row decode attention on CUDA runs on cuDNN. `MLXCEL_SDPA_PLAN_DEBUG=1` shows the plan for the 512-position extent built as `eng8_k40=0_k41=2_k24=2_k38=1_k27=0` in both servers, knob 38 being stream-K. #2128 named stream-K decode as not bitwise reproducible, and the #3928 record (`docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`) measured a stream-K decode engine on GB10 giving 2 distinct outputs over 300 repeats of one call (head_dim 64; it did not measure Muse's shape). What the engine's result depends on beyond its inputs was not isolated here; the bisect shows only that the allocator state is enough to move it. A fresh server reaches it in the same allocator state every run, and its text repeats; a server whose startup probe left about 1 GB of freed buffers in the allocator cache (measured after the assistant warm on the 4-bit target; 120 MB after the DFlash2 warm) reaches it in another state, and its text repeats differently. The divergence starts late in the reply (first differing character 814 of the 1129-character reasoning text), past 256 cached positions, which matches the point where decode moves to cuDNN.

The plan cache itself is not the carrier: the decode plans at extents 256 and 512 are built during the first request in both servers, not during the probe.

## 3. Fix

`BatchScheduler::with_mtp_policy`, the last startup step that runs exactness probes, now ends with `release_startup_probe_buffers` whenever a speculative dispatch was attached: it releases the probe chains a row-window target keeps (`release_probe_chains`) and clears the allocator cache. `with_speculative_dispatch` calls it as well when it declines a token-only dispatch (prompt lookup or the full-model drafter), since `with_mtp_policy` then no longer sees a dispatch. A server without a drafter ran no probe and keeps its allocator state, so its bytes are unchanged. The clear runs on every backend; it returns cached buffers and was measured only on GB10.

## 4. Byte identity

Fixed binary, GB10, the #4438 protocol, five rounds; each round starts a classic server, an assistant server and a DFlash2 server in turn for each target. Every drafter server logged `DFlash speculative dispatch disabled for this worker`. A cell is the comparison of that round's drafter reply with that round's classic reply.

| Target | Prompt | Drafter | r1 | r2 | r3 | r4 | r5 | Identical |
|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | code | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-4bit | code | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-4bit | prose | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-4bit | prose | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | code | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | code | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | prose | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | prose | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | code | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | code | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | prose | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | prose | dflash2 | same | same | same | same | same | 5/5 |

Each classic reply was the same in all five rounds.

## 5. Inkling 2 Mini

GB10, the bundled DSpark drafter (`--model-draft` set to the target directory, which the probe declines and #4438 drops), the same three requests, three rounds. Each round runs, per target and one fresh server per arm: classic A, the declined drafter on the binary before this change and on this change (their order swapped on round 2), then classic B. tok/s is completion tokens over request wall time; a delta is against the mean of that round's two classic arms, and the null is (B - A) over that mean.

### 5.1 `inkling-2-mini`

| Round | Prompt | Classic A | Classic B | Null (B-A)/mean | Declined, before | Delta | Declined, fix | Delta |
|---|---|---|---|---|---|---|---|---|
| 1 | code | 11.66 | 12.04 | +3.2% | 11.40 | -3.8% | 12.14 | +2.4% |
| 1 | prose | 12.10 | 12.22 | +1.0% | 11.73 | -3.5% | 11.90 | -2.1% |
| 2 | code | 11.81 | 11.62 | -1.6% | 11.69 | -0.2% | 11.88 | +1.4% |
| 2 | prose | 11.88 | 12.19 | +2.6% | 11.12 | -7.6% | 12.68 | +5.4% |
| 3 | code | 12.45 | 11.84 | -5.0% | 12.25 | +0.9% | 11.36 | -6.5% |
| 3 | prose | 12.75 | 11.90 | -6.9% | 12.74 | +3.4% | 11.97 | -2.9% |

- Null, classic B against classic A: mean -1.13%  range [-6.9, +3.2]  n=6
- Declined drafter, before this change: mean -1.82%  range [-7.6, +3.4]  n=6
- Declined drafter, this change: mean -0.38%  range [-6.5, +5.4]  n=6
- Bytes: declined replies equal to the round's classic A: 12/12.

### 5.2 `inkling-2-mini-4bit`

| Round | Prompt | Classic A | Classic B | Null (B-A)/mean | Declined, before | Delta | Declined, fix | Delta |
|---|---|---|---|---|---|---|---|---|
| 1 | code | 12.71 | 14.77 | +15.0% | 13.59 | -1.1% | 12.84 | -6.6% |
| 1 | prose | 14.20 | 14.48 | +2.0% | 15.59 | +8.7% | 13.92 | -2.9% |
| 2 | code | 14.73 | 14.74 | +0.1% | 15.79 | +7.2% | 14.06 | -4.6% |
| 2 | prose | 15.21 | 14.24 | -6.6% | 14.30 | -2.9% | 14.40 | -2.2% |
| 3 | code | 14.07 | 13.11 | -7.1% | 13.28 | -2.3% | 14.01 | +3.1% |
| 3 | prose | 13.35 | 14.42 | +7.7% | 13.98 | +0.7% | 15.25 | +9.8% |

- Null, classic B against classic A: mean +1.84%  range [-7.1, +15.0]  n=6
- Declined drafter, before this change: mean +1.72%  range [-2.9, +8.7]  n=6
- Declined drafter, this change: mean -0.56%  range [-6.6, +9.8]  n=6
- Bytes: declined replies equal to the round's classic A: 12/12.

The slowdown the issue recorded (Mini 1 to 8% below classic in each of four rounds, while two classic servers of one round differed by up to 12%) does not reproduce here: before this change the declined server's deltas straddle zero on both targets (means -1.8% and +1.7%) and are the same size as the difference between the two classic servers of one round (up to 7% on Mini and 15% on Mini 4-bit). With this change they are the same size again. The host was shared with another agent's GPU work between lock holds, which the null arm absorbs but which widens it. On this protocol the decline costs nothing measurable, so there is no separate cause left to fix, and the null shows why a 1 to 8% gap cannot be attributed on this model with three or four rounds. The before binary held 1.19 GB (Mini) and 220 MB (Mini 4-bit) in the allocator cache after the probes; this change releases it.

## 6. Tests

- `scheduler_startup_probe_release_tests::a_declined_dflash_worker_releases_the_probe_buffers`: a Qwen4 fixture worker with a DFlash pairing the gate declines starts serving with the allocator cache released, and an array it still holds keeps its contents. With the fix reverted it fails (`declined DFlash: the worker serves its first request with 16788000 bytes left in the allocator cache`).
- `scheduler_startup_probe_release_tests::an_admitted_dflash_worker_releases_the_probe_buffers_and_keeps_its_dispatch`: an admitted pairing keeps its dispatch, its cache is released and a held array keeps its contents. Fails with the fix reverted.
- `scheduler_startup_probe_release_tests::declined_prompt_lookup_releases_the_probe_buffers`: prompt lookup the Qwen4-Exp gate declines turns off in `with_speculative_dispatch` and releases the cache there. Fails with the fix reverted.
- `scheduler_startup_probe_release_tests::a_declined_full_model_drafter_releases_the_probe_buffers`: a full-model drafter the same gate declines releases the cache at the same place.
- `scheduler_startup_probe_release_tests::a_worker_without_a_drafter_keeps_its_allocator_cache`: a worker without a drafter keeps its cache.

The byte-level failure needs a real checkpoint and CUDA, so it is not a unit test. Reproduction: build `mlxcel-server` with `--features cuda` on GB10, start a server with `-m models/muse-glimmer-30b-4bit` and one with `--model-draft models/muse-glimmer-30b-assistant` added (no `--ctx-size`), send each the warm-up `Say hello in one short sentence.` (`max_tokens` 24), then `Write a Python class implementing an LRU cache with get and put methods, with type hints and docstrings, followed by a few unit tests.` and `Describe the history of the city of Rome from its founding to the fall of the western empire, in a few paragraphs.` in that order (`temperature` 0, `max_tokens` 256, `model` the directory name), and compare `choices[0].message`. Before this change the prose replies differ at character 814 of `reasoning`; after it they are equal.

## 7. Verification

Hardware: NVIDIA GB10 (sm_121, `MLX_CUDA_ARCHITECTURES=121`), driver 580.196.07, kernel 7.0.0-1028-nvidia. Builds with `cargo build --release --features cuda`; every GPU process ran under the host's GPU lock. Checkpoints: `muse-glimmer-30b-4bit`, `muse-glimmer-30b-optiq-4bit`, `muse-glimmer-30b`, `muse-glimmer-30b-assistant`, `muse-glimmer-30b-dflash2`, `inkling-2-mini`, `inkling-2-mini-4bit`.

| Check | Result |
|---|---|
| Release lib test binary, `scheduler_startup_probe_release` (`MLX_ENABLE_TF32=0`, `--test-threads=1`) | 5 passed (after merging main); before the merge, with `config.rs` at the base commit, the three probing paths then covered failed and the no-drafter case passed |
| Release lib test binary, filters `server::batch`, `dflash`, `speculative`, `mtp_policy` (`--skip honest`, `--test-threads=1`, `MLX_ENABLE_TF32=0`) | 1073 passed, 0 failed, 68 ignored (rerun after merging main) |
| `cargo clippy --release --features cuda --lib --tests -- -D warnings` (after merging main) | pass |
| `cuda_qmm_determinism` with `--include-ignored` (the `verify-test-cuda-qmm-determinism` test, built in the release profile and run under the lock; `MLXCEL_REQUIRE_MODELS=1`, `MLX_ENABLE_TF32=0`) | 5 passed |
| Byte identity, five fresh-server rounds (section 4) | 60/60 |
| Inkling 2 Mini null-arm session (section 5) | 24/24 replies equal classic |
| `cargo fmt --check` on the changed Rust files, `make verify-used-by`, `make verify-env-var-docs`, `scripts/ci/check_cross_repo_refs.py`, `check_technical_reports_layout.py`, `gen_reports_index.py --check` | pass |

The `cuda_qmm_determinism`, byte-identity and Inkling 2 Mini rows were measured before main was merged into the branch and were not repeated. Not run: the workspace-wide all-targets clippy, the full CUDA suite (`make verify-test-cuda`), and anything on Metal or ROCm. On Metal the change only clears the allocator cache after the startup probes; its bytes there were not measured.

## 8. Follow-ups

- The stream-K decode engine stays the CUDA default (#3928 kept `MLXCEL_SDPA_DETERMINISTIC` opt-in). Any other change to the allocator state before the first request, not only a probe, can move a GB10 server's temperature-0 text past 256 positions; this PR removes the one a declined drafter caused.
- PR #4433 (merged into main before this PR) turned the Qwen4-Exp prompt-lookup decline in `with_speculative_dispatch` into a token-only decline that also covers the full-model drafter, whose weights a declined target no longer loads. The `release_startup_probe_buffers` call stays in that block; `declined_prompt_lookup_releases_the_probe_buffers` and `a_declined_full_model_drafter_releases_the_probe_buffers` fail if it is lost.
- #4419 (open) works on an exact CUDA verify for Muse Glimmer and Inkling 2. A pairing it admits keeps its dispatch, and this release still runs after its probes.
