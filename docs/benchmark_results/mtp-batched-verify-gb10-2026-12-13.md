# Batched MTP verify for Mellum and Nemotron-H on GB10

Issue #3878 asked whether the Mellum 2.1 and Nemotron 3.5 Super bundled MTP
heads can decode faster than classic decode once the verify forward stops
replaying `[bonus] ++ draft` one decode step per position. The answer on this
host is no. A verify forward that is byte-identical to classic decode can batch
only the norms and the routed experts' gathers, which lowers its cost by 2 to
16 percent, and both pairings stay below classic decode. The batching that
would pay (one weight read per block for the projections and the LM head) is
not byte-identical here, and this record says which operation breaks it.

## Setup

One NVIDIA GB10 (121 GiB unified memory, compute capability 12.1, driver
580.178.04, kernel 7.0.0-1019-nvidia), mlxcel at the #3878 branch on top of
`07af0f2df`, `test-fast` profile, `--features cuda`, compiled for `sm_121`.
Three other build jobs shared the host during every run, so absolute tok/s
moves by several percent between rounds; the null arm below measures that.

- `JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP`, BF16: 28 layers (21 sliding,
  window 1024, and 7 full), 64 experts with 8 routed per token, hidden 2304,
  vocabulary 98304. Head block size 2.
- `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (the nativ-community NVFP4
  pack): Mamba-2, attention and latent MoE blocks, 512 experts with 22 routed
  per token, hidden 4096, vocabulary 131072. Head block size 4.

All measurements run under `gpu-lock`. Reproduce the surveys with the ignored
tests in `src/models/mellum_mtp_verify_survey_tests.rs` and
`src/models/nemotron_h_mtp_verify_survey_tests.rs` (their module docs list the
environment variables).

## Which sub-operations are row-identical

Each sub-operation is run over a `[1, K, ..]` block and over its `K` rows one
at a time, on the same activations, and the outputs are compared byte for
byte, at `K` = 2, 3 and 4.

| Sub-operation | Mellum (BF16) | Nemotron-H (NVFP4) |
|---|---|---|
| Embedding lookup | equal | equal |
| RMS norms, final norm | equal | equal |
| Gated Mamba norm, causal conv1d | n/a | equal |
| RoPE (isolated, one offset) | equal | n/a |
| Attention q/k/v/o projections | differ at every K | differ at every K |
| Mamba `in_proj` / `out_proj` | n/a | differ at every K |
| MoE latent projections | n/a | differ at every K |
| MoE router gate | differs in 1 of 6 draws | scores differ at every K |
| Routed experts (gather) | equal | equal |
| Shared expert | n/a | equal |
| LM head | differs at every K | differs at every K |

The Mellum projections are dense `matmul` products; a row of an `M = K`
product differs from the `M = 1` product in 5 to 885 bytes of a surveyed
block's output. The
Nemotron projections are NVFP4 `quantized_matmul` products, which on compute
capability 12.1 take MLX's `fp_qmv` kernel; it is not row-invariant either (80
of 74240 bytes for a Mamba `in_proj` block of 2, 220 of 524288 for the LM
head). Isolated RoPE compared equal at the one offset surveyed, but MLX's CUDA
RoPE uses a different kernel for one row than for several and is known to
round differently on occasion (#2191), so the byte-identical plan keeps it per
row.

## Probe verdicts per plan

The block-versus-chain probe compares the verify forward under a plan with
classic decode steps replayed on the same state, for every width in
`2..=K`, with a rejected block rolled back in between.

| Plan | Mellum, K = 2, 3, 4 | Nemotron-H, K = 2, 3, 4 |
|---|---|---|
| Decode-step chain | equal | equal |
| Everything batched | differs at position 0 (89587 of 196608 logit bytes) | differs at position 0 (105186 of 262144) |
| Everything but the router | differs at position 0 | differs at position 0 |
| Norms and routed experts only | equal | equal |
| Nothing batched (block control flow only) | equal | equal |

The gate tries the first three block plans in that order and serves the first
that is equal, so on this host both families run "norms and routed experts
only".

## Verify cost

One verify forward of `K` rows after a 64-token prompt, in units of one
classic decode step (medians of 9, interleaved arms).

| Plan | Mellum K=2 | K=3 | K=4 | Nemotron-H K=2 | K=3 | K=4 |
|---|---|---|---|---|---|---|
| Decode-step chain | 1.69 | 2.39 | 3.35 | 2.01 | 3.07 | 4.03 |
| Norms and routed experts only (byte-identical) | 1.66 | 2.23 | 2.80 | 1.79 | 2.65 | 3.42 |
| Everything batched (not byte-identical) | 1.49 | 1.93 | 2.33 | 1.26 | 1.48 | 1.68 |

The Nemotron-H chain evaluates after every step, the Mellum chain builds the
whole block lazily, which is why the Mellum chain already costs less than `K`
steps. On Nemotron-H the projections alone account for most of the gap: with
only the projections batched the cost is 1.38, 1.66 and 2.03 steps.

A round at Nemotron-H block 4 emits about 3.4 tokens (bonus plus 2.38 accepted
drafts) and, going by the throughput below, pays the verify plus about 0.4 to
0.5 steps for the three head steps and the round loop. At 3.42 steps of verify
that is slower than classic decode; at 1.68 it would be about 1.5 times
faster, which is the size of what the non-row-invariant `fp_qmv` product keeps
out of reach. At Mellum block 2 a round emits about 1.87 tokens and pays the
verify plus about 0.4 steps, so even the fully batched, inexact verify (1.49
steps) would not get above classic decode there: the routed experts dominate a
Mellum step and two tokens route to two sets of experts.

## Decode throughput

`speculative_bench`, B = 1, temperature 0, three interleaved rounds of classic,
drafter with the decode-step chain (`MLXCEL_MTP_VERIFY_BLOCK=0`), drafter with
the block verify, and classic again as a null arm. tok/s:

| Arm | Nemotron-H, block 4, 200 tokens | Mellum, block 2, 256 tokens |
|---|---|---|
| Classic | 13.7, 13.4, 13.3 | 44.4, 38.0, 40.7 |
| Classic again (null arm) | 13.6, 13.3, 13.8 | 44.5, 41.0, 39.7 |
| Drafter, decode-step chain | 10.1, 10.4, 10.3 | 40.1, 35.3, 33.2 |
| Drafter, block verify | 11.4, 11.7, 11.7 | 41.3, 39.0, 37.8 |

Nemotron-H: the block verify is 12 to 14 percent faster than the chain in
every round (the null arm moves by at most 4 percent) and 12 to 17 percent
slower than classic decode. Acceptance is identical in every drafter run
(79.3 percent, 2.38 accepted drafts per round), as it must be when the verify
logits are.

The three Nemotron-H rounds above, and the sub-operation and cost surveys,
ran on an intermediate build with the same verify forward and an earlier form
of the probe. A fourth Nemotron-H round on the final build gave 13.2 classic,
10.2 with the chain, 11.3 with the block verify and 13.2 for the null arm; the
Mellum rounds are all on the final build.

Mellum: the block verify is ahead of the chain in every round by 1.2 to 4.6
tok/s, but the null arm moves by up to 3.0 tok/s on this loaded host, so only
the direction is established. It is below classic decode in two rounds of
three and within the null spread in the third. Acceptance is 88.9 percent in
every drafter run.

## Output identity

`mlxcel generate --temp 0 -n 256 --show-reasoning`, classic against
`--draft-model` set to the target:

- Mellum, 15-token prompt: the generated text is byte-identical for classic,
  the block verify at block 2 (119 of 137 drafts accepted, so 18 rejected
  tails were rolled back), the decode-step chain, and the block verify at
  block 4 (155 of 299 accepted).
- Mellum, 2,563-token prompt, default settings: two classic runs differ from
  each other, so identity cannot be decided (see the section on
  reproducibility).
- Mellum, 2,563-token prompt, `MLXCEL_SDPA_DETERMINISTIC=1`: three classic
  runs are byte-identical to each other, and so are two runs with the block
  verify at block 2 (114 of 142 drafts accepted, so 28 rejected drafts were
  rolled back past the sliding window), the decode-step chain, and the block
  verify at block 4 (142 of 340 accepted).
- Nemotron-H, `Write a quicksort in Python.`: the generated text is
  byte-identical for classic, the block verify at block 4 (179 of 231 drafts
  accepted, so 52 rejected drafts were rolled back) and the decode-step chain.

`mlxcel-server`, one `/v1/completions` request (160 tokens) and one
`/v1/chat/completions` request (200 tokens) at temperature 0, a server without
a drafter against one started with `--model-draft` set to the target and
`MLXCEL_ENABLE_MTP_B1=1` (without it the adaptive policy declines the B = 1
burst on this host and the requests run classic decode):

- Mellum: both responses are identical; the chat request ran 109 rounds with
  91 drafts accepted, the completion 80 rounds with 79 accepted.
- Nemotron-H: both responses are identical; the chat request ran 63 rounds
  with 137 of 187 drafts accepted, the completion 42 rounds with 118 of 124.

The same server pair on the 2,563-token Mellum prompt (256 tokens per request)
with `MLXCEL_SDPA_DETERMINISTIC=1`: two classic servers and the drafter server
return identical `/v1/completions` and `/v1/chat/completions` responses, with
142 and 141 rounds and 113 and 114 drafts accepted.

## Default decode attention is not reproducible from 256 tokens of context

While building the probe, draws with a long prompt declined at random for
every verify mode, the decode-step chain included. The cause is not in the
speculative path and not in this branch: it is the non-deterministic cuDNN
one-row decode SDPA on CUDA (#2128), which #3898 (PR #3908) found behind the
same symptom on Mellum (ten cold runs of one long prompt gave seven different
replies) and which `MLXCEL_SDPA_DETERMINISTIC=1` turns off.

`mellum_decode_reproducibility` prefills the same prompt on separate fresh
states and runs four classic decode steps on each
(`MellumModel::forward_with_caches`), comparing the logits of each step with a
reference run. Five repeats per prompt length (two evaluated step by step, two
built lazily, one inside the lookahead scope), counting the repeats in which
any step differs:

| Prompt tokens | 240 | 256 | 260 | 280 | 400 | 1000 | 1023 | 1500 |
|---|---|---|---|---|---|---|---|---|
| Default, repeats that differ, of 5 | 0 | 5 | 1 | 3 | 1 | 5 | 0 | 1 |
| `MLXCEL_SDPA_DETERMINISTIC=1` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

By default every repeat is byte-identical below 256 tokens (also at 200), and
from 256 on the difference appears in some runs and not in others, usually
from the second or third step on. `MLXCEL_KV_INPLACE_WRITE=0` does not change
it. A `mlxcel` binary built from the main tree on 2026-12-10, without any of
this work, shows the same thing: two different texts in three classic runs of
the 2,563-token prompt. With the switch on, every repeat at every length is
byte-identical.

What this means for the verify:

- With `MLXCEL_SDPA_DETERMINISTIC=1` the block-versus-chain probe passes for
  the decode-step chain and for the byte-identical plan at blocks 2 and 4 at
  each of 18 prompt lengths: 16, 240 to 600, 1000, 1021 to 1025 (the rotating
  cache's wrap point inside the block), 1032 and 1500. The same sweep without
  the switch passed at every length up to 240 and failed at similar rates for
  the plan and for the chain from 260 on, which was the reference moving.
- With the switch, `mlxcel generate` and `mlxcel-server` output on the
  2,563-token prompt is byte-identical between classic decode and the drafter
  (see Output identity above and the server runs below).
- The Mellum gate keeps 16-token draws, because the default attention cannot
  serve as a reference for a longer one. At blocks 15 and 16 the probe's own
  walk crosses 256 tokens, so the gate may decline MTP there by default.
- Without the switch, temperature-0 output on a long prompt varies from run
  to run with or without a drafter. The drafter does not add to that: its
  verify logits are the decode chain's.
- Past the window the block verify costs less than the chain: after an
  1100-token prompt, 1.57 against 1.93 steps at block 2 and 2.74 against 3.76
  at block 4.

## What would change the result

- A row-invariant `fp_qmv` (or routing verify-width NVFP4 products through a
  kernel that is row-identical to the `M = 1` one) would let the Nemotron-H
  projections batch: 1.68 instead of 3.42 steps at block 4.
- A row-invariant dense product, as Inkling uses on Metal
  (`mlxcel_core::row_invariant`), would do the same for the BF16 Mellum
  projections and LM head, although the Mellum expert traffic limits the gain.
