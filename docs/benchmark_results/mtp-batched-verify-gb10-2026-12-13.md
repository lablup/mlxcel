# Batched MTP verify for Mellum and Nemotron-H on GB10

Issue #3878 asked whether the Mellum 2.1 and Nemotron 3.5 Super bundled MTP
heads can decode faster than classic decode once the verify forward stops
replaying `[bonus] ++ draft` one decode step per position. The answer on this
host is no. A verify forward that is byte-identical to classic decode can batch
only the norms and the routed experts' gathers, which lowers its cost by 2 to
16 percent, and both pairings stay below classic decode. The batching that
would pay (one weight read per block for the projections and the LM head) is
not byte-identical here, and this record says which operation breaks it.

**Update, issue #3912.** The operation that breaks it is the dense `matmul`,
on both checkpoints: the Nemotron 3.5 Super NVFP4 pack keeps its Mamba,
attention, latent, router and head projections in BF16, and only its experts
are NVFP4. The first version of this record attributed the Nemotron-H
divergence to MLX's `fp_qmv`; that kernel is row-identical. With a multi-row
gemv that reproduces the one-row kernel's bytes, the fully batched plan is
byte-identical on both checkpoints and the Nemotron-H drafter decodes faster
than classic decode. See "After issue #3912" at the end; the sections before
it are the #3878 measurements, with the attribution corrected.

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

| Sub-operation | Mellum (BF16) | Nemotron-H (BF16 projections, NVFP4 experts) |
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
block's output. The Nemotron projections in this table are dense BF16
`matmul` products as well (80 of 74240 bytes differ for a Mamba `in_proj`
block of 2, 220 of 524288 for the LM head). On CUDA MLX multiplies one row
with its own gemv kernel and several rows with cuBLASLt, and the two sum in
different orders. The pack's NVFP4 products are the routed experts and the
shared expert, which take `fp_gather_qmv` and `fp_qmv` and compare equal. Isolated RoPE compared equal at the one offset surveyed, but MLX's CUDA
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
faster, which is the size of what the dense product's two kernels keep out of
reach. At Mellum block 2 a round emits about 1.87 tokens and pays the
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

- A dense product over the block that keeps the one-row product's bytes
  would let the Nemotron-H projections batch (1.68 instead of 3.42 steps at
  block 4) and the Mellum projections and LM head too, although the Mellum
  expert traffic limits the gain there. Issue #3912 added it; the next
  section has the result.
## After issue #3912

Same host, driver and kernel as above, mlxcel at the #3912 branch on top of
`53da2a7ec`, `test-fast` profile, `--features cuda`, compiled for `sm_121`.
Other build jobs shared the host again; the null arms measure that.

### What differs between one row and several

The first version of this record blamed MLX's NVFP4 `fp_qmv` for the
Nemotron-H divergence. Three checks say otherwise:

- The pack's safetensors headers. Every Mamba `in_proj` / `out_proj`,
  attention q/k/v/o, latent projection, router gate and the LM head is a
  BF16 `[N, K]` tensor. The only packed (`U32` weight, `U8` scales) tensors
  are the routed experts (`switch_mlp.fc1` / `fc2`) and the shared expert
  (`shared_experts.up_proj` / `down_proj`). The loaded model agrees: the
  survey's `KIND` lines report `dense` for `in_proj`, `q_proj`, the latent
  projection and the LM head.
- `fp_qmv_multirow_matches_per_row_bitwise`
  (`src/lib/mlxcel-core/src/ffi_tests.rs`) passes on the unmodified kernel:
  random NVFP4 weights at the shared expert's shapes (4096 to 5376 and 5376
  to 4096, group 16, BF16 activations), 2 to 4 rows, with and without the
  per-tensor scale. `fp_qmv` offsets each row inside one launch and picks
  `n_per_thread` from `K` and the base pointers, so its rows are identical
  by construction; the survey's "shared expert: equal" row says the same.
- A dense product is not: `Matmul::eval_gpu` sends `M == 1` to MLX's
  `gemv_single` kernel and `M > 1` to cuBLASLt
  (`mlx/backend/cuda/matmul.cpp`), and the two sum in different orders.
  `block_matmul_differs_from_single_row_matmul`
  (`src/lib/mlxcel-core/src/gemv_rows_tests.rs`) pins that at the `in_proj`
  shape.

So no `fp_qmv` change was made. The fix is on the dense side.

### A multi-row gemv with the one-row kernel's bytes

`mlxcel_core::gemv_rows` (`src/lib/mlxcelverse/kernels/gemv_rows.cpp`) reads
each weight row once for up to 16 input rows and gives every input row the
arithmetic of `gemv_single`: the same elements per lane step (4, 2 or 1 from
`K` and the pointers' alignment), the same ascending FMA walk per lane into
an fp32 register, the same warp reduction, one cast to the output dtype. The
decode step is untouched and keeps calling `matmul`. The verify forwards call
it for batched dense projections, the router's gate product and the LM head
(`block_projection` in `src/models/mtp_block_verify.rs`); a quantized layer
keeps its own forward. `MLXCEL_GEMV_ROWS=0` turns it off.

`gemv_rows_matches_single_row_matmul_bitwise` compares every row of a block
with `matmul` of that row alone, at every dense projection shape of the two
checkpoints (4096 to 18560, 8192 to 4096, 4096 to 4096 / 256 / 1024 / 512,
1024 to 4096, 4096 to 131072, 2304 to 2304 / 64) in BF16 at 2 to 16 rows,
and at widths that take each lane step in BF16, F16 and F32. Zero differing
bytes.

The sub-operation survey on the real checkpoints, block against rows, `K` =
2, 3 and 4 (the `.matmul` lines are the layer's own forward over the block):

| Sub-operation | Mellum | Nemotron-H |
|---|---|---|
| Attention q/k/v/o, through `gemv_rows` | equal | equal |
| Attention `q_proj`, `matmul` | differs (5 to 15 bytes of a block) | differs (8 to 24) |
| Mamba `in_proj` / `out_proj`, through `gemv_rows` | n/a | equal |
| Mamba `in_proj`, `matmul` | n/a | differs (80 to 115) |
| MoE latent projections, through `gemv_rows` | n/a | equal |
| Router gate, through `gemv_rows` | equal | indices and scores equal |
| Router gate, `matmul` | differs in 1 of 6 draws | scores differ at every K |
| LM head, through `gemv_rows` | equal | equal |
| LM head, `matmul` | differs (81 to 168) | differs (220 to 454) |
| Routed experts and every other sub-operation of the first table | equal | equal |

The kernel takes as long as cuBLASLt on these products (Nemotron-H LM head,
4 rows: 5.11 ms against 5.26 ms; Mamba `in_proj`: 1.01 against 1.05), and a
quarter of four one-row products (20.2 ms and 4.10 ms).

### Probe verdicts and verify cost

`MLXCEL_SDPA_DETERMINISTIC=1`. The probe compares a plan's verify forward
with classic decode steps replayed on the same state.

| Plan | Mellum, K = 2, 3, 4 | Nemotron-H, K = 2, 3, 4 |
|---|---|---|
| Everything batched | equal | equal |
| Everything but the router | equal | equal |
| Everything but RoPE and the router (new rung) | equal | equal |
| Norms and routed experts only | equal | equal |

The gate now serves "everything batched" on both checkpoints. One verify
forward after a 64-token prompt, in classic decode steps (medians of 9,
interleaved arms):

| Plan | Mellum K=2 | K=3 | K=4 | Nemotron-H K=2 | K=3 | K=4 |
|---|---|---|---|---|---|---|
| Decode-step chain | 1.65 | 2.35 | 3.30 | 2.00 | 2.99 | 4.00 |
| Norms and routed experts only (the plan before #3912) | 1.62 | 2.16 | 2.81 | 1.82 | 2.63 | 3.43 |
| Everything batched (byte-identical) | 1.43 | 1.85 | 2.29 | 1.22 | 1.43 | 1.61 |

### Decode throughput

`speculative_bench`, B = 1, temperature 0, default attention, three
interleaved rounds of five arms, one process per arm, the whole sweep under
one `gpu-lock`: classic, drafter with the decode-step chain
(`MLXCEL_MTP_VERIFY_BLOCK=0`), drafter with the plan before #3912
(`MLXCEL_GEMV_ROWS=0`), drafter with the batched verify, and classic again
as the null arm. tok/s per round:

Nemotron 3.5 Super, block 4:

| Arm | `Write a quicksort in Python.` (152 tokens) | Default bench prompt (101 tokens) |
|---|---|---|
| Classic | 13.5, 13.7, 13.5 | 13.5, 13.5, 13.3 |
| Classic again (null arm) | 13.5, 13.5, 13.8 | 13.7, 13.2, 13.7 |
| Drafter, decode-step chain | 10.3, 10.2, 10.2 | 8.1, 8.2, 7.8 |
| Drafter, plan before #3912 | 11.7, 11.6, 11.6 | 8.8, 9.3, 8.8 |
| Drafter, batched verify | 23.1, 22.4, 22.5 | 18.0, 17.5, 18.5 |

The first prompt reproduces the #3878 rows above (acceptance 79.3 percent,
2.38 accepted drafts per round; chain and the old plan land where they did).
The batched verify is 1.64 to 1.71 times classic decode there, round by
round, and 1.30 to 1.39 times on the default prompt, where acceptance is
57.0 percent (1.71 accepted drafts per round). The null arm moves by at most
0.4 tok/s. Acceptance is identical in every drafter run of a prompt.

Mellum 2.1 12B, block 2, `Write a quicksort in Python.`, 256 tokens,
acceptance 88.9 percent in every drafter run:

| Arm | tok/s |
|---|---|
| Classic | 44.8, 46.6, 45.8 |
| Classic again (null arm) | 46.2, 45.0, 46.4 |
| Drafter, decode-step chain | 42.0, 41.3, 41.5 |
| Drafter, plan before #3912 | 43.9, 43.0, 43.0 |
| Drafter, batched verify | 46.5, 45.8, 46.6 |

The batched verify is ahead of the old plan in every round by 2.6 to 3.6
tok/s and level with classic decode: the difference to classic is inside
the null arm's 1.6 tok/s. A block of 2 emits about 1.9 tokens for 1.43 steps
of verify plus the head step and the round loop, and the routed experts,
which two tokens route separately, still dominate a Mellum step.

### Output identity

`mlxcel generate --temp 0 -n 200 --show-reasoning` on the Nemotron 3.5 Super
pack with `MLXCEL_SDPA_DETERMINISTIC=1`, generated text compared byte for
byte (the timing and acceptance lines excluded):

- `Write a quicksort in Python.`: classic, the batched verify at block 4
  (137 of 187 drafts accepted in 63 rounds, so 50 rejected drafts were rolled
  back) and the decode-step chain at block 4 are identical.
- A 3,360-character prompt (six paragraphs of design notes and an
  instruction): two classic runs and two runs of the batched verify at
  block 4 (one with `--draft-block-size 4`, one at the CLI default, which
  resolved to 4 here) are identical (140 of 179 drafts accepted in 60
  rounds).

The same on Mellum 2.1 12B with `-n 256`: classic, the batched verify at
block 2 (119 of 137 drafts accepted) and at block 4 (155 of 299) are
identical on the short prompt, and classic and block 2 (108 of 147) on the
long one.

Not run for #3912: `mlxcel-server` with `--model-draft`, Metal (the kernel
is CUDA only), and CUDA parts other than sm_121.

## Server B = 1 default, issue #3929

Same host, driver and kernel, mlxcel `85a9a7f0e` (main after #3924),
`test-fast` profile, `--features cuda`. Sibling build and test jobs shared
the host; every server ran under `gpu-lock`. Each arm is its own
`mlxcel-server` process with its own `MLXCEL_CACHE_DIR`, so no arm reads a
persisted verdict: `classic` (no drafter), `on` (`--model-draft` set to the
target, `MLXCEL_ENABLE_MTP_B1=1`), `off` (drafter loaded,
`MLXCEL_ENABLE_MTP_B1=0`), `adaptive` (drafter loaded, switch unset; four
profiling requests on other prompts first, then measured) and `null` (a
second classic server). The arm order rotates by round. Each server gets a
warmup request, then the code prompt (`Write a quicksort in Python.`) and a
prose prompt (a request to explain why the sky is blue and sunsets are red)
through `/apply-template` and the native `/completion` route, 256 tokens,
temperature 0, default attention. tok/s is the server's own
`predicted_per_second`; a drafter-served request also reports
`draft_n` / `draft_n_accepted`, which is how each row below is known to have
run the burst.

### What the policy decides

Before this issue the hint store on this host held v3 verdicts from before
the batched verify, `decline` for both pairings, and a default launch read
them back: the server ran classic decode unless `MLXCEL_ENABLE_MTP_B1=1`.
With an empty store the adaptive policy settles like this, the same in every
round (log line `adaptive MTP policy: settled verdict`):

| Pairing | Accepted per round | Classic step | Estimate | Zone | Static default before #3929 | Verdict |
|---|---|---|---|---|---|---|
| Nemotron 3.5 Super NVFP4, block 4 | 2.12 | 78.2 to 79.3 ms | 1.71, 1.73, 1.75 | Enable | decline | enable |
| Mellum 2.1 12B, block 2 | 0.70 | 23.9 to 25.7 ms | 1.18, 1.20, 1.20 | Ambiguous | decline | decline |

The static gate declines both on CUDA: both targets report
`supports_batching() == true` and `wide_quantized_projections()` is false
off Apple Silicon. The Mellum verdict is therefore the static default's,
and the Nemotron verdict is the estimate's, which sits 0.2 above the 1.5
enable floor.

### Throughput

tok/s per round (rounds 1, 2, 3):

Nemotron 3.5 Super NVFP4, block 4:

| Arm | Code | Prose |
|---|---|---|
| Classic | 12.9, -, 12.8 | 13.1, -, 13.0 |
| Classic again (null arm) | 12.4, 12.3, 12.5 | 13.1, 12.3, 12.6 |
| Drafter, switch `0` | 12.4, 12.7, 11.9 | 11.2, 13.1, 12.1 |
| Drafter, switch `1` | 22.3, 21.9, 22.0 | 20.8, 19.2, 21.4 |
| Drafter, adaptive | 20.9, 21.4, 21.6 | 20.8, 19.8, 20.6 |

The round 2 classic server was killed during its warmup request (another
job on the host took the memory); the null arm covers that round. Against
the mean of the round's classic servers, the forced burst is 1.74x to 1.78x
on the code prompt and 1.56x to 1.67x on the prose prompt, and the adaptive
arm 1.65x to 1.74x and 1.59x to 1.61x. Acceptance is 76 to 77 percent on code
(178 to 179 of 231 to 233 drafts) and 69 to 71 percent on prose. The two
classic servers differ by at most 0.8 tok/s in a round, and the `0` arm,
which decodes classically with the drafter loaded, lands in the same band.

Mellum 2.1 12B, block 2:

| Arm | Code | Prose |
|---|---|---|
| Classic | 34.5, 41.2, 37.2 | 37.7, 42.2, 38.4 |
| Classic again (null arm) | 42.6, 39.2, 40.3 | 43.3, 40.2, 41.8 |
| Drafter, switch `0` | 41.7, 41.0, 41.6 | 42.4, 41.3, 41.0 |
| Drafter, switch `1` | 45.0, 44.8, 42.0 | 43.9, 43.6, 40.3 |
| Drafter, adaptive (declined) | 42.1, 37.0, 41.2 | 43.4, 38.0, 41.9 |

The forced burst is ahead of the `0` arm in five of six pairs, by 1 to 10
percent, and behind it once, by 2 percent; the two classic servers differ
by up to 8.1 tok/s in a round. That is the "level with classic" of the
`speculative_bench` rows above with a small edge, not a gain this protocol
separates from host noise. Acceptance: 119 of 137 drafts on code, 108 of
147 on prose.

### Output identity

With `MLXCEL_SDPA_DETERMINISTIC=1`, one server per arm (classic, `on`,
adaptive after settling, and a second classic server), `/v1/chat/completions`
and `/v1/completions` on both prompts at temperature 0, 256 tokens: all four
servers return byte-identical text on all four requests, for both pairings.
The chat responses carry `draft_n` for the drafter-served arms (Nemotron:
179 of 231 accepted on code, 167 of 265 on prose; Mellum `on`: 119 of 137
and 108 of 147), and the server log records a speculative burst for every
completion request of those arms. The Mellum adaptive server had settled
to decline, so its rows compare classic against classic.

Without the switch, in the throughput sweep, every Mellum response on both
prompts is byte-identical across all 15 servers. On Nemotron, where the
context passes 256 tokens, the two classic servers already disagree with
each other on the prose prompt, so identity cannot be decided there; on the
code prompt every classic, null, `0` and `1` server agrees, and the three
adaptive servers agree with each other but differ from them in the last
two tokens (position 255 of 256). The split tracks whether the process ran
the adaptive profiling window: after the change the profiling server again
returns the adaptive text, while a restart that loaded the persisted
verdict, the `MLXCEL_MTP_ADAPTIVE=0` server, and a classic server that
replayed the same warmup and profiling prompts all return the classic text,
so the request history alone does not explain it. The cause is not
isolated. It appears only with the default decode attention, which is
already not reproducible at this context length (the prose rows); with
`MLXCEL_SDPA_DETERMINISTIC=1` an adaptive server that profiled returns
the classic server's bytes on every request.

The profiling-window attribution did not hold up: see "Positions 255 and
256" under issue #3960 below, where a classic server alone returns both
texts.

### Decision

- The persisted hint format moves to v4, so every v3 verdict, including
  the stale Nemotron-H decline, is dropped and the pairing re-profiles once.
  That alone makes a default launch run the Nemotron burst on this host.
- The static default enables a batch-capable target off Apple Silicon when
  its verify block is proven to batch the dense projections and the LM head
  (`BlockVerifyPlan::batches_weight_reads`). Only Nemotron-H qualifies. Its
  estimate clears the enable floor by 0.2, a margin a lower-acceptance
  workload can erase, and with `MLXCEL_MTP_ADAPTIVE=0` the static default is
  the whole decision, so it now says enable for a pairing measured 1.56x to
  1.78x. The exception follows the served plan: with `MLXCEL_GEMV_ROWS=0` or
  `MLXCEL_MTP_VERIFY_BLOCK=0` the burst is slower than classic decode (rows
  above), and the static default declines again. A persisted adaptive
  `enable` carries no plan and is reused under those switches;
  `MLXCEL_ENABLE_MTP_B1=0` turns the burst off regardless.
- Mellum keeps declining by default. `MLXCEL_ENABLE_MTP_B1=1` opts in.

### After the change

The patched server, one round, launched with no environment overrides and
the real hint store, which still held the two v3 `decline` verdicts:

- Nemotron: the v3 hint was ignored and the pairing profiled
  (`GET /v1/internal/mtp-policy` reported `profiling`, then `settled` /
  `enable`, estimate 1.72), and the v4 hint replaced the v3 file. A restart
  loaded the persisted `enable` without profiling. Code and prose ran at
  20.8 and 20.4 tok/s on the first server and 21.3 and 20.1 on the restart,
  every request drafter-served. With `MLXCEL_MTP_ADAPTIVE=0` the endpoint
  reports `adaptive_disabled` with `mtp_enabled: true` (the new static
  default; it was `false` before) and the burst ran at 21.5 and 21.1 tok/s.
- Mellum: profiled and settled to `decline` as before, and with
  `MLXCEL_MTP_ADAPTIVE=0` the static default stays `false`.
- Output identity on that default path, `MLXCEL_SDPA_DETERMINISTIC=1`: the
  Nemotron server restored its `enable` verdict and returned text
  byte-identical to a classic server on the chat and completion routes for
  both prompts (chat: 179 of 231 and 167 of 265 drafts accepted; the log
  records a speculative burst for every request).

- `MLXCEL_MTP_ADAPTIVE=0 MLXCEL_GEMV_ROWS=0` on Nemotron: the gate falls
  back to the per-row projection plan (the batched plans are not
  byte-identical without `gemv_rows`), the static default reports
  `mtp_enabled: false`, and both prompts decode classically (12.0 and 12.6
  tok/s).

Not run for #3929: Metal, CUDA parts other than sm_121, the streaming
routes with a drafter, and the Mellum burst on prompts long enough for its
exactness probe to cross 256 tokens.

## Scope of the Nemotron-H default, issue #3960

Same host, mlxcel `2386e2be7` plus the #3960 branch, `test-fast` profile,
`--features cuda`, every server under `gpu-lock`, protocol of the #3929
section (own `MLXCEL_CACHE_DIR` per server, warmup, then the code and prose
prompts through `/apply-template` and `/completion`, 256 tokens,
temperature 0).

### What changed

- The static default enables a Nemotron-H target only when its verify block
  is proven on the fully batched plan (`BlockVerifyPlan::BATCHED`), the
  only rung measured above. `ROW_ROUTER` and `ROW_ROPE` still batch the
  projections and the LM head, but they decline until a measurement covers
  them.
- The persisted hint moves to v5 and records the static-default input it
  was settled under. A hint settled under a different value is discarded,
  so after `MLXCEL_GEMV_ROWS=0` or `MLXCEL_MTP_VERIFY_BLOCK=0` the pairing
  re-profiles instead of restoring an `enable` earned on the batched plan.
  The profiling window runs the burst; `MLXCEL_ENABLE_MTP_B1=0` is still
  the only unconditional off switch.

### Which checkpoint the default was measured on

The Nemotron 3.5 Super rows of the #3929 section are
`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, whose `model_type` is
`nemotron_h_omni`. It loads as `LoadedModel::NemotronHNanoOmniVLM` (the
startup log says `model_type=NemotronHNanoOmniVLM`, and the host's v4
hint from #3936 names this directory), and the VLM wrapper's text model is
the same `NemotronHModel` whose plan the default reads. So the wrapper arm
of `mtp_verify_batches_weight_reads` is the measured one. No checkpoint on
this host loads as the plain `LoadedModel::NemotronH` with an MTP head (the
Nemotron 3 Nano 30B packs carry no `mtp.*` tensors), so that arm, which
runs the same decoder code, is the unmeasured one.

### Re-measurement attempt

The n >= 3 interleaved re-measurement the issue asks for did not complete
on this tree:

- With `--ctx-size 8192` and the default auto `--parallel`, the server
  resolves `kv_unified=true` and installs a shared KV budget, and
  `BatchScheduler::try_speculative_burst` returns before any gate when a
  shared budget is set. The forced-on server reported `state: forced`,
  proved `BATCHED` at block 4, and still decoded classically (11.9 and 13.4
  tok/s, no `draft_n`). The #3929 rows were taken without `--ctx-size`.
- Without `--ctx-size` the burst runs (`Speculative burst completed` on the
  warmup request), and the server then aborts on the next request with
  `cudaGraphAddKernelNode(&node, graph_, NULL, 0, &params) failed: invalid
  argument`. The warmup burst that succeeds ran a single verify round
  (3 tokens, EOS); the abort comes on the next request's burst. It
  reproduced on every forced-on server (default environment,
  `MLXCEL_DECODE_GRAPHS=0`, `MLXCEL_PROMPT_CACHE_ENABLED=0`) and on the
  adaptive server. With `MLX_USE_CUDA_GRAPHS=0` the same request aborts
  with `cudaLaunchKernelExC(&config, func, params) failed: invalid
  argument`, so a kernel launch configuration is invalid rather than the
  graph itself. With `MLXCEL_GEMV_ROWS=0` the server aborts the same way
  during the startup exactness probe. The classic servers did not abort:
  classic 13.57 (code) and 13.53 (prose) tok/s, null arm 13.64 and 13.67.
  #3650, which landed after #3936 and changed the row-batched GEMV, the
  decode path and server scheduling on CUDA, is the first suspect; the
  #3936 base was not rebuilt to confirm it.

The wrapper arm stays in the family match on the strength of the #3929
rows, which were measured on this checkpoint. The abort is a defect on the
default path for this checkpoint on current main and needs its own fix
before the default can be re-measured.

### Re-measurement after the burst fix (issue #4036)

PR #4055 fixed the abort (the `gemm_rows_cp` shared-memory request exceeded
GB10's opt-in limit). The re-measurement ran on mlxcel `3291f33b0`
(main after #4055, no other change), `test-fast --features cuda`, CUDA
architecture 121 (resolved by the build with `MLX_CUDA_ARCHITECTURES`
unset), kernel 7.0.0-1019-nvidia, driver 580.178.04, every server under
`gpu-lock`, one server at a time, each stopped right after its requests.

Protocol of the #3929 section: arms classic, null (a second classic
server), forced (`MLXCEL_ENABLE_MTP_B1=1`) and adaptive (default
environment with the drafter; warmup plus four profiling requests, and
`GET /v1/internal/mtp-policy` reported `settled` / `enable` after 4
samples before the measured requests on every adaptive server). Own
`MLXCEL_CACHE_DIR` per server, so each adaptive server profiled. Code and
prose prompts through `/apply-template` and `/completion`, 256 tokens,
temperature 0, default attention, tok/s from `predicted_per_second`. No
`--ctx-size`: the startup line reads `kv_unified=true` with no KV budget,
the case where #4055 showed bursts still run, and no burst-decline line
appeared in any log. Arm order rotated per round (round 1 classic, null,
forced, adaptive; round 2 null, forced, adaptive, classic; round 3 forced,
adaptive, classic, null; round 4 adaptive, classic, null, forced).

`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (`NemotronHNanoOmniVLM`),
block 4, tok/s by round 1, 2, 3, 4:

| Arm | Code | Prose | Burst rounds (code / prose) |
|---|---|---|---|
| Classic | 13.2, 13.6, 13.5, 13.5 | 13.4, 13.7, 13.5, 13.5 | none |
| Null (classic again) | -, 13.4, 13.4, 13.5 | -, 13.5, 13.6, 13.4 | none |
| Forced | 25.7, 26.3, 25.4, 25.9 | 23.0, 24.4, 24.2, 23.9 | 68 / 74 every round |
| Adaptive | 26.0, 25.2, 26.0, 26.2 | 24.5, 23.1, 23.4, 24.3 | 69, 68, 68, 68 / 74 |

Burst rounds are the `MTP round-loop diagnostics ... rounds=` value of the
request's burst. Drafts accepted: 188 of 204 on code and 181 of 222 on
prose on every forced and settled adaptive request (adaptive round 1 code:
187 of 205). Rounds 2 to 4 are complete; the round 1 null server was lost
to an edit of the measurement script while it ran, not to the host.

Host load: the 1-minute load average at arm start fell from 11.8 (round 1,
an unrelated 14-core test process and an Actions runner job were running)
to 1.6 to 4.9 in rounds 3 and 4. The runner's WebUI Activity gate took the
GPU lock twice between arms; no arm overlapped it.

**Decision.** The slowest forced round (23.0 tok/s, prose) is above the
fastest null round (13.6 tok/s) on both prompts, and so is every adaptive
round. `NemotronHNanoOmniVLM` stays in `mtp_verify_batches_weight_reads`;
no code changes. The plain `LoadedModel::NemotronH` arm is still
unmeasured, because no checkpoint on this host loads as it with an MTP
head. It runs the same `NemotronHModel` decoder and the same plan probe,
so it keeps the default as an untested inference from the wrapper rows; a
plain-pack checkpoint with `mtp.*` tensors is what would test it.

### Positions 255 and 256

The #3929 record found adaptive servers diverging from classic at the end
of the code reply (positions 255 and 256) and tied the split to the
profiling window. Neither the position nor the adaptive-only pattern
reproduced as recorded: on this tree the code split sits at token 246, it
does not follow the profiling window, and a classic server reproduces it
alone.

The code reply has two texts, A and B, that differ at generated token 246
(prompt 22 tokens, so 268 keys): A has `**Base case**:`, B has
`**Base case:**`. Each server below received the code prompt N times with
`cache_prompt: false`:

| Server | Default attention | `MLXCEL_SDPA_DETERMINISTIC=1` |
|---|---|---|
| Classic, two servers, 8 requests each | A 9, B 7 (A on both first requests; then mixed) | B 4 of 4 |
| Forced, two servers, 8 each | B 16 of 16 | B 4 of 4 |
| Adaptive, two servers, 12 each (4 profiling, 8 settled) | settled: B 16 of 16; profiling: B 7, A 1 | not run |
| Sweep above, first code request per server | classic and null: A 7 of 7; forced: B 4 of 4; adaptive (settled): B 3, A 1 | |

So the burst is not needed for the divergence: a classic server
alternates between A and B on the same request, and with the switch every
classic and forced request returns B. The default-attention counts are
also skewed: the first code request of a fresh classic server returned A
10 times of 10, while forced and settled adaptive requests returned B in
41 of 42 (the exception is the round 1 adaptive server, 187 of 205 drafts
accepted) and profiling requests in 8 of 9, counting every server in this
record (the diagnostic and hint servers included). The classic
text from the blocked #3960 round 1 (PR #4035 tree) is A, so the texts themselves
did not change; which arm lands on which text did.

Why the reply flips there: with `n_probs: 5` on a deterministic classic
server, token 246 is an exact tie at the reported resolution (`:**` and
`**:` both at log-probability -1.0). The prose split in the sweep (one null
server against the other classic servers, at generated token 255) was not
probed this way: the deterministic server's prose text already departs from
the default text earlier, at another near-tie, so it has no token 255 to
compare. A last-bit change in the attention output decides such a tie.

Where that change comes from: `MLXCEL_SDPA_PLAN_DEBUG=1` on one classic
and one forced server lists every cuDNN-routed attention call (the trace
prints only on that route; one-row decode below 256 keys takes the vector
kernel and prints nothing). Apart from the prompt's prefill
(`q=1x32x128x128`, `causal=1`), every call is the one-row decode SDPA
(`q=1x32x1x128`, `decode=1`), on the classic path and inside the burst's
verify alike. From 257 keys (`k_extent=512`) the plan built for that call
is engine
`eng8_k40=0_k41=2_k24=2_k38=1_k27=0`, the stream-K engine of #2128 whose
summation order varies between calls. Barring stream-K while keeping
decode on cuDNN (`MLXCEL_SDPA_DETERMINISTIC=1
MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1`) stopped the alternation within a
classic server (B on requests 2 to 8) but the first request still returned
A, so stream-K is not the only input to the last bit on the cuDNN route;
moving decode to `sdpa_vector` (the switch alone) removed both. What
makes a fresh classic server's first request and the burst's requests
usually land on opposite sides of the tie was not isolated.

Conclusion: the divergence is the default CUDA one-row decode attention
past 256 keys (cuDNN) deciding an exact logit tie, of the kind already
recorded for Mellum above (#2128), though stream-K alone does not account
for all of it. The MTP burst and the profiling window are not required for
it, temperature-0 output is reproducible only with
`MLXCEL_SDPA_DETERMINISTIC=1`, and no code change follows from it.

### Hint v5 on a real server

A settled adaptive cache directory (round 1, `enable` earned on the
batched plan) restarted twice. Default environment: the log reads
`adaptive MTP policy: loaded persisted verdict Enable`, the policy stays
`settled`, and the request bursts (68 rounds). With `MLXCEL_GEMV_ROWS=0`:
the probe proves the per-row plan, the log reads `ignoring persisted
verdict Enable ... it was settled with verify_batches_weight_reads=true,
now false; re-profiling`, and the endpoint reports `profiling` with one
sample after the first request (13.1 tok/s, burst during the window).
