# Speculative-decoding acceptance rules

Speculative decoding proposes tokens with a cheap draft model and verifies them
with the expensive target model. The *acceptance rule* decides which proposals
survive. It determines two things at once: how many tokens a round emits per
target forward (throughput) and what distribution the emitted stream follows
(correctness). This document states which rule each code path runs, what each
one guarantees, and how a request reports what speculation did.

## The rules

Write `p` for the target model's effective next-token distribution at a verify
position (after token bias, penalties, top-k / top-p / min-p filtering on the
untempered distribution, XTC on the renormalised filtered row, and the final
temperature scaling) and `q` for the distribution the drafter actually drew
its proposal from.

### Sampler-match (the default at `temperature > 0`)

Accept the drafted token iff it equals a fresh draw from `p`; emit that draw on
both branches. **Lossless**: every emitted token is a fresh conditional draw
from the target, so the stream is exactly a target-only sample. Its acceptance
probability is `sum_x p(x) q(x)`.

### Greedy argmax (`temperature == 0`)

Sampler-match where the sampler happens to be `argmax`. Lossless by the same
argument; it is exactly greedy target decoding.

The Muse Glimmer assistant drafter (#1343) runs under sampler-match on the DFlash
round loop, at B = 1 and in windows of concurrent requests (#4306), as the
DFlash2 drafters do (#3436). It proposes the argmax of each masked slot whatever
the request's sampler is, so its draft is a function of the context alone. Each
verify row is then sampled with the request's sampler, from the logits, history
and position plain decode would have there, and the draft is accepted while it
equals that draw. Temperature, truncation filters, penalties, `logit_bias` and
`seed` therefore hold on every token, and loading the drafter changes speed only.
Its acceptance probability is `p(d)` for the drafted token `d`. A greedy request
whose only edit is a token bias takes the block argmax instead, which is the same
token: every Glimmer request carries a bias that suppresses its placeholder ids.
Mirostat and adaptive-p carry state from token to token and decline to classic
decode.

At `temperature == 0` the Muse Glimmer assistant's stream is exactly greedy
target decoding, subject to the block-versus-chain exactness probe below,
including past the 2048-token sliding window of the target's rotating caches.

Its verify width is adaptive, so the probe runs more than once: the round loop
starts at the drafter's declared depth of four rows and each round picks among
that width, the requested ceiling and a classic decode step (no draft) by
measured tokens per millisecond (issue #4260), and the gate clears both widths
before the burst engages. A window of concurrent requests picks the same way
among the widths from 4 down to 2 that passed the gate at its current number of
rows, and among the B = 1 widths once one row is left. Probing the ceiling alone would admit the other widths unmeasured, which
is not a formality: the forward width selects which quantized-matmul kernel MLX
dispatches, and `docs/benchmarks.md` records the same comparison reading
20.6 percent disagreement at width 8 and 0.0 percent at width 32.

### Argmax-against-argmax (MTP, DFlash and DSpark)

Accept iff the drafted token equals `argmax(target_logits)`, regardless of
temperature; emit the argmax on mismatch. **Not lossless** at `temperature > 0`:
the served stream is the target's greedy stream, not a sample from `p`. Its
acceptance probability is `q(argmax p)`.

A path on this rule also ignores penalties and DRY after the first token, at any
temperature.

The MTP verify loop excepts its seeded, unfiltered requests (#4167, #4154): a
request that carries a `seed` and samples with no truncation filter draws the
target token at every verify position with the keyed Gumbel noise plain decode
uses at that absolute position (`mlxcel_core::sampling_keyed`), so given the
same logits the emitted stream is plain keyed decode's, for any verify width. A
verify forward's logits can differ from single-token decode's, and a penalty
still reaches only the first token, so on a real model the two can part.
**An unseeded request, or a seeded request with a filter, still takes the
per-position argmax at every verify position**: the prefill bonus is sampled as
usual and the continuation after that token is the target's greedy stream,
whatever the temperature.
[Seeded sampling](CONTINUOUS_BATCHING.md#seeded-sampling-does-not-depend-on-the-batch)
carries the full scope of the keyed draw.

On the MTP paths a `seed` with a truncation filter (`top_k`, `top_p`, `min_p`; the
server's defaults count) fixes the first token, the only one such a request
samples, so its text repeats, on the server and in `mlxcel generate --draft-model`
(#4377). Given the same prefill logits the first token is classic decode's (the
exactness gate can move a server with a drafter to another quantized kernel, see
`MLXCEL_QMV_WIDE`); the rest are the target's argmax.

The LFM2 DSpark drafter runs on the DFlash round loop and therefore this rule,
with one difference in dispatch: it is greedy-only. The drafter's Markov head
proposes a chain trained against greedy targets, and the server declines any
request whose sampler is not argmax (`temperature > 0` with `top_k != 1`) to
classic decode with one warning, rather than serving the biased greedy stream
under a sampling request. At `temperature == 0` it is exactly greedy target
decoding, subject to the block-versus-chain exactness probe below.

## The acceptance ceiling

For a `q`-distributed proposal and a `p`-distributed emission, the largest
probability the two can coincide is `sum_x min(p(x), q(x))`, the
maximal-coupling bound, equivalently `1 - TV(p, q)`. **Every**
distribution-preserving rule is capped there:

| Rule | Lossless | Acceptance probability |
|------|----------|------------------------|
| Sampler-match | yes | `sum_x p(x) q(x)` |
| Argmax-against-argmax | **no** | `q(argmax p)` (not bounded by the ceiling) |

`q(argmax p)` is under no such constraint: with `p(a) = 0.3` and `q(a) = 0.95`
the argmax rule accepts at 0.95 where the ceiling for any correct rule is about
0.30. So no distribution-preserving rule can strictly improve mean accepted
length against argmax acceptance in general.

Modified rejection sampling (Leviathan et al. 2023, Chen et al. 2023) attains
the ceiling. An opt-in implementation shipped on the classic draft-model loop
and was removed with it in v0.8.0 (#2754); the full-model drafter that
replaced that loop (#2757) runs the sampler-match rule of the engine's
token-only loop, which is lossless, and does not restore the
acceptance-optimal rule: see the next section.

## Which rule each path runs today

| Path | `temperature == 0` | `temperature > 0` |
|------|--------------------|-------------------|
| `PromptLookupDrafter` on the engine's token-only loop (`mlxcel generate --prompt-lookup`) | greedy argmax (lossless) | **sampler-match** (lossless, and acceptance-optimal here) |
| `PromptLookupDrafter` in the server scheduler (`--draft-kind prompt-lookup`, the same `Engine::verify_round`) | greedy argmax (lossless) | **sampler-match** (lossless, and acceptance-optimal here) |
| `FullModelDrafter` on the engine's token-only loop (`mlxcel generate --draft-model <ordinary model>`, `mlxcel-server --draft-model <ordinary model>`, #2757) | greedy argmax, no probe gate, not byte-identical to plain decode (the same class and the same streams as prompt lookup: see [Offline routing](#offline-routing); the MLA families, and 4-bit dense decoders on CUDA, have an opt-in exact block, see [Token-only verify blocks, per family](#token-only-verify-blocks-per-family)) | **sampler-match** (lossless): the drafter proposes its own argmax, the target's draw decides |
| MTP round loop (Gemma 4 and the other MTP targets) | argmax (lossless here) | argmax-against-argmax (**biased**); a seeded, unfiltered request draws keyed at every position (#4167) |
| DFlash round loop (Qwen 3.5 DFlash drafter) | argmax (lossless here) | argmax-against-argmax (**biased**) |
| DFlash round loop (LFM2 DSpark drafter) | argmax (lossless here, probe-gated) | declines to classic decode |
| DFlash round loop (Speculators or OpenBMB DSpark drafter on a dense Qwen3 or Llama target, #3261) | argmax (lossless here, probe-gated) | refused offline, declines to classic decode in the server |
| DFlash round loop (Inkling 2 bundled DSpark drafter, #3374) | argmax (lossless here, probe-gated) | refused offline, declines to classic decode in the server |
| DFlash round loop (Muse Glimmer assistant drafter, #4306) | argmax (lossless here, probe-gated); sampled verify rows when the request sets penalties | **sampler-match** (lossless, probe-gated): the drafter proposes its own argmax, the target's draw decides |

"Classic decode" on this page means plain non-speculative decoding. Outside the
seeded, unfiltered keyed scope above, the verify paths marked biased select the
target token with `argmax_per_position` / `argmax_logits_to_array` regardless of
the sampler, and their drafters return token ids without the distribution they
were drawn from (`Drafter::draft_block` returns `Vec<i32>`). Making those
requests lossless requires widening both the drafter interface and
`MtpTarget::verify_forward`'s output.

Prompt lookup proposes deterministically, so its `q` is one-hot on the drafted
token `d`. The two acceptance probabilities then coincide at `p(d)`
(`sum_x p(x) q(x) = sum_x min(p(x), q(x)) = p(d)`), and on a rejection both
rules emit a draw from `p` conditioned on not being `d`. Sampler-match is
therefore already the acceptance-optimal rule for that path.

The CUDA server's prompt-lookup governor additionally pauses low-yield rows
when the EMA of accepted proposals plus one falls below four tokens after at
least two drafted rounds and the latest round is also below the floor. A
latest round meeting the floor can repay startup EMA debt without pausing.
An isolated zero-accept round after an accepted-token EMA at least equal to
the floor receives one round of grace; partial low-yield acceptance does not.
Grace never extends beyond the first consecutive low-yield round; pausing
still requires the emitted-token EMA to be below the floor. This measured
field-boundary heuristic leaves the acceptance rule itself unchanged.
This is a proposal-cost decision, not a change to
the sampler-match acceptance rule. Paused rows still observe emitted tokens
and run shadow lookups; seven matching shadow tokens restore verification.
Plain asks, retracted proposals, and gated-out rows add no verify evidence.
The CLI has no break-even floor and retains its two-token shadow confirmation.
`adaptive = false` ignores the floor, and the graded policy is unchanged.

## Offline routing

`mlxcel generate --draft-model <dir>` runs one of three round loops: MTP (explicit
`--draft-kind mtp`, or an MTP `model_type`), DFlash (a DFlash drafter directory,
explicit or auto-detected, on a target with an offline DFlash arm, today Laguna),
or the full-model drafter (#2757): an ordinary smaller checkpoint, auto-detected
when the directory carries no DFlash-family marker and no MTP `model_type`, or
selected with `--draft-kind full-model`. The full-model drafter is the engine's
token-only loop, the one `--prompt-lookup` runs, with the draft model's own KV
caches rolled back next to the target's; `--draft-block-size` is at most 64 for it (the prompt-lookup limit), and it needs a drafter that shares the
target's tokenizer, and a draft vocabulary larger than the target's is refused
before the load. Anything else fails before any drafter load, with an error
naming `--draft-kind mtp`, `--draft-kind dflash`, `--draft-kind full-model` and
`--prompt-lookup`. A target or a drafter whose state a cache trim cannot roll
back (recurrent, hybrid and model-owned families) is refused by the one rule
`Engine::verify_rounds_unsupported` applies to prompt lookup (#2495), on
`mlxcel-server` too. The CLI prints the drafter's acceptance and draft-forward
counts on stderr after the run. A drafter with a LongRoPE table switch
(Phi-3.5, PhiMoE) rotates its whole context with one table and feeds the context
again once when it grows past the threshold (#4381).

A native MTP base checkpoint can be its own drafter: `--draft-model` may name
the same `qwen3_5` / `qwen3_5_text` directory as `-m`. The resolver detects the
bundled head from `mtp_num_hidden_layers` (root or `text_config`, per the
checkpoint layout) or from `num_nextn_predict_layers`, or from the `mtp.*`
tensors themselves, and the loader reads only those tensors through the
checkpoint index, so the target's shards are not loaded a second time (#2400).
A base checkpoint that declares a bundled head but has no built-in drafter
runtime (`deepseek_v3`, `glm4_moe_lite`, the MoE `qwen3_5_moe` and
`qwen3_5_moe_text` aliases) is refused by name rather than falling into the
Gemma 4 assistant loader; `glm4_moe_lite` points at `mlxcel split-mtp`.

Greedy exactness is the token-only loop's, which does not reach the bar the MTP
and DFlash paths reach through their block-versus-chain probe: at temperature 0
the stream is the target's own argmax at every position, but it is not guaranteed
byte-identical to plain decode, and nothing gates on the difference, except on Qwen4-Exp (below). On CUDA,
`MLXCEL_SDPA_DETERMINISTIC=1` makes the block byte-identical on the 4-bit dense
decoders surveyed in #4324 (see the table below). On the
M1 Ultra record for #2757, 32 of 36 real-pair runs matched plain decode. The other
four come from the target alone: `--prompt-lookup`, which has no draft model and
no draft caches, emits the same divergent streams on the same prompts, and a
teacher-forced replay of the target over its own plain stream reproduces the flip
once its KV history is built by multi-token forwards. The pull request for #2757 holds that evidence.
A drafter's proposals cannot move the stream on their own, because the
target decides every position from its own caches; a misaligned draft cache costs
acceptance only. The sampled stream passes the chi-square and Markov guards.

Qwen4-Exp (`qwen4_exp`, `qwen4_moe`) is the one gated family: it rewinds its own state, so both token-only drafters (prompt lookup and the full-model drafter, #2880 and #4426) first ask the block-versus-chain probe that MTP asks, at the widest block a round can verify, one row more than the proposal size (`--prompt-lookup-max-draft`, or `--draft-block-size`). When it declines, `mlxcel generate` stops with an error before loading a drafter, and the server logs a warning, turns the dispatch off, loads no drafter and serves classic decode. `MLXCEL_MTP_ALLOW_INEXACT=1` overrides the decline.

### Token-only verify blocks, per family

Issue #3418 traced where a token-only verify block parts from single-token decode and decided each family by cost. Nothing gates on the result for these families: prompt lookup and the full-model drafter run on every one they ran on before. Numbers and commands are in [speculative-exactness-followup-m3ultra-2026-11-25.md](benchmark_results/speculative-exactness-followup-m3ultra-2026-11-25.md).

| Family | First difference | Decision |
|--------|------------------|----------|
| DeepSeek V3 (`DeepSeekV3Model`: deepseek_v3, kimi_k2, joyai_llm_flash, kimi_vl, kimi_k25, youtu) | Layer 0: a single query takes the fused absorbed MLA kernel, a block takes rope-folded SDPA chosen by the `use_absorbed_mla` cost model; on bf16 also gemv against gemm and `gather_mm` | `MLXCEL_MLA_ROW_INVARIANT=1` makes the block byte-identical (per-row MLA, row-invariant dense products, per-position float experts). Off by default: it costs prompt lookup 24% (8-bit) to 43% (bf16) of its throughput on a copy-heavy reply. A quantized checkpoint also needs `MLXCEL_QMV_WIDE=0` |
| Xing4.0 | The same layers, and the hyper connection's dense mixer and batched `hc_expand` | The same switch; equal on the 8-bit and optiq checkpoints with `MLXCEL_QMV_WIDE=0` |
| GLM-4.7-Flash, engine path | The block attention, where the MTP path already ran row-wise | The same switch routes the block to the MTP gate's row-wise verify forward; equal with `MLXCEL_QMV_WIDE=0` |
| DeepSeek V3.2 | The same split in its DSA attention, plus the indexer's top-k scored from a block-wide product | The same switch (#3421): every block row runs the decode step's single query over its prefix of the stored window with its own top-k selection, and the indexer, dense and gate products are row-invariant. Covered by a tiny-model test only; the 352 GB checkpoint is not loaded |
| DeepSeek V2 (`deepseek-v2-lite-chat-4bit-mlx`) | Layer 0 output on both kernels: the latent cache's absorbed attention takes the fused single-query kernel for one query and SDPA for a block (or per-head SDPA on the decompressed layout) | The same switch (#3421): the block appends and attends one row at a time on either layout. Equal on the narrow kernel in all 9 cells |
| Kimi Linear, Kimi K3, LongCat (both variants) | Not reached: the token-only round refuses these models (model-owned recurrent or n-gram state that a cache trim cannot roll back), so no verify block forms | Out of scope (#3421). Kimi Linear's KDA layers never see a token-only block, so their block-versus-chain behavior is not measured |
| Arcee, K2 Horizon (Llama-class, bf16) | Layer 0 output (layer 1 in one Arcee cell): gemv against gemm in the shared dense projections, the compiled MLP and the block SDPA | The same switch (#3421): `Llama3Model` and `ArceeModel` enter the scope, the projections take the row-invariant kernel, the fused rope and MLP launchers give way to the composed graph inside it, and a verify block attends one row at a time. Equal on the wide kernel in all 9 cells |
| OLMoE (4-bit) | Layer 0 output, on both quantized kernels: the fused single-token MoE kernel against the block's `gather_qmm`, and the block SDPA | The same switch (#3421): a verify block routes and runs the experts one position at a time and attends one row at a time. Equal with `MLXCEL_QMV_WIDE=0` in all 9 cells |
| 4-bit dense ERNIE 4.5, Qwen3, Qwen3-VL, Llama 3.2, SmolLM3, Phi-3.5, Gemma 2, MiniCPM3, Ministral 3, **on CUDA** | From 4 rows layer 0 attention: `sdpa_vector` takes fewer than 4 query rows. From 8 rows the layer 0 projections: `qmv` gives way to `qmm_sm80`. Gemma 2 and MiniCPM3 build their own causal mask and differ from 2 rows | `MLXCEL_SDPA_DETERMINISTIC=1` makes the block byte-identical (#4324): `Engine::verify` splits quantized projections into chunks of at most 7 rows and causal attention inside the window into single rows, in the shared layers. Equal at widths 2, 3, 4, 7, 8, 9 and 16. Off by default, where near-tie tokens can flip. Unquantized products and MoE layers are not covered. A Phi-3.5 block that crosses its LongRoPE threshold (position 4096) is equal too, at widths 8 and 16 (#4371) |

The CUDA row comes from [verify-block-rows-gb10-2026-12-24.md](benchmark_results/verify-block-rows-gb10-2026-12-24.md). With the switch on, `ernie-4.5-0.3b-4bit` drafting for itself gives the plain greedy text on both prompts of #4324.

With `MLXCEL_MLA_ROW_INVARIANT=1` and the narrow kernel, `--prompt-lookup` text equalled plain decode on six of six checkpoint and prompt pairs on an M3 Ultra (gigachat3 8-bit, Kimi-VL, moonlight; a copy prompt and a 2.5K-token prompt each); with it off, two of the six diverged. On the bf16 checkpoint both settings matched plain decode on both prompts.

On the #3421 families (issue #3425) exact lookup stays faster than plain decode on a copy-heavy reply (OLMoE 1.15x, DeepSeek V2 1.46x, K2 Horizon 1.09x, Arcee 3.23x), though the switch takes 34% of OLMoE's lookup throughput there. On prose, where acceptance is under 0.1, prompt lookup is slower than plain decode on **DeepSeek V2** (`deepseek-v2-lite-chat-4bit-mlx`, 146.3 against 173.2 tok/s with the switch on) and **OLMoE** (`olmoe-1b-7b-0125-4bit`, 353.8 against 414.4), with the switch on or off; on Arcee and K2 Horizon it is within 3% of plain decode. Section 4 of the follow-up page has the table.

The Gemma 4 26B A4B MoE checkpoint is a different case, because its MTP path is gated: its verify block now runs the routed experts per position and its attention row-wise, so the startup probe passes on the narrow kernel and the drafter engages as it does on the 12B and 31B checkpoints (`MLXCEL_GEMMA4_MOE_VERIFY_PER_POSITION`).

First-generation Inkling (`inkling`, `inkling_mm_model`, issue #3422) now takes token-only verify rounds (`--prompt-lookup`, the server's `--draft-kind prompt-lookup` and the full-model drafter). Its state is model-owned, so a round is admitted on `supports_speculative_verify_rewind`, which follows `MLXCEL_INKLING_ROW_INVARIANT` (on by default): a verify block of 2 to 16 rows runs in the MTP verify scope, is byte-identical to the single-token chain, and records each convolution's input window, and `rewind_decode_appends` drops the rejected tail (the whole block on a failed round or a width warm-up) by trimming the KV tail and taking each convolution state from that window. A block wider than 16 rows also records its windows and rewinds, but its rows are not byte-identical to the chain. With the variable off the gate refuses the family as before. Measurements are in [inkling-prompt-lookup-m3ultra-2026-11-25.md](benchmark_results/inkling-prompt-lookup-m3ultra-2026-11-25.md).

A DFlash or DSpark drafter on a target without an offline arm gets the same
refusal plus a pointer to `mlxcel-server`, which drives the DFlash round loop for
more targets (#1168). These checkpoints ship no `embed_tokens` and no `lm_head`,
because they borrow both from the target when they bind. The LFM2 DSpark drafters
(#1339) and the Muse Glimmer assistant (#1343) have the same shape. Laguna and
Inkling 2 have offline arms; Inkling 2's drafter is the `mtp.safetensors` shipped
in the target checkpoint, so `--draft-model` names the target directory itself
and the pairing is detected from its `mtp_config` (#3374). Dense Qwen3 and Llama
targets have an offline arm too, for the Red Hat Speculators and OpenBMB DSpark
drafters (#3261); the Speculators checkpoint ships its own `embed_tokens` and
`lm_head`, the OpenBMB one borrows both.

The discriminator is structural (a `dflash_config` block and/or
`architectures: ["DFlashDraftModel"]`, `["Lfm2DSparkDraftModel"]` or
`["Qwen3DSparkModel"]` in the drafter's `config.json`, a root
`speculators_model_type: "dspark"`, or the Muse assistant's own
`model_type: muse_glimmer_assistant` / `["MuseGlimmerAssistantModel"]`), not
the resolved `DrafterKind`. An ordinary full model auto-resolves to `dflash` too, so the resolved kind cannot tell
the two apart. The same structural check runs inside `get_model_type`, so
`mlxcel generate -m <dflash-dir>` is rejected as "not a standalone model" too.

## Muse Glimmer: choosing the verify kernel (`MLXCEL_GLIMMER_ROW_INVARIANT`)

On Metal a Glimmer target can verify a drafter's block in two ways, and the switch picks one. Both are exact greedy decodes; they differ in which quantized matmul kernel computes the logits, and two kernels that sum in a different order can pick a different token where two candidates are almost tied.

| Value | Speculative forwards (verify, a burst's one-row steps, the gate's probes) | Classic decode | Greedy text with a drafter equals | Use it when |
|---|---|---|---|---|
| unset (default) | row-invariant product (`qmv_mma` tiles, up to 16 rows a weight read) | MLX's one-row `qmv` | classic decode of an `always` target | you serve with a drafter and want the fastest drafter |
| `always` | row-invariant product | row-invariant product too | classic decode of this same server | drafter and drafter-less servers of one model must print the same text (A/B tests, golden outputs) |
| `0` (`false`, `no`, `off`) | MLX `qmv` per verify row, `qmv_wide` off | MLX's one-row `qmv` | classic decode of a drafter-less server | you need speculative text equal to an unchanged drafter-less server, or for A/B measurement of #4185 |

Cost and speed, measured on an M3 Ultra with Glimmer 1.0 (`muse-glimmer-30b-4bit`, `docs/benchmark_results/muse-glimmer-row-invariant-verify-m3ultra-2026-12-22.md`):

- Default: one verify step of 4 rows costs 35.6 ms and 8 rows 42.5 ms, against 27.9 ms for a classic step. Since issue #4260 the server decodes equal-length prompts at 46.8, 72.9 and 107.9 tok/s at B = 1, 2 and 4 against 36.0, 42.2 and 46.5 classic, and chat prompts of different lengths at 50.2, 76.7 and 97.1 against 36.1, 42.3 and 47.3 (`docs/benchmark_results/muse-glimmer-drafter-backoff-m3ultra-2026-12-23.md`). A drafter-less server's text can differ from the drafter's after a few hundred characters.
- `always`: classic decode loses 12 to 14% at B = 1 and 24% at B = 4. With the drafter, greedy equal-length prompts run about as fast as under the default (46.8 and 108.2 tok/s at B = 1 and 4), and sampled B = 1 dropped from 36.6 to 33.2 (record of 2026-12-23, measured before #4306 changed what a sampled request prints).
- `0`: every extra verify row costs about 7 ms, so drafting rarely pays. The burst falls back to classic steps, which here cost the same as default classic decode: 35.9 tok/s at B = 1 and 79.6 at B = 4 on the equal-length prompts.

Classic steps inside a burst (issue #4260). A burst whose drafter does not pay runs classic steps instead of drafted rounds. When that switch happens depends on measured times, so it must not change what the stream prints:

- Greedy requests, and requests with a `seed`, run those steps on the same kernel as the verify rows. Their text is the one in the table above, wherever the burst switches. With the default value such a step costs 33.2 ms against 28.0 ms for a decode step without a drafter, so a greedy burst that stops drafting runs at the speed of an `always` server's classic decode, not of a drafter-less one (0.86x default classic when nearly every round is a classic step; no prompt in the record above came to that).
- Requests with `temperature > 0` and no `seed` have no text to reproduce (every token is a fresh draw from the target, see [sampler-match](#sampler-match-the-default-at-temperature--0)), so a B = 1 burst takes MLX's one-row `qmv` there, at the cost of plain classic decode. `always` keeps them on the row-invariant product.
- A seeded request at B = 1 takes the draws classic decode takes, so its text is the one in the table above, with or without a truncation filter. This holds for the server's burst (#4306) and for `mlxcel generate --draft-model` with a DFlash2 drafter (#4356), on Raon-1 mini as well as on Glimmer, and at any `--draft-block-size`. Before #4356 the offline command did not start the generator from the seed, so a filtered request printed a different text on each run; the filter can come from the checkpoint's `generation_config.json` without a flag.
- Requests that share a window (up to `--parallel` rows, prompt lengths and `max_tokens` may differ) print the text of their own B = 1 burst. The exception is a seeded request with a truncation filter (`top_k`, `top_p`, `min_p`; the server's defaults count): classic batches share one key sequence for such rows, so there is no text to match. In a window each of its draws after the first is keyed by the seed and the token's position, so the text does not depend on the other rows or on when the window drafts, but it is not the B = 1 text. The rows share one weight product per step, which is exact at every row count and width the startup gate passed; the loop uses no other. In the Qwen 3.5 window of equal-length prompts such a request also takes the first token of its own B = 1 burst (#4356), and its later tokens are the target's argmax whatever the seed is.

Notes:

- Only Glimmer 1.0's affine weights take the row-invariant product. Glimmer 1.5's group-256 FP32-scale weights always run the `0` route, so on 1.5 the switch changes nothing.
- Without a drafter, the default and `0` are the same; only `always` changes anything.
- A burst prefills its prompt in the pieces the same server's classic decode uses for a cold request (issue #4308): `--prefill-chunk-size` pieces, and with the prompt cache on also the split at a chat prompt's history boundary. So compare servers with the same chunk size and the same prompt-cache setting. To compare texts over repeated prompts, start both with `--no-cache-prompt`: a request that continues from a cached prefix starts its prefill at another row and can print different text, while the drafter burst always prefills cold. Send the drafter-less server its requests one at a time as well: with long prompts in flight together its own greedy text can differ from what it prints for the same request alone, under `always` too. The drafter server printed the same text either way (2026-12-23, 14 prompts of 1556 to 9001 tokens).
- The value is read once per process. A variable you set wins over a tuning profile.
- `MLXCEL_MTP_ALLOW_INEXACT=1` skips the exactness gate instead; it is faster still but gives up the guarantee that speculative text equals any classic decode.

To let the autotuner choose, tune with the drafter attached and numerics-changing knobs included; the knob is searched only on Apple silicon with a `muse_glimmer` checkpoint:

```bash
mlxcel tune --serving -m models/muse-glimmer-30b-4bit --include-numeric \
  --knob MLXCEL_GLIMMER_ROW_INVARIANT \
  --serve-arg=--model-draft --serve-arg=models/Muse-Glimmer-30B-assistant --parallel 4
```

Each candidate server measures the exactness gates at startup (about 75 seconds at `--parallel 4`), so this search takes three server starts plus the rerun of the winner. The tuner's load is greedy random-word text; if your traffic is sampled or has long repeated spans, check the result against it. A profile written this way applies the value to later starts of that model on that device (see [`tuning-profiles.md`](tuning-profiles.md)).

## Muse Glimmer and Inkling 2 on CUDA: the decode step's kernels

CUDA has no row-invariant kernel, so a verify block there has to reproduce the kernels a one-token decode step runs (issue #4419). Before, the block-versus-chain probe declined every Glimmer and Inkling 2 drafter on GB10. Measured with the per-op diagnostics (`models::muse_glimmer::exactness_diag_tests`, `models::inkling2::exactness_diag_tests`), the first op where a block left its decode steps, and what the block runs now:

| Target | First differing op | Decode step | Verify block before | Verify block now |
|---|---|---|---|---|
| Glimmer 4-bit, 8 rows and wider | layer 0 `q_proj` (2622 of 8192 bytes) | one-row `qmv` | groups of 8 rows, which CUDA's `QuantizedMatmul` sends to `qmm_sm80` | groups of at most 7 rows, which stay on the multirow `qmv` |
| Glimmer bf16, from 2 rows | layer 0 `q_proj` (6 of 8192 bytes at 4 rows) | `gemv` | the tensor-core skinny GEMM (2 to 8 rows) or cuBLAS | `gemv_rows`, one weight read for 2 to 16 rows |
| Glimmer, any width, past 256 cached positions | layer 0 attention (881 of 8192 bytes at 300 positions) | cuDNN when the keys are a leading slice of a 256-step cache buffer, `sdpa_vector` otherwise | `sdpa_vector` on the armed sliding caches | unchanged; see below |
| Inkling 2, from 2 rows | attention (1 of 6144 bytes at a sliding layer, 72 at a global one) | one masked query, `sdpa_vector` | a masked block of queries, cuDNN or MLX's ops fallback | one query at a time over the keys its decode step holds |
| Inkling 2, 8 rows | a global layer's three-query residual mix, then a one-query mix once five states are stacked (607 of 9216 bytes) | cuBLAS over one position | cuBLAS over the block | one position at a time |

An Inkling 2 block also stops multiplying one row at a time: dense products take `gemv_rows` and quantized ones groups of at most 7 rows, so an 8-row block reads each weight once or twice instead of eight times. Glimmer's widths (4 and 16 with the assistant, 8 with a DFlash2 drafter) and Inkling 2's 8, 4 and 2 pass the probe on GB10. On CUDA an Inkling 2 burst hands the round loop those three widths and a Glimmer burst with a DFlash2 drafter 4 as well as its 8, so the width policy can step down or fall back to classic steps; an 8-row block costs two weight reads per quantized product there, and DFlash2 on the 4-bit target decoded a code prompt at 13.1 to 13.5 tok/s with 8 rows alone and at 14.9 to 17.1 with both widths, against 11.5 to 12.6 classic.

**Past 256 cached positions.** MLX's CUDA backend picks the one-row decode attention by how the keys are laid out, and its cuDNN engine does not round the same way on every call (`MLXCEL_SDPA_DETERMINISTIC` in [`environment-variables.md`](environment-variables.md)). A Glimmer burst keeps its sliding caches in another layout than classic decode does, so past that length a verify row and the decode step it stands for can take different kernels, and two classic servers do not have to agree with each other either. The gate therefore compares its short draws only on CUDA, and says so in the log. With `MLXCEL_SDPA_DETERMINISTIC=1` every one-row attention is `sdpa_vector`, the gate also runs its past-window draw, and it passes there at widths 4, 8 and 16 (4-bit target). Measured with `--no-cache-prompt`: by default 7 of 12 replies of 256 tokens equal a drafter-less server's on the 4-bit target and 7 of 12 on OptiQ 4-bit, and every reply that stays under 256 positions does; with the switch on both servers 12 of 12 do on the 4-bit target. Set it on the drafter server and on the server you compare it with when greedy text must match past that length. Inkling 2 attends through a mask at every step, which never takes cuDNN, so it needs no switch.

Glimmer then drafts 20 to 46% faster than classic decode on code and 7 to 29% on prose on the 4-bit target, 31 to 62% on OptiQ 4-bit and 2 to 3.4 times as fast on bf16. Inkling 2 Mini is byte-identical to classic decode but not faster on GB10 (-12 to +14% with a null arm of up to 13%): a drafted round costs two to three classic steps. Four concurrent requests to the 4-bit target with the assistant run as one 4-row window at about twice classic decode's combined rate (29 to 31 tok/s against 13 to 15), byte-identical under the same rule. The tables are in `docs/benchmark_results/muse-inkling2-dflash-verify-gb10-2026-12-25.md`. Nothing here runs on Metal: the new routes are taken only on a CUDA default device.

## Reading a run

Setting `RUST_LOG` installs a subscriber for the offline CLI commands (writing to
stderr, so piped stdout stays clean), which surfaces the drafter auto-detection
line. Default output is unchanged when `RUST_LOG` is unset. `mlxcel serve` is
unaffected: it installs its own subscriber. `mlxcel generate --prompt-lookup`
prints its drafter statistics on stderr after the run.

### Per-request acceptance on the response itself

`mlxcel-server` reports what speculation did for **one request** on that
request's own response, so a client can answer "did the drafter help me" without
access to the server's logs (#1314). The block appears only when a drafter
executed at least one verify round; a classic-decode deployment, and a
speculative request that finished inside prefill, answer the body they always
did.

On the native `/completion` and `/completions` routes the counters ride the
existing `timings` object:

```json
"timings": {"cache_n": 0, "prompt_n": 12, "predicted_n": 64, "...": "...",
            "draft_n": 72, "draft_n_accepted": 55, "draft_rounds": 9,
            "draft_kind": "dflash"}
```

`draft_n` and `draft_n_accepted` are llama-server's own optional pair, spelled
as upstream spells them and appended the way upstream appends them, so a client
that already reads llama-server timings reads mlxcel's unchanged.
`draft_rounds` and `draft_kind` are mlxcel additions: upstream has neither a
round count nor a drafter-kind concept, and without the round count the mean
accepted length per round is not recoverable from the pair.

`/v1/chat/completions` carries the whole block as a top-level `timings` object,
on the non-streaming response and on the streaming chunk that carries
`finish_reason`. b10621 puts a `timings` object on its own OpenAI chat
responses, built from the same struct its native route uses, so mlxcel's is that
same object rather than the `draft_*` half alone: a client that probes for the
key and then reads `predicted_per_second` off it finds the key it expects. The
one difference that remains is presence, upstream emits the block on every chat
completion while mlxcel emits it only for a drafted request, and it is recorded
against both chat routes in `compat/llama-server/b10621/routes.json`.

Only the `finish_reason` chunk carries it: the counters are the run's totals,
and a mid-stream frame reporting a running `draft_n` would be reporting a total
that is not one yet. For the same reason the native route's per-token
`timings_per_token` frames carry the nine base keys and none of the four.

The base keys mean the same thing on a drafted request as on a classic one
(#1592). `prompt_ms` covers queue wait plus the target prefill, and
`predicted_ms` covers every verify round from the moment the prefill finished,
so `predicted_per_second` is the drafted decode rate and is comparable to the
classic figure for the same prompt. A burst streams its first token when the
prefill ends and the others round by round (#4403), so the first-token instant
is the moment the client gets it. Before #1592 the burst replayed the finished
tokens at its end and took the stamp there, so `prompt_ms` absorbed the whole
burst and `predicted_ms` reported the sub-millisecond replay (95000 tokens per
second on a 96-token request). The
first drafted request after startup also pays the drafter's disk load, which
is a once-per-process cost and is excluded from every `timings` field; it
stays on the `Drafter loaded` log line. See the `timings` note in
[`docs/llama-server-compat.md`](llama-server-compat.md#completions-and-embeddings-are-native-routes-not-openai-aliases-1441).

The mean accepted length per round is `(draft_n_accepted + draft_rounds) /
draft_rounds`: every round emits its accepted drafts plus one bonus token. It
is left to the client rather than reported, so a client that wants a different
aggregate is not stuck with this one. `draft_kind` carries a `--draft-kind`
name: `dflash`, `mtp` or `prompt-lookup`.

The block covers the three paths that own a request's whole round loop: the
DFlash B=1 burst, the MTP B=1 burst, and the tick-cooperative MTP slice (whose
counters are the session totals across every slice, not one slice's), plus
prompt lookup's per-tick verify rounds, whose counters are the drafter's
totals for the request (a proposal retracted because no forward followed it is
not counted). The
default-off B>1 batched burst reports nothing, because its round loops return
per-row tokens without per-row acceptance counters.

The disaggregated router front reports nothing either. It assembles its stream
from the prefill/decode handoff protocol rather than from a finished
`GenerationResult`, and that protocol carries a generated-token count and no
acceptance counters, so surfacing the block there is a handoff-protocol change
and not a response-shaping one.

## Regression guards

In `src/lib/mlxcel-core/src/engine/speculative_distribution_tests.rs`, all on the
engine's token-only verify loop:

* `speculative_stream_matches_the_target_distribution` (and `_at_block_size_one`):
  chi-square goodness of fit of the emitted stream against the target's exact
  categorical, over 12000 tokens (`MLXCEL_SPEC_DIST_SAMPLES` overrides), dof 5,
  rejected above 25.7448 (alpha = 1e-4).
  The target is context-free, so these two guard the sampler path into the
  stream and cannot see a wrong accept/reject decision.
* `markov_stream_keeps_the_target_conditional`: the same statistic over
  `(previous, next)` on a target whose distribution depends on the previous token,
  dof 30. This is the stochastic guard on the accept/reject decision.
* `chi_square_rejects_known_wrong_acceptance_rules`: power calibration on host draws. The same
  statistic must reject emitting the proposal untested and an
  argmax-against-argmax rule.
* `filtered_target_support_is_never_violated`: zero tolerance. One emitted token
  outside a `top_k = 2` target's support fails.
* `temperature_zero_stream_is_byte_identical_to_greedy_target_only`: zero
  tolerance on greedy output.
* `acceptance_accounting_is_exact_in_both_deterministic_regimes`: the
  `SpeculativeRounds` counters in the all-reject and all-accept regimes.

The DFlash round loop has its own joint-distribution tests over a target whose
exact stream probabilities are known: `drafter/dflash/sampled_verify_tests.rs`
(B = 1), `round_loop_rows_sampled_tests.rs` (every row of a window with
different prompt lengths) and `muse/sampled_tests.rs` (both, with the Muse
Glimmer assistant module drafting).

`engine/verify_round_rollback_tests.rs` (`kv_cache_length_is_exact_in_both_acceptance_regimes`,
`kv_cache_stays_consistent_across_mixed_accept_reject_rounds`) pins that after
every round the state holds the prompt plus every emitted token except the
pending one, on every layer. `src/lib/mlxcel-core/src/cache/kv_trim_tests.rs` pins `KVCache::trim`, and
`src/commands/generate_tests.rs` pins the offline routing matrix.
