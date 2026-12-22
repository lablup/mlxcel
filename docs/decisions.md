# Typed decisions API and CLI

A decision model answers named questions about a state with calibrated probabilities instead of generated text: route a ticket to `billing`, rate a screenshot from `low` to `high`, say whether a transcript asks for a refund. mlxcel serves them through `POST /v1/decisions`, the `--decision-model` server flag, and the offline `mlxcel decide` command. The contract is mlx-vlm's shared decision API ([`decision.py`](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/decision.py), [`decide.py`](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/decide.py), [`server/decisions.py`](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/server/decisions.py)), including its validation messages, so a client written against mlx-vlm sees the same responses.

**Current status.** The API surface (request validation, the worker, the route, the server flag, the CLI) is implemented. Eight families are ported, LiquidAI d1-3B (#2367), Decider-2b (#2359), Clef (#2365), Laya (#2363), LiquidAI d1-omni (#2368), LiquidAI d1-2B and d1-Omni-2B on LFM3 (#3218), and NVIDIA Nemotron 3.5 Decision (#4162), see [Supported decision models](#supported-decision-models). A checkpoint no family recognizes is refused with `<path> is not a decision checkpoint`.

## Supported decision models

| Family | Detection | Checkpoints | Types | Media |
|--------|-----------|-------------|-------|-------|
| LiquidAI d1 | `model_type` `lfm2_vl` (or `lfm2-vl`) with `auto_map.AutoModel` ending in `D1Model` | [`LiquidAI/d1-3B`](https://huggingface.co/LiquidAI/d1-3B), [`LiquidAI/d1-3B-MLX-8bit`](https://huggingface.co/LiquidAI/d1-3B-MLX-8bit) (validated), `-MLX-4bit`, `-MLX-fp16` | `choice`, `score` (2 to 10 levels), `bool` (`noul`) | `images` |
| Decider-2b | `model_type` `decider2` | [`nativ-community/decider-2b`](https://huggingface.co/nativ-community/decider-2b) (bf16, validated) | `choice` (2 to 255 options), `score` (2 to 10 levels), `bool` (`noul`) | none |
| Clef, Clef-Flash | `model_type` `clef` | [`nativ-community/clef-flash-MLX-8bit`](https://huggingface.co/nativ-community/clef-flash-MLX-8bit) (validated), [`nativ-community/clef-MLX-8bit`](https://huggingface.co/nativ-community/clef-MLX-8bit) (loads and answers; not parity-tested); the `-MLX-NVFP4` / `-MLX-MXFP4` builds load through the same path but were not run | `choice`, `score`, `bool` (`noul`) | `images`, `videos` |
| Laya | `model_type` `laya` | [`nativ-community/laya`](https://huggingface.co/nativ-community/laya) (f16, validated) | `choice`, `score`, `bool` (`noul`) | none |
| LiquidAI d1-omni | `model_type` `d1_omni` | [`LiquidAI/d1-omni-600M`](https://huggingface.co/LiquidAI/d1-omni-600M) (f32, validated), [`LiquidAI/d1-omni-600M-MLX-8bit`](https://huggingface.co/LiquidAI/d1-omni-600M-MLX-8bit) (same answers on the README text request); `-MLX-fp16` loads through the same path but was not run. Prefer 8-bit over 4-bit, which upstream measures changing a noticeable share of answers | `choice`, `score` (2 to 10 levels), `bool` (`noul`) | `images`, `audio` (one or the other per request) |
| LiquidAI d1-2B (LFM3-VL) | `model_type` `lfm3_vl` (or `lfm3-vl`) with `architectures` or `auto_map.AutoModel` ending in `D1Model` | [`LiquidAI/d1-2B`](https://huggingface.co/LiquidAI/d1-2B) (bf16, validated) | `choice`, `score` (2 to 10 levels), `bool` (`noul`) | `images` |
| LiquidAI d1-Omni-2B (LFM3-Omni) | `model_type` `lfm3_omni` with `architectures` or `auto_map.AutoModel` ending in `D1Model` | [`LiquidAI/d1-Omni-2B`](https://huggingface.co/LiquidAI/d1-Omni-2B) (bf16, validated) | `choice`, `score` (2 to 10 levels), `bool` (`noul`) | `images`, `audio` |
| NVIDIA Nemotron 3.5 Decision | `model_type` `ministral3` with `architectures[0]` or an `auto_map` value ending in `NemotronForDecision` | [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) (bf16, validated), [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) (compared with mlxcel bf16) | `choice` (2 to 256 options), `score` (2 to 256 levels), `bool` (`noul`) | none |

### LiquidAI d1-3B

d1-3B is an LFM2.5-VL-3B finetune that answers by reading next-token log-probabilities at the answer slot, ported from mlx-vlm's [`models/d1`](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/d1). Its `config.json` keeps `model_type: lfm2_vl`, so `mlxcel generate` and `-m` still load it as an ordinary LFM2-VL chat model; only `--decision-model` and `mlxcel decide` route it to the decision scorer, by its `auto_map`. A plain LFM2-VL checkpoint passed to `--decision-model` is refused.

- **Prompt.** The published System One defaults: no system turn, the state (a string as is, any other JSON value indented by two spaces with non-ASCII text kept) followed by `QUESTION:`, then the question, rendered into the LFM2 chat template up to the assistant header. One `<image>` per image precedes the state.
- **Readout.** `bool` reads the best of the single-token `yes` / `Yes` / `YES` against `no` / `No` / `NO`. `score` reads the digit tokens `0` to `n-1`. `choice` gives each option a single-token code (the labels themselves when every label is one letter, else `A`, `B`, ..., else `00`, `01`, ... past 26 options, with a fallback pool when a code is not one unused token) and reads that code and its space-prefixed form. The per-option scores are softmaxed with no temperature and no calibration, and every number is rounded to four places.
- **Answers.** `metadata.confidence` is the argmax probability for `choice` and `score`, and `score` also carries `metadata.legend`. A `bool` answer has no metadata.
- **Model limits (400).** A question without `instructions` (``a question needs `instructions` ``), a score outside 2 to 10 levels, `bool` criteria with keys other than `true` and `false`, a choice that runs out of single-token codes, and a prompt longer than the checkpoint's `text_config.max_position_embeddings` (32768 on d1-3B), counting the state and image tokens once plus every question, the same total `usage.input_tokens` reports.
- **Several questions.** The state and its images are read once as a shared trunk; each question continues it as its own row, in batches of similar length (longest first, no row padded past twice its length, at most 65536 padded tokens per batch, trunk included). A trunk, a single prompt, or a batch of rows wider than 2048 tokens is read in 2048-token chunks. One question is a single pass. `usage.input_tokens` counts the trunk once plus every question's tokens.
- **Images.** Each image is turned upright by its EXIF orientation, converted to RGB and, when its area exceeds 1024 x 1024 pixels, downscaled bicubic to that area before the LFM2-VL processor tiles it with the checkpoint's own resize filter. The parity fixture covers an image under the cap and one over it (`tests/fixtures/d1/reference.json`, cases `cats` and `cats_2x`).
- **Parity.** On `LiquidAI/d1-3B-MLX-8bit` the probabilities match mlx-vlm within 2e-3 on the README text and COCO image examples (`src/decision/d1_tests.rs`). Upstream reports that bf16 inference moves probabilities by up to a few hundredths against the PyTorch reference and 4-bit conversions by more.

```bash
mlxcel decide -m LiquidAI/d1-3B-MLX-8bit --state "I was charged twice, please refund one." \
  --questions '{"refund": {"type": "bool", "instructions": "Is the customer asking for a refund?"}}'
mlxcel decide -m LiquidAI/d1-3B-MLX-8bit --image cats.jpg \
  --questions '{"cats": {"type": "choice", "instructions": "How many cats are there?", "criteria": ["one", "two", "more"]}}'
```

### Decider-2b

Decider-2b (`src/decision/decider2.rs`) is a Qwen3.5-2B finetune that reads label-token logits at an open answer slot; it never generates, and `mlxcel generate` refuses it with a pointer to `mlxcel decide`. Each question is its own prompt: `Context:\n<state>` (a string state as is, any other JSON value serialized like Python's `json.dumps(..., ensure_ascii=False)` after lists of 8 or more items get an `_index` per item), truncated to `decision_config.max_state_tokens` (32768) tokens, then the question, one `(A) option` line per option and `Answer: (`. Options are labelled `A` to `Z`, then `AA` onwards (255 labels); past 10 options each label token id is spliced in directly. Prompts are batched while `rows * longest <= 8192` tokens, right-padded to a multiple of 64, and the post-norm hidden at each prompt's last token is multiplied by the label tokens' embedding rows. Logits are divided by `decision_config.temperature_by_type` (`choice` 1.164, `score` 1.124, `noul` 1.624) before an f32 softmax. A request is refused with a 400 when one prompt is longer than the backbone's `max_position_embeddings` (262144) or when its prompts together exceed 1048576 tokens; each question (and each isolated score level) repeats the state, so this bounds how much prefill one request can queue on the decision worker. With `isolated_levels` (the published default), a `score` question is asked once per level as a yes/no "Does the proposed answer fit?" row, and level probabilities are the per-level `p(yes)` normalized by their sum.

Model limits (400): `choice needs 2 to 255 options`, `score needs 2 to 10 levels`, `Question needs instructions` (`instructions`, falling back to `question`, must be non-empty). A state longer than `max_state_tokens` is truncated, not refused. Metadata: `confidence` (argmax probability) and `certainty` (`max(0, 1 - entropy / ln(n))`) on `choice` and `score`; `legend`, `level_fit` (per-level `p(yes)`) and `fit_mass` (their sum) on `score`. Probabilities are rounded to 4 places and the score `value` to 2. `usage.input_tokens` counts the prefix every prompt shares once. Upstream's packed mode (`independent=False`) and per-call `isolated` override are Python keyword arguments only and are not ported.

### Clef and Clef-Flash

Clef (`src/decision/clef.rs`) is a Qwen3.5 vision-language backbone with a joint schema head that scores every option of every question in one forward pass, ported from mlx-vlm's [`models/clef`](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/clef). The backbone loads through the Qwen3.5 VLM loader (`language_model.*`, `vision_tower.*`); the head (`head.*`, `head_config` in `config.json`) loads separately in its stored dtype and is never quantized, and the PyTorch layout (`in_proj_weight` / `in_proj_bias`, `Sequential` index `.3.`) is accepted too. A missing `head_config` key or head tensor fails at load naming it. `mlxcel generate` refuses the checkpoint with a pointer to `mlxcel decide`.

- **Sequence.** One sequence per request: a fixed system turn, `STATE:`, the media, the state (a string as is, any other JSON value as compact JSON with sorted keys), then a schema with one `FIELD` per question (its `ID`, `TYPE` (`choice`, `score`, or `noul` for `bool`), `INSTRUCTION` (the instructions, or the question name when empty) and one `OPTION n: {"description":...,"option_id":...}` line per option), and the answer suffix. `choice` options are listed with their labels sorted; `bool` lists `true` then `false` with default descriptions the criteria override; `score` lists levels `0` to `n-1`. The state is truncated so the whole sequence stays within 16384 tokens; a schema (with its media) that alone exceeds that is refused with `schema requires N tokens before state; maximum is 16384`. The schema is encoded only up to the cap and videos are decoded one at a time only while the sequence so far fits, so a request that cannot fit is refused early with `schema requires at least N tokens` instead of being encoded and decoded in full. With images or videos, a state or question that contains the `<|image_pad|>` or `<|video_pad|>` token is refused, since it would not line up with the vision features.
- **Readout.** The backbone's post-norm hidden over the whole sequence feeds the head: the mean hidden of each question's instruction span and each option's span, each option's lexical vector (the mean `lm_head` row of its span's tokens, dequantized with the checkpoint's `group_size`, `bits` and `mode`), two evidence routing layers, per-question softmax-weighted option summaries, four field decoder layers, and a prior-plus-gated-joint logit per option. Each question's option logits are softmaxed in f32. `choice` and `score` report probabilities in request order (choice labels as sent) with `metadata.confidence` (the argmax probability); `score` also carries `metadata.legend` and its `value` is the expected level index. Every number is rounded to four places. `usage.input_tokens` is the sequence length.
- **Media.** Images use the checkpoint's image bounds (`min_pixels` 65536, `max_pixels` 16777216) and are placed before the state; videos follow the images. A video is sampled like upstream: `int(total / 24 * fps)` frames (`fps` 2) clamped to `[min_frames, max_frames]` (4, 768) and to the clip, at `linspace(0, total - 1, n)` rounded, stamped as a 24 fps clip (`<t seconds>` before each temporal group), and every frame is resized to one size chosen from the clip's pixel budget (`min_pixels` 131072, `max_pixels` 786432 over all frames), as the Qwen3-VL video processor does. Audio is refused by the shared gate (`This model does not support audio input`).
- **Model limits (400).** The 16384-token sequence cap above, counted before any pixel is processed; the videos of one request may decode at most 4 GiB of frames (four bytes per source pixel); a clip needs at least 2 frames.
- **Parity.** On `nativ-community/clef-flash-MLX-8bit`, token ids and every question and option span match upstream exactly for a two-field schema with and without an image and for a sampled video (`tests/fixtures/decision/clef_parity.json`), and the answers match mlx-vlm on a four-question text request (probabilities within 2.3e-3, the score value within 2.8e-3) and on a null-state image request (within 1.1e-3), with the same argmax everywhere (`src/decision/clef_parity_tests.rs`, bound 3e-3 and 2e-3). The text gap is bf16 rounding order: on an f32 copy of the same checkpoint both implementations give identical answers to four places on both requests, and mlx-vlm's own bf16 and f32 runs differ by up to 7.9e-3. Video has no committed parity test; on a 4-second 320 x 240 test clip the answers were within 7e-4 of mlx-vlm with the same usage. Upstream's `fps` / `num_frames` keyword overrides are not ported.

```bash
mlxcel decide -m nativ-community/clef-flash-MLX-8bit --state "Please refund my duplicate charge" \
  --questions '{"department": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": ["billing", "technical", "sales"]}}'
mlxcel decide -m nativ-community/clef-flash-MLX-8bit --video clip.mp4 \
  --questions '{"moving": {"type": "bool", "instructions": "Does anything move in the clip?"}}'
```

### Laya

Laya (`src/decision/laya.rs`) is a ModernBERT-large encoder with a two-layer decision head that scores one marker token per option, ported from mlx-vlm's [`models/laya`](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/laya). The encoder (`encoder.*`) loads through the ModernBERT stack, with `encoder_config.rope_parameters` mapped onto `global_rope_theta` (full attention, 160000) and `local_rope_theta` (sliding attention, 10000), and with the MLP GELU switched to the tanh form mlx-vlm's ModernBERT uses (`nn.GELU(approx="precise")`, `x**3` rounded once); the ModernBERT embedding and rerank paths keep HF's erf GELU. The head (`type_emb`, `head.layers.N`, `scorer.layers.N`, `act_head.layers.N`) is the shared marker head of `src/decision/marker_head.rs`; the unsplit PyTorch layout (`self_attn.in_proj_*`, `self_attn.out_proj`, `scorer.N`) is accepted too, and a missing or misshaped head tensor fails at load naming it. `mlxcel generate` refuses the checkpoint with a pointer to `mlxcel decide`.

- **Rows.** One row per question, all questions in one right-padded batch: `[CLS]`, `{type} question: {instructions}` (`type` is `choice`, `score` or `noul`; non-string instructions as `json.dumps`), `[SEP]`, one `[MASK]` marker plus up to 48 tokens of each option, `[SEP]`, the state (a string as is, any other value as `json.dumps(..., ensure_ascii=False)`), `[SEP]`, at most `decision_config.max_len` (512) tokens. Options keep the request order: `choice` renders `label` or `label: description`, `score` renders `level i: text`, `bool` renders `false: ...` then `true: ...` with default descriptions the criteria override; non-string descriptions are JSON with Python's default separators. The question and its options share `head_max_len` (192) tokens; when fewer than 16 are left for the question, every option is cut to `max(4, (192 - 16) // n)` tokens. The `[MASK]` text inside caller text is replaced by a space.
- **Readout.** The encoder hidden plus the question-type embedding runs through two pre-norm self-attention layers (16 heads, key padding mask), the scorer reads each marker, and each question's logits are divided by `temperature_by_options["{type}:{bucket}"]` (buckets `2`, `3-5`, `6-10`, `11+`), else `temperature[type]`, clamped to [0.5, 5.0], before an f32 softmax. `metadata.confidence` is one minus the normalized entropy of the option distribution (Laya's own definition, not the argmax probability), and `metadata.rl_agent.act_probability` is the first output of the action head. `bool` answers carry only `metadata.rl_agent`. Every probability is rounded to four places. `usage.input_tokens` is the sum of the row lengths.
- **Model limits (400).** A question without `instructions` (`Laya questions need instructions`), options that push a marker past `max_len` (`Options do not fit the Laya question budget`), and a request whose rows need more than 2^20 tokens together (Decider-2b's bound, 2048 full 512-token rows). Rows run in padded batches of at most 2^16 tokens (128 full rows), so a large request does not become one `[questions, max_len]` forward; padding is masked, so the split moves numbers only by f16 rounding (within 5e-3 of one batch on the parity requests, same labels).
- **Parity.** On `nativ-community/laya` (f16), token ids and marker positions match upstream exactly for nine row cases (a described choice, a score with a non-string level, bools with and without criteria, the option-capping branch, the mask token in caller text, a state longer than 512 tokens, JSON instructions and state, the budget failure; `tests/fixtures/decision/laya_parity.json`). The README request (department choice plus refund bool) matches mlx-vlm within 4e-4 with the same usage, and a five-question mixed request in one padded batch within 5e-4 with the same argmax everywhere (`src/decision/laya_parity_tests.rs`, bound 1e-3 on both). On an f32 copy of the checkpoint the two agree to four places on both requests (mlx-vlm run with `MLX_ENABLE_TF32=0`). Measured on CUDA (GB10) for both mlxcel and mlx-vlm; Metal was not run.

```bash
mlxcel decide -m nativ-community/laya --state "Please refund my duplicate charge" \
  --questions '{"department": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": null, "technical": null, "sales": null}}, "refund": {"type": "bool", "instructions": "Does the customer request a refund?"}}'
```

### LiquidAI d1-omni

d1-omni-600M (`src/decision/d1_omni/`) is a decision model over text, images or speech, ported from mlx-vlm's [`models/d1_omni`](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/d1_omni). Its trunk is LFM2.5-Encoder-350M's bidirectional LFM2 stack (`Lfm2Model`, as the LFM2.5 embedders build it); images enter through the LFM2-VL SigLIP2 tower and pixel-unshuffle projector, speech through Nemotron-H Nano Omni's log-mel front end and FastConformer encoder plus d1-omni's adapter and residual, and either one sits as a prefix in front of the text. The head is the shared marker head of `src/decision/marker_head.rs` (the question-type embedding, two pre-norm layers with the text padding as key mask, the scorer at each `<|mask|>` marker). `mlxcel generate` refuses the checkpoint with a pointer to `mlxcel decide`.

- **Trunk.** A media-prefix query never attends to a text key, and the right tap of the centred 3-tap convolution is zeroed at the last media position, so the prefix is encoded independently of the text. These two rules ride on `Lfm2Model::forward_embeds_media_prefixed` (`src/models/lfm2_media_prefix.rs`), which only d1-omni calls; generation and the embedders keep their own forwards. The head reads the text positions only.
- **Prompt.** `<bos> <|reserved_7|> state <|reserved_8|> instructions`, then per option `<|reserved_9|> <|mask|> text <|reserved_10|>`, then `<|reserved_11|>`. Any `<|name|>` in caller text becomes `<¦name¦>` before tokenizing. The option block gets `max(96, min(24 n + 32, max_len / 2))` tokens, each option `max(2, (budget - 3 n) / n)` of them; the state is cut to the room left. `choice` renders `label` or `label: description`, `score` renders `level i: text`, `bool` renders `false: ...` then `true: ...` (criteria keyed `true` / `false` or `yes` / `no`). After images, a `bool` without criteria reads `false: no` / `true: yes`; after audio, choices read `option_000: description` and a `bool` always reads `false: no` / `true: yes`, and a null state reads `{}`.
- **Lengths.** The text gets 16384 positions without media, `min(896, 16384 - prefix)` after images and `min(15360, 16384 - prefix)` after audio. Each image is tiled as LFM2-VL does (a smart-resized thumbnail of 64 to 256 tokens, plus up to ten 512 px tiles for a large frame), resized with torchvision's uint8 antialiased bilinear filter taps rather than a generic filter; images are used as decoded, without an EXIF turn, as upstream. A clip is cut to 30 s and padded with silence to 0.5 s, and gives one prefix position per 80 ms.
- **Readout.** Each question is one row; rows run longest first in batches of at most 16384 padded positions (upstream's `token_budget`), no row padded past twice its length. With media and more than one question the prefix runs through the trunk once, and each batch runs only the text against its per-layer state (attention keys and values, the conv tap at the last media position), as upstream's `prefix_state` / `after` do; the twice-the-length rule then compares text lengths. Text rows divide their logits by `temperatures["{type}:{bucket}"]` (buckets `2`, `3-5`, `6-10`, `11+`), else `temperatures[type]`, else 1.0, not clamped; image and audio rows are not calibrated. `metadata.confidence` is the argmax probability, `score` also carries `metadata.legend`, and a `bool` answer has no metadata. Probabilities are rounded to four places. `usage.input_tokens` counts every trunk position, so each question counts the media prefix again.
- **Model limits (400).** A request with both images and audio (`a request carries images or audio, not both`, this model's check, not the shared gate's), a question without `instructions`, a score outside 2 to 10 levels, `bool` criteria with other keys, options that push a marker past the text length (`the options do not fit in the context`), images that leave fewer than 64 text positions (`the media take {p} of the 16384 positions; send fewer images`), an image whose thumbnail would take more than 256 positions (`images[i]: a WxH image is too narrow for the vision tower ...`; the smart resize stops bounding the crop past an aspect ratio of about 256:1), audio with NaN or infinite samples (`the audio holds non-finite samples (NaN or infinity)`) and a request whose rows need more than 2^20 positions together (Laya's bound). Upstream has none of the last three. Every length check runs before the vision or audio tower does.
- **Quantization.** The MLX 8-bit export quantizes the trunk, the audio encoder and the decision layers, and keeps the vision tower, `head.type_emb` and `head.scorer` in float16. The quantized decision layers are dequantized once at load, since the marker head reads float linears. Prefer 8-bit over 4-bit: upstream measures 4-bit changing a noticeable share of answers and publishes no 4-bit export.
- **Parity.** On `LiquidAI/d1-omni-600M` (f32), token ids and marker positions match upstream exactly for eleven row cases (text choice, bool with criteria and with `yes` / `no` keys, a score over a JSON state with a forged delimiter, the escape in instructions, a truncated state, the budget failure, an image bool without criteria, an image choice, an audio choice and an audio bool over `{}`), and the tile layouts and the uint8 resize are bit-exact (`tests/fixtures/decision/d1_omni_parity.json`). Every unrounded probability is within 1e-4 of mlx-vlm with the same usage and labels (`src/decision/d1_omni/parity_tests.rs`); measured: README text request 9.2e-7, a five-question mixed text request 2.1e-6, the README cats image 5.5e-6, the README speech clip 1.0e-9 (and 1.7e-10 over a null state). Because the speech answers are saturated, the speech log-mel features are pinned separately (within 1.2e-5 of mlx-vlm's at four frames). The 8-bit export answers the README text request with the same argmax on every question, within 4.2e-3 of the f32 upstream answers. mlx-vlm 0.8.1 ran on CUDA with `MLX_ENABLE_TF32=0`; mlxcel on CUDA (GB10). Metal was not run. Both d1-omni and Nemotron-H Nano Omni use mlx-audio's STFT (a symmetric Hann window, `1 + len / hop` frames) and the subsampling convolutions' biases; without them the speech request answers 0.019 where upstream answers 0.9999.

```bash
mlxcel decide -m LiquidAI/d1-omni-600M --state "I was charged twice this month, please refund one of them." \
  --questions '{"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}'
mlxcel decide -m LiquidAI/d1-omni-600M --image cats.jpg \
  --questions '{"cats": {"type": "choice", "instructions": "How many cats are there?", "criteria": {"one": "One", "two": "Two", "more": "Three or more"}}}'
mlxcel decide -m LiquidAI/d1-omni-600M --audio voice.flac --state "Voice note from a user." \
  --questions '{"topic": {"type": "choice", "instructions": "What is the speaker talking about?", "criteria": {"food": "Food and meals", "travel": "Travel and transport", "weather": "The weather"}}}'
```

### LiquidAI d1-2B and d1-Omni-2B (LFM3)

`LiquidAI/d1-2B` and `LiquidAI/d1-Omni-2B` (`src/decision/d1_lfm3/`) are the d1 System One models on LFM3, ported from mlx-vlm's [`models/d1_lfm3_vl`](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/d1_lfm3_vl) and `d1_lfm3_omni` (merge `29e033ae`). They reuse the LFM3-VL and LFM3-Omni stacks already ported: the LFM3 text backbone, the vision tower and projector, the audio encoder and projector, and the image/audio processors. The prompt, question, packing, set-mask and calibration code derives from the System One code shipped with the checkpoints under the LFM Open License v1.0 (see `NOTICE`). Both checkpoints keep `model_type: lfm3_vl` / `lfm3_omni` and declare `architectures: ["D1Model"]`, so the generation loaders refuse them with the d1 message; `mlxcel generate` keeps refusing them, and only `--decision-model` and `mlxcel decide` route here. A plain LFM3-VL or LFM3-Omni checkpoint passed to `--decision-model` is refused.

- **Prompt.** ChatML without a system turn: `<bos><|im_start|>user\n`, the media markup (`<|vision_start|>` + one `<|image|>` per merged patch row + `<|vision_end|>` per picture, and on Omni the same span around `<|audio|>` rows), then the state (`json_only`: a string as is, any other value as two-space-indented JSON with non-ASCII kept) followed by a blank line and `QUESTION:`. A null state leaves the question to follow the media directly. Caller text is escaped: a special token in the state gets a zero-width space after its first character, so it reads the same and no longer encodes as the token. The question block lists `A`, `B`, ... options with their descriptions (or the label with `_` as a space), `Yes:` / `No:` descriptions for a bool with criteria, or `0` to `n-1` level lines, and every suffix ends at `<|im_end|>\n<|im_start|>assistant\n thinking</think>` (the LFM3 template's closed reasoning block).
- **Packing and set attention.** Questions are packed `d1_set_size` at a time (16 on both checkpoints) after their state, one unpadded row per group, run sequentially: the prefix and the first question are tokenized as one string, each further question appends `QUESTION:\n` plus its suffix. Every token carries a group id (`-1` on the state). Full-attention layers use the additive set mask `(q < s) | (k < s) | (g[q] == g[k])`, so the state reads every question and a question reads the state and its own group; sliding layers stay causal in their 256-token window and convolutions causal over the row. Both checkpoints read `set` attention only (the config refuses anything else), so every packed row carries the set mask; a row that holds a single question has one group and lets every token see every other, as upstream's reference runner does. `usage.input_tokens` sums the packed row lengths.
- **Readout.** `bool` reads the best of the single-token `yes` / `Yes` / `YES` against `no` / `No` / `NO`. `score` reads the digit tokens `0` to `n-1`. `choice` gives each option a single-token code: the labels themselves when every label is one letter, else `A`..`Z` up to 26 options, else the checkpoint's scheme (`d1_codes` 1: `00`, `01`, ...; 2: `A`..`Z`, then `AA`, `AB`, ...), with the reference fallback pool when a code is not one unused token. Only the option rows of the tied head are computed at each slot: the slot's hidden row is multiplied by the option tokens' embedding rows in the checkpoint dtype, and the result is read as float32, as upstream does. Each option takes its best form, the scores are divided by the question's bucket temperature, and a softmax gives the probabilities. Answers are the shared shapes: `choice` argmax with `metadata.confidence`, `score` expected level with `metadata.confidence` and `metadata.legend`, `bool` the probability of true. Every number is rounded to four places.
- **Calibration.** `calibration.json` beside the weights supplies a `default` temperature (1.3374 on d1-2B, 3.383 on d1-Omni-2B) and per-bucket `temperatures`: `noul`, `score:<levels>`, `choice:small` (up to 3 options), `choice:mid` (up to 8), `choice:large` (up to 26) and `choice:inventory` (above). A missing file is temperature 1; `tables` serve the typed answers and are ignored.
- **Media.** Pictures are converted to RGB and, when their area exceeds `d1_vision_max_pixels` (1,638,400 on both checkpoints, overridable with `D1_VISION_MAX_PIXELS`), downscaled bicubic to that area before the LFM3-VL processor. Each picture and each Omni clip is encoded once per request and scattered into its placeholders in every packed row; pictures come first, then the clip. Audio is the checkpoint's own 16 kHz log-mel front end and encoder. Video and spoken questions are out of scope and refused.
- **Model limits (400).** A choice with `multiple: true` (`d1 multiple-choice questions are not supported yet`), a question without text `instructions`, and a score outside 2 to 10 levels. A tokenizer without the needed single-token forms is an internal error with upstream's message. The shared gate already refuses audio on d1-2B, video on both, and `multi_label`.
- **Parity.** mlx-vlm does not run on this Linux host, so no numeric parity fixture is committed. The deterministic gates pin the prompt text and token ids, the readout groups, the packed ids, group ids and slots for the README ticket, the hand-built two-question mask and the calibration buckets; the forward and the answer slots were exercised on both bf16 checkpoints with `mlxcel decide`. Upstream reports that bf16 moves probabilities by up to a few hundredths against its PyTorch reference and that 4-bit conversions change answers; use bf16 or 8-bit.

```bash
mlxcel decide -m models/d1-2b --state "I was charged twice. Please refund one charge." \
  --questions '{"refund": {"type": "bool", "instructions": "Is it a refund request?"}}'
mlxcel decide -m models/d1-omni-2b --audio call.wav \
  --questions '{"refund": {"type": "bool", "instructions": "Is the speaker asking for a refund?"}}'
```

### NVIDIA Nemotron 3.5 Decision

`nvidia/NVIDIA-Nemotron-3.5-Decision-8B` (`src/decision/nemotron_decision.rs`, `nemotron_decision_prompt.rs`) is a supervised finetune of Nemotron-Labs-Diffusion-8B, a 34-layer Ministral 3 decoder run with full bidirectional attention. It is a port of the checkpoint's own `modeling_nemotron_decision.py` and `decision_utils.py` in their default `state_sees_own_question` layout. The checkpoint declares the generator's `model_type: ministral3`, so detection keys on the `NemotronForDecision` architecture (the NVFP4 export has no `auto_map`), and `mlxcel generate` refuses it with a pointer to `mlxcel decide`. The backbone is `Ministral3Model` with its untied `lm_head`, and the bidirectional loop is `Ministral3Model::forward_bidirectional_hidden`, the same one Nemotron-3-Embed runs.

- **Reads.** One read per question: the checkpoint's `decision_template.jinja` (rendered with minijinja, `decision_part` `state`) over `{"state": <state>` with the closing brace dropped, then `state_end_token_id` (101), then the template (`decision_part` `question`) over `, "question": <instructions>, "options": [{"code", "label", "meaning"}, ...]}`. Both contents are Python `json.dumps(..., ensure_ascii=False)` text, so non-ASCII is kept and non-string values are written as JSON. The template writes the system prompt and `<|im_start|>user\n` before the state and `<|im_end|>\n<|im_start|>assistant\n<think></think><SPECIAL_100>` after the question; the read must end in exactly one `readout_token_id` (100). Positions run `0..L` and every token sees every other.
- **Options.** `choice` labels are the criteria keys and meanings their values; a list of labels renders `"meaning": null`, the same ids as `{"billing": null, "technical": null}`. `score` labels are `"0"` to `"n-1"` and meanings the level values. `bool` options are `false` and `true` with the meanings `No, the condition does not hold.` and `Yes, the condition holds.`, which `false` / `true` criteria keys replace (a `null` value renders as `null`; any other key is refused with `<name>: boolean criteria may only contain false and true`). Codes are the first `n` entries of `decision.json` `labels` for the type (`A`..`Z`, `a`..`z`, `0`..`9`, `AA`, ...; 256 for `choice` and `score`, `A`/`B` for `noul`), and each must be one token, which is checked at load.
- **Control tokens.** As transformers' `sanitize_control_tokens=True`: a control token in the caller's content (every special added token plus `tokenizer_config.json` `chat_control_tokens`: `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`) is cut out of the rendered text and encoded as plain text by a second tokenizer whose `added_tokens` are emptied, after a newline that is removed again. A state containing `<|im_end|>`, `<SPECIAL_100>`, `<SPECIAL_101>` or `<think>` therefore reads as text, and the read keeps one 100 and one 101. A token that plain encoding still produces is refused (400). Without a `chat_control_tokens` list, the control tokens are the special added tokens plus the added tokens the template writes, as in transformers. A malformed `tokenizer_config.json` or `chat_control_tokens`, a `state_end_token_id` that is not an added token, option codes of a type that share a token, a tokenizer, `readout_token_id`, `state_end_token_id` or option code id outside the backbone's `config.json` `vocab_size`, and a template that does not end the question part with exactly one readout (checked by rendering one probe read) are load errors.
- **Readout.** The final-normed hidden state at the readout runs through `lm_head` in the checkpoint dtype, the logits at the option codes are cast to f32, divided by `decision.json` `temperature` for the type (1.0 for all three on the published checkpoints) and soft-maxed. Answers are the shared shapes: `choice` the argmax label with `metadata.confidence` (argmax probability), `score` the expected level index with `metadata.legend`, `bool` the probability of `true`. The reference's chance-normalized confidence (`(p_best - 1/n) / (1 - 1/n)` for `choice`, one minus the expected distance to the best level over the uniform distance for `score`) is `metadata.system_one_confidence`, for comparison with vLLM and SGLang; it is not part of the parity gate. `usage.input_tokens` sums the read lengths (one state copy per question), as the reference's `system_one` usage does.
- **Model limits (400).** More than 512 questions (`questions must contain 1–512 named questions`); a question without `instructions` (`<name>: instructions is required by this model`; a non-string value is written as JSON, as the reference does); more options than the type's labels (`<name>: at most 256 options are supported`); a read longer than `min(max_input_tokens, max_position_embeddings)` = 131072 (`<name>: <n> tokens exceed max_input_tokens=131072; input is not truncated`). mlxcel also refuses a request whose reads total more than 2^22 tokens, because each question repeats the state on the one decision worker; the reference has no such bound. Before anything is rendered or tokenized, a state, or a state plus one question, whose bytes alone cannot fit the limit is refused with `state: <n> bytes cannot fit max_input_tokens=131072; input is not truncated` (or `<name>: <n> bytes ...`): the bound is `131072` times the longest vocabulary entry in bytes, so a request the reference would accept is never refused by it, and a huge string is not tokenized only to be refused. A tokenizer with a normalizer skips this pre-check.
- **Read cost.** Reads run one at a time and attention cost grows with the square of the read length. On GB10 (BF16, CUDA) one read took about 4 s at 16k tokens, 12 s at 32k and 39 s at 64k, so a read near the 131072-token limit takes over two minutes, past the default `--embedding-request-timeout-secs` of 120. Raise that timeout when serving long states; a request that times out stops at its next read.
- **Not ported.** The shared-state layouts `state_sees_no_questions` and `state_sees_all_questions`, `read_kwargs`, NVIDIA's `/v1/systemone` endpoint and response shape, batching reads into one padded forward, and fine-tuning. Reads run one at a time.
- **Parity.** `tests/fixtures/generate_nemotron_decision_fixture.py` runs the checkpoint's code under transformers 5.23.0 (`trust_remote_code=True`, bf16, SDPA, on the GB10 GPU) over five requests: the model card's ticket request (`team` choice, `urgent` noul, `severity` score) with a JSON and with a string state, the SGLang `urgent` request, a state and question carrying `<|im_end|>`, `<SPECIAL_100>`, `<SPECIAL_101>` and `<think>`, and a choice with `null` meanings. Every read's token ids and `usage` match exactly. On the BF16 checkpoint every argmax matches and the largest probability or score gap is 8.4e-4 (gate 1e-2). The NVFP4 export (ModelOpt `MIXED_PRECISION`: NVFP4 and per-tensor FP8 linears) ships no modeling code, so it is compared with mlxcel's BF16 answers on the card request: the same argmax, largest gap 8.2e-3 (gate 5e-2). Its static activation scales are dropped by the weight-only repack.

```bash
mlxcel decide -m models/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --state "The service is down." \
  --questions '{"urgent": {"type": "noul", "instructions": "Does the ticket need urgent attention?"}}'
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/decisions` | Answer typed questions about a state and optional media. |
| POST | `/decisions` | Alias without the `/v1` prefix. |
| GET | `/v1/models` | Lists the decision model with the `decision` capability next to the chat model. |

Without `--decision-model`, both routes answer `501 Not Implemented` with a message naming the flag. A decision model is always a side model: it is never served through `-m`, as upstream's `--decision-model` is never the chat model either.

## Request

```json
{
  "model": "optional id",
  "state": "string, any JSON value, or null",
  "questions": {
    "topic": {"type": "choice", "instructions": "Route the ticket", "criteria": ["billing", "technical", "sales"]},
    "urgent": {"type": "bool", "criteria": {"false": "can wait", "true": "needs a reply today"}},
    "severity": {"type": "score", "criteria": ["minor", "major", "critical"]},
    "tags": {"type": "multi_label", "criteria": {"refund": null, "outage": "service down"}, "threshold": 0.4}
  },
  "images": ["URL, path or data URI"],
  "videos": ["URL or path"],
  "audio": "URL, path or base64 data URI"
}
```

- `model` defaults to the served decision model's id (its directory name). Naming anything else is a 400.
- `images` are fetched and decoded with the same URL, private-address, `--media-path` and payload limits as chat images.
- `videos` go through the same resolver as chat video input, including `MLXCEL_VIDEO_DIR_ALLOWLIST` for local paths. A request may carry at most 8 videos (`MAX_DECISION_VIDEOS`, a fixed constant); more is a 400 reading `` `videos` holds <n> entries; at most 8 are allowed per request ``. That check and the `ffmpeg` check (a host without `ffmpeg` on `PATH` gets a 400 naming it) both run before any clip is downloaded. Downloaded clips are removed by the decision worker once the prediction that reads them has finished, so a request that timed out with a 504 does not pull files out from under a running decode; a request still queued when its caller timed out is skipped instead of run. This field is an mlxcel addition: upstream's route accepts only `images` and `audio`, while its Python `predict` also takes `videos`, which Clef declares.
- `audio` is one clip in any form a chat `input_audio.data` accepts (wav, mp3 or flac bytes), decoded to 16 kHz mono on the blocking pool. A clip that fails to decode is a 400 carrying the decoder's message. A clip longer than 300 seconds once decoded (`MAX_DECISION_AUDIO_SECONDS`, the longest per-clip limit a chat audio family declares) is a 400 reading `audio: audio is <n> seconds long; decision audio is limited to 300 seconds`. The limit is a fixed constant, not an environment variable. It is checked against the container's declared length before any sample is decoded, and again on the decoded native samples before resampling. The source sample rate is held to 192 kHz, the chat audio ceiling, so a header declaring a multi-MHz rate cannot turn a short declared duration into hundreds of millions of decoded samples; such a clip is a 400 carrying the decoder's `source sample rate` limit message.

### Validation

The rules run in this order. Each failure is `400 invalid_request_error` on the route and a non-zero exit with the same message on the CLI.

| # | Rule | Message |
|---|------|---------|
| 1 | `state` may be `null` or absent only when `images`, `videos` or `audio` is present. | `state is required unless images or audio are given` |
| 2 | The model declares at least one question type. | `This model does not support decision prediction` |
| 3 | Every present medium is in the model's declared media. | `This model does not support image input` (or `video`, `audio`) |
| 4 | `questions` is a non-empty map of name to object. | `At least one named question is required`, `Questions must map names to question dictionaries` |
| 5 | `type` defaults to `choice`; it is one of `choice`, `score`, `bool`, `multi_label` (`noul` is an alias of `bool`) and is declared by the model. | `This model does not support '<type>' decisions` |
| 6 | `choice` and `score` need at least 2 `criteria`, `multi_label` at least 1, as a list or a `label -> description` map (a description may be `null`). Labels are non-empty and unique. `score` criteria are an ordered list. | `<type> needs at least <n> criteria`, `Decision labels must be nonempty strings`, `Decision labels must be unique`, `score criteria must be an ordered list` |
| 7 | `multi_label` `threshold` defaults to 0.5 and is a number in [0, 1]; booleans are refused. | `threshold must be a number between zero and one` |
| 8 | `bool` criteria are absent or a map with optional `false` and `true` descriptions. | `bool criteria must map false and true to descriptions` |

Media is validated before it is fetched, so a refused medium costs no download. Limits a model sets for itself (for example Decider's 2 to 255 choice options) are checked by the model and also surface as 400.

## Response

```json
{
  "model": "decider-2b",
  "answers": {
    "topic": {"type": "choice", "value": "billing", "probabilities": {"billing": 0.91, "technical": 0.06, "sales": 0.03}, "metadata": {"confidence": 0.91}},
    "urgent": {"type": "bool", "value": true, "probability": 0.83},
    "severity": {"type": "score", "value": 1.2, "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3}, "metadata": {"legend": {"0": "minor", "1": "major", "2": "critical"}}},
    "tags": {"type": "multi_label", "value": ["refund"], "scores": {"refund": 0.72, "outage": 0.08}}
  },
  "usage": {"input_tokens": 123, "output_tokens": 0}
}
```

- `choice`: `value` is the argmax label, `probabilities` are keyed by label in request order, and `metadata.confidence` is the argmax probability.
- `score`: `value` is the expected level index, `probabilities` are keyed `"0"` to `"n-1"`, and `metadata.legend` maps each level to its description.
- `bool` (also the answer to a `noul` question): `value` is `probability >= 0.5`, where `probability` is the probability of true.
- `multi_label`: `value` lists the labels at or above `threshold`, and `scores` are independent, so they need not sum to one.
- Answers appear in question order. Model-specific metrics (certainty, level fit, action probability) appear only in `metadata` and are not comparable across models.
- `usage.output_tokens` is always 0: no tokens are generated.

### Errors

| Status | When |
|--------|------|
| 400 | A validation rule, a model-specific limit, a `model` naming another checkpoint, media that cannot be fetched or decoded. |
| 501 | No decision model is loaded. The message names `--decision-model`. |
| 503 | The decision worker queue is full. |
| 504 | The worker did not answer within the request timeout. A Nemotron Decision request, which is one forward per question, stops at its next read once the caller has timed out; the other families finish their single forward. |
| 500 | The model failed, or returned a result that does not answer the asked questions in order, with the wrong answer type for a question kind (a `bool` answer for a `choice` question, say), or with a non-finite number. The detail is `Decision prediction failed`; the cause is in the server log. |

## Server flag

| Flag | Environment | Default | Effect |
|------|-------------|---------|--------|
| `--decision-model <path or repo-id>` | `MLXCEL_DECISION_MODEL` | unset | A decision checkpoint served on `/v1/decisions` next to the chat model in `-m`, resolved and auto-downloaded like `-m`. The flag wins over the variable. A load failure, including a checkpoint that is not a decision model, is a startup error. |

The worker shares the `--embedding-queue-depth` (default 8) and `--embedding-request-timeout-secs` (default 120) bounds with the embedding and rerank workers. Both `mlxcel-server` and `mlxcel serve` take the flag. The worker releases the MLX buffer cache after every request, as the embedding and rerank workers do, so a long prefill does not keep its freed buffers next to the chat model. Image-only and music-only serving (`--image-model` or `--music-model` without `-m`) refuse it.

```bash
mlxcel-server -m models/qwen3.5-4b-4bit --decision-model <decision checkpoint> --port 8080
curl -s localhost:8080/v1/decisions -H 'content-type: application/json' -d '{
  "state": "My invoice was charged twice",
  "questions": {"topic": {"type": "choice", "criteria": ["billing", "technical", "sales"]}}
}'
```

## `mlxcel decide`

```bash
mlxcel decide -m <MODEL_OR_REPO_ID> [--state TEXT | --state-file PATH] \
  [--image PATH_OR_URL]... [--video PATH]... [--audio PATH_OR_URL] \
  (--questions JSON | --questions-file PATH)
```

The command prints the `POST /v1/decisions` response JSON, pretty-printed with non-ASCII text kept as is. `--state` and `--state-file` are mutually exclusive, as are `--questions` and `--questions-file`. The questions are parsed and checked against rule 4, and a call with neither a state nor media is refused, before the model is resolved or loaded. Once the model is loaded, the full validation runs before any medium is read, so media the model does not declare is refused without being read or fetched. Local media paths are read directly; URLs and data URIs go through the server's fetchers and limits. `--models-dir` (or `MLXCEL_MODELS_DIR`) sets the store a repo id resolves into.

## Implementation source map

| Module | Responsibility |
|--------|----------------|
| `src/decision/mod.rs` | `QuestionKind`, `MediaKind`, `Question`, `Criteria`, `DecisionMedia`, `DecisionResult`, `DecisionError`, the `DecisionModel` trait and `predict`. |
| `src/decision/validate.rs` | `validate_questions` (rules 1 to 8) and `validate_question_structure` (rule 4). |
| `src/decision/answer.rs` | `Answer` constructors and the answer JSON. |
| `src/decision/loader.rs` | `DecisionKind`, `detect_decision_kind`, `load_decision_model`. |
| `src/decision/d1.rs`, `src/decision/d1_prompt.rs` | The LiquidAI d1 scorer (trunk/branch forward over the LFM2-VL stack) and its prompt, option codes and readout. |
| `src/decision/decider2.rs`, `decider2_prompt.rs`, `decider2_rows.rs` | Decider-2b: loading, batched scoring over `Qwen35Model::forward_prefill_hidden`, question rendering and prompt ids, row planning and answers. |
| `src/decision/laya.rs`, `laya_sequence.rs` | Laya: loading, the batched marker forward, rows and answers. |
| `src/decision/d1_omni/` | LiquidAI d1-omni: loading and sanitize (`mod.rs`), the media-prefix trunk (`trunk.rs`, over `src/models/lfm2_media_prefix.rs`), the prompt (`prompt.rs`), image tiling and resize (`vision.rs`), the audio tower (`audio.rs`), batching, calibration and answers (`rows.rs`). |
| `src/decision/nemotron_decision.rs`, `nemotron_decision_prompt.rs`, `nemotron_decision_questions.rs`, `nemotron_decision_settings.rs`, `cancel.rs` | NVIDIA Nemotron 3.5 Decision: detection, loading, the per-read bidirectional forward over `Ministral3Model::forward_bidirectional_hidden` and the option-code readout; the template rendering, plain-text control-token encoding, option codes and limits. |
| `src/decision/head_layers.rs`, `marker_head.rs` | Head layers shared across families (linear, GELU, masked multi-head attention; the pre-norm marker decision head, marker batching and option-count calibration). |
| `src/decision/cli.rs`, `src/decision/media.rs` | `mlxcel decide` input preparation, audio decoding, CLI media loading. |
| `src/server/decision_model.rs` | `DecisionModelProvider` and `DecisionProviderError`. |
| `src/server/decision_worker.rs` | `DecisionWorkerProvider` (bounded queue, timeout, panic boundary) and startup loading. |
| `src/server/routes/decisions.rs` | `create_decisions`, mounted at `/v1/decisions` and `/decisions`. |
| `src/commands/decide.rs` | The `mlxcel decide` subcommand. |

## Adding a decision model

A model port adds three things and touches nothing else; the worker, route, CLI and `/v1/models` listing pick it up unchanged.

1. A `DecisionKind` variant in `src/decision/loader.rs`, with its `as_str` arm.
2. A detection arm in `detect_decision_kind` that recognizes the checkpoint from `config.json`, and a constructor arm in `construct` that builds the scorer from the checkpoint directory.
3. A scorer implementing `DecisionModel`:
   - `decision_types` lists the question kinds it answers (`noul` requests arrive as `QuestionKind::Bool`).
   - `decision_media` lists the media it reads. A request carrying any other medium is refused before `predict` runs, so a model that reads media through extra arguments still declares them here.
   - `predict` receives only questions that passed the shared validation, in request order, and must answer each one in that order. It checks its own limits (option counts, level counts, a rule such as d1-omni's images-or-audio exclusivity) and reports them as `DecisionError::InvalidInput`, which surfaces as 400.
   - Build answers with `Answer::choice`, `Answer::score`, `Answer::bool` and `Answer::multi_label`, which fill `confidence`, `legend` and the bool `value` the same way for every model. Put model-specific metrics in the `metadata` map passed to them. Decider-2b is the exception: its scorer builds `Answer` values directly, because upstream rounds the score value to 2 places, which `Answer::score` does not do.

Tests for a port run the scorer through `decision::predict` with a real checkpoint against a fixture generated with mlx-vlm (`src/decision/decider2_parity_tests.rs` and `tests/fixtures/generate_decider2_fixture.py` are the template), and the port adds a row to the table under Decision models.
