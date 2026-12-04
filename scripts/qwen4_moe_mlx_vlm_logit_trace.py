#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Teacher-forced logit trace of an mlx-lm-layout Qwen4-MoE checkpoint, by mlx-vlm.

The out-of-band mlx-vlm reference arm for `examples/logit_trace.rs` on the
`mlx-community/Qwen4-35B-A3B-4bit` and `-4bit-text` conversions (#3767).
Nothing in the runtime imports this file.

Those conversions were written by the converter of the unmerged
ml-explore/mlx-lm#2140 and ml-explore/mlx-lm#2141, and mlx-vlm cannot read
them as shipped: its `sanitize` knows neither the block inject merged into
`input_mix_weight_down`, nor one n-gram table per head, nor norms folded to
`1 + w`. `scripts/mlx_lm_logit_trace.py` covers the mlx-lm side. This script
brings the tensors back to mlx-vlm's layout in memory and traces mlx-vlm's
`qwen4_moe` language model, so the same checkpoint has a second reference
from an independent implementation, the one mlxcel's port follows:

* `model.*` becomes `language_model.model.*`, the vision tower is dropped
  (the trace is text only);
* a merged `input_mix_weight_down` is split by rows into the mix-down and
  `block_inject_weight`, with its scales and biases;
* the per-head n-gram tables are concatenated by rows, padded to the table
  size the config derives, and cut into `split_ngram_parts` row shards;
* the folded norms have the one subtracted in float32, so mlx-vlm's own
  `1 + w` reconstructs the stored scale exactly.

Usage (same positional arguments as `mlx_lm_logit_trace.py`):
    qwen4_moe_mlx_vlm_logit_trace.py MODEL_DIR TEXT_FILE [CHUNK_TOKENS=256]
        [MAX_CHUNKS=4] [TOPK=8] [PREFILL=0] > reference.tsv

Needs `mlx`, `mlx-vlm` (a revision with `mlx_vlm/models/qwen4_moe`),
`tokenizers` and `numpy`.
"""

import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from laguna_oracle_trace import (  # noqa: E402
    OracleError,
    load_tokenizer,
    plan_chunks,
    plan_forwards,
    usize_arg,
)
from mlx_lm_logit_trace import quantization_summary, trace  # noqa: E402

ZERO_CENTERED = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
PARTS = ("weight", "scales", "biases")
TABLE = ".ple.ple_embedding.ngram_embedding."


def to_mlx_vlm_layout(weights: dict, text: SimpleNamespace, mx) -> dict:
    """The mlx-lm layout's text tensors under mlx-vlm's names and shapes."""
    out = {}
    tables: dict[str, dict[int, dict[str, object]]] = {}
    for key, value in weights.items():
        if key.startswith("model.vision_tower."):
            continue
        if key.startswith("model."):
            name = key[len("model.") :]
        elif key.startswith("lm_head."):
            out["lm_head." + key[len("lm_head.") :]] = value
            continue
        else:
            raise OracleError(f"{key} is not an mlx-lm layout key")

        if TABLE in name:
            prefix, rest = name.split(TABLE)
            head, part = rest.split(".")
            tables.setdefault(prefix, {}).setdefault(int(head), {})[part] = value
            continue
        if name.endswith(ZERO_CENTERED):
            value = value.astype(mx.float32) - 1.0
        out["model." + name] = value

    lowrank = text.hc_lowrank
    for key in [k for k in out if k.endswith(".input_mix_weight_down.weight")]:
        if "hyper_connection_mixer" in key:
            continue
        module = key[: -len(".weight")]
        if out[key].shape[0] != lowrank + text.hc_count:
            raise OracleError(f"{key} has {out[key].shape[0]} rows, not a merged mix-down")
        inject = module[: -len("input_mix_weight_down")] + "block_inject_weight"
        for part in PARTS:
            merged = out.pop(f"{module}.{part}", None)
            if merged is None:
                continue
            out[f"{module}.{part}"] = merged[:lowrank]
            out[f"{inject}.{part}"] = merged[lowrank:]

    shards = text.split_ngram_parts
    divisor = text.make_ngram_vocab_size_divisible_by
    for prefix, heads in tables.items():
        for part in PARTS:
            if part not in heads[0]:
                continue
            table = mx.concatenate([heads[h][part] for h in range(len(heads))], axis=0)
            rows = table.shape[0]
            padded = -(-rows // divisor) * divisor
            if padded > rows:
                # Rows no head hashes to.
                table = mx.concatenate(
                    [table, mx.zeros((padded - rows, table.shape[1]), dtype=table.dtype)], axis=0
                )
            base, remainder = divmod(padded, shards)
            offset = 0
            for index in range(shards):
                size = base + (index < remainder)
                out[f"model.{prefix}{TABLE}shards.{index}.{part}"] = table[offset : offset + size]
                offset += size
    return out


def main(argv: list[str] | None = None) -> int:
    args = (argv if argv is not None else sys.argv[1:]) + [None] * 6
    model_dir, text_file = args[0], args[1]
    if model_dir is None or text_file is None:
        print(__doc__, file=sys.stderr)
        return 2
    chunk_tokens = usize_arg(args[2], 256)
    max_chunks = usize_arg(args[3], 4)
    topk = usize_arg(args[4], 8)
    prefill = usize_arg(args[5], 0)

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx_vlm
    import tokenizers
    from mlx.utils import tree_flatten
    from mlx_vlm.models.qwen4_moe import LanguageModel, TextConfig

    try:
        model_dir = Path(model_dir)
        text = Path(text_file).read_bytes().decode("utf-8")
        tokenizer = load_tokenizer(model_dir)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        bos_prefix = tokenizer.encode("", add_special_tokens=True).ids[:1]
        chunks = plan_chunks(ids, bos_prefix, chunk_tokens, max_chunks, prefill)
        groups = plan_forwards(chunks, share_prefixes=True)

        log(f"loading {model_dir} with mlx-vlm {mlx_vlm.__version__} on {mx.default_device()}")
        started = time.perf_counter()
        config = json.loads((model_dir / "config.json").read_text())
        text_config = TextConfig.from_dict(config["text_config"])
        wrapper = SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=config.get("image_token_id", 248056),
            video_token_id=config.get("video_token_id", 248057),
            vision_start_token_id=config.get("vision_start_token_id", 248053),
        )
        language_model = LanguageModel(text_config, wrapper)

        raw = {}
        for shard in sorted(model_dir.glob("model*.safetensors")):
            raw.update(mx.load(str(shard)))
        weights = to_mlx_vlm_layout(raw, text_config, mx)
        del raw

        quantization = config.get("quantization") or {}
        nn.quantize(
            language_model,
            group_size=quantization.get("group_size", 64),
            bits=quantization.get("bits", 4),
            mode=quantization.get("mode", "affine"),
            class_predicate=lambda path, module: hasattr(module, "to_quantized")
            and f"{path}.scales" in weights,
        )
        # The n-gram hash state is rebuilt from the config; every other
        # parameter must come from the checkpoint.
        derived = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        expected = {
            name for name, _ in tree_flatten(language_model.parameters())
            if not name.endswith(derived)
        }
        if expected != set(weights):
            missing = sorted(expected - set(weights))[:5]
            extra = sorted(set(weights) - expected)[:5]
            raise OracleError(f"layout mismatch: missing {missing}, unexpected {extra}")
        language_model.load_weights(list(weights.items()), strict=False)
        language_model.eval()
        params = tree_flatten(language_model.parameters())
        for start in range(0, len(params), 64):
            mx.eval([value for _, value in params[start : start + 64]])
        log(
            f"loaded in {time.perf_counter() - started:.0f}s; "
            f"{len(chunks)} chunks in {len(groups)} forward(s)"
        )

        def model(tokens):
            return language_model(tokens).logits

        results = trace(model, groups, topk, log)
        for chunk in chunks:
            for j, nll in enumerate(results[chunk.index][0]):
                if not math.isfinite(nll):
                    raise OracleError(f"chunk {chunk.index} position {j} has a non-finite NLL")
    except OracleError as err:
        log(f"error: {err}")
        return 1

    out = sys.stdout
    out.write(f"# model\t{model_dir}\n")
    out.write(
        f"# oracle\tmlx-vlm\t{mlx_vlm.__version__}\tmlx\t{mx.__version__}"
        f"\ttokenizers\t{tokenizers.__version__}\n"
    )
    out.write(f"# device\t{mx.default_device()}\n")
    out.write(f"# quantization\t{quantization_summary(model_dir)}\n")
    out.write(f"# corpus\t{text_file}\ttokens\t{len(ids)}\n")
    out.write(
        f"# chunks\t{len(chunks)}\tchunk_tokens\t{chunk_tokens}\ttopk\t{topk}\tprefill\t{prefill}\n"
    )
    out.write("# forwards\t{}\tprefix_sharing\ttrue\n".format(len(groups)))
    out.write("# columns\tchunk\tpos\ttarget\tnll\ttop_ids\ttop_logits\n")
    bos_anchor = ",".join(str(t) for t in bos_prefix) or "none"
    out.write(f"# bos_anchor\t{bos_anchor}\tchunks\t{'all' if bos_prefix else 'none'}\n")
    for chunk in chunks:
        nlls, orders, values = results[chunk.index]
        for j, target in enumerate(chunk.targets):
            out.write(
                "{}\t{}\t{}\t{:.6f}\t{}\t{}\n".format(
                    chunk.index,
                    j,
                    target,
                    nlls[j],
                    ",".join(str(i) for i in orders[j]),
                    ",".join(f"{v:.6f}" for v in values[j]),
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
