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
"""Generate the ACE-Music looped language model parity fixture (issue #3938).

Writes `tests/fixtures/ace_music_loop/`:

- `config.json` and `model.safetensors`: a random-weight 24-layer Qwen 3.5
  text model, hidden size 16, in bf16 and in the converted layout the released
  8-bit checkpoint uses. The raw layout (`conv1d` as `[C, 1, 4]`, norms stored
  as offsets from 1) is checked here against mlx-lm's `sanitize`; the Rust test
  derives it from the converted file the same way.
- `loop_config.json` and `loop_weights.safetensors`: the two files of `loop/`,
  plus `initial_rows`, the first rows of the initial-state table. The other
  rows are zero, so the 24,576-row table is not committed.
- `expected.safetensors`: token ids, then for depths 1, 2 and 3 the hidden
  state after every visit and the logits, and for depth 2 the logits of a
  prefill of 8 tokens followed by single-token decode steps. Each is recorded
  with the decoder weights in bf16, as committed, and cast to float32
  (`f32_`), where rounding cannot hide a structural difference.

The reference is ACE-Music's own `acemusic/lm/flash_loop.py` (commit d51f48d9)
on mlx-lm, with that checkout on `PYTHONPATH`:

    PYTHONPATH=<ACE-Music checkout> python tests/fixtures/generate_ace_music_loop_fixture.py

With `--checkpoint <ACE-Music-V1-Flash>/lm --output <file>` it instead writes the
teacher-forced reference logits of a released checkpoint, which are too large to
commit: a prompt in ACE-Music's format, a plan, and music tokens the model wrote
itself. The ignored `real_checkpoint_*` tests read that file (about 700 MB).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import acemusic.lm.flash_loop as flash_loop
import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model

OUT = Path(__file__).resolve().parent / "ace_music_loop"
LAYERS, HIDDEN, VOCAB, HEADS, HEAD_DIM, MLP = 24, 16, 64, 2, 16, 32
KEY_HEADS, VALUE_HEADS, DELTA_DIM = 1, 2, 32
CONTEXT, INITIAL_ROWS, TOKENS, PREFILL = 24576, 64, 12, 8
PREFIX = "language_model.model."

CONFIG = {
    "model_type": "qwen3_5",
    "tie_word_embeddings": True,
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": HIDDEN,
        "intermediate_size": MLP,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "full_attention_interval": 4,
        "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(LAYERS)],
        "linear_num_key_heads": KEY_HEADS,
        "linear_num_value_heads": VALUE_HEADS,
        "linear_key_head_dim": DELTA_DIM,
        "linear_value_head_dim": DELTA_DIM,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "max_position_embeddings": 262144,
        "tie_word_embeddings": True,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
        },
    },
}
LOOP_CONFIG = {"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj", "ortho_eps": 1e-06}


def bf16(values):
    return mx.array(np.asarray(values, dtype=np.float32)).astype(mx.bfloat16)


def build_weights(rng):
    # Small residual branches: at unit gain, 32 visits amplify one bf16 rounding
    # step into a difference the size of the logits.
    branch = 0.125

    def linear(out, inp, gain=1.0):
        return bf16(gain * rng.normal(size=(out, inp)) / np.sqrt(inp))

    def norm(size):
        # Multiples of 1/64 around 1, so subtracting and adding 1 is exact.
        return bf16(1 + rng.integers(-16, 17, size=size) / 64)

    weights = {"embed_tokens.weight": bf16(rng.normal(size=(VOCAB, HIDDEN))), "norm.weight": norm(HIDDEN)}
    conv = DELTA_DIM * (2 * KEY_HEADS + VALUE_HEADS)
    value = DELTA_DIM * VALUE_HEADS
    for i in range(LAYERS):
        layer = f"layers.{i}."
        weights[layer + "input_layernorm.weight"] = norm(HIDDEN)
        weights[layer + "post_attention_layernorm.weight"] = norm(HIDDEN)
        for name, shape in (("gate", (MLP, HIDDEN)), ("up", (MLP, HIDDEN)), ("down", (HIDDEN, MLP, branch))):
            weights[layer + f"mlp.{name}_proj.weight"] = linear(*shape)
        if i % 4 == 3:
            attn = layer + "self_attn."
            # Queries and the output gate share one projection.
            weights[attn + "q_proj.weight"] = linear(2 * HEADS * HEAD_DIM, HIDDEN)
            weights[attn + "k_proj.weight"] = linear(HEAD_DIM, HIDDEN)
            weights[attn + "v_proj.weight"] = linear(HEAD_DIM, HIDDEN)
            weights[attn + "o_proj.weight"] = linear(HIDDEN, HEADS * HEAD_DIM, branch)
            weights[attn + "q_norm.weight"] = norm(HEAD_DIM)
            weights[attn + "k_norm.weight"] = norm(HEAD_DIM)
        else:
            attn = layer + "linear_attn."
            weights[attn + "in_proj_qkv.weight"] = linear(conv, HIDDEN)
            weights[attn + "in_proj_z.weight"] = linear(value, HIDDEN)
            weights[attn + "in_proj_a.weight"] = linear(VALUE_HEADS, HIDDEN)
            weights[attn + "in_proj_b.weight"] = linear(VALUE_HEADS, HIDDEN)
            weights[attn + "out_proj.weight"] = linear(HIDDEN, value, branch)
            weights[attn + "conv1d.weight"] = bf16(rng.normal(size=(conv, 4, 1)) / 2)
            weights[attn + "norm.weight"] = norm(DELTA_DIM)
            weights[attn + "A_log"] = bf16(np.log(rng.uniform(1, 16, size=VALUE_HEADS)))
            weights[attn + "dt_bias"] = bf16(rng.uniform(-6, -2, size=VALUE_HEADS))
    return {PREFIX + key: value for key, value in weights.items()}


def to_raw(weights):
    """The layout of an unconverted checkpoint. Gated-delta norms are not offsets."""
    raw = {}
    for key, value in weights.items():
        if key.endswith("conv1d.weight"):
            value = value.moveaxis(2, 1)
        elif "norm.weight" in key and "linear_attn" not in key:
            value = value - 1
        raw[key] = value
    return raw


def load(checkpoint, depth):
    os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
    model, _ = load_model(
        checkpoint,
        trust_remote_code=True,
        model_config={"model_file": flash_loop.__file__, "checkpoint": str(checkpoint)},
    )
    return model


def visit_states(model, ids):
    """Every visit's output and the logits, from one uncached-prefix forward."""
    states = []

    class Tap:
        def __init__(self, layer):
            self.layer, self.is_linear = layer, layer.is_linear

        def __call__(self, hidden, mask=None, cache=None):
            states.append(self.layer(hidden, mask=mask, cache=cache))
            return states[-1]

    cache = model.make_cache()
    tower = model.language_model.model
    layers = tower.layers
    tower.layers = [Tap(layer) for layer in layers]
    logits = model(ids[None], cache=cache)[0]
    tower.layers = layers
    return mx.concatenate(states), logits


PLAN = """<think>
caption: A warm acoustic folk song with fingerpicked guitar and soft female vocals
bpm: 96
keyscale: G major
timesignature: 4
duration: 60
language: en
</think>"""
LYRICS = "[Verse]\nMorning light on the harbour wall\nI hear the gulls before they call\n\n[Chorus]\nCarry me home"
MUSIC_TOKENS, SHORT = 256, 64
LONG_TOKENS, CHUNK = 6000, 512


def write_real_reference(checkpoint, output):
    """Logits of every position at depth 2, of the last `SHORT` at depths 1 and 3.

    `long_tokens` continues the same song to `LONG_TOKENS` music tokens, and
    `long_logits` holds its logits over the music ids at depth 2, from a prefill
    in pieces of `CHUNK`. Errors in the recurrent state only show at that length.
    """
    from acemusic.lm import contract
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(checkpoint)
    first, last = contract.validate_music_tokenizer(tokenizer)
    user = contract.prepare_user_prompt("acoustic folk, fingerpicked guitar, soft female vocals", LYRICS)
    chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
    ids = tokenizer.encode(chat + PLAN, add_special_tokens=False)
    prompt = len(ids)

    model = load(checkpoint, 2)
    cache = model.make_cache()
    key = mx.random.key(3938)
    pending = mx.array([ids])
    for _ in range(LONG_TOKENS):
        logits = model(pending, cache=cache)[0, -1, first : last + 1].astype(mx.float32)
        key, step = mx.random.split(key)
        token = first + mx.random.categorical(logits, key=step).item()
        ids.append(token)
        pending = mx.array([[token]])

    tokens = mx.array(ids[: prompt + MUSIC_TOKENS], dtype=mx.int32)
    expected = {"tokens": tokens, "long_tokens": mx.array(ids, dtype=mx.int32)}
    cache = model.make_cache()
    long_logits = []
    for start in range(0, len(ids), CHUNK):
        piece = model(mx.array([ids[start : start + CHUNK]]), cache=cache)
        long_logits.append(piece[0, :, first : last + 1])
        mx.eval(long_logits)
    expected["long_logits"] = mx.concatenate(long_logits)
    for depth in (1, 2, 3):
        model = load(checkpoint, depth)
        logits = model(tokens[None], cache=model.make_cache())[0]
        expected[f"logits_{depth}"] = logits if depth == 2 else logits[-SHORT:]
        mx.eval(expected)
    mx.save_safetensors(str(output), expected)
    print(f"mlx {mx.__version__}: {prompt} prompt and {LONG_TOKENS} music tokens ({first} to {last})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.output is None):
        parser.error("--checkpoint and --output go together")
    if args.checkpoint is not None:
        write_real_reference(args.checkpoint, args.output)
    else:
        write_fixture()


def record(expected, prefix, checkpoint, ids):
    for depth in (1, 2, 3):
        model = load(checkpoint, depth)
        states, logits = visit_states(model, ids)
        assert states.shape == (16 + 8 * depth, TOKENS, HIDDEN), states.shape
        expected[f"{prefix}visits_{depth}"] = states
        expected[f"{prefix}logits_{depth}"] = logits
        if depth == 2:
            cache = model.make_cache()
            model(ids[None, :PREFILL], cache=cache)
            steps = [model(ids[None, i : i + 1], cache=cache)[0] for i in range(PREFILL, TOKENS)]
            expected[f"{prefix}decode_logits_2"] = mx.concatenate(steps)
        mx.eval(expected)


def write_fixture():
    rng = np.random.default_rng(3938)
    OUT.mkdir(exist_ok=True)
    weights = build_weights(rng)
    mx.save_safetensors(str(OUT / "model.safetensors"), weights)
    (OUT / "config.json").write_text(json.dumps(CONFIG, indent=1) + "\n")
    (OUT / "loop_config.json").write_text(json.dumps(LOOP_CONFIG) + "\n")
    rows = bf16(rng.normal(size=(INITIAL_ROWS, HIDDEN)) / 2)
    loop = {
        "projection.weight": bf16(rng.normal(size=(HIDDEN, HIDDEN)) / 4),
        "dt_bias": bf16(rng.uniform(-2, 1, size=HIDDEN)),
        "log_a": bf16(rng.uniform(-2, 1, size=HIDDEN)),
    }
    mx.save_safetensors(str(OUT / "loop_weights.safetensors"), {**loop, "initial_rows": rows})

    ids = mx.array(rng.integers(0, VOCAB, size=TOKENS).astype(np.int32))
    expected = {"tokens": ids}
    table = mx.concatenate([rows, mx.zeros((CONTEXT - INITIAL_ROWS, HIDDEN), dtype=mx.bfloat16)])
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory)
        (checkpoint / "loop").mkdir()
        shutil.copy(OUT / "config.json", checkpoint)
        shutil.copy(OUT / "loop_config.json", checkpoint / "loop/config.json")
        mx.save_safetensors(str(checkpoint / "loop/weights.safetensors"), loop)
        mx.save_safetensors(str(checkpoint / "loop/initial_state.safetensors"), {"initial_state": table})
        for prefix, dtype in (("", mx.bfloat16), ("f32_", mx.float32)):
            cast = {key: value.astype(dtype) for key, value in weights.items()}
            mx.save_safetensors(str(checkpoint / "model.safetensors"), cast)
            record(expected, prefix, checkpoint, ids)
        restored = load(checkpoint, 1).sanitize(to_raw(weights))
        assert restored.keys() == weights.keys()
        assert all(mx.array_equal(restored[key], weights[key]).item() for key in weights)
        mx.save_safetensors(str(OUT / "expected.safetensors"), expected)
    for key, value in expected.items():
        print(key, value.shape, value.dtype)


if __name__ == "__main__":
    main()
