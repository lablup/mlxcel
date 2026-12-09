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
"""Write an mlx-whisper reference for the Whisper real-checkpoint parity tests.

The output is a safetensors file read by ``src/models/whisper/real_tests.rs``:

* ``audio``: the 16 kHz mono clip (f32), so the Rust side needs no decoder;
* ``mel``: the first 30 s log-mel window exactly as ``mlx_whisper.transcribe``
  builds it (f32, ``[1, 3000, n_mels]``);
* ``tokens``: the decoder prompt plus the greedy tokens of
  ``mlx_whisper.decoding.decode`` with ``temperature=0`` and
  ``without_timestamps=True`` (the end-of-text token excluded), as i32;
* ``prompt_len``: the prompt length, as a one-element i32 tensor;
* ``logits``: the teacher-forced decoder logits over ``tokens`` (f32,
  ``[len(tokens), n_vocab]``), computed in float16 like ``transcribe``;

plus the decoded text and the language in the safetensors metadata.

``--tokenizer-out`` also writes a JSON file for the tokenizer parity test: the
special-token ids and the token ids tiktoken assigns to a multilingual corpus,
from the encoding ``mlx_whisper.tokenizer.get_encoding`` builds for the model.

mlx-whisper's ``load_model`` reads ``weights.safetensors`` / ``weights.npz``;
the mlx-community quantized exports name the file ``model.safetensors``, so the
model is assembled here the same way ``load_model`` does it (``nn.quantize``
with the ``.scales`` class predicate when ``config.json`` has a
``quantization`` block) from whichever of the three files exists.

Usage::

    python scripts/whisper_mlx_reference.py --model DIR --audio clip.flac \
        --out ref.safetensors [--language en] [--tokenizer-out tok.json]

Requires ``mlx``, ``mlx-whisper`` and ``miniaudio`` (for decoding the clip).
"""

import argparse
import json
from pathlib import Path

import miniaudio
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten
from mlx_whisper import audio, decoding, whisper
from mlx_whisper.tokenizer import get_encoding, get_tokenizer

CORPUS = [
    "Hello world.",
    " He said: \"it's 3:45 p.m.\" -- isn't it?",
    "The quick brown fox jumps over the lazy dog 1234567890 times!!!",
    "  leading and   inner    spaces\tand\ttabs\nand newlines\n\n",
    "안녕하세요. 오늘 날씨가 정말 좋네요.",
    "こんにちは、世界。今日はいい天気ですね。",
    "你好，世界！今天天气很好。",
    "Привет, мир! Ça va? Größe, naïve café, jalapeño.",
    "♪♪ la la ♪ [music] (applause) <<quote>> {braces} ~tilde~ «guillemets»",
    "emoji: 😀🎉👍🏽 and math ∑∫√∞ ≠ ≤",
    "'s 't 're 've 'm 'll 'd I'M YOU'RE",
    "https://example.com/path?query=1&x=2#frag",
]


def load_model(path: Path, dtype=mx.float16) -> whisper.Whisper:
    config = json.loads((path / "config.json").read_text())
    config.pop("model_type", None)
    quantization = config.pop("quantization", None)
    model = whisper.Whisper(whisper.ModelDimensions(**config), dtype)
    for name in ("weights.safetensors", "model.safetensors", "weights.npz"):
        if (path / name).exists():
            weights = mx.load(str(path / name))
            break
    else:
        raise SystemExit(f"no weights file in {path}")
    if quantization is not None:
        nn.quantize(
            model,
            **quantization,
            class_predicate=lambda p, m: isinstance(m, (nn.Linear, nn.Embedding))
            and f"{p}.scales" in weights,
        )
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    return model


def read_clip(path: Path) -> np.ndarray:
    clip = miniaudio.decode_file(
        str(path),
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=1,
        sample_rate=audio.SAMPLE_RATE,
    )
    return np.asarray(clip.samples, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--language", default=None)
    ap.add_argument("--tokenizer-out", type=Path, default=None)
    args = ap.parse_args()

    model = load_model(args.model)
    samples = read_clip(args.audio)
    # transcribe(): mel over the clip plus 30 s of padding, first window.
    mel = audio.log_mel_spectrogram(
        mx.array(samples), n_mels=model.dims.n_mels, padding=audio.N_SAMPLES
    )
    mel = audio.pad_or_trim(mel[: audio.N_FRAMES], audio.N_FRAMES, axis=-2)[None]
    mel = mel.astype(mx.float32)

    options = decoding.DecodingOptions(
        language=args.language, temperature=0.0, without_timestamps=True, fp16=True
    )
    result = decoding.decode(model, mel.astype(mx.float16), options)[0]
    tokenizer = get_tokenizer(
        model.is_multilingual,
        num_languages=model.num_languages,
        language=result.language if model.is_multilingual else None,
        task="transcribe",
    )
    prompt = list(tokenizer.sot_sequence_including_notimestamps)
    tokens = prompt + list(result.tokens)

    features = model.encoder(mel.astype(mx.float16))
    logits, _, _ = model.decoder(mx.array([tokens]), features)
    logits = logits[0].astype(mx.float32)

    text = tokenizer.decode(result.tokens)
    mx.save_safetensors(
        str(args.out),
        {
            "audio": mx.array(samples),
            "mel": mel,
            "tokens": mx.array(tokens, dtype=mx.int32),
            "prompt_len": mx.array([len(prompt)], dtype=mx.int32),
            "logits": logits,
        },
        metadata={
            "text": text,
            "language": result.language or "",
            "model": str(args.model),
            "audio_file": args.audio.name,
        },
    )
    print(json.dumps({"text": text, "language": result.language, "tokens": tokens}))

    if args.tokenizer_out is not None:
        encoding = get_encoding(
            "multilingual" if model.is_multilingual else "gpt2",
            num_languages=model.num_languages,
        )
        specials = {name: encoding.encode_single_token(name) for name in encoding.special_tokens_set}
        args.tokenizer_out.write_text(
            json.dumps(
                {
                    "n_vocab": model.dims.n_vocab,
                    "n_vocab_encoding": encoding.n_vocab,
                    "special": specials,
                    "texts": CORPUS,
                    "ids": [encoding.encode_ordinary(t) for t in CORPUS],
                },
                ensure_ascii=False,
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
