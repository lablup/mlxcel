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
"""Generate the d1-omni prompt and parity fixture from mlx-vlm (#2368).

Out-of-band tooling: nothing in mlxcel's request path runs Python. Run it
under the GPU lock from the repository root, in an environment with
``mlx-vlm`` (0.8.1 or newer), ``soundfile`` and an MLX backend, with TF32
off so the CUDA GEMMs round like mlxcel's test binaries:

    MLX_ENABLE_TF32=0 gpu-lock run --tag d1-omni-fixture -- python \
        tests/fixtures/decision/generate_d1_omni_fixture.py \
        models/d1-omni-600m tests/fixtures/decision/d1_omni_parity.json [dump-dir]

The output pins upstream's ``prompt.encode`` (token ids and marker
positions) for a text choice, a text bool with criteria, an image bool
without criteria, an audio choice, the ``<|...|>`` escape, ``yes`` / ``no``
bool keys, non-string criteria and state, a truncated state and the option
budget failure; the image layout and resize of the cats fixture; the prefix
lengths of the cats image and the speech clip; and the full ``predict``
answers of the README text, cats image and speech requests (plus a mixed
text request). ``src/decision/d1_omni/*tests.rs`` read it. With a third
argument the image and audio prefix embeddings are also saved there as
``.npy`` files for debugging (not committed).

The speech clip ``tests/fixtures/audio/speech.flac`` is the README's
``Narsil/asr_dummy`` ``1.flac`` (a LibriSpeech utterance, CC BY 4.0), read
as int16 exactly as the README does.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from PIL import Image

from mlx_vlm.decision import predict
from mlx_vlm.models.d1_omni import prompt as d1_prompt
from mlx_vlm.models.d1_omni import vision as d1_vision
from mlx_vlm.models.d1_omni.d1_omni import YES_NO
from mlx_vlm.utils import load

model_dir, out_path = sys.argv[1], sys.argv[2]
dump_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
root = Path(__file__).resolve().parents[3]
model, processor = load(model_dir)
tokenizer = getattr(processor, "tokenizer", processor)

cats = Image.open(root / "tests/fixtures/sam3/cats.png").convert("RGB")
speech, rate = sf.read(str(root / "tests/fixtures/audio/speech.flac"), dtype="int16")
assert rate == 16000 and speech.ndim == 1, (rate, speech.shape)

TICKET = "I was charged twice this month, please refund one of them."
refund = {"type": "noul", "instructions": "Is the customer asking for a refund?"}
team = {
    "type": "choice",
    "instructions": "Which team should handle this?",
    "criteria": {
        "billing": "Charges, refunds, invoices",
        "technical": "App or site faults",
        "fraud": "Suspected unauthorised use",
    },
}
urgency = {
    "type": "score",
    "instructions": "How urgent is this?",
    "criteria": ["Can wait", "Today", "Blocking the customer now"],
}
count = {
    "type": "choice",
    "instructions": "How many cats are there?",
    "criteria": {"one": "One", "two": "Two", "more": "Three or more"},
}
topic = {
    "type": "choice",
    "instructions": "What is the speaker talking about?",
    "criteria": {
        "food": "Food and meals",
        "travel": "Travel and transport",
        "weather": "The weather",
    },
}
on_sofa = {"type": "bool", "instructions": "Are the cats lying on a sofa?"}
question_bool = {"type": "bool", "instructions": "Is the speaker asking a question?"}
described_bool = {
    "type": "bool",
    "instructions": "Is the customer angry?",
    "criteria": {"yes": "the customer is upset", "no": ""},
}
truthy_bool = {
    "type": "bool",
    "instructions": "Does the ticket mention money?",
    "criteria": {"true": {"amount": 12.5, "currency": "EUR"}, "false": "it does not"},
}
many = {
    "type": "choice",
    "instructions": "Which product line is involved?",
    "criteria": {f"line_{i:02}": f"Product line {i}" for i in range(12)},
}
plain_choice = {
    "type": "choice",
    "instructions": "Which <|reserved_8|> team?",
    "criteria": ["billing", "technical"],
}
levels = {
    "type": "score",
    "instructions": "How satisfied is the customer?",
    "criteria": ["angry", "unhappy", {"level": "neutral", "weight": 1.5}, "happy"],
}
too_many = {
    "type": "choice",
    "instructions": "Pick one.",
    "criteria": {f"option {i}": f"the option numbered {i}" for i in range(400)},
}
JSON_STATE = {
    "ticket": "Charged twice <|reserved_7|> for order 12",
    "customer": "Jürgen",
    "amount": 12.5,
    "items": [1, 2],
}
LONG_STATE = " ".join(["The customer was charged twice for the same order."] * 40)


def sequence_case(name, state, spec, max_len, noul=None, spoken=False):
    question = d1_prompt.as_question(spec)
    case = {
        "name": name,
        "state": state,
        "question": spec,
        "max_len": max_len,
        "media": "audio" if spoken else ("images" if noul else None),
    }
    try:
        ids, markers = d1_prompt.encode(tokenizer, state, question, max_len, noul, spoken)
        case["ids"] = ids
        case["markers"] = markers
    except ValueError as error:
        case["error"] = str(error)
    return case


sequences = [
    sequence_case("text_choice", TICKET, team, 16384),
    sequence_case("text_bool_criteria", TICKET, truthy_bool, 16384),
    sequence_case("text_bool_yes_no", TICKET, described_bool, 16384),
    sequence_case("text_score_json_state", JSON_STATE, levels, 16384),
    sequence_case("text_choice_escape", JSON_STATE, plain_choice, 16384),
    sequence_case("text_long_state", LONG_STATE, team, 160),
    sequence_case("text_budget_failure", TICKET, too_many, 512),
    sequence_case("image_bool_default", "", on_sofa, 896, YES_NO),
    sequence_case("image_choice", "", count, 896, YES_NO),
    sequence_case("audio_choice", "Voice note from a user.", topic, 15360, YES_NO, True),
    sequence_case("audio_bool_null_state", {}, question_bool, 15360, YES_NO, True),
]

# Upstream's image layout and resize, pinned on the cats fixture and on
# synthetic sizes that take the tiled and the upscaled branches.
layouts = []
for width, height in [(640, 480), (1920, 1080), (100, 60), (3000, 400), (512, 512), (33, 2000)]:
    plan = d1_vision.layout(width, height)
    layouts.append(
        {
            "width": width,
            "height": height,
            "grid": list(plan["grid"]),
            "thumbnail": list(plan["thumbnail"]),
            "tiled": plan["tiled"],
        }
    )
pixels = np.asarray(cats)
resized = d1_vision.resize(pixels, 224, 288)
small = d1_vision.resize(pixels[:37, :53], 64, 96)
resize_checks = {
    "cats_224x288_sum": int(resized.astype(np.int64).sum()),
    "cats_224x288_first_row": resized[0, :8].reshape(-1).tolist(),
    "cats_224x288_center": resized[112, 140:144].reshape(-1).tolist(),
    "crop_upscale_64x96_sum": int(small.astype(np.int64).sum()),
    "crop_upscale_64x96_first_row": small[0, :8].reshape(-1).tolist(),
}

# Upstream's log-mel features of the speech clip at a few frames, so the
# front end is pinned below the saturated speech answers.
from mlx_vlm.models.d1_omni.audio import waveform as d1_waveform

mel, _, _ = model.audio.frontend([d1_waveform(speech)])
mel = np.array(mel[0].astype(mx.float32))
speech_mel = {
    "frames": int(mel.shape[0]),
    "rows": {str(t): mel[t].tolist() for t in (0, 100, 500, 1042)},
}

image_prefix = model.vision([cats])
audio_prefix = model.audio(speech)[0]
mx.eval(image_prefix, audio_prefix)
prefixes = {
    "cats": {
        "length": int(image_prefix.shape[0]),
        "mean_abs": float(mx.abs(image_prefix).mean().item()),
        "first": image_prefix[0, :4].tolist(),
    },
    "speech": {
        "length": int(audio_prefix.shape[0]),
        "mean_abs": float(mx.abs(audio_prefix).mean().item()),
        "first": audio_prefix[0, :4].tolist(),
    },
}
if dump_dir is not None:
    dump_dir.mkdir(parents=True, exist_ok=True)
    np.save(dump_dir / "image_prefix.npy", np.array(image_prefix.astype(mx.float32)))
    np.save(dump_dir / "audio_prefix.npy", np.array(audio_prefix.astype(mx.float32)))
    np.save(dump_dir / "speech_waveform.npy", np.array(speech))

requests = [
    {
        "name": "readme_text",
        "state": TICKET,
        "questions": {"refund": refund, "team": team, "urgency": urgency},
        "media": None,
    },
    {
        "name": "mixed_text",
        "state": JSON_STATE,
        "questions": {
            "money": truthy_bool,
            "angry": described_bool,
            "line": many,
            "satisfaction": levels,
            "escape": plain_choice,
        },
        "media": None,
    },
    {
        "name": "cats_image",
        "state": None,
        "questions": {"cats": count, "sofa": on_sofa},
        "media": "images",
    },
    {
        "name": "speech_audio",
        "state": "Voice note from a user.",
        "questions": {"topic": topic, "question": question_bool},
        "media": "audio",
    },
    {
        "name": "speech_audio_null_state",
        "state": None,
        "questions": {"topic": topic},
        "media": "audio",
    },
]
for request in requests:
    kwargs = {}
    if request["media"] == "images":
        kwargs["images"] = [cats]
    elif request["media"] == "audio":
        kwargs["audio"] = speech
    request["expected"] = predict(
        model, processor, request["state"], request["questions"], **kwargs
    )
    request["expected"].pop("model", None)
    # The unrounded distributions in option order, so the parity tests can
    # measure gaps below the answers' four places.
    parsed = [d1_prompt.as_question(dict(q, type="noul" if q["type"] == "bool" else q["type"]))
              for q in request["questions"].values()]
    [(raw, read)] = model.probabilities(
        tokenizer,
        [(request["state"], parsed, kwargs.get("images"), kwargs.get("audio"))],
    )
    request["raw_probabilities"] = dict(zip(request["questions"], raw))

try:
    predict(model, processor, None, {"cats": count}, images=[cats], audio=speech)
    exclusivity = None
except ValueError as error:
    exclusivity = str(error)

fixture = {
    "generator": "mlx-vlm 0.8.1 mlx_vlm.models.d1_omni (prompt.encode, vision.layout, "
    "vision.resize and mlx_vlm.decision.predict)",
    "backend": str(mx.default_device()),
    "dtype": str(model.encoder.embedding_norm.weight.dtype),
    "checkpoint": "LiquidAI/d1-omni-600M",
    "special_ids": {
        "bos": tokenizer.bos_token_id,
        "pad": tokenizer.pad_token_id,
        **{name: tokenizer.convert_tokens_to_ids(text) for name, text in d1_prompt.DELIM.items()},
        "mask": tokenizer.convert_tokens_to_ids(d1_prompt.MARKER),
    },
    "sequences": sequences,
    "layouts": layouts,
    "resize": resize_checks,
    "prefixes": prefixes,
    "speech_mel": speech_mel,
    "requests": requests,
    "exclusivity_error": exclusivity,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(fixture, f, ensure_ascii=False, indent=1)
    f.write("\n")
print(json.dumps({r["name"]: r["expected"] for r in requests}, ensure_ascii=False, indent=1))
print(json.dumps(prefixes, indent=1))
