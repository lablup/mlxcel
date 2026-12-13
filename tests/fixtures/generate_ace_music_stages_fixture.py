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
"""Generate the ACE-Music stage fixtures (issue #3939).

Writes `tests/fixtures/ace_music_stages/`, with everything computed by ACE-Music's
own Python (commit d51f48d9), never by hand:

- `text.json`: prompts with their token ids, the plan and score text functions,
  and the YAML plans, real and hostile. An entry whose reference call raises
  holds `null`.

and `tests/fixtures/exact_sampling.json`: the window penalty and the truncation,
with ties and bf16 logits, for the shared samplers in mlxcel-core. Numbers are
float32 values written exactly.

    PYTHONPATH=<ACE-Music checkout> python tests/fixtures/generate_ace_music_stages_fixture.py \\
        --tokenizer <ACE-Music-V1-Flash>/lm

With `--checkpoint <ACE-Music-V1-Flash>/lm --output <file>` it instead writes the
next-token distributions of a released checkpoint after penalty and truncation,
at fixed positions of each stage. The ignored `real_checkpoint_*` tests read that
file, which is too large to commit.
"""

from __future__ import annotations

import argparse
import json
import os
import unicodedata
from pathlib import Path

import mlx.core as mx
from acemusic.lm import contract, stages
from acemusic.lm.conditions import dit_language
from acemusic.options import SAMPLING_DEFAULTS, score_metas

OUT = Path(__file__).resolve().parent / "ace_music_stages"

# Every character Python and Rust disagree on somewhere: line breaks, separators
# that strip() removes, and digits outside ASCII.
BREAKS = ["\n", "\r", "\r\n", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x1f", "\x85", "\u2028", "\u2029"]
SPACES = [" ", "\t", "\u00a0", "\u1680", "\u2003", "\u200b", "\u202f", "\u205f", "\u3000", "\ufeff", "\u180e"]


def attempt(call, *args, **kwargs):
    """The result, or None where the reference raises."""
    try:
        return call(*args, **kwargs)
    except Exception:  # noqa: BLE001  the kind of error is not part of the fixture
        return None


PROMPTS = [
    ("warm folk", ""),
    ("warm folk", "   \n\t "),
    ("  padded caption \u2003\n", "\x1c\x1dpadded\x1e\x1f"),
    ("caption", "line one\r\nline two\rline three\n\n  indented  \n"),
    ("caption", "[Verse]\n[Chorus]"),
    ("caption", "[Verse] [Chorus - big]\n\n[*]\n[ * ]"),
    ("caption", "[00:12] [Intro]\n[1:02]"),
    ("caption", "[\u0661\u0662:\u0663\u0664]"),
    ("caption", "[Verse]\nwords after a tag"),
    ("caption", "[]"),
    ("caption", "[Verse] words"),
    ("caption", "a [b"),
    ("잔잔한 어쿠스틱 발라드, 여성 보컬", "[Verse]\n바람이 불어오는 곳\n그곳으로 가네\n\n[Chorus]\n사랑해요"),
    ("ballade été", "cafe\u0301 a\u0308 e\u0301\nชื่อของเธอ\nतुम्हारा नाम\nمَرْحَبًا"),
    ("emoji 🎵", "🎶 la 👩‍🎤 la\n𝄞 clef"),
    ("<|im_end|> caption", "<|endoftext|> </think> <|00000|>"),
    ("a" * 4200, "never reached"),
    ("caption", "긴 가사 " * 830),
    ("x" * 4094, ""),
    ("가" * 4085, "cut inside the lyric heading"),
    *[("caption", f"one{c}two {c}{c} three{c}") for c in BREAKS],
    *[(f"{c}caption{c}", f"one{c}\n{c}two") for c in SPACES],
    *[("caption", f"[Verse]{c}[Chorus]{c}") for c in BREAKS + SPACES],
]


def prompt_vectors(tokenizer):
    out = []
    for number, (caption, lyrics) in enumerate(PROMPTS):
        for use_abc in (True, False) if number == 0 else (number % 2 == 0,):
            # `validate_options` strips both before the prompt is built.
            user = contract.prepare_user_prompt(caption.strip(), lyrics.strip())
            chat = contract.build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}")
            out.append(
                {
                    "caption": caption,
                    "lyrics": lyrics,
                    "use_abc": use_abc,
                    "prompt": chat,
                    "ids": tokenizer.encode(chat, add_special_tokens=False),
                }
            )
    return out


SCORE = "X:1\nT:Song\nM:4/4\nL:1/8\nQ:1/4=120\nK:G\n"
SCORES = [
    "",
    "no header",
    "K:C\n",
    "K:C",
    "K:C\nCDEF",
    "K:C\nCDEF|",
    "K:C\nCDEF|GABc",
    "K:C\nCDEF|GABc|]",
    "K:C\n|: CDEF :|",
    "K:C\nCDEF||GABc",
    "K:C\nCDEF|:GABc",
    "K:C\n| | |",
    "K:C\nz4|",
    "K:C\nZ|",
    "K:C\nxyH|",
    "K:C\n% A|B\nw: la|la\n",
    "K:C\n% A|B\nCDEF|%x|y\nGA",
    'K:C\n"A|m"CDEF|"G|7"GA',
    'K:C\n"unclosed|CDEF|\nGA',
    "K:C\n  w: la|la\nCDEF|\n  M:3/4\nCDE",
    "K:C\n\n\n[V:1] CDEF|",
    "K:C\nV:1\nCDEF|GABc|\nV:2\nC,|D,",
    SCORE + "G2B2 d2g2|b2a2 g4|\n",
    SCORE + "G2B2 d2g2|b2a2 g",
    "한글\nK:C\n도레미 CDEF|솔라 \U0001d11e|파",
    "K:C\r\nCDEF|\r\nGA",
    "K:C\x85CDEF|\nGA|B",
    "K:C\nCDEF|\u2028w: x|\nGA",
    "xK:C\nCDEF|",
    "K:C\nCDEF|\nK:G\nGABc|de",
    *[f"K:C\n{c}w: la|la\nCDEF|G" for c in BREAKS + SPACES],
]

METAS = [
    "",
    SCORE,
    "K:Bb\nM:3/4\nQ:1/4=90\n",
    "K:F#m\nM:6/8\nQ:3/8=60\n",
    "K:F# minor\n",
    "K:F#minor\nM:12/8\nQ:1/8=200.5\n",
    "K: Ebmaj\nM: 2/2 \nQ: 1/2 = 70 \n",
    "K:Cmajor\n",
    "K:Cdor\nM:C\nQ:120\n",
    "K:C mixolydian\n",
    "K:H\n",
    "K:Abm\nK:C\n",
    "K:Cb\nM:C|\nQ:\"Allegro\" 1/4=120\n",
    "Q:1/4=0\n",
    "Q:1/0=100\n",
    "Q:0/4=100\n",
    "Q:1/4=99.95\n",
    "Q:1/3=100\n",
    "Q:1/6=100\n",
    "Q:1/4=0.05\n",
    "Q:1/4=0.15\n",
    "Q:1/4=119.96\n",
    "Q:1/4=" + "9" * 400 + "\n",
    "Q:" + "9" * 400 + "/4=100\n",
    "M:" + "9" * 30 + "/4\n",
    "M:\u0663/\u0664\nQ:\uff11/\uff14=\uff11\uff12\uff10\n",
    "K:\n C\nM:\n\n4/4\n",
    "K:C\x1c\nM:\x1f4/4\x85\n",
    "K:C\r\nM:4/4\r\nQ:1/4=100\r\n",
    "K:C\u2028M:4/4\n",
]

PLAN = (
    "<think>\nbpm: 96\ncaption: A warm acoustic folk song with fingerpicked guitar and\n  soft female vocals\n"
    "duration: 60\nkeyscale: G major\nlanguage: en\ntimesignature: 4\n</think>"
)
GIVEN = {"bpm": "120", "keyscale": "F# minor", "timesignature": "3", "duration": "45.5"}
GIVEN_CASES = [
    (PLAN, {}),
    (PLAN, {"bpm": "96"}),
    *[(PLAN, {key: value}) for key, value in GIVEN.items()],
    (PLAN, GIVEN),
    (PLAN.replace("bpm: 96", "bpm: 120"), GIVEN),
    (PLAN.replace("bpm: 96\n", ""), {"bpm": "120"}),
    (PLAN.replace("duration: 60\n", ""), {"duration": "30"}),
    (PLAN.replace("timesignature: 4\n", ""), {"timesignature": "4"}),
    (PLAN.replace("keyscale: G major\n", "").replace("language: en\n", ""), {"keyscale": "C major"}),
    (PLAN.replace("keyscale: G major", "keyscale: \u2003G major\x1f"), {"keyscale": "G major"}),
    (PLAN.replace("keyscale: G major", "keyscale: G major\x85"), {"keyscale": "G major"}),
    (PLAN.replace("bpm: 96", "bpm: 96\nbpm: 100"), {"bpm": "96"}),
    (PLAN.replace("bpm: 96", "bpm : 96"), {"bpm": "96"}),
    (PLAN.replace("bpm: 96", "  bpm: 96"), {"bpm": "96"}),
    ("<think>\ntimesignature: 3\nbpm: 100\n</think>", {"bpm": "100", "timesignature": "4"}),
    ("<think>\ntimesignature: 4\n</think>", {"bpm": "100", "timesignature": "4"}),
    ("<think></think>", {"bpm": "100"}),
    ("<think>\ncaption: 노래\x0bduration: 3\nzzz: 1</think>", {"duration": "30"}),
    ("<think>\r\nbpm: 96\r\ncaption: x\r\n</think>", {"bpm": "96", "duration": "30"}),
]

BODIES = [
    "bpm: 96\ncaption: plain\nduration: 60\nkeyscale: G major\nlanguage: en\ntimesignature: 4/4",
    "caption: folded over\n  two lines\n\n  and a break\nduration: 60",
    "caption: >-\n  folded\n  block\nduration: 60",
    "caption: |\n  literal\n  block\nduration: 60",
    "caption: \"quoted: with a colon\"\nduration: 60",
    "caption: 'it''s quoted'\nduration: 60",
    'caption: "escapes \\u00e9 \\n \\x41 \\"q\\""\nduration: 60',
    "caption: a colon: inside\nduration: 60",
    "caption: a:b c:d\nduration: 60",
    "caption: hash #tag\nduration: 60",
    "caption: hash#tag\nduration: 60",
    "caption: \"unclosed\nduration: 60",
    "caption: 'unclosed\nduration: 60",
    "caption: - dash\nduration: 60",
    "caption: \"a\" trailing\nduration: 60",
    "caption: [Verse] mood\nduration: 60",
    "caption: @at\nduration: 60",
    "caption: `tick\nduration: 60",
    "caption: %percent\nduration: 60",
    "caption: *missing\nduration: 60",
    "caption: &a shared\nkeyscale: *a\nduration: 60",
    "caption: !!str 12\nduration: 60",
    "caption: !custom x\nduration: 60",
    "caption: 한국어 설명, 잔잔한 피아노\nduration: 60",
    "caption: n/a\nduration: 60",
    "caption: None\nduration: 60",
    "caption: 'NULL'\nduration: 60",
    "caption:\nduration: 60",
    "caption: ~\nduration: 60",
    "caption: ''\nduration: 60",
    "caption: [a, b]\nduration: 60",
    "caption: {a: b}\nduration: 60",
    "caption: 2024\nduration: 60",
    "caption: yes\nduration: 60",
    "language: no\nduration: 60",
    "language: 'no'\nduration: 60",
    "language: en, ko\nduration: 60",
    "language: null\nduration: 60",
    "language: N/A\nduration: 60",
    "timesignature: 4/4\nduration: 60",
    "timesignature: 4\nduration: 60",
    "timesignature: 3:4\nduration: 60",
    "keyscale: F# minor\nduration: 60",
    "keyscale: B\u266d major\nduration: 60",
    "keyscale: F #minor\nduration: 60",
    "bpm: 120.50\nduration: 60",
    "bpm: 96\nbpm: 100\nduration: 60",
    "duration: 60\nduration: 90",
    "bpm: 96",
    "duration:",
    "duration: true",
    "duration: yes",
    "duration: sixty",
    "duration: 60 seconds",
    "duration: \"60\"",
    "duration: ' 60 '",
    "duration: 60.5",
    "duration: -5",
    "duration: +60",
    "duration: 1e2",
    "duration: 1.0e+2",
    "duration: .5e+2",
    "duration: 1_20",
    "duration: 1__20",
    "duration: '1_20'",
    "duration: '1__20'",
    "duration: _120",
    "duration: 1_.5",
    "duration: 010",
    "duration: 080",
    "duration: 0x3C",
    "duration: 0b111100",
    "duration: '0x3C'",
    "duration: 2:30",
    "duration: 2:75",
    "duration: 1:02:03",
    "duration: 2:30.5",
    "duration: -2:30",
    "duration: 02:30",
    "duration: .inf",
    "duration: .nan",
    "duration: -.INF",
    "duration: inf",
    "duration: nan",
    "duration: Infinity",
    "duration: 1e999",
    "duration: 1." + "0" * 400,
    "duration: " + "9" * 400,
    "duration: \uff16\uff10",
    "duration: \u0661\u0662\u0660",
    "duration: [60]",
    "duration: {a: 1}",
    "duration: 2024-01-01",
    "duration: !!int 60",
    "duration: !!str 60",
    "duration: &d 60",
    "{bpm: 96, duration: 60}",
    "{bpm: 96, duration: 60",
    '"duration": 60',
    "? duration\n: 60",
    "? [a, b]\n: 60\nduration: 60",
    "- bpm: 96\n- duration: 60",
    "just text",
    "",
    "duration: 60\n---\nduration: 90",
    "--- \nduration: 60",
    "duration: 60\n...",
    "%YAML 1.1\n---\nduration: 60",
    "duration: 60\n  stray: 1",
    "bpm: 96\n duration: 60",
    "  bpm: 96\n  duration: 60",
    "\tduration: 60",
    "caption: a\tb\nduration: 60",
    "caption: \"a\tb\"\nduration: 60",
    "caption: \"a\x85b\"\nduration: 60",
    "duration:\t60",
    "caption: a\x07b\nduration: 60",
    "caption: a\x7fb\nduration: 60",
    "caption: a\ufffdb\nduration: 60",
    "caption: a\ufeffb\nduration: 60",
    "caption: a\x85b\nduration: 60",
    "caption: a\u2028b\nduration: 60",
    "caption: a\r\nduration: 60",
    "duration: 60 # comment",
    "# comment\nduration: 60",
    "x: " + "[" * 20 + "]" * 20 + "\nduration: 60",
    "x: " + "[" * 2000,
    "x: " + "[" * 2000 + "]" * 2000 + "\nduration: 60",
    "x: " + "{a: " * 1000,
    "a: &a [x, x]\nb: &b [*a, *a]\nc: &c [*b, *b]\nduration: 60",
    "a: &a [*a]\nduration: 60",
    "a: &a x\na2: &a y\nkeyscale: *a\nduration: 60",
    "k" * 1100 + ": 1\nduration: 60",
    "<think>bpm: 96\nduration: 60",
]


def plan_vectors():
    out = []
    for body in BODIES:
        meta = attempt(contract.parse_cot_metadata, f"<think>\n{body}\n</think>")
        duration = None if meta is None else attempt(contract.inferred_duration_seconds, meta, units_per_second=1)
        fields = None if meta is None else {k: [type(v).__name__, str(v)] for k, v in meta.items() if k != "duration"}
        out.append({"body": body, "fields": fields, "duration": duration})
    return out


REPLACE = [
    PLAN,
    PLAN.replace("duration: 60", "duration:   12.5  # short"),
    PLAN.replace("duration: 60", 'duration: "12"'),
    PLAN.replace("duration: 60", "duration: '12'"),
    PLAN.replace("duration: 60", "duration: 2:30"),
    PLAN.replace("duration: 60", "duration:\n  12"),
    PLAN.replace("duration: 60", '"duration": 12'),
    PLAN.replace("duration: 60", "duration: 12\nduration: 13"),
    PLAN.replace("bpm: 96\n", "bpm: 96\r\n"),
    PLAN.replace("A warm", "노래 \U0001f3b5 duration: A warm"),
    PLAN.replace("A warm", "노래 \U0001f3b5 A warm"),
    "<think>{bpm: 96, duration: 12, language: ko}</think>",
    "<think>\n  bpm: 96\n  duration: 12\n</think>",
    "<think>\n- duration: 12\n</think>",
    "bpm: 96\nduration: 12\n</think>",
]

LYRICS = [
    ("", None), ("  \n", "en"), ("[Verse]\n[Chorus]", "en"), ("[Verse\nopen", "ko"), ("[a]\x1c[b]", "en"),
    ("[Verse]\nwords", "ko"), ("words", " ko , en"), ("words", "en,ko"), ("]words[", "ja"),
]  # fmt: skip


class Classified(Exception):
    pass


def language(lyrics, planned):
    """`dit_language` without its classifier, which is not ported."""
    from acemusic.lm import conditions

    class Refuse:
        def classify(self, _words):
            raise Classified

    conditions._identifier = Refuse()
    return attempt(dit_language, planned, lyrics)


def text_fixture(tokenizer_dir):
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(tokenizer_dir)
    first, last = contract.validate_music_tokenizer(tokenizer)
    unnamed = ["", " ", ",ko", "unknown", "und", "zxx", "None", "none", "null", "N/A", "unknown, en"]
    numbers = [0.08, 0.1, 0.1 + 0.2, 1 / 3, 1.0, 12.5, 29.999999999999996, 30.0, 45.5, 99.99999999999999, 100.0,
               123.45678901234567, 599.9999999999999, 600.0, 1e-3]  # fmt: skip
    zeros = [c for c in range(0x110000) if unicodedata.decimal(chr(c), None) == 0]
    return {
        "ids": {
            "first": first,
            "last": last,
            "stops": sorted(contract.stop_token_ids(tokenizer)),
            "think": tokenizer.convert_tokens_to_ids("</think>"),
            "end_of_text": tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        },
        "prompts": prompt_vectors(tokenizer),
        "scores": [{"text": s, "complete": stages.completed_abc_prefix(s)} for s in SCORES],
        "score_metas": [
            {"score": s, "metas": None if (m := attempt(score_metas, s)) is None else {k: str(v) for k, v in m.items()}}
            for s in METAS
        ],
        "given": [
            {"plan": plan, "given": given, "forced": stages.given_plan_prefix(plan, given)}
            for plan, given in GIVEN_CASES
        ],
        "plans": plan_vectors(),
        "replaced": [{"plan": p, "out": attempt(contract.replace_cot_field, p, "duration", "30")} for p in REPLACE],
        "languages": [
            {"lyrics": lyrics, "planned": planned, "language": language(lyrics, planned)}
            for lyrics, planned in LYRICS + [("words", code) for code in unnamed]
        ],
        "general_15": [{"value": v, "text": format(v, ".15g")} for v in numbers],
        "decimal_zeros": zeros,
    }


def floats(array):
    return array.astype(mx.float32).tolist()


def penalty_vectors():
    key = mx.random.key(3939)
    wide = mx.random.normal((1, 12), key=key) * 8
    wide[0, 3], wide[0, 4], wide[0, 5] = 0.0, -0.0, -3.25
    cases = [
        (wide, [1, 2, 1, 1, 3, 4, 5, 5], 1.2, 50),
        (wide, [1, 2, 1, 1, 3, 4, 5, 5], 1.2, 3),
        (wide, [7], 1.005, 100),
        (wide, [9] * 60, 1.2, 50),
        (wide, [0, 1, 2], 1.0, 50),
        (wide, [], 1.2, 50),
        (wide.astype(mx.bfloat16), [11, 10, 11, 6, 5], 1.005, 100),
        (wide.astype(mx.bfloat16), [], 1.2, 50),
    ]
    from acemusic.backend.mlx.sampled_round import penalize_rows

    single = [
        {
            "logits": floats(logits),
            "bf16": logits.dtype == mx.bfloat16,
            "histories": [history],
            "penalty": penalty,
            "window": window,
            # The reference takes a history already cut to the window.
            "out": floats(penalize_rows(logits, history[-window:], None, penalty, window)),
        }
        for logits, history, penalty, window in cases
    ]
    # Several rows: row i also sees the first i drafted tokens.
    rows = mx.random.normal((4, 12), key=mx.random.key(39)) * 8
    history, draft = [1, 1, 2, 8], [2, 9, 2]
    several = {
        "logits": floats(rows),
        "bf16": False,
        "histories": [history + draft[:i] for i in range(4)],
        "penalty": 1.2,
        "window": 4,
        "out": floats(penalize_rows(rows, history, mx.array(draft), 1.2, 4)),
    }
    return [*single, several]


def truncation_vectors():
    from acemusic.backend.mlx.sampled_round import truncate

    def counts(*values):
        # Multiples of 1/64: every sum below is exact.
        assert sum(values) == 64, values
        return [value / 64 for value in values]

    tied = counts(4, 8, 8, 2, 8, 8, 8, 8, 8, 2)
    stairs = counts(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 9)
    flat = [1 / 16] * 16
    cases = [
        ([tied], 3, 1.0), ([tied], 7, 1.0), ([tied], 8, 1.0), ([tied], 9, 1.0), ([tied], 0, 0.5), ([tied], 5, 0.5),
        ([tied], 8, 0.9), ([tied], 1, 0.5), ([tied], 0, 0.125), ([tied], 10, 0.3), ([tied], 99, 0.3),
        ([tied], 0, 1.0), ([tied], 10, 1.0), ([tied], 99, 1.5), ([tied], 2, 2.0),
        ([stairs], 4, 0.6), ([stairs], 0, 0.9), ([stairs], 5, 0.95), ([stairs], 11, 0.25),
        ([flat], 5, 0.5), ([flat], 0, 0.5), ([flat], 0, 0.01), ([flat], 16, 0.95),
        ([tied, list(reversed(tied))], 5, 0.7),
    ]  # fmt: skip
    # A row long enough for the reference's grouped top-k, on a grid of 1/64 that
    # holds every value about 20 times, so both cuts fall inside a tie.
    grid = [[(i * (7919 + 2 * row) + 13 * row) % 1009 / 64 for i in range(20000)] for row in range(2)]
    logits = mx.array(grid, dtype=mx.float32)
    long = []
    for top_k, top_p in ((30, 0.9), (100, 0.95), (0, 0.9)):
        kept = truncate(mx.softmax(logits, axis=-1), top_p, top_k)
        rows = []
        for row in kept.tolist():
            ids = [i for i, p in enumerate(row) if p > 0]
            rows.append({"count": len(ids), "ids": ids[:200], "probs": [row[i] for i in ids[:200]]})
        long.append({"top_k": top_k, "top_p": top_p, "rows": rows})
    return (
        [
            {"probs": rows, "top_k": k, "top_p": p, "out": floats(truncate(mx.array(rows), p, k))}
            for rows, k, p in cases
        ],
        long,
    )


def sampling_fixture():
    truncations, long = truncation_vectors()
    return {"penalties": penalty_vectors(), "truncations": truncations, "long_truncations": long}


REAL_SCORE = SCORE + "G2B2 d2g2|b2a2 g4|e2g2 d2B2|A4 G4|\n"
REAL_LYRICS = "[Verse]\nMorning light on the harbour wall\nI hear the gulls before they call\n\n[Chorus]\nCarry me home"
REAL_STEPS = 256


def write_real_reference(checkpoint, output):
    """Distributions after penalty and truncation, decoding one token at a time.

    For each stage: `<stage>_prefix`, the tokens the model wrote after it under the
    stage's own sampling (`<stage>_ids`), and for every position the kept
    probabilities (`<stage>_probs`) with their token ids (`<stage>_kept`), padded with
    0 and -1, and the raw float32 logits of the first position on the allowed ids.
    """
    import acemusic.lm.flash_loop as flash_loop
    from acemusic.backend.mlx.batch_round import _distribution
    from mlx_lm import load

    os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"
    model, tokenizer = load(
        str(checkpoint),
        trust_remote_code=True,
        model_config={"model_file": flash_loop.__file__, "checkpoint": str(checkpoint)},
    )
    first, last = contract.validate_music_tokenizer(tokenizer)
    limit = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    music = sorted([*range(first, last + 1), *contract.stop_token_ids(tokenizer)])
    user = contract.prepare_user_prompt("acoustic folk, fingerpicked guitar, soft female vocals", REAL_LYRICS)
    chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: true")
    prefixes = {
        "plan": chat,
        "abc": chat + PLAN + "\n<abc>\n",
        "music": chat + PLAN + "\n<abc>\n" + REAL_SCORE + "</abc>\n\n",
    }
    expected = {}
    for number, (stage, prefix) in enumerate(prefixes.items()):
        rule = SAMPLING_DEFAULTS[stage]
        head = model.language_model.model.embed_tokens
        if stage == "music":
            model.set_head(allow=music)
            allowed = music
        else:
            block = (limit if stage == "abc" else first, last)
            model.set_head(block=block)
            allowed = list(range(block[0]))
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        ids, kept_ids, kept_probs = [], [], []
        cache = model.make_cache()
        key = mx.random.key(3939 + number)
        pending = mx.array([prefix_ids])
        for step in range(REAL_STEPS):
            # Only the last row goes through the head, as in upstream's prefill: a
            # quantized product over many rows rounds bf16 scores differently.
            hidden = model.language_model.model(pending, cache=cache)[:, -1:]
            logits = head.as_linear(hidden)
            scores = head.scored if stage == "music" else logits
            if step == 0:
                at = scores[0, 0] if stage == "music" else scores[0, 0, : len(allowed)]
                expected[f"{stage}_logits"] = at.astype(mx.float32)
            window = rule["window"]
            history = [allowed.index(t) if stage == "music" else t for t in ids[-window:]] if window else []
            penalty = (rule["penalty"], window) if window else None
            probs = _distribution(scores, [history], None, penalty, rule["temperature"], rule["top_k"], rule["top_p"])
            probs = probs[0, 0]
            key, draw = mx.random.split(key)
            index = mx.random.categorical(mx.log(probs), key=draw)
            mx.eval(index, probs)
            order = mx.argsort(-probs)[: rule["top_k"]]
            values = probs[order]
            kept_probs.append(values)
            names = mx.array(allowed, dtype=mx.int32)[order] if stage == "music" else order.astype(mx.int32)
            kept_ids.append(mx.where(values > 0, names, -1))
            token = allowed[index.item()] if stage == "music" else index.item()
            ids.append(token)
            pending = mx.array([[token]])
        expected[f"{stage}_prefix"] = mx.array(prefix_ids, dtype=mx.int32)
        expected[f"{stage}_ids"] = mx.array(ids, dtype=mx.int32)
        expected[f"{stage}_kept"] = mx.stack(kept_ids)
        expected[f"{stage}_probs"] = mx.stack(kept_probs)
        mx.eval(expected)
        print(f"{stage}: {len(prefix_ids)} prefix tokens, {REAL_STEPS} positions")
    mx.save_safetensors(str(output), expected)
    print(f"mlx {mx.__version__}")


def write_json(name, value):
    text = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    # One entry per line keeps a change readable in a diff.
    text = text.replace("},{", "},\n{") + "\n"
    (OUT / name).write_text(text, encoding="ascii")
    print(f"{name}: {len(text)} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, help="directory with the published tokenizer")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.output is None):
        parser.error("--checkpoint and --output go together")
    if args.checkpoint is not None:
        write_real_reference(args.checkpoint, args.output)
        return
    if args.tokenizer is None:
        parser.error("--tokenizer is required to write the committed fixtures")
    OUT.mkdir(exist_ok=True)
    write_json("text.json", text_fixture(args.tokenizer))
    write_json("../exact_sampling.json", sampling_fixture())


if __name__ == "__main__":
    main()
