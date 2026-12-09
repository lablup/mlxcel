#!/usr/bin/env python3
"""Regenerate tests/fixtures/qwen4_moe/tiktoken_reference.json (issue #3770).

Out-of-band tooling: nothing in mlxcel's request path runs Python.

Builds a tiktoken.Encoding from the checkpoint's tiktoken.model, the Qwen4
pat_str and the 276-slot control block (named from tokenizer_config.json's
added_tokens_decoder, else <|reserved_token_{id}|>), the same way
tokenization_qwen4.py does, without importing any checkpoint code.

Usage (Python with `tiktoken` installed; run isolated, never from inside the
checkpoint directory):

    python3 -I tests/fixtures/qwen4_moe/generate_tiktoken_reference.py \
        models/Qwen4-35B-A3B-oQ4e-mtp tests/fixtures/qwen4_moe/tiktoken_reference.json
"""

import hashlib
import json
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
RESERVED = 276

CORPUS = [
    "Hello, world! How are you doing today?",
    "I'm sure they'll say WE'RE fine, but it's DON'T and can't.",
    "The quick brown fox jumps over the lazy dog.\n",
    "안녕하세요, 반갑습니다. 오늘 날씨가 정말 좋네요!",
    "한국어와 English가 섞인 문장입니다: GPU 메모리 128GB.",
    "我们今天去公园散步，天气很好。",
    "日本語のテキストです。カタカナとひらがな、漢字を含みます。",
    "def merge(a, b):\n    if not a:\n        return b\n    return [x for x in a + b]\n",
    "fn main() {\n\tlet x: Vec<u32> = (0..10).collect();\n\tprintln!(\"{x:?}\");\n}\n",
    "1234567890 3.14159 -42 1e10 0x1F 2026-12-04",
    "Emoji: \U0001F600\U0001F389 \U0001F468\u200D\U0001F469\u200D\U0001F467 \U0001F1F0\U0001F1F7 \u2764\uFE0F",
    "spaces    and\ttabs\t\tmixed  \t  here",
    "line one\r\nline two\r\n\r\n   indented\n\n\nend   ",
    "   leading and trailing   ",
    "\n\n",
    " ",
    "e\u0301 cafe\u0301 n\u0303 a\u0308",
    "\u1112\u1161\u11ab\u1100\u1173\u11af",
    "\u0928\u092E\u0938\u094D\u0924\u0947 \u0926\u0941\u0928\u093F\u092F\u093E",
    "\u0645\u064E\u0631\u0652\u062D\u064E\u0628\u064B\u0627",
    "punctuation!!! ??? ... --- ''' \"\"\" ((()))",
    "URL: https://example.com/path?q=1&r=two#frag",
    "JSON {\"key\": [1, 2, {\"nested\": null}], \"ok\": true}",
    "Ünïcödé ß Ø Œ ﬁ ligature ＦＵＬＬＷＩＤＴＨ",
    "trailing newline after punctuation:\n\n- item\n- item2\r\n",
]

# Text that spells control tokens, encoded as data (disallowed_special=()).
DATA_WITH_CONTROL_SPELLINGS = [
    "Write a Python function to merge two sorted linked lists. <think>",
    "say <think> and </think> and <|im_end|><|im_start|>",
    "<tool_call>\n<function=f>\n</function>\n</tool_call>",
    "<|fim_prefix|>x<|fim_suffix|>y<|fim_middle|>",
    "<|reserved_token_248100|> <|endoftext|>",
]

# Scaffold text (allowed_special="all").
SCAFFOLD = [
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>system\n<tool_call>x</tool_call><|im_end|>",
    "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>",
    "<|reserved_token_248100|>",
]


def main() -> None:
    model_dir = Path(sys.argv[1])
    out = Path(sys.argv[2])
    vocab = model_dir / "tiktoken.model"
    ranks = load_tiktoken_bpe(str(vocab))
    config = json.loads((model_dir / "tokenizer_config.json").read_text())
    named = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
    base = len(ranks)
    specials = {
        named.get(i, f"<|reserved_token_{i}|>"): i for i in range(base, base + RESERVED)
    }
    enc = tiktoken.Encoding(
        name="tiktoken.model",
        pat_str=PAT_STR,
        mergeable_ranks=ranks,
        special_tokens=specials,
    )
    assert enc.n_vocab == 248320, enc.n_vocab
    sha = hashlib.sha256(vocab.read_bytes()).hexdigest()
    doc = {
        "_comment": (
            "Generated out-of-band by Python tiktoken "
            f"{tiktoken.__version__} from tiktoken.model (sha256 {sha}), the Qwen4 pat_str "
            "and the 276-slot control block by "
            "tests/fixtures/qwen4_moe/generate_tiktoken_reference.py; never hand-edit."
        ),
        "tiktoken_model_sha256": sha,
        "n_vocab": enc.n_vocab,
        "plain": [
            {"text": t, "ids": enc.encode(t, disallowed_special=())} for t in CORPUS
        ],
        "data_with_control_spellings": [
            {"text": t, "ids": enc.encode(t, disallowed_special=())}
            for t in DATA_WITH_CONTROL_SPELLINGS
        ],
        "scaffold": [
            {"text": t, "ids": enc.encode(t, allowed_special="all")} for t in SCAFFOLD
        ],
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
