#!/usr/bin/env python3
"""Generate tests/fixtures/lille_tokenizer/transformers_ids.json (issue #3569).

The reference is transformers' GPT2Tokenizer built from the slow files of
Nikity/lille-130m-instruct (vocab.json + merges.txt + tokenizer_config.json),
which is what tests/gpt2_slow_tokenizer_parity.rs compares mlxcel against.
Pass a directory holding those files WITHOUT tokenizer.json, so transformers
cannot pick a fast export instead:

    python3 -I tests/fixtures/generate_lille_tokenizer_fixture.py <slow-dir>

Recorded with transformers 5.24.1 and tokenizers 0.23.3 (no torch needed).
"""

import json
import pathlib
import sys

import tokenizers
import transformers
from transformers import GPT2Tokenizer

PROMPTS = [
    "Hello",
    "Hello, world!",
    "<|user|>Hi there<|assistant|>",
    "naïve café 123",
    " Hello",
    "  two leading spaces",
    "trailing spaces   ",
    "tabs\tand\ttabs",
    "line one\nline two\n\nline four",
    "\n\nleading newlines",
    "CRLF\r\nline",
    "multiple     internal      spaces",
    "<|startoftext|>Once upon a time<|endoftext|>",
    "text<|endoftext|>more text",
    " <|user|> spaced special <|assistant|> ",
    "<|pad|><|pad|>",
    "Emoji 😀🎉 and CJK 中文字符 日本語 한국어",
    "Ünïcödé àccents: Ångström, Øre, façade",
    "Numbers 1234567890 and 3.14159 and 1,000,000",
    "Code: def f(x):\n    return x ** 2  # square",
    "I'm can't won't they're we've I'd you'll",
    "URL https://example.com/path?q=1&r=2",
    "Mixed nbsp em-space​zwsp",
    "Hello<|user|>",
    "",
    " ",
    "\n",
    "<|user|>What is the capital of France?<|assistant|>The capital of France is Paris.<|endoftext|>",
]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    slow_dir = pathlib.Path(sys.argv[1])
    if (slow_dir / "tokenizer.json").exists():
        sys.exit(f"{slow_dir} holds tokenizer.json; pass a slow-files-only view")
    tok = GPT2Tokenizer.from_pretrained(str(slow_dir))
    cases = []
    for prompt in PROMPTS:
        ids = tok.encode(prompt, add_special_tokens=False)
        cases.append(
            {
                "prompt": prompt,
                "ids": ids,
                "ids_with_specials": tok.encode(prompt, add_special_tokens=True),
                "decoded": tok.decode(ids, skip_special_tokens=False),
                "decoded_skip_special": tok.decode(ids, skip_special_tokens=True),
            }
        )
    out = {
        "source": "Nikity/lille-130m-instruct slow files via transformers GPT2Tokenizer",
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "cases": cases,
    }
    dest = pathlib.Path(__file__).resolve().parent / "lille_tokenizer" / "transformers_ids.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {dest}")


if __name__ == "__main__":
    main()
