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
"""Reject issue and PR numbers in the text mlxcel shows to its users.

A tracker number means nothing to someone reading ``--help``, an error, a log
line or the ``/metrics`` descriptions, so that text has to say it in words.
Comments keep their references. Checked outside tests:

- every string literal under ``src/**/*.rs``, and every one in the C++, CUDA,
  HIP and Metal sources except raw strings, which hold kernel source;
- every doc comment inside a clap ``Parser``/``Args``/``Subcommand``/
  ``ValueEnum`` type, because clap prints it as help;
- the WebUI string catalog, which ``verify-webui-contract`` keeps equal to the
  text in ``webui/src``.

Usage: scripts/ci/check_user_text_refs.py [--root DIR]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Literals no user of a released binary sees. Path to reason.
ALLOWLIST = {
    "src/lib/mlxcel-core/build.rs": "build-script output",
    "src/lib/mlxcel-core/src/cache/delegated_parity_diag.rs": "test diagnostics",
    "src/lib/mlxcel-xla/src/emitter/phi4_audio.rs": "comment in generated MLIR",
    "src/multimodal/host_preprocessor_molmo_diagnostics_support.rs": "test diagnostics",
}

WEBUI_STRINGS = "tests/fixtures/webui/strings.json"

# `#1` is ordinary numbering, `#111111` a color, `&#8217;` an HTML entity,
# `{:<#10}` a format spec and `page.md#12` a fragment.
REFERENCE = re.compile(
    r"(?<![&\w{:<>^/])(?<!color: )#[1-9]\d{1,4}\b"
    r"|(?<![\w/&])[A-Za-z][\w.-]+(?:/[\w.-]+)?#[1-9]\d{2,4}\b"
    r"|\b(?:[Ii]ssues?|[Ee]pics?|PRs?|[Pp]ull requests?)[\s\\]+[1-9]\d{1,4}\b"
    r"|/(?:issues|pull)/\d+"
)
RUST_TOKEN = re.compile(
    r"//[^\n]*|/\*.*?\*/"
    r'|b?r(#*)".*?"\1'
    r'|b?"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])'",
    re.S,
)
NATIVE_TOKEN = re.compile(
    r"//[^\n]*|/\*.*?\*/"
    r'|R"(\w*)\(.*?\)\1"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])'",
    re.S,
)
NATIVE_SUFFIXES = {".c", ".cc", ".cpp", ".cu", ".h", ".hip", ".hpp", ".metal", ".mm"}
CLAP_TYPE = re.compile(
    r"#\[derive\([^)]*\b\w*(?:Parser|Args|Subcommand|ValueEnum)\b[^)]*\)\]"
)
# Not `any(test, ...)`: that code can be in a release.
TEST_ITEM = re.compile(r"#\[cfg\((?:test|all\(\s*test\b[^\]]*)\)\]")
TEST_PATH = re.compile(
    r"(^|/)(tests?|examples|benches|testing|\w+_tests)(/|\.\w+$)|(^|/)tests?_"
    r"|_(tests?|test_support|harness)\.\w+$"
)
# These end at their block or `;`. Anything else, such as a field, an enum
# variant or a match arm, can also end at a comma.
ITEM = re.compile(
    r"\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:async|const|enum|extern|fn|impl|let|macro_rules|mod|static|struct|trait|type"
    r"|union|unsafe|use)\b"
)
PAIRS = {"(": ")", "[": "]", "{": "}"}


def tokenize(text: str, pattern: re.Pattern[str]) -> tuple[str, list[tuple[int, str]]]:
    """Return `text` with literals and comments blanked, and those tokens."""
    tokens = []

    def blank(match: re.Match[str]) -> str:
        tokens.append((match.start(), match.group(0)))
        return re.sub(r"[^\n]", " ", match.group(0))

    return pattern.sub(blank, text), tokens


def item_end(code: str, start: int) -> int:
    """End of the item, field or match arm whose text starts at `start`."""
    ends = "};" if ITEM.match(code, start) else "},;"
    depth = 0
    for mark in re.compile(r"[()\[\]{},;]").finditer(code, start):
        char = mark.group(0)
        if char in PAIRS:
            depth += 1
        elif char in PAIRS.values():
            depth -= 1
        if depth < 0:
            return mark.start()
        if depth == 0 and char in ends:
            return mark.end()
    return len(code)


def attributes_start(code: str, start: int) -> int:
    """Start of the attributes and doc comments directly above `start`."""
    while True:
        above = code[:start].rstrip()
        if not above.endswith("]"):
            return len(above)
        depth, at = 0, len(above)
        while at:
            at -= 1
            depth += {"]": 1, "[": -1}.get(above[at], 0)
            if depth == 0:
                break
        if above[at - 1 : at] != "#":
            return len(above)
        start = at - 1


def findings(text: str, native: bool = False) -> list[tuple[int, str]]:
    """Line number and text of every reference a user would see in `text`."""
    code, tokens = tokenize(text, NATIVE_TOKEN if native else RUST_TOKEN)
    skipped, clap = [], []
    if not native:
        for test in TEST_ITEM.finditer(code):
            skipped.append((test.start(), item_end(code, test.end())))
        for derive in CLAP_TYPE.finditer(code):
            clap.append(
                (attributes_start(code, derive.start()), item_end(code, derive.end()))
            )
    lines = text.split("\n")
    found = set()
    for start, token in tokens:
        if any(first <= start < last for first, last in skipped):
            continue
        if token.startswith(("///", "/**")):
            if not any(first <= start < last for first, last in clap):
                continue
        elif token.startswith(("//", "/*", 'R"')):
            continue
        for match in REFERENCE.finditer(token):
            found.add(text.count("\n", 0, start + match.start()) + 1)
    return [(number, lines[number - 1].strip()) for number in sorted(found)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[2])
    root = parser.parse_args().root
    errors, used, files = [], set(), 0
    for path in sorted((root / "src").rglob("*.*")):
        name = path.relative_to(root).as_posix()
        native = path.suffix in NATIVE_SUFFIXES
        if not (native or path.suffix == ".rs") or TEST_PATH.search(name):
            continue
        files += 1
        found = findings(path.read_text(encoding="utf-8", errors="replace"), native)
        if found and name in ALLOWLIST:
            used.add(name)
            continue
        errors += [f"{name}:{number}: {line}" for number, line in found]
    catalog = root / WEBUI_STRINGS
    if catalog.exists():
        for number, line in enumerate(catalog.read_text("utf-8").splitlines(), 1):
            if REFERENCE.search(line):
                errors.append(f"{WEBUI_STRINGS}:{number}: {line.strip()}")
    errors += [
        f"{name}: allowlisted, but it has no reference left; drop the entry"
        for name in ALLOWLIST
        if name not in used and (root / name).exists()
    ]
    if not files:
        errors.append(f"no source files under {root / 'src'}")
    if errors:
        print("Issue or PR numbers in user-facing text:", *errors, sep="\n  ")
        print("Say what the number stood for, or move it to a code comment.")
        return 1
    print(f"user-facing text: {files} files, no issue or PR numbers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
