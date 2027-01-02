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
Comments keep their references. Checked under ``src/**/*.rs``, outside tests:

- every string literal;
- every doc comment inside a clap ``Parser``/``Args``/``Subcommand``/
  ``ValueEnum`` type, because clap prints it as help.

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
    "src/lib/mlxcel-core/src/sampling.rs": "assertion in a #[cfg(test)] helper",
    "src/lib/mlxcel-xla/src/emitter/phi4_audio.rs": "comment in generated MLIR",
    "src/multimodal/host_preprocessor_molmo_diagnostics_support.rs": "test diagnostics",
}

# Two digits or more: `#1` is ordinary numbering. Not an HTML entity, a color
# or part of a URL fragment.
REFERENCE = re.compile(r"(?<![&\w{:])#\d{2,}\b")
TOKEN = re.compile(
    r"//[^\n]*|/\*.*?\*/"
    r'|b?r(#*)".*?"\1'
    r'|b?"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])'",
    re.S,
)
CLAP_TYPE = re.compile(
    r"derive\([^)]*\b\w*(?:Parser|Args|Subcommand|ValueEnum)\b[^)]*\)\]"
)
TEST_MODULE = re.compile(
    r"#\[cfg\((?:all\()?test\b[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*"
    r"(?:pub(?:\([^)]*\))? )?mod \w+ \{"
)
TEST_PATH = re.compile(
    r"(^|/)(tests?|examples|benches|\w+_tests)(/|\.rs$)|_tests?\.rs$|(^|/)test_"
)


def blank_code(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Return `text` with literals and comments blanked, and the literals."""
    literals = []

    def blank(match: re.Match[str]) -> str:
        token = match.group(0)
        if not token.startswith(("//", "/*")):
            literals.append((match.start(), token))
        return re.sub(r"[^\n]", " ", token)

    return TOKEN.sub(blank, text), literals


def findings(text: str) -> list[tuple[int, str]]:
    """Line number and text of every reference a user would see in `text`."""
    module = TEST_MODULE.search(text)
    text = text[: module.start()] if module else text
    code, literals = blank_code(text)
    found = []
    for start, literal in literals:
        for match in REFERENCE.finditer(literal):
            found.append((text.count("\n", 0, start + match.start()) + 1))
    lines = text.split("\n")
    for derive in CLAP_TYPE.finditer(code):
        depth = 0
        for brace in re.finditer(r"[{};]", code[derive.end() :]):
            if brace.group(0) == "{":
                depth += 1
            elif brace.group(0) == "}":
                depth -= 1
            if depth == 0:
                break
        else:
            continue
        # The type's own doc comment is help too; it can precede the derive.
        first = code.count("\n", 0, derive.start())
        while first and lines[first - 1].lstrip().startswith(("///", "#[")):
            first -= 1
        last = code.count("\n", 0, derive.end() + brace.end())
        for number in range(first, last + 1):
            line = lines[number].strip()
            if line.startswith("///") and REFERENCE.search(line):
                found.append(number + 1)
    return [(number, lines[number - 1].strip()) for number in sorted(set(found))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[2])
    root = parser.parse_args().root
    errors, used, files = [], set(), 0
    for path in sorted((root / "src").rglob("*.rs")):
        name = path.relative_to(root).as_posix()
        if TEST_PATH.search(name):
            continue
        files += 1
        found = findings(path.read_text(encoding="utf-8"))
        if found and name in ALLOWLIST:
            used.add(name)
            continue
        errors += [f"{name}:{number}: {line}" for number, line in found]
    errors += [
        f"{name}: allowlisted, but it has no reference left; drop the entry"
        for name in ALLOWLIST
        if name not in used and (root / name).exists()
    ]
    if not files:
        errors.append(f"no Rust files under {root / 'src'}")
    if errors:
        print("Issue or PR numbers in user-facing text:", *errors, sep="\n  ")
        print("Say what the number stood for, or move it to a code comment.")
        return 1
    print(f"user-facing text: {files} files, no issue or PR numbers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
