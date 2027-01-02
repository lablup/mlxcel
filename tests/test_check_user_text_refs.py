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
"""Coverage for scripts/ci/check_user_text_refs.py."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts/ci/check_user_text_refs.py"


def check(source: str, name: str = "src/lib.rs") -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        for path, text in ((name, source), ("src/other.rs", "")):
            target = Path(tmp) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", tmp],
            capture_output=True,
            text=True,
            check=False,
        )


class UserTextRefs(unittest.TestCase):
    def rejects(self, source: str, line: int) -> None:
        result = check(source)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(f"src/lib.rs:{line}:", result.stdout)

    def accepts(self, source: str, name: str = "src/lib.rs") -> None:
        result = check(source, name)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_string_literals(self):
        self.rejects('fn f() {\n    bail!("broken (issue #1234)");\n}\n', 2)
        self.rejects('fn f() {\n    warn!("first \\\n        second #77");\n}\n', 3)
        self.rejects('const A: &str = r#"see #1234"#;\n', 1)

    def test_clap_docs(self):
        self.rejects("#[derive(Args)]\nstruct A {\n    /// Speed (#1234).\n    a: u8,\n}\n", 3)
        self.rejects("/// Tune (#1234).\n#[derive(Debug, clap::Args)]\nstruct A {}\n", 1)
        self.rejects(
            '#[derive(Args)]\nstruct A {\n    #[arg(default_value = "}")]\n    a: u8,\n'
            "    /// Late (#1234).\n    b: u8,\n}\n",
            5,
        )

    def test_code_comments_and_plain_types_keep_references(self):
        self.accepts("// See #1234.\n/// Plain (#1234).\nstruct A { a: u8 }\n")
        self.accepts("#[derive(Args)]\nstruct A { a: u8 }\n/// After (#1234).\nfn f() {}\n")

    def test_numbers_that_are_not_references(self):
        self.accepts('const A: &str = "image #1, &#8217;, #ffffff, a#123";\n')

    def test_tests_are_skipped(self):
        self.accepts('#[cfg(test)]\nmod tests {\n    const A: &str = "#1234";\n}\n')
        self.accepts('const A: &str = "#1234";\n', "src/a_tests.rs")


if __name__ == "__main__":
    unittest.main()
