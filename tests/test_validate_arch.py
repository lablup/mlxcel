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

"""Tests for the oracle selection of scripts/xla/validate_arch.sh (issue #4248).

``cargo`` and the oracle python are stubs, so no build, model or GPU is needed.

Run with:
    python3 -m unittest tests/test_validate_arch.py
"""

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "xla" / "validate_arch.sh"

# Logs the prefill chunk override and its arguments; the gate-1 example exits
# with $GATE1_EXIT.
CARGO = """#!/usr/bin/env bash
echo "chunk=${MLXCEL_XLA_MOE_PREFILL_CHUNK-unset} $*" >> "$CARGO_LOG"
case "$*" in *xla_oracle_check*) exit "${GATE1_EXIT:-0}" ;; esac
"""

# `-c import ...` succeeds; the oracle script writes an HF oracle to --out.
PYTHON = """#!/usr/bin/env bash
[ "$1" = "-c" ] && exit "${IMPORT_EXIT:-0}"
while [ $# -gt 0 ]; do
  [ "$1" = "--out" ] && printf '{"oracle_kind": "hf"}' > "$2"
  shift
done
"""


@unittest.skipIf(sys.platform == "win32", "needs bash and POSIX tools (scripts/xla/validate_arch.sh); the Linux python-tooling CI job runs it")
class ValidateArchTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        (self.root / "model").mkdir()
        self.log = self.root / "cargo.log"
        self.write_executable("bin/cargo", CARGO)
        self.python = self.write_executable("venv/python", PYTHON)

    def write_executable(self, name: str, text: str) -> pathlib.Path:
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
        return path

    def oracle(self, text: str) -> str:
        path = self.root / "oracle.json"
        path.write_text(text)
        return str(path)

    def run_gate(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        full = {k: v for k, v in os.environ.items() if not k.startswith("MLXCEL_")}
        full.update(
            PATH=f"{self.root / 'bin'}:{os.environ['PATH']}",
            CARGO_LOG=str(self.log),
            MLXCEL_ORACLE_PYTHON=str(self.python),
        )
        full.update(env)
        return subprocess.run(
            ["bash", str(SCRIPT), "--model", str(self.root / "model"), "--single-only", *args],
            env=full,
            capture_output=True,
            text=True,
            check=False,
        )

    def cargo_calls(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def assert_refused(self, result: subprocess.CompletedProcess, reason: str) -> None:
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(reason, result.stderr)
        self.assertEqual(self.cargo_calls(), "", "nothing is built first")

    def test_a_required_oracle_without_python_exits_before_any_build(self) -> None:
        missing = {"MLXCEL_ORACLE_PYTHON": "/nonexistent"}
        self.assert_refused(self.run_gate("--require-hf-oracle", **missing), "/nonexistent")
        by_env = self.run_gate(**missing, MLXCEL_REQUIRE_HF_ORACLE="1")
        self.assert_refused(by_env, "/nonexistent")

    def test_a_required_oracle_needs_transformers(self) -> None:
        result = self.run_gate("--require-hf-oracle", IMPORT_EXIT="1")
        self.assert_refused(result, "cannot import torch and transformers")

    def test_structural_only_needs_no_oracle(self) -> None:
        result = self.run_gate(
            "--require-hf-oracle", "--structural-only", MLXCEL_ORACLE_PYTHON="/nonexistent"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RESULT: PASS (structural only)", result.stdout)

    def test_a_prefill_chunk_override_reaches_only_the_execution_tiers(self) -> None:
        result = self.run_gate(MLXCEL_XLA_MOE_PREFILL_CHUNK="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        structural, *execution = self.cargo_calls().splitlines()
        self.assertIn("validation::tests", structural)
        self.assertTrue(structural.startswith("chunk=unset "), structural)
        self.assertTrue(execution)
        for call in execution:
            self.assertTrue(call.startswith("chunk=1 "), call)

    def test_a_reused_self_dump_does_not_satisfy_the_requirement(self) -> None:
        for text, kind in (('{"oracle_kind": "xla"}', "xla"), ("{}", "unknown")):
            result = self.run_gate("--require-hf-oracle", "--oracle", self.oracle(text))
            self.assert_refused(result, f"'{kind}'")

    def test_a_required_oracle_must_record_its_model_and_length(self) -> None:
        stream = '"oracle_kind": "hf", "prompt_ids": [2, 5], "ref_token_ids": [3]'
        for fields in (
            "",
            ', "model_name": "model"',
            ', "token_count": 40',
            ', "model_name": null, "token_count": 40',
        ):
            path = self.oracle(f"{{{stream}{fields}}}")
            result = self.run_gate("--require-hf-oracle", "--oracle", path)
            self.assert_refused(result, "does not record its model_name and token_count")
        # Without the flag an older file is still accepted.
        self.assertEqual(self.run_gate("--oracle", path).returncode, 0)

    def test_a_reused_oracle_must_match_the_model_and_length(self) -> None:
        def reuse(model: str, count: int, *extra: str) -> subprocess.CompletedProcess:
            text = f'{{"oracle_kind": "hf", "model_name": "{model}", "token_count": {count}}}'
            return self.run_gate("--oracle", self.oracle(text), *extra)

        self.assert_refused(reuse("other", 40), "'other', not 'model'")
        self.assert_refused(reuse("model", 60), "60 tokens, but --max-new is 40")
        self.assertEqual(reuse("model", 60, "--max-new", "60").returncode, 0)
        # A link to the checkpoint is the same model.
        (self.root / "alias").symlink_to(self.root / "model")
        self.assertEqual(
            reuse("model", 40, "--model", str(self.root / "alias")).returncode, 0
        )

    def test_a_weak_reference_shows_and_fails_a_required_oracle(self) -> None:
        weak = self.run_gate(GATE1_EXIT="4")
        self.assertEqual(weak.returncode, 0, weak.stderr)
        self.assertIn("PASS (WEAK", weak.stdout)
        required = self.run_gate("--require-hf-oracle", GATE1_EXIT="4")
        self.assertEqual(required.returncode, 1, required.stderr)
        self.assertIn("FAIL (weak reference", required.stdout)
        self.assertIn("RESULT: FAIL", required.stdout)

    def test_the_summary_names_the_oracle(self) -> None:
        result = self.run_gate("--require-hf-oracle")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"oracle: hf ({self.python})\n", result.stdout)

        path = self.oracle(
            '{\n  "oracle_kind": "hf",\n  "model_name": "model",\n  "token_count": 40\n}'
        )
        result = self.run_gate("--require-hf-oracle", "--oracle", path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"oracle: reused {path} (source: hf)\n", result.stdout)

        result = self.run_gate(MLXCEL_ORACLE_PYTHON="/nonexistent")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("oracle: xla-f32 self-comparison\n", result.stdout)
        self.assertIn("xla_traj_dump", self.cargo_calls())

    def test_the_default_prompt_is_a_chat_question_and_prompt_is_raw(self) -> None:
        missing = {"MLXCEL_ORACLE_PYTHON": "/nonexistent"}
        self.run_gate(**missing)
        self.assertIn("--chat-prompt Explain", self.cargo_calls())
        self.log.unlink()
        self.run_gate("--prompt", "Once upon", **missing)
        self.assertIn("--prompt Once upon", self.cargo_calls())
        self.assertNotIn("--chat-prompt", self.cargo_calls())

    def test_a_near_tie_passes_and_other_divergences_fail(self) -> None:
        near_tie = self.run_gate("--near-tie-margin", "0.1", GATE1_EXIT="3")
        self.assertEqual(near_tie.returncode, 0, near_tie.stderr)
        self.assertIn("PASS (diverged at near-ties only", near_tie.stdout)
        self.assertIn("--near-tie-margin 0.1", self.cargo_calls())
        for code in ("1", "101"):
            gap = self.run_gate(GATE1_EXIT=code)
            self.assertEqual(gap.returncode, 1, gap.stderr)
            self.assertIn("RESULT: FAIL", gap.stdout)


class GitignoreTests(unittest.TestCase):
    def test_a_symlinked_oracle_venv_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as repo:
            subprocess.run(["git", "init", "-q", repo], check=True)
            ignore = (ROOT / "spike" / "openxla" / ".gitignore").read_text()
            pathlib.Path(repo, ".gitignore").write_text(ignore)
            os.symlink("/nonexistent", os.path.join(repo, ".venv"))
            status = subprocess.run(
                ["git", "-C", repo, "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertEqual(status.stdout, "?? .gitignore\n")


if __name__ == "__main__":
    unittest.main()
