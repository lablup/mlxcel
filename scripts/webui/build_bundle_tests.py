#!/usr/bin/env python3
# Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
"""CPU-only tests for the atomic install of the WebUI bundle (issue #3683)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location("build_bundle", Path(__file__).with_name("build_bundle.py"))
assert spec and spec.loader
bb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bb
spec.loader.exec_module(bb)

THREE = ("index.html", bb.MANIFEST_NAME, bb.LICENSE_PATH)


def three_file_complete(path: Path) -> bool:
    """The check build_support/webui_bundle.rs applies to src/webui/assets."""
    return all((path / name).is_file() for name in THREE)


def write_tree(path: Path, marker: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name in THREE:
        (path / name).write_text(marker)


class PublishTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.parent = Path(self._tmp.name)
        self.out = self.parent / "assets"
        patcher = mock.patch.object(bb, "assert_bundle", lambda root: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_publish_creates_output(self) -> None:
        stage = bb.new_stage(self.out)
        write_tree(stage, "new")
        bb.publish(stage, self.out)
        self.assertTrue(three_file_complete(self.out))
        self.assertFalse(stage.exists())

    def test_publish_replaces_existing_and_removes_backup(self) -> None:
        write_tree(self.out, "old")
        stage = bb.new_stage(self.out)
        write_tree(stage, "new")
        bb.publish(stage, self.out)
        self.assertEqual((self.out / "index.html").read_text(), "new")
        self.assertEqual([p.name for p in self.parent.iterdir()], ["assets"])

    def test_failed_validation_leaves_existing_bundle_untouched(self) -> None:
        write_tree(self.out, "old")
        stage = bb.new_stage(self.out)
        write_tree(stage, "new")
        with mock.patch.object(bb, "assert_bundle", side_effect=SystemExit("invalid")):
            with self.assertRaises(SystemExit):
                bb.publish(stage, self.out)
        self.assertEqual((self.out / "index.html").read_text(), "old")

    def test_failed_validation_never_creates_output(self) -> None:
        stage = bb.new_stage(self.out)
        write_tree(stage, "new")
        with mock.patch.object(bb, "assert_bundle", side_effect=SystemExit("invalid")):
            with self.assertRaises(SystemExit):
                bb.publish(stage, self.out)
        self.assertFalse(self.out.exists())

    def test_failed_rename_restores_previous_bundle(self) -> None:
        write_tree(self.out, "old")
        stage = bb.new_stage(self.out)
        write_tree(stage, "new")
        real_rename = Path.rename

        def flaky(self_path: Path, target: Path) -> Path:
            if self_path == stage:
                raise OSError("simulated rename failure")
            return real_rename(self_path, target)

        with mock.patch.object(Path, "rename", flaky):
            with self.assertRaises(OSError):
                bb.publish(stage, self.out)
        self.assertEqual((self.out / "index.html").read_text(), "old")

    def test_interrupted_install_copy_leaves_no_complete_output(self) -> None:
        source = self.parent / "source"
        write_tree(source, "new")

        def partial_copy(src: Path, dst: Path) -> None:
            write_tree(Path(dst), "partial")
            raise KeyboardInterrupt

        with mock.patch.object(bb.shutil, "copytree", partial_copy):
            with self.assertRaises(KeyboardInterrupt):
                bb.install(source, self.out)
        self.assertFalse(self.out.exists())
        self.assertEqual([p.name for p in self.parent.iterdir()], ["source"])

    def test_interrupted_install_keeps_previous_bundle(self) -> None:
        write_tree(self.out, "old")
        source = self.parent / "source"
        write_tree(source, "new")
        with mock.patch.object(bb.shutil, "copytree", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                bb.install(source, self.out)
        self.assertEqual((self.out / "index.html").read_text(), "old")

    def test_staging_directories_are_not_the_output_path(self) -> None:
        stage = bb.new_stage(self.out)
        write_tree(stage, "x")
        self.assertNotEqual(stage, self.out)
        self.assertTrue(stage.name.startswith(bb.STAGE_PREFIX))
        self.assertFalse(three_file_complete(self.out))

    def test_sweep_removes_stale_staging_but_not_output(self) -> None:
        write_tree(self.out, "keep")
        write_tree(self.parent / f"{bb.STAGE_PREFIX}abc", "stale")
        write_tree(self.parent / f"{bb.OLD_PREFIX}abc", "stale")
        bb.sweep_leftovers(self.out)
        self.assertEqual([p.name for p in self.parent.iterdir()], ["assets"])


class GitignoreTests(unittest.TestCase):
    def test_temp_directories_are_gitignored(self) -> None:
        text = (bb.ROOT / ".gitignore").read_text().splitlines()
        self.assertIn(f"/src/webui/{bb.STAGE_PREFIX}*/", text)
        self.assertIn(f"/src/webui/{bb.OLD_PREFIX}*/", text)


if __name__ == "__main__":
    unittest.main()
