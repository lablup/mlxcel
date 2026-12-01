# Copyright 2026 Lablup Inc.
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
"""Tests for scripts/ci/fetch_windows_cuda_redist.py.

The cases use synthetic manifests and archives, so the suite needs no network.

Run with:
    python3 -m unittest tests/test_fetch_windows_cuda_redist.py
"""

import hashlib
import importlib.util
import json
import pathlib
import tempfile
import unittest
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci" / "fetch_windows_cuda_redist.py"

_spec = importlib.util.spec_from_file_location("fetch_windows_cuda_redist", SCRIPT)
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)


def cuda_manifest(platforms=("windows-x86_64", "windows-arm64")):
    return {
        component: {
            platform: {
                "relative_path": f"{component}/{platform}/{component}-{platform}-1.0-archive.zip",
                "sha256": f"{component}-{platform}",
            }
            for platform in platforms
        }
        for component in fetch.COMPONENTS
    }


# The shapes of redistrib_9.27.0.json: x86_64 nests one record per CUDA
# variant, arm64 has a single record.
CUDNN = {
    "cudnn": {
        "windows-x86_64": {
            "cuda12": {"relative_path": "cudnn/x64-cuda12.zip", "sha256": "c12"},
            "cuda13": {"relative_path": "cudnn/x64-cuda13.zip", "sha256": "c13"},
        },
        "windows-arm64": {"relative_path": "cudnn/arm64.zip", "sha256": "arm"},
    }
}


class SelectArchivesTest(unittest.TestCase):
    def test_every_component_and_the_cuda13_cudnn_on_x64(self):
        archives = fetch.select_archives(cuda_manifest(), CUDNN, "windows-x86_64")
        self.assertEqual([a[0] for a in archives], [*fetch.COMPONENTS, "cudnn"])
        self.assertEqual(archives[-1], ("cudnn", fetch.CUDNN_BASE + "cudnn/x64-cuda13.zip", "c13"))
        self.assertTrue(archives[0][1].startswith(fetch.CUDA_BASE + "cuda_cudart/windows-x86_64/"))

    def test_arm64_cudnn_has_no_variant_level(self):
        archives = fetch.select_archives(cuda_manifest(), CUDNN, "windows-arm64")
        self.assertEqual(archives[-1], ("cudnn", fetch.CUDNN_BASE + "cudnn/arm64.zip", "arm"))

    def test_a_component_without_the_platform_names_it(self):
        with self.assertRaisesRegex(fetch.FetchError, "cuda_cudart: no windows-arm64 archive"):
            fetch.select_archives(cuda_manifest(("windows-x86_64",)), CUDNN, "windows-arm64")

    def test_a_missing_component_names_it(self):
        manifest = cuda_manifest()
        del manifest["libnvvm"]
        with self.assertRaisesRegex(fetch.FetchError, "libnvvm is missing"):
            fetch.select_archives(manifest, CUDNN, "windows-x86_64")


class ManifestTest(unittest.TestCase):
    def test_a_changed_manifest_is_rejected(self):
        data = json.dumps({"cudnn": {}}).encode()
        with self.assertRaisesRegex(fetch.FetchError, "SHA-256"):
            fetch.parse_manifest(data, "0" * 64, "redistrib.json")

    def test_the_pinned_digest_parses(self):
        data = json.dumps({"x": 1}).encode()
        self.assertEqual(fetch.parse_manifest(data, hashlib.sha256(data).hexdigest(), "m"), {"x": 1})


class ExtractTest(unittest.TestCase):
    def make_zip(self, directory, members):
        path = pathlib.Path(directory) / "a.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for name, data in members.items():
                zf.writestr(name, data)
        return path

    def test_strips_the_top_directory_and_keeps_the_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.make_zip(tmp, {
                "cuda_cudart-archive/bin/x64/cudart64_13.dll": b"dll",
                "cuda_cudart-archive/LICENSE": b"eula",
            })
            dest = pathlib.Path(tmp) / "out"
            fetch.extract(archive, dest, "cuda_cudart")
            self.assertEqual((dest / "bin" / "x64" / "cudart64_13.dll").read_bytes(), b"dll")
            self.assertEqual((dest / "licenses" / "cuda_cudart.txt").read_bytes(), b"eula")

    def test_a_member_that_climbs_out_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.make_zip(tmp, {"top/../../evil.dll": b"x"})
            with self.assertRaisesRegex(fetch.FetchError, "leaves its directory"):
                fetch.extract(archive, pathlib.Path(tmp) / "out", "c")

    def test_a_member_at_the_root_is_refused(self):
        with self.assertRaisesRegex(fetch.FetchError, "top-level directory"):
            fetch.member_target("/abs.dll")
        with self.assertRaisesRegex(fetch.FetchError, "top-level directory"):
            fetch.member_target("C:/abs.dll")


if __name__ == "__main__":
    unittest.main()
