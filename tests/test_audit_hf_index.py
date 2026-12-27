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

"""Offline regression tests for the Hugging Face shard index audit."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import audit_hf_index as audit

TREE = b'[{"type":"file","path":"model.safetensors","size":1000000000}]'
INDEX = b'{"weight_map":{"weight":"model.safetensors"}}'


def run_cli(responses, *repos):
    output = io.StringIO()
    with patch.object(audit, "fetch", side_effect=responses), patch.object(sys, "argv", ["audit", *repos]):
        with redirect_stdout(output):
            status = audit.main()
    return status, output.getvalue()


class AuditTests(unittest.TestCase):
    def test_index_404_is_not_an_error(self):
        missing = HTTPError("url", 404, "Not Found", None, None)
        status, output = run_cli([TREE, missing], "org/missing")
        self.assertEqual(status, 0)
        self.assertIn("1 audited: 1 NO-INDEX", output)
        self.assertIn("1 shards, 1.0 GB", output)

    def test_index_failures(self):
        for response, message in [
            (HTTPError("url", 503, "Service Unavailable", None, None), "HTTP Error 503"),
            (TimeoutError("timed out"), "timed out"),
            (b'{"weight_map":', "Expecting value"),
        ]:
            with self.subTest(message=message):
                status, output = run_cli([TREE, response], "org/broken")
                self.assertEqual(status, 1)
                self.assertIn("1 audited: 1 ERROR", output)
                self.assertIn(f"index: {message}", output)

    def test_tree_404_is_an_error(self):
        status, output = run_cli([HTTPError("url", 404, "Not Found", None, None)], "org/gone")
        self.assertEqual(status, 1)
        self.assertIn("1 audited: 1 ERROR", output)
        self.assertIn("tree: HTTP Error 404", output)

    def test_consistent(self):
        status, output = run_cli([TREE, INDEX], "org/ok")
        self.assertEqual(status, 0)
        self.assertIn("1 audited: 1 CONSISTENT", output)

    def test_stale(self):
        status, output = run_cli([TREE, b'{"weight_map":{"weight":"absent.safetensors"}}'], "org/stale")
        self.assertEqual(status, 1)
        self.assertIn("1 audited: 1 STALE", output)
        self.assertIn("1 of 1 declared shards absent", output)

    def test_mixed_results(self):
        def fetch(url):
            if "/tree/main" in url:
                return TREE
            if "/org/broken/" in url:
                raise TimeoutError("timed out")
            return INDEX

        status, output = run_cli(fetch, "org/broken", "org/ok")
        self.assertEqual(status, 1)
        self.assertIn("2 audited: 1 CONSISTENT, 1 ERROR", output)
