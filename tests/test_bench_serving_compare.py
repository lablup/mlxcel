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

"""CI entry for the serving comparison harness tests (issue #3663).

The tests live next to the script in scripts/bench/serving_compare_test.py,
where `python3 -m unittest scripts/bench/serving_compare_test.py` runs them;
this module re-exports them so `unittest discover -s tests` covers them too.
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench"))

from serving_compare_test import (  # noqa: E402,F401
    CommandTest,
    GuardTest,
    OutputTest,
    StopServerTest,
)

if __name__ == "__main__":
    unittest.main()
