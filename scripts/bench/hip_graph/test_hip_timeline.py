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
import unittest

from hip_timeline import Dispatch, reduce_window


class TimelineTests(unittest.TestCase):
    def test_overlap(self):
        kernels = [Dispatch("a", 0, 12), Dispatch("b", 17, 22)]
        copies = [Dispatch("MEMORY_COPY_DEVICE_TO_HOST", 11, 13)]
        api = [Dispatch("hipLaunchKernel", 12, 15), Dispatch("hipLaunchKernel", 14, 16),
               Dispatch("hipStreamSynchronize", 15, 21)]
        row = reduce_window(kernels, copies, api, 10, 20)
        self.assertEqual(row["kernel_ns"], 5)
        self.assertEqual(row["idle"], 4)
        self.assertEqual(row["d2h_ns"], 2)
        self.assertEqual(row["launch_idle"], 3)
        self.assertEqual(row["sync_idle"], 2)

    def test_empty(self):
        with self.assertRaises(ValueError):
            reduce_window([], [], [], 1, 1)


if __name__ == "__main__":
    unittest.main()
