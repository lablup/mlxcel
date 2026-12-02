// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use super::*;

#[test]
fn step_inputs_are_cuda_only() {
    for backend in GpuBackendKind::ALL {
        let cuda = backend == GpuBackendKind::Cuda;
        assert_eq!(enabled_from(None, backend), cuda, "{backend:?} default");
        // The environment cannot construct the buffers off CUDA.
        for on in ["1", "true", "on", "yes", " ON "] {
            assert_eq!(enabled_from(Some(on), backend), cuda, "{backend:?} {on}");
        }
        for off in ["0", "false", "off", "no", " Off "] {
            assert!(!enabled_from(Some(off), backend), "{backend:?} {off}");
        }
    }
}

#[test]
fn step_inputs_kill_switch_ignores_noise() {
    assert!(enabled_from(Some("maybe"), GpuBackendKind::Cuda));
    assert!(enabled_from(Some(""), GpuBackendKind::Cuda));
    assert!(!enabled_from(Some("maybe"), GpuBackendKind::Metal));
}
