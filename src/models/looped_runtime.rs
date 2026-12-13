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

//! Which runtime options a looped Qwen 3.5 family refuses.
//!
//! Speculative decoding, tensor parallelism and pipeline parallelism run each
//! physical layer once, without the loop. The CLI and the server ask here
//! before the model loads, so a new looped family needs one arm.
//!
//! Used by: `mlxcel generate` and the server startup guard

use super::{ModelType, ace_music_loop, sensenova_loop};

/// Why `model_type` cannot run with these options, or `None` when it can.
pub fn unsupported_runtime_reason(
    model_type: ModelType,
    speculative: bool,
    tensor_parallel: bool,
    pipeline_parallel: bool,
) -> Option<&'static str> {
    let reason = match model_type {
        ModelType::SenseNovaLoopVLM => sensenova_loop::unsupported_runtime_reason,
        ModelType::AceMusicLM => ace_music_loop::unsupported_runtime_reason,
        _ => return None,
    };
    reason(speculative, tensor_parallel, pipeline_parallel)
}
