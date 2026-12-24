// Copyright 2026 Lablup Inc.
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

//! The recurrent prefills compile for IREE-Metal (issue #3358).
//!
//! Zeroing or replacing padded rows with an ordinary `select` makes IREE 3.14
//! emit a scalar predicate over vector operands, which its SPIR-V conversion
//! cannot legalize. Whether that happens depends on the family and on the
//! capacity, so each case below names a capacity that failed. The check needs
//! an `iree-compile` with the Metal backend, but no IREE runtime and no GPU.

use super::moe_compile_tests::compile;
use super::{Config, Precision, emit_prefill_with};
use crate::delta_probe::DeltaProbeSpec;
use crate::iree_compile_check::compiler_or_skip;

fn prefill(json: &str, capacity: usize) -> String {
    let config = Config::from_json_str(json)
        .and_then(|config| config.with_context_capacity(capacity))
        .expect("fixture config");
    emit_prefill_with(&config, true, Precision::F16)
}

#[test]
fn recurrent_prefills_compile_for_metal() {
    let Some(compiler) = compiler_or_skip("the recurrent Metal compile check") else {
        return;
    };
    let kimi = include_str!("../../assets/kimi_linear/config.json");
    let gemma = include_str!("../../assets/recurrent_gemma/config.json");
    // The tiny RWKV7 fixture compiles either way, so widen it to 64 per head,
    // as the released checkpoints have.
    let mut rwkv7: serde_json::Value =
        serde_json::from_str(include_str!("../../assets/rwkv7/config.json")).expect("fixture");
    for (key, value) in [
        ("hidden_size", 128),
        ("intermediate_size", 512),
        ("head_dim", 64),
        ("num_heads", 2),
        ("xla_chunk_size", 64),
    ] {
        rwkv7[key] = value.into();
    }
    // The scalar gate of Qwen3-Next and Qwen3.5.
    let scalar_delta = DeltaProbeSpec {
        rows: 256,
        ..DeltaProbeSpec::default()
    };
    let graphs = [
        ("scalar-delta-256", scalar_delta.emit().expect("probe")),
        ("kimi-linear-64", prefill(kimi, 64)),
        ("recurrent-gemma-256", prefill(gemma, 256)),
        ("rwkv7-256", prefill(&rwkv7.to_string(), 256)),
    ];
    let scratch = tempfile::tempdir().expect("create the scratch directory");
    let mut failures = Vec::new();
    for (tag, graph) in graphs {
        if let Err(head) = compile(&compiler, "metal", scratch.path(), tag, &graph) {
            failures.push(format!("{tag}:\n{head}"));
        }
    }
    assert!(
        failures.is_empty(),
        "prefills failed to compile for Metal:\n{}",
        failures.join("\n\n")
    );
}
