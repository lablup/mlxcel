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

//! The recurrent prefills compile for IREE-Metal (issue #3358), and the RWKV7
//! ragged decode lowers to matmuls that Metal runs fast (issue #4406).
//!
//! Zeroing or replacing padded rows with an ordinary `select` makes IREE 3.14
//! emit a scalar predicate over vector operands, which its SPIR-V conversion
//! cannot legalize. Whether that happens depends on the family and on the
//! capacity, so each prefill case names a capacity that failed. The checks need
//! an `iree-compile` with the Metal backend, but no IREE runtime and no GPU.

use std::path::Path;

use super::moe_compile_tests::compile;
use super::{
    Config, Precision, emit_decode_ragged_with, emit_prefill_with, target_flags_with_rocm_target,
};
use crate::delta_probe::DeltaProbeSpec;
use crate::iree_compile_check::compiler_or_skip;

fn prefill(json: &str, capacity: usize) -> String {
    let config = Config::from_json_str(json)
        .and_then(|config| config.with_context_capacity(capacity))
        .expect("fixture config");
    emit_prefill_with(&config, true, Precision::F16)
}

/// The tiny RWKV7 fixture widened to 64 per head, as the released checkpoints
/// have. The prefill failure needs it; the tiny one compiles either way.
fn wide_rwkv7() -> String {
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
    rwkv7.to_string()
}

#[test]
fn recurrent_prefills_compile_for_metal() {
    let Some(compiler) = compiler_or_skip("the recurrent Metal compile check") else {
        return;
    };
    let kimi = include_str!("../../assets/kimi_linear/config.json");
    let gemma = include_str!("../../assets/recurrent_gemma/config.json");
    let rwkv7 = wide_rwkv7();
    // The scalar gate of Qwen3-Next and Qwen3.5.
    let scalar_delta = DeltaProbeSpec {
        rows: 256,
        ..DeltaProbeSpec::default()
    };
    let graphs = [
        ("scalar-delta-256", scalar_delta.emit().expect("probe")),
        ("kimi-linear-64", prefill(kimi, 64)),
        ("recurrent-gemma-256", prefill(gemma, 256)),
        ("rwkv7-256", prefill(&rwkv7, 256)),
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

/// Compile a ragged decode for Metal with the production decode flags, and
/// return the name of every matmul dispatch that stores more than one result.
fn matmuls_with_several_results(compiler: &Path, mlir: &str) -> Vec<String> {
    let scratch = tempfile::tempdir().expect("create the scratch directory");
    let input = scratch.path().join("ragged.mlir");
    std::fs::write(&input, mlir).expect("write the graph");
    let dispatches = scratch.path().join("dispatches");
    std::fs::create_dir(&dispatches).expect("create the dispatch directory");
    let out = crate::tool_process::tool_command(compiler)
        .arg("--iree-input-type=stablehlo")
        .args(target_flags_with_rocm_target("metal", None).expect("target flags"))
        .arg("--iree-dispatch-creation-enable-aggressive-fusion")
        .arg(format!(
            "--iree-hal-dump-executable-configurations-to={}",
            dispatches.display()
        ))
        .arg(&input)
        .arg("-o")
        .arg(scratch.path().join("ragged.vmfb"))
        .output()
        .expect("run iree-compile");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut matmuls = 0;
    let mut several = Vec::new();
    for entry in std::fs::read_dir(&dispatches).expect("list the dispatches") {
        let text = std::fs::read_to_string(entry.expect("entry").path()).expect("read a dispatch");
        let name = text
            .lines()
            .find_map(|line| line.split("func.func @").nth(1)?.split('(').next())
            .expect("a dispatch has an entry point");
        if name.contains("_matmul_") {
            matmuls += 1;
            if text
                .matches("iree_tensor_ext.dispatch.tensor.store ")
                .count()
                > 1
            {
                several.push(name.to_string());
            }
        }
    }
    assert!(matmuls > 0, "no matmul dispatch was dumped");
    several
}

/// issue #4406: a matmul dispatch that stores the results of several operations
/// recomputes a whole tile of the product per invocation on Metal, which made
/// the four-row RWKV7 step about 50 times slower than one row.
#[test]
fn rwkv7_ragged_decode_has_no_multi_result_matmul_on_metal() {
    let Some(compiler) = compiler_or_skip("the RWKV7 ragged Metal dispatch check") else {
        return;
    };
    let mut config = Config::from_json_str(&wide_rwkv7())
        .and_then(|config| config.with_context_capacity(64))
        .expect("fixture config");
    let ragged = |config: &Config, rows, precision| {
        emit_decode_ragged_with(config, rows, false, precision).expect("ragged decode emits")
    };
    // The graph the other targets get still shows the fusion. When this fails
    // after an IREE upgrade, measure whether Metal needs the detach at all.
    assert!(
        !matmuls_with_several_results(&compiler, &ragged(&config, 4, Precision::F32)).is_empty(),
        "IREE no longer fuses several consumers into the key projection"
    );
    config.set_ragged_device("metal");
    for (rows, precision) in [
        (4, Precision::F32),
        (4, Precision::F16),
        (8, Precision::F32),
        (8, Precision::F16),
    ] {
        let several = matmuls_with_several_results(&compiler, &ragged(&config, rows, precision));
        assert!(several.is_empty(), "B={rows} {precision:?}: {several:?}");
    }
}
