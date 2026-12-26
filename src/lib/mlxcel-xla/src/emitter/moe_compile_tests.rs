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

//! The F16 MoE graphs compile with `iree-compile` (issue #4189).
//!
//! The MoE goldens are f32 byte checks, so they never reach the GPU default
//! precision. At F16 the single-token decode MoE block converted its reshaped
//! `[1, H]` hidden once per dot and once more after the expert broadcast, and
//! IREE rejected the graph with "failed to legalize unresolved source
//! materialization". The llvm-cpu target reproduces it, so this runs on any host
//! with an `iree-compile` (`MLXCEL_XLA_IREE_COMPILE`), and on CUDA too when the
//! host has an NVIDIA driver and a CUDA-capable compiler. It needs no IREE
//! runtime, so it runs without the `iree` feature.

use std::path::Path;

use mlxcel_model_spec::quant::QuantSpec;

use super::{
    Config, ExpertSlot, Precision, emit_decode_ragged_with_native, emit_decode_with_native,
    emit_prefill_with, target_flags_with_rocm_target,
};
use crate::iree_compile_check::{compiler_or_skip, cuda_compiler_or_skip};

/// The tiny softmax-routed MoE fixtures, each with whether its expert bank
/// stays packed. The sigmoid-routed GLM-4.5 / dots.llm1 fixtures (#4196)
/// decode with aggressive fusion, which this check does not model.
const FIXTURES: [(&str, &str, bool); 10] = [
    (
        "qwen2-moe-tiny",
        include_str!("../../assets/qwen2-moe-tiny/config.json"),
        false,
    ),
    (
        "qwen2-moe-packed-tiny",
        include_str!("../../assets/qwen2-moe-packed-tiny/config.json"),
        true,
    ),
    (
        "qwen3-moe-tiny",
        include_str!("../../assets/qwen3-moe-tiny/config.json"),
        false,
    ),
    (
        "olmoe-tiny",
        include_str!("../../assets/olmoe-tiny/config.json"),
        false,
    ),
    (
        "ernie4-5-moe-tiny",
        include_str!("../../assets/ernie4-5-moe-tiny/config.json"),
        false,
    ),
    (
        "granitemoe-tiny",
        include_str!("../../assets/granitemoe-tiny/config.json"),
        false,
    ),
    (
        "qwen3-5-moe-tiny",
        include_str!("../../assets/qwen3-5-moe-tiny/config.json"),
        false,
    ),
    (
        "gpt-oss-tiny",
        include_str!("../../assets/gpt-oss-tiny/config.json"),
        false,
    ),
    (
        "gpt-oss-packed-tiny",
        include_str!("../../assets/gpt-oss-packed-tiny/config.json"),
        true,
    ),
    (
        "gpt-oss-mxfp4-tiny",
        include_str!("../../assets/gpt-oss-mxfp4-tiny/config.json"),
        true,
    ),
];

const CONTEXT_CAPACITY: usize = 16;
const RAGGED_BATCH: usize = 2;

fn fixture_config(json: &str, packed: bool) -> Config {
    let mut config = Config::from_json_str(json)
        .expect("fixture config parses")
        .with_context_capacity(CONTEXT_CAPACITY)
        .expect("fixture context capacity");
    config.declare_packed_experts(packed);
    config
}

/// `qwen2-moe-packed-tiny` as an mlx-lm GraniteMoE export stores a bank: the
/// expert `down_proj` at 8 bits beside 4-bit `gate_proj` / `up_proj` (issue
/// #4298).
fn mixed_width_config() -> Config {
    let json = include_str!("../../assets/qwen2-moe-packed-tiny/config.json");
    let mut config = fixture_config(json, true);
    let specs = (0..config.n_layers)
        .map(|layer| ((layer, ExpertSlot::Down), QuantSpec::affine(8, 64)))
        .collect();
    config.set_packed_experts(Some(specs));
    config
}

/// Compile `mlir` for `device`, returning the head of the compiler's error.
pub(super) fn compile(
    compiler: &Path,
    device: &str,
    dir: &Path,
    tag: &str,
    mlir: &str,
) -> Result<(), String> {
    let input = dir.join(format!("{tag}.mlir"));
    std::fs::write(&input, mlir).expect("write the graph");
    let mut cmd = crate::tool_process::tool_command(compiler);
    cmd.arg("--iree-input-type=stablehlo");
    for flag in target_flags_with_rocm_target(device, None).expect("target flags") {
        cmd.arg(flag);
    }
    let out = cmd
        .arg(&input)
        .arg("-o")
        .arg(dir.join(format!("{tag}.vmfb")))
        .output()
        .expect("run iree-compile");
    if out.status.success() {
        return Ok(());
    }
    // The compiler dumps the failing op; its head names it.
    let stderr = String::from_utf8_lossy(&out.stderr);
    Err(stderr.lines().take(4).collect::<Vec<_>>().join("\n"))
}

/// Compile the F16 decode, ragged decode and prefill graphs of every fixture
/// for `device`, returning one entry per graph that failed. The decode graphs
/// take the bare target flags, as `iree::decode_compile_flags` gives a softmax
/// MoE (no aggressive fusion, issue #3349; pinned by
/// `decode_flags_tests::softmax_moe_decode_drops_aggressive_fusion`).
fn compile_failures(compiler: &Path, device: &str) -> Vec<String> {
    let mut failures = Vec::new();
    let configs = FIXTURES
        .map(|(name, json, packed)| (name, fixture_config(json, packed), packed))
        .into_iter()
        .chain([
            ("mixed-width-experts", mixed_width_config(), true),
            (
                "mixed-block-float-experts",
                super::moe_block_float_tests::mixed_block_float_config()
                    .with_context_capacity(CONTEXT_CAPACITY)
                    .unwrap(),
                true,
            ),
        ]);
    for (name, config, packed) in configs {
        assert!(config.has_softmax_moe(), "{name} is a softmax MoE");
        assert_eq!(config.packed_expert_bank(), packed, "{name} bank layout");
        let scratch = tempfile::tempdir().expect("create the scratch directory");
        let dir = scratch.path();
        // The GPU default precision; local-task defaults to F32, which never
        // hit the failure, so both targets compile the F16 graphs.
        let precision = Precision::F16;
        let graphs = [
            (
                "decode",
                emit_decode_with_native(&config, true, precision, None),
            ),
            (
                "decode_ragged",
                emit_decode_ragged_with_native(&config, RAGGED_BATCH, false, precision, None)
                    .expect("ragged decode emits"),
            ),
            ("prefill", emit_prefill_with(&config, true, precision)),
        ];
        for (tag, mlir) in graphs {
            if let Err(head) = compile(compiler, device, dir, tag, &mlir) {
                failures.push(format!("{device} {name} {tag}:\n{head}"));
            }
        }
    }
    failures
}

/// issue #4189: the F16 MoE decode, ragged decode and prefill graphs compile on
/// the llvm-cpu target, and on CUDA when the host has a CUDA-capable compiler.
#[test]
fn moe_f16_graphs_compile() {
    let Some(compiler) = compiler_or_skip("the F16 MoE compile check") else {
        return;
    };
    let mut failures = compile_failures(&compiler, "local-task");
    if let Some(compiler) = cuda_compiler_or_skip("the CUDA leg of the F16 MoE compile check") {
        failures.extend(compile_failures(&compiler, "cuda"));
    }
    assert!(
        failures.is_empty(),
        "F16 MoE graphs failed to compile:\n{}",
        failures.join("\n\n")
    );
}
