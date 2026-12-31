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

//! Metal router regressions (#4475). Cross-compilation needs a Metal-capable
//! iree-compile, but neither a Metal device nor the IREE runtime library.

use super::super::builder::{Builder, Ty};
use super::super::model::consts_for_tests;
use super::super::moe_compile_tests::compile;
use super::super::{
    Config, Precision, ProjectionLayout, emit_decode_ragged_with, emit_decode_with,
    emit_prefill_with,
};
use crate::iree_compile_check::compiler_or_skip;

fn fixture(family: &str, experts: usize, picks: usize) -> Config {
    let json = match family {
        "sigmoid" => include_str!("../../assets/glm4-moe-tiny/config.json"),
        "softmax" => include_str!("../../assets/olmoe-tiny/config.json"),
        "gemma4" => include_str!("../../assets/gemma4-moe-tiny/config.json"),
        _ => unreachable!(),
    };
    let mut root: serde_json::Value = serde_json::from_str(json).unwrap();
    if family == "gemma4" {
        root["text_config"]["num_experts"] = experts.into();
        root["text_config"]["top_k_experts"] = picks.into();
    } else {
        if family == "sigmoid" {
            root["n_group"] = 1.into();
            root["topk_group"] = 1.into();
            root["n_routed_experts"] = experts.into();
        } else {
            root["num_experts"] = experts.into();
        }
        root["num_experts_per_tok"] = picks.into();
    }
    let mut config = Config::from_json_str(&root.to_string()).unwrap();
    config.metal_router = true;
    config
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "requires Metal codegen in iree-compile"
)]
fn wide_routers_compile_for_metal() {
    let Some(compiler) = compiler_or_skip("the wide Metal router check") else {
        return;
    };
    let scratch = tempfile::tempdir().unwrap();
    for (family, experts, picks, precision) in [
        ("sigmoid", 64, 2, Precision::F16),
        ("sigmoid", 128, 2, Precision::F32),
        ("softmax", 64, 2, Precision::F32),
        ("softmax", 128, 2, Precision::F16),
        ("softmax", 64, 8, Precision::F16),
        ("gemma4", 128, 8, Precision::F32),
    ] {
        let mut config = fixture(family, experts, picks);
        // These widths take the bare Metal flags in decode_compile_flags.
        for rows in [1, 4] {
            assert!(config.metal_decode_needs_default_fusion(rows));
        }
        config.projection_layout = ProjectionLayout::InOut;
        let decode = emit_decode_with(&config, true, precision);
        let prefill = emit_prefill_with(&config, true, precision);
        config.projection_layout = ProjectionLayout::OutIn;
        config.set_ragged_device("metal");
        let batch = emit_decode_ragged_with(&config, 4, false, precision).unwrap();
        for (kind, graph) in [("decode", decode), ("batch", batch), ("prefill", prefill)] {
            let tag = format!("{family}-{experts}-{picks}-{kind}");
            compile(&compiler, "metal", scratch.path(), &tag, &graph)
                .unwrap_or_else(|error| panic!("{tag}: {error}"));
        }
    }
}

/// Execute both original argmax loops and the Metal lowering on the same
/// scores. The first row ties across the 32-lane boundary, the second has
/// two NaNs and a tie. Concatenate the per-pick IDs in pick-major order.
#[test]
#[ignore = "requires a local-task iree-run-module"]
fn metal_picks_match_both_routers_on_ties_and_nans() {
    let runner =
        std::env::var_os("MLXCEL_XLA_IREE_RUN_MODULE").expect("set MLXCEL_XLA_IREE_RUN_MODULE");
    let Some(compiler) = compiler_or_skip("the Metal router execution check") else {
        return;
    };
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let mut scores = [0.0_f32; 128];
    scores[31] = 2.;
    scores[32] = 2.;
    scores[63] = 3.;
    scores[65] = f32::NAN;
    scores[127] = f32::NAN;
    scores[70] = 1.;
    scores[80] = 1.;
    let input = dir.join("scores.bin");
    std::fs::write(
        &input,
        scores
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for (tag, metal, softmax) in [
        ("softmax", false, true),
        ("sigmoid", false, false),
        ("metal-sigmoid", true, false),
        ("metal-softmax", true, true),
    ] {
        let mut config = fixture("softmax", 64, 4);
        config.metal_router = metal;
        let mut b = Builder::new();
        let k = consts_for_tests(&mut b, &config);
        let scores = Builder::arg(0, Ty::f32(vec![2, 64]));
        let picks = if softmax {
            super::route_probabilities(&mut b, config.moe.as_ref().unwrap(), &k, scores, 2).idx
        } else {
            super::topk_onehots(&mut b, &k, &scores, 2, 64, 4).1
        };
        let output = picks
            .into_iter()
            .reduce(|a, bv| b.concatenate(&a, &bv, 0))
            .unwrap();
        let graph = format!(
            "module {{ func.func @main(%arg0: tensor<2x64xf32>) -> tensor<8xi32> {{\n{}\nreturn {} : tensor<8xi32>\n}} }}",
            b.body(),
            output.name
        );
        compile(&compiler, "local-task", dir, tag, &graph).unwrap();
        let ids = dir.join(format!("{tag}.bin"));
        let result = crate::tool_process::tool_command(&runner)
            .arg("--device=local-task")
            .arg(format!(
                "--module={}",
                dir.join(format!("{tag}.vmfb")).display()
            ))
            .arg("--function=main")
            .arg(format!("--input=2x64xf32=@{}", input.display()))
            .arg(format!("--output=@{}", ids.display()))
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{tag}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let actual: Vec<_> = std::fs::read(ids)
            .unwrap()
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(actual, [63, 1, 31, 63, 32, 6, 0, 16], "{tag}");
    }
}
