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

//! Run with the SM12x fused kernel and both local checkpoints. Each child
//! initializes MLX once, then runs both models under the same global policy.
#![cfg(feature = "cuda")]

use mlxcel::LanguageModel;
use mlxcel_core::{array_to_raw_bytes, eval, from_slice_i32};
use std::{path::Path, process::Command};

const GEMMA: &str = "gemma-4-26b-a4b-it-nvfp4";
const QWEN: &str = "qwen3-8b-nvfp4";

fn forward(name: &str) -> blake3::Hash {
    let path = Path::new("models").join(name);
    let (model, _) = mlxcel::load_model(&path).unwrap();
    let input = from_slice_i32(&(1..=64).collect::<Vec<_>>(), &[1, 64]);
    let logits = model.forward(&input, &mut model.make_caches(), None);
    eval(&logits);
    blake3::hash(&array_to_raw_bytes(&logits))
}

#[test]
#[ignore = "requires SM12x, Gemma 4 26B-A4B NVFP4 and Qwen3 8B NVFP4"]
fn fp4_checkpoint_order() {
    if std::env::var_os("FP4_ORDER_CHILD").is_some() {
        mlxcel::initialize_runtime_checked().unwrap();
        assert!(matches!(
            mlxcel_core::cuda_arch::cuda_compute_capability(),
            Some((12, _))
        ));
        assert!(mlxcel_core::fused_moe_nvfp4_available());
        let mut names = [GEMMA, QWEN];
        if std::env::var_os("FP4_ORDER_REVERSE").is_some() {
            names.reverse();
        }
        for name in names {
            println!("\nFP4 {name} {}", forward(name));
        }
        return;
    }

    let run = |mode: &str, reverse: bool| {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "fp4_checkpoint_order",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("FP4_ORDER_CHILD", "1")
            .env_remove("FP4_ORDER_REVERSE")
            .env("MLX_ENABLE_TF32", "0")
            .env("MLXCEL_FP4_MODE", mode)
            // Oppose the global request to catch a legacy switch taking priority.
            .env(
                "MLXCEL_FUSED_MOE_NVFP4",
                if mode == "w4a4" { "0" } else { "w4a4" },
            );
        if reverse {
            child.env("FP4_ORDER_REVERSE", "1");
        }
        let output = child
            .stderr(std::process::Stdio::inherit())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child exited with {}",
            output.status
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        [GEMMA, QWEN].map(|name| {
            let prefix = format!("FP4 {name} ");
            stdout
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .expect("missing logits hash")
                .to_owned()
        })
    };
    let first = run("w4a4", false);
    assert_eq!(first, run("w4a4", true), "load order changed logits");
    assert_eq!(first, run("auto", false), "auto lost the legacy request");
    assert_eq!(first, run("auto", true), "auto depended on load order");
    let control = run("w4a16", false);
    assert_ne!(first[0], control[0], "Gemma expert path did not change");
    assert_eq!(first[1], control[1], "Qwen dense control changed");
}
