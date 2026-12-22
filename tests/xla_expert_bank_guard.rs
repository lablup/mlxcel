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

//! Both OpenXLA engines refuse an MoE expert bank whose f32 form exceeds host
//! memory (issue #4243).
//!
//! The checkpoint directory holds a `config.json` and no weights, so the refusal
//! has to come before a graph is compiled or a weight is read, and a missing
//! guard fails on the absent weights instead of allocating. The config declares
//! no quantization, so the outcome does not depend on `MLXCEL_XLA_QUANT_EXPERTS`.
//! The decision table itself is unit-tested in `iree_packed_experts.rs`.
//!
//! The guard needs the host's memory size, which Linux and macOS report. The
//! engine types are exported only under `test-support`, which the root
//! `test-utils` feature enables.
#![cfg(all(
    feature = "xla-iree",
    feature = "test-utils",
    any(target_os = "linux", target_os = "macos")
))]

use mlxcel_xla::{IreeLlama, IreeRaggedLlama};

/// A dots1 config whose expert bank is several PiB of f32.
const CONFIG: &str = r#"{
  "model_type": "dots1",
  "hidden_size": 65536,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 4,
  "intermediate_size": 16,
  "moe_intermediate_size": 1048576,
  "num_hidden_layers": 3,
  "first_k_dense_replace": 1,
  "n_routed_experts": 4096,
  "num_experts_per_tok": 2,
  "n_shared_experts": 2,
  "norm_topk_prob": true,
  "routed_scaling_factor": 2.5,
  "scoring_func": "sigmoid",
  "attention_bias": false,
  "rms_norm_eps": 1e-05,
  "rope_theta": 10000000.0,
  "vocab_size": 10,
  "tie_word_embeddings": false
}"#;

#[test]
fn both_engines_refuse_an_unfittable_expert_bank() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join("config.json"), CONFIG).expect("write config");
    let single = IreeLlama::load(dir.path(), "local-task", 16).err();
    let ragged = IreeRaggedLlama::load(dir.path(), "local-task", 4, 16).err();
    for (engine, error) in [("single", single), ("ragged", ragged)] {
        let error = error.unwrap_or_else(|| panic!("the {engine} engine loaded the bank"));
        for needle in ["expert bank is not quantized", "GiB of host memory"] {
            assert!(error.contains(needle), "{engine}: {needle} in {error}");
        }
    }
}
