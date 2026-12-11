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

//! GLM-5 Next state sizing (issue #3880) against the published
//! GLM-5.3-Flash `config.json` (its `quantization` blocks dropped): 11 sparse
//! layers, all with their own indexer, and 34 KDA layers.

use serde_json::{Value, json};

use super::*;

fn glm5_3_flash_config() -> Value {
    serde_json::from_str(include_str!("glm5_3_flash_config_fixture.json")).expect("fixture parses")
}

const SPARSE_LAYERS: u64 = 11;
const KDA_LAYERS: u64 = 34;
/// bf16 `kv_lora_rank` latent plus `index_head_dim / index_kpool` pooled key.
const SPARSE_BYTES_PER_TOKEN: u64 = (512 + 128 / 4) * 2;
/// Per KDA layer: f32 `[64, 128, 128]` state plus a bf16 `[3, 3 * 64 * 128]`
/// conv window; per indexer layer: at most 3 pending bf16 key and gate rows.
const FIXED_STATE_BYTES: u64 =
    KDA_LAYERS * (64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 2) + SPARSE_LAYERS * 3 * 2 * 128 * 2;

#[test]
fn glm5_3_flash_sizes_only_its_sparse_layers_per_token() {
    let cfg = glm5_3_flash_config();
    assert_eq!(FIXED_STATE_BYTES, 147_636_736);
    for ctx in [2048u64, 16384] {
        let e = estimate_kv_arch_from_config(&cfg, ctx, KVCacheMode::Fp16, 1).expect("estimate");
        assert_eq!(e.kind, KvArchKind::Hybrid);
        assert_eq!(
            e.total_bytes,
            SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN * ctx + FIXED_STATE_BYTES,
            "ctx {ctx}"
        );
        assert_eq!(
            e.marginal_bytes_per_token,
            SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN
        );
        assert!(e.detail.contains("KDA recurrent state"), "{}", e.detail);
    }
    // 2048 tokens: 23.4 MiB of sparse state; 16384 tokens: 187 MiB.
    let at = |ctx| {
        estimate_kv_arch_from_config(&cfg, ctx, KVCacheMode::Fp16, 1)
            .expect("estimate")
            .total_bytes
    };
    assert_eq!(at(2048) - FIXED_STATE_BYTES, 24_510_464);
    assert_eq!(at(16384) - FIXED_STATE_BYTES, 196_083_712);
}

#[test]
fn glm5_next_rounds_to_the_buffer_step_and_scales_with_batch() {
    let cfg = glm5_3_flash_config();
    let e = estimate_kv_arch_from_config(&cfg, 2049, KVCacheMode::Fp16, 3).expect("estimate");
    assert_eq!(
        e.total_bytes,
        3 * (SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN * 2304 + FIXED_STATE_BYTES)
    );
    // The slots hold activation-dtype rows whatever the KV mode is.
    let int8 = estimate_kv_arch_from_config(&cfg, 2048, KVCacheMode::Int8, 1).expect("int8");
    let fp16 = estimate_kv_arch_from_config(&cfg, 2048, KVCacheMode::Fp16, 1).expect("fp16");
    assert_eq!(int8.total_bytes, fp16.total_bytes);
}

#[test]
fn glm5_next_shared_layers_keep_the_latent_alone() {
    let mut cfg = glm5_3_flash_config();
    // Layer 7 (the second sparse layer) reuses layer 3's selection.
    cfg["text_config"]["indexer_types"][7] = json!("shared");
    let e = estimate_kv_arch_from_config(&cfg, 2048, KVCacheMode::Fp16, 1).expect("estimate");
    let full = SPARSE_LAYERS - 1;
    let fixed = KDA_LAYERS * (64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 2) + full * 3 * 2 * 128 * 2;
    assert_eq!(
        e.total_bytes,
        (full * SPARSE_BYTES_PER_TOKEN + 512 * 2) * 2048 + fixed
    );
}
