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

/// The tiny config of the fixtures, with `edit` applied.
pub(in super::super) fn tiny(edit: impl FnOnce(&mut Value)) -> Result<DitConfig> {
    let refs: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/ace_music_dit/refs.json"
    ))?;
    let mut config = refs["tiny"]["config"].clone();
    edit(&mut config);
    DitConfig::parse(&config.to_string())
}

#[test]
fn sampler_values_are_read() {
    let config = tiny(|_| ()).unwrap();
    assert_eq!(config.shift, 3.0);
    let want = ApgParams {
        momentum: -0.75,
        eta: 0.5,
        norm_threshold: 2.5,
        scale: 4.0,
    };
    assert_eq!(config.guidance(4.0), want);
    assert_eq!(config.backbone.num_hidden_layers, 8);
    assert_eq!(config.text.hidden_size, 128);
}

#[test]
fn unsupported_values_are_refused_by_name() {
    let edits: [(&str, fn(&mut Value)); 13] = [
        ("patch_size", |c| c["patch_size"] = json!(2)),
        ("guidance_mode", |c| {
            c["sampler"]["guidance_mode"] = json!("cfg");
        }),
        ("guidance interval", |c| {
            c["sampler"]["cfg_interval_end"] = json!(0.5);
        }),
        ("shift", |c| c["sampler"]["shift"] = json!(0.0)),
        ("apg_norm_threshold", |c| {
            c["sampler"]["apg_norm_threshold"] = json!(-1.0);
        }),
        ("num_hidden_layers", |c| {
            c["tower"]["num_hidden_layers"] = json!(5);
        }),
        ("hidden_size", |c| c["tower"]["head_dim"] = json!(8)),
        ("linear attention", |c| {
            c["tower"]["linear_key_head_dim"] = json!(64);
        }),
        // Finite as a JSON number, not in float32.
        ("shift", |c| c["sampler"]["shift"] = json!(1e39)),
        ("apg_momentum", |c| {
            c["sampler"]["apg_momentum"] = json!(-1e39);
        }),
        // Checked before the refiner reads them. The second one is zero heads
        // in i32, which it would divide by.
        (
            "tower: sequence tower config full_attention_interval",
            |c| {
                c["tower"]["full_attention_interval"] = json!(0);
            },
        ),
        ("tower: sequence tower config hidden_size", |c| {
            let wide = 1u64 << 32;
            c["tower"]["hidden_size"] = json!(wide);
            c["tower"]["num_attention_heads"] = json!(wide);
            c["tower"]["head_dim"] = json!(1);
            c["tower"]["linear_num_key_heads"] = json!(wide);
            c["tower"]["linear_key_head_dim"] = json!(1);
        }),
        ("text_tower: sequence tower config rotates", |c| {
            c["text_tower"]["rope_parameters"] = json!({"partial_rotary_factor": 0.0});
        }),
    ];
    for (name, edit) in edits {
        let error = format!("{:#}", tiny(edit).unwrap_err());
        assert!(error.contains(name), "{name}: {error}");
    }
}
