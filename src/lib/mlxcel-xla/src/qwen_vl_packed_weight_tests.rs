// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! A packed vision matrix decodes to the same values through both Qwen-VL
//! vision loaders, beside floating-point neighbours (issue #4309).

use std::collections::HashMap;
use std::path::Path;

use safetensors::{Dtype, tensor::TensorView};

use crate::auxiliary::{AuxiliaryWeight, AuxiliaryWeightStorage};
use crate::emitter::{QuantConfig, Qwen2VlConfig, Qwen3VlConfig};
use crate::operator_numeric_contract::CheckpointSourceObserver;

const PATCH: &str = "vision_tower.patch_embed.proj.weight";

/// Writes every tensor of `specs` as f32 ones, except `packed`: a `[_, 8]`
/// matrix stored 4-bit in one group of 8, whose row is `0.5 * lane - 1`.
fn write_checkpoint(dir: &Path, specs: &[(String, Vec<usize>)], packed: &str) {
    let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, shape) in specs {
        if name == packed {
            let [out, 8] = shape[..] else {
                panic!("{name} is {shape:?}")
            };
            let module = name.strip_suffix(".weight").unwrap();
            let mut push = |part: &str, dtype, bytes: &[u8]| {
                let name = format!("{module}.{part}");
                tensors.push((name, dtype, vec![out, 1], bytes.repeat(out)));
            };
            push("weight", Dtype::U32, &0x7654_3210u32.to_le_bytes());
            push("scales", Dtype::F16, &0x3800u16.to_le_bytes());
            push("biases", Dtype::F16, &0xBC00u16.to_le_bytes());
        } else {
            // The MLX layout of the Conv3d patch embedding: out, t, h, w, in.
            let shape = if name == PATCH {
                vec![shape[0], 2, 2, 2, 3]
            } else {
                shape.clone()
            };
            let bytes = 1.0f32.to_le_bytes().repeat(shape.iter().product());
            tensors.push((name.clone(), Dtype::F32, shape, bytes));
        }
    }
    let views: HashMap<&str, TensorView<'_>> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
            (name.as_str(), view)
        })
        .collect();
    let bytes = safetensors::serialize(views, None).unwrap();
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

fn check(weights: &[AuxiliaryWeight], schema: &str, packed: &str) {
    for weight in weights {
        let AuxiliaryWeightStorage::Bytes(bytes) = &weight.storage else {
            panic!("{} is not host bytes", weight.name)
        };
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
            .collect();
        if weight.name == packed {
            let row = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
            assert_eq!(values, row.repeat(weight.shape[0]), "{packed}");
        } else {
            assert!(values.iter().all(|v| *v == 1.0), "{}", weight.name);
        }
    }
    let line = schema.lines().find(|line| line.starts_with(packed));
    let line = line.expect("the packed tensor is in the schema");
    assert!(line.ends_with("bits=4;group=8->f32"), "{line}");
}

#[test]
fn a_packed_matrix_decodes_the_same_through_both_loaders() {
    let vision = r#""depth":1,"num_heads":2,"in_channels":3,"patch_size":2,
        "spatial_merge_size":2,"temporal_patch_size":2"#;
    let quant = Some(QuantConfig::affine(4, 8));

    let mut qwen2 = Qwen2VlConfig::from_json_str(&format!(
        r#"{{"model_type":"qwen2_vl","hidden_size":12,
            "vision_config":{{{vision},"embed_dim":8,"mlp_ratio":2}}}}"#
    ))
    .unwrap();
    qwen2.quantization.clone_from(&quant);
    let specs: Vec<_> = qwen2
        .weight_specs()
        .into_iter()
        .map(|spec| (spec.name, spec.shape))
        .collect();
    let packed = "vision_tower.blocks.0.mlp.fc1.weight";
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(dir.path(), &specs, packed);
    let mut observer = CheckpointSourceObserver::default();
    let (weights, schema) =
        crate::qwen2_vl_runtime::load_weights(dir.path(), &qwen2, &mut observer).unwrap();
    check(&weights, &schema, packed);

    let mut qwen3 = Qwen3VlConfig::from_json_str(&format!(
        r#"{{"model_type":"qwen3_vl",
            "text_config":{{"model_type":"qwen3_vl_text","hidden_size":12}},
            "vision_config":{{{vision},"hidden_size":8,"intermediate_size":16,
                "out_hidden_size":12,"num_position_embeddings":16,
                "deepstack_visual_indexes":[0]}}}}"#
    ))
    .unwrap();
    qwen3.quantization = quant;
    let specs: Vec<_> = qwen3
        .weight_specs()
        .into_iter()
        .map(|spec| (spec.name, spec.shape))
        .collect();
    let packed = "vision_tower.blocks.0.mlp.linear_fc1.weight";
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(dir.path(), &specs, packed);
    let mut observer = CheckpointSourceObserver::default();
    let (weights, schema) =
        crate::qwen3_vl_runtime::load_weights(dir.path(), &qwen3, &mut observer).unwrap();
    check(&weights, &schema, packed);
}
