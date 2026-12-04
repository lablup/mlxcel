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

//! The name map is checked here; that it reproduces the published Diffusers
//! `vae/` tensors and their encode and decode is checked on the real package
//! in `parity_tests.rs`.

use super::*;

fn map(key: &str) -> Option<String> {
    bfl_vae_key(key, 4).unwrap()
}

#[test]
fn bfl_autoencoder_names_map_to_diffusers() {
    for (bfl, diffusers) in [
        ("bn.running_mean", "bn.running_mean"),
        ("bn.running_var", "bn.running_var"),
        ("encoder.quant_conv.weight", "quant_conv.weight"),
        ("decoder.post_quant_conv.bias", "post_quant_conv.bias"),
        ("encoder.conv_in.weight", "encoder.conv_in.weight"),
        ("decoder.conv_out.bias", "decoder.conv_out.bias"),
        ("encoder.norm_out.weight", "encoder.conv_norm_out.weight"),
        ("decoder.norm_out.bias", "decoder.conv_norm_out.bias"),
        (
            "encoder.mid.block_1.conv1.weight",
            "encoder.mid_block.resnets.0.conv1.weight",
        ),
        (
            "decoder.mid.block_2.norm2.bias",
            "decoder.mid_block.resnets.1.norm2.bias",
        ),
        (
            "encoder.mid.attn_1.norm.weight",
            "encoder.mid_block.attentions.0.group_norm.weight",
        ),
        (
            "decoder.mid.attn_1.q.weight",
            "decoder.mid_block.attentions.0.to_q.weight",
        ),
        (
            "decoder.mid.attn_1.proj_out.bias",
            "decoder.mid_block.attentions.0.to_out.0.bias",
        ),
        (
            "encoder.down.1.block.0.nin_shortcut.weight",
            "encoder.down_blocks.1.resnets.0.conv_shortcut.weight",
        ),
        (
            "encoder.down.2.downsample.conv.weight",
            "encoder.down_blocks.2.downsamplers.0.conv.weight",
        ),
        // BFL counts decoder levels from the output; Diffusers from the input.
        (
            "decoder.up.0.block.2.conv2.weight",
            "decoder.up_blocks.3.resnets.2.conv2.weight",
        ),
        (
            "decoder.up.3.upsample.conv.bias",
            "decoder.up_blocks.0.upsamplers.0.conv.bias",
        ),
        (
            "decoder.up.0.block.0.nin_shortcut.bias",
            "decoder.up_blocks.3.resnets.0.conv_shortcut.bias",
        ),
    ] {
        assert_eq!(map(bfl).as_deref(), Some(diffusers), "{bfl}");
    }
    assert_eq!(map("bn.num_batches_tracked"), None);
}

#[test]
fn unknown_autoencoder_names_are_errors() {
    for key in [
        "encoder.mid.attn_1.out.weight",
        "decoder.up.4.block.0.conv1.weight",
        "decoder.up.x.block.0.conv1.weight",
        "decoder.up.1.downsample.conv.weight",
        "vae.encoder.conv_in.weight",
        "transformer.blocks.0.weight",
    ] {
        let e = bfl_vae_key(key, 4).unwrap_err().to_string();
        assert!(e.contains(key), "{e}");
    }
}

#[test]
fn attention_kernels_become_linear_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut raw = WeightMap::new();
    raw.insert(
        "encoder.mid.attn_1.k.weight".into(),
        mlxcel_core::zeros(&[8, 8, 1, 1], dtype::FLOAT32),
    );
    raw.insert(
        "encoder.conv_in.weight".into(),
        mlxcel_core::zeros(&[8, 3, 3, 3], dtype::FLOAT32),
    );
    raw.insert(
        "bn.num_batches_tracked".into(),
        mlxcel_core::zeros(&[1], dtype::INT32),
    );
    let out = bfl_vae_to_diffusers(raw, 4).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(
        mlxcel_core::array_shape(&out["encoder.mid_block.attentions.0.to_k.weight"]),
        vec![8, 8]
    );
    // Convolutions keep their kernels; the VAE loader transposes them.
    assert_eq!(
        mlxcel_core::array_shape(&out["encoder.conv_in.weight"]),
        vec![8, 3, 3, 3]
    );

    let mut bad = WeightMap::new();
    bad.insert(
        "encoder.mid.attn_1.q.weight".into(),
        mlxcel_core::zeros(&[8, 8, 3, 3], dtype::FLOAT32),
    );
    let e = bfl_vae_to_diffusers(bad, 4).err().unwrap().to_string();
    assert!(e.contains("1x1"), "{e}");
}
