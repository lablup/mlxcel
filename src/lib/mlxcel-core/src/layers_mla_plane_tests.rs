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

//! An MLA per-head plane that disagrees with the config, or a dense one that
//! is not a 3-D float tensor, is refused at load with an error naming the
//! tensor (issue #4115). Before, each loaded cleanly and aborted the process
//! inside MLX at the first forward.

use super::{MlaPlaneDims, check_mla_plane_dims};
use crate::layers::MultiLinear;
use crate::weights::WeightMap;
use crate::{dtype, ffi};

/// `[heads, out, in]` of a DeepSeek-style `embed_q`: 2 heads, kv_lora_rank 64,
/// qk_nope 32. `unembed_out` is `[2, 16, 64]` (v_head 16).
const DIMS: MlaPlaneDims = MlaPlaneDims {
    heads: 2,
    kv_lora_rank: 64,
    qk_nope: 32,
    v_head: 16,
};

fn dense(shape: &[i32]) -> cxx::UniquePtr<ffi::MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.01).collect();
    ffi::from_slice_f32(&data, shape)
}

/// Insert `{prefix}.weight` (and, when `bits` is given, the affine
/// `.scales` / `.biases`) quantized from a dense `shape` plane.
fn insert_plane(weights: &mut WeightMap, prefix: &str, shape: &[i32], bits: Option<i32>) {
    let w = dense(shape);
    match bits {
        None => {
            weights.insert(format!("{prefix}.weight"), w);
        }
        Some(bits) => {
            let q = crate::quantize_weights(&w, 32, bits);
            weights.insert(format!("{prefix}.weight"), crate::quantized_weights_w(&q));
            weights.insert(
                format!("{prefix}.scales"),
                crate::quantized_weights_scales(&q),
            );
            weights.insert(
                format!("{prefix}.biases"),
                crate::quantized_weights_biases(&q),
            );
        }
    }
}

fn pair(embed: &[i32], unembed: &[i32], bits: Option<i32>) -> WeightMap {
    let mut weights = WeightMap::new();
    insert_plane(&mut weights, "attn.embed_q", embed, bits);
    insert_plane(&mut weights, "attn.unembed_out", unembed, bits);
    weights
}

fn load_err(weights: &WeightMap, bits: i32) -> String {
    match MultiLinear::load_mla_pair(weights, "attn", 32, bits, DIMS) {
        Ok(_) => panic!("a plane that disagrees with the config must be refused"),
        Err(e) => e,
    }
}

#[test]
fn honest_pairs_load_and_run_dense_quantized_and_overridden() {
    // Dense, 4-bit as declared, and an 8-bit per-path override under a 4-bit
    // default (issue #2356): the logical input width is unpacked at the bits
    // the loader resolved, so the override still loads.
    for (bits, declared) in [(None, 4), (Some(4), 4), (Some(8), 4)] {
        let weights = pair(&[2, 64, 32], &[2, 16, 64], bits);
        let (embed_q, unembed_out) =
            MultiLinear::load_mla_pair(&weights, "attn", 32, declared, DIMS)
                .unwrap_or_else(|e| panic!("honest {bits:?} pair must load: {e}"));
        let q_nope = dense(&[1, 2, 3, 32]);
        let latent = embed_q.forward(&q_nope);
        assert_eq!(ffi::array_shape(&latent), vec![1, 2, 3, 64]);
        let keys = embed_q.forward_no_transpose(&dense(&[1, 1, 3, 64]));
        assert_eq!(ffi::array_shape(&keys), vec![1, 2, 3, 32]);
        let out = unembed_out.forward(&latent);
        ffi::eval(&out);
        assert_eq!(ffi::array_shape(&out), vec![1, 2, 3, 16]);
    }
}

#[test]
fn wrong_head_count_is_refused() {
    for bits in [None, Some(4)] {
        let err = load_err(&pair(&[3, 64, 32], &[2, 16, 64], bits), 4);
        assert!(
            err.contains("attn.embed_q.weight") && err.contains("head count"),
            "{bits:?}: {err}"
        );
    }
}

#[test]
fn wrong_input_width_is_refused_quantized_and_dense() {
    for bits in [None, Some(4)] {
        // embed_q's input is qk_nope (32); 64 is self-consistent but wrong.
        let err = load_err(&pair(&[2, 64, 64], &[2, 16, 64], bits), 4);
        assert!(
            err.contains("attn.embed_q.weight") && err.contains("input width"),
            "{bits:?}: {err}"
        );
        // unembed_out's input is kv_lora_rank (64).
        let err = load_err(&pair(&[2, 64, 32], &[2, 16, 32], bits), 4);
        assert!(
            err.contains("attn.unembed_out.weight") && err.contains("input width"),
            "{bits:?}: {err}"
        );
    }
}

#[test]
fn wrong_output_width_is_refused() {
    for bits in [None, Some(4)] {
        let err = load_err(&pair(&[2, 64, 32], &[2, 32, 64], bits), 4);
        assert!(
            err.contains("attn.unembed_out.weight") && err.contains("output width"),
            "{bits:?}: {err}"
        );
    }
}

#[test]
fn dense_plane_of_wrong_rank_is_refused_at_load() {
    for shape in [&[4096][..], &[128, 32][..], &[1, 2, 64, 32][..]] {
        let mut weights = WeightMap::new();
        weights.insert("attn.embed_q.weight".into(), dense(shape));
        let err = match MultiLinear::from_weights(&weights, "attn.embed_q", 32, 4) {
            Ok(_) => panic!("a {shape:?} dense plane must be refused"),
            Err(e) => e,
        };
        assert!(
            err.contains("attn.embed_q.weight") && err.contains("3-D"),
            "{shape:?}: {err}"
        );
    }
}

#[test]
fn dense_integer_plane_is_refused_at_load() {
    for dt in [dtype::INT32, dtype::UINT32, dtype::UINT8] {
        let mut weights = WeightMap::new();
        weights.insert("attn.embed_q.weight".into(), ffi::zeros(&[2, 64, 32], dt));
        let err = match MultiLinear::from_weights(&weights, "attn.embed_q", 32, 4) {
            Ok(_) => panic!("a {} dense plane must be refused", dtype::name(dt)),
            Err(e) => e,
        };
        assert!(
            err.contains("attn.embed_q.weight") && err.contains(dtype::name(dt)),
            "{err}"
        );
    }
    for dt in [dtype::FLOAT32, dtype::FLOAT16, dtype::BFLOAT16] {
        let mut weights = WeightMap::new();
        weights.insert("attn.embed_q.weight".into(), ffi::zeros(&[2, 64, 32], dt));
        MultiLinear::from_weights(&weights, "attn.embed_q", 32, 4)
            .unwrap_or_else(|e| panic!("a {} plane must load: {e}", dtype::name(dt)));
    }
}

#[test]
fn hand_built_dense_pair_is_checked_too() {
    // Bailing hybrid and Omoikane build a `Regular` pair from a split
    // `kv_b_proj` without `from_weights`; `check_mla_pair` still sees it.
    let good = |shape: &[i32]| {
        MultiLinear::Regular(crate::layers::RegularMultiLinear {
            weight: dense(shape),
        })
    };
    MultiLinear::check_mla_pair(&good(&[2, 64, 32]), &good(&[2, 16, 64]), "attn", DIMS)
        .expect("an honest split must pass");
    let err = MultiLinear::check_mla_pair(&good(&[2, 64, 32]), &good(&[2, 64, 16]), "attn", DIMS)
        .expect_err("a transposed unembed_out must be refused");
    assert!(err.contains("attn.unembed_out.weight"), "{err}");
}

#[test]
fn shape_check_reads_resolved_bits_and_rank() {
    // 3-bit packs whole groups, so 12 words at 3 bits are 128 inputs.
    check_mla_plane_dims("p", &[2, 4, 12], Some(3), 2, 4, 128).expect("3-bit width");
    let err = check_mla_plane_dims("p", &[8, 128], Some(4), 2, 4, 128).unwrap_err();
    assert!(err.contains("p.weight") && err.contains("3-D"), "{err}");
    let err = check_mla_plane_dims("p", &[2, 4, 16], Some(0), 2, 4, 128).unwrap_err();
    assert!(err.contains("bits"), "{err}");
}
