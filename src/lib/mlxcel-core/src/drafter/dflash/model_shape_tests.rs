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

//! Tensor shapes and config values the forward cannot use are load errors
//! (issue #4048): MLX throws on them while it builds the graph, and that ends
//! the process on the first drafted request.

use super::*;
use crate::drafter::DrafterError;
use crate::drafter::dflash::DFlashDrafter;
use crate::dtype;
use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
use crate::layers::{Embedding, Linear};
use crate::weights::quantize_matrices_in_place;

// Matrix widths are multiples of the quantized group size, and no matrix is
// square, so that a swapped one is always wrong.
const WIDTH: i32 = 64;
const INNER: i32 = 192;
const QUERIES: i32 = 256;
const KEYS: i32 = 128;
const HEAD: i32 = 32;
const TAPS: i32 = 2 * WIDTH;
const RANK: i32 = 128;
const VOCAB: i32 = 70;
const DRAFT_VOCAB: i32 = 50;

/// A plain DFlash drafter with a tied head.
fn plain() -> DFlashConfig {
    DFlashConfig {
        hidden_size: WIDTH as usize,
        intermediate_size: INNER as usize,
        num_hidden_layers: 2,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: HEAD as usize,
        vocab_size: VOCAB as usize,
        mask_token_id: VOCAB - 1,
        num_target_layers: None,
        target_layer_ids: vec![0, 1],
        ..DFlashConfig::default()
    }
}

fn dspark() -> DFlashConfig {
    DFlashConfig {
        markov_rank: RANK as usize,
        ..plain()
    }
}

fn filled(shape: &[i32]) -> UniquePtr<MlxArray> {
    ffi::full_f32(shape, 0.01, dtype::FLOAT32)
}

fn put(weights: &mut WeightMap, tensors: &[(&str, &[i32])]) {
    for (name, shape) in tensors {
        weights.insert((*name).to_string(), filled(shape));
    }
}

/// The tensors every drafter has. They are listed here and not read from the
/// checked table, so that the two have to agree.
fn backbone() -> WeightMap {
    let mut weights = WeightMap::new();
    put(
        &mut weights,
        &[
            ("fc.weight", &[WIDTH, TAPS]),
            ("hidden_norm.weight", &[WIDTH]),
            ("norm.weight", &[WIDTH]),
        ],
    );
    for layer in 0..2 {
        let tensors: [(&str, &[i32]); 11] = [
            ("self_attn.q_proj", &[QUERIES, WIDTH]),
            ("self_attn.k_proj", &[KEYS, WIDTH]),
            ("self_attn.v_proj", &[KEYS, WIDTH]),
            ("self_attn.o_proj", &[WIDTH, QUERIES]),
            ("self_attn.q_norm", &[HEAD]),
            ("self_attn.k_norm", &[HEAD]),
            ("mlp.gate_proj", &[INNER, WIDTH]),
            ("mlp.up_proj", &[INNER, WIDTH]),
            ("mlp.down_proj", &[WIDTH, INNER]),
            ("input_layernorm", &[WIDTH]),
            ("post_attention_layernorm", &[WIDTH]),
        ];
        for (name, shape) in tensors {
            put(
                &mut weights,
                &[(&format!("layers.{layer}.{name}.weight"), shape)],
            );
        }
    }
    weights
}

/// [`backbone`] and `more`.
fn with(more: &[(&str, &[i32])]) -> WeightMap {
    let mut weights = backbone();
    put(&mut weights, more);
    weights
}

/// A DSpark drafter that binds nothing from its target. Its confidence head
/// fits nothing, which no draft notices.
fn self_contained() -> WeightMap {
    with(&[
        ("embed_tokens.weight", &[VOCAB, WIDTH]),
        ("lm_head.weight", &[VOCAB, WIDTH]),
        ("markov_head.markov_w1.weight", &[VOCAB, RANK]),
        ("markov_head.markov_w2.weight", &[VOCAB, RANK]),
        ("confidence_head.proj.weight", &[5, 64]),
    ])
}

/// The matrices of [`self_contained`] a draft step uses, without `.weight`.
fn matrices() -> Vec<String> {
    let mut names: Vec<String> = self_contained()
        .iter()
        .filter(|(name, value)| ffi::array_ndim(value) == 2 && !name.starts_with("confidence_head"))
        .map(|(name, _)| name.trim_end_matches(".weight").to_string())
        .collect();
    names.sort();
    names
}

/// Every checkpoint form the loader takes.
fn forms() -> Vec<(&'static str, DFlashConfig, WeightMap)> {
    let untied = |config: DFlashConfig| DFlashConfig {
        tie_word_embeddings: false,
        ..config
    };
    let markov: [(&str, &[i32]); 2] = [
        ("markov_head.markov_w1.weight", &[VOCAB, RANK]),
        ("markov_head.markov_w2.weight", &[VOCAB, RANK]),
    ];
    let mut reduced = with(&[
        ("lm_head.weight", &[DRAFT_VOCAB, WIDTH]),
        ("markov_head.markov_w1.weight", &[VOCAB, RANK]),
        ("markov_head.markov_w2.weight", &[DRAFT_VOCAB, RANK]),
    ]);
    reduced.insert(
        "d2t".to_string(),
        ffi::from_slice_i32(&[20; DRAFT_VOCAB as usize], &[DRAFT_VOCAB]),
    );
    let mut biased = self_contained();
    for name in matrices() {
        let rows = ffi::array_shape(&biased[&format!("{name}.weight")])[0];
        if !name.contains("embed_tokens") && !name.ends_with("markov_w1") {
            put(&mut biased, &[(&format!("{name}.bias"), &[rows])]);
        }
    }
    vec![
        ("tied, bound embedding", plain(), backbone()),
        ("bound embedding and head", untied(plain()), backbone()),
        (
            // Plain DFlash does not hold the table to `vocab_size`.
            "own tied embedding",
            plain(),
            with(&[("embed_tokens.weight", &[VOCAB + 3, WIDTH])]),
        ),
        (
            "own embedding and head",
            untied(plain()),
            with(&[
                ("embed_tokens.weight", &[VOCAB, WIDTH]),
                ("lm_head.weight", &[VOCAB - 3, WIDTH]),
            ]),
        ),
        ("DSpark, bound embedding", dspark(), with(&markov)),
        ("self-contained DSpark", untied(dspark()), self_contained()),
        (
            "reduced draft vocabulary",
            DFlashConfig {
                draft_vocab_size: Some(DRAFT_VOCAB as usize),
                ..untied(dspark())
            },
            reduced,
        ),
        (
            "biases",
            DFlashConfig {
                attention_bias: true,
                ..untied(dspark())
            },
            biased,
        ),
    ]
}

/// Bind what the checkpoint lacks and draft two rounds of three tokens.
fn draft(mut model: DFlashDraftModel) -> Vec<i32> {
    if model.needs_embed_binding() {
        let table = Embedding::new(filled(&[VOCAB, WIDTH]));
        model.bind_target_embedding(UnifiedEmbedding::Regular(table));
    }
    if model.needs_lm_head_binding() {
        let head = Linear::new(filled(&[VOCAB, WIDTH]), None);
        model.bind_target_lm_head(Some(UnifiedLinear::Regular(head)));
    }
    let mut cache = model.make_cache();
    let mut tokens = model.draft_block(1, &filled(&[1, 5, TAPS]), &mut cache, 4);
    tokens.extend(model.draft_block(2, &filled(&[1, 2, TAPS]), &mut cache, 4));
    tokens
}

fn refusal(what: &str, weights: &WeightMap, config: DFlashConfig) -> String {
    DFlashDraftModel::from_weights(weights, config)
        .err()
        .unwrap_or_else(|| panic!("{what}: the checkpoint loads"))
}

#[test]
fn every_accepted_form_loads_and_drafts() {
    for bits in [None, Some(8), Some(4)] {
        for (what, config, mut weights) in forms() {
            if let Some(bits) = bits {
                quantize_matrices_in_place(&mut weights, DRAFTER_GROUP_SIZE, bits).expect("pack");
            }
            let model = DFlashDraftModel::from_weights(&weights, config)
                .unwrap_or_else(|error| panic!("{what}, {bits:?} bits: {error}"));
            let tokens = draft(model);
            assert_eq!(tokens.len(), 6, "{what}, {bits:?} bits");
            assert!(tokens.iter().all(|id| (0..VOCAB + 3).contains(id)));
        }
    }
}

/// The same for the block-float layouts, with the per-tensor scale a ModelOpt
/// NVFP4 export carries. A table is read as MXFP4 whatever it is, so the other
/// two layouts are refused there: MLX throws at the first lookup.
#[test]
fn block_float_matrices_draft_and_tables_must_be_mxfp4() {
    for (mode, kind, group, bits) in [
        ("nvfp4", QuantMode::Nvfp4, 16, 4),
        ("mxfp4", QuantMode::Mxfp4, 32, 4),
        ("mxfp8", QuantMode::Mxfp8, 32, 8),
    ] {
        if quant_mode_support(kind) != QuantModeSupport::Native {
            continue;
        }
        let pack = |weights: &mut WeightMap, name: &str| {
            let dense = &weights[&format!("{name}.weight")];
            let packed = ffi::quantize_weights_with_mode(dense, group, bits, mode);
            weights.insert(format!("{name}.weight"), ffi::quantized_weights_w(&packed));
            weights.insert(
                format!("{name}.scales"),
                ffi::quantized_weights_scales(&packed),
            );
        };
        let tables = ["embed_tokens", "markov_head.markov_w1"];
        let mut weights = self_contained();
        for name in matrices() {
            if !tables.contains(&name.as_str()) {
                pack(&mut weights, &name);
            }
        }
        if mode == "nvfp4" {
            put(&mut weights, &[("fc.global_scale", &[1])]);
        }
        let model = DFlashDraftModel::from_weights(&weights, dspark()).expect(mode);
        assert_eq!(draft(model).len(), 6, "{mode}");

        for table in tables {
            let mut weights = self_contained();
            pack(&mut weights, table);
            let loaded = DFlashDraftModel::from_weights(&weights, dspark());
            match loaded {
                Ok(model) if mode == "mxfp4" => assert_eq!(draft(model).len(), 6),
                Err(error) if mode != "mxfp4" => assert!(error.contains(table), "{error}"),
                Ok(_) => panic!("{mode} {table} loads"),
                Err(error) => panic!("{mode}: {error}"),
            }
        }
        if mode == "nvfp4" {
            put(&mut weights, &[("fc.global_scale", &[2])]);
            let error = refusal("global scale", &weights, dspark());
            assert!(error.contains("fc.global_scale"), "{error}");
        }
    }
}

#[test]
fn a_tensor_of_another_shape_is_refused_by_name() {
    let (_, config, weights) = forms().pop().expect("the form with biases");
    let mut names: Vec<&String> = weights
        .keys()
        .filter(|name| !name.starts_with("confidence_head"))
        .collect();
    names.sort();
    for name in names {
        let shape = ffi::array_shape(&weights[name]);
        let mut wrong: Vec<Vec<i32>> = (0..shape.len())
            .map(|axis| {
                let mut longer = shape.clone();
                longer[axis] += 1;
                longer
            })
            .collect();
        wrong.push([&[1], shape.as_slice()].concat());
        wrong.push([shape.as_slice(), &[1]].concat());
        if let [rows, columns] = shape[..] {
            wrong.push(vec![columns, rows]);
            wrong.push(vec![rows * columns]);
        }
        for wrong in wrong {
            let (_, _, mut weights) = forms().pop().expect("form");
            weights.insert(name.clone(), filled(&wrong));
            let error = refusal(&format!("{name} {wrong:?}"), &weights, config.clone());
            assert!(error.contains(name.as_str()), "{name} {wrong:?}: {error}");
            // The vocabulary axis and the Markov factors had checks already,
            // and those name the numbers without the list.
            if name.starts_with("layers.") || name.starts_with("fc.") {
                assert!(error.contains(&format!("{wrong:?}")), "{error}");
                assert!(error.contains(&format!("{shape:?}")), "{error}");
            }
        }
    }
}

/// Without a Markov head no row count is known, but the width is, and a table
/// without rows has no token to choose.
#[test]
fn a_plain_drafters_own_table_and_head_are_refused_by_width() {
    for name in ["embed_tokens.weight", "lm_head.weight"] {
        for shape in [&[VOCAB, WIDTH + 1][..], &[VOCAB], &[0, WIDTH]] {
            let error = refusal(name, &with(&[(name, shape)]), plain());
            assert!(error.contains(name), "{error}");
        }
    }
}

#[test]
fn a_quantized_matrix_packed_for_another_shape_is_refused_by_name() {
    for bits in [4, 8] {
        let packed = || {
            let mut weights = self_contained();
            quantize_matrices_in_place(&mut weights, DRAFTER_GROUP_SIZE, bits).expect("pack");
            weights
        };
        for name in matrices() {
            let key = |part: &str| format!("{name}.{part}");
            let refused = |what: &str, change: &dyn Fn(&mut WeightMap)| {
                let mut weights = packed();
                change(&mut weights);
                let error = refusal(&format!("{name} {bits} {what}"), &weights, dspark());
                assert!(error.contains(&name), "{name} {bits} {what}: {error}");
            };
            let dense = ffi::array_shape(&self_contained()[&key("weight")]);
            let (rows, columns) = (dense[0], dense[1]);

            // Each tensor of the triple on its own.
            for part in ["weight", "scales", "biases"] {
                let found = packed().remove(&key(part)).expect(part);
                let (kind, shape) = (ffi::array_dtype(&found), ffi::array_shape(&found));
                for (rows, columns) in [
                    (shape[0] + 1, shape[1]),
                    (shape[0], shape[1] + 1),
                    (shape[0], shape[1] * 2),
                ] {
                    // Twice the words of a 4-bit matrix are an 8-bit one.
                    if (part, bits, columns) == ("weight", 4, shape[1] * 2) {
                        continue;
                    }
                    refused(&format!("{part} [{rows}, {columns}]"), &|weights| {
                        weights.insert(key(part), ffi::zeros(&[rows, columns], kind));
                    });
                }
            }

            // All three agree, on a shape the config does not give.
            for (rows, columns) in [(rows, columns + 64), (rows + 1, columns)] {
                refused(&format!("packed [{rows}, {columns}]"), &|weights| {
                    let dense = filled(&[rows, columns]);
                    let packed = ffi::quantize_weights(&dense, DRAFTER_GROUP_SIZE, bits);
                    weights.insert(key("weight"), ffi::quantized_weights_w(&packed));
                    weights.insert(key("scales"), ffi::quantized_weights_scales(&packed));
                    weights.insert(key("biases"), ffi::quantized_weights_biases(&packed));
                });
            }
            refused("three axes", &|weights| {
                for part in ["weight", "scales", "biases"] {
                    let flat = weights.remove(&key(part)).expect(part);
                    let shape = [&[1], ffi::array_shape(&flat).as_slice()].concat();
                    weights.insert(key(part), ffi::reshape(&flat, &shape));
                }
            });

            // MLX takes uint32 words and floating point scales only.
            for (part, kind) in [("weight", dtype::FLOAT32), ("scales", dtype::INT32)] {
                refused(&format!("{part} of kind {kind}"), &|weights| {
                    let cast = ffi::astype(&weights[&key(part)], kind);
                    weights.insert(key(part), cast);
                });
            }
        }
    }
}

/// MLX has no norm, rotation or packed product for a complex activation, and
/// one complex tensor makes every activation after it complex.
#[test]
fn a_tensor_that_is_not_floating_point_is_refused_by_name() {
    let (_, config, dense) = forms().pop().expect("the form with biases");
    let mut packed = self_contained();
    quantize_matrices_in_place(&mut packed, DRAFTER_GROUP_SIZE, 4).expect("pack");
    for (weights, config) in [(dense, config), (packed, dspark())] {
        let mut names: Vec<&String> = weights
            .keys()
            .filter(|name| !name.starts_with("confidence_head"))
            .collect();
        names.sort();
        for name in names {
            for kind in [dtype::COMPLEX64, dtype::UINT8] {
                let mut wrong: WeightMap = weights
                    .iter()
                    .map(|(name, value)| (name.clone(), ffi::copy(value)))
                    .collect();
                wrong.insert(name.clone(), ffi::astype(&weights[name], kind));
                let error = refusal(&format!("{name} {kind}"), &wrong, config.clone());
                let name = name.trim_end_matches(".scales");
                assert!(error.contains(name), "{name} {kind}: {error}");
            }
        }
    }
}

#[test]
fn config_values_the_forward_cannot_use_are_refused_by_name() {
    type Change = fn(&mut DFlashConfig, usize);
    let sizes: [(&str, Change); 5] = [
        ("hidden_size", |c, value| c.hidden_size = value),
        ("intermediate_size", |c, value| c.intermediate_size = value),
        ("head_dim", |c, value| c.head_dim = value),
        ("num_attention_heads", |c, value| {
            c.num_attention_heads = value;
        }),
        ("num_key_value_heads", |c, value| {
            c.num_key_value_heads = value;
        }),
    ];
    for (name, change) in sizes {
        for value in [0, 1 << 31, 1 << 32, usize::MAX] {
            let mut config = plain();
            change(&mut config, value);
            let error = refusal(&format!("{name} {value}"), &backbone(), config);
            assert!(error.contains(name), "{name} {value}: {error}");
        }
    }
    for rank in [1 << 31, 1 << 62, usize::MAX] {
        let mut weights = self_contained();
        quantize_matrices_in_place(&mut weights, DRAFTER_GROUP_SIZE, 4).expect("pack");
        let config = DFlashConfig {
            markov_rank: rank,
            ..plain()
        };
        let error = refusal("markov_rank", &weights, config);
        assert!(error.contains("markov_rank"), "{error}");
    }
    for (what, change) in [
        (
            "target_layer_ids",
            (|c| c.target_layer_ids.clear()) as fn(&mut DFlashConfig),
        ),
        ("layers.2.", |c| c.num_hidden_layers = usize::MAX),
        ("head_dim 3", |c| c.head_dim = 3),
        ("3 key and value heads", |c| c.num_key_value_heads = 3),
    ] {
        let mut config = plain();
        change(&mut config);
        let error = refusal(what, &backbone(), config);
        assert!(error.contains(what), "{error}");
    }
}

/// MLX looks up a packed table with a kernel of the scales' type and reads the
/// biases as that type too, past their end when they are narrower. Its packed
/// product converts both first, so a matrix may mix them.
#[test]
fn a_packed_table_needs_scales_and_biases_of_one_type() {
    let tables = ["embed_tokens", "markov_head.markov_w1"];
    let mixed = |names: &[String], scales: i32, biases: i32| {
        let mut weights = self_contained();
        quantize_matrices_in_place(&mut weights, DRAFTER_GROUP_SIZE, 4).expect("pack");
        for name in names {
            for (part, kind) in [("scales", scales), ("biases", biases)] {
                let key = format!("{name}.{part}");
                let cast = ffi::astype(&weights[&key], kind);
                weights.insert(key, cast);
            }
        }
        weights
    };
    for (scales, biases) in [
        (dtype::FLOAT32, dtype::FLOAT16),
        (dtype::FLOAT16, dtype::FLOAT32),
        (dtype::BFLOAT16, dtype::FLOAT16),
    ] {
        for table in tables {
            let weights = mixed(&[table.to_string()], scales, biases);
            let error = refusal(table, &weights, dspark());
            assert!(error.contains(&format!("{table}.biases")), "{error}");
        }
        let mut others = matrices();
        others.retain(|name| !tables.contains(&name.as_str()));
        let model = DFlashDraftModel::from_weights(&mixed(&others, scales, biases), dspark())
            .expect("matrices of mixed types");
        assert_eq!(draft(model).len(), 6);
    }
}

/// Write a drafter's files and load them.
fn load(weights: WeightMap, config: &DFlashConfig) -> Result<DFlashDrafter, DrafterError> {
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (name, value) in weights {
        let shape = ffi::array_shape(&value);
        let start = end;
        end += 4 * shape.iter().product::<i32>();
        header.insert(
            name,
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.resize(file.len() + end as usize, 0);
    let dir = tempfile::tempdir().expect("folder");
    std::fs::write(dir.path().join("model.safetensors"), file).expect("weights");
    let config = serde_json::to_vec(config).expect("config");
    std::fs::write(dir.path().join("config.json"), config).expect("config");
    DFlashDrafter::load(dir.path())
}

fn load_failure(weights: WeightMap, config: &DFlashConfig) -> String {
    match load(weights, config).err() {
        Some(DrafterError::LoadFailed { reason }) => reason,
        Some(other) => panic!("another error: {other}"),
        None => panic!("the drafter loads"),
    }
}

/// The file of issue #4048: a `q_proj` with its values in another shape.
#[test]
fn a_damaged_file_is_a_load_failure() {
    let file = |q_proj: &[i32]| with(&[("layers.0.self_attn.q_proj.weight", q_proj)]);
    load(file(&[QUERIES, WIDTH]), &plain()).expect("the undamaged file");
    assert_eq!(
        load_failure(file(&[QUERIES / 2, WIDTH * 2]), &plain()),
        "layers.0.self_attn.q_proj.weight has shape [128, 128], but config.json gives it [256, 64]"
    );
}

/// Every draft looks up `mask_token_id`, and MLX reads past a table that has
/// no such row. A negative id counts from the end.
#[test]
fn an_own_table_without_the_mask_token_is_a_load_failure() {
    let masked = |mask_token_id| DFlashConfig {
        mask_token_id,
        ..plain()
    };
    let file = || with(&[("embed_tokens.weight", &[VOCAB, WIDTH])]);
    for mask in [0, VOCAB - 1, -1, -VOCAB] {
        load(file(), &masked(mask)).unwrap_or_else(|error| panic!("{mask}: {error}"));
    }
    for mask in [VOCAB, i32::MAX, -VOCAB - 1, i32::MIN] {
        let reason = load_failure(file(), &masked(mask));
        assert!(reason.contains("embed_tokens.weight"), "{reason}");
        assert!(
            reason.contains(&format!("mask_token_id {mask}")),
            "{reason}"
        );
    }
    load(backbone(), &masked(VOCAB)).expect("the target's table is not known yet");
}
