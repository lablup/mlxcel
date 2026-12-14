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

//! Configs and tensors that would throw inside MLX, or size an allocation, are
//! refused by name.

use super::*;
use crate::{dtype, ffi};

fn config() -> DFlashConfig {
    DFlashConfig {
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 2,
        vocab_size: 10,
        markov_rank: 3,
        target_layer_ids: vec![0, 1],
        ..DFlashConfig::default()
    }
}

fn weights() -> WeightMap {
    tensor_shapes(&config())
        .expect("shapes")
        .into_iter()
        .map(|(name, shape)| (name, ffi::zeros(&shape, dtype::BFLOAT16)))
        .collect()
}

#[test]
fn only_the_tensors_the_drafter_runs_are_taken() {
    let mut given = weights();
    let count = given.len();
    for name in ["confidence_head.proj.weight", "fc.scales", "extra.weight"] {
        given.insert(name.to_string(), ffi::zeros(&[0, 64], dtype::INT32));
    }
    let taken = take_dspark_tensors(given, &config()).expect("taken");
    assert_eq!(taken.len(), count);
    assert_eq!(ffi::array_shape(&taken["fc.weight"]), [8, 16]);
}

#[test]
fn a_tensor_of_another_shape_or_kind_is_refused_by_name() {
    let names: Vec<String> = weights().into_keys().collect();
    for name in &names {
        let shape = ffi::array_shape(&weights()[name]);
        let mut longer = shape.clone();
        longer[0] += 1;
        let mut flat = shape.clone();
        flat.push(1);
        for (shape, kind) in [
            (&longer, dtype::BFLOAT16),
            (&flat, dtype::BFLOAT16),
            (&shape, dtype::UINT32),
        ] {
            let mut changed = weights();
            changed.insert(name.clone(), ffi::zeros(shape, kind));
            let error = take_dspark_tensors(changed, &config())
                .err()
                .expect("refused");
            assert!(error.contains(name.as_str()), "{error}");
        }
        let mut missing = weights();
        missing.remove(name);
        assert!(take_dspark_tensors(missing, &config()).is_err(), "{name}");
    }
}

#[test]
fn dimensions_nothing_can_run_are_refused_by_name() {
    check_dspark_dimensions(&config()).expect("usable");
    type Change = fn(&mut DFlashConfig, usize);
    let fields: [(&str, Change); 7] = [
        ("hidden_size", |config, value| config.hidden_size = value),
        ("intermediate_size", |config, value| {
            config.intermediate_size = value;
        }),
        ("vocab_size", |config, value| config.vocab_size = value),
        ("markov_rank", |config, value| config.markov_rank = value),
        ("head_dim", |config, value| config.head_dim = value),
        ("num_attention_heads", |config, value| {
            config.num_attention_heads = value;
        }),
        ("num_key_value_heads", |config, value| {
            config.num_key_value_heads = value;
        }),
    ];
    for (name, change) in fields {
        for value in [0, 1 << 31, 1 << 32, usize::MAX] {
            let mut config = config();
            change(&mut config, value);
            let error = check_dspark_dimensions(&config).expect_err(name);
            assert!(error.contains(name), "{name} {value}: {error}");
        }
    }
    let refused = |change: fn(&mut DFlashConfig)| {
        let mut config = config();
        change(&mut config);
        check_dspark_dimensions(&config).expect_err("refused")
    };
    assert!(refused(|c| c.num_hidden_layers = 0).contains("0 layers, not 1 to 64"));
    assert!(refused(|c| c.num_hidden_layers = usize::MAX).contains("layers, not 1 to 64"));
    assert!(refused(|c| c.head_dim = 3).contains("head_dim 3"));
    assert!(refused(|c| c.num_key_value_heads = 3).contains("3 key and value heads"));
    assert!(refused(|c| c.target_layer_ids.clear()).contains("target_layer_ids"));
    assert!(refused(|c| c.attention_bias = true).contains("attention_bias"));
    assert!(refused(|c| c.draft_vocab_size = Some(5)).contains("draft_vocab_size"));
}
