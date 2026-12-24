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

//! The absorbed MLA decode against the expanded one (issue #4251).
//!
//! Both forms take the same arguments, so each test evaluates the two graphs
//! on the same random weights and cache and compares the logits.

use super::config::Config;
use super::hlo_eval_tests::{Eval, Tensor};
use super::mla_config::{MLA_ABSORB_DEFAULT, mla_absorb_with_override};
use super::model::emit_decode_buffer_abi;
use super::{Precision, ProjectionLayout, emit_decode_ragged_with, emit_decode_with, emit_prefill};
use mlxcel_model_spec::mla::KvLayout;

const CAPACITY: usize = 19;

/// A two-layer DeepSeek-V2 (direct `q_proj`, fused `kv_b_proj`, interleaved
/// RoPE) whose layers are both dense. The head count, the per-head widths, the
/// latent rank and [`CAPACITY`] all differ, so a swapped axis changes a shape.
const DEEPSEEK_V2: &str = r#"{"model_type":"deepseek_v2","hidden_size":22,
    "intermediate_size":17,"moe_intermediate_size":6,"num_hidden_layers":2,
    "num_attention_heads":3,"num_key_value_heads":3,"q_lora_rank":null,"kv_lora_rank":9,
    "qk_nope_head_dim":7,"qk_rope_head_dim":4,"v_head_dim":5,"first_k_dense_replace":2,
    "moe_layer_freq":1,"n_routed_experts":8,"num_experts_per_tok":2,"n_shared_experts":1,
    "norm_topk_prob":false,"routed_scaling_factor":1.0,"scoring_func":"softmax",
    "topk_method":"greedy","rms_norm_eps":1e-06,"rope_theta":10000,"hidden_act":"silu",
    "attention_bias":false,"tie_word_embeddings":false,"vocab_size":10}"#;

/// A two-layer dense GLM-4.7-Flash (q LoRA) in the split `embed_q` /
/// `unembed_out` layout its mlx-lm conversion ships.
const GLM_4_7_FLASH: &str = r#"{"model_type":"glm4_moe_lite","hidden_size":22,
    "intermediate_size":17,"moe_intermediate_size":6,"num_hidden_layers":2,
    "num_attention_heads":3,"num_key_value_heads":3,"q_lora_rank":8,"kv_lora_rank":9,
    "qk_nope_head_dim":7,"qk_rope_head_dim":4,"v_head_dim":5,"first_k_dense_replace":2,
    "n_group":1,"topk_group":1,"n_routed_experts":8,"num_experts_per_tok":2,
    "n_shared_experts":1,"norm_topk_prob":true,"routed_scaling_factor":1.8,
    "topk_method":"noaux_tc","rms_norm_eps":1e-05,"rope_theta":1000000,
    "hidden_act":"silu","attention_bias":false,"tie_word_embeddings":false,
    "vocab_size":10}"#;

fn config(json: &str, kv_layout: KvLayout, projection: ProjectionLayout) -> Config {
    let mut c = Config::from_json_str(json)
        .unwrap_or_else(|e| panic!("parses: {e}"))
        .with_context_capacity(CAPACITY)
        .unwrap();
    c.projection_layout = projection;
    let mla = c.mla.as_mut().expect("an MLA family");
    assert!(!mla.absorb_decode, "a parsed config expands");
    mla.kv_layout = kv_layout;
    c
}

fn absorbed(c: &Config) -> Config {
    let mut c = c.clone();
    c.mla.as_mut().expect("an MLA family").absorb_decode = true;
    c
}

/// The two families, in both projection layouts the engines emit.
fn configs() -> Vec<(String, Config)> {
    let mut out = Vec::new();
    for projection in [ProjectionLayout::OutIn, ProjectionLayout::InOut] {
        for (name, json, kv) in [
            ("deepseek_v2 fused", DEEPSEEK_V2, KvLayout::Fused),
            ("glm4_moe_lite split", GLM_4_7_FLASH, KvLayout::Split),
        ] {
            let c = config(json, kv, projection);
            out.push((format!("{name} {projection:?}"), c));
        }
    }
    out
}

/// A xorshift stream of values in `[-1, 1)`.
struct Random(u64);

impl Random {
    fn tensor(&mut self, shape: Vec<usize>) -> Tensor {
        let data = (0..shape.iter().product())
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect();
        Tensor::new(shape, data)
    }
}

/// The `(shape, loc)` of every argument of the module's `@main`.
fn arguments(mlir: &str) -> Vec<(Vec<usize>, String)> {
    let sig = mlir.split_once("@main(").expect("a main").1;
    let sig = sig.split_once(") -> ").expect("a result type").0;
    sig.split("%arg")
        .skip(1)
        .map(|arg| {
            let ty = arg
                .split_once("tensor<")
                .unwrap()
                .1
                .split_once('>')
                .unwrap()
                .0;
            let dims: Vec<&str> = ty.split('x').collect();
            let shape = dims[..dims.len() - 1].iter().map(|d| d.parse().unwrap());
            let loc = arg
                .split_once("loc(\"")
                .unwrap()
                .1
                .split_once("\")")
                .unwrap()
                .0;
            (shape.collect(), loc.to_string())
        })
        .collect()
}

/// The logits of a decode module. `rows` holds each row's token and cache
/// length (one row and rank-0 inputs for the single-sequence graph). Weights
/// and cache are random and depend only on the argument shapes; the cached
/// rows past each length are random too, so an unmasked read shows.
fn logits(mlir: &str, rows: &[(usize, usize)]) -> Vec<f32> {
    logits_with(mlir, rows, |_, value| value)
}

/// [`logits`] with each argument passed through `edit`, which sees its `loc`.
pub(super) fn logits_with(
    mlir: &str,
    rows: &[(usize, usize)],
    edit: impl Fn(&str, Tensor) -> Tensor,
) -> Vec<f32> {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let per_row = |shape: Vec<usize>, f: fn(&(usize, usize)) -> usize| {
        Tensor::new(shape, rows.iter().map(|r| f(r) as f32).collect())
    };
    let args = arguments(mlir)
        .into_iter()
        .map(|(shape, loc)| {
            let value = match loc.as_str() {
                "token" => per_row(shape, |r| r.0),
                "pos" | "cache_len" => per_row(shape, |r| r.1),
                _ => random.tensor(shape),
            };
            edit(&loc, value)
        })
        .collect();
    let mut eval = Eval::new(mlir, args);
    for global in ["kcache", "vcache"] {
        let decl = format!("util.global private mutable @{global} : tensor<");
        if let Some((_, ty)) = mlir.split_once(&decl) {
            let dims: Vec<&str> = ty.split_once('>').unwrap().0.split('x').collect();
            let shape = dims[..dims.len() - 1].iter().map(|d| d.parse().unwrap());
            eval.bind_global(global, random.tensor(shape.collect()));
        }
    }
    let main = mlir.split_once("@main(").unwrap().1;
    let result = main.split_once("\n    return ").unwrap().1;
    let name = result.split([',', ' ']).next().unwrap();
    eval.get(name).data
}

/// The worst elementwise difference relative to the largest logit.
pub(super) fn relative_error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-2 && scale.is_finite(), "a real signal: {scale}");
    got.iter()
        .zip(want)
        .fold(0f32, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

/// The tensor shapes of a module that hold per-head keys or values of every
/// cached position.
fn expanded_shapes(mlir: &str, c: &Config) -> Vec<Vec<usize>> {
    let m = c.mla.expect("an MLA family");
    let (nope, value) = (m.qk_nope_head_dim, m.v_head_dim);
    let mut found: Vec<Vec<usize>> = mlir
        .split("tensor<")
        .skip(1)
        .map(|t| {
            let dims = t.split_once('>').unwrap().0.split('x');
            dims.filter_map(|d| d.parse().ok()).collect()
        })
        .filter(|shape: &Vec<usize>| {
            shape.contains(&CAPACITY)
                && shape.contains(&c.n_q)
                && [nope, value, nope + value]
                    .iter()
                    .any(|w| shape.contains(w))
        })
        .collect();
    found.sort();
    found.dedup();
    found
}

#[test]
fn absorbed_single_decode_matches_the_expanded_logits() {
    for (name, c) in configs() {
        let run = |c: &Config, row| logits(&emit_decode_buffer_abi(c, Precision::F32), &[row]);
        for row in [(4, 0), (7, 8), (1, CAPACITY - 1)] {
            let want = run(&c, row);
            let error = relative_error(&run(&absorbed(&c), row), &want);
            assert!(error < 1e-4, "{name} at {row:?}: {error}");
        }
        // The cached context reaches the logits, so the match is not vacuous.
        assert!(relative_error(&run(&c, (4, 8)), &run(&c, (4, 7))) > 1e-3);
    }
}

#[test]
fn absorbed_ragged_decode_matches_the_expanded_logits() {
    let rows = [(4, 8), (7, 3)];
    for (name, c) in configs() {
        let graph = |c: &Config| emit_decode_ragged_with(c, 2, false, Precision::F32).unwrap();
        let want = logits(&graph(&c), &rows);
        let error = relative_error(&logits(&graph(&absorbed(&c)), &rows), &want);
        assert!(error < 1e-4, "{name}: {error}");
    }
}

#[test]
fn absorbed_decode_never_expands_the_cached_latent() {
    // Kimi-Linear reaches the same attention through its own layer list.
    let kimi = include_str!("../../assets/kimi_linear/config.json");
    let kimi = config(kimi, KvLayout::Split, ProjectionLayout::OutIn);
    let kimi = ("kimi_linear split".to_string(), kimi);
    for (name, c) in configs().into_iter().chain([kimi]) {
        let graphs = |c: &Config| {
            [
                emit_decode_with(c, false, Precision::F32),
                emit_decode_with(c, false, Precision::F16),
                emit_decode_ragged_with(c, 2, false, Precision::F32).unwrap(),
            ]
        };
        for graph in graphs(&c) {
            assert!(
                !expanded_shapes(&graph, &c).is_empty(),
                "{name}: the control"
            );
        }
        for graph in graphs(&absorbed(&c)) {
            assert_eq!(
                expanded_shapes(&graph, &c),
                Vec::<Vec<usize>>::new(),
                "{name}"
            );
        }
    }
}

/// Absorption changes no argument, and no part of prefill, which expands.
#[test]
fn absorption_leaves_the_arguments_and_prefill_alone() {
    for (name, c) in configs() {
        let a = absorbed(&c);
        assert_eq!(emit_prefill(&a, false), emit_prefill(&c, false), "{name}");
        let args = |c: &Config| arguments(&emit_decode_buffer_abi(c, Precision::F32));
        assert_eq!(args(&a), args(&c), "{name}");
    }
}

#[test]
fn the_absorb_switch_takes_on_off_and_default_spellings() {
    for raw in ["1", "true", " ON ", "yes"] {
        assert!(mla_absorb_with_override(Some(raw)), "{raw:?}");
    }
    for raw in ["0", "false", "Off", "no"] {
        assert!(!mla_absorb_with_override(Some(raw)), "{raw:?}");
    }
    for raw in [None, Some(""), Some("2"), Some("absorbed")] {
        assert_eq!(mla_absorb_with_override(raw), MLA_ABSORB_DEFAULT, "{raw:?}");
    }
}
