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

//! Two-stage versus single-process parity for the Qwen3 MoE, Qwen2 and
//! DeepSeek-V3.2 stage executors (#2404), and for DeepSeek-V3 with unstacked
//! experts (#4211).
//!
//! Each test writes a tiny random-weight checkpoint (`config.json` plus one
//! f32 `model.safetensors`) and loads it twice: once through the family's
//! single-process loader, and once as two pipeline stages through
//! [`LoadedStageExecutor::load`], which takes the same
//! `resolve_stage_family` / `load_family_backend` route as the CLI and server
//! runtimes. A six-token prefill and three single-token decode steps then run
//! through both, and every step's logits must agree within the f16 tolerance
//! the issue sets (`max_abs_diff < 1e-3`). The decode steps check that each
//! stage's cache continues the sequence the way the whole model's does.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{
    LoadedStageExecutor, StageExecutionInput, StageExecutor, StageFamily, resolve_stage_family,
};
use crate::distributed::pipeline::partition::StageAssignment;

/// The tolerance the issue's acceptance criteria name.
const TOL: f32 = 1e-3;

const PROMPT: [i32; 6] = [3, 17, 5, 29, 11, 2];
const DECODE: [i32; 3] = [7, 23, 13];

/// An owned little-endian f32 tensor for `safetensors::serialize_to_file`.
struct F32Tensor {
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl safetensors::View for &F32Tensor {
    fn dtype(&self) -> safetensors::tensor::Dtype {
        safetensors::tensor::Dtype::F32
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        self.data.as_slice().into()
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

/// Tensor writer with a deterministic pseudo-random stream, so every weight
/// differs and a stage that loads a wrong or missing tensor changes logits.
struct Checkpoint {
    tensors: HashMap<String, F32Tensor>,
    state: u64,
}

impl Checkpoint {
    fn new(seed: u64) -> Self {
        Self {
            tensors: HashMap::new(),
            state: seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1),
        }
    }

    fn next(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }

    fn put(&mut self, name: &str, shape: &[usize], values: Vec<f32>) {
        assert_eq!(values.len(), shape.iter().product::<usize>(), "{name}");
        self.tensors.insert(
            name.to_string(),
            F32Tensor {
                shape: shape.to_vec(),
                data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
        );
    }

    /// A random matrix (or stacked expert plane) scaled to keep activations
    /// in a well-conditioned range.
    fn random(&mut self, name: &str, shape: &[usize]) {
        let n = shape.iter().product::<usize>();
        let values = (0..n).map(|_| self.next() * 0.6).collect();
        self.put(name, shape, values);
    }

    /// A norm weight near one.
    fn norm(&mut self, name: &str, width: usize) {
        let values = (0..width).map(|_| 1.0 + self.next() * 0.2).collect();
        self.put(name, &[width], values);
    }

    fn write(self, dir: &Path, config: serde_json::Value) {
        std::fs::create_dir_all(dir).expect("create model dir");
        std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");
        safetensors::serialize_to_file(&self.tensors, None, &dir.join("model.safetensors"))
            .expect("write model safetensors");
    }
}

fn temp_dir(name: &str) -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock is after the unix epoch")
        .as_nanos();
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "mlxcel_pp_parity_{name}_{}_{nanos}_{seq}",
        std::process::id()
    ))
}

fn stage(index: usize, range: std::ops::Range<usize>, layers: usize) -> StageAssignment {
    StageAssignment {
        stage_index: index,
        device_id: format!("local:{index}"),
        has_embedding: range.start == 0,
        has_lm_head: range.end == layers,
        layer_range: range,
        estimated_memory_bytes: 0,
    }
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    assert_eq!(
        mlxcel_core::array_shape(a),
        mlxcel_core::array_shape(b),
        "logit shapes differ"
    );
    let a = mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
    let b = mlxcel_core::astype(b, mlxcel_core::dtype::FLOAT32);
    let diff = mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(&a, &b)));
    mlxcel_core::eval(&diff);
    mlxcel_core::item_f32(&diff)
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

/// Two loaded stages run as one pipeline: the first takes token ids, the
/// second the first stage's hidden states.
struct TwoStage {
    first: LoadedStageExecutor,
    last: LoadedStageExecutor,
    first_caches: Vec<KVCache>,
    last_caches: Vec<KVCache>,
}

impl TwoStage {
    fn load(dir: &Path, layers: usize, split: usize) -> Self {
        let first = LoadedStageExecutor::load(dir, &stage(0, 0..split, layers))
            .expect("first stage must load");
        let last = LoadedStageExecutor::load(dir, &stage(1, split..layers, layers))
            .expect("last stage must load");
        let first_caches = first.make_caches();
        let last_caches = last.make_caches();
        assert_eq!(first_caches.len(), split, "first stage cache count");
        assert_eq!(last_caches.len(), layers - split, "last stage cache count");
        Self {
            first,
            last,
            first_caches,
            last_caches,
        }
    }

    fn step(&mut self, tokens: &MlxArray) -> UniquePtr<MlxArray> {
        let hidden = self
            .first
            .execute(
                StageExecutionInput::TokenIds(tokens),
                &mut self.first_caches,
                None,
            )
            .expect("first stage must run")
            .into_hidden_states()
            .expect("first stage returns hidden states");
        let logits = self
            .last
            .execute(
                StageExecutionInput::HiddenStates(&hidden),
                &mut self.last_caches,
                None,
            )
            .expect("last stage must run")
            .into_logits()
            .expect("last stage returns logits");
        mlxcel_core::eval(&logits);
        logits
    }
}

/// Run the prefill and decode steps through `single` (the whole model's
/// forward over its own caches) and through the two-stage pipeline, and
/// assert every step's logits agree within [`TOL`]. Returns the pipeline for
/// cache inspection.
fn assert_two_stage_matches_single(
    dir: &Path,
    layers: usize,
    split: usize,
    vocab: i32,
    mut single: impl FnMut(&MlxArray) -> UniquePtr<MlxArray>,
) -> TwoStage {
    let mut pipeline = TwoStage::load(dir, layers, split);
    let mut steps: Vec<Vec<i32>> = vec![PROMPT.to_vec()];
    steps.extend(DECODE.iter().map(|t| vec![*t]));
    for (i, tokens) in steps.iter().enumerate() {
        let input = ids(tokens);
        let want = single(&input);
        mlxcel_core::eval(&want);
        let got = pipeline.step(&input);
        assert_eq!(
            mlxcel_core::array_shape(&got),
            vec![1, tokens.len() as i32, vocab],
            "step {i}: logits shape"
        );
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < TOL,
            "step {i}: two-stage logits differ from the single-process forward by {diff}"
        );
    }
    pipeline
}

// --- Qwen3 MoE ---------------------------------------------------------------

const QWEN3_MOE_LAYERS: usize = 4;
const QWEN3_MOE_VOCAB: usize = 32;

/// Four layers, hidden 16, four experts (top 2), layer 1 dense through
/// `mlp_only_layers`. Layers 0 and 3 ship the experts unstacked
/// (`experts.{e}.{proj}`), layer 2 pre-stacked (`switch_mlp.{proj}`), so both
/// layouts are loaded on either side of the split.
fn write_qwen3_moe(dir: &Path) {
    let (h, heads, kv_heads, head_dim, experts, moe_i, dense_i) = (16, 2, 1, 8, 4, 8, 32);
    let mut ckpt = Checkpoint::new(0x2404_0001);
    ckpt.random("model.embed_tokens.weight", &[QWEN3_MOE_VOCAB, h]);
    ckpt.random("lm_head.weight", &[QWEN3_MOE_VOCAB, h]);
    ckpt.norm("model.norm.weight", h);
    for l in 0..QWEN3_MOE_LAYERS {
        let p = format!("model.layers.{l}");
        ckpt.random(
            &format!("{p}.self_attn.q_proj.weight"),
            &[heads * head_dim, h],
        );
        ckpt.random(
            &format!("{p}.self_attn.k_proj.weight"),
            &[kv_heads * head_dim, h],
        );
        ckpt.random(
            &format!("{p}.self_attn.v_proj.weight"),
            &[kv_heads * head_dim, h],
        );
        ckpt.random(
            &format!("{p}.self_attn.o_proj.weight"),
            &[h, heads * head_dim],
        );
        ckpt.norm(&format!("{p}.self_attn.q_norm.weight"), head_dim);
        ckpt.norm(&format!("{p}.self_attn.k_norm.weight"), head_dim);
        ckpt.norm(&format!("{p}.input_layernorm.weight"), h);
        ckpt.norm(&format!("{p}.post_attention_layernorm.weight"), h);
        match l {
            1 => {
                ckpt.random(&format!("{p}.mlp.gate_proj.weight"), &[dense_i, h]);
                ckpt.random(&format!("{p}.mlp.up_proj.weight"), &[dense_i, h]);
                ckpt.random(&format!("{p}.mlp.down_proj.weight"), &[h, dense_i]);
            }
            2 => {
                ckpt.random(&format!("{p}.mlp.gate.weight"), &[experts, h]);
                ckpt.random(
                    &format!("{p}.mlp.switch_mlp.gate_proj.weight"),
                    &[experts, moe_i, h],
                );
                ckpt.random(
                    &format!("{p}.mlp.switch_mlp.up_proj.weight"),
                    &[experts, moe_i, h],
                );
                ckpt.random(
                    &format!("{p}.mlp.switch_mlp.down_proj.weight"),
                    &[experts, h, moe_i],
                );
            }
            _ => {
                ckpt.random(&format!("{p}.mlp.gate.weight"), &[experts, h]);
                for e in 0..experts {
                    let q = format!("{p}.mlp.experts.{e}");
                    ckpt.random(&format!("{q}.gate_proj.weight"), &[moe_i, h]);
                    ckpt.random(&format!("{q}.up_proj.weight"), &[moe_i, h]);
                    ckpt.random(&format!("{q}.down_proj.weight"), &[h, moe_i]);
                }
            }
        }
    }
    ckpt.write(
        dir,
        serde_json::json!({
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": QWEN3_MOE_VOCAB,
            "hidden_size": h,
            "intermediate_size": dense_i,
            "num_hidden_layers": QWEN3_MOE_LAYERS,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "num_experts": experts,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": moe_i,
            "mlp_only_layers": [1],
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
        }),
    );
}

#[test]
fn qwen3_moe_two_stage_logits_match_the_single_process_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("qwen3_moe");
    write_qwen3_moe(&dir);
    assert_eq!(resolve_stage_family(&dir).unwrap(), StageFamily::Qwen3Moe);

    let (model, _) = crate::models::Qwen3MoeModel::load(&dir).expect("single-process load");
    let mut caches = model.make_caches();
    // Split 2 | 2: the dense layer 1 ends the first stage, the pre-stacked
    // layer 2 starts the second.
    assert_two_stage_matches_single(&dir, QWEN3_MOE_LAYERS, 2, QWEN3_MOE_VOCAB as i32, |x| {
        model.forward(x, &mut caches, None)
    });
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every boundary in `1..num_hidden_layers` is a valid split, including one
/// that leaves a single layer on a stage.
#[test]
fn qwen3_moe_every_split_point_matches_the_single_process_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("qwen3_moe_splits");
    write_qwen3_moe(&dir);
    let (model, _) = crate::models::Qwen3MoeModel::load(&dir).expect("single-process load");
    for split in [1, 3] {
        let mut caches = model.make_caches();
        assert_two_stage_matches_single(
            &dir,
            QWEN3_MOE_LAYERS,
            split,
            QWEN3_MOE_VOCAB as i32,
            |x| model.forward(x, &mut caches, None),
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// --- Qwen2 -------------------------------------------------------------------

const QWEN2_LAYERS: usize = 4;
const QWEN2_VOCAB: usize = 32;

/// Four layers, hidden 16, q/k/v bias, tied embeddings and no `lm_head`
/// tensor, so the last stage must load `model.embed_tokens` for its head.
fn write_qwen2(dir: &Path) {
    let (h, heads, kv_heads, head_dim, inter) = (16, 2, 1, 8, 32);
    let mut ckpt = Checkpoint::new(0x2404_0002);
    ckpt.random("model.embed_tokens.weight", &[QWEN2_VOCAB, h]);
    ckpt.norm("model.norm.weight", h);
    for l in 0..QWEN2_LAYERS {
        let p = format!("model.layers.{l}");
        for (proj, rows) in [
            ("q_proj", heads * head_dim),
            ("k_proj", kv_heads * head_dim),
            ("v_proj", kv_heads * head_dim),
        ] {
            ckpt.random(&format!("{p}.self_attn.{proj}.weight"), &[rows, h]);
            ckpt.random(&format!("{p}.self_attn.{proj}.bias"), &[rows]);
        }
        ckpt.random(
            &format!("{p}.self_attn.o_proj.weight"),
            &[h, heads * head_dim],
        );
        ckpt.random(&format!("{p}.mlp.gate_proj.weight"), &[inter, h]);
        ckpt.random(&format!("{p}.mlp.up_proj.weight"), &[inter, h]);
        ckpt.random(&format!("{p}.mlp.down_proj.weight"), &[h, inter]);
        ckpt.norm(&format!("{p}.input_layernorm.weight"), h);
        ckpt.norm(&format!("{p}.post_attention_layernorm.weight"), h);
    }
    ckpt.write(
        dir,
        serde_json::json!({
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "vocab_size": QWEN2_VOCAB,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": QWEN2_LAYERS,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true,
        }),
    );
}

#[test]
fn qwen2_tied_two_stage_logits_match_the_single_process_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("qwen2");
    write_qwen2(&dir);
    assert_eq!(resolve_stage_family(&dir).unwrap(), StageFamily::Qwen2);

    let (model, _) = crate::models::Qwen2Model::load(&dir).expect("single-process load");
    for split in [1, 2, 3] {
        let mut caches = model.make_caches();
        assert_two_stage_matches_single(&dir, QWEN2_LAYERS, split, QWEN2_VOCAB as i32, |x| {
            model.forward(x, &mut caches, None)
        });
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stage refuses the embedding table and the head it owns when their shape
/// does not fit the config (issue #4451). Qwen2 loads through the Llama stage;
/// the same tensors and config load as Mistral and, with a `head_dim`, Qwen3.
#[test]
fn a_stage_refuses_a_table_or_head_that_does_not_fit_the_config() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for model_type in ["qwen2", "mistral", "qwen3"] {
        let load = |table: [usize; 2], head: [usize; 2], index: usize| {
            let dir = temp_dir("stage_shapes");
            write_qwen2(&dir);
            let path = dir.join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            config["model_type"] = model_type.into();
            config["tie_word_embeddings"] = false.into();
            config["head_dim"] = 8.into();
            std::fs::write(&path, config.to_string()).unwrap();
            // A second shard with the two tensors under test; the first one
            // still holds a table, so it is rewritten without it.
            let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
            let shard = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            let mut ckpt = Checkpoint::new(7);
            for (name, view) in shard.tensors() {
                if name != "model.embed_tokens.weight" {
                    ckpt.tensors.insert(
                        name,
                        F32Tensor {
                            shape: view.shape().to_vec(),
                            data: view.data().to_vec(),
                        },
                    );
                }
            }
            for layer in 0..QWEN2_LAYERS {
                for norm in ["q_norm", "k_norm"] {
                    ckpt.norm(&format!("model.layers.{layer}.self_attn.{norm}.weight"), 8);
                }
            }
            ckpt.random("model.embed_tokens.weight", &table);
            ckpt.random("lm_head.weight", &head);
            ckpt.write(&dir, config);
            let range = [0..2, 2..QWEN2_LAYERS][index].clone();
            let loaded =
                LoadedStageExecutor::load(&dir, &stage(index, range, QWEN2_LAYERS)).map(|_| ());
            let _ = std::fs::remove_dir_all(&dir);
            loaded.map_err(|err| format!("{err:#}"))
        };
        let good = [QWEN2_VOCAB, 16];
        for index in [0, 1] {
            load(good, good, index).unwrap_or_else(|e| panic!("{model_type} {index}: {e}"));
        }
        let err = load([QWEN2_VOCAB - 1, 16], good, 0).unwrap_err();
        assert!(err.contains("31 rows"), "{model_type}: {err}");
        let err = load(good, [QWEN2_VOCAB, 8], 1).unwrap_err();
        assert!(err.contains("lm_head.weight"), "{model_type}: {err}");
    }
}

// --- DeepSeek-V3.2 -----------------------------------------------------------

const DSV32_LAYERS: usize = 4;
const DSV32_VOCAB: usize = 32;
const DSV32_KV_LORA: usize = 4;
const DSV32_INDEX_HEAD_DIM: usize = 4;
/// Below the six-token prompt, so prefill and every decode step take the
/// sparse top-k path rather than the dense short-context fallback.
const DSV32_INDEX_TOPK: usize = 2;

/// Four layers, every one with a DSA indexer; layer 0 dense
/// (`first_k_dense_replace = 1`), layers 1 to 3 grouped-routing MoE with one
/// shared expert and the routed experts pre-stacked as `switch_mlp` planes,
/// the layout the MLX conversions ship. An MTP trailer at layer index 4 must
/// be stripped.
fn write_dsv32(dir: &Path) {
    let h = 8;
    let (heads, q_lora, nope, rope, v) = (2, 8, 2, 2, 2);
    let (index_heads, experts, moe_i, dense_i) = (2, 4, 8, 16);
    let q_head_dim = nope + rope;
    let mut ckpt = Checkpoint::new(0x2404_0003);
    ckpt.random("model.embed_tokens.weight", &[DSV32_VOCAB, h]);
    ckpt.random("lm_head.weight", &[DSV32_VOCAB, h]);
    ckpt.norm("model.norm.weight", h);
    // MTP trailer one past the decoder stack.
    ckpt.norm(
        &format!("model.layers.{DSV32_LAYERS}.input_layernorm.weight"),
        h,
    );
    ckpt.random(
        &format!("model.layers.{DSV32_LAYERS}.eh_proj.weight"),
        &[h, 2 * h],
    );
    for l in 0..DSV32_LAYERS {
        let p = format!("model.layers.{l}");
        let a = format!("{p}.self_attn");
        ckpt.random(&format!("{a}.q_a_proj.weight"), &[q_lora, h]);
        ckpt.norm(&format!("{a}.q_a_layernorm.weight"), q_lora);
        ckpt.random(
            &format!("{a}.q_b_proj.weight"),
            &[heads * q_head_dim, q_lora],
        );
        ckpt.random(
            &format!("{a}.kv_a_proj_with_mqa.weight"),
            &[DSV32_KV_LORA + rope, h],
        );
        ckpt.norm(&format!("{a}.kv_a_layernorm.weight"), DSV32_KV_LORA);
        ckpt.random(
            &format!("{a}.kv_b_proj.weight"),
            &[heads * (nope + v), DSV32_KV_LORA],
        );
        ckpt.random(&format!("{a}.o_proj.weight"), &[h, heads * v]);
        let ix = format!("{a}.indexer");
        ckpt.random(&format!("{ix}.wk.weight"), &[DSV32_INDEX_HEAD_DIM, h]);
        ckpt.random(
            &format!("{ix}.wq_b.weight"),
            &[index_heads * DSV32_INDEX_HEAD_DIM, q_lora],
        );
        ckpt.random(&format!("{ix}.weights_proj.weight"), &[index_heads, h]);
        ckpt.norm(&format!("{ix}.k_norm.weight"), DSV32_INDEX_HEAD_DIM);
        ckpt.random(&format!("{ix}.k_norm.bias"), &[DSV32_INDEX_HEAD_DIM]);
        ckpt.norm(&format!("{p}.input_layernorm.weight"), h);
        ckpt.norm(&format!("{p}.post_attention_layernorm.weight"), h);
        if l == 0 {
            ckpt.random(&format!("{p}.mlp.gate_proj.weight"), &[dense_i, h]);
            ckpt.random(&format!("{p}.mlp.up_proj.weight"), &[dense_i, h]);
            ckpt.random(&format!("{p}.mlp.down_proj.weight"), &[h, dense_i]);
        } else {
            ckpt.random(&format!("{p}.mlp.gate.weight"), &[experts, h]);
            ckpt.random(&format!("{p}.mlp.gate.e_score_correction_bias"), &[experts]);
            let q = format!("{p}.mlp.switch_mlp");
            ckpt.random(&format!("{q}.gate_proj.weight"), &[experts, moe_i, h]);
            ckpt.random(&format!("{q}.up_proj.weight"), &[experts, moe_i, h]);
            ckpt.random(&format!("{q}.down_proj.weight"), &[experts, h, moe_i]);
            let s = format!("{p}.mlp.shared_experts");
            ckpt.random(&format!("{s}.gate_proj.weight"), &[moe_i, h]);
            ckpt.random(&format!("{s}.up_proj.weight"), &[moe_i, h]);
            ckpt.random(&format!("{s}.down_proj.weight"), &[h, moe_i]);
        }
    }
    ckpt.write(
        dir,
        serde_json::json!({
            "model_type": "deepseek_v32",
            "architectures": ["DeepseekV32ForCausalLM"],
            "vocab_size": DSV32_VOCAB,
            "hidden_size": h,
            "intermediate_size": dense_i,
            "moe_intermediate_size": moe_i,
            "num_hidden_layers": DSV32_LAYERS,
            "num_attention_heads": heads,
            "num_key_value_heads": heads,
            "q_lora_rank": q_lora,
            "kv_lora_rank": DSV32_KV_LORA,
            "qk_nope_head_dim": nope,
            "qk_rope_head_dim": rope,
            "v_head_dim": v,
            "index_topk": DSV32_INDEX_TOPK,
            "index_n_heads": index_heads,
            "index_head_dim": DSV32_INDEX_HEAD_DIM,
            "n_routed_experts": experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "n_group": 2,
            "topk_group": 1,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
        }),
    );
}

/// The last dimension of every cache's key slot: the MLA latent plus, on an
/// indexer layer, the indexer key.
fn key_slot_widths(caches: &[KVCache]) -> Vec<i32> {
    caches
        .iter()
        .map(|cache| {
            let keys = cache.keys.as_ref().expect("cache must hold keys");
            *mlxcel_core::array_shape(keys)
                .last()
                .expect("keys have a last axis")
        })
        .collect()
}

#[test]
fn deepseek_v32_two_stage_logits_match_across_an_indexer_boundary() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("deepseek_v32");
    write_dsv32(&dir);
    assert_eq!(
        resolve_stage_family(&dir).unwrap(),
        StageFamily::DeepSeekV32
    );
    assert!(
        PROMPT.len() > DSV32_INDEX_TOPK,
        "the prompt must exceed index_topk so the sparse path runs"
    );

    let (model, _) = crate::models::DeepSeekV32Model::load(&dir).expect("single-process load");
    // Split 2 | 2: layers 1 and 2, both indexer (and MoE) layers, sit on
    // either side of the boundary.
    let mut caches = model.make_caches();
    let pipeline =
        assert_two_stage_matches_single(&dir, DSV32_LAYERS, 2, DSV32_VOCAB as i32, |x| {
            model.forward(x, &mut caches, None)
        });

    // Each stage's caches carry the indexer key beside the latent for the
    // layers that stage owns, as the single-process caches do.
    let slot = (DSV32_KV_LORA + DSV32_INDEX_HEAD_DIM) as i32;
    assert_eq!(key_slot_widths(&caches), vec![slot; DSV32_LAYERS]);
    assert_eq!(key_slot_widths(&pipeline.first_caches), vec![slot; 2]);
    assert_eq!(key_slot_widths(&pipeline.last_caches), vec![slot; 2]);
    for cache in pipeline.first_caches.iter().chain(&pipeline.last_caches) {
        assert_eq!(cache.offset, (PROMPT.len() + DECODE.len()) as i32);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v32_every_split_point_matches_the_single_process_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("deepseek_v32_splits");
    write_dsv32(&dir);
    let (model, _) = crate::models::DeepSeekV32Model::load(&dir).expect("single-process load");
    // Split 1 puts the dense layer 0 alone on the first stage; split 3 leaves
    // one MoE layer on the last.
    for split in [1, 3] {
        let mut caches = model.make_caches();
        assert_two_stage_matches_single(&dir, DSV32_LAYERS, split, DSV32_VOCAB as i32, |x| {
            model.forward(x, &mut caches, None)
        });
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// --- DeepSeek-V3 -------------------------------------------------------------

const DSV3_LAYERS: usize = 4;
const DSV3_VOCAB: usize = 32;
const DSV3_HIDDEN: usize = 8;
const DSV3_EXPERTS: usize = 4;

/// Four MoE layers with the routed experts one tensor each, the Hugging Face
/// layout the family's sanitizer stacks. `moe_i` is the expert width.
fn write_dsv3(dir: &Path, moe_i: usize) {
    write_dsv3_checkpoint(dir, moe_i, true);
}

fn write_dsv3_checkpoint(dir: &Path, moe_i: usize, embedding: bool) {
    let h = DSV3_HIDDEN;
    let (heads, q_lora, kv_lora, nope, rope, v) = (2, 8, 4, 2, 2, 2);
    let mut ckpt = Checkpoint::new(0x4211_0001);
    if embedding {
        ckpt.random("model.embed_tokens.weight", &[DSV3_VOCAB, h]);
    }
    ckpt.random("lm_head.weight", &[DSV3_VOCAB, h]);
    ckpt.norm("model.norm.weight", h);
    for l in 0..DSV3_LAYERS {
        let p = format!("model.layers.{l}");
        let a = format!("{p}.self_attn");
        ckpt.random(&format!("{a}.q_a_proj.weight"), &[q_lora, h]);
        ckpt.norm(&format!("{a}.q_a_layernorm.weight"), q_lora);
        ckpt.random(
            &format!("{a}.q_b_proj.weight"),
            &[heads * (nope + rope), q_lora],
        );
        ckpt.random(
            &format!("{a}.kv_a_proj_with_mqa.weight"),
            &[kv_lora + rope, h],
        );
        ckpt.norm(&format!("{a}.kv_a_layernorm.weight"), kv_lora);
        ckpt.random(
            &format!("{a}.kv_b_proj.weight"),
            &[heads * (nope + v), kv_lora],
        );
        ckpt.random(&format!("{a}.o_proj.weight"), &[h, heads * v]);
        ckpt.norm(&format!("{p}.input_layernorm.weight"), h);
        ckpt.norm(&format!("{p}.post_attention_layernorm.weight"), h);
        ckpt.random(&format!("{p}.mlp.gate.weight"), &[DSV3_EXPERTS, h]);
        ckpt.random(
            &format!("{p}.mlp.gate.e_score_correction_bias"),
            &[DSV3_EXPERTS],
        );
        for e in 0..DSV3_EXPERTS {
            let q = format!("{p}.mlp.experts.{e}");
            ckpt.random(&format!("{q}.gate_proj.weight"), &[moe_i, h]);
            ckpt.random(&format!("{q}.up_proj.weight"), &[moe_i, h]);
            ckpt.random(&format!("{q}.down_proj.weight"), &[h, moe_i]);
        }
    }
    ckpt.write(
        dir,
        serde_json::json!({
            "model_type": "deepseek_v3",
            "architectures": ["DeepseekV3ForCausalLM"],
            "vocab_size": DSV3_VOCAB,
            "hidden_size": h,
            "intermediate_size": 16,
            "moe_intermediate_size": moe_i,
            "num_hidden_layers": DSV3_LAYERS,
            "num_attention_heads": heads,
            "num_key_value_heads": heads,
            "q_lora_rank": q_lora,
            "kv_lora_rank": kv_lora,
            "qk_nope_head_dim": nope,
            "qk_rope_head_dim": rope,
            "v_head_dim": v,
            "n_routed_experts": DSV3_EXPERTS,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "first_k_dense_replace": 0,
            "moe_layer_freq": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
        }),
    );
}

#[cfg(feature = "cuda")]
#[test]
fn deepseek_v3_adapter_prepares_raw_mla_and_experts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::default_device_is_gpu() {
        eprintln!("skipping: needs a CUDA GPU");
        return;
    }
    let dir = temp_dir("deepseek_v3_adapter_raw");
    write_dsv3(&dir, 8);
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut weights = crate::models::load_text_weights(&dir, None).unwrap();
    assert!(weights.contains_key("model.layers.0.self_attn.kv_b_proj.weight"));
    let model = crate::loading::config_backed::try_load_config_backed_model_from_weights(
        crate::models::ModelType::DeepSeekV3,
        &config,
        &mut weights,
    )
    .expect("raw MLA projection must be decomposed");
    assert!(model.is_some());
    for i in 0..DSV3_LAYERS {
        for leaf in [
            "self_attn.embed_q",
            "self_attn.unembed_out",
            "mlp.switch_mlp.gate_proj",
        ] {
            assert!(weights.contains_key(&format!("model.layers.{i}.{leaf}.weight")));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn deepseek_v3_adapter_rejects_invalid_kv_shape() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::default_device_is_gpu() {
        eprintln!("skipping: needs a CUDA GPU");
        return;
    }
    let dir = temp_dir("deepseek_v3_adapter_shape");
    write_dsv3(&dir, 8);
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut weights = crate::models::load_text_weights(&dir, None).unwrap();
    weights.insert(
        "model.layers.0.self_attn.kv_b_proj.weight".into(),
        mlxcel_core::from_slice_f32(&[0.0; 28], &[7, 4]),
    );
    let error = crate::loading::config_backed::try_load_config_backed_model_from_weights(
        crate::models::ModelType::DeepSeekV3,
        &config,
        &mut weights,
    )
    .err()
    .expect("bad KV shape must fail before reshape");
    let message = format!("{error:#}");
    assert!(
        message.contains("kv_b_proj shape mismatch")
            && message.contains("[7, 4]")
            && message.contains("[8, 4]"),
        "{message}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stage drops the other stages' per-expert tensors before the whole-map
/// sanitizer stacks (#4211) and still builds its own layers from the right
/// ones.
#[test]
fn deepseek_v3_two_stage_logits_match_with_unstacked_experts() {
    use mlxcel_core::generate::LanguageModel;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("deepseek_v3_unstacked");
    write_dsv3(&dir, 8);
    assert_eq!(resolve_stage_family(&dir).unwrap(), StageFamily::DeepSeekV3);

    let (model, _) = crate::models::DeepSeekV3Model::load(&dir).expect("single-process load");
    for split in [1, 2, 3] {
        let mut caches = LanguageModel::make_caches(&model);
        assert_two_stage_matches_single(&dir, DSV3_LAYERS, split, DSV3_VOCAB as i32, |x| {
            LanguageModel::forward(&model, x, &mut caches, None)
        });
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// On CUDA the DeepSeek-V3 sanitizer evaluates the planes it stacks (#4211). It
/// runs on the whole map, so without the drop ahead of it a one-layer stage
/// would read every layer's experts to throw three quarters of them away.
/// Passes on a tree that stacks lazily, which reads none at load.
///
/// CUDA only, like every test that reads the process-wide peak.
#[cfg(feature = "cuda")]
#[test]
fn deepseek_v3_stage_load_reads_only_its_own_experts() {
    use mlxcel_core::memory::{active_memory, peak_memory, reset_peak_memory};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::default_device_is_gpu() {
        eprintln!("skipping: MLX's default device is not a CUDA GPU");
        return;
    }
    let moe_i = 16384;
    let plane = (DSV3_EXPERTS * moe_i * DSV3_HIDDEN * 4) as u64;
    let dir = temp_dir("deepseek_v3_stage_peak");
    write_dsv3(&dir, moe_i);

    mlxcel_core::synchronize_default();
    mlxcel_core::clear_memory_cache();
    let base = active_memory();
    reset_peak_memory();
    let first = LoadedStageExecutor::load(&dir, &stage(0, 0..1, DSV3_LAYERS))
        .expect("the first stage loads");
    let peak = peak_memory().saturating_sub(base);
    drop(first);
    let _ = std::fs::remove_dir_all(&dir);
    // Three planes of its own and the sources of the one being stacked. The
    // other three layers hold nine more.
    assert!(
        peak < 6 * plane,
        "a one-layer stage load peaked at {peak} bytes with {plane}-byte expert planes"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn deepseek_v3_stage_releases_stacks_on_missing_embedding() {
    use mlxcel_core::memory::{active_memory, cache_memory, peak_memory, reset_peak_memory};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::default_device_is_gpu() {
        eprintln!("skipping: needs a CUDA GPU");
        return;
    }
    let dir = temp_dir("deepseek_v3_stage_no_embed");
    let width = 16384;
    let plane = (DSV3_EXPERTS * width * DSV3_HIDDEN * 4) as u64;
    write_dsv3_checkpoint(&dir, width, false);
    mlxcel_core::synchronize_default();
    mlxcel_core::clear_memory_cache();
    let base = active_memory();
    reset_peak_memory();
    let err = LoadedStageExecutor::load(&dir, &stage(0, 0..1, DSV3_LAYERS))
        .err()
        .expect("first stage needs an embedding");
    assert!(
        format!("{err:#}").contains("model.embed_tokens.weight"),
        "{err:#}"
    );
    mlxcel_core::synchronize_default();
    assert!(peak_memory().saturating_sub(base) >= 3 * plane);
    assert!(cache_memory() < plane, "cached {}", cache_memory());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stage range past the decoder stack (for example one that would include
/// the stripped MTP trailer) is refused by name instead of failing later on a
/// missing tensor.
#[test]
fn stage_ranges_past_the_decoder_stack_are_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (name, write, layers) in [
        (
            "qwen3_moe_range",
            write_qwen3_moe as fn(&Path),
            QWEN3_MOE_LAYERS,
        ),
        ("deepseek_v32_range", write_dsv32 as fn(&Path), DSV32_LAYERS),
    ] {
        let dir = temp_dir(name);
        write(&dir);
        let err = match LoadedStageExecutor::load(&dir, &stage(1, 2..layers + 1, layers + 1)) {
            Ok(_) => panic!("{name}: a range past the stack must be refused"),
            Err(err) => err.to_string(),
        };
        assert!(err.contains("exceeds"), "{name}: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The three families refuse a LoRA adapter on a pipeline stage, as every
/// family except Llama does.
#[test]
fn new_families_refuse_a_pipeline_adapter() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (name, write, family) in [
        ("qwen3_moe_lora", write_qwen3_moe as fn(&Path), "qwen3_moe"),
        ("qwen2_lora", write_qwen2 as fn(&Path), "qwen2"),
        (
            "deepseek_v32_lora",
            write_dsv32 as fn(&Path),
            "deepseek_v32",
        ),
    ] {
        let dir = temp_dir(name);
        write(&dir);
        let adapter = dir.join("adapter");
        let err = match LoadedStageExecutor::load_with_adapter(
            &dir,
            &stage(0, 0..4, 4),
            Some(&adapter),
        ) {
            Ok(_) => panic!("{name}: an adapter must be refused"),
            Err(err) => err.to_string(),
        };
        assert!(
            err.contains(&format!("stage family '{family}'")),
            "{name}: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
