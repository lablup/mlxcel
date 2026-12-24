// Copyright 2026 Lablup Inc.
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

//! `mlxcel generate` refuses a plain DFlash drafter that does not fit its
//! target before any forward (issue #4061), and a seeded request prints classic
//! decode's text through the shared round loop (issue #4356).

use super::{drive_round_loop, load_paired_drafter};
use mlxcel::models::{Llama3Model, Qwen3Model, llama3, qwen3};
use mlxcel_core::drafter::dflash::round_loop::SpeculativeTarget;
use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::layers::KVCache;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use std::time::Instant;

const WIDTH: i32 = 16;
const VOCAB: i32 = 8;

/// A one-layer target, all zeros: no forward reads it.
fn target_weights() -> WeightMap {
    let mut weights = WeightMap::new();
    let mut put = |name: &str, shape: &[i32]| {
        weights.insert(
            format!("{name}.weight"),
            mlxcel_core::zeros(shape, mlxcel_core::dtype::FLOAT32),
        );
    };
    put("model.embed_tokens", &[VOCAB, WIDTH]);
    put("lm_head", &[VOCAB, WIDTH]);
    put("model.norm", &[WIDTH]);
    for (name, shape) in layer(WIDTH) {
        put(&format!("model.layers.0.{name}"), &shape);
    }
    weights
}

/// One decoder layer, the same for a target and a drafter.
fn layer(width: i32) -> [(&'static str, Vec<i32>); 11] {
    [
        ("input_layernorm", vec![width]),
        ("post_attention_layernorm", vec![width]),
        ("self_attn.q_proj", vec![16, width]),
        ("self_attn.k_proj", vec![16, width]),
        ("self_attn.v_proj", vec![16, width]),
        ("self_attn.o_proj", vec![width, 16]),
        ("self_attn.q_norm", vec![8]),
        ("self_attn.k_norm", vec![8]),
        ("mlp.gate_proj", vec![32, width]),
        ("mlp.up_proj", vec![32, width]),
        ("mlp.down_proj", vec![width, 32]),
    ]
}

fn config(width: i32) -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": width,
        "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0, "tie_word_embeddings": false,
    })
}

/// A drafter checkpoint of zeros that borrows the target's table and head.
fn drafter_dir(width: i32) -> tempfile::TempDir {
    let mut shapes = vec![
        ("fc".to_string(), vec![width, width]),
        ("hidden_norm".to_string(), vec![width]),
        ("norm".to_string(), vec![width]),
    ];
    shapes.extend(layer(width).map(|(name, shape)| (format!("layers.0.{name}"), shape)));
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (name, shape) in shapes {
        let start = end;
        end += 4 * shape.iter().product::<i32>() as usize;
        header.insert(
            format!("{name}.weight"),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.resize(file.len() + end, 0);

    let mut config = config(width);
    config["architectures"] = serde_json::json!(["DFlashDraftModel"]);
    config["dflash_config"] = serde_json::json!({"mask_token_id": 7, "target_layer_ids": [0]});
    let dir = tempfile::tempdir().expect("folder");
    std::fs::write(dir.path().join("model.safetensors"), file).expect("weights");
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("config");
    dir
}

#[test]
fn a_plain_drafter_of_another_width_is_an_error_on_qwen3_and_llama() {
    let qwen3_args: qwen3::ModelArgs = serde_json::from_value(config(WIDTH)).expect("config");
    let qwen3 = Qwen3Model::from_weights(&target_weights(), &qwen3_args).expect("qwen3");
    let llama_args: llama3::ModelArgs = serde_json::from_value(config(WIDTH)).expect("config");
    let llama = Llama3Model::from_weights(&target_weights(), &llama_args).expect("llama");
    let (fitting, other) = (drafter_dir(WIDTH), drafter_dir(WIDTH * 2));
    for target in [&qwen3 as &dyn LanguageModel, &llama as &dyn LanguageModel] {
        let load = |dir: &tempfile::TempDir| {
            load_paired_drafter(dir.path(), target, |_| true, String::new)
        };
        let (_, taps) = load(&fitting).expect("a drafter that fits");
        assert_eq!(taps, [0]);
        let Err(error) = load(&other) else {
            panic!("a drafter of another width must be refused");
        };
        let error = error.to_string();
        assert!(
            error.contains("hidden_size is 32") && error.contains("target's is 16"),
            "{error}"
        );
    }
}

const TABLE_VOCAB: usize = 4;

/// The logits after `token`, a different line for each token.
fn table_logits(tokens: &[i32]) -> UniquePtr<MlxArray> {
    let logits: Vec<f32> = tokens
        .iter()
        .flat_map(|&token| {
            let mut line = [1.0, 0.75, 0.5, 0.25];
            line.rotate_right(token as usize);
            line
        })
        .collect();
    mlxcel_core::from_slice_f32(&logits, &[1, tokens.len() as i32, TABLE_VOCAB as i32])
}

/// A target without a cache whose logits follow the last token alone.
struct TableTarget;

struct TableOut {
    logits: UniquePtr<MlxArray>,
    hidden: UniquePtr<MlxArray>,
}

impl LanguageModel for TableTarget {
    fn forward(
        &self,
        _: &MlxArray,
        _: &mut [KVCache],
        _: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        unreachable!("the round loop calls verify_forward")
    }
    fn make_caches(&self) -> Vec<KVCache> {
        vec![]
    }
    fn num_layers(&self) -> usize {
        1
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        vec![]
    }
}

impl SpeculativeTarget for TableTarget {
    type Cache = ();
    type VerifyOut = TableOut;

    fn capture_layer_ids(&self) -> &[usize] {
        &[0]
    }
    fn verify_forward(&self, input: &MlxArray, _: &mut [()]) -> TableOut {
        let input = mlxcel_core::astype(input, mlxcel_core::dtype::FLOAT32);
        let tokens: Vec<i32> = mlxcel_core::utils::array_to_vec_f32(&input)
            .iter()
            .map(|&token| token as i32)
            .collect();
        let hidden = mlxcel_core::zeros(&[1, tokens.len() as i32, 1], mlxcel_core::dtype::FLOAT32);
        TableOut {
            logits: table_logits(&tokens),
            hidden,
        }
    }
    fn rollback_partial(&self, _: &mut [()], _: &TableOut, _: i32, _: i32) {}
    fn concat_hidden_for_drafter(&self, out: &TableOut) -> UniquePtr<MlxArray> {
        mlxcel_core::copy(&out.hidden)
    }
    fn verify_logits<'a>(&self, out: &'a TableOut) -> &'a MlxArray {
        &out.logits
    }
}

/// Repeats the bonus, the likeliest next token, so some drafts are accepted.
struct RepeatDrafter;

impl Drafter for RepeatDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }
    fn supports_sampled_verify(&self) -> bool {
        true
    }
    fn prefer_requested_block_size(&self) -> bool {
        true
    }
    fn draft_block(
        &mut self,
        bonus: i32,
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        Ok(vec![bonus; width - 1])
    }
    fn sanitize(&mut self, _: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

/// `mlxcel generate --seed` with a truncation filter prints classic decode's
/// text at every block size, whatever drew from the generator before
/// (issue #4356).
#[test]
fn a_filtered_seeded_request_repeats_and_equals_classic_decode() {
    const PROMPT: [i32; 3] = [0, 3, 1];
    const TOKENS: usize = 32;
    let _runtime = mlxcel::initialize_runtime();
    let filtered = SamplingConfig {
        top_k: 3,
        seed: Some(7),
        ..SamplingConfig::default()
    };
    let penalized = SamplingConfig {
        top_p: 0.8,
        repetition_penalty: 1.2,
        ..filtered.clone()
    };
    for sampling in [filtered, penalized] {
        // Classic decode: the generator starts from the seed, then one draw a token.
        let mut history = PROMPT.to_vec();
        mlxcel_core::random_seed(7);
        for _ in 0..TOKENS {
            let logits = table_logits(&history[history.len() - 1..]);
            let (token, _) =
                mlxcel_core::sampling::sample_token_optimized(&logits, &sampling, &history);
            history.push(mlxcel_core::item_i32(&token));
        }
        for block_size in [2, 3, 5] {
            mlxcel_core::random_seed(100 + block_size as u64);
            let input = mlxcel_core::from_slice_i32(&PROMPT, &[1, PROMPT.len() as i32]);
            let (tokens, _) = drive_round_loop(
                &TableTarget,
                Box::new(RepeatDrafter),
                &mut [],
                TableTarget.verify_forward(&input, &mut []),
                &PROMPT,
                TOKENS,
                &sampling,
                block_size,
                Default::default(),
                Instant::now(),
            )
            .expect("round loop");
            assert_eq!(tokens, history[PROMPT.len()..], "block size {block_size}");
        }
    }
}
