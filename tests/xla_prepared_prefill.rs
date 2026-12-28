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

//! Real-IREE parity gate for token and prepared-embedding admission.
//!
//! This integration test belongs to the root crate because its `xla-iree`
//! build script owns the whole-archive IREE runtime link recipe. Run it with the
//! pinned distribution and compiler; it is ignored in ordinary CI. It needs
//! the `test-utils` feature, which compiles mlxcel-xla's test-support types.

use std::collections::HashMap;
use std::sync::Mutex;

use mlxcel::LanguageModel;
use mlxcel::models::gemma3::{Gemma3Model, Gemma3Wrapper};
use mlxcel::vision::merge::{MultimodalMask, multimodal_attention_mask};
use mlxcel::{
    OwnedTensor, PreparedAttentionBias, PreparedModality, PreparedPositions, PreparedPrefill,
    PreparedTensorDType,
};
use mlxcel_core::cache::SequenceId;
use mlxcel_xla::{
    DeepStackFeatures, DeepStackPreparedPrefill, EngineEvent, SampleParams, XlaBatchEngine,
    XlaInferenceSession, XlaPreparedPrefillLogits, local_task_executor_probe,
    open_device_failing_late, prepare_gemma3_vlm_prefill, set_prefill_chunk_for_thread,
};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

const CAPACITY: usize = 8;
const HIDDEN: usize = 8;
const VOCAB: usize = 32;
const MROPE_HIDDEN: usize = 12;

/// The MLX side of the Gemma 3 mask parity test compares f32 forwards, so
/// pin MLX's f32 GEMMs to full precision before MLX latches TF32 (see the
/// same pin in the library's test build).
#[ctor::ctor(unsafe)]
fn pin_full_precision_f32_matmuls() {
    if std::env::var_os("MLX_ENABLE_TF32").is_none() {
        // SAFETY: ctor runs before main, on one thread, before anything
        // else can read the environment.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }
}

struct TinyModel {
    dir: TempDir,
    embeddings: Vec<f32>,
}

impl TinyModel {
    fn path(&self) -> &std::path::Path {
        self.dir.path()
    }

    fn prepared(&self, tokens: &[i32]) -> PreparedPrefill {
        let values = tokens
            .iter()
            .flat_map(|&token| {
                let row = token as usize * HIDDEN;
                self.embeddings[row..row + HIDDEN].iter().copied()
            })
            .collect::<Vec<_>>();
        PreparedPrefill::new(
            tokens.to_vec(),
            tensor_f32(&[1, tokens.len(), HIDDEN], &values),
            PreparedPositions::Sequential {
                start: 0,
                length: tokens.len(),
            },
            PreparedAttentionBias {
                tensor: tensor_f32(&[1, 1, 1, tokens.len()], &vec![0.0; tokens.len()]),
                causal: true,
            },
            Vec::new(),
        )
        .expect("valid prepared input")
    }
}

fn tensor_f32(shape: &[usize], values: &[f32]) -> OwnedTensor {
    OwnedTensor::new(
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        PreparedTensorDType::Float32,
        shape.to_vec(),
    )
    .expect("valid f32 tensor")
}

fn tensor_i32(shape: &[usize], values: &[i32]) -> OwnedTensor {
    OwnedTensor::new(
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        PreparedTensorDType::Int32,
        shape.to_vec(),
    )
    .expect("valid i32 tensor")
}

fn deterministic_values(elements: usize, seed: usize) -> Vec<f32> {
    (0..elements)
        .map(|index| (((index + seed * 17) % 29) as f32 - 14.0) * 0.003)
        .collect()
}

fn add_tensor(
    tensors: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
    name: impl Into<String>,
    shape: &[usize],
    values: Vec<f32>,
) {
    tensors.push((
        name.into(),
        shape.to_vec(),
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    ));
}

fn create_tiny_model() -> TinyModel {
    let dir = tempfile::tempdir().expect("temporary model directory");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"llama","hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"deepstack_language_layer_indices":[0,1],"deepstack_max_visual_positions":2}"#,
    )
    .expect("model config");

    let embeddings = deterministic_values(VOCAB * HIDDEN, 1);
    let mut tensors = Vec::new();
    add_tensor(
        &mut tensors,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        embeddings.clone(),
    );
    add_tensor(
        &mut tensors,
        "model.norm.weight",
        &[HIDDEN],
        vec![1.0; HIDDEN],
    );
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        add_tensor(
            &mut tensors,
            format!("{prefix}.input_layernorm.weight"),
            &[HIDDEN],
            vec![1.0; HIDDEN],
        );
        add_tensor(
            &mut tensors,
            format!("{prefix}.post_attention_layernorm.weight"),
            &[HIDDEN],
            vec![1.0; HIDDEN],
        );
        for (offset, suffix, shape) in [
            (2, "self_attn.q_proj.weight", vec![8, 8]),
            (3, "self_attn.k_proj.weight", vec![4, 8]),
            (4, "self_attn.v_proj.weight", vec![4, 8]),
            (5, "self_attn.o_proj.weight", vec![8, 8]),
            (6, "mlp.gate_proj.weight", vec![16, 8]),
            (7, "mlp.up_proj.weight", vec![16, 8]),
            (8, "mlp.down_proj.weight", vec![8, 16]),
        ] {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{suffix}"),
                &shape,
                deterministic_values(shape.iter().product(), layer * 10 + offset),
            );
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).expect("valid tensor view"),
            )
        })
        .collect::<HashMap<_, _>>();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("model weights");
    TinyModel { dir, embeddings }
}

fn create_tiny_mrope_model() -> TinyModel {
    let dir = tempfile::tempdir().expect("temporary M-RoPE model directory");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen2","hidden_size":12,"intermediate_size":24,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":6,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"attention_bias":true,"hidden_act":"silu","rope_scaling":{"rope_type":"mrope","mrope_section":[1,1,1]},"deepstack_language_layer_indices":[0,1],"deepstack_max_visual_positions":2}"#,
    )
    .expect("M-RoPE model config");

    let embeddings = deterministic_values(VOCAB * MROPE_HIDDEN, 31);
    let mut tensors = Vec::new();
    add_tensor(
        &mut tensors,
        "model.embed_tokens.weight",
        &[VOCAB, MROPE_HIDDEN],
        embeddings.clone(),
    );
    add_tensor(
        &mut tensors,
        "model.norm.weight",
        &[MROPE_HIDDEN],
        vec![1.0; MROPE_HIDDEN],
    );
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        add_tensor(
            &mut tensors,
            format!("{prefix}.input_layernorm.weight"),
            &[MROPE_HIDDEN],
            vec![1.0; MROPE_HIDDEN],
        );
        add_tensor(
            &mut tensors,
            format!("{prefix}.post_attention_layernorm.weight"),
            &[MROPE_HIDDEN],
            vec![1.0; MROPE_HIDDEN],
        );
        for (offset, suffix, shape) in [
            (2, "self_attn.q_proj.weight", vec![12, 12]),
            (3, "self_attn.k_proj.weight", vec![6, 12]),
            (4, "self_attn.v_proj.weight", vec![6, 12]),
            (5, "self_attn.o_proj.weight", vec![12, 12]),
            (6, "mlp.gate_proj.weight", vec![24, 12]),
            (7, "mlp.up_proj.weight", vec![24, 12]),
            (8, "mlp.down_proj.weight", vec![12, 24]),
        ] {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{suffix}"),
                &shape,
                deterministic_values(shape.iter().product(), layer * 20 + offset),
            );
        }
        for (offset, suffix, width) in [
            (11, "self_attn.q_proj.bias", 12),
            (12, "self_attn.k_proj.bias", 6),
            (13, "self_attn.v_proj.bias", 6),
        ] {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{suffix}"),
                &[width],
                deterministic_values(width, layer * 20 + offset),
            );
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).expect("valid tensor view"),
            )
        })
        .collect::<HashMap<_, _>>();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("M-RoPE model weights");
    TinyModel { dir, embeddings }
}

fn mrope_prepared(
    fixture: &TinyModel,
    tokens: &[i32],
    axes: [&[i32]; 3],
    rope_delta: i32,
) -> PreparedPrefill {
    let values = tokens
        .iter()
        .flat_map(|&token| {
            let row = token as usize * MROPE_HIDDEN;
            fixture.embeddings[row..row + MROPE_HIDDEN].iter().copied()
        })
        .collect::<Vec<_>>();
    let positions = axes
        .into_iter()
        .flat_map(|axis| axis.iter().copied())
        .collect::<Vec<_>>();
    PreparedPrefill::new(
        tokens.to_vec(),
        tensor_f32(&[1, tokens.len(), MROPE_HIDDEN], &values),
        PreparedPositions::Mrope3D {
            tensor: tensor_i32(&[3, tokens.len()], &positions),
            rope_delta,
        },
        PreparedAttentionBias {
            tensor: tensor_f32(&[1, 1, 1, tokens.len()], &vec![0.0; tokens.len()]),
            causal: true,
        },
        Vec::new(),
    )
    .expect("valid M-RoPE prepared input")
}

fn mrope_text_prepared(fixture: &TinyModel, tokens: &[i32]) -> PreparedPrefill {
    let values = tokens
        .iter()
        .flat_map(|&token| {
            let row = token as usize * MROPE_HIDDEN;
            fixture.embeddings[row..row + MROPE_HIDDEN].iter().copied()
        })
        .collect::<Vec<_>>();
    PreparedPrefill::new(
        tokens.to_vec(),
        tensor_f32(&[1, tokens.len(), MROPE_HIDDEN], &values),
        PreparedPositions::Sequential {
            start: 0,
            length: tokens.len(),
        },
        PreparedAttentionBias {
            tensor: tensor_f32(&[1, 1, 1, tokens.len()], &vec![0.0; tokens.len()]),
            causal: true,
        },
        Vec::new(),
    )
    .expect("valid text-only prepared input for an M-RoPE bundle")
}

fn deepstack_request(
    mut prepared: PreparedPrefill,
    visual_positions: &[i32],
    layer_indices: &[i32],
    hidden_size: usize,
    feature_value: f32,
) -> DeepStackPreparedPrefill {
    prepared.modalities = vec![PreparedModality {
        family: "deepstack-test".to_string(),
        item_count: usize::from(!visual_positions.is_empty()),
        token_count: visual_positions.len(),
    }];
    let features = DeepStackFeatures::new(
        tensor_i32(&[visual_positions.len()], visual_positions),
        tensor_f32(
            &[layer_indices.len(), visual_positions.len(), hidden_size],
            &vec![feature_value; layer_indices.len() * visual_positions.len() * hidden_size],
        ),
        tensor_i32(&[layer_indices.len()], layer_indices),
    )
    .expect("valid compact DeepStack features");
    DeepStackPreparedPrefill::new(prepared, features).expect("valid DeepStack request")
}

fn mrope_positions_for_one_d_fixture(
    mut prepared: PreparedPrefill,
    rope_delta: i32,
) -> PreparedPrefill {
    let sequence = prepared.sequence_len;
    let values = (0..3)
        .flat_map(|_| 0..sequence)
        .map(|position| position as i32)
        .collect::<Vec<_>>();
    prepared.positions = PreparedPositions::Mrope3D {
        tensor: tensor_i32(&[3, sequence], &values),
        rope_delta,
    };
    prepared
}

#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn local_task_token_and_prepared_paths_are_exact_with_mixed_slot_reuse() {
    let fixture = create_tiny_model();
    let tokens = [1, 2, 3];
    let prepared = fixture.prepared(&tokens);

    let mut token_session =
        XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
            .expect("token session");
    let mut prepared_session =
        XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
            .expect("prepared session");
    let text_output = token_session
        .generate_greedy(&tokens, 2, &[])
        .expect("token generation");
    let prepared_output = prepared_session
        .generate_prepared_greedy(&prepared, 2, &[])
        .expect("prepared generation");
    assert_eq!(prepared_output, text_output);

    let deepstack = deepstack_request(prepared.clone(), &[1, 2], &[0, 1], HIDDEN, 0.01);
    let mut deepstack_session =
        XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
            .expect("1D DeepStack session");
    let deepstack_output = deepstack_session
        .generate_deepstack_prepared_greedy(&deepstack, 3, &[])
        .expect("1D DeepStack prefill and first decode");
    assert_eq!(deepstack_output.len(), 3);

    let mut batch =
        XlaBatchEngine::load_with_context_capacity(fixture.path(), 4, "local-task", CAPACITY)
            .expect("mixed batch");
    let cancelled = batch
        .submit_prepared(prepared.clone(), 4, SampleParams::greedy())
        .expect("queue cancellation candidate");
    assert!(batch.cancel(cancelled));
    assert!(batch.pump().expect("drain cancelled request").is_empty());

    let text = batch
        .submit(&tokens, 4, SampleParams::greedy())
        .expect("queue token request");
    let embedded = batch
        .submit_prepared(prepared, 4, SampleParams::greedy())
        .expect("queue prepared request");
    let mut text_tokens = Vec::new();
    let mut prepared_tokens = Vec::new();
    while !batch.is_idle() {
        for event in batch.pump().expect("mixed batch pump") {
            if let EngineEvent::Token { req_id, token } = event {
                if req_id == text {
                    text_tokens.push(token);
                } else if req_id == embedded {
                    prepared_tokens.push(token);
                }
            }
        }
    }
    assert_eq!(prepared_tokens, text_tokens);
    assert_eq!(text_tokens.len(), 4);

    let reused = batch
        .submit_prepared(fixture.prepared(&tokens), 2, SampleParams::greedy())
        .expect("reuse released slot");
    let deepstack_id = batch
        .submit_deepstack_prepared(deepstack, 3, SampleParams::greedy())
        .expect("queue public 1D DeepStack request");
    let mut reused_seen = false;
    let mut deepstack_tokens = Vec::new();
    while !batch.is_idle() {
        for event in batch.pump().expect("pump reused and DeepStack slots") {
            if let EngineEvent::Token { req_id, token } = event {
                reused_seen |= req_id == reused;
                if req_id == deepstack_id {
                    deepstack_tokens.push(token);
                }
            }
        }
    }
    assert!(reused_seen);
    assert_eq!(deepstack_tokens, deepstack_output);

    let wrong_mode = deepstack_request(
        mrope_positions_for_one_d_fixture(fixture.prepared(&tokens), -1),
        &[1, 2],
        &[0, 1],
        HIDDEN,
        0.01,
    );
    let mut wrong_single =
        XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
            .expect("wrong-mode single session");
    let error = wrong_single
        .prefill_deepstack_prepared(&wrong_mode)
        .expect_err("M-RoPE positions must fail against a 1D DeepStack bundle");
    assert!(error.contains("position mode"));
    let pending_before = batch.pending_len();
    let error = batch
        .submit_deepstack_prepared(wrong_mode, 2, SampleParams::greedy())
        .expect_err("wrong-mode batch admission must fail closed");
    assert!(error.to_string().contains("position mode"));
    assert_eq!(batch.pending_len(), pending_before);
}

#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn local_task_mrope_prefill_decode_and_per_slot_deltas_execute() {
    let fixture = create_tiny_mrope_model();
    let tokens = [1, 2, 3, 4];
    let negative = mrope_prepared(
        &fixture,
        &tokens,
        [&[0, 1, 2, 3], &[0, 1, 3, 3], &[0, 2, 2, 3]],
        -1,
    );
    let positive = mrope_prepared(
        &fixture,
        &tokens,
        [&[0, 1, 1, 3], &[0, 1, 2, 3], &[0, 2, 1, 3]],
        2,
    );
    let negative_deepstack =
        deepstack_request(negative.clone(), &[1, 3], &[0, 1], MROPE_HIDDEN, 0.01);
    let positive_deepstack =
        deepstack_request(positive.clone(), &[1, 3], &[0, 1], MROPE_HIDDEN, 0.02);

    let mut single_text =
        XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
            .expect("M-RoPE single text session");
    let single_text_tokens = single_text
        .generate_greedy(&tokens, 3, &[])
        .expect("real-IREE M-RoPE text token prefill/decode");
    let mut single_prepared_text =
        XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
            .expect("M-RoPE single prepared-text session");
    let prepared_text_tokens = single_prepared_text
        .generate_prepared_greedy(&mrope_text_prepared(&fixture, &tokens), 3, &[])
        .expect("real-IREE M-RoPE sequential prepared prefill/decode");
    assert_eq!(
        prepared_text_tokens, single_text_tokens,
        "text-only sequential positions must canonicalize to three identical M-RoPE axes"
    );

    let mut single = XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
        .expect("M-RoPE single session");
    let single_tokens = single
        .generate_prepared_greedy(&negative, 3, &[])
        .expect("real-IREE M-RoPE single prefill/decode");
    assert_eq!(single_tokens.len(), 3);

    let mut single_deepstack =
        XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
            .expect("M-RoPE single DeepStack session");
    let single_deepstack_tokens = single_deepstack
        .generate_deepstack_prepared_greedy(&negative_deepstack, 3, &[])
        .expect("real-IREE M-RoPE DeepStack prefill and first decode");
    assert_eq!(single_deepstack_tokens.len(), 3);

    let mut atomic = XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
        .expect("M-RoPE DeepStack atomic-failure session");
    let first = atomic
        .prefill_deepstack_prepared(&negative_deepstack)
        .expect("seed negative-delta DeepStack state");
    let wrong_layers = deepstack_request(negative.clone(), &[1, 3], &[0], MROPE_HIDDEN, 0.01);
    let error = atomic
        .prefill_deepstack_prepared(&wrong_layers)
        .expect_err("runtime DeepStack schema mismatch must fail");
    assert!(error.contains("do not match compiled target layers"));
    let after_failure = mlxcel::InferenceSession::decode_step(&mut atomic, first)
        .expect("failed prefill must retain the prior signed-delta decode state");
    let mut control = XlaInferenceSession::load_with_context_capacity(fixture.path(), 2, CAPACITY)
        .expect("M-RoPE DeepStack atomic-failure control");
    let control_first = control
        .prefill_deepstack_prepared(&negative_deepstack)
        .expect("seed control negative-delta state");
    let control_next =
        mlxcel::InferenceSession::decode_step(&mut control, control_first).expect("decode control");
    assert_eq!(first, control_first);
    assert_eq!(after_failure, control_next);

    let mut batch =
        XlaBatchEngine::load_with_context_capacity(fixture.path(), 4, "local-task", CAPACITY)
            .expect("M-RoPE ragged batch");
    let text = batch
        .submit(&tokens, 3, SampleParams::greedy())
        .expect("text-only Qwen request canonicalizes to 3D with delta zero");
    let vision = batch
        .submit_deepstack_prepared(negative_deepstack, 3, SampleParams::greedy())
        .expect("negative-delta DeepStack vision request");
    let cancelled = batch
        .submit_deepstack_prepared(positive_deepstack.clone(), 3, SampleParams::greedy())
        .expect("positive-delta DeepStack cancellation candidate");
    assert!(batch.cancel(cancelled));

    let mut text_tokens = Vec::new();
    let mut vision_tokens = Vec::new();
    while !batch.is_idle() {
        for event in batch.pump().expect("mixed M-RoPE batch step") {
            if let EngineEvent::Token { req_id, token } = event {
                if req_id == text {
                    text_tokens.push(token);
                } else if req_id == vision {
                    vision_tokens.push(token);
                }
            }
        }
    }
    assert_eq!(
        text_tokens, single_text_tokens,
        "ragged text token prefill must upload the exact [3, capacity] position buffer"
    );
    assert_eq!(
        vision_tokens, single_deepstack_tokens,
        "single and ragged DeepStack logits must select the same M-RoPE tokens"
    );

    let reused = batch
        .submit_deepstack_prepared(positive_deepstack, 2, SampleParams::greedy())
        .expect("positive-delta DeepStack request enters a released slot");
    let reused_text = batch
        .submit(&tokens, 3, SampleParams::greedy())
        .expect("text token request reuses a released M-RoPE slot");
    let mut reused_tokens = 0;
    let mut reused_text_tokens = Vec::new();
    while !batch.is_idle() {
        for event in batch.pump().expect("mixed reused M-RoPE slots") {
            if let EngineEvent::Token { req_id, token } = event {
                if req_id == reused {
                    reused_tokens += 1;
                } else if req_id == reused_text {
                    reused_text_tokens.push(token);
                }
            }
        }
    }
    assert_eq!(reused_tokens, 2);
    assert_eq!(
        reused_text_tokens, single_text_tokens,
        "reused text slot must retain zero delta and canonical three-axis positions"
    );
}

const GEMMA3_HIDDEN: usize = 8;
const GEMMA3_CAPACITY: usize = 16;
const GEMMA3_PAD: i32 = 0;
const GEMMA3_IMAGE: i32 = 9;

/// Issue #4417: an embeddings prompt prefilled in chunks returns the logits of
/// the one-pass prefill, with a causal bias and with one that hides a key and
/// looks ahead inside a chunk. A bias that looks past its chunk is refused.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn local_task_chunked_embeddings_prefill_matches_one_pass() {
    const CAPACITY: usize = 14;
    const CHUNK: usize = 4;
    let fixture = create_tiny_model();
    let load = |chunk| {
        set_prefill_chunk_for_thread(Some(chunk));
        let engine = XlaPreparedPrefillLogits::load_with_context_capacity(
            fixture.path(),
            "local-task",
            CAPACITY,
        );
        set_prefill_chunk_for_thread(None);
        engine.expect("engine")
    };
    let (mut one, mut chunked) = (load(CAPACITY), load(CHUNK));
    // `edges` are extra `(query, key, bias)` cells over a causal mask.
    let explicit = |tokens: &[i32], edges: &[(usize, usize, f32)]| {
        let len = tokens.len();
        let mut bias: Vec<f32> = (0..len * len)
            .map(|cell| if cell % len <= cell / len { 0.0 } else { -1e30 })
            .collect();
        for &(query, key, value) in edges {
            bias[query * len + key] = value;
        }
        let mut prepared = fixture.prepared(tokens);
        prepared.attention_bias = PreparedAttentionBias {
            tensor: tensor_f32(&[1, 1, len, len], &bias),
            causal: false,
        };
        prepared
    };
    let assert_same = |what: &str, got: &[f32], want: &[f32]| {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.0 && scale.is_finite(), "{what}: scale {scale}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 5e-3 * scale, "{what}: {g} != {w}");
        }
    };
    for len in [CAPACITY, 9, 8, CHUNK + 1, CHUNK, CHUNK - 1, 1] {
        let tokens: Vec<i32> = (0..len as i32).map(|i| (i * 7 + 3) % 32).collect();
        let prepared = fixture.prepared(&tokens);
        let want = one.prefill_logits(&prepared).expect("one pass");
        let got = chunked.prefill_logits(&prepared).expect("chunks");
        assert_same(&format!("{len} embeddings"), &got, &want);
    }
    let tokens: Vec<i32> = (0..9).map(|i| (i * 7 + 3) % 32).collect();
    let causal = one.prefill_logits(&fixture.prepared(&tokens)).unwrap();
    let custom = explicit(&tokens, &[(8, 1, -1e30), (8, 6, -1e30), (5, 6, 0.0)]);
    let want = one.prefill_logits(&custom).expect("one pass");
    assert_ne!(want, causal, "the fixture must read the bias");
    let got = chunked.prefill_logits(&custom).expect("chunks");
    assert_same("explicit bias", &got, &want);

    let past_the_chunk = explicit(&tokens, &[(5, 8, 0.0)]);
    one.prefill_logits(&past_the_chunk).expect("one pass");
    let error = chunked
        .prefill_logits(&past_the_chunk)
        .expect_err("row 8 has no K/V when row 5 runs");
    assert!(error.contains("position 5 attends position 8"), "{error}");
}

/// `(((index + seed * 17) % 29) - 14) / 14 * scale`: deterministic values in
/// `[-scale, scale]`, large enough that a masking difference moves the logits
/// well past the parity tolerance.
fn scaled_values(elements: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..elements)
        .map(|index| (((index + seed * 17) % 29) as f32 - 14.0) / 14.0 * scale)
        .collect()
}

/// Tiny Gemma 3 text checkpoint: 2 layers, `sliding_window_pattern` 2 (layer
/// 0 sliding, layer 1 global) and a 4-token window. Returns the directory and
/// the embedding table.
fn create_tiny_gemma3_model() -> TinyModel {
    let dir = tempfile::tempdir().expect("temporary Gemma 3 model directory");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"gemma3_text","hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,"query_pre_attn_scalar":4,"sliding_window":4,"sliding_window_pattern":2,"max_position_embeddings":64,"hidden_activation":"gelu_pytorch_tanh","tie_word_embeddings":true}"#,
    )
    .expect("Gemma 3 model config");

    let embeddings = scaled_values(VOCAB * GEMMA3_HIDDEN, 3, 1.0);
    let mut tensors = Vec::new();
    add_tensor(
        &mut tensors,
        "model.embed_tokens.weight",
        &[VOCAB, GEMMA3_HIDDEN],
        embeddings.clone(),
    );
    add_tensor(
        &mut tensors,
        "model.norm.weight",
        &[GEMMA3_HIDDEN],
        scaled_values(GEMMA3_HIDDEN, 5, 0.2),
    );
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        for (offset, norm) in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ]
        .into_iter()
        .enumerate()
        {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{norm}.weight"),
                &[GEMMA3_HIDDEN],
                scaled_values(GEMMA3_HIDDEN, layer * 30 + 20 + offset, 0.2),
            );
        }
        for (offset, suffix, shape) in [
            (2, "self_attn.q_proj.weight", vec![8, 8]),
            (3, "self_attn.k_proj.weight", vec![4, 8]),
            (4, "self_attn.v_proj.weight", vec![4, 8]),
            (5, "self_attn.o_proj.weight", vec![8, 8]),
            (6, "mlp.gate_proj.weight", vec![16, 8]),
            (7, "mlp.up_proj.weight", vec![16, 8]),
            (8, "mlp.down_proj.weight", vec![8, 16]),
            (9, "self_attn.q_norm.weight", vec![4]),
            (10, "self_attn.k_norm.weight", vec![4]),
        ] {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{suffix}"),
                &shape,
                scaled_values(shape.iter().product(), layer * 30 + offset, 0.6),
            );
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).expect("valid tensor view"),
            )
        })
        .collect::<HashMap<_, _>>();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("Gemma 3 model weights");
    TinyModel { dir, embeddings }
}

fn mlx_to_vec_f32(array: &mlxcel_core::MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// The OpenXLA Gemma 3 image prefill against the MLX forward under the
/// transformers mask (issue #2781), in two precision arms (issue #2798).
///
/// A 12-token prompt with one 4-token image block at positions 3..=6 runs
/// past the 4-token window, so the sliding layer needs the band and the text
/// rows after the block need causal attention. The engine returns
/// final-position logits only, so every row is checked as the last row of
/// its own prefix, each side building its mask from the same prefix ids:
/// MLX through `multimodal_attention_mask` and its own window band, OpenXLA
/// through `prepare_gemma3_vlm_prefill` and the emitter's band.
///
/// Two arms, because the graph and mask are exact while the device default
/// precision is not. The f32 arm keeps the strict 1e-3 absolute bound and is
/// what catches a small masking difference. The default arm runs at the
/// device's production precision (f16 contractions on cuda/hip/metal, f32 on
/// `local-task`) with a bound scaled to each row's logit spread. With matching
/// post-scale inputs on GB10 (#4468), the largest absolute errors were 3.4e-6
/// or less in f32 and 5.4e-3 or less in f16. Letting every row attend to the
/// whole prompt instead broke both arms on 11 of 12 rows (up to 0.44).
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn local_task_gemma3_vlm_prefill_matches_mlx_mask() {
    static PRECISION_ENV: Mutex<()> = Mutex::new(());
    let _lock = PRECISION_ENV
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let precision = PrecisionEnv::capture();

    let strict = gemma3_vlm_prefill_parity_arm(&precision, true);
    let strict_failures = strict
        .iter()
        .filter(|row| row.max_abs_err > 1e-3)
        .map(|row| {
            format!(
                "row {}: |OpenXLA - MLX| = {:.3e} at logit {} (spread {:.3})",
                row.row, row.max_abs_err, row.column, row.logit_spread
            )
        })
        .collect::<Vec<_>>();
    assert!(
        strict_failures.is_empty(),
        "f32 arm rows past the 1e-3 mask tolerance: {strict_failures:#?}"
    );

    let production = gemma3_vlm_prefill_parity_arm(&precision, false);
    let production_failures = production
        .iter()
        .filter(|row| row.max_abs_err > f16_arm_tolerance(row.logit_spread) || !row.top1_matches)
        .map(|row| {
            format!(
                "row {}: |OpenXLA - MLX| = {:.3e} at logit {} (spread {:.3}, bound {:.3e}, \
                 top1 {} vs {})",
                row.row,
                row.max_abs_err,
                row.column,
                row.logit_spread,
                f16_arm_tolerance(row.logit_spread),
                row.openxla_top1,
                row.mlx_top1
            )
        })
        .collect::<Vec<_>>();
    assert!(
        production_failures.is_empty(),
        "production-precision arm rows past 5e-3 * max(1, spread) or with a differing top-1: \
         {production_failures:#?}"
    );
}

/// `5e-3 * max(1, spread)` from issue #2798. The measured f16 error is at
/// most about 2e-3 of a row's logit spread, so this keeps roughly 2.5x
/// headroom, and the #2789 mask bugs exceeded it by at least 10x.
fn f16_arm_tolerance(logit_spread: f32) -> f32 {
    5e-3 * logit_spread.max(1.0)
}

#[derive(Debug)]
struct Gemma3ParityRow {
    row: usize,
    column: usize,
    max_abs_err: f32,
    logit_spread: f32,
    top1_matches: bool,
    openxla_top1: usize,
    mlx_top1: usize,
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (index, &value)| {
            if value > best.1 { (index, value) } else { best }
        })
        .0
}

/// Restores `MLXCEL_XLA_PRECISION` on drop, so a panicking arm cannot leak
/// the forced precision into the rest of this binary.
struct PrecisionEnv {
    previous: Option<std::ffi::OsString>,
}

impl PrecisionEnv {
    fn capture() -> Self {
        Self {
            previous: std::env::var_os("MLXCEL_XLA_PRECISION"),
        }
    }

    /// `force_f32` pins the emit precision; otherwise the device default
    /// applies. The caller holds the test file's precision mutex.
    fn apply(&self, force_f32: bool) {
        // SAFETY: the caller holds `PRECISION_ENV`, this binary's only writer
        // of `MLXCEL_XLA_PRECISION`, across the whole two-arm run.
        unsafe {
            if force_f32 {
                std::env::set_var("MLXCEL_XLA_PRECISION", "f32");
            } else {
                std::env::remove_var("MLXCEL_XLA_PRECISION");
            }
        }
    }
}

impl Drop for PrecisionEnv {
    fn drop(&mut self) {
        // SAFETY: same mutex as `apply`, still held while this guard drops.
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var("MLXCEL_XLA_PRECISION", value),
                None => std::env::remove_var("MLXCEL_XLA_PRECISION"),
            }
        }
    }
}

fn gemma3_vlm_prefill_parity_arm(
    precision: &PrecisionEnv,
    force_f32: bool,
) -> Vec<Gemma3ParityRow> {
    let fixture = create_tiny_gemma3_model();
    let prompt = [2, 5, 7, 9, 9, 9, 9, 8, 5, 11, 12, 13];
    assert_eq!(prompt[3..7], [GEMMA3_IMAGE; 4]);
    let projected = scaled_values(4 * GEMMA3_HIDDEN, 41, 1.5);
    // The XLA token graph and its host producer use sqrt(hidden) in f32.
    // Since #4139 the MLX decoder multiplies *every* row by the bf16-rounded
    // scale. Match the inputs to the two masks, not the raw embeddings:
    // dividing just the image rows by the XLA scale left a 1.075e-3 error.
    let xla_scale = (GEMMA3_HIDDEN as f64).sqrt() as f32;
    let mlx_scale = 2.828125; // bf16(sqrt(8)), as in gemma3::embedding_scale

    let (model, _) = Gemma3Model::load(fixture.path()).expect("MLX Gemma 3 fixture");
    // Gemma 3's state is scheduler-owned, so the by-id forward runs over a
    // pool sequence.
    let mlx = mlxcel::models::pooled_model::Pooled::new(Gemma3Wrapper::new(model));
    // The precision is read at emit time and the vmfb cache is keyed per
    // precision, so each arm loads its own engine after setting the env.
    precision.apply(force_f32);
    let device = std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".to_string());
    let mut xla = XlaPreparedPrefillLogits::load_with_context_capacity(
        fixture.path(),
        &device,
        GEMMA3_CAPACITY,
    )
    .expect("OpenXLA Gemma 3 fixture");

    let arm = if force_f32 { "f32" } else { "production" };
    let mut rows = Vec::new();
    for len in 1..=prompt.len() {
        let ids = &prompt[..len];
        let image_rows = ids.iter().filter(|&&id| id == GEMMA3_IMAGE).count();
        let raw_text = ids
            .iter()
            .flat_map(|&id| {
                let row = id as usize * GEMMA3_HIDDEN;
                fixture.embeddings[row..row + GEMMA3_HIDDEN].iter().copied()
            })
            .collect::<Vec<_>>();
        let padding = vec![1; len];

        // OpenXLA: the production host producer (text rows scaled by
        // sqrt(hidden), image rows as projected, the #2773 mask).
        let prepared = prepare_gemma3_vlm_prefill(
            ids.to_vec(),
            &raw_text,
            &projected[..image_rows * GEMMA3_HIDDEN],
            &padding,
            GEMMA3_HIDDEN,
            GEMMA3_CAPACITY,
            GEMMA3_PAD,
            GEMMA3_IMAGE,
            usize::from(image_rows > 0),
        )
        .expect("Gemma 3 prepared prefill");
        let got = xla
            .prefill_logits(&prepared)
            .expect("OpenXLA embeddings prefill");

        // MLX: undo the decoder multiply for both the scaled text and the
        // unscaled projector output. Build the reference independently of XLA.
        let mut merged = raw_text
            .iter()
            .map(|&value| value * xla_scale / mlx_scale)
            .collect::<Vec<_>>();
        let mut image_row = 0;
        for (position, &id) in ids.iter().enumerate() {
            if id == GEMMA3_IMAGE {
                let source = &projected[image_row * GEMMA3_HIDDEN..(image_row + 1) * GEMMA3_HIDDEN];
                for (offset, value) in source.iter().enumerate() {
                    merged[position * GEMMA3_HIDDEN + offset] = value / mlx_scale;
                }
                image_row += 1;
            }
        }
        let input_ids = mlxcel_core::from_slice_i32(ids, &[1, len as i32]);
        let embeds = mlxcel_core::from_slice_f32(&merged, &[1, len as i32, GEMMA3_HIDDEN as i32]);
        let attention_mask = mlxcel_core::from_slice_i32(&padding, &[1, len as i32]);
        let mask = multimodal_attention_mask(
            MultimodalMask::Gemma3ImageBlocks,
            GEMMA3_IMAGE,
            &input_ids,
            &attention_mask,
        );
        let sequence = SequenceId::from_raw(2_781_000 + len as u64);
        mlx.prepare_sequence_state(sequence);
        let logits = mlx.forward_with_embeddings_and_sequence_id(
            &input_ids,
            Some(&embeds),
            Some(sequence),
            &mut [],
            Some(&mask),
        );
        let all = mlx_to_vec_f32(&logits);
        assert_eq!(all.len(), len * VOCAB, "MLX logits shape");
        let want = &all[(len - 1) * VOCAB..];

        assert_eq!(got.len(), VOCAB, "OpenXLA logits shape");
        let logit_spread = want.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            - want.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(
            logit_spread > 0.1,
            "{arm} arm row {}: logits too flat to compare",
            len - 1
        );
        let (column, error) = got
            .iter()
            .zip(want)
            .map(|(&g, &w)| (g - w).abs())
            .enumerate()
            .fold((0, 0.0f32), |best, (column, error)| {
                if error > best.1 {
                    (column, error)
                } else {
                    best
                }
            });
        let openxla_top1 = argmax(&got);
        let mlx_top1 = argmax(want);
        println!(
            "{arm} arm row {}: max |OpenXLA - MLX| = {error:.3e} at logit {column} \
             (spread {logit_spread:.3}, top1 {openxla_top1} vs {mlx_top1})",
            len - 1
        );
        rows.push(Gemma3ParityRow {
            row: len - 1,
            column,
            max_abs_err: error,
            logit_spread,
            top1_matches: openxla_top1 == mlx_top1,
            openxla_top1,
            mlx_top1,
        });
    }
    rows
}

/// Issue #4574: IREE releases a CUDA device that fails late but leaves the
/// pointer set, and every caller of the shim releases the pointer it finds.
#[test]
#[ignore = "requires the pinned IREE runtime"]
fn a_device_that_fails_late_leaves_no_pointer_to_release() {
    const RESOURCE_EXHAUSTED: i32 = 8;
    assert_eq!(open_device_failing_late(), (RESOURCE_EXHAUSTED, false));
}

/// Issue #2790: the shim builds the local-task executor itself with 8 MiB
/// worker stacks. This binary links CUDA, whose static TLS (about 235 KB on
/// GB10) does not fit IREE's 128 KiB flag default, so creating workers here
/// fails with EINVAL ("thread creation failed with 22") unless the stack is
/// set. The global flag registry keeps its default: nothing was parsed into
/// it.
#[test]
#[ignore = "requires the pinned IREE runtime"]
fn local_task_executor_uses_8_mib_stacks_without_iree_flags() {
    const IREE_FLAG_DEFAULT_STACK: i64 = 128 * 1024;
    let probe = local_task_executor_probe(2).expect("two workers start");
    assert_eq!(probe.worker_stack_size, 8 * 1024 * 1024);
    assert_eq!(probe.worker_count, 2);
    assert!(
        probe
            .flag_worker_stack_size
            .is_none_or(|flag| flag == IREE_FLAG_DEFAULT_STACK),
        "the device must not configure IREE's global task flags: {probe:?}"
    );

    let physical = local_task_executor_probe(0).expect("the physical-core topology starts");
    assert!(physical.worker_count >= 1, "{physical:?}");
    assert_eq!(physical.worker_stack_size, 8 * 1024 * 1024);
}
