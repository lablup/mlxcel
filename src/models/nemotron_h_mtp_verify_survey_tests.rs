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

//! Sub-operation block-versus-rows survey of a real Nemotron-H checkpoint
//! (issue #3878). Ignored; run under the GPU lock:
//!
//! ```text
//! MTP_VERIFY_SURVEY_MODEL=models/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
//! cargo test --profile test-fast --features cuda -p mlxcel --lib \
//!     nemotron_h::mtp_verify_survey_tests -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `MTP_VERIFY_SURVEY_WIDTHS` (default `2,3,4`) picks the block widths. The
//! first Mamba, attention and MoE layer are surveyed, plus the head. Every
//! verdict is one `SUBOP` line (see [`crate::models::mtp_verify_subop_survey`]).
//! A projection is surveyed through `block_projection`, the call the verify
//! forward makes; its `.matmul` twin is the layer's own forward over the
//! block, and a `KIND` line says whether the layer is dense or quantized.
//!
//! `nemotron_h_block_verify_probe_and_cost` then runs the family's own
//! block-versus-chain probe for every plan in `MTP_VERIFY_SURVEY_PLANS`
//! (`PROBE` lines) and times one verify forward of each width as a chain and
//! as a block against the same number of classic decode steps (`COST` lines,
//! after a `MTP_VERIFY_SURVEY_PROMPT`-token prompt, default 64).
//! `MTP_VERIFY_SURVEY_ONLY=subops|probe` runs one half.

use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{BlockType, NemotronHMixer, NemotronHModel, NemotronLayerCache};
use crate::LoadedModel;
use crate::models::mtp_block_verify::{MtpVerifyMode, block_dense, block_projection};
use crate::models::mtp_verify_subop_survey::{
    SubopVerdict, env_list, median_of, plans_from_env, row_of, survey, survey_with,
};
use crate::models::speculative_exactness_draws as draws;

const REPS: usize = 9;

/// One `KIND` line: whether a surveyed projection is dense or quantized. The
/// `.matmul` verdicts are the layer's own forward over the block, which for a
/// dense layer is `matmul` (cuBLASLt at several rows on CUDA); the plain ones
/// go through `block_projection`, as the verify forward does (issue #3912).
fn kind(name: &str, linear: &mlxcel_core::layers::UnifiedLinear) {
    let kind = if linear.is_quantized() {
        "quantized"
    } else {
        "dense"
    };
    println!("KIND\t{name}\t{kind}");
}

fn eval(array: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    mlxcel_core::eval(&array);
    array
}

/// The input of layer `upto` for `tokens`, through a multi-token forward on
/// throwaway caches: plausible activations to survey on.
fn layer_input(model: &NemotronHModel, tokens: &[i32], upto: usize) -> UniquePtr<MlxArray> {
    let mut caches = model.make_caches();
    let mut h = model.embeddings.forward(&draws::as_input(tokens));
    let mut slot = 0;
    for (layer, block_type) in model.layers.iter().zip(&model.block_types).take(upto) {
        h = if block_type.needs_cache() {
            let cache = &mut caches[slot];
            slot += 1;
            match cache {
                NemotronLayerCache::Mamba(mamba) => layer.forward(&h, None, Some(mamba), None),
                NemotronLayerCache::Attention(kv) => layer.forward(&h, None, None, Some(kv)),
            }
        } else {
            layer.forward(&h, None, None, None)
        };
        mlxcel_core::eval(&h);
    }
    eval(h)
}

fn survey_layer(model: &NemotronHModel, index: usize, x: &MlxArray, out: &mut Vec<SubopVerdict>) {
    let layer = &model.layers[index];
    let shape = mlxcel_core::array_shape(x);
    let (rows, hidden) = (shape[1], shape[2]);
    let mut push = |verdict: SubopVerdict| {
        println!("{}", verdict.line());
        out.push(verdict);
    };
    let tag = |op: &str| format!("L{index}.{op}");
    push(survey(&tag("norm"), x, 1, REPS, |x, _| {
        layer.norm.forward(x)
    }));
    let normed = eval(layer.norm.forward(x));
    match &layer.mixer {
        NemotronHMixer::Attention(attn) => {
            kind(&tag("attn.q_proj"), &attn.q_proj);
            push(survey(
                &tag("attn.q_proj.matmul"),
                &normed,
                1,
                REPS,
                |x, _| attn.q_proj.forward(x),
            ));
            push(survey(&tag("attn.q_proj"), &normed, 1, REPS, |x, _| {
                block_projection(&attn.q_proj, x)
            }));
            push(survey(&tag("attn.k_proj"), &normed, 1, REPS, |x, _| {
                block_projection(&attn.k_proj, x)
            }));
            push(survey(&tag("attn.v_proj"), &normed, 1, REPS, |x, _| {
                block_projection(&attn.v_proj, x)
            }));
            let attn_like = eval(attn.q_proj.forward(&normed));
            push(survey(&tag("attn.o_proj"), &attn_like, 1, REPS, |x, _| {
                block_projection(&attn.o_proj, x)
            }));
        }
        NemotronHMixer::MLP(mlp) => {
            push(survey(&tag("mlp"), &normed, 1, REPS, |x, _| mlp.forward(x)));
        }
        NemotronHMixer::MoE(moe) => {
            push(survey(&tag("moe"), &normed, 1, REPS, |x, _| moe.forward(x)));
            let flat = eval(mlxcel_core::reshape(&normed, &[rows, hidden]));
            let gate = |x: &MlxArray| moe.gate.select(&block_dense(x, &moe.gate.weight));
            push(survey(&tag("moe.gate.indices"), &flat, 0, REPS, |x, _| {
                gate(x).0
            }));
            push(survey(&tag("moe.gate.scores"), &flat, 0, REPS, |x, _| {
                gate(x).1
            }));
            push(survey(
                &tag("moe.gate.scores.matmul"),
                &flat,
                0,
                REPS,
                |x, _| moe.gate.forward(x).1,
            ));
            let indices = eval(moe.gate.forward(&flat).0);
            let expert_input = match &moe.fc1_latent_proj {
                Some(fc1) => {
                    kind(&tag("moe.latent_in"), fc1);
                    push(survey(&tag("moe.latent_in"), &flat, 0, REPS, |x, _| {
                        block_projection(fc1, x)
                    }));
                    eval(fc1.forward(&flat))
                }
                None => mlxcel_core::copy(&flat),
            };
            // The experts alone, on the block's own routing.
            push(survey(
                &tag("moe.experts"),
                &expert_input,
                0,
                REPS,
                |x, start| {
                    let count = mlxcel_core::array_shape(x)[0];
                    let picked = slice_axis(&indices, 0, start as i32, start as i32 + count);
                    moe.switch_mlp.forward(x, &picked)
                },
            ));
            if let Some(fc2) = &moe.fc2_latent_proj {
                push(survey(
                    &tag("moe.latent_out"),
                    &expert_input,
                    0,
                    REPS,
                    |x, _| block_projection(fc2, x),
                ));
            }
            if let Some(shared) = &moe.shared_experts {
                push(survey(&tag("moe.shared"), &flat, 0, REPS, |x, _| {
                    shared.forward(x)
                }));
            }
        }
        NemotronHMixer::Mamba(mamba) => {
            kind(&tag("mamba.in_proj"), &mamba.in_proj);
            push(survey(
                &tag("mamba.in_proj.matmul"),
                &normed,
                1,
                REPS,
                |x, _| mamba.in_proj.forward(x),
            ));
            push(survey(&tag("mamba.in_proj"), &normed, 1, REPS, |x, _| {
                block_projection(&mamba.in_proj, x)
            }));
            let projected = eval(mamba.in_proj.forward(&normed));
            let inter = mamba.intermediate_size as i32;
            let conv_dim = mamba.conv_dim as i32;
            let kernel = mamba.conv_kernel_size as i32;
            let conv_input = slice_axis(&projected, -1, inter, inter + conv_dim);
            // A stand-in conv window: the block's own first rows, repeated.
            let state = mlxcel_core::concatenate_many(
                &(0..kernel - 1)
                    .map(|_| slice_axis(&conv_input, 1, 0, 1))
                    .collect::<Vec<_>>()
                    .iter()
                    .map(|a| a.as_ref().expect("slice"))
                    .collect::<Vec<_>>(),
                1,
            );
            let padded = eval(mlxcel_core::concatenate(&state, &conv_input, 1));
            let conv = |input: &MlxArray| {
                mlxcel_core::conv1d(input, &mamba.conv_weight, 1, 0, 1, conv_dim)
            };
            let windows: Vec<UniquePtr<MlxArray>> = (0..rows)
                .map(|i| {
                    let window =
                        mlxcel_core::contiguous(&slice_axis(&padded, 1, i, i + kernel), false);
                    eval(window)
                })
                .collect();
            push(survey_with(
                &tag("mamba.conv1d"),
                rows as usize,
                1,
                REPS,
                || conv(&padded),
                |i| conv(&windows[i]),
            ));
            let gate = eval(slice_axis(&projected, -1, 0, inter));
            let gate_rows: Vec<UniquePtr<MlxArray>> =
                (0..rows).map(|i| row_of(&gate, 1, i)).collect();
            push(survey_with(
                &tag("mamba.gated_norm"),
                rows as usize,
                1,
                REPS,
                || mamba.norm.forward(&gate, Some(&gate)),
                |i| mamba.norm.forward(&gate_rows[i], Some(&gate_rows[i])),
            ));
            let normed_y = eval(mamba.norm.forward(&gate, Some(&gate)));
            push(survey(
                &tag("mamba.out_proj"),
                &normed_y,
                1,
                REPS,
                |x, _| block_projection(&mamba.out_proj, x),
            ));
        }
    }
}

/// One load serves both halves: the 120B pack takes minutes to read.
#[test]
#[ignore = "needs a real Nemotron-H checkpoint; see the module docs"]
fn nemotron_h_verify_survey() {
    let Ok(dir) = std::env::var("MTP_VERIFY_SURVEY_MODEL") else {
        eprintln!("MTP_VERIFY_SURVEY_MODEL is not set; nothing surveyed");
        return;
    };
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (loaded, _tokenizer) =
        crate::load_model(std::path::Path::new(&dir)).expect("load the checkpoint");
    let model: &NemotronHModel = match &loaded {
        LoadedModel::NemotronH(model) => model,
        LoadedModel::NemotronHNanoOmniVLM(vlm) => &vlm.text_model,
        _ => panic!("MTP_VERIFY_SURVEY_MODEL is not a Nemotron-H checkpoint"),
    };
    let only = std::env::var("MTP_VERIFY_SURVEY_ONLY").unwrap_or_default();
    if only != "probe" {
        subops_block_versus_rows(model);
    }
    if only != "subops" {
        block_verify_probe_and_cost(model);
    }
}

fn block_verify_probe_and_cost(model: &NemotronHModel) {
    let widths = env_list("MTP_VERIFY_SURVEY_WIDTHS", &[2, 3, 4]);
    let prompt_len = env_list("MTP_VERIFY_SURVEY_PROMPT", &[64])[0];
    let vocab = model.vocab_size();
    let plans = plans_from_env();
    for (name, plan) in &plans {
        for &width in &widths {
            let start = std::time::Instant::now();
            let verdict = model.probe_block_chain_exactness(width, MtpVerifyMode::Block(*plan));
            println!(
                "PROBE\t{name}\tK={width}\t{}\t{:.1}s",
                verdict.reason(),
                start.elapsed().as_secs_f64()
            );
        }
    }

    let prompt = draws::as_input(&draws::prompt_tokens(0, prompt_len, vocab));
    let prefilled = || {
        let mut state = NemotronHModel::make_caches(model);
        mlxcel_core::eval(&model.last_logits_with_caches(&prompt, &mut state, prompt_len - 1));
        state
    };
    for &width in &widths {
        let mut arms: Vec<(String, MtpVerifyMode)> = vec![("chain".into(), MtpVerifyMode::Chain)];
        arms.extend(
            plans
                .iter()
                .map(|(n, p)| (n.clone(), MtpVerifyMode::Block(*p))),
        );
        let mut states: Vec<_> = arms.iter().map(|_| prefilled()).collect();
        let mut classic_state = prefilled();
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
        let mut classic = Vec::new();
        for rep in 0..REPS + 2 {
            let tokens = draws::block_tokens(rep, width, vocab);
            let start = std::time::Instant::now();
            for token in &tokens {
                let logits =
                    model.forward_with_caches(&draws::as_input(&[*token]), &mut classic_state);
                mlxcel_core::eval(&logits);
            }
            let classic_ms = start.elapsed().as_secs_f64() * 1e3;
            for (arm, (_, mode)) in arms.iter().enumerate() {
                let start = std::time::Instant::now();
                let out = model.forward_speculative(&tokens, &mut states[arm], *mode);
                mlxcel_core::eval(&out.logits);
                mlxcel_core::eval(&out.hidden);
                // The first two rounds warm kernels and caches.
                if rep >= 2 {
                    samples[arm].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
            if rep >= 2 {
                classic.push(classic_ms);
            }
        }
        let classic = median_of(classic);
        for ((name, _), samples) in arms.iter().zip(samples) {
            let ms = median_of(samples);
            println!(
                "COST\tK={width}\t{name}\tverify_ms={ms:.2}\tclassic_{width}_steps_ms={classic:.2}\t\
                 steps={:.2}",
                ms / (classic / width as f64)
            );
        }
    }
}

fn subops_block_versus_rows(model: &NemotronHModel) {
    let widths = env_list("MTP_VERIFY_SURVEY_WIDTHS", &[2, 3, 4]);
    let first = |wanted: BlockType| model.block_types.iter().position(|bt| *bt == wanted);
    let layers: Vec<usize> = [
        BlockType::Mamba,
        BlockType::Attention,
        BlockType::MoE,
        BlockType::MLP,
    ]
    .into_iter()
    .filter_map(first)
    .collect();
    let mut verdicts = Vec::new();
    for (draw, &width) in widths.iter().enumerate() {
        let tokens = draws::block_tokens(draw, width, model.vocab_size());
        let ids = draws::as_input(&tokens);
        let verdict = survey("embed", &ids, 1, REPS, |ids, _| {
            model.embeddings.forward(ids)
        });
        println!("{}", verdict.line());
        verdicts.push(verdict);
        for &layer in &layers {
            let x = layer_input(model, &tokens, layer);
            survey_layer(model, layer, &x, &mut verdicts);
        }
        let last = layer_input(model, &tokens, model.layers.len());
        let verdict = survey("norm_f", &last, 1, REPS, |x, _| model.norm_f.forward(x));
        println!("{}", verdict.line());
        verdicts.push(verdict);
        let normed = eval(model.norm_f.forward(&last));
        kind("lm_head", &model.lm_head);
        let verdict = survey("lm_head.matmul", &normed, 1, REPS, |x, _| {
            model.lm_head.forward(x)
        });
        println!("{}", verdict.line());
        verdicts.push(verdict);
        let verdict = survey("lm_head", &normed, 1, REPS, |x, _| {
            block_projection(&model.lm_head, x)
        });
        println!("{}", verdict.line());
        verdicts.push(verdict);
    }
    let differing: Vec<String> = verdicts
        .iter()
        .filter(|v| !v.is_equal())
        .map(|v| format!("{} K={}", v.name, v.width))
        .collect();
    println!("SUBOP-SUMMARY\tdiffering\t{differing:?}");
}
