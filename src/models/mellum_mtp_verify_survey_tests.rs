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

//! Sub-operation block-versus-rows survey of a real Mellum checkpoint
//! (issue #3878). Ignored; run under the GPU lock:
//!
//! ```text
//! MTP_VERIFY_SURVEY_MODEL=models/Mellum2.1-12B-A2.5B-Thinking-MTP \
//! cargo test --profile test-fast --features cuda -p mlxcel --lib \
//!     mellum_mtp_verify_survey_tests -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `MTP_VERIFY_SURVEY_WIDTHS` (default `2,3,4`) picks the block widths and
//! `MTP_VERIFY_SURVEY_LAYERS` (default `0,3`: one sliding, one full layer)
//! the layers. Every verdict is one `SUBOP` line (see
//! [`crate::models::mtp_verify_subop_survey`]).
//!
//! `mellum_block_verify_probe_and_cost` then runs the family's own
//! block-versus-chain probe for the chain and for every plan in
//! `MTP_VERIFY_SURVEY_PLANS` (`PROBE` lines; `PROBE-AT` lines per prompt
//! length in `MTP_VERIFY_SURVEY_PROBE_PROMPTS`) and times one verify forward
//! of each width as a chain and as a block against the same number of
//! classic decode steps (`COST` lines, after a `MTP_VERIFY_SURVEY_PROMPT`-token
//! prompt, default 64).
//!
//! `mellum_decode_reproducibility` is the null arm for all of the above: it
//! repeats the classic decode loop itself on separately prefilled states
//! (`REPRO` lines per prompt length in `MTP_VERIFY_SURVEY_NULL_PROMPTS`).
//! Where it reports differing bytes, no block-versus-chain comparison at that
//! context length means anything.

use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{MLPType, MellumModel, MellumWrapper};
use crate::models::mtp_block_verify::{MtpVerifyMode, block_projection, block_tied_head};
use crate::models::mtp_verify_subop_survey::{
    SubopVerdict, env_list, median_of, plans_from_env, survey,
};
use crate::models::speculative_exactness_draws as draws;

const REPS: usize = 9;

fn eval(array: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    mlxcel_core::eval(&array);
    array
}

/// The input of layer `upto` for `tokens`, through a causal multi-token
/// forward on throwaway caches: plausible activations to survey on.
fn layer_input(model: &MellumModel, tokens: &[i32], upto: usize) -> UniquePtr<MlxArray> {
    let mut caches = model.make_caches();
    let mut h = model.embed_tokens.forward(&draws::as_input(tokens));
    for (index, layer) in model.layers.iter().enumerate().take(upto) {
        h = layer.forward(
            &h,
            super::layer_state_as_interface(&mut caches[index]),
            None,
        );
        mlxcel_core::eval(&h);
    }
    eval(h)
}

fn survey_layer(model: &MellumModel, index: usize, x: &MlxArray, out: &mut Vec<SubopVerdict>) {
    let layer = &model.layers[index];
    let attn = &layer.self_attn;
    let shape = mlxcel_core::array_shape(x);
    let (b, l) = (shape[0], shape[1]);
    let tag = |op: &str| {
        let kind = if attn.is_sliding { "sliding" } else { "full" };
        format!("L{index}.{kind}.{op}")
    };
    let mut run = |op: &str,
                   block: &MlxArray,
                   axis: i32,
                   f: &dyn Fn(&MlxArray, usize) -> UniquePtr<MlxArray>| {
        let verdict = survey(&tag(op), block, axis, REPS, f);
        println!("{}", verdict.line());
        out.push(verdict);
    };

    run("input_layernorm", x, 1, &|x, _| {
        layer.input_layernorm.forward(x)
    });
    let normed = eval(layer.input_layernorm.forward(x));
    // `.matmul` is the layer's own forward over the block; the plain name
    // is `block_projection`, the call the verify forward makes (issue #3912).
    run("q_proj.matmul", &normed, 1, &|x, _| attn.q_proj.forward(x));
    run("q_proj", &normed, 1, &|x, _| {
        block_projection(&attn.q_proj, x)
    });
    run("k_proj", &normed, 1, &|x, _| {
        block_projection(&attn.k_proj, x)
    });
    run("v_proj", &normed, 1, &|x, _| {
        block_projection(&attn.v_proj, x)
    });

    let q = eval(mlxcel_core::reshape(
        &attn.q_proj.forward(&normed),
        &[b, l, attn.num_heads, attn.head_dim],
    ));
    run("q_norm", &q, 1, &|x, _| attn.q_norm.forward(x));
    let q_heads = eval(mlxcel_core::transpose_axes(
        &attn.q_norm.forward(&q),
        &[0, 2, 1, 3],
    ));
    let offset = 37;
    run("rope", &q_heads, 2, &|x, start| {
        let offset = offset + start as i32;
        match &attn.rope_freqs {
            Some(freqs) => {
                let x = if (attn.rope_mscale - 1.0).abs() > 1e-6 {
                    mlxcel_core::multiply_scalar(x, attn.rope_mscale)
                } else {
                    mlxcel_core::copy(x)
                };
                mlxcel_core::fast_rope_with_freqs(&x, attn.head_dim, false, 1.0, offset, freqs)
            }
            None => mlxcel_core::fast_rope(x, attn.head_dim, false, attn.rope_base, 1.0, offset),
        }
    });
    // The attention output has the query projection's width.
    let attn_like = eval(attn.q_proj.forward(&normed));
    run("o_proj", &attn_like, 1, &|x, _| {
        block_projection(&attn.o_proj, x)
    });

    run("post_attention_layernorm", x, 1, &|x, _| {
        layer.post_attention_layernorm.forward(x)
    });
    let normed = eval(layer.post_attention_layernorm.forward(x));
    run("mlp", &normed, 1, &|x, _| layer.mlp.forward(x));
    if let MLPType::MoE(moe) = &layer.mlp {
        let flat = eval(mlxcel_core::reshape(&normed, &[l, shape[2]]));
        run("moe.gate.matmul", &flat, 0, &|x, _| moe.gate.forward(x));
        run("moe.gate", &flat, 0, &|x, _| block_projection(&moe.gate, x));
        let logits = eval(moe.gate.forward(&flat));
        run("moe.softmax", &logits, 0, &|x, _| {
            mlxcel_core::softmax_precise(x, -1)
        });
        let k = moe.num_experts_per_tok as i32;
        let experts = mlxcel_core::array_shape(&logits)[1];
        let topk = |logits: &MlxArray| {
            let indices = mlxcel_core::argpartition(logits, experts - k, -1);
            slice_axis(&indices, 1, experts - k, experts)
        };
        run("moe.topk", &logits, 0, &|x, _| topk(x));
        // The experts alone, on the block's own routing, so a routing-order
        // difference does not hide behind the expert kernels.
        let indices = eval(topk(&logits));
        run("moe.experts", &flat, 0, &|x, start| {
            let rows = mlxcel_core::array_shape(x)[0];
            let picked = slice_axis(&indices, 0, start as i32, start as i32 + rows);
            moe.switch_mlp.forward(x, &picked)
        });
    }
}

#[test]
#[ignore = "needs a real Mellum checkpoint; see the module docs"]
fn mellum_verify_subops_block_versus_rows() {
    let Ok(dir) = std::env::var("MTP_VERIFY_SURVEY_MODEL") else {
        eprintln!("MTP_VERIFY_SURVEY_MODEL is not set; nothing surveyed");
        return;
    };
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, args) = MellumModel::load(&dir).expect("load the Mellum checkpoint");
    let widths = env_list("MTP_VERIFY_SURVEY_WIDTHS", &[2, 3, 4]);
    let layers = env_list("MTP_VERIFY_SURVEY_LAYERS", &[0, 3]);
    let mut verdicts = Vec::new();
    for (draw, &width) in widths.iter().enumerate() {
        let tokens = draws::block_tokens(draw, width, args.vocab_size);
        let ids = draws::as_input(&tokens);
        let verdict = survey("embed", &ids, 1, REPS, |ids, _| {
            model.embed_tokens.forward(ids)
        });
        println!("{}", verdict.line());
        verdicts.push(verdict);
        for &layer in &layers {
            let x = layer_input(&model, &tokens, layer);
            survey_layer(&model, layer, &x, &mut verdicts);
        }
        let last = layer_input(&model, &tokens, model.layers.len());
        for (name, verdict) in [
            (
                "final_norm",
                survey("final_norm", &last, 1, REPS, |x, _| model.norm.forward(x)),
            ),
            (
                "lm_head",
                survey(
                    "lm_head",
                    &eval(model.norm.forward(&last)),
                    1,
                    REPS,
                    |x, _| match &model.lm_head {
                        Some(head) => block_projection(head, x),
                        None => block_tied_head(&model.embed_tokens, x),
                    },
                ),
            ),
            (
                "lm_head.matmul",
                survey(
                    "lm_head.matmul",
                    &eval(model.norm.forward(&last)),
                    1,
                    REPS,
                    |x, _| model.project_normed(x),
                ),
            ),
        ] {
            let _ = name;
            println!("{}", verdict.line());
            verdicts.push(verdict);
        }
    }
    let differing: Vec<String> = verdicts
        .iter()
        .filter(|v| !v.is_equal())
        .map(|v| format!("{} K={}", v.name, v.width))
        .collect();
    println!("SUBOP-SUMMARY\tdiffering\t{differing:?}");
}

#[test]
#[ignore = "needs a real Mellum checkpoint; see the module docs"]
fn mellum_block_verify_probe_and_cost() {
    let Ok(dir) = std::env::var("MTP_VERIFY_SURVEY_MODEL") else {
        eprintln!("MTP_VERIFY_SURVEY_MODEL is not set; nothing surveyed");
        return;
    };
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, args) = MellumModel::load(&dir).expect("load the Mellum checkpoint");
    let model = MellumWrapper::new(model);
    let widths = env_list("MTP_VERIFY_SURVEY_WIDTHS", &[2, 3, 4]);
    let prompt_len = env_list("MTP_VERIFY_SURVEY_PROMPT", &[64])[0];
    let plans = plans_from_env();
    for &width in &widths {
        let verdict = model.probe_block_chain_exactness(width, MtpVerifyMode::Chain);
        println!("PROBE\tchain\tK={width}\t{}", verdict.reason());
    }
    // Per prompt length, so a divergence names the context it needs.
    let lengths = env_list("MTP_VERIFY_SURVEY_PROBE_PROMPTS", &[]);
    let mut modes: Vec<(String, MtpVerifyMode)> = vec![("chain".into(), MtpVerifyMode::Chain)];
    modes.extend(
        plans
            .iter()
            .map(|(n, p)| (n.clone(), MtpVerifyMode::Block(*p))),
    );
    for (name, mode) in &modes {
        for &width in &widths {
            for &length in &lengths {
                let verdict = model.probe_block_chain_exactness_at(width, *mode, &[length]);
                println!(
                    "PROBE-AT\t{name}\tK={width}\tprompt={length}\t{}",
                    verdict.reason()
                );
            }
        }
    }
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

    let prompt = draws::as_input(&draws::prompt_tokens(0, prompt_len, args.vocab_size));
    let prefilled = || {
        let mut state = model.fresh_state();
        mlxcel_core::eval(&model.model.forward_with_caches(&prompt, &mut state));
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
            let tokens = draws::block_tokens(rep, width, args.vocab_size);
            let start = std::time::Instant::now();
            for token in &tokens {
                let logits = model
                    .model
                    .forward_with_caches(&draws::as_input(&[*token]), &mut classic_state);
                mlxcel_core::eval(&logits);
            }
            let classic_ms = start.elapsed().as_secs_f64() * 1e3;
            for (arm, (_, mode)) in arms.iter().enumerate() {
                let start = std::time::Instant::now();
                let (logits, hidden) = model.mtp_verify_on_state(&tokens, &mut states[arm], *mode);
                mlxcel_core::eval(&logits);
                mlxcel_core::eval(&hidden);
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

/// Whether classic decode is reproducible at a given context length, and
/// what a lazily built pair of steps changes: for each prompt length in
/// `MTP_VERIFY_SURVEY_NULL_PROMPTS`, four decode steps on separately
/// prefilled states, compared step by step against a reference run.
///
/// - `eager`: one evaluated step at a time, the classic decode loop.
/// - `lazy`: all four steps built before any is evaluated.
/// - `scoped`: `eager` inside a `DecodeLookaheadAppendScope` with the undo
///   log sized, as the verify chain runs.
#[test]
#[ignore = "needs a real Mellum checkpoint; see the module docs"]
fn mellum_decode_reproducibility() {
    use mlxcel_core::cache::{DecodeLookaheadAppendScope, LayerState};
    let Ok(dir) = std::env::var("MTP_VERIFY_SURVEY_MODEL") else {
        eprintln!("MTP_VERIFY_SURVEY_MODEL is not set; nothing surveyed");
        return;
    };
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, args) = MellumModel::load(&dir).expect("load the Mellum checkpoint");
    let model = MellumWrapper::new(model);
    let steps = 4;
    let run = |prompt_len: usize, lazy: bool, scoped: bool| -> Vec<Vec<u8>> {
        let prompt = draws::as_input(&draws::prompt_tokens(0, prompt_len, args.vocab_size));
        let mut state = model.fresh_state();
        mlxcel_core::eval(&model.model.forward_with_caches(&prompt, &mut state));
        if scoped {
            for layer in state.iter_mut() {
                if let LayerState::Rotating(cache) = layer {
                    cache.set_decode_undo_depth(steps);
                }
            }
        }
        let _scope = scoped.then(DecodeLookaheadAppendScope::enter);
        let tokens = draws::block_tokens(0, steps, args.vocab_size);
        let mut logits = Vec::new();
        let mut bytes = Vec::new();
        for token in &tokens {
            let step = model
                .model
                .forward_with_caches(&draws::as_input(&[*token]), &mut state);
            if lazy {
                logits.push(step);
            } else {
                bytes.push(draws::position_bytes(&step, 0));
            }
        }
        bytes.extend(logits.iter().map(|step| draws::position_bytes(step, 0)));
        bytes
    };
    for prompt_len in env_list(
        "MTP_VERIFY_SURVEY_NULL_PROMPTS",
        &[16, 600, 1000, 1023, 1500],
    ) {
        let reference = run(prompt_len, false, false);
        for (name, lazy, scoped) in [
            ("eager", false, false),
            ("eager", false, false),
            ("lazy", true, false),
            ("lazy", true, false),
            ("scoped", false, true),
        ] {
            let got = run(prompt_len, lazy, scoped);
            let differing: Vec<usize> = got
                .iter()
                .zip(&reference)
                .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count())
                .collect();
            println!("REPRO\tprompt={prompt_len}\t{name}\tdiffering bytes per step: {differing:?}");
        }
    }
}
