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

//! Cost split of one speculative verify forward on a real checkpoint
//! (issue #4336). Ignored; set `MLXCEL_QWEN4_PROFILE_MODEL` to a Qwen4-Exp
//! (`qwen4_exp` / `qwen4_moe`) directory.
//!
//! The layer loop of `DecoderLayer::forward_captured` is run stage by stage
//! with an `eval` after every stage, so each stage's time is its own. Inside
//! each stage the projections are timed again on the same input, once the
//! way the verify block runs them and once as one weight read over the block
//! (`mlxcel_core::gemv_rows`, where a dense projection qualifies), which
//! gives the share of the verify forward the per-row reads cost and what a
//! batched dense path would save. The staged sum carries one sync per stage,
//! so it is reported next to the one-`eval` verify forward and the classic
//! single-token step.
//!
//! `MLXCEL_QWEN4_PROFILE_WIDTHS` (default `4`) lists the verify widths and
//! `MLXCEL_QWEN4_PROFILE_REPS` (default `5`, after one warm-up) the repeats.

use std::collections::BTreeMap;
use std::time::Instant;

use mlxcel_core::layers::{UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Mixer, Qwen4ExpCache, Qwen4ExpModel, RopeContext, linear};

const PROMPT: &str = "Rewrite the following Python function so that it streams the file line by \
line instead of reading it all into memory, and add type hints:\n\ndef count_words(path):\n    \
data = open(path).read()\n    counts = {}\n    for word in data.split():\n        counts[word] \
= counts.get(word, 0) + 1\n    return counts\n";

/// Milliseconds per stage, summed over the profiled forwards, and the
/// deferred outputs of the per-part categories.
#[derive(Default)]
struct Splits {
    ms: BTreeMap<String, f64>,
    deferred: BTreeMap<String, Vec<UniquePtr<MlxArray>>>,
}

impl Splits {
    fn add(&mut self, name: &str, ms: f64) {
        *self.ms.entry(name.to_string()).or_default() += ms;
    }

    /// `f`'s outputs evaluated, the elapsed time recorded under `name`.
    fn time(
        &mut self,
        name: &str,
        f: impl FnOnce() -> Vec<UniquePtr<MlxArray>>,
    ) -> Vec<UniquePtr<MlxArray>> {
        let start = Instant::now();
        let outs = f();
        for out in &outs {
            mlxcel_core::eval(out);
        }
        self.add(name, start.elapsed().as_secs_f64() * 1e3);
        outs
    }

    fn time_one(
        &mut self,
        name: &str,
        f: impl FnOnce() -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.time(name, || vec![f()]).pop().expect("one output")
    }

    /// Queue `out` (unevaluated) under `name`; [`Self::flush`] evaluates a
    /// category's outputs of every layer in one graph, so the time is the
    /// kernels' and not one host sync per call.
    fn defer(&mut self, name: &str, out: UniquePtr<MlxArray>) {
        self.deferred.entry(name.to_string()).or_default().push(out);
    }

    fn flush(&mut self) {
        for (name, outs) in std::mem::take(&mut self.deferred) {
            let start = Instant::now();
            let mut total =
                mlxcel_core::sum_all(&mlxcel_core::astype(&outs[0], mlxcel_core::dtype::FLOAT32));
            for out in &outs[1..] {
                total = mlxcel_core::add(
                    &total,
                    &mlxcel_core::sum_all(&mlxcel_core::astype(out, mlxcel_core::dtype::FLOAT32)),
                );
            }
            mlxcel_core::eval(&total);
            self.add(
                &format!("{name} (batched over layers)"),
                start.elapsed().as_secs_f64() * 1e3,
            );
        }
    }
}

fn in_width(linear: &UnifiedLinear) -> i32 {
    match linear {
        UnifiedLinear::Regular(dense) => mlxcel_core::array_shape(&dense.weight)[1],
        UnifiedLinear::Quantized { weight, .. }
        | UnifiedLinear::HadamardQuantized { weight, .. } => {
            mlxcel_core::array_shape(&weight.scales)[1] * weight.group_size
        }
    }
}

/// `linear` over `x` as one weight read for the block when it is dense and
/// `gemv_rows` takes it (`linear::dense_rows_decode_equivalent`), else as
/// the verify block runs it.
fn batched_alternative(linear: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    match linear {
        UnifiedLinear::Regular(_) => linear::dense_rows_decode_equivalent(linear, x),
        _ => linear::verify_rows_projection(linear, x),
    }
}

/// Time `linears` over inputs of their own width, the verify way (`row`)
/// and as one read (`batched`), under `group`.
fn time_linears(
    splits: &mut Splits,
    group: &str,
    linears: &[&UnifiedLinear],
    rows: i32,
    dtype: i32,
    verify: impl Fn(&UnifiedLinear, &MlxArray) -> UniquePtr<MlxArray>,
) {
    for linear in linears {
        let x = mlxcel_core::ones(&[1, rows, in_width(linear)], dtype);
        mlxcel_core::eval(&x);
        let kind = if matches!(linear, UnifiedLinear::Regular(_)) {
            "dense"
        } else {
            "quantized"
        };
        splits.defer(&format!("proj {group} {kind} [verify]"), verify(linear, &x));
        splits.defer(
            &format!("proj {group} {kind} [one read]"),
            batched_alternative(linear, &x),
        );
    }
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

/// One staged verify forward of `block` over `caches` (already prefilled).
fn staged_verify(
    model: &Qwen4ExpModel,
    block: &[i32],
    caches: &mut [Qwen4ExpCache],
    s: &mut Splits,
) {
    let input_ids = ids(block);
    let rows = block.len() as i32;
    let embeddings = s.time_one("embed", || model.embed_tokens.forward(&input_ids));
    let dtype = mlxcel_core::array_dtype(&embeddings);
    let mut hidden = mlxcel_core::tile(&embeddings, &[1, 1, model.config.raw.hc_count as i32]);
    mlxcel_core::eval(&hidden);
    let offset = super::attention_offset_of(caches);
    let positions = Qwen4ExpModel::text_positions(1, rows, offset);
    let rope = RopeContext::new(&model.mrope, positions);
    let tokens = vec![block.iter().map(|&t| i64::from(t)).collect::<Vec<_>>()];

    for (layer, cache) in model.layers.iter().zip(caches.iter_mut()) {
        if let (
            Some(ple),
            Qwen4ExpCache::Linear {
                ple: Some(ple_cache),
                ..
            },
        ) = (&layer.ple, &mut *cache)
        {
            let update = s.time_one("ple", || {
                let mut capture = None;
                ple.forward_captured(&hidden, &tokens, ple_cache, Some(&mut capture), true)
            });
            hidden = mlxcel_core::add(&hidden, &update);
            mlxcel_core::eval(&hidden);
            time_linears(
                s,
                "ple",
                &ple.profile_linears(),
                rows,
                dtype,
                linear::verify_rows_projection,
            );
        }

        let split = s.time("hyper", || {
            let (mixed, inject) = layer.attn_hyper_connection.split(&hidden, true);
            vec![mixed, inject]
        });
        let (mixed, inject) = (&split[0], &split[1]);
        let branch = match (&layer.mixer, &mut *cache) {
            (Mixer::Linear(delta_net), Qwen4ExpCache::Linear { delta, .. }) => {
                let out = s.time_one("gdn mixer (all)", || {
                    let mut capture = None;
                    delta_net.forward_captured(mixed, Some(delta), Some(&mut capture), true)
                });
                let (inputs, out_proj) = delta_net.profile_linears();
                time_linears(s, "gdn", &inputs, rows, dtype, |l, x| match l {
                    UnifiedLinear::Regular(_) => linear::verify_rows_projection(l, x),
                    _ => linear::decode_equivalent_projection(l, x),
                });
                time_linears(
                    s,
                    "gdn",
                    &[out_proj],
                    rows,
                    dtype,
                    linear::verify_rows_projection,
                );
                out
            }
            (Mixer::Attention(attention), Qwen4ExpCache::Attention { kv, index }) => {
                let out = s.time_one("qsa mixer (all, per position)", || {
                    attention.forward_per_position(mixed, &rope, kv, index)
                });
                // Each position runs every projection as a one-row call.
                time_linears(
                    s,
                    "qsa",
                    &attention.profile_linears(),
                    rows,
                    dtype,
                    |l, x| {
                        let per_row: Vec<_> = (0..rows)
                            .map(|r| {
                                l.forward(&mlxcel_core::slice(
                                    x,
                                    &[0, r, 0],
                                    &[1, r + 1, in_width(l)],
                                ))
                            })
                            .collect();
                        let parts: Vec<&MlxArray> =
                            per_row.iter().map(|p| p.as_ref().unwrap()).collect();
                        mlxcel_core::concatenate_many(&parts, 1)
                    },
                );
                out
            }
            _ => unreachable!("layer caches are built from the same layer list"),
        };
        hidden = s.time_one("hyper", || {
            layer.attn_hyper_connection.inject(&branch, &hidden, inject)
        });
        time_linears(
            s,
            "hyper",
            &layer.attn_hyper_connection.profile_linears(),
            rows,
            dtype,
            linear::decode_equivalent_projection,
        );

        let split = s.time("hyper", || {
            let (mixed, inject) = layer.mlp_hyper_connection.split(&hidden, true);
            vec![mixed, inject]
        });
        let (mixed, inject) = (&split[0], &split[1]);
        let branch = s.time_one("moe (all)", || layer.mlp.forward(mixed, true));
        time_moe_parts(s, &layer.mlp, mixed);
        hidden = s.time_one("hyper", || {
            layer.mlp_hyper_connection.inject(&branch, &hidden, inject)
        });
        time_linears(
            s,
            "hyper",
            &layer.mlp_hyper_connection.profile_linears(),
            rows,
            dtype,
            linear::decode_equivalent_projection,
        );
    }

    let collapsed = s.time_one("final collapse", || model.collapse_streams(&hidden, true));
    s.defer("lm head [verify]", {
        model.logits_decode_equivalent(&collapsed)
    });
    s.defer("lm head [one read]", {
        match (&model.lm_head, &model.embed_tokens) {
            (Some(head), _) => batched_alternative(head, &collapsed),
            (None, UnifiedEmbedding::Regular(table)) => {
                mlxcel_core::gemv_rows::product(&collapsed, &table.weight)
                    .unwrap_or_else(|| model.logits_decode_equivalent(&collapsed))
            }
            (None, _) => model.logits_decode_equivalent(&collapsed),
        }
    });
    s.flush();
}

/// The MoE block's parts on its real input: the router, the routed experts
/// (row-by-row gather), the shared expert per row and as one read, and the
/// shared-expert gate.
fn time_moe_parts(s: &mut Splits, mlp: &super::moe::Qwen4ExpMoeBlock, x: &MlxArray) {
    let parts = mlp.profile_parts();
    let shape = mlxcel_core::array_shape(x);
    let hidden = shape[shape.len() - 1];
    let tokens: i32 = shape[..shape.len() - 1].iter().product();
    let x_flat = mlxcel_core::reshape(x, &[tokens, hidden]);
    mlxcel_core::eval(&x_flat);
    // The routing itself is the classic router's (its bytes do not matter
    // for timing the gathers).
    let logits = parts.router.forward(&x_flat);
    let gates = mlxcel_core::softmax_precise(&logits, -1);
    let n_experts = *mlxcel_core::array_shape(&logits).last().unwrap();
    let kth = n_experts - parts.num_experts_per_tok;
    let order = mlxcel_core::argpartition(&gates, kth, -1);
    let topk = mlxcel_core::slice(&order, &[0, kth], &[tokens, n_experts]);
    mlxcel_core::eval(&topk);
    s.defer(
        "moe router [verify]",
        linear::decode_equivalent_projection(parts.router, &x_flat),
    );
    s.defer(
        "moe router [one read]",
        batched_alternative(parts.router, &x_flat),
    );
    if !parts.streamed {
        s.defer(
            "moe routed experts",
            parts.experts.forward_with_sort(&x_flat, &topk, false),
        );
    }
    let rows: Vec<_> = (0..tokens)
        .map(|r| {
            parts
                .shared_expert
                .forward(&mlxcel_core::slice(&x_flat, &[r, 0], &[r + 1, hidden]))
        })
        .collect();
    let refs: Vec<&MlxArray> = rows.iter().map(|r| r.as_ref().unwrap()).collect();
    s.defer(
        "moe shared expert [per row]",
        mlxcel_core::concatenate_many(&refs, 0),
    );
    s.defer(
        "moe shared expert [one read]",
        parts
            .shared_expert
            .forward_with(&x_flat, batched_alternative),
    );
    s.defer(
        "moe shared gate [verify]",
        linear::decode_equivalent_projection(parts.shared_expert_gate, x),
    );
    s.defer(
        "moe shared gate [one read]",
        batched_alternative(parts.shared_expert_gate, x),
    );
}

/// The positive integers of the comma-separated `name`, or `default` when it
/// is unset or names none (so `0` or a typo cannot leave an empty list or a
/// zero repeat count behind).
fn env_list(name: &str, default: &[usize]) -> Vec<usize> {
    std::env::var(name)
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|p| p.trim().parse().ok())
                .filter(|&n: &usize| n > 0)
                .collect::<Vec<_>>()
        })
        .filter(|values| !values.is_empty())
        .unwrap_or_else(|| default.to_vec())
}

#[test]
#[ignore = "needs MLXCEL_QWEN4_PROFILE_MODEL=<Qwen4-Exp checkpoint directory>"]
fn verify_forward_cost_split() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("MLXCEL_QWEN4_PROFILE_MODEL").expect("set MLXCEL_QWEN4_PROFILE_MODEL"),
    );
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (loaded, tokenizer) = crate::loading::load_model(&dir).expect("load the checkpoint");
    let crate::LoadedModel::Qwen4ExpVLM(vlm) = loaded else {
        panic!("not a Qwen4-Exp checkpoint");
    };
    let model = &vlm.text_model;
    let prompt: Vec<i32> = tokenizer
        .encode(PROMPT, true)
        .expect("encode")
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let widths: Vec<usize> = env_list("MLXCEL_QWEN4_PROFILE_WIDTHS", &[4])
        .into_iter()
        .filter(|&width| width <= prompt.len())
        .collect();
    let reps = env_list("MLXCEL_QWEN4_PROFILE_REPS", &[5])[0];
    let block_of = |width: usize| -> Vec<i32> { prompt[prompt.len() - width..].to_vec() };
    let prefilled = || {
        let mut caches = model.make_internal_caches();
        let out = model.forward_hidden(&ids(&prompt), None, &mut caches, None);
        mlxcel_core::eval(&out);
        caches
    };

    // Classic single-token step: forward + logits, one eval.
    let mut caches = prefilled();
    let mut classic = Vec::new();
    for (i, token) in prompt.iter().cycle().take(reps + 8).enumerate() {
        let start = Instant::now();
        let logits = model.logits(&model.forward_hidden(&ids(&[*token]), None, &mut caches, None));
        mlxcel_core::eval(&logits);
        if i >= 4 {
            classic.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    let classic_ms = classic.iter().sum::<f64>() / classic.len() as f64;
    eprintln!(
        "[profile] prompt_len={} classic step {classic_ms:.2} ms",
        prompt.len()
    );

    for &width in &widths {
        let block = block_of(width);
        let mut whole = Vec::new();
        for rep in 0..=reps {
            let mut caches = prefilled();
            let start = Instant::now();
            let out = model.forward_speculative(&ids(&block), &mut caches, None);
            mlxcel_core::eval(&out.logits);
            if rep > 0 {
                whole.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        let whole_ms = whole.iter().sum::<f64>() / whole.len() as f64;

        let mut splits = Splits::default();
        for rep in 0..=reps {
            let mut caches = prefilled();
            let mut s = Splits::default();
            staged_verify(model, &block, &mut caches, &mut s);
            if rep > 0 {
                for (k, v) in s.ms {
                    splits.add(&k, v);
                }
            }
        }
        eprintln!(
            "[profile] width {width}: verify forward (one eval) {whole_ms:.2} ms = {:.2} classic steps",
            whole_ms / classic_ms
        );
        let staged: f64 = splits
            .ms
            .iter()
            .filter(|(name, _)| !name.contains("batched over layers"))
            .map(|(_, ms)| ms)
            .sum();
        eprintln!(
            "[profile] width {width}: staged sum (one sync per stage and layer) {:.2} ms",
            staged / reps as f64
        );
        for (name, total) in &splits.ms {
            eprintln!(
                "[profile] width {width}: {name:<45} {:8.2} ms",
                total / reps as f64
            );
        }
    }
}
