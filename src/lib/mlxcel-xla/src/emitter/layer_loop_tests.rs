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

//! Visits are a graph property, not just a config count. Run the emitted
//! f32 modules with the host evaluator, including their actual cache updates.

use super::{Config, LayerLoop, MAX_CONFIG_LAYERS};
use crate::emitter::Precision;
use crate::emitter::builder::Ty;
use crate::emitter::config::{DeepStackConfig, MixerKind, RopeScaling};
use crate::emitter::hlo_eval_tests::{Eval, Tensor};
use crate::emitter::model::{
    emit_decode_batched_with, emit_decode_buffer_abi, emit_decode_ragged_with, emit_prefill_with,
    graph_weight_shapes,
};
use crate::emitter::packed_layer_tests::{signature, words};
use crate::emitter::ple::PerLayerInput;
use crate::weights::weight_specs;

const CORE: LayerLoop = LayerLoop {
    start: 1,
    end: 3,
    passes: 3,
    norm_between_passes: false,
};
const ORDER: [usize; 8] = [0, 1, 2, 1, 2, 1, 2, 3];

fn tiny() -> Config {
    Config {
        context_capacity: 4,
        hidden: 8,
        inter: 10,
        n_layers: 4,
        layer_mixers: vec![MixerKind::Attention; 4],
        n_q: 2,
        n_kv: 1,
        head_dim: 4,
        vocab: 9,
        rope: RopeScaling::Plain,
        ..Config::llama_3_2_1b()
    }
}

fn hybrid() -> Config {
    // Conv, attention, conv. The third layer still needs its own state
    // *after* both passes of the first two.
    let mut c = Config::from_json_str(include_str!("../../assets/lfm2-tiny/config.json"))
        .unwrap()
        .with_context_capacity(4)
        .unwrap();
    c.layer_loop = Some(LayerLoop {
        start: 0,
        end: 2,
        passes: 2,
        norm_between_passes: false,
    });
    c.validate_dimensions().unwrap();
    c
}

#[test]
fn partial_loop_numbers_visits_not_weights() {
    let c = Config {
        layer_loop: Some(LayerLoop {
            norm_between_passes: true,
            ..CORE
        }),
        ..tiny()
    };
    c.validate_dimensions().unwrap();
    let visits: Vec<_> = c.layer_visits().collect();
    assert_eq!(visits.len(), ORDER.len());
    for (i, v) in visits.iter().enumerate() {
        assert_eq!(v.layer, ORDER[i]);
        assert_eq!(v.kv_slab, Some(i));
        assert_eq!(v.state_row, None);
        assert_eq!(v.norm_after, i == 2 || i == 4);
    }
    assert_eq!(c.attn_layer_count(), 8);
    assert_eq!(c.attn_layer_index(7), Some(7));
    assert_eq!(c.attn_layer_index(8), None);
    assert_eq!(c.kv_layer_rows().unwrap(), (0..8).collect::<Vec<_>>());
    assert!(c.state_tensors().is_empty());

    let c = hybrid();
    assert_eq!(c.attn_layer_count(), 2);
    assert_eq!(c.state_tensors()[0].dims, [3, 2, 16]);
    assert_eq!(c.attn_layer_index(3), Some(1));
    assert_eq!(c.attn_layer_index(4), None);
    assert_eq!(c.state_layer_index(2), Some(1));
    assert_eq!(c.state_layer_index(3), None);
    assert_eq!(c.state_layer_index(4), Some(2));
    assert_eq!(c.state_layer_index(5), None);
}

#[test]
fn shifted_mixer_indices_do_not_change_checkpoint_shapes_or_expert_bytes() {
    let mut c =
        Config::from_json_str(include_str!("../../assets/lfm2-moe-tiny/config.json")).unwrap();
    let before = graph_weight_shapes(&c).unwrap();
    let bytes = c.dequantized_expert_bank_bytes();
    assert!(bytes > 0);
    c.layer_loop = Some(LayerLoop { end: 2, ..CORE });
    c.validate_dimensions().unwrap();
    // Visit 2 uses attention, but physical layer 2 still declares a conv,
    // not another set of attention projections.
    assert_eq!(c.attn_layer_index(2), Some(1));
    assert_eq!(c.layer_mixer(2), MixerKind::ShortConv);
    assert_eq!(graph_weight_shapes(&c).unwrap(), before);
    assert_eq!(c.dequantized_expert_bank_bytes(), bytes);
}

#[test]
fn a_dual_mixer_takes_both_resources_on_every_pass() {
    let mut c = Config::from_json_str(include_str!("../../assets/falcon_h1/config.json")).unwrap();
    let weights = weight_specs(&c);
    c.layer_loop = Some(LayerLoop {
        start: 0,
        end: 2,
        ..CORE
    });
    c.validate_dimensions().unwrap();
    assert_eq!(weight_specs(&c), weights);
    assert_eq!(c.attn_layer_count(), 6);
    assert_eq!(c.state_tensors()[0].dims, [6, 4, 6, 4]);
    assert_eq!(c.state_tensors()[1].dims, [6, 3, 40]);
    for (i, visit) in c.layer_visits().enumerate() {
        assert_eq!(visit.layer, i % 2);
        assert_eq!((visit.kv_slab, visit.state_row), (Some(i), Some(i)));
    }
}

#[test]
fn ranges_and_total_visits_are_bounded_before_expansion() {
    let config = |start, end, passes| Config {
        layer_loop: Some(LayerLoop {
            start,
            end,
            passes,
            ..CORE
        }),
        ..tiny()
    };
    for (start, end, passes, reason) in [
        (1, 1, 1, "non-empty range"),
        (3, 2, 2, "non-empty range"),
        (0, 5, 1, "non-empty range"),
        (0, 4, 0, "pass count"),
        (0, 4, usize::MAX, "supported"),
        (1, 2, usize::MAX, "supported"),
        (1, 3, MAX_CONFIG_LAYERS / 2, "supported"),
    ] {
        let err = config(start, end, passes)
            .validate_dimensions()
            .unwrap_err();
        assert!(err.contains("layer loop") && err.contains(reason), "{err}");
    }
    let full = config(0, 4, MAX_CONFIG_LAYERS / 4);
    full.validate_dimensions().unwrap();
    assert_eq!(full.visit_count(), MAX_CONFIG_LAYERS);
    assert_eq!(full.attn_layer_count(), MAX_CONFIG_LAYERS);
    assert_eq!(full.layer_visits().last().unwrap().layer, 3);

    let inkling_range = Config {
        n_layers: 24,
        layer_loop: Some(LayerLoop {
            start: 6,
            end: 18,
            ..CORE
        }),
        ..tiny()
    };
    inkling_range.validate_dimensions().unwrap();
    assert_eq!(inkling_range.visit_count(), 48);
    assert_eq!(inkling_range.layer_visits().nth(42).unwrap().layer, 18);
}

#[test]
fn unsupported_cross_layer_dependencies_are_named() {
    let mut shared = tiny();
    let mut table = shared.attn_table();
    table[2].kv_source = Some(0);
    shared.layer_attn_table = Some(table);
    let deepstack = Config {
        deepstack: Some(DeepStackConfig {
            target_layer_indices: vec![0],
            max_visual_positions: 1,
        }),
        ..tiny()
    };
    let ple = Config {
        per_layer_input: Some(PerLayerInput { width: 2, vocab: 9 }),
        ..tiny()
    };
    let rwkv = Config::from_json_str(include_str!("../../assets/rwkv7/config.json")).unwrap();
    for (mut c, reason) in [
        (shared, "K/V shared"),
        (deepstack, "DeepStack"),
        (ple, "per-layer input"),
        (rwkv, "RWKV7"),
    ] {
        c.layer_loop = Some(LayerLoop { passes: 1, ..CORE });
        c.validate_dimensions().unwrap();
        c.layer_loop = Some(CORE);
        let err = c.validate_dimensions().unwrap_err();
        assert!(err.contains("layer loop") && err.contains(reason), "{err}");
    }
}

#[test]
fn metal_counts_visits_per_batch_row_but_not_per_weight() {
    // At 4096 tokens and 8 x 128 KV elements, a slab is 16 MiB.
    let mut c = Config {
        context_capacity: 4096,
        head_dim: 128,
        ..Config::llama_3_2_1b()
    };
    c.check_metal_buffers(9).unwrap();
    c.layer_loop = Some(LayerLoop {
        start: 0,
        end: 16,
        passes: 2,
        ..CORE
    });
    c.check_metal_buffers(8).unwrap();
    assert!(c.check_metal_buffers(9).unwrap_err().contains("KV cache"));
    let overflow = c.check_loop_buffers(usize::MAX).unwrap_err();
    assert!(overflow.contains("KV cache bytes") && overflow.contains("overflows"));
    let mut c = hybrid();
    // With one position per slot, the three conv tails are larger than
    // the two KV slabs. Only the state crosses the Metal buffer limit.
    c.context_capacity = 1;
    let rows = 1 << 24;
    assert!(
        c.check_metal_buffers(rows)
            .unwrap_err()
            .contains("short_conv")
    );
    let overflow = c.check_loop_buffers(usize::MAX / 128).unwrap_err();
    assert!(overflow.contains("short_conv") && overflow.contains("overflows"));
    assert!(!c.metal_decode_needs_default_fusion(1));
    c.layer_loop = None;
    c.check_metal_buffers(rows).unwrap();
    assert!(c.metal_decode_needs_default_fusion(1));
}

fn modules(c: &Config) -> [String; 4] {
    [
        emit_prefill_with(c, false, Precision::F32),
        emit_decode_buffer_abi(c, Precision::F32),
        emit_decode_batched_with(c, 2, false, Precision::F32).unwrap(),
        emit_decode_ragged_with(c, 2, false, Precision::F32).unwrap(),
    ]
}

#[test]
fn all_graphs_reuse_weights_and_one_pass_is_byte_identical() {
    let plain = tiny();
    let mut c = Config {
        layer_loop: Some(LayerLoop {
            passes: 1,
            norm_between_passes: true,
            ..CORE
        }),
        ..tiny()
    };
    let original = modules(&plain);
    assert_eq!(original, modules(&c));
    for norm_between_passes in [false, true] {
        c.layer_loop = Some(LayerLoop {
            norm_between_passes,
            ..CORE
        });
        assert_eq!(weight_specs(&c), weight_specs(&plain));
        assert_eq!(
            graph_weight_shapes(&c).unwrap(),
            graph_weight_shapes(&plain).unwrap()
        );
        for (graph, one) in modules(&c).iter().zip(&original) {
            let weights = |mlir: &str| {
                signature(mlir)
                    .into_iter()
                    .filter(|(_, _, loc)| loc.starts_with("params"))
                    .collect::<Vec<_>>()
            };
            assert_eq!(weights(graph), weights(one));
            assert_eq!(weights(graph).len(), weight_specs(&plain).len());
            let norms = if norm_between_passes { 3 } else { 1 };
            assert_eq!(
                graph.matches("stablehlo.rsqrt").count(),
                2 * ORDER.len() + norms
            );
        }
    }
}

/// Eval binds loads directly, bypassing the single-row decode's import entries.
/// Check their f32 ABI against the actual prefill tensors before binding them.
fn bind_globals(eval: &mut Eval, body: &str, imports: &str, globals: &[Tensor]) -> Vec<String> {
    if globals.is_empty() {
        return Vec::new();
    }
    assert_eq!(globals[0].shape, globals[1].shape);
    let kv = Ty::f32(globals[0].shape.clone()).render();
    assert!(imports.contains(&format!("func.func public @kv_import(%k: {kv}, %v: {kv})")));

    let bindings = [("kcache", "k"), ("vcache", "v"), ("short_conv", "s0")];
    let mut targets = Vec::new();
    for (i, value) in globals.iter().enumerate() {
        let (global, arg) = bindings[i];
        let ty = Ty::f32(value.shape.clone()).render();
        if global == "short_conv" {
            assert!(imports.contains(&format!("func.func public @state_import(%s0: {ty})")));
        }
        let target = format!("@{global} : {ty}");
        assert!(body.contains(&format!("util.global private mutable {target}")));
        assert!(body.contains(&format!("util.global.load {target}")));
        assert!(imports.contains(&format!("util.global.store %{arg}, {target}")));
        eval.bind_global(global, value.clone());
        targets.push(target);
    }
    targets
}

/// Bind deterministic weights by physical layer. For the independent reference,
/// `layers` ties each layer of a plain, longer stack to a checkpoint layer.
fn run(
    mlir: &str,
    layers: &[usize],
    globals: &[Tensor],
    input: impl Fn(&str, usize) -> Vec<f32>,
) -> Vec<Tensor> {
    let args = signature(mlir)
        .into_iter()
        .map(|(shape, _, mut loc)| {
            let n = shape.iter().product();
            if !layers.is_empty()
                && let Some(rest) = loc.strip_prefix("params['layers'][")
            {
                let (i, suffix) = rest.split_once(']').unwrap();
                let layer = layers[i.parse::<usize>().unwrap()];
                loc = format!("params['layers'][{layer}]{suffix}");
            }
            let data = if loc.starts_with("params") {
                words(&loc, n)
                    .into_iter()
                    .map(|word| (word >> 8) as f32 / 16_777_216.0 - 0.5)
                    .collect()
            } else {
                input(&loc, n)
            };
            Tensor::new(shape, data)
        })
        .collect();
    let (body, result) = mlir.split_once("\n    return ").unwrap();
    let mut eval = Eval::new(body, args);
    let targets = bind_globals(&mut eval, body, result, globals);
    // Keep the evaluator's recursion depth independent of the number of passes.
    let mut stores = std::collections::HashMap::new();
    for line in body.lines().map(str::trim) {
        if let Some(store) = line.strip_prefix("util.global.store ") {
            let (name, target) = store.split_once(", ").unwrap();
            assert!(
                stores.insert(target, name).is_none(),
                "duplicate store to {target}"
            );
        } else if line.starts_with('%')
            && let Some((name, _)) = line.split_once(" = ")
        {
            eval.get(name);
        }
    }
    // Eval follows SSA values, not the independently rendered function ABI.
    let (names, types) = result.lines().next().unwrap().split_once(" : ").unwrap();
    let mut outputs: Vec<_> = names.split(", ").map(|name| eval.get(name)).collect();
    let computed = outputs
        .iter()
        .map(|tensor| Ty::f32(tensor.shape.clone()).render())
        .collect::<Vec<_>>()
        .join(", ");
    assert_eq!(types, computed, "return types");
    let signature = body
        .lines()
        .find(|line| line.contains("func.func public @main("))
        .unwrap();
    let declared = signature
        .rsplit_once(" -> ")
        .unwrap()
        .1
        .strip_suffix(" {")
        .unwrap();
    if outputs.len() == 1 {
        assert_eq!(declared, computed, "@main result");
    } else {
        assert_eq!(declared, format!("({computed})"), "@main results");
    }
    // Compare in prefill order, regardless of the order of stores in @main.
    assert_eq!(stores.len(), targets.len());
    for (target, seed) in targets.iter().zip(globals) {
        let name = stores
            .get(target.as_str())
            .unwrap_or_else(|| panic!("missing store to {target}"));
        let stored = eval.get(name);
        assert_eq!(stored.shape, seed.shape, "{target}");
        outputs.push(stored);
    }
    outputs
}

fn prefill(c: &Config, tokens: &[f32], layers: &[usize]) -> Vec<Tensor> {
    let graph = emit_prefill_with(c, false, Precision::F32);
    run(&graph, layers, &[], |loc, n| match loc {
        "tokens" => {
            let mut padded = tokens.to_vec();
            padded.resize(n, 0.0);
            padded
        }
        "positions" => (0..n).map(|p| p as f32).collect(),
        "real_len" => vec![tokens.len() as f32],
        "short_conv" => vec![0.0; n],
        _ => panic!("unexpected prefill input {loc}"),
    })
}

#[test]
fn partial_loop_matches_explicit_layers_including_every_kv_and_state_row() {
    let dense = Config {
        layer_loop: Some(CORE),
        sliding_window: Some(2),
        sliding_pattern: 3,
        ..tiny()
    };
    let err = emit_decode_batched_with(&dense, 2, false, Precision::F32).unwrap_err();
    assert!(err.contains("windowed attention"), "{err}");
    for (c, order) in [(dense, &ORDER[..]), (hybrid(), &[0, 1, 0, 1, 2][..])] {
        let mut plain = c.clone();
        plain.layer_loop = None;
        plain.n_layers = order.len();
        plain.layer_mixers = order.iter().map(|&i| c.layer_mixer(i)).collect();
        if c.sliding_window.is_some() {
            // Copy the physical mask choice; the sliding pattern does not
            // repeat at the same frequency as the loop.
            plain.layer_attn_table = Some(order.iter().map(|&i| c.layer_attn(i)).collect());
        }
        plain.validate_dimensions().unwrap();
        let tokens = [3.0, 1.0, 4.0, 2.0];
        let got = prefill(&c, &tokens, &[]);
        let want = prefill(&plain, &tokens, order);
        assert_eq!(got, want);
        for tensor in &got[1..] {
            let stride = tensor.data.len() / tensor.shape[0];
            let rows: Vec<_> = tensor.data.chunks_exact(stride).collect();
            assert!(rows.iter().all(|row| row.iter().any(|&v| v != 0.0)));
            // In both fixtures, the first two uses of a repeated layer
            // receive different hidden states and must store different rows.
            let (first, second) = if c.short_conv.is_some() {
                (0, 1)
            } else {
                (1, 3)
            };
            assert_ne!(rows[first], rows[second]);
        }
    }
}

/// Import the live prefix (including nonzero padding), decode the final token
/// of each row, and compare logits, all live KV rows and all convolution tails
/// against a fresh full prefill. Even an unwritten cache row must be preserved.
fn check_decode(c: &Config, graph: &str, rows: &[&[f32]]) {
    let prefix: Vec<_> = rows
        .iter()
        .map(|tokens| prefill(c, &tokens[..tokens.len() - 1], &[]))
        .collect();
    let globals = if rows.len() == 1 {
        &prefix[0][1..]
    } else {
        &[]
    };
    let got = run(graph, &[], globals, |loc, n| {
        let stacked = |i: usize| {
            prefix
                .iter()
                .flat_map(|p| p[i].data.iter().copied())
                .collect()
        };
        match loc {
            "token" => rows.iter().map(|row| *row.last().unwrap()).collect(),
            "pos" | "cache_len" => rows
                .iter()
                .take(n)
                .map(|row| (row.len() - 1) as f32)
                .collect(),
            "kcache" => stacked(1),
            "vcache" => stacked(2),
            "short_conv" => stacked(3),
            _ => panic!("unexpected decode input {loc}"),
        }
    });
    for (r, tokens) in rows.iter().enumerate() {
        let want = prefill(c, tokens, &[]);
        assert_eq!(got.len(), want.len());
        for (i, (actual, expected)) in got.iter().zip(&want).enumerate() {
            let size = expected.data.len();
            assert_eq!(actual.data.len(), size * rows.len());
            let slot = &actual.data[r * size..][..size];
            for (j, (&g, &w)) in slot.iter().zip(&expected.data).enumerate() {
                let position = j / (c.cache_heads() * c.cache_dim()) % c.context_capacity;
                if (i == 1 || i == 2) && position >= tokens.len() {
                    assert_eq!(g, prefix[r][i].data[j], "wrote past the prompt");
                } else {
                    assert!(
                        (g - w).abs() <= 1e-5 * (1.0 + w.abs()),
                        "row {r}, output {i}, element {j}: {g} != {w}"
                    );
                }
            }
        }
    }
}

#[test]
fn prefill_then_decode_matches_full_prefill_for_single_and_batched_rows() {
    let first = [3.0, 1.0, 4.0, 2.0];
    let second = [5.0, 6.0, 7.0, 8.0];
    for c in [
        tiny(),
        Config {
            layer_loop: Some(CORE),
            ..tiny()
        },
        Config {
            layer_loop: Some(LayerLoop {
                norm_between_passes: true,
                ..CORE
            }),
            ..tiny()
        },
        hybrid(),
    ] {
        let single = emit_decode_buffer_abi(&c, Precision::F32);
        check_decode(&c, &single, &[&first]);
        let ragged = emit_decode_ragged_with(&c, 2, false, Precision::F32).unwrap();
        check_decode(&c, &ragged, &[&first, &second[..2]]);
        let uniform = emit_decode_batched_with(&c, 2, false, Precision::F32);
        if c.has_recurrent_state() {
            assert!(uniform.unwrap_err().contains("uniform batched decode"));
        } else {
            check_decode(&c, &uniform.unwrap(), &[&first, &second]);
        }
    }
}
