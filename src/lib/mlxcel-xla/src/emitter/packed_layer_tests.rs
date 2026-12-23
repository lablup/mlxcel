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

//! Packed projections on a per-layer attention table and the packed per-layer
//! token embedding table (issue #4250): the packed graphs against the graphs
//! whose weights the loader dequantizes, run on host values.

use std::collections::HashMap;

use super::hlo_eval_tests::{Eval, Tensor};
use super::{
    Config, Precision, ProjectionLayout, QuantConfig, QuantScaleDtype,
    emit_decode_ragged_with_native, emit_decode_with_native, emit_prefill_with,
};
use crate::weights::{
    QuantPart, WeightSpec, dequantize_affine, transpose_projection, weight_specs,
};

const GEMMA4: &str = include_str!("../../assets/gemma4/config.json");
const E2B_TINY: &str = include_str!("../../assets/gemma4-e2b-tiny/config.json");
const BITS: usize = 4;
const GROUP: usize = 8;
const CAPACITY: usize = 8;

/// A fixture quantized in 4-bit groups of eight, nothing packed yet.
fn quantized(json: &str) -> Config {
    let mut c = Config::from_json_str(json)
        .expect("fixture parses")
        .with_context_capacity(CAPACITY)
        .expect("fixture capacity");
    c.quantization = Some(QuantConfig::affine(BITS, GROUP));
    c
}

/// The tiny E2B fixture with a per-layer width the group size divides, so its
/// per-layer projections can pack too.
fn e2b_with_wide_ple() -> Config {
    let mut v: serde_json::Value = serde_json::from_str(E2B_TINY).expect("fixture is JSON");
    v["text_config"]["hidden_size_per_layer_input"] = serde_json::json!(GROUP);
    quantized(&v.to_string())
}

/// The `@main` arguments of a module as `(shape, element type, location)`.
pub(super) fn signature(mlir: &str) -> Vec<(Vec<usize>, String, String)> {
    let line = mlir
        .lines()
        .find(|l| l.contains("func.func public @main("))
        .expect("an entry function")
        // The native single decode takes its token and positions as bare `i32`.
        .replace(": i32 loc", ": tensor<i32> loc");
    line.split("%arg")
        .skip(1)
        .map(|arg| {
            let ty = arg.split_once("tensor<").expect("a tensor argument").1;
            let (ty, rest) = ty.split_once('>').expect("a closed type");
            let mut dims: Vec<&str> = ty.split('x').collect();
            let elt = dims.pop().expect("an element type").to_string();
            let shape = dims.iter().map(|d| d.parse().expect("a dim")).collect();
            let loc = rest.split('"').nth(1).expect("a location").to_string();
            (shape, elt, loc)
        })
        .collect()
}

/// The value names the entry function returns.
fn results(mlir: &str) -> Vec<String> {
    let line = mlir
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("return "))
        .expect("a return");
    line.trim_start()["return ".len()..]
        .split(" : ")
        .next()
        .expect("returned values")
        .split(", ")
        .map(str::to_string)
        .collect()
}

/// A deterministic word stream per tensor name.
pub(super) fn words(name: &str, n: usize) -> Vec<u32> {
    let mut state = name.bytes().fold(0x811C_9DC5_u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    });
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .collect()
}

/// f16 bits of a positive scale in `[2^-5, 2^-4)` or a bias in `(-0.5, 0.5)`,
/// both exact in f16, bf16 and f32.
pub(super) fn metadata(name: &str, n: usize) -> Vec<u16> {
    let exponent = if name.ends_with(".scales") { 10 } else { 12 };
    let signed = name.ends_with(".biases");
    words(name, n)
        .iter()
        .map(|w| {
            let sign = if signed { (w >> 16) & 0x8000 } else { 0 };
            (sign | (exponent << 10) | (w & 0x3F8)) as u16
        })
        .collect()
}

pub(super) fn f16_values(bits: &[u16]) -> Vec<f32> {
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    crate::weights::f16_to_f32(&bytes)
}

/// The packed projection `{stem}.weight` of logical shape `[out, in]`,
/// dequantized by the host decoder the loader uses.
fn host_dequant(stem: &str, out: usize, in_: usize) -> Vec<f32> {
    host_dequant_at(stem, out, in_, BITS, GROUP)
}

/// [`host_dequant`] of a projection stored at another width and group.
pub(super) fn host_dequant_at(
    stem: &str,
    out: usize,
    in_: usize,
    bits: usize,
    group: usize,
) -> Vec<f32> {
    let bytes = |half: Vec<u16>| -> Vec<u8> { half.iter().flat_map(|b| b.to_le_bytes()).collect() };
    let in_packed = in_ * bits / 32;
    let packed: Vec<u8> = words(&format!("{stem}.weight"), out * in_packed)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let groups = out * in_ / group;
    dequantize_affine(
        &packed,
        &bytes(metadata(&format!("{stem}.scales"), groups)),
        &bytes(metadata(&format!("{stem}.biases"), groups)),
        out,
        in_packed,
        bits,
        group,
        false,
    )
    .expect("host dequant")
}

/// The host value of every argument of `mlir` for the config `c`. A weight in
/// `quantized` holds the same affine triple whether `c` declares it packed or
/// takes it dequantized (and transposed, in the `InOut` layout).
fn arguments(c: &Config, mlir: &str, quantized: &[String]) -> Vec<Tensor> {
    let specs = weight_specs(c);
    let args = signature(mlir);
    args.iter()
        .enumerate()
        .map(|(i, (shape, elt, loc))| {
            let n: usize = shape.iter().product();
            let Some(spec) = specs.get(i) else {
                let data = match loc.as_str() {
                    "tokens" | "token" => (0..n).map(|t| ((t * 5 + 3) % c.vocab) as f32).collect(),
                    "positions" => (0..n).map(|p| p as f32).collect(),
                    "real_len" => vec![5.0],
                    // The kcache / vcache a first decode step starts from, at
                    // position 0 of an empty cache.
                    "pos" | "cache_len" | "kcache" | "vcache" => vec![0.0; n],
                    other => panic!("no value for argument {other}"),
                };
                return Tensor::new(shape.clone(), data);
            };
            let name = spec.tensor_name();
            match spec.quant_raw_part() {
                Some((_, QuantPart::Packed)) => {
                    assert_eq!(elt, "ui32", "{loc}");
                    Tensor::from_u32(shape.clone(), &words(name, n))
                }
                Some(_) => {
                    assert_eq!(elt, c.quant_scale_dtype.elt(), "{loc}");
                    Tensor::new(shape.clone(), f16_values(&metadata(name, n)))
                }
                None => {
                    assert_eq!(elt, "f32", "{loc}");
                    let stem = name.strip_suffix(".weight").unwrap_or(name);
                    if !quantized.iter().any(|q| q == name) {
                        // A norm, scalar or embedding: values in [0.5, 1).
                        let data = words(name, n)
                            .iter()
                            .map(|w| f32::from_bits(0x3F00_0000 | (w & 0x7F_FFFF)))
                            .collect();
                        return Tensor::new(shape.clone(), data);
                    }
                    let data = if spec.uploads_transposed(c.projection_layout) {
                        let (in_, out) = (shape[0], shape[1]);
                        transpose_projection(&host_dequant(stem, out, in_), out, in_)
                    } else {
                        host_dequant(stem, shape[0], shape[1])
                    };
                    Tensor::new(shape.clone(), data)
                }
            }
        })
        .collect()
}

/// Every value the token prefill (both projection layouts), the single-sequence
/// decode and the two-row ragged decode return under `on` in each metadata
/// dtype, against the graphs `off` emits over the
/// same checkpoint.
fn assert_same_outputs(on: &Config, off: &Config) {
    for dtype in [
        QuantScaleDtype::F16,
        QuantScaleDtype::Bf16,
        QuantScaleDtype::F32,
    ] {
        let mut on = on.clone();
        on.quant_scale_dtype = dtype;
        assert_same_outputs_in_one_dtype(&on, off);
    }
}

fn assert_same_outputs_in_one_dtype(on: &Config, off: &Config) {
    let quantized: Vec<String> = weight_specs(on)
        .iter()
        .filter_map(|spec| match spec.quant_raw_part() {
            Some((name, QuantPart::Packed)) => Some(name.to_string()),
            _ => None,
        })
        .collect();
    assert!(!quantized.is_empty(), "nothing is packed");
    let run = |c: &Config, mlir: &str| -> Vec<Tensor> {
        assert_eq!(
            signature(mlir)
                .iter()
                .filter(|a| a.2.starts_with("params"))
                .count(),
            weight_specs(c).len(),
            "the graph and the loader declare the same weights"
        );
        let mut eval = Eval::new(mlir, arguments(c, mlir, &quantized));
        // The single decode keeps its cache in globals: start from an empty one.
        for global in ["kcache", "vcache"] {
            if let Some((_, ty)) = mlir.split_once(&format!("util.global.load @{global} : tensor<"))
            {
                let dims = ty.split_once("xf32>").expect("an f32 cache").0;
                let shape: Vec<usize> = dims.split('x').map(|d| d.parse().unwrap()).collect();
                let n = shape.iter().product();
                eval.bind_global(global, Tensor::new(shape, vec![0.0; n]));
            }
        }
        results(mlir).iter().map(|name| eval.get(name)).collect()
    };
    for layout in [ProjectionLayout::OutIn, ProjectionLayout::InOut] {
        let (mut on, mut off) = (on.clone(), off.clone());
        on.projection_layout = layout;
        off.projection_layout = layout;
        let packed = run(&on, &emit_prefill_with(&on, false, Precision::F32));
        let dense = run(&off, &emit_prefill_with(&off, false, Precision::F32));
        assert_eq!(packed[0].data.len(), on.vocab, "logits come first");
        assert!(packed[0].data.iter().all(|v| v.is_finite()));
        assert!(packed[0].data.iter().any(|v| *v != packed[0].data[0]));
        assert_eq!(packed, dense, "prefill in {layout:?}");
        // The single-sequence engine decodes in `InOut` only.
        if layout == ProjectionLayout::InOut {
            let decode = |c: &Config| emit_decode_with_native(c, false, Precision::F32, None);
            let packed = run(&on, &decode(&on));
            assert!(packed[0].data.iter().all(|v| v.is_finite()));
            assert_eq!(packed, run(&off, &decode(&off)), "single decode");
        }
    }
    let ragged = |c: &Config| {
        emit_decode_ragged_with_native(c, 2, false, Precision::F32, None).expect("ragged emits")
    };
    let packed = run(on, &ragged(on));
    assert!(packed[0].data.iter().all(|v| v.is_finite()));
    assert_eq!(packed, run(off, &ragged(off)), "ragged decode");
}

/// A K=V layer declares no value operand in a packed graph, and the packed
/// graphs compute what the dequantized ones do.
#[test]
fn packed_k_eq_v_layers_match_the_dequantized_graphs() {
    let off = quantized(GEMMA4);
    let mut on = off.clone();
    on.packed_args = true;
    assert!(on.supports_packed_quant());
    let mut single = on.clone();
    single.projection_layout = ProjectionLayout::InOut;
    for mlir in [
        emit_prefill_with(&on, false, Precision::F32),
        emit_decode_with_native(&single, false, Precision::F32, None),
    ] {
        for li in 0..on.n_layers {
            let has = |key: &str| mlir.contains(&format!("params['layers'][{li}]['{key}']"));
            assert!(has("wk") && has("wq") && has("wo"), "layer {li}");
            assert_eq!(has("wv"), !on.layer_attn(li).k_eq_v, "layer {li}");
        }
        assert!(mlir.contains("tensor<8x1xui32> loc(\"params['layers'][1]['wk']\")"));
        assert!(mlir.contains("tensor<8x1xf16> loc(\"params['layers'][1]['wk'].scales\")"));
    }
    assert_same_outputs(&on, &off);
}

/// The projections of a KV-shared, per-layer-input config pack with the table.
#[test]
fn packed_kv_shared_and_per_layer_projections_match_the_dequantized_graphs() {
    let off = e2b_with_wide_ple();
    let mut on = off.clone();
    on.packed_args = true;
    on.packed_ple = true;
    assert_same_outputs(&on, &off);
}

/// The table alone stays packed: three specs in the f32 table's place, the f32
/// table's rows for the same token ids, and no other change.
#[test]
fn the_packed_ple_table_matches_the_f32_lookup() {
    let off = quantized(E2B_TINY);
    let mut on = off.clone();
    on.packed_ple = true;
    let raw = |part, suffix: &str| WeightSpec::QuantRaw {
        name: format!("model.embed_tokens_per_layer.{suffix}"),
        part,
    };
    let mut specs = weight_specs(&on);
    let at = weight_specs(&off)
        .iter()
        .position(|s| s.tensor_name() == "model.embed_tokens_per_layer.weight")
        .expect("the f32 table spec");
    let table: Vec<WeightSpec> = specs.splice(at..at + 3, []).collect();
    assert_eq!(
        table,
        [
            raw(QuantPart::Packed, "weight"),
            raw(QuantPart::Scales, "scales"),
            raw(QuantPart::Biases, "biases"),
        ]
    );
    let mut rest = weight_specs(&off);
    rest.remove(at);
    assert_eq!(specs, rest);

    // The gather alone, for a batch of token ids with repeats.
    let (vocab, width) = (12, 24);
    let ids = [3.0, 11.0, 0.0, 3.0, 7.0];
    let mut b = super::builder::Builder::new();
    let arg = |i, shape: Vec<usize>, elt| {
        super::builder::Builder::arg(i, super::builder::Ty::new(shape, elt))
    };
    let table = super::moe_packed::PackedProj {
        parts: super::moe_packed::PackedParts {
            packed: arg(0, vec![vocab, 3], "ui32"),
            scales: arg(1, vec![vocab, 3], "f16"),
            format: super::moe_packed::PackedFormat::Affine {
                biases: arg(2, vec![vocab, 3], "f16"),
            },
        },
        experts: None,
        out: vocab,
        in_: width,
        bits: BITS,
        group_size: GROUP,
    };
    let rows = table.gather_matrix_rows(&mut b, &arg(3, vec![5, 1], "i32"));
    let stem = "model.embed_tokens_per_layer";
    let meta = |part: &str| {
        let values = f16_values(&metadata(&format!("{stem}.{part}"), vocab * 3));
        Tensor::new(vec![vocab, 3], values)
    };
    let args = vec![
        Tensor::from_u32(vec![vocab, 3], &words(&format!("{stem}.weight"), vocab * 3)),
        meta("scales"),
        meta("biases"),
        Tensor::new(vec![5, 1], ids.to_vec()),
    ];
    let dense = host_dequant(stem, vocab, width);
    let lookup: Vec<f32> = ids
        .iter()
        .flat_map(|&id| dense[id as usize * width..][..width].to_vec())
        .collect();
    assert_eq!(
        Eval::new(b.body(), args).get(&rows.name),
        Tensor::new(vec![5, width], lookup)
    );
    // Only the gathered rows are dequantized, never the table.
    assert!(!b.body().contains("tensor<12x24xf32>"), "{}", b.body());

    assert_same_outputs(&on, &off);
}

/// Without quantization or a per-layer input the flag changes nothing.
#[test]
fn the_packed_ple_flag_needs_a_quantized_table() {
    let mut unquantized = quantized(E2B_TINY);
    unquantized.quantization = None;
    for base in [unquantized, quantized(GEMMA4)] {
        let mut on = base.clone();
        on.packed_ple = true;
        assert!(on.packed_ple_table().is_none());
        assert_eq!(weight_specs(&on), weight_specs(&base));
        assert_eq!(
            emit_prefill_with(&on, true, Precision::F32),
            emit_prefill_with(&base, true, Precision::F32)
        );
    }
}

/// The native GEMV runs on a per-layer table: a K=V layer dispatches its query
/// and key and no value, and the one-row per-layer input head of a single
/// decode step takes the one-row kernel.
#[test]
fn native_decode_covers_k_eq_v_layers_and_the_per_layer_input_head() {
    let native = Some(("rocm", "// source"));
    let wide = |json: &str, ple: usize| {
        let mut v: serde_json::Value = serde_json::from_str(json).expect("fixture is JSON");
        let text = &mut v["text_config"];
        for (key, value) in [
            ("hidden_size", 128),
            ("head_dim", 64),
            ("global_head_dim", 128),
            ("intermediate_size", 128),
            ("hidden_size_per_layer_input", ple),
        ] {
            text[key] = serde_json::json!(value);
        }
        let mut c = quantized(&v.to_string());
        c.quantization = Some(QuantConfig::affine(4, 64));
        assert!(c.native_qmv_supported() && c.supports_packed_quant());
        c.packed_args = true;
        c.packed_ple = ple > 0;
        c
    };
    for c in [wide(GEMMA4, 0), wide(E2B_TINY, 64)] {
        let mut single = c.clone();
        single.projection_layout = ProjectionLayout::InOut;
        let single = emit_decode_with_native(&single, true, Precision::F16, native);
        let ragged = emit_decode_ragged_with_native(&c, 2, false, Precision::F16, native)
            .expect("ragged emits");
        for mlir in [single, ragged] {
            // Each packed projection is an operand of exactly one dispatch, and
            // the per-layer table, which is gathered, of none.
            let mut operands: HashMap<&str, usize> = HashMap::new();
            for line in mlir.lines().filter(|l| l.contains("flow.dispatch @")) {
                for name in line.split([',', ' ', '(', ')']) {
                    *operands.entry(name).or_default() += 1;
                }
            }
            for (i, (_, elt, loc)) in signature(&mlir).iter().enumerate() {
                let raw = elt == "i32" || loc.ends_with(".scales") || loc.ends_with(".biases");
                let projection = raw && loc.starts_with("params") && !loc.contains("ple_embed");
                let uses = operands.get(format!("%arg{i}").as_str()).copied();
                assert_eq!(uses.unwrap_or(0), usize::from(projection), "{loc}");
            }
        }
    }
}
