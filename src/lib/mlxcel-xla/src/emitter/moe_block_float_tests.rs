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

//! Synthetic packed block-float banks (#4280), without a family reader.

use mlxcel_model_spec::quant::{QuantMode, QuantSpec};

use super::builder::{Builder, Precision, Ty};
use super::hlo_eval_tests::{Eval, Tensor};
use super::moe_packed::{ExpertSlot, PackedFormat, PackedParts, PackedProj};
use super::packed_layer_tests::signature;
use super::{Config, QuantConfig, QuantScaleDtype, emit_decode, emit_decode_ragged, emit_prefill};
use crate::weights::{QuantPart, moe_projection_names, weight_specs};
use crate::weights_block_float::dequantize_block_float_stacked;

/// The graph must not confuse the selected expert index with the row number
/// inside an expert. Include repeated, out-of-order picks and a nonzero slice.
#[test]
fn block_float_gathers_and_slices_match_the_host_bit_for_bit() {
    let (experts, out, width) = (12, 3, 128);
    let picks = [11usize, 7, 1, 9, 0, 7, 3, 4];
    for (mode, global_scale) in [
        (QuantMode::Nvfp4, true),
        (QuantMode::Nvfp4, false),
        (QuantMode::Mxfp8, false),
    ] {
        let (group_size, bits) = QuantSpec::mode_defaults(mode);
        let spec = QuantSpec {
            mode,
            bits,
            group_size,
            global_scale,
        };
        let (words, groups) = (width * bits / 32, width / group_size);
        let rows = |cols| vec![experts, out * cols];
        // All E4M3 values, including signed zero, subnormals and NaNs.
        let bytes: Vec<u8> = (0..experts * out * words * 4)
            .map(|i| (i * 37) as u8)
            .collect();
        let packed: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let scales: Vec<u8> = (0..experts * out * groups)
            .map(|i| (i * 61) as u8)
            .collect();
        let globals: Vec<f32> = (0..experts).map(|e| 1.25 + e as f32 * 0.375).collect();
        let mut args = vec![
            Tensor::from_u32(rows(words), &packed),
            Tensor::new(rows(groups), scales.iter().map(|&v| f32::from(v)).collect()),
        ];
        let global = global_scale.then(|| {
            args.push(Tensor::new(vec![experts, 1], globals.clone()));
            Builder::arg(2, Ty::f32(vec![experts, 1]))
        });
        let bank = PackedProj {
            parts: PackedParts {
                packed: Builder::arg(0, Ty::new(rows(words), "ui32")),
                scales: Builder::arg(1, Ty::new(rows(groups), "ui8")),
                format: if mode == QuantMode::Nvfp4 {
                    PackedFormat::Nvfp4 {
                        global_scale: global,
                    }
                } else {
                    PackedFormat::Mxfp8
                },
            },
            experts: Some(experts),
            out,
            in_: width,
            bits,
            group_size,
        };
        let idx = Builder::arg(args.len(), Ty::new(vec![picks.len(), 1], "i32"));
        args.push(Tensor::new(
            idx.ty.shape.clone(),
            picks.iter().map(|&i| i as f32).collect(),
        ));
        let host = dequantize_block_float_stacked(
            &bytes,
            &scales,
            experts,
            out,
            words,
            spec,
            global_scale.then_some(globals.as_slice()),
        )
        .unwrap();
        for precision in [Precision::F32, Precision::F16] {
            let mut b = Builder::new().with_precision(precision);
            let gathered = bank.gather(&mut b, &idx);
            let sliced = bank.slice(&mut b, 2, 5);
            // Eval treats float converts as identities. Check the isolated
            // dequant graph too: even a temporary f16 round trip of the
            // global / 2688 factor loses bits. Only the dot may narrow.
            for line in b.body().lines() {
                assert!(
                    !line.contains("f16>"),
                    "{spec} {precision:?}: early narrowing: {line}"
                );
            }
            let mut eval = Eval::new(b.body(), args.clone());
            for (value, chosen) in [(gathered, &picks[..]), (sliced, &[2, 3, 4][..])] {
                assert_eq!(value.ty.elt, "f32");
                let got = eval.get(&value.name);
                assert_eq!(got.shape, [chosen.len(), out, width]);
                let want = chosen
                    .iter()
                    .flat_map(|&e| &host[e * out * width..][..out * width]);
                assert_eq!(got.data.len(), chosen.len() * out * width);
                for (i, (g, w)) in got.data.iter().zip(want).enumerate() {
                    assert!(
                        g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                        "{spec} {precision:?} {chosen:?} at {i}: {g} != {w}"
                    );
                }
            }
        }
    }
}

/// A mixed bank with two layers, changing format both between layers and
/// inside layer zero. Shared with the F16 IREE compile gate.
pub(super) fn mixed_block_float_config() -> Config {
    let mut c =
        Config::from_json_str(include_str!("../../assets/gpt-oss-mxfp4-tiny/config.json")).unwrap();
    let moe = c.moe.as_mut().unwrap();
    moe.n_experts = 16;
    moe.top_k = 8;
    c.quantization = Some(QuantConfig::affine(4, 64).with_packed_block_float_experts());
    c.quant_scale_dtype = QuantScaleDtype::U8;
    let mut specs = super::PackedExpertSpecs::new();
    for layer in 0..c.n_layers {
        for (slot, _) in moe_projection_names(&c, layer) {
            let nv = layer == 0 && slot != ExpertSlot::Down;
            let mode = if nv {
                QuantMode::Nvfp4
            } else {
                QuantMode::Mxfp8
            };
            let (group_size, bits) = QuantSpec::mode_defaults(mode);
            specs.insert(
                (layer, slot),
                QuantSpec {
                    mode,
                    bits,
                    group_size,
                    global_scale: nv,
                },
            );
        }
    }
    c.set_packed_experts(Some(specs));
    c
}

/// Check the actual ABI and the inputs to each dispatch, not the table
/// gathers used to decode individual codes.
#[test]
fn mixed_block_float_decode_gathers_only_top_eight_and_prefill_slices() {
    let c = mixed_block_float_config()
        .with_context_capacity(16)
        .unwrap();
    let specs = weight_specs(&c);
    for (graph, selected) in [
        (emit_decode(&c, false), Some(8)),
        (emit_decode_ragged(&c, 3, false).unwrap(), Some(24)),
        (emit_prefill(&c, false), None),
    ] {
        let args = signature(&graph);
        let mut count = 0;
        for (index, spec) in specs.iter().enumerate() {
            let Some((name, part)) = spec.quant_raw_part() else {
                continue;
            };
            let nv = name.contains("layers.0.") && !name.contains("down_proj");
            let (cols, dtype) = match part {
                QuantPart::Packed => (if nv { 512 } else { 1024 }, "ui32"),
                QuantPart::Scales => (if nv { 256 } else { 128 }, "ui8"),
                QuantPart::GlobalScale if nv => (1, "f32"),
                _ => panic!("unexpected part {name}"),
            };
            let (shape, elt, _) = &args[index];
            assert_eq!(shape, &[16, cols], "{name}");
            assert_eq!(elt, dtype, "{name}");
            if let Some(m) = selected {
                let gather = format!("\"stablehlo.gather\"(%arg{index},");
                let line = graph
                    .lines()
                    .find(|l| l.contains(&gather))
                    .unwrap_or_else(|| panic!("no gather for {name}"));
                assert!(
                    line.ends_with(&format!("-> tensor<{m}x{cols}x{dtype}>")),
                    "{line}"
                );
                assert!(!graph.contains("tensor<16x64x64xf32>"));
            } else {
                assert!(
                    graph.contains(&format!("stablehlo.slice %arg{index} [")),
                    "{name}"
                );
            }
            count += 1;
        }
        assert_eq!(count, 14, "six projections and two globals");
        assert_eq!(
            graph
                .lines()
                .filter(|line| line.contains("stablehlo.constant")
                    && line.ends_with("tensor<256x1xf32>"))
                .count(),
            2,
            "E4M3 and E8M0 once each"
        );
    }
}

/// An affine declaration does not authorize an undeclared global scale.
/// Reader opt-in is specific to NVFP4 stacked planes, not all U8 tensors.
#[test]
fn header_opt_in_requires_a_matching_nvfp4_sidecar() {
    use super::{check_packed_spec, resolve_header_tensor};
    use std::collections::HashMap;

    let strict = QuantConfig::affine(4, 64);
    let opted = strict.clone().with_packed_block_float_experts();
    let stem = "model.layers.0.mlp.experts.gate_up_proj";
    let resolve =
        |q: &QuantConfig, shape: &[usize], scales: &[usize], global: Option<(&str, Vec<usize>)>| {
            let mut header = HashMap::from([(
                format!("{stem}.scales"),
                ("U8".to_string(), scales.to_vec()),
            )]);
            if let Some((dtype, dims)) = global {
                header.insert(format!("{stem}.global_scale"), (dtype.to_string(), dims));
            }
            resolve_header_tensor(q.plan(), &header, stem, shape, None)
        };
    let nv = &[8, 64, 8];
    let groups = &[8, 64, 4];
    let global = Some(("F32", vec![8]));
    let err = resolve(&strict, nv, groups, global.clone()).unwrap_err();
    assert!(
        err.contains("does not declare") && err.contains(stem),
        "{err}"
    );
    assert!(
        resolve(&opted, nv, groups, global.clone())
            .unwrap()
            .global_scale
    );
    for (bad, why) in [
        (None, "missing"),
        (Some(("F16", vec![8])), "expected F32"),
        (Some(("F32", vec![1])), "shape"),
        (Some(("F32", vec![1, 8])), "shape"),
    ] {
        let err = resolve(&opted, nv, groups, bad).unwrap_err();
        assert!(
            err.contains(&format!("{stem}.global_scale")) && err.contains(why),
            "{err}"
        );
    }
    let mx = &[8, 64, 16];
    let groups = &[8, 64, 2];
    let spec = resolve(&opted, mx, groups, None).unwrap();
    assert_eq!(spec.mode, QuantMode::Mxfp8);
    assert!(!spec.global_scale);
    assert!(
        resolve(&strict, mx, groups, None)
            .unwrap_err()
            .contains("mxfp8")
    );
    assert!(
        resolve(&opted, mx, groups, global)
            .unwrap_err()
            .contains("global_scale")
    );
    assert!(
        resolve(&opted, &[64, 8], &[64, 4], Some(("F32", vec![1])))
            .unwrap_err()
            .contains("does not declare")
    );
    let err = resolve(&opted, &[8, 64, 6], groups, None).unwrap_err();
    assert!(
        err.contains(stem) && err.contains("match no block-float layout"),
        "{err}"
    );
    for bad in [
        QuantSpec {
            global_scale: true,
            ..spec
        },
        QuantSpec { bits: 4, ..spec },
        QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            ..spec
        },
    ] {
        assert!(check_packed_spec(bad).is_err(), "{bad}");
    }
}
