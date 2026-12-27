// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Structural checks for named recurrent stacks. These only build SSA handles.

use std::collections::HashMap;

use super::*;
use crate::emitter::{MixerKind, StateElem, StateTensorSpec};

fn delta_config() -> Config {
    let mut c = Config::from_json_str(include_str!("../../assets/qwen3-5-moe-tiny/config.json"))
        .expect("tiny delta hybrid");
    c.n_layers = 40;
    c.layer_mixers = (1..=c.n_layers)
        .map(|i| {
            if i % 4 == 0 {
                MixerKind::Attention
            } else {
                MixerKind::GatedDelta
            }
        })
        .collect();
    let delta = c.delta.as_mut().unwrap();
    delta.n_k_heads = 16;
    delta.n_v_heads = 32;
    delta.head_k_dim = 128;
    delta.head_v_dim = 128;
    c
}

fn extended_specs(mut specs: Vec<StateTensorSpec>, count: usize) -> Vec<StateTensorSpec> {
    let spec = |name, dims| StateTensorSpec {
        name,
        dims,
        elem: StateElem::F32,
    };
    specs.extend([
        spec("ple_conv", vec![1, 9, 8192]),
        spec("ple_tokens", vec![1, 2]),
        spec("qsa_open", vec![10, 3, 128]),
        spec("qsa_blocks", vec![10, 1024, 128]),
        spec("qsa_pos", vec![1, 3]),
    ]);
    specs.truncate(count);
    if count == 7 {
        // Neither the first two slots nor the relative order identify the pair.
        specs.swap(0, 5);
    }
    specs
}

fn inputs(specs: &[StateTensorSpec], bsz: Option<usize>) -> Vec<Val> {
    specs
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let mut dims = bsz.as_slice().to_vec();
            dims.extend(&spec.dims);
            Builder::arg(i, Ty::f32(dims))
        })
        .collect()
}

fn definitions(b: &Builder) -> HashMap<&str, &str> {
    b.body()
        .lines()
        .filter_map(|line| line.trim().split_once(" = "))
        .collect()
}

fn round_trip(count: usize, bsz: Option<usize>, prefill: bool) {
    let c = delta_config();
    let specs = extended_specs(c.state_tensors(), count);
    let args = inputs(&specs, bsz);
    let mut b = Builder::new();
    let real_len = prefill.then(|| b.const_i32(7));
    let state = if count == 2 {
        match bsz {
            Some(n) => RecurrentLayers::split_rows(&mut b, &c, &args, n),
            None => RecurrentLayers::split(&mut b, &c, &args, real_len),
        }
    } else {
        RecurrentLayers::split_named(&mut b, &c, &specs, &args, bsz, real_len)
    };
    let mut batch = Vec::new();
    if !prefill {
        batch.push(bsz.unwrap_or(1));
    }
    let delta = state.delta_state(29);
    assert_eq!(
        delta.s.ty.shape,
        [batch.as_slice(), &[32, 128, 128]].concat()
    );
    assert_eq!(delta.conv.ty.shape, [batch.as_slice(), &[3, 8192]].concat());
    assert_eq!(state.extra.len(), count - 2);
    for stack in &state.extra {
        let spec = &specs[stack.slot];
        assert_eq!(stack.name, spec.name);
        assert_eq!(stack.rows.len(), spec.dims[0], "{}", spec.name);
        let shape = [batch.as_slice(), &spec.dims[1..]].concat();
        for (i, row) in stack.rows.iter().enumerate() {
            assert_eq!(row.ty.shape, shape, "split {} row {i}", spec.name);
        }
    }
    let out = if bsz.is_some() {
        state.join_rows(&mut b, &args)
    } else {
        state.join(&mut b, &args)
    };
    assert_eq!(out.len(), specs.len());
    let defs = definitions(&b);
    let axis = usize::from(bsz.is_some());
    let batch_range = bsz.map_or_else(String::new, |n| format!("0:{n}, "));
    for ((spec, arg), result) in specs.iter().zip(&args).zip(&out) {
        assert_eq!(result.ty.shape, arg.ty.shape, "{}", spec.name);
        assert_eq!(result.ty.elt, "f32");
        // dynamic_update_slice returns the base type even for a misshaped
        // update. Check the actual write operand, including the batch prefix.
        let row_ty = Ty::f32([batch.as_slice(), &spec.dims[1..]].concat()).render();
        let write_ty = Ty::f32([bsz.as_slice(), &[1], &spec.dims[1..]].concat()).render();
        let split_types = format!("({write_ty}) -> {row_ty}");
        let join_types = format!("({row_ty}) -> {write_ty}");
        // Trace each output back to its own input and check the layer axis
        // of every write. A shape-only check would also accept a passthrough.
        let mut current = result.name.as_str();
        for row in (0..spec.dims[0]).rev() {
            let update = defs[current]
                .strip_prefix("stablehlo.dynamic_update_slice ")
                .expect("one update per row");
            let (args, _) = update.split_once(" : ").unwrap();
            let mut operands = args.split(", ");
            current = operands.next().unwrap();
            let update_row = operands.next().unwrap();
            let (mut source, types) = defs[update_row]
                .strip_prefix("stablehlo.reshape ")
                .expect("reshape row for update")
                .split_once(" : ")
                .unwrap();
            assert_eq!(types, join_types, "join {} row {row}", spec.name);
            if let Some(reshape) = defs[source].strip_prefix("stablehlo.reshape ") {
                let (input, types) = reshape.split_once(" : ").unwrap();
                assert_eq!(types, split_types, "split {} row {row}", spec.name);
                source = input;
            }
            let slice = format!(
                "stablehlo.slice {} [{batch_range}{row}:{},",
                arg.name,
                row + 1
            );
            assert!(defs[source].starts_with(&slice), "{}", spec.name);
            let starts: Vec<_> = operands.collect();
            assert_eq!(starts.len(), arg.ty.shape.len());
            for (dim, index) in starts.into_iter().enumerate() {
                let start = if dim == axis { row } else { 0 };
                assert_eq!(
                    defs[index],
                    format!("stablehlo.constant dense<{start}> : tensor<i32>")
                );
            }
        }
        assert_eq!(current, arg.name, "{}", spec.name);
    }
}

#[test]
fn named_state_single_round_trip() {
    for count in [2, 4, 7] {
        round_trip(count, None, true);
        round_trip(count, None, false);
    }
}

#[test]
fn named_state_batched_round_trip() {
    for count in [2, 4, 7] {
        round_trip(count, Some(4), false);
    }
}

#[test]
fn named_state_joins_the_advanced_extra_row() {
    let c = delta_config();
    let specs = extended_specs(c.state_tensors(), 7);
    let args = inputs(&specs, Some(4));
    let mut b = Builder::new();
    let mut state = RecurrentLayers::split_named(&mut b, &c, &specs, &args, Some(4), None);
    let stack = state
        .extra
        .iter_mut()
        .find(|s| s.name == "qsa_blocks")
        .unwrap();
    assert_eq!(stack.rows.len(), 10);
    assert_eq!(stack.rows[9].ty.shape, [4, 1024, 128]);
    stack.rows[9] = Builder::arg(99, Ty::f32(vec![4, 1024, 128]));
    let out = state.join_rows(&mut b, &args);
    let defs = definitions(&b);
    let update = defs[out[0].name.as_str()].split(", ").nth(1).unwrap();
    assert_eq!(
        defs[update],
        "stablehlo.reshape %arg99 : (tensor<4x1024x128xf32>) -> tensor<4x1x1024x128xf32>"
    );
}
