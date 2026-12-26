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

//! Executed f32 check against the same mlx-vlm fixtures as
//! `qwen4_exp_parity_tests`. No model registration or decoder state required.

use std::collections::BTreeMap;

use mlxcel_model_spec::qwen4_layout::NormStorage;
use mlxcel_model_spec::qwen4_ngram::splitmix64;
use serde::Deserialize;

use crate::emitter::hyper_connection::{HyperConfig, HyperProbe, emit_hyper_probe};

#[derive(Deserialize)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
    scale: f32,
    #[serde(default)]
    offset: f32,
}

impl Tensor {
    /// Reproduce generate_fixtures.py's hashed_tensor. splitmix64 includes
    /// the first increment, so this sequence starts at index zero.
    fn values(&self) -> Vec<f32> {
        let seed = self.name.bytes().fold(0xCBF2_9CE4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
        });
        (0..self.shape.iter().product::<usize>())
            .map(|i| {
                let state = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let unit = (splitmix64(state) >> 40) as f32 * 2f32.powi(-23) - 1.0;
                unit * self.scale + self.offset
            })
            .collect()
    }
}

#[derive(Deserialize)]
struct Fixture {
    tiny_config: HyperConfig,
    tensors: Vec<Tensor>,
    input: Tensor,
    branch: Option<Tensor>,
    #[serde(flatten)]
    fields: BTreeMap<String, serde_json::Value>,
}

struct Case {
    graph: HyperProbe,
    weights: Vec<Vec<f32>>,
    inputs: Vec<Vec<f32>>,
    expected: Vec<Vec<f32>>,
}

fn fixture_case() -> Result<Case, String> {
    let hyper: Fixture = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4_exp/hyper_connection.json"
    ))
    .map_err(|e| format!("hyper_connection.json: {e}"))?;
    let norms: Fixture = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4_exp/norms.json"
    ))
    .map_err(|e| format!("norms.json: {e}"))?;
    let &[batch, len, _] = hyper.input.shape.as_slice() else {
        return Err("expected rank-3 hyper input".into());
    };
    let norm_shape = norms
        .input
        .shape
        .as_slice()
        .try_into()
        .map_err(|_| "expected rank-3 grouped norm input")?;
    // generate_fixtures.py uses a standalone group_size=8 for norms.json.
    let graph = emit_hyper_probe(&hyper.tiny_config, batch, len, norm_shape, 8);
    let tensors: Vec<_> = hyper
        .tensors
        .iter()
        .chain(&norms.tensors)
        .chain([&hyper.input, &norms.input])
        .chain(&hyper.branch)
        .collect();
    let load = |(name, shape): &(String, Vec<usize>)| {
        let tensor = tensors
            .iter()
            .find(|t| &t.name == name)
            .ok_or_else(|| format!("fixture missing {name}"))?;
        if &tensor.shape != shape {
            return Err(format!(
                "{name}: expected {shape:?}, got {:?}",
                tensor.shape
            ));
        }
        let mut data = tensor.values();
        if name.ends_with(".hc_norm.weight")
            || matches!(name.as_str(), "plain.weight" | "grouped.weight")
        {
            // The fixtures are raw MLX module parameters (w), not a
            // converted checkpoint. Fold exactly once, before upload.
            NormStorage::ZeroCentered.fold_scale(&mut data);
        }
        Ok(data)
    };
    let weights = graph.weights.iter().map(load).collect::<Result<_, _>>()?;
    let inputs = graph.inputs.iter().map(load).collect::<Result<_, _>>()?;
    let mut expected = Vec::new();
    for (name, shape) in &graph.outputs {
        let field = hyper
            .fields
            .get(*name)
            .or_else(|| norms.fields.get(*name))
            .ok_or_else(|| format!("fixture missing output {name}"))?;
        let reference: Vec<f32> = serde_json::from_value(field.clone())
            .map_err(|e| format!("{name}: invalid reference: {e}"))?;
        if reference.len() != shape.iter().product::<usize>() {
            return Err(format!("{name}: reference does not match {shape:?}"));
        }
        expected.push(reference);
    }
    Ok(Case {
        graph,
        weights,
        inputs,
        expected,
    })
}

/// Use the MLX tests' per-output infinity-norm criterion, not a single
/// maximum over the entire graph (which would hide errors in small gates).
fn compare(name: &str, bytes: &[u8], expected: &[f32]) -> Result<f32, String> {
    if bytes.len() != std::mem::size_of_val(expected) || expected.is_empty() {
        return Err(format!("{name}: wrong result length"));
    }
    let mut error = 0.0_f32;
    let mut scale = 0.0_f32;
    for (chunk, &reference) in bytes.chunks_exact(4).zip(expected) {
        let value = f32::from_ne_bytes(chunk.try_into().expect("4-byte chunk"));
        if !value.is_finite() || !reference.is_finite() {
            return Err(format!("{name}: non-finite actual or reference"));
        }
        error = error.max((value - reference).abs());
        scale = scale.max(reference.abs());
    }
    if error > 1e-5 * scale {
        return Err(format!(
            "{name}: max |XLA - MLX| = {error:e} exceeds 1e-5 * {scale:e}"
        ));
    }
    Ok(if scale == 0.0 { 0.0 } else { error / scale })
}

/// Compile and run the Qwen4 component probe. Return each output's relative
/// error, or fail if any output misses the MLX tolerance.
#[cfg(feature = "iree")]
pub fn run_hyper_probe(device: &str) -> Result<Vec<(&'static str, f32)>, String> {
    use crate::aux_manifest::{AuxiliaryArtifactContract, qualify_auxiliary_artifact};
    use crate::auxiliary::{
        AuxiliaryInput, AuxiliaryOutput, AuxiliaryTensorDType, AuxiliaryWeight,
        AuxiliaryWeightDType, AuxiliaryWeightStorage, IreeAuxiliaryModule,
    };
    use crate::cache_dir::{XlaCache, xla_cache_dir};
    use crate::iree::{cached_vmfb_path, compile_one_to, iree_compile_bin, target_flags};
    use crate::vision_runtime::{compiler_generation_identity, f32_as_bytes};

    let Case {
        graph,
        weights,
        inputs,
        expected,
    } = fixture_case()?;
    let compiler = iree_compile_bin()?;
    let flags = target_flags(device)?;
    let cache = xla_cache_dir(XlaCache::HyperProbe)?;
    let contract = AuxiliaryArtifactContract::new_legacy_unqualified(
        "hyper_probe.main",
        format!("qwen4-hyper-f32:{:?}", graph.inputs),
        compiler_generation_identity(&compiler, &flags, &graph.mlir)?,
    )?;
    let weights: Vec<_> = graph
        .weights
        .into_iter()
        .zip(weights)
        .map(|((name, shape), values)| AuxiliaryWeight {
            name,
            shape,
            dtype: AuxiliaryWeightDType::Float32,
            storage: AuxiliaryWeightStorage::Float32(values),
        })
        .collect();
    // The path alone cannot detect a compiler replaced in place. Qualify
    // the existing pair before reuse, including the compiler and MLIR digests.
    let tag = "hyper-probe";
    let len = graph.inputs[0].1[1];
    let vmfb = cached_vmfb_path(&compiler, &graph.mlir, &flags, &cache, tag, len);
    let vmfb = qualify_auxiliary_artifact(&vmfb, &contract, &weights, |output| {
        compile_one_to(&compiler, &graph.mlir, &flags, &cache, tag, len, output)
    })?;
    let mut module = IreeAuxiliaryModule::load(device, &vmfb, &contract, weights)?;
    let args: Vec<_> = graph
        .inputs
        .iter()
        .zip(&inputs)
        .map(|((_, shape), values)| AuxiliaryInput {
            bytes: f32_as_bytes(values),
            shape,
            dtype: AuxiliaryTensorDType::Float32,
        })
        .collect();
    let mut buffers: Vec<_> = expected
        .iter()
        .map(|reference| vec![0_u8; reference.len() * 4])
        .collect();
    let mut outputs: Vec<_> = graph
        .outputs
        .iter()
        .zip(&mut buffers)
        .map(|((_, shape), bytes)| AuxiliaryOutput {
            bytes,
            shape,
            dtype: AuxiliaryTensorDType::Float32,
        })
        .collect();
    module.invoke(&args, &mut outputs)?;
    graph
        .outputs
        .into_iter()
        .zip(buffers)
        .zip(expected)
        .map(|(((name, _), bytes), reference)| Ok((name, compare(name, &bytes, &reference)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_fixtures_bind_to_the_emitted_abi() {
        let case = fixture_case().unwrap();
        assert_eq!(case.weights.len(), 9);
        assert_eq!(case.inputs.len(), 3);
        assert_eq!(
            case.graph.outputs,
            [
                ("mixed", vec![1, 3, 32]),
                ("inject", vec![1, 3, 4]),
                ("output", vec![1, 3, 128]),
                ("mixer", vec![1, 3, 32]),
                ("plain", vec![2, 3, 32]),
                ("grouped", vec![2, 3, 32]),
            ]
        );
        assert!(case.weights[0].iter().all(|w| (0.8..=1.2).contains(w)));
    }

    #[test]
    fn check_is_relative_and_rejects_nonfinite_results() {
        let tiny = [1e-4_f32];
        assert!(compare("tiny", &tiny[0].to_ne_bytes(), &tiny).is_ok());
        assert!(compare("tiny", &0.000_100_01_f32.to_ne_bytes(), &tiny).is_err());
        assert!(compare("tiny", &f32::NAN.to_ne_bytes(), &tiny).is_err());
        assert!(compare("tiny", &[], &tiny).is_err());
    }

    #[test]
    fn emitted_hlo_matches_mlx_fixtures() {
        use crate::emitter::hlo_eval_tests::{Eval, Tensor as HloTensor};

        let Case {
            graph,
            weights,
            inputs,
            expected,
        } = fixture_case().unwrap();
        let args = graph
            .weights
            .iter()
            .chain(&graph.inputs)
            .zip(weights.into_iter().chain(inputs))
            .map(|((_, shape), data)| HloTensor::new(shape.clone(), data))
            .collect();
        let mut eval = Eval::new(&graph.mlir, args);
        // Read the actual return operands so this also checks the ABI order.
        let returns = graph
            .mlir
            .lines()
            .find_map(|line| line.trim().strip_prefix("return "))
            .expect("main return")
            .split_once(':')
            .expect("return types")
            .0;
        let results: Vec<_> = returns.split(',').map(str::trim).collect();
        assert_eq!(results.len(), 6);
        assert_eq!(results.len(), graph.outputs.len());
        assert_eq!(results.len(), expected.len());
        let outputs = graph.outputs.into_iter().zip(expected);
        for (operand, ((name, shape), reference)) in results.into_iter().zip(outputs) {
            let actual = eval.get(operand);
            assert_eq!(actual.shape, shape, "{name}");
            let bytes: Vec<_> = actual.data.into_iter().flat_map(f32::to_ne_bytes).collect();
            compare(name, &bytes, &reference).unwrap();
        }
    }
}
