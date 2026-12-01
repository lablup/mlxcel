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

//! Single-layer gated delta-rule probe runner (issue #3352).
//!
//! Emits the delta-rule primitive ([`crate::emitter::emit_delta_probe_with`]),
//! compiles it for a device, and runs it through the auxiliary IREE ABI with
//! the activations and state as inputs. The `xla_ssm_probe` example
//! (`--kernel delta`) feeds it the inputs `spike/openxla/delta_oracle.py`
//! wrote and hands the outputs back to the oracle for comparison.

#[cfg(feature = "iree")]
use std::process::Command;
#[cfg(feature = "iree")]
use std::time::Instant;

#[cfg(feature = "iree")]
use crate::aux_manifest::{AuxiliaryArtifactContract, write_auxiliary_manifest};
#[cfg(feature = "iree")]
use crate::auxiliary::{
    AuxiliaryInput, AuxiliaryOutput, AuxiliaryTensorDType, AuxiliaryWeight, AuxiliaryWeightDType,
    AuxiliaryWeightStorage, IreeAuxiliaryModule,
};
use crate::emitter::{
    DELTA_DEFAULT_CHUNK, DeltaConfig, DeltaGate, Precision, ProbeMode, emit_delta_probe_with,
};
#[cfg(feature = "iree")]
use crate::iree::{compile_one, iree_compile_bin, target_flags};

/// The delta probe's dimensions and mode, as `delta_oracle.py` records them.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaProbeSpec {
    /// `Hk`, the query/key head count (the probe repeats to `Hv` itself).
    pub n_k_heads: usize,
    /// `Hv`, the value head count and the state's head axis.
    pub n_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    /// `scalar` or `per_channel`.
    pub gate: String,
    pub use_qk_l2norm: bool,
    pub chunk: usize,
    /// Prefill: the padded capacity `T`. Decode: the batch rows `B`.
    pub rows: usize,
    /// `true` for one decode step, `false` for a padded prefill.
    pub decode: bool,
}

impl Default for DeltaProbeSpec {
    fn default() -> Self {
        Self {
            n_k_heads: 2,
            n_v_heads: 4,
            head_k_dim: 8,
            head_v_dim: 8,
            gate: "scalar".to_string(),
            use_qk_l2norm: true,
            chunk: DELTA_DEFAULT_CHUNK,
            rows: 16,
            decode: false,
        }
    }
}

impl DeltaProbeSpec {
    fn config(&self) -> Result<DeltaConfig, String> {
        if self.rows == 0 {
            return Err("delta probe needs positive rows".to_string());
        }
        if i32::try_from(self.rows).is_err() {
            return Err(format!("delta probe rows={} do not fit i32", self.rows));
        }
        let config = DeltaConfig {
            n_k_heads: self.n_k_heads,
            n_v_heads: self.n_v_heads,
            head_k_dim: self.head_k_dim,
            head_v_dim: self.head_v_dim,
            gate: DeltaGate::parse(&self.gate)?,
            chunk: self.chunk,
            // The primitive starts after the conv; the width only has to be a
            // valid model-layer setting.
            conv_kernel: 4,
            use_qk_l2norm: self.use_qk_l2norm,
        };
        config.validate()?;
        Ok(config)
    }

    /// The probe's activation inputs, in argument order, excluding the scalar
    /// `real_len` (prefill only) that the runner supplies separately.
    pub fn input_layout(&self) -> Result<Vec<(&'static str, Vec<usize>)>, String> {
        let c = self.config()?;
        let (hv, dk, dv) = (c.n_v_heads, c.head_k_dim, c.head_v_dim);
        let mut layout = vec![
            ("q", vec![self.rows, hv, dk]),
            ("k", vec![self.rows, hv, dk]),
            ("v", vec![self.rows, hv, dv]),
            ("g", c.gate_shape(self.rows)),
            ("beta", vec![self.rows, hv]),
        ];
        layout.push((
            "s0",
            if self.decode {
                vec![self.rows, hv, dk, dv]
            } else {
                vec![hv, dk, dv]
            },
        ));
        Ok(layout)
    }

    /// Shapes of `(o, s')`; `o` is `[rows,Hv,Dv]` and the state matches `s0`.
    pub fn output_shapes(&self) -> Result<(Vec<usize>, Vec<usize>), String> {
        let c = self.config()?;
        let (hv, dk, dv) = (c.n_v_heads, c.head_k_dim, c.head_v_dim);
        let state = if self.decode {
            vec![self.rows, hv, dk, dv]
        } else {
            vec![hv, dk, dv]
        };
        Ok((vec![self.rows, hv, dv], state))
    }

    /// The probe's StableHLO text. The HF fp32 gate runs at f32; the runner
    /// never asks for a narrow projection path.
    pub fn emit(&self) -> Result<String, String> {
        let c = self.config()?;
        let mode = if self.decode {
            ProbeMode::Decode
        } else {
            ProbeMode::Prefill
        };
        Ok(emit_delta_probe_with(&c, self.rows, mode, Precision::F32))
    }
}

/// The probe's activations and state, flat row-major f32.
#[derive(Clone, Debug, Default)]
pub struct DeltaProbeInputs {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
    /// Prefill only.
    pub real_len: i32,
    pub s0: Vec<f32>,
}

/// The probe results, flat row-major f32.
#[derive(Clone, Debug, Default)]
pub struct DeltaProbeOutputs {
    pub o: Vec<f32>,
    pub s: Vec<f32>,
    pub compile_seconds: f64,
    pub run_seconds: f64,
}

#[cfg(feature = "iree")]
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[cfg(feature = "iree")]
fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

#[cfg(feature = "iree")]
fn compiler_version(compiler: &std::path::Path) -> Result<String, String> {
    let out = Command::new(compiler)
        .arg("--version")
        .output()
        .map_err(|error| format!("run {} --version: {error}", compiler.display()))?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn element_count(label: &str, shape: &[usize]) -> Result<usize, String> {
    shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .ok_or_else(|| format!("{label} shape {shape:?} overflows usize"))
}

fn check_len(label: &str, values: &[f32], shape: &[usize]) -> Result<(), String> {
    let expected = element_count(label, shape)?;
    if values.len() == expected {
        Ok(())
    } else {
        Err(format!(
            "{label} has {} values, expected {expected} for {shape:?}",
            values.len()
        ))
    }
}

#[cfg(feature = "iree")]
/// The probe's single resident weight: the auxiliary ABI requires one, and the
/// delta rule itself is weightless, so it is a constant `[1]` slot the graph
/// carries unused.
fn probe_weights() -> Vec<AuxiliaryWeight> {
    vec![AuxiliaryWeight {
        name: "delta.unit".to_string(),
        storage: AuxiliaryWeightStorage::Float32(vec![1.0]),
        dtype: AuxiliaryWeightDType::Float32,
        shape: vec![1],
    }]
}

#[cfg(feature = "iree")]
/// Compile the delta probe for `device` and run it once on `inputs`.
pub fn run_delta_probe(
    device: &str,
    spec: &DeltaProbeSpec,
    inputs: &DeltaProbeInputs,
) -> Result<DeltaProbeOutputs, String> {
    let layout = spec.input_layout()?;
    let values = [
        ("q", &inputs.q),
        ("k", &inputs.k),
        ("v", &inputs.v),
        ("g", &inputs.g),
        ("beta", &inputs.beta),
        ("s0", &inputs.s0),
    ];
    for ((name, shape), (_, data)) in layout.iter().zip(values.iter()) {
        check_len(name, data, shape)?;
    }
    let (o_shape, s_shape) = spec.output_shapes()?;

    let mlir = spec.emit()?;
    let compiler = iree_compile_bin()?;
    let flags = target_flags(device)?;
    let cache = crate::cache_dir::xla_cache_dir(crate::cache_dir::XlaCache::DeltaProbe)?;
    let started = Instant::now();
    let vmfb = compile_one(&compiler, &mlir, &flags, &cache, "delta-probe", spec.rows)?;
    let compile_seconds = started.elapsed().as_secs_f64();
    let contract = AuxiliaryArtifactContract::new_legacy_unqualified(
        "delta_probe.main",
        format!("{spec:?}"),
        format!(
            "compiler={};version={};flags={flags:?}",
            compiler.display(),
            compiler_version(&compiler)?
        ),
    )?;
    let weights = probe_weights();
    write_auxiliary_manifest(&vmfb, &contract, &weights)?;
    let mut module = IreeAuxiliaryModule::load(device, &vmfb, &contract, weights)?;

    let q = f32_bytes(&inputs.q);
    let k = f32_bytes(&inputs.k);
    let v = f32_bytes(&inputs.v);
    let g = f32_bytes(&inputs.g);
    let beta = f32_bytes(&inputs.beta);
    let s0 = f32_bytes(&inputs.s0);
    let real_len = inputs.real_len.to_ne_bytes();
    let mut args = Vec::with_capacity(7);
    for ((index, (_, shape)), bytes) in layout.iter().enumerate().zip(
        [&q, &k, &v, &g, &beta]
            .into_iter()
            .chain(std::iter::once(&s0)),
    ) {
        // The prefill form takes real_len between beta and the state.
        if index == 5 && !spec.decode {
            args.push(AuxiliaryInput {
                bytes: &real_len,
                dtype: AuxiliaryTensorDType::Int32,
                shape: &[],
            });
        }
        args.push(AuxiliaryInput {
            bytes,
            dtype: AuxiliaryTensorDType::Float32,
            shape,
        });
    }
    let mut o = vec![0u8; o_shape.iter().product::<usize>() * 4];
    let mut s = vec![0u8; s_shape.iter().product::<usize>() * 4];
    let started = Instant::now();
    module.invoke(
        &args,
        &mut [
            AuxiliaryOutput {
                bytes: &mut o,
                dtype: AuxiliaryTensorDType::Float32,
                shape: &o_shape,
            },
            AuxiliaryOutput {
                bytes: &mut s,
                dtype: AuxiliaryTensorDType::Float32,
                shape: &s_shape,
            },
        ],
    )?;
    Ok(DeltaProbeOutputs {
        o: decode_f32(&o),
        s: decode_f32(&s),
        compile_seconds,
        run_seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_emits_both_gate_modes_and_modes() {
        for gate in ["scalar", "per_channel"] {
            for decode in [false, true] {
                let spec = DeltaProbeSpec {
                    gate: gate.to_string(),
                    decode,
                    ..DeltaProbeSpec::default()
                };
                let graph = spec.emit().expect("spec emits");
                assert!(graph.contains("module @delta_probe"));
                assert!(spec.input_layout().is_ok());
                assert!(spec.output_shapes().is_ok());
            }
        }
    }

    #[test]
    fn spec_rejects_before_emitting() {
        for spec in [
            DeltaProbeSpec {
                rows: 0,
                ..DeltaProbeSpec::default()
            },
            DeltaProbeSpec {
                gate: "nope".to_string(),
                ..DeltaProbeSpec::default()
            },
            DeltaProbeSpec {
                n_v_heads: 3,
                n_k_heads: 2,
                ..DeltaProbeSpec::default()
            },
        ] {
            assert!(spec.emit().is_err());
        }
    }
}
