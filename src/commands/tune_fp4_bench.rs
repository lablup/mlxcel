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

//! Synthetic operands at checkpoint geometries. Both arms use the same
//! projection objects and routes, including activation packing and scatter.

use super::*;
use mlxcel::models::switch_layers::SwitchGLU;
use mlxcel_core as mx;
use mx::autotune::{ShapeBucket, Tactic, TunableOp, TuneError};
use mx::layers::UnifiedLinear;
use mx::weights::WeightMap;
use mx::{MlxArray, UniquePtr, dtype, fp4_runtime};

type Array = UniquePtr<MlxArray>;
const PREFIX: &str = "model.layers.0.mlp.experts";

pub(super) enum Layer {
    Dense(Box<UnifiedLinear>),
    Experts(Box<SwitchGLU>),
}

fn arms(format: Fp4Format) -> Result<[PrecisionCandidate; 2]> {
    Ok([
        PrecisionCandidate::w4a16(format),
        PrecisionCandidate::new(
            format,
            PhaseModes::uniform(Fp4Mode::W4a4),
            RowRules::all(),
            vec![],
        )?,
    ])
}

impl Layer {
    pub(super) fn new(shape: Fp4ProbeShape) -> Result<Self> {
        let nv = shape.format == Fp4Format::NvFp4;
        let group = if nv { 16 } else { 32 };
        let mode = shape.format.as_str();
        let mut weights = WeightMap::new();
        let mut plane = |name: &str, n: u32, k: u32| {
            let dims = |width| {
                let mut d = vec![n as i32, width];
                if shape.experts > 0 {
                    d.insert(0, shape.experts as i32);
                }
                d
            };
            // Finite FP4 values and non-zero E4M3 or E8M0 scales. Calibration
            // here is synthetic and only used after inventory admission.
            weights.insert(
                format!("{name}.weight"),
                mx::full_f32(&dims(k as i32 / 8), 0x1111_1100u32 as f32, dtype::UINT32),
            );
            weights.insert(
                format!("{name}.scales"),
                mx::full_f32(
                    &dims(k as i32 / group),
                    if nv { 8.0 } else { 121.0 },
                    dtype::UINT8,
                ),
            );
            if nv {
                if shape.experts > 0 {
                    weights.insert(
                        format!("{name}.inv_global_scale"),
                        mx::ones(&[shape.experts as i32], dtype::FLOAT32),
                    );
                    weights.insert(
                        format!("{name}.input_scale"),
                        mx::full_f32(&[1], 0.001, dtype::FLOAT32),
                    );
                } else {
                    weights.insert(
                        format!("{name}.global_scale"),
                        mx::ones(&[1], dtype::FLOAT32),
                    );
                }
            }
        };
        let (n, k) = (shape.n, shape.k);
        if shape.experts == 0 {
            let name = "model.layers.0.self_attn.q_proj";
            plane(name, n, k);
            return UnifiedLinear::from_weights_with_mode(&weights, name, group, 4, mode)
                .map(|layer| Self::Dense(Box::new(layer)))
                .map_err(anyhow::Error::msg);
        }
        plane(&format!("{PREFIX}.gate_proj"), n, k);
        plane(&format!("{PREFIX}.up_proj"), n, k);
        plane(&format!("{PREFIX}.down_proj"), k, n);
        fp4_runtime::with_candidate(&arms(shape.format)?[1], || {
            SwitchGLU::from_weights_with_mode(&weights, PREFIX, group, 4, mode)
                .map(|layer| Self::Experts(Box::new(layer)))
                .map_err(anyhow::Error::msg)
        })
    }
}

pub(super) struct Trial<'a> {
    cell: &'a Cell,
    layer: &'a Layer,
    x: Array,
    routes: Option<(Array, Array)>,
    arms: [PrecisionCandidate; 2],
}

impl<'a> Trial<'a> {
    pub(super) fn new(cell: &'a Cell, layer: &'a Layer) -> Result<Self> {
        let shape = cell.shape;
        let rows = cell.rows as i32;
        let x = mx::full_f32(&[rows, shape.k as i32], 0.125, dtype::BFLOAT16);
        let routes = if shape.experts > 0 {
            let ids = route_ids(cell);
            let dims = [rows, shape.top_k as i32];
            Some((
                mx::from_slice_i32(&ids, &dims),
                mx::full_f32(&dims, 1.0 / shape.top_k as f32, dtype::FLOAT32),
            ))
        } else {
            None
        };
        Ok(Self {
            cell,
            layer,
            x,
            routes,
            arms: arms(shape.format)?,
        })
    }

    /// Reset only after preceding lazy work has completed. Keep allocator
    /// counter queries out of the adaptive timing loop.
    pub(super) fn witness(&self, index: usize) -> Result<Witness> {
        let mut evidence = [Arm::default(); 2];
        for (i, tactic) in self.candidates(&self.bucket()).iter().enumerate() {
            self.run(tactic)?;
            self.sync();
            mx::fp4_trace_reset_execution_mask();
            mx::reset_peak_memory();
            let resident = mx::get_active_memory();
            eprintln!("fp4_crossover_begin {index} {i}");
            self.run(tactic)?;
            self.sync();
            eprintln!("fp4_crossover_end");
            evidence[i] = Arm {
                mask: mx::fp4_trace_execution_mask(),
                resident_bytes: resident,
                extra_peak_bytes: mx::get_peak_memory().saturating_sub(resident),
            };
        }
        Ok(Witness { arms: evidence })
    }
}

impl TunableOp for Trial<'_> {
    fn op_name(&self) -> &str {
        "fp4_crossover"
    }
    fn runner_id(&self) -> String {
        "cuda".into()
    }
    fn dtype_tag(&self) -> String {
        "bf16".into()
    }
    fn bucket(&self) -> ShapeBucket {
        let s = self.cell.shape;
        ShapeBucket::from_exact(&[self.cell.rows, s.n, s.k, s.experts, s.top_k])
    }
    fn candidates(&self, _: &ShapeBucket) -> Vec<Tactic> {
        vec![Tactic::new("w4a16", vec![0]), Tactic::new("w4a4", vec![1])]
    }
    fn default_tactic(&self, _: &ShapeBucket) -> Tactic {
        Tactic::new("w4a16", vec![0])
    }
    fn lazy_tunable(&self) -> bool {
        false
    }
    fn run(&self, tactic: &Tactic) -> Result<(), TuneError> {
        let arm = &self.arms[usize::from(tactic.label == "w4a4")];
        fp4_runtime::with_candidate(arm, || {
            let _phase = fp4_runtime::enter(self.cell.phase);
            let out = match (self.layer, &self.routes) {
                (Layer::Dense(proj), None) => proj.forward(&self.x),
                (Layer::Experts(block), Some((ids, scores))) => {
                    block.forward_weighted(&self.x, ids, scores)
                }
                _ => return Err(TuneError::infeasible(tactic, "missing routing data")),
            };
            mx::try_eval(&out).map_err(|e| TuneError::failed(tactic, e.to_string()))
        })
    }
}
