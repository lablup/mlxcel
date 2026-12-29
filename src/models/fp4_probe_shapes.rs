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

//! The offline crossover sweep uses the inventory's eligibility verdicts and
//! exact packed dimensions. No checkpoint payloads are read.

use super::*;
use serde::Serialize;

/// One dense projection or a complete routed gate/up/down block. For a block,
/// (n,k) describes gate and up. Down must have the transposed geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Fp4ProbeShape {
    pub format: Fp4Format,
    pub operation: Fp4Operation,
    pub n: u32,
    pub k: u32,
    pub experts: u32,
    pub top_k: u32,
}

fn bank_shape(planes: &[&Entry<'_>], top_k: u32) -> Option<Fp4ProbeShape> {
    let format = planes.first()?.format;
    let mut leaves = BTreeMap::new();
    for p in planes {
        if p.verdict.is_err() || p.format != format {
            return None;
        }
        let (_, leaf) = expert_root(p.prefix);
        let (dims, count) = leaves.entry(leaf).or_insert((p.dims?, 0u32));
        if *dims != p.dims? {
            return None;
        }
        *count = count.checked_add(p.experts?)?;
    }
    let &((n, k), experts) = leaves.get("gate_proj")?;
    if leaves.len() != 3
        || leaves.get("up_proj") != Some(&((n, k), experts))
        || leaves.get("down_proj") != Some(&((k, n), experts))
        || top_k == 0
        || top_k > experts
    {
        return None;
    }
    Some(Fp4ProbeShape {
        format,
        operation: Fp4Operation::RoutedMoe,
        n,
        k,
        experts,
        top_k,
    })
}

/// Returns distinct eligible BF16 probe shapes in stable checkpoint order.
/// Incomplete or mixed expert banks cannot stand in for a full routed block.
pub fn fp4_probe_shapes(model_dir: &Path, config: &Value) -> Result<Vec<Fp4ProbeShape>, String> {
    let text = config
        .get("text_config")
        .or_else(|| config.get("llm_config"))
        .unwrap_or(config);
    let top_k = [
        "num_experts_per_tok",
        "experts_per_token",
        "num_experts_per_token",
        "top_k",
    ]
    .iter()
    .find_map(|key| text.get(*key)?.as_u64()?.try_into().ok())
    .unwrap_or(0);
    let mut shapes = Vec::new();
    inspect(
        model_dir,
        config,
        Fp4BuildCapabilities::current(),
        fp4_capability::current_cuda_device(),
        |entries| {
            let mut banks = BTreeMap::<_, Vec<_>>::new();
            for e in entries {
                if e.operation == Fp4Operation::RoutedMoe {
                    banks.entry(expert_root(e.prefix).0).or_default().push(e);
                } else if e.operation == Fp4Operation::Dense
                    && e.verdict.is_ok()
                    && e.experts == Some(1)
                    && let Some((n, k)) = e.dims
                {
                    let shape = Fp4ProbeShape {
                        format: e.format,
                        operation: e.operation,
                        n,
                        k,
                        experts: 0,
                        top_k: 0,
                    };
                    if !shapes.contains(&shape) {
                        shapes.push(shape);
                    }
                }
            }
            for bank in banks.values() {
                if let Some(shape) = bank_shape(bank, top_k)
                    && !shapes.contains(&shape)
                {
                    shapes.push(shape);
                }
            }
        },
    )?;
    Ok(shapes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp4_crossover_needs_a_complete_compatible_bank() {
        let entry = |prefix, dims| Entry {
            prefix,
            format: Fp4Format::MxFp4,
            operation: Fp4Operation::RoutedMoe,
            verdict: Ok(Fp4KernelVariant::MxGroupedMoeBlackwellCutlass),
            dims: Some(dims),
            experts: Some(32),
        };
        let gate = entry("experts.gate_proj", (768, 2048));
        let up = entry("experts.up_proj", (768, 2048));
        let mut down = entry("experts.down_proj", (2048, 768));
        let eligible = bank_shape(&[&gate, &up, &down], 4).unwrap();
        assert_eq!((eligible.n, eligible.k, eligible.experts), (768, 2048, 32));
        assert!(bank_shape(&[&gate, &up], 4).is_none());
        assert!(bank_shape(&[&gate, &up, &down], 33).is_none());
        down.experts = Some(16);
        assert!(bank_shape(&[&gate, &up, &down], 4).is_none());
        down.experts = Some(32);
        down.verdict = Err(Fp4Ineligible::Policy(Fp4PlanReason::Excluded));
        assert!(bank_shape(&[&gate, &up, &down], 4).is_none());
    }
}
