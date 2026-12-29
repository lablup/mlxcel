// Copyright 2026 Lablup Inc.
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

//! Synchronous, fixed-length teacher-forced timing with batched decode.
//! Model loading, scoring, tokenization and the warmup are outside the clock.
use super::*;
use mlxcel::{LanguageModel, LoadedModel, models::pooled_model::Pooled};
use mlxcel_core::autotune::profile::{median, median_absolute_deviation};
use mlxcel_core::{cache::SequenceId, eval, fp4_runtime, from_slice_i32, memory};
use std::time::Instant;

fn sample(model: &LoadedModel, tokens: &[i32], w: PrecisionWorkload) -> Result<(f64, f64, u64)> {
    let n = w.input_len as usize;
    let k = w.output_len as usize;
    let b = w.concurrency as usize;
    ensure!(
        tokens.len() >= n + k - 1,
        "not enough tuning tokens for the workload"
    );
    ensure!(
        i32::try_from(b).is_ok() && i32::try_from(n).is_ok(),
        "workload dimensions exceed MLX limits"
    );
    model.reset_runtime_state();
    let model = Pooled::new(model);
    let ids: Vec<_> = (0..b).map(|r| SequenceId::from_raw(1 + r as u64)).collect();
    let mut caches = Vec::with_capacity(b);
    let window = tokens.len() - (n + k - 1) + 1;
    memory::reset_peak_memory();
    let start = Instant::now();
    {
        let _phase = fp4_runtime::enter(InferencePhase::Prefill);
        for (r, &id) in ids.iter().enumerate() {
            let pos = r % window;
            let input = from_slice_i32(&tokens[pos..pos + n], &[1, n as i32]);
            let mut cache = model.make_caches();
            model.prepare_sequence_state(id);
            let logits = model
                .try_forward_last_logits_with_sequence_id(&input, Some(id), &mut cache, None, n - 1)
                .map_err(|e| anyhow!(e))?;
            eval(&logits);
            caches.push(cache);
        }
    }
    let first = start.elapsed().as_secs_f64() * 1e3;
    {
        let _phase = fp4_runtime::enter(InferencePhase::Decode);
        for step in 0..k - 1 {
            let row: Vec<_> = (0..b).map(|r| tokens[r % window + n + step]).collect();
            let input = from_slice_i32(&row, &[b as i32, 1]);
            let logits = if b == 1 {
                model.forward_with_sequence_id(&input, Some(ids[0]), &mut caches[0], None)
            } else {
                let mut refs: Vec<_> = caches.iter_mut().map(Vec::as_mut_slice).collect();
                model.forward_batched_with_ids(&input, Some(&ids), &mut refs, None)
            };
            eval(&logits);
        }
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    let peak = memory::peak_memory();
    for id in ids {
        model.release_sequence_state_by_id(id);
    }
    Ok((elapsed, first, peak))
}

pub(super) fn time(
    model: &LoadedModel,
    tokens: &[i32],
    plan: &PrecisionPlan,
    c: Option<&PrecisionCandidate>,
) -> Result<TimingMeasurement> {
    let w = plan.workload;
    let repeats = plan.requests.div_ceil(w.concurrency).max(3);
    let bench = || -> Result<TimingMeasurement> {
        sample(model, tokens, w)?;
        let mut totals = vec![];
        let mut firsts = vec![];
        let mut subsequent = vec![];
        let mut peak = 0;
        for _ in 0..repeats {
            let (total, first, bytes) = sample(model, tokens, w)?;
            totals.push(total);
            firsts.push(first);
            subsequent.push((total - first) / f64::from(w.output_len.saturating_sub(1).max(1)));
            peak = peak.max(bytes);
        }
        let total_ms = median(&totals).context("invalid timings")?;
        ensure!(
            total_ms > 0.0 && peak > 0,
            "missing timing or allocator peak"
        );
        Ok(TimingMeasurement {
            workload: w,
            repeats,
            total_ms,
            ttft_ms: median(&firsts).context("missing prefill")?,
            tpot_ms: median(&subsequent).context("missing decode")?,
            output_tok_s: 1e3 * f64::from(w.concurrency) * f64::from(w.output_len) / total_ms,
            relative_spread: median_absolute_deviation(&totals, total_ms)
                .context("missing spread")?
                / total_ms,
            peak_memory_bytes: Some(peak),
        })
    };
    match c {
        Some(c) => fp4_runtime::with_candidate(c, bench),
        None => bench(),
    }
}
