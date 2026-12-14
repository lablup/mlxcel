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

// Score one corpus row under several ways of splitting its context into
// prefill pieces, to tell a split-dependent result from a carried-state bug.
//
// Usage:
//   split_row_probe MODEL CORPUS ROW END SPLIT...
//
// The sequence is the BOS anchor (when the tokenizer has one) plus corpus
// tokens `[0, max(END, ROW + 1))`; ROW is a corpus index, and the scored
// logit row predicts corpus token `ROW + 1`. Each SPLIT is a `:`-separated
// list of piece widths over that sequence (the last piece takes the rest),
// or `-` for one forward. Each piece runs through the model's cache like a
// chunked prefill. One line per SPLIT: the target's NLL and the top three
// tokens with their logits.
//
// `docs/sensenova-loop-row-2794.md` uses it to show that SenseNova-Loop-9B's
// row 2794 depends on the prefill widths in bf16 and not in float32 (#3961).

use anyhow::{Context, Result, bail};
use mlxcel::LanguageModel;
use mlxcel_core::{MlxArray, array_to_raw_bytes, astype, dtype, eval, from_slice_i32};

fn to_f32(a: &MlxArray) -> Vec<f32> {
    let a = astype(a, dtype::FLOAT32);
    eval(&a);
    array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn widths(spec: &str, total: usize) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = if spec == "-" {
        Vec::new()
    } else {
        spec.split(':')
            .map(|w| w.parse().with_context(|| format!("bad width in {spec}")))
            .collect::<Result<_>>()?
    };
    let used: usize = out.iter().sum();
    if out.contains(&0) || used >= total {
        bail!("split {spec} must leave a non-empty last piece of the {total} tokens");
    }
    out.push(total - used);
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        bail!("usage: split_row_probe MODEL CORPUS ROW END SPLIT...");
    }
    let _runtime = mlxcel::initialize_runtime_checked().map_err(|e| anyhow::anyhow!("{e}"))?;
    let (model, tokenizer) =
        mlxcel::load_model(std::path::Path::new(&args[1])).context("load model")?;
    let text = std::fs::read_to_string(&args[2]).context("read corpus")?;
    let row: usize = args[3].parse().context("ROW")?;
    let end: usize = args[4].parse().context("END")?;
    let ids: Vec<i32> = tokenizer
        .encode(text.as_str(), false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .iter()
        .map(|&t| t as i32)
        .collect();
    if row + 1 >= ids.len() {
        bail!(
            "ROW {row} has no next token in a {}-token corpus",
            ids.len()
        );
    }
    let mut seq: Vec<i32> = tokenizer
        .encode("", true)
        .map(|v| v.into_iter().take(1).map(|t| t as i32).collect())
        .unwrap_or_default();
    let scored = row + seq.len();
    seq.extend_from_slice(&ids[..end.max(row + 1).min(ids.len())]);
    let target = ids[row + 1] as usize;

    for spec in &args[5..] {
        model.reset_runtime_state();
        let mut caches = model.make_caches();
        let mut at = 0;
        let mut hit = None;
        for w in widths(spec, seq.len())? {
            let input = from_slice_i32(&seq[at..at + w], &[1, w as i32]);
            let logits = model.forward(&input, &mut caches, None);
            if (at..at + w).contains(&scored) {
                let vocab = mlxcel_core::array_shape(&logits)[2];
                let o = (scored - at) as i32;
                hit = Some(mlxcel_core::slice(&logits, &[0, o, 0], &[1, o + 1, vocab]));
            }
            eval(&logits);
            at += w;
        }
        let row_logits = hit.context("scored row outside the sequence")?;
        let logp = to_f32(&mlxcel_core::log_softmax(
            &astype(&row_logits, dtype::FLOAT32),
            -1,
        ));
        let raw = to_f32(&row_logits);
        let mut top: Vec<usize> = (0..raw.len()).collect();
        top.select_nth_unstable_by(3, |a, b| raw[*b].total_cmp(&raw[*a]));
        top.truncate(3);
        top.sort_by(|a, b| raw[*b].total_cmp(&raw[*a]));
        let shown: Vec<String> = top.iter().map(|&t| format!("{t}:{:.3}", raw[t])).collect();
        println!(
            "split {spec:>16}  nll {:.4}  top {}",
            -logp[target],
            shown.join(" ")
        );
        mlxcel_core::clear_memory_cache();
    }
    Ok(())
}
