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

//! What a LongRoPE sequence should do when it crosses
//! `original_max_position_embeddings` (issue #4381).
//!
//! Each arm caches the first `L` tokens, then runs the rest:
//!
//! - `in-place`: short-table cache, long table from position `L`.
//! - `re-encode`: the whole sequence under the long table.
//! - `stay-short`: the short table for everything.
//! - `re-rotate`: the short-table keys rotated to the long table.
//!
//! `nll` scores a text file teacher-forced and prints the mean loss per
//! position range. `gen` continues prompts greedily and prints the text.
//!
//! Usage: longrope_crossing_probe MODEL_DIR nll END TEXT_FILE...
//!        longrope_crossing_probe MODEL_DIR gen NEW_TOKENS PROMPT_FILE...

use anyhow::{Context, Result};
use mlxcel::LanguageModel;
use mlxcel::tokenizer::load_tokenizer;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr, from_slice_f32, from_slice_i32};
use std::path::{Path, PathBuf};

const ARMS: [&str; 4] = ["in-place", "re-encode", "stay-short", "re-rotate"];
const CHUNK: usize = 512;

struct Tables {
    limit: usize,
    dims: i32,
    short: Vec<f32>,
    long: Vec<f32>,
}

fn tables(config: &serde_json::Value) -> Result<Tables> {
    let scaling = &config["rope_scaling"];
    let int = |v: &serde_json::Value| v.as_u64().map(|v| v as usize);
    let hidden = int(&config["hidden_size"]).context("hidden_size")?;
    let heads = int(&config["num_attention_heads"]).context("num_attention_heads")?;
    let base = config["rope_theta"].as_f64().unwrap_or(10000.0);
    let part = config["partial_rotary_factor"].as_f64().unwrap_or(1.0);
    let dims = ((hidden / heads) as f64 * part) as usize;
    let divisors = |key: &str| -> Result<Vec<f32>> {
        let factors: Vec<f64> = serde_json::from_value(scaling[key].clone())?;
        Ok(
            mlxcel_core::rope_scaling_math::longrope_divisors(&factors, dims, base)
                .into_iter()
                .map(|f| f as f32)
                .collect(),
        )
    };
    Ok(Tables {
        limit: int(&scaling["original_max_position_embeddings"])
            .or(int(&config["original_max_position_embeddings"]))
            .unwrap_or(4096),
        dims: dims as i32,
        short: divisors("short_factor")?,
        long: divisors("long_factor")?,
    })
}

/// A view of the checkpoint whose short table covers every position.
fn stay_short_view(model_dir: &Path, config: &serde_json::Value, limit: usize) -> Result<PathBuf> {
    let view = std::env::temp_dir().join(format!("longrope-short-{}", std::process::id()));
    std::fs::create_dir_all(&view)?;
    for entry in std::fs::read_dir(model_dir)? {
        let entry = entry?;
        if entry.file_name() != "config.json" {
            std::os::unix::fs::symlink(entry.path().canonicalize()?, view.join(entry.file_name()))?;
        }
    }
    let mut config = config.clone();
    let max = config["max_position_embeddings"].as_u64().context("max")? as usize;
    let scale = mlxcel_core::rope_scaling_math::longrope_default_scale(max, limit);
    config["original_max_position_embeddings"] = serde_json::json!(1 << 30);
    let scaling = &mut config["rope_scaling"];
    scaling["original_max_position_embeddings"] = serde_json::json!(1 << 30);
    for key in ["short_mscale", "long_mscale"] {
        if scaling[key].is_null() {
            scaling[key] = serde_json::json!(scale);
        }
    }
    std::fs::write(view.join("config.json"), serde_json::to_string(&config)?)?;
    Ok(view)
}

fn forward(
    model: &dyn LanguageModel,
    tokens: &[i32],
    caches: &mut [KVCache],
) -> UniquePtr<MlxArray> {
    let logits = model.forward(
        &from_slice_i32(tokens, &[1, tokens.len() as i32]),
        caches,
        None,
    );
    mlxcel_core::eval(&logits);
    logits
}

/// Undo the short rotation of the cached keys and apply the long one.
fn re_rotate(caches: &mut [KVCache], tables: &Tables) {
    let inverse: Vec<f32> = tables.short.iter().map(|f| -f).collect();
    let n = tables.short.len() as i32;
    let (inverse, long) = (
        from_slice_f32(&inverse, &[n]),
        from_slice_f32(&tables.long, &[n]),
    );
    for cache in caches {
        let keys = cache.keys.as_ref().expect("cached keys");
        let dtype = mlxcel_core::array_dtype(keys);
        let wide = mlxcel_core::astype(keys, mlxcel_core::dtype::FLOAT32);
        let plain = mlxcel_core::fast_rope_with_freqs(&wide, tables.dims, false, 1.0, 0, &inverse);
        let turned = mlxcel_core::fast_rope_with_freqs(&plain, tables.dims, false, 1.0, 0, &long);
        let turned = mlxcel_core::astype(&turned, dtype);
        mlxcel_core::eval(&turned);
        cache.keys = Some(turned);
    }
}

/// Feed `tokens` in chunks from the current offset, handing each chunk's
/// logits to `each` with the position of its first row.
fn feed(
    model: &dyn LanguageModel,
    tokens: &[i32],
    from: usize,
    caches: &mut [KVCache],
    mut each: impl FnMut(usize, &MlxArray),
) {
    for (i, chunk) in tokens[from..].chunks(CHUNK).enumerate() {
        each(from + i * CHUNK, &forward(model, chunk, caches));
    }
}

fn token_nll(logits: &MlxArray, targets: &[i32]) -> Vec<f32> {
    let n = targets.len() as i32;
    let shape = mlxcel_core::array_shape(logits);
    let logits = mlxcel_core::slice(logits, &[0, 0, 0], &[1, n, shape[2]]);
    let logits = mlxcel_core::astype(&logits, mlxcel_core::dtype::FLOAT32);
    let lp = mlxcel_core::log_softmax(&logits, -1);
    let picked = mlxcel_core::take_along_axis(&lp, &from_slice_i32(targets, &[1, n, 1]), -1);
    mlxcel_core::utils::array_to_vec_f32(&picked)
        .into_iter()
        .map(|v| -v)
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() > 4, "usage: MODEL_DIR nll|gen N FILE...");
    let dir = Path::new(&args[1]);
    let count: usize = args[3].parse()?;
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let tables = tables(&config)?;
    let limit = tables.limit;
    let view = stay_short_view(dir, &config, limit)?;
    let (switching, _) = mlxcel::load_model(dir)?;
    let (short, _) = mlxcel::load_model(&view)?;
    let tokenizer = load_tokenizer(dir)?;

    for file in &args[4..] {
        let name = Path::new(file)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();
        let text = std::fs::read_to_string(file)?;
        if args[2] == "nll" {
            let ids: Vec<i32> = tokenizer
                .encode(&text, true)?
                .into_iter()
                .take(count + 1)
                .map(|t| t as i32)
                .collect();
            anyhow::ensure!(ids.len() == count + 1, "{file}: {} tokens", ids.len());
            let input = &ids[..count];
            for arm in ARMS {
                let model: &dyn LanguageModel = if arm == "stay-short" {
                    &short
                } else {
                    &switching
                };
                let mut caches = model.make_caches();
                let mut losses = Vec::new();
                let mut each = |at: usize, logits: &MlxArray| {
                    let end = (at + CHUNK).min(count);
                    losses.extend(token_nll(logits, &ids[at + 1..end + 1]));
                };
                if arm == "re-encode" {
                    let _span = mlxcel_core::prefill_span::announce(count as i32);
                    feed(model, input, 0, &mut caches, &mut each);
                } else {
                    feed(model, &input[..limit], 0, &mut caches, &mut each);
                    if arm == "re-rotate" {
                        re_rotate(&mut caches, &tables);
                    }
                    feed(model, input, limit, &mut caches, &mut each);
                }
                let bounds = [
                    0,
                    1024,
                    limit - 512,
                    limit,
                    limit + 64,
                    limit + 256,
                    limit + 1024,
                    limit + 2048,
                    limit + 4096,
                    limit + 8192,
                    limit + 12288,
                ];
                for pair in bounds.windows(2).filter(|p| p[1] <= count) {
                    let part = &losses[pair[0]..pair[1]];
                    let mean = part.iter().map(|&v| f64::from(v)).sum::<f64>() / part.len() as f64;
                    println!("NLL\t{name}\t{arm}\t{}\t{}\t{mean:.4}", pair[0], pair[1]);
                }
                mlxcel_core::clear_memory_cache();
            }
            continue;
        }
        let templated = format!("<|user|>\n{text}<|end|>\n<|assistant|>\n");
        let prompt: Vec<i32> = tokenizer
            .encode(&templated, true)?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let stops = switching.eos_token_ids();
        for arm in ARMS.iter().copied().chain(["long-from-start"]) {
            let model: &dyn LanguageModel = if arm == "stay-short" {
                &short
            } else {
                &switching
            };
            let _span =
                (arm == "long-from-start").then(|| mlxcel_core::prefill_span::announce(i32::MAX));
            let mut tokens = prompt.clone();
            let mut caches = model.make_caches();
            let mut last = None;
            feed(model, &tokens, 0, &mut caches, |_, l| {
                last = Some(mlxcel_core::copy(l))
            });
            let mut logits = last.context("empty prompt")?;
            for _ in 0..count {
                let shape = mlxcel_core::array_shape(&logits);
                let row = mlxcel_core::slice(&logits, &[0, shape[1] - 1, 0], &shape);
                let next = mlxcel_core::item_i32(&mlxcel_core::argmax_last_axis(&row));
                if stops.contains(&next) {
                    break;
                }
                let at = tokens.len();
                tokens.push(next);
                if at == limit && arm == "re-encode" {
                    let _span = mlxcel_core::prefill_span::announce(tokens.len() as i32);
                    caches = model.make_caches();
                    feed(model, &tokens, 0, &mut caches, |_, l| {
                        logits = mlxcel_core::copy(l)
                    });
                    continue;
                }
                if at == limit && arm == "re-rotate" {
                    re_rotate(&mut caches, &tables);
                }
                logits = forward(model, &[next], &mut caches);
            }
            let ids = |part: &[i32]| part.iter().map(|&t| t as u32).collect::<Vec<_>>();
            let cut = limit.clamp(prompt.len(), tokens.len());
            println!(
                "GEN\t{name}\t{arm}\t{}\t{:?}\t{:?}",
                prompt.len(),
                tokenizer.decode(&ids(&tokens[prompt.len()..cut]), true)?,
                tokenizer.decode(&ids(&tokens[cut..]), true)?
            );
            mlxcel_core::clear_memory_cache();
        }
    }
    std::fs::remove_dir_all(&view)?;
    Ok(())
}
