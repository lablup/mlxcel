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

//! A closed-loop continuous-batching run of a request file through any
//! RNGD plugin: the host's whole part of serving, without HTTP.
//!
//! ```text
//! plugin_serve <plugin.so> <checkpoint> <chip> <requests> <concurrency> <eos ids> <output>
//! ```
//!
//! `requests` holds a request a line, `<id> <max tokens> <prompt ids, comma
//! separated>`. At most `concurrency` run at once, each admitted when one
//! before it ends. Every step is one call: a row for each decoding sequence,
//! its token the one the last call left on the device, then prompt chunks of
//! the sequences still prefilling, oldest first, while the call's rows and
//! prompt slots last. A sequence ends at an `eos` token or its token limit and
//! returns its blocks. `output` gets `<id> <ms to first token> <ms in all>
//! <generated ids>` a line; the summary goes to stdout.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use mlxcel_rngd::{Call, Keep, LoadOptions, Placement, Plugin, Request, Tokens};

struct Job {
    id: String,
    max_tokens: usize,
    prompt: Vec<i32>,
}

struct Running {
    job: Job,
    blocks: Vec<u32>,
    /// Positions the blocks hold.
    cached: usize,
    /// The row of the last call that holds this sequence's newest token.
    row: Option<u64>,
    generated: Vec<i32>,
    admitted: Instant,
    first: Option<f64>,
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [plugin, checkpoint, chip, requests, concurrency, eos, output] = arguments.as_slice()
    else {
        return Err("usage: plugin_serve <plugin> <checkpoint> <chip> <requests> <concurrency> <eos ids> <output>".into());
    };
    let concurrency: usize = concurrency.parse()?;
    let eos: Vec<i32> = eos.split(',').map(str::parse).collect::<Result<_, _>>()?;
    let mut queue = VecDeque::new();
    for line in std::fs::read_to_string(requests)?.lines() {
        let mut fields = line.split_whitespace();
        let (Some(id), Some(max_tokens), Some(prompt)) =
            (fields.next(), fields.next(), fields.next())
        else {
            return Err(
                format!("a request line holds an id, a token limit and IDs: {line}").into(),
            );
        };
        queue.push_back(Job {
            id: id.into(),
            max_tokens: max_tokens.parse()?,
            prompt: prompt
                .split(',')
                .map(str::parse)
                .collect::<Result<_, _>>()?,
        });
    }
    let total = queue.len();

    let plugin = Plugin::load(Path::new(plugin))?;
    let device = plugin.open(&Placement::chips([chip.parse::<u32>()?]))?;
    // `MLXR_BATCH_INVARIANT=1` loads a model whose rows do not depend on their batch.
    let options = LoadOptions {
        batch_invariant: std::env::var("MLXR_BATCH_INVARIANT").is_ok_and(|value| value == "1"),
        ..LoadOptions::new(checkpoint)
    };
    let model = device.load(&options)?;
    let limits = model.limits().clone();
    if model.groups().len() != 1 || !plugin.capabilities().device_tokens() {
        return Err("this example serves one cache group with tokens kept on the device".into());
    }
    let block = model.pools()[model.groups()[0].pool as usize].block_tokens as usize;
    let rows = limits.rows as usize;
    let slots = limits
        .prompt_slots
        .map_or(usize::MAX, |slots| slots as usize);
    let need = |job: &Job| (job.prompt.len() + job.max_tokens).div_ceil(block);
    let most = queue.iter().map(need).max().unwrap_or(1);
    let cache = model.cache((concurrency * most) as u64)?;
    let mut free: Vec<u32> = (0..(concurrency * most) as u32).rev().collect();

    let started = Instant::now();
    let mut running: Vec<Running> = Vec::new();
    let mut previous: Option<Call> = None;
    let mut report = String::new();
    let (mut firsts, mut totals, mut gaps) = (Vec::new(), Vec::new(), Vec::new());
    let (mut steps, mut tokens_out, mut prefilled) = (0usize, 0usize, 0usize);
    while !queue.is_empty() || !running.is_empty() {
        while running.len() < concurrency
            && let Some(job) = queue.pop_front()
        {
            if job.prompt.is_empty() || (job.prompt.len() + job.max_tokens) as u64 > limits.window {
                return Err(format!("request {} does not fit the model's window", job.id).into());
            }
            let blocks = free.split_off(free.len() - need(&job));
            running.push(Running {
                job,
                blocks,
                cached: 0,
                row: None,
                generated: Vec::new(),
                admitted: Instant::now(),
                first: None,
            });
        }

        // Plan the step: (sequence, rows it appends), decode rows first.
        let mut plan: Vec<(usize, usize)> = Vec::new();
        let mut budget = rows;
        for (index, sequence) in running.iter().enumerate() {
            if sequence.row.is_some() && budget > 0 {
                plan.push((index, 1));
                budget -= 1;
            }
        }
        let mut prompts = 0;
        for (index, sequence) in running.iter().enumerate() {
            if sequence.row.is_none() && budget > 0 && prompts < slots {
                let chunk = (sequence.job.prompt.len() - sequence.cached).min(budget);
                plan.push((index, chunk));
                budget -= chunk;
                prompts += 1;
            }
        }
        let lists: Vec<[&[u32]; 1]> = plan
            .iter()
            .map(|&(index, _)| [running[index].blocks.as_slice()])
            .collect();
        let calls: Vec<Request> = plan
            .iter()
            .zip(&lists)
            .map(|(&(index, chunk), blocks)| {
                let sequence = &running[index];
                let (tokens, keep) = match (sequence.row, &previous) {
                    (Some(row), Some(source)) => (
                        Tokens::Call {
                            source,
                            offset: row,
                            rows: 1,
                        },
                        Keep::Last,
                    ),
                    _ => {
                        let ends = sequence.cached + chunk == sequence.job.prompt.len();
                        let ids = &sequence.job.prompt[sequence.cached..sequence.cached + chunk];
                        (
                            Tokens::Host(ids),
                            if ends { Keep::Last } else { Keep::None },
                        )
                    }
                };
                Request {
                    blocks,
                    cached: sequence.cached as u64,
                    tokens,
                    keep,
                    adapter: None,
                }
            })
            .collect();
        let call = model.forward(&cache, &calls, &[])?;
        let kept = call.tokens()?;
        drop(calls);
        steps += 1;

        // Give each kept row to its sequence; a sequence that ended leaves the batch.
        let mut row = 0u64;
        let mut ended = Vec::new();
        for &(index, chunk) in &plan {
            let sequence = &mut running[index];
            let decoding = sequence.row.is_some();
            sequence.cached += chunk;
            if !decoding {
                prefilled += chunk;
                if sequence.cached < sequence.job.prompt.len() {
                    continue;
                }
            }
            let token = kept[row as usize];
            sequence.row = Some(row);
            row += 1;
            sequence.generated.push(token);
            let elapsed = sequence.admitted.elapsed().as_secs_f64() * 1e3;
            sequence.first.get_or_insert(elapsed);
            if eos.contains(&token) || sequence.generated.len() == sequence.job.max_tokens {
                ended.push(index);
            }
        }
        for index in ended.into_iter().rev() {
            let sequence = running.swap_remove(index);
            let elapsed = sequence.admitted.elapsed().as_secs_f64() * 1e3;
            let first = sequence.first.unwrap_or(elapsed);
            let count = sequence.generated.len();
            tokens_out += count;
            firsts.push(first);
            totals.push(elapsed);
            if count > 1 {
                gaps.push((elapsed - first) / (count - 1) as f64);
            }
            let ids: Vec<String> = sequence.generated.iter().map(i32::to_string).collect();
            writeln!(
                report,
                "{} {first:.1} {elapsed:.1} {}",
                sequence.job.id,
                ids.join(",")
            )?;
            free.extend(sequence.blocks);
        }
        previous = Some(call);
    }
    let wall = started.elapsed().as_secs_f64();
    std::fs::write(output, report)?;
    firsts.sort_by(f64::total_cmp);
    totals.sort_by(f64::total_cmp);
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
    println!(
        "concurrency {concurrency:3}: {total} requests in {wall:7.2} s, {steps} calls | prompt tokens {prefilled}, output tokens {tokens_out}, {:7.1} output tokens/s | first token mean {:8.1} p50 {:8.1} p99 {:8.1} ms | per-token mean {:6.2} ms | request mean {:8.1} ms",
        tokens_out as f64 / wall,
        mean(&firsts),
        percentile(&firsts, 0.5),
        percentile(&firsts, 0.99),
        mean(&gaps),
        mean(&totals),
    );
    Ok(())
}
