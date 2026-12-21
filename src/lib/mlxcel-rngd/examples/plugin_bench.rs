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

//! Batched greedy decoding through the RNGD plugin, timed.
//!
//! ```text
//! plugin_bench <plugin.so> <checkpoint dir> <chip> <prompt ids> <prompt length> <steps> <streams,...>
//! ```
//!
//! For each stream count, that many sequences of the same prompt (the given
//! IDs repeated to `prompt length`) are prefilled together and decoded one
//! row each a step, every token read back each step as a streaming server
//! reads it. Prints the time to the first tokens, the time of a step split
//! into submitting the call and reading its tokens, and tokens a second.

use std::path::Path;
use std::time::Instant;

use mlxcel_rngd::{Call, Keep, LoadOptions, Placement, Plugin, Request, Tokens};

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [plugin, checkpoint, chip, ids, length, steps, streams] = arguments.as_slice() else {
        return Err(
            "usage: plugin_bench <plugin> <checkpoint> <chip> <ids> <length> <steps> <streams,...>"
                .into(),
        );
    };
    let ids: Vec<i32> = ids.split(',').map(str::parse).collect::<Result<_, _>>()?;
    let (length, steps): (usize, usize) = (length.parse()?, steps.parse()?);
    let prompt: Vec<i32> = ids.iter().copied().cycle().take(length).collect();

    let plugin = Plugin::load(Path::new(plugin))?;
    let device = plugin.open(&Placement::chips([chip.parse::<u32>()?]))?;
    let model = device.load(&LoadOptions::new(checkpoint))?;
    let limits = model.limits().clone();
    let block = model.pools()[model.groups()[0].pool as usize].block_tokens as usize;
    let per_stream = (length + steps).div_ceil(block);
    let on_device = plugin.capabilities().device_tokens();
    println!(
        "{} {}: rows a call {}, prompt slots {:?}, tokens {}",
        plugin.name(),
        plugin.version(),
        limits.rows,
        limits.prompt_slots,
        if on_device {
            "kept on the device"
        } else {
            "sent from the host"
        }
    );

    for streams in streams.split(',').map(str::parse::<usize>) {
        let streams = streams?;
        let cache = model.cache((streams * per_stream) as u64)?;
        let lists: Vec<Vec<u32>> = (0..streams)
            .map(|stream| {
                ((stream * per_stream) as u32..((stream + 1) * per_stream) as u32).collect()
            })
            .collect();
        let blocks: Vec<[&[u32]; 1]> = lists.iter().map(|list| [list.as_slice()]).collect();

        // Two rounds: the first warms the device and the host paths up.
        for round in 0..2 {
            let started = Instant::now();
            // Prefill: each stream's prompt in chunks of what a call takes, streams sharing a
            // call while its rows and prompt slots last.
            let slots = limits
                .prompt_slots
                .map_or(streams, |slots| slots as usize)
                .max(1);
            let share = (limits.rows as usize / slots.min(streams)).max(1);
            let mut firsts: Vec<i32> = Vec::new();
            let mut last: Vec<Call> = Vec::new();
            for group in (0..streams).collect::<Vec<_>>().chunks(slots) {
                let mut cached = 0;
                while cached < length {
                    let rows = share.min(length - cached);
                    let keep = if cached + rows == length {
                        Keep::Last
                    } else {
                        Keep::None
                    };
                    let requests: Vec<Request> = group
                        .iter()
                        .map(|&stream| Request {
                            blocks: &blocks[stream],
                            cached: cached as u64,
                            tokens: Tokens::Host(&prompt[cached..cached + rows]),
                            keep,
                            adapter: None,
                        })
                        .collect();
                    let call = model.forward(&cache, &requests, &[])?;
                    cached += rows;
                    if cached == length {
                        firsts.extend(call.tokens()?);
                        last.push(call);
                    }
                }
            }
            let first_tokens = started.elapsed().as_secs_f64() * 1e3;

            // Decode: one row a stream a step, in calls of the row limit.
            let (mut submit, mut read, mut step_times) = (Vec::new(), Vec::new(), Vec::new());
            // Where each stream's last token lies: a call and its row.
            let mut sources: Vec<(usize, u64)> = Vec::new();
            let mut calls: Vec<Call> = last;
            for (call, group) in (0..streams).collect::<Vec<_>>().chunks(slots).enumerate() {
                sources.extend((0..group.len() as u64).map(|row| (call, row)));
            }
            let mut tokens = firsts;
            let decode_started = Instant::now();
            for step in 1..steps {
                let step_started = Instant::now();
                let position = (length + step - 1) as u64;
                let mut next_calls = Vec::new();
                let mut next_sources = Vec::with_capacity(streams);
                for group in (0..streams)
                    .collect::<Vec<_>>()
                    .chunks(limits.rows as usize)
                {
                    let single: Vec<[i32; 1]> =
                        group.iter().map(|&stream| [tokens[stream]]).collect();
                    let requests: Vec<Request> = group
                        .iter()
                        .enumerate()
                        .map(|(at, &stream)| Request {
                            blocks: &blocks[stream],
                            cached: position,
                            tokens: if on_device {
                                let (call, row) = sources[stream];
                                Tokens::Call {
                                    source: &calls[call],
                                    offset: row,
                                    rows: 1,
                                }
                            } else {
                                Tokens::Host(&single[at])
                            },
                            keep: Keep::Last,
                            adapter: None,
                        })
                        .collect();
                    let call = model.forward(&cache, &requests, &[])?;
                    for at in 0..group.len() {
                        next_sources.push((next_calls.len(), at as u64));
                    }
                    next_calls.push(call);
                }
                let submitted = step_started.elapsed().as_secs_f64() * 1e3;
                let mut read_tokens = Vec::with_capacity(streams);
                for call in &next_calls {
                    read_tokens.extend(call.tokens()?);
                }
                let total = step_started.elapsed().as_secs_f64() * 1e3;
                submit.push(submitted);
                read.push(total - submitted);
                step_times.push(total);
                tokens = read_tokens;
                calls = next_calls;
                sources = next_sources;
            }
            let decode = decode_started.elapsed().as_secs_f64();
            if round == 1 {
                println!(
                    "streams {streams:4} prompt {length:5}: first tokens {first_tokens:8.1} ms | step median {:7.2} ms (submit {:6.2}, read {:6.2}), mean {:7.2} ms | {:8.1} tokens/s",
                    median(&mut step_times.clone()),
                    median(&mut submit),
                    median(&mut read),
                    decode * 1e3 / (steps - 1) as f64,
                    (streams * (steps - 1)) as f64 / decode,
                );
            }
        }
    }
    Ok(())
}
