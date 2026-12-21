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

//! Greedy generation through the RNGD plugin, on token IDs.
//!
//! ```text
//! plugin_generate <plugin.so> <checkpoint dir> <chip> <prompt ids, comma separated> <steps>
//! ```
//!
//! The host's part of a call, in its smallest form: one sequence, its blocks
//! assigned in order, the prompt prefilled in chunks of the model's row limit,
//! then one row a step. Where the plugin keeps tokens on the device, each
//! step's token is the previous call's output, and the host reads tokens only
//! to print them. Prints the generated IDs as one comma-separated line.

use std::path::Path;
use std::time::Instant;

use mlxcel_rngd::{Call, Keep, LoadOptions, Output, Placement, Plugin, Request, Tokens};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [plugin, checkpoint, chip, prompt, steps] = arguments.as_slice() else {
        return Err("usage: plugin_generate <plugin> <checkpoint> <chip> <ids> <steps>".into());
    };
    let prompt: Vec<i32> = prompt
        .split(',')
        .map(|id| id.trim().parse())
        .collect::<Result<_, _>>()?;
    let steps: usize = steps.parse()?;

    let plugin = Plugin::load(Path::new(plugin))?;
    eprintln!(
        "plugin {} {} ({:?})",
        plugin.name(),
        plugin.version(),
        plugin.capabilities()
    );
    let options = LoadOptions::new(checkpoint);
    let summary = plugin.inspect(&options)?;
    eprintln!("inspected: {summary:?}");
    if summary.chips != 1 {
        return Err(format!(
            "the model needs {} chips; this example opens one",
            summary.chips
        )
        .into());
    }

    let started = Instant::now();
    let device = plugin.open(&Placement::chips([chip.parse::<u32>()?]))?;
    let model = device.load(&options)?;
    let limits = model.limits();
    eprintln!(
        "loaded in {:.1} s: {limits:?}",
        started.elapsed().as_secs_f64()
    );
    eprintln!("pools {:?}, groups {:?}", model.pools(), model.groups());
    if limits.output != Output::Tokens {
        return Err("this example decodes greedily from token outputs".into());
    }
    let positions = prompt.len() + steps;
    if prompt.is_empty() || positions as u64 > limits.window {
        return Err(format!("1 to {} positions fit the model's window", limits.window).into());
    }

    // One sequence: every group takes blocks 0, 1, ... of its own pool.
    let lists: Vec<Vec<u32>> = model
        .groups()
        .iter()
        .map(|group| {
            let block = model.pools()[group.pool as usize].block_tokens;
            (0..(positions as u64).div_ceil(block) as u32).collect()
        })
        .collect();
    let blocks: Vec<&[u32]> = lists.iter().map(Vec::as_slice).collect();
    let needed = lists.iter().map(Vec::len).max().unwrap_or(1) as u64;
    eprintln!(
        "cache: {needed} of {} blocks that fit",
        model.cache_capacity()?
    );
    let cache = model.cache(needed)?;

    // Prefill in chunks of the row limit; only the last chunk keeps a row.
    let started = Instant::now();
    let chunks: Vec<&[i32]> = prompt.chunks(limits.rows as usize).collect();
    let mut cached = 0u64;
    let mut last: Option<Call> = None;
    for (index, chunk) in chunks.iter().enumerate() {
        let keep = if index + 1 == chunks.len() {
            Keep::Last
        } else {
            Keep::None
        };
        let request = Request {
            blocks: &blocks,
            cached,
            tokens: Tokens::Host(chunk),
            keep,
            adapter: None,
        };
        last = Some(model.forward(&cache, &[request], &[])?);
        cached += chunk.len() as u64;
    }
    let mut call = last.expect("a prompt has a chunk");
    let mut generated = call.tokens()?;
    eprintln!(
        "prefill of {} tokens: {:.1} ms",
        prompt.len(),
        started.elapsed().as_secs_f64() * 1e3
    );

    let on_device = plugin.capabilities().device_tokens();
    let started = Instant::now();
    for _ in 1..steps {
        let previous = [*generated.last().expect("a kept row")];
        let tokens = if on_device {
            Tokens::Call {
                source: &call,
                offset: 0,
                rows: 1,
            }
        } else {
            Tokens::Host(&previous)
        };
        let request = Request {
            blocks: &blocks,
            cached,
            tokens,
            keep: Keep::Last,
            adapter: None,
        };
        let next = model.forward(&cache, &[request], &[])?;
        cached += 1;
        generated.extend(next.tokens()?);
        call = next;
    }
    device.synchronize()?;
    if steps > 1 {
        let each = started.elapsed().as_secs_f64() * 1e3 / (steps - 1) as f64;
        eprintln!(
            "decode: {each:.2} ms a token over {} steps, tokens {}",
            steps - 1,
            if on_device {
                "kept on the device"
            } else {
                "sent from the host"
            }
        );
    }
    let line: Vec<String> = generated.iter().map(i32::to_string).collect();
    println!("{}", line.join(","));
    Ok(())
}
