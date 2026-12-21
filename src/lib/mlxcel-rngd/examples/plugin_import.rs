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

//! Decoding on RNGD from keys and values the chip did not compute.
//!
//! ```text
//! plugin_import <plugin.so> <checkpoint dir> <chip> <prompt ids, comma separated> <steps> [<kv file>]
//! ```
//!
//! The reference is the chip's own run: the prompt prefilled and `steps`
//! tokens decoded greedily. Each check then gives another sequence, in other
//! blocks, the keys and values of every prompt position but the last, runs
//! the last prompt token alone, decodes, and compares the tokens:
//!
//! - `read back`: the keys and values read out of the reference's blocks, as
//!   the cache's own BF16 and again as F32.
//! - `file`: those in `<kv file>`, which another runtime computed. The file
//!   is little-endian: `u32` layers, positions and width, then for each layer
//!   its keys and then its values, `positions * width` F32 each. Keys are
//!   as attention reads them, after the positional rotation.
//! - `export`: where the plugin exports the cache as a dma-buf, the bytes
//!   mapped from it against the bytes the plugin reads.
//!
//! Exits with a failure when a `read back` check's tokens differ from the
//! reference. The `file` check reports how many steps agree: another
//! runtime's keys and values are not the chip's to the bit.

use std::path::Path;
use std::time::Instant;

use mlxcel_rngd::{
    Cache, CacheRows, Dtype, GroupKind, Keep, LoadOptions, Model, Output, Placement, Plugin,
    Request, Tokens,
};

type Failure = Box<dyn std::error::Error>;

/// One sequence's blocks of every group, and the model that reads them.
struct Sequence<'a> {
    model: &'a Model,
    cache: &'a Cache,
    lists: Vec<Vec<u32>>,
}

impl Sequence<'_> {
    /// Appends `tokens` after `cached` positions, then decodes greedily until
    /// `steps` tokens are generated. With `forced`, step `i + 1` reads
    /// `forced[i]` in place of the token step `i` generated.
    fn decode(
        &self,
        mut cached: u64,
        tokens: &[i32],
        steps: usize,
        forced: Option<&[i32]>,
    ) -> Result<Vec<i32>, Failure> {
        let blocks: Vec<&[u32]> = self.lists.iter().map(Vec::as_slice).collect();
        let rows = self.model.limits().rows as usize;
        let mut generated = Vec::new();
        let chunks: Vec<&[i32]> = tokens.chunks(rows).collect();
        for (index, chunk) in chunks.iter().enumerate() {
            let last = index + 1 == chunks.len();
            let request = Request {
                blocks: &blocks,
                cached,
                tokens: Tokens::Host(chunk),
                keep: if last { Keep::Last } else { Keep::None },
                adapter: None,
            };
            let call = self.model.forward(self.cache, &[request], &[])?;
            cached += chunk.len() as u64;
            if last {
                generated = call.tokens()?;
            }
        }
        while generated.len() < steps {
            let previous = match forced {
                Some(forced) => [forced[generated.len() - 1]],
                None => [*generated.last().ok_or("the call kept no row")?],
            };
            let request = Request {
                blocks: &blocks,
                cached,
                tokens: Tokens::Host(&previous),
                keep: Keep::Last,
                adapter: None,
            };
            generated.extend(self.model.forward(self.cache, &[request], &[])?.tokens()?);
            cached += 1;
        }
        Ok(generated)
    }

    /// The first `positions` positions of every paged layer, group by group.
    fn rows(&self, positions: u64) -> Vec<CacheRows<'_>> {
        let mut rows = Vec::new();
        for (index, group) in self.model.groups().iter().enumerate() {
            let pool = self.model.pools()[group.pool as usize];
            for layer in 0..group.layers.end - group.layers.start {
                rows.push(CacheRows {
                    group: index as u32,
                    layer,
                    blocks: &self.lists[index],
                    positions,
                    width: pool.block_bytes / pool.block_tokens / 4,
                });
            }
        }
        rows
    }
}

/// Every layer's keys and values as bytes of one dtype.
type Arrays = Vec<(Vec<u8>, Vec<u8>)>;

fn read(sequence: &Sequence<'_>, positions: u64, dtype: Dtype) -> Result<Arrays, Failure> {
    let rows = sequence.rows(positions);
    let mut arrays: Arrays = rows
        .iter()
        .map(|entry| {
            let bytes = (entry.positions * entry.width) as usize * dtype.bytes();
            (vec![0; bytes], vec![0; bytes])
        })
        .collect();
    let mut entries: Vec<_> = rows
        .iter()
        .zip(&mut arrays)
        .map(|(entry, (keys, values))| (*entry, keys.as_mut_slice(), values.as_mut_slice()))
        .collect();
    sequence.cache.read(dtype, &mut entries)?;
    Ok(arrays)
}

/// Imports `arrays` into `sequence` and returns megabytes a second of cache
/// written.
fn import(
    sequence: &Sequence<'_>,
    positions: u64,
    dtype: Dtype,
    arrays: &Arrays,
) -> Result<f64, Failure> {
    let rows = sequence.rows(positions);
    if rows.len() != arrays.len() {
        return Err(format!("{} layers for a cache of {}", arrays.len(), rows.len()).into());
    }
    let entries: Vec<_> = rows
        .iter()
        .zip(arrays)
        .map(|(entry, (keys, values))| (*entry, keys.as_slice(), values.as_slice()))
        .collect();
    let written: u64 = rows
        .iter()
        .map(|entry| entry.positions * entry.width * 4)
        .sum();
    let started = Instant::now();
    sequence.cache.import(dtype, &entries)?;
    Ok(written as f64 / 1e6 / started.elapsed().as_secs_f64())
}

/// The layers of a file of keys and values, as F32 bytes.
fn file(path: &str) -> Result<(u64, Arrays), Failure> {
    let bytes = std::fs::read(path)?;
    let word = |index: usize| -> Result<usize, Failure> {
        let raw = bytes.get(index * 4..index * 4 + 4).ok_or("a short file")?;
        Ok(u32::from_le_bytes(raw.try_into()?) as usize)
    };
    let (layers, positions, width) = (word(0)?, word(1)?, word(2)?);
    let array = positions * width * 4;
    if bytes.len() != 12 + layers * 2 * array {
        return Err("the file holds other bytes than its header names".into());
    }
    let arrays = (0..layers)
        .map(|layer| {
            let keys = 12 + layer * 2 * array;
            (
                bytes[keys..keys + array].to_vec(),
                bytes[keys + array..keys + 2 * array].to_vec(),
            )
        })
        .collect();
    Ok((positions as u64, arrays))
}

/// The largest difference between two arrays of F32 bytes, and the largest
/// magnitude of the first.
fn distance(first: &[u8], second: &[u8]) -> (f32, f32) {
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|raw| f32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]))
            .collect()
    };
    let (first, second) = (floats(first), floats(second));
    let apart = first.iter().zip(&second).map(|(a, b)| (a - b).abs());
    (
        apart.fold(0.0, f32::max),
        first.iter().map(|value| value.abs()).fold(0.0, f32::max),
    )
}

/// Compares the bytes a dma-buf of group 0 maps for a block with `expected`,
/// the block's bytes as the plugin reads them.
#[cfg(unix)]
fn mapped(cache: &Cache, block: u64, page: usize, expected: &[u8]) -> Result<String, Failure> {
    let region = cache.export(0, 0)?;
    let Some(dmabuf) = region.dmabuf else {
        return Ok("the plugin exports no dma-buf".into());
    };
    let summary = format!(
        "dma-buf of {} bytes, {} layers of {} bytes from byte {}",
        region.length, region.layers, region.layer_bytes, region.offset
    );
    // SAFETY: maps the descriptor the plugin returned, for its length, and
    // unmaps and closes it once below.
    let verdict = unsafe {
        let map = libc::mmap(
            std::ptr::null_mut(),
            region.length as usize,
            libc::PROT_READ,
            libc::MAP_SHARED,
            dmabuf,
            0,
        );
        let verdict = if map == libc::MAP_FAILED {
            format!("not mappable ({})", std::io::Error::last_os_error())
        } else {
            let start = (region.offset + block * page as u64) as usize;
            let bytes = std::slice::from_raw_parts(map.cast::<u8>().add(start), expected.len());
            let same = bytes == expected;
            libc::munmap(map, region.length as usize);
            if same {
                "mapped bytes equal the block's".into()
            } else {
                return Err(format!("{summary}: mapped bytes differ from the block's").into());
            }
        };
        libc::close(dmabuf);
        verdict
    };
    Ok(format!("{summary}; {verdict}"))
}

fn main() -> Result<(), Failure> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (plugin, checkpoint, chip, prompt, steps, kv) = match arguments.as_slice() {
        [plugin, checkpoint, chip, prompt, steps] => {
            (plugin, checkpoint, chip, prompt, steps, None)
        }
        [plugin, checkpoint, chip, prompt, steps, kv] => {
            (plugin, checkpoint, chip, prompt, steps, Some(kv))
        }
        _ => {
            return Err(
                "usage: plugin_import <plugin> <checkpoint> <chip> <ids> <steps> [<kv file>]"
                    .into(),
            );
        }
    };
    let prompt: Vec<i32> = prompt
        .split(',')
        .map(|id| id.trim().parse())
        .collect::<Result<_, _>>()?;
    let steps: usize = steps.parse()?;
    if prompt.len() < 2 || steps == 0 {
        return Err("a prompt of two tokens or more, and a step or more".into());
    }

    let plugin = Plugin::load(Path::new(plugin))?;
    if !plugin.capabilities().cache_import() {
        return Err(format!("{} imports no cache", plugin.name()).into());
    }
    let device = plugin.open(&Placement::chips([chip.parse::<u32>()?]))?;
    let model = device.load(&LoadOptions::new(checkpoint))?;
    let limits = model.limits();
    let positions = (prompt.len() + steps) as u64;
    if limits.output != Output::Tokens || positions > limits.window {
        return Err("the model returns greedy tokens within its window".into());
    }
    if model
        .groups()
        .iter()
        .any(|group| group.kind != GroupKind::Paged)
    {
        return Err("this example moves paged cache groups only".into());
    }

    // Four sequences of `each` blocks a group. The first takes its blocks in
    // order; the others take theirs from the top down, so that no two of a
    // sequence's blocks are one run.
    let each = model
        .pools()
        .iter()
        .map(|pool| positions.div_ceil(pool.block_tokens) as u32)
        .max()
        .unwrap_or(1);
    let cache = model.cache(u64::from(each) * 4)?;
    let sequence = |index: u32| Sequence {
        model: &model,
        cache: &cache,
        lists: model
            .groups()
            .iter()
            .map(|_| {
                let blocks = index * each..(index + 1) * each;
                if index == 0 {
                    blocks.collect()
                } else {
                    blocks.rev().collect()
                }
            })
            .collect(),
    };

    let reference = sequence(0);
    let expected = reference.decode(0, &prompt, steps, None)?;
    let line: Vec<String> = expected.iter().map(i32::to_string).collect();
    println!("reference: {}", line.join(","));

    // Every prompt position but the last, whose token the checks run again.
    let kept = prompt.len() as u64 - 1;
    let (&last, _) = prompt.split_last().ok_or("an empty prompt")?;
    let own = read(&reference, kept, Dtype::F32)?;
    let mut failed = false;
    let mut check = |name: &str, tokens: Vec<i32>, rate: f64| {
        let same = tokens == expected;
        failed |= !same;
        let first = tokens.iter().zip(&expected).position(|(a, b)| a != b);
        println!(
            "{name}: {} ({rate:.0} MB/s imported{})",
            if same {
                "tokens equal the reference"
            } else {
                "TOKENS DIFFER"
            },
            first.map_or(String::new(), |at| format!(", first at step {at}"))
        );
    };

    let target = sequence(1);
    let rate = import(
        &target,
        kept,
        Dtype::Bf16,
        &read(&reference, kept, Dtype::Bf16)?,
    )?;
    check(
        "read back as BF16",
        target.decode(kept, &[last], steps, None)?,
        rate,
    );
    let target = sequence(2);
    let rate = import(&target, kept, Dtype::F32, &own)?;
    check(
        "read back as F32",
        target.decode(kept, &[last], steps, None)?,
        rate,
    );

    if let Some(path) = kv {
        let (held, arrays) = file(path)?;
        if held < kept {
            return Err(format!("the file holds {held} positions of the {kept} needed").into());
        }
        // The file may hold the whole prompt; the checks take all but its last position.
        let width = (own[0].0.len() as u64 / kept) as usize;
        let cut: Arrays = arrays
            .into_iter()
            .map(|(keys, values)| {
                let bytes = kept as usize * width;
                (keys[..bytes].to_vec(), values[..bytes].to_vec())
            })
            .collect();
        for (layer, ((keys, values), (own_keys, own_values))) in cut.iter().zip(&own).enumerate() {
            let (key, key_scale) = distance(keys, own_keys);
            let (value, value_scale) = distance(values, own_values);
            if layer == 0 || layer + 1 == own.len() {
                println!(
                    "file, layer {layer}: keys differ from the chip's by at most {key:.4} of {key_scale:.2}, values by {value:.4} of {value_scale:.2}"
                );
            }
        }
        // Another runtime's keys and values are not the chip's to the bit, so
        // a step whose two best tokens are close may choose the other. Each
        // step therefore reads the reference's token, and the steps that
        // agree are counted.
        let target = sequence(3);
        let rate = import(&target, kept, Dtype::F32, &cut)?;
        let tokens = target.decode(kept, &[last], steps, Some(&expected))?;
        let apart: Vec<String> = (tokens.iter().zip(&expected).enumerate())
            .filter(|(_, (token, reference))| token != reference)
            .map(|(step, (token, reference))| format!("step {step}: {token} for {reference}"))
            .collect();
        println!(
            "file: {} of {steps} steps equal the reference, each reading the reference's token ({rate:.0} MB/s imported){}{}",
            steps - apart.len(),
            if apart.is_empty() { "" } else { "; " },
            apart.join(", ")
        );
    }

    #[cfg(unix)]
    if plugin.capabilities().cache_export() {
        // Block 0 of the first layer of group 0, which the reference wrote.
        let pool = model.pools()[model.groups()[0].pool as usize];
        let entry = CacheRows {
            group: 0,
            layer: 0,
            blocks: &[0],
            positions: pool.block_tokens.min(kept),
            width: pool.block_bytes / pool.block_tokens / 4,
        };
        let half = (entry.positions * entry.width * 2) as usize;
        let (mut keys, mut values) = (vec![0; half], vec![0; half]);
        cache.read(Dtype::Bf16, &mut [(entry, &mut keys, &mut values)])?;
        // A page holds each position's key and then its value.
        let line = entry.width as usize * 2;
        let page: Vec<u8> = keys
            .chunks_exact(line)
            .zip(values.chunks_exact(line))
            .flat_map(|(key, value)| [key, value].concat())
            .collect();
        device.synchronize()?;
        println!(
            "export: {}",
            mapped(&cache, 0, pool.block_bytes as usize, &page)?
        );
    }

    if failed {
        return Err("a check's tokens differ from the reference".into());
    }
    Ok(())
}
