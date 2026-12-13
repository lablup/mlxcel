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

//! Decode latents with the ACE-Music audio decoder, report time and memory, and
//! compare the PCM with a reference.
//!
//! ```bash
//! cargo run --release --example ace_music_decoder -- <decoder-dir> \
//!     <latents.safetensors> [reference.safetensors ...]
//! ```
//!
//! The latents file holds `latent` (`[frames, 128]`), a reference file holds
//! `pcm` (`[samples, 2]`, f32).

use std::path::Path;
use std::time::Instant;

use mlxcel::musicgen::ace_music::decoder::AceMusicDecoder;
use mlxcel_core::memory;
use mlxcel_core::weights::load_safetensors;

const MB: f64 = 1e6;

fn mb(bytes: u64) -> f64 {
    bytes as f64 / MB
}

/// Error and signal-to-noise ratio of `pcm` against the reference file.
fn compare(pcm: &[f32], path: &str) -> Result<(), String> {
    let mut tensors = load_safetensors(Path::new(path))?;
    let reference = tensors.remove("pcm").ok_or("reference has no `pcm`")?;
    let bytes = mlxcel_core::try_array_to_raw_bytes(&reference).map_err(|e| e.to_string())?;
    let reference: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if reference.len() != pcm.len() {
        return Err(format!(
            "reference has {} samples, decoded {}",
            reference.len(),
            pcm.len()
        ));
    }
    let (mut max, mut noise, mut signal) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in pcm.iter().zip(&reference) {
        let (a, b) = (f64::from(a), f64::from(b));
        max = max.max((a - b).abs());
        noise += (a - b).powi(2);
        signal += b * b;
    }
    let rms = (noise / pcm.len() as f64).sqrt();
    let snr = 10.0 * (signal / noise).log10();
    println!("vs {path}: max_abs={max:.3e} rms={rms:.3e} snr_db={snr:.2}");
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [decoder_dir, latents, references @ ..] = args.as_slice() else {
        return Err("usage: ace_music_decoder <decoder-dir> <latents> [reference ...]".into());
    };
    let start = Instant::now();
    let decoder = AceMusicDecoder::load(Path::new(decoder_dir))?;
    println!(
        "load: {:.3} s, weights {:.1} MB",
        start.elapsed().as_secs_f64(),
        mb(memory::active_memory())
    );
    let latent = load_safetensors(Path::new(latents))?
        .remove("latent")
        .ok_or("latents file has no `latent`")?;

    // The first chunk compiles the Metal pipelines, so warm up with one decode
    // of the first piece.
    let start = Instant::now();
    if let Some(piece) = decoder.pieces(&latent, 0)?.next() {
        piece?;
    }
    println!("first piece: {:.3} s", start.elapsed().as_secs_f64());

    memory::clear_cache();
    memory::reset_peak_memory();
    let base = memory::active_memory();
    let frames = mlxcel_core::array_shape(&latent)[0] as usize;
    let mut pcm =
        Vec::with_capacity(frames * decoder.samples_per_frame() * usize::from(decoder.channels()));
    let start = Instant::now();
    for (index, piece) in decoder.pieces(&latent, 0)?.enumerate() {
        pcm.extend_from_slice(&piece?.samples);
        if index.is_power_of_two() || index == 0 {
            println!(
                "after piece {index}: active {:.1} MB, cache {:.1} MB",
                mb(memory::active_memory()),
                mb(memory::cache_memory())
            );
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let samples = pcm.len() / usize::from(decoder.channels());
    let seconds = samples as f64 / f64::from(decoder.sample_rate());
    println!(
        "decode: {samples} samples ({seconds:.2} s) in {elapsed:.3} s, active before {:.1} MB, peak {:.1} MB, \
         cache after {:.1} MB, output buffer {:.1} MB",
        mb(base),
        mb(memory::peak_memory()),
        mb(memory::cache_memory()),
        mb(std::mem::size_of_val(pcm.as_slice()) as u64)
    );
    for reference in references {
        compare(&pcm, reference)?;
    }
    Ok(())
}
