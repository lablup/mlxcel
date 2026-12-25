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

//! Where a Muse Glimmer verify block first parts from its single-token
//! decode steps on a real checkpoint, op by op (issue #4419). Ignored; run
//! under the GPU lock:
//!
//! ```text
//! MUSE_DIAG_MODEL=models/muse-glimmer-30b-4bit cargo test --release --features cuda --lib \
//!     models::muse_glimmer::exactness_diag_tests -- --ignored --nocapture
//! ```
//!
//! `MUSE_DIAG_WIDTH` is the block width (default 4), `MUSE_DIAG_PROMPT` the
//! prompt length (default 8; `long` is one past the sliding window, the
//! probe's third draw) and `MUSE_DIAG_LINES` the differing stages printed
//! (default 40).

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::speculative_exactness_diag::{self as diag, Stage};

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "needs a Muse Glimmer checkpoint and the GPU lock"]
fn verify_block_vs_chain_per_op() {
    let _guard = mlx_test_guard();
    let path = std::env::var("MUSE_DIAG_MODEL")
        .unwrap_or_else(|_| "models/muse-glimmer-30b-4bit".to_string());
    if !std::path::Path::new(&path).join("config.json").exists() {
        eprintln!("skipping: {path} is not present");
        return;
    }
    let (loaded, _) = crate::loading::load_model(std::path::Path::new(&path))
        .expect("load the Glimmer checkpoint");
    let model = match &loaded {
        crate::LoadedModel::MuseGlimmerVLM(vlm) => &vlm.text.model,
        crate::LoadedModel::MuseGlimmer(text) => &text.model,
        _ => panic!("{path} did not load as Muse Glimmer"),
    };
    let width = env("MUSE_DIAG_WIDTH", 4);
    let lines = env("MUSE_DIAG_LINES", 40);
    let prompt_len = match std::env::var("MUSE_DIAG_PROMPT").ok().as_deref() {
        Some("long") => crate::models::speculative_exactness_draws::past_window(
            model.sliding_cache_window as usize,
        ),
        _ => env("MUSE_DIAG_PROMPT", 8),
    };
    model.arm_row_invariant_products();
    let vocab = model.vocab_size;
    let prompt: Vec<i32> = (0..prompt_len)
        .map(|i| ((i * 7 + 2) % vocab) as i32)
        .collect();
    let block: Vec<i32> = (0..width).map(|i| ((i * 13 + 4) % vocab) as i32).collect();
    let input = |t: &[i32]| mlxcel_core::from_slice_i32(t, &[1, t.len() as i32]);

    // The chain arm on plain caches, as classic decode; the block arm on
    // caches prefilled and armed as the burst's are (`probe_one_draw`).
    let mut chain = model.make_muse_caches();
    let out = model.forward_speculative(&input(&prompt), &mut chain, &[], false);
    mlxcel_core::eval(&out.logits);
    let chain_trace: Vec<Vec<Stage>> = block
        .iter()
        .map(|&t| {
            diag::with_capture(|| {
                let out = model.forward_speculative(&input(&[t]), &mut chain, &[], false);
                mlxcel_core::eval(&out.logits);
            })
            .1
        })
        .collect();
    let mut caches = model.make_muse_caches();
    model.enable_speculative_buffers(&mut caches, speculative_buffer_size(width));
    let whole = 0..prompt.len();
    let _ = model.prefill_speculative_ranges(
        &input(&prompt),
        &mut caches,
        &[],
        std::slice::from_ref(&whole),
        None,
        &std::sync::atomic::AtomicBool::new(false),
    );
    let ((), block_trace) = diag::with_capture(|| {
        let out = model.forward_speculative(&input(&block), &mut caches, &[], true);
        mlxcel_core::eval(&out.logits);
    });
    println!(
        "model {path} width {width} prompt {prompt_len} row_invariant {} stages {}",
        model.row_invariant_products(),
        block_trace.len()
    );
    for line in diag::differing_report(&block_trace, &chain_trace, lines) {
        println!("{line}");
    }
    match diag::locate(&block_trace, &chain_trace) {
        Ok(Some(found)) => println!(
            "{found} ({} of {} bytes)",
            found.differing_bytes, found.total_bytes
        ),
        Ok(None) => println!("every stage is byte-identical"),
        Err(why) => println!("no localization: {why}"),
    }
}
