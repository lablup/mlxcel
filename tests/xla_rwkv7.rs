// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
// SPDX-License-Identifier: Apache-2.0
//! RWKV7 gates (issue #3355) against the independent float64 reference in
//! `spike/openxla/rwkv7_oracle.py`, plus the real-checkpoint MLX oracle.
//!
//! - `rwkv7_synthetic_parity`: prompt lengths on both sides of a WKV7 scan
//!   chunk through single-sequence prefill + decode and ragged prefill + decode,
//!   then slot recycling.
//! - `rwkv7_original_checkpoint_oracle_tokens`: the fla-hub 0.1B checkpoint's
//!   40-token greedy continuation matches the MLX eager oracle.
//! - `rwkv7_world_vocabulary_continuation`: the same sentence encoded with
//!   the checkpoint's own vocabulary, using the actual generated history.
#![cfg(all(feature = "xla-iree", feature = "test-utils"))]

use std::path::{Path, PathBuf};

use mlxcel_xla::{IreeLlama, IreeRaggedLlama};
use serde::Deserialize;

/// Logits tolerance for the synthetic fixture. The emitted graphs are f32 and
/// the reference is float64; the artifacts move well under this.
const TOL: f32 = 3e-4;

#[derive(Deserialize)]
struct Case {
    prompt: Vec<i32>,
    generated: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

fn fixtures() -> PathBuf {
    PathBuf::from(std::env::var("MLXCEL_RWKV7_FIXTURES").expect("MLXCEL_RWKV7_FIXTURES"))
}

fn device() -> String {
    std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".into())
}

fn max_abs(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|x| x.is_finite()), "non-finite logits");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn argmax(xs: &[f32]) -> i32 {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32
}

fn check_logits(got: &[f32], want: &[f32], context: &str) -> f32 {
    let error = max_abs(got, want);
    let at = got
        .iter()
        .zip(want)
        .enumerate()
        .max_by(|a, b| (a.1.0 - a.1.1).abs().total_cmp(&(b.1.0 - b.1.1).abs()))
        .unwrap()
        .0;
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!(
        error < TOL,
        "{context}: max_abs={error} at {at} (got {}, want {}) argmax {}/{} scale {scale}",
        got[at],
        want[at],
        argmax(got),
        argmax(want)
    );
    assert_eq!(argmax(got), argmax(want), "{context}");
    error
}

/// Greedy single-sequence tokens through the sample prefill and decode graphs.
fn single_tokens(engine: &mut IreeLlama, prompt: &[i32], steps: usize) -> Vec<i32> {
    let mut token = engine.prefill_first(prompt).unwrap();
    let mut out = vec![token];
    for step in 1..steps {
        token = engine
            .decode(token, (prompt.len() + step - 1) as i32)
            .unwrap();
        out.push(token);
    }
    out
}

/// Ragged prefill + decode logits for up to `B` slots, following each slot's
/// own greedy tokens. Returns `[slot][step][vocab]`.
fn ragged_logits(
    engine: &mut IreeRaggedLlama,
    prompts: &[&[i32]],
    steps: usize,
    vocab: usize,
) -> Vec<Vec<Vec<f32>>> {
    let mut out: Vec<Vec<Vec<f32>>> = prompts
        .iter()
        .enumerate()
        .map(|(slot, prompt)| vec![engine.prefill_slot_logits(slot, prompt).unwrap()])
        .collect();
    let b = engine.b_max();
    for step in 1..steps {
        let mut tokens = vec![0; b];
        let mut positions = vec![0; b];
        for (slot, prompt) in prompts.iter().enumerate() {
            tokens[slot] = argmax(out[slot].last().unwrap());
            positions[slot] = (prompt.len() + step - 1) as i32;
        }
        let modes = vec![0; b];
        let got = engine
            .decode_ragged_logits_with_modes(&modes, &tokens, &positions, &positions)
            .unwrap();
        for slot in 0..prompts.len() {
            out[slot].push(got[slot * vocab..(slot + 1) * vocab].to_vec());
        }
    }
    out
}

#[test]
#[ignore = "requires pinned IREE and fixtures from spike/openxla/rwkv7_oracle.py"]
fn rwkv7_synthetic_parity() {
    let path = fixtures().join("synthetic");
    let cases: Vec<Case> =
        serde_json::from_slice(&std::fs::read(fixtures().join("oracle.json")).unwrap()).unwrap();
    let device = device();
    let mut single = IreeLlama::load(&path, &device, 32).unwrap();
    for (i, case) in cases.iter().enumerate() {
        let got = single_tokens(&mut single, &case.prompt, case.generated.len());
        assert_eq!(got, case.generated, "case {i} single-sequence tokens");
    }
    let mut ragged = IreeRaggedLlama::load(&path, &device, 4, 32).unwrap();
    let vocab = ragged.vocab();
    let mut worst: f32 = 0.0;
    for chunk in cases.chunks(4) {
        let prompts: Vec<&[i32]> = chunk.iter().map(|c| c.prompt.as_slice()).collect();
        let got = ragged_logits(&mut ragged, &prompts, 6, vocab);
        for (slot, case) in chunk.iter().enumerate() {
            for (step, want) in case.logits.iter().enumerate() {
                worst = worst.max(check_logits(
                    &got[slot][step],
                    want,
                    &format!("slot {slot} step {step}"),
                ));
            }
        }
    }
    // Re-admission replaces the recurrent state in an already used slot.
    for (slot, case) in cases.iter().take(4).rev().enumerate() {
        let got = ragged.prefill_slot_logits(slot, &case.prompt).unwrap();
        worst = worst.max(check_logits(
            &got,
            &case.logits[0],
            &format!("recycle slot {slot}"),
        ));
    }
    eprintln!("synthetic: tokens exact; worst ragged |logit delta| {worst:.3e}");
}

#[test]
#[ignore = "requires the fla-hub rwkv7-0.1B-g1 checkpoint and its MLX oracle"]
fn rwkv7_original_checkpoint_oracle_tokens() {
    let path = std::env::var("MLXCEL_RWKV7_ORACLE").expect("MLXCEL_RWKV7_ORACLE");
    check_continuation(&std::fs::read(path).unwrap());
}

#[test]
#[ignore = "requires the fla-hub rwkv7-0.1B-g1 checkpoint and IREE"]
fn rwkv7_world_vocabulary_continuation() {
    // The older cross-backend fixture uses different IDs and repeats after
    // ten steps. With the checkpoint vocabulary Metal f16 diverged at step 1.
    check_continuation(include_bytes!(
        "../spike/openxla/rwkv7_reference/mlx-world-oracle.json"
    ));
}

fn check_continuation(bytes: &[u8]) {
    #[derive(Deserialize)]
    struct Oracle {
        prompt_ids: Vec<i32>,
        ref_token_ids: Vec<i32>,
    }
    let model = std::env::var("MLXCEL_RWKV7_MODEL").expect("MLXCEL_RWKV7_MODEL");
    let oracle: Oracle = serde_json::from_slice(bytes).unwrap();
    assert!(oracle.ref_token_ids.len() >= 40);
    let device = device();
    let mut engine = IreeLlama::load(Path::new(&model), &device, 64).unwrap();
    let got = single_tokens(&mut engine, &oracle.prompt_ids, oracle.ref_token_ids.len());
    let matched = got
        .iter()
        .zip(&oracle.ref_token_ids)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "RWKV7 {matched}/{} oracle tokens match on {device}",
        oracle.ref_token_ids.len()
    );
    assert_eq!(got, oracle.ref_token_ids);
}
