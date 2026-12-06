// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
// SPDX-License-Identifier: Apache-2.0
//! Independent HF fp32 synthetic gate; generation plus per-step ragged logits.
#![cfg(all(feature = "xla-iree", feature = "test-utils"))]

use mlxcel_xla::{IreeLlama, IreeRaggedLlama};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    prompt: Vec<i32>,
    generated: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

fn max_abs(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn check_logits(got: &[f32], want: &[f32], context: &str) {
    assert_eq!(got.len(), want.len());
    let error = max_abs(got, want);
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{context}: non-finite logits"
    );
    assert!(error < 3e-4, "{context}: max_abs={error}");
    assert_eq!(argmax(got), argmax(want), "{context}");
}

#[test]
#[ignore = "requires pinned IREE and fixtures from spike/openxla/falcon_h1_oracle.py"]
fn falcon_h1_hf_synthetic_parity() {
    let root = std::env::var("MLXCEL_FALCON_H1_FIXTURES").expect("MLXCEL_FALCON_H1_FIXTURES");
    let device = std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".into());
    for norm in ["none", "before", "after"] {
        let path = std::path::Path::new(&root).join(norm);
        let cases: Vec<Case> =
            serde_json::from_slice(&std::fs::read(path.join("oracle.json")).unwrap()).unwrap();
        let mut single = IreeLlama::load(&path, &device, 32).unwrap();
        for case in &cases {
            let mut token = single.prefill_first(&case.prompt).unwrap();
            assert_eq!(token, case.generated[0], "{norm} prefill");
            for step in 1..case.generated.len() {
                token = single
                    .decode(token, (case.prompt.len() + step - 1) as i32)
                    .unwrap();
                assert_eq!(token, case.generated[step], "{norm} single step {step}");
            }
        }
        let mut ragged = IreeRaggedLlama::load(&path, &device, 4, 32).unwrap();
        for (slot, case) in cases.iter().enumerate() {
            let got = ragged.prefill_slot_logits(slot, &case.prompt).unwrap();
            check_logits(
                &got,
                &case.logits[0],
                &format!("{norm} prefill slot {slot}"),
            );
        }
        for step in 1..8 {
            let tokens: Vec<i32> = cases.iter().map(|c| c.generated[step - 1]).collect();
            let positions: Vec<i32> = cases
                .iter()
                .map(|c| (c.prompt.len() + step - 1) as i32)
                .collect();
            let got = ragged
                .decode_ragged_logits_with_modes(&[0; 4], &tokens, &positions, &positions)
                .unwrap();
            for (slot, case) in cases.iter().enumerate() {
                check_logits(
                    &got[slot * 32..(slot + 1) * 32],
                    &case.logits[step],
                    &format!("{norm} step {step} slot {slot}"),
                );
            }
        }
        // Re-admission replaces both KV and recurrent state in an already used slot.
        for (slot, case) in cases.iter().rev().enumerate() {
            let got = ragged.prefill_slot_logits(slot, &case.prompt).unwrap();
            check_logits(
                &got,
                &case.logits[0],
                &format!("{norm} recycle slot {slot}"),
            );
        }
    }
}

#[test]
#[ignore = "requires original checkpoint and independent 40-token HF oracle"]
fn falcon_h1_original_checkpoint_oracle_tokens() {
    #[derive(Deserialize)]
    struct Oracle {
        prompt_ids: Vec<i32>,
        ref_token_ids: Vec<i32>,
    }
    let model = std::env::var("MLXCEL_FALCON_H1_MODEL").expect("MLXCEL_FALCON_H1_MODEL");
    let oracle = std::env::var("MLXCEL_FALCON_H1_ORACLE").expect("MLXCEL_FALCON_H1_ORACLE");
    let oracle: Oracle = serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
    assert!(
        oracle.ref_token_ids.len() >= 40,
        "acceptance requires at least 40 reference tokens"
    );
    let device = std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".into());
    let mut engine = IreeLlama::load(std::path::Path::new(&model), &device, 64).unwrap();
    let mut token = engine.prefill_first(&oracle.prompt_ids).unwrap();
    assert_eq!(token, oracle.ref_token_ids[0], "prefill token");
    for (step, &want) in oracle.ref_token_ids.iter().enumerate().skip(1) {
        token = engine
            .decode(token, (oracle.prompt_ids.len() + step - 1) as i32)
            .unwrap();
        assert_eq!(token, want, "decode step {step}");
    }
    eprintln!(
        "Falcon-H1 {} oracle tokens match on {device}",
        oracle.ref_token_ids.len()
    );
}

/// Long-position logits on the original checkpoint. Wrong RoPE scaling changes
/// only low-frequency bands, so its error grows with position and the 40-token
/// oracle cannot see it. Four prefixes of one seeded stream (32 to 3584 tokens)
/// share a ragged batch, then decode teacher-forced steps together.
#[test]
#[ignore = "requires the original checkpoint and long_oracle.json from falcon_h1_oracle.py"]
fn falcon_h1_original_checkpoint_long_positions() {
    const TOLERANCE: f32 = 1e-3;
    let model = std::env::var("MLXCEL_FALCON_H1_MODEL").expect("MLXCEL_FALCON_H1_MODEL");
    let root = std::env::var("MLXCEL_FALCON_H1_FIXTURES").expect("MLXCEL_FALCON_H1_FIXTURES");
    let device = std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".into());
    let path = std::path::Path::new(&root).join("long_oracle.json");
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(cases.len(), 4, "one case per ragged slot");
    let longest = cases.iter().map(|c| c.prompt.len()).max().unwrap();
    let steps = cases[0].generated.len();
    let capacity = (longest + steps).next_multiple_of(512);
    let mut ragged =
        IreeRaggedLlama::load(std::path::Path::new(&model), &device, 4, capacity).unwrap();
    let vocab = ragged.vocab();
    let mut failures = Vec::new();
    let mut record = |case: &Case, step: usize, got: &[f32]| {
        assert_eq!(got.len(), case.logits[step].len());
        assert!(got.iter().all(|x| x.is_finite()), "non-finite logits");
        let want = &case.logits[step];
        let error = max_abs(got, want);
        let same = argmax(got) == argmax(want);
        let position = case.prompt.len() + step - 1;
        eprintln!(
            "prefix {:>4} step {step} position {position:>4}: max_abs={error:.6e} argmax_match={same}",
            case.prompt.len()
        );
        if error >= TOLERANCE || !same {
            failures.push(format!("prefix {} step {step}", case.prompt.len()));
        }
    };
    for (slot, case) in cases.iter().enumerate() {
        let got = ragged.prefill_slot_logits(slot, &case.prompt).unwrap();
        record(case, 0, &got);
    }
    for step in 1..steps {
        let tokens: Vec<i32> = cases.iter().map(|c| c.generated[step - 1]).collect();
        let positions: Vec<i32> = cases
            .iter()
            .map(|c| (c.prompt.len() + step - 1) as i32)
            .collect();
        let got = ragged
            .decode_ragged_logits_with_modes(&[0; 4], &tokens, &positions, &positions)
            .unwrap();
        for (slot, case) in cases.iter().enumerate() {
            record(case, step, &got[slot * vocab..(slot + 1) * vocab]);
        }
    }
    assert!(
        failures.is_empty(),
        "Falcon-H1 long-position logits diverge on {device} (tolerance {TOLERANCE}): {failures:?}"
    );
    eprintln!("Falcon-H1 long-position logits match on {device} up to position {longest}");
}

// Issue #3806: an mlx-lm conversion reads as the raw checkpoint it came from.

/// The tiny config the emitter tests use, whose muP multipliers are all
/// non-unit (`attention_in_multiplier` 0.5 included, which mlx-lm leaves off
/// `v_proj`); [`conversion_config`] switches every bias on.
const TINY_CONFIG: &str = include_str!("../src/lib/mlxcel-xla/assets/falcon_h1/config.json");
const C_HIDDEN: usize = 16;
const C_INTER: usize = 24;
const C_LAYERS: usize = 2;
const C_VOCAB: usize = 32;
const C_Q: usize = 4;
const C_KV: usize = 2;
const C_HEAD_DIM: usize = 4;
const C_D_SSM: usize = 24;
const C_SSM_HEADS: usize = 4;
/// `mamba_n_groups * mamba_d_state` (2 x 4), the B and C segment width.
const C_GS: usize = 8;
const C_KERNEL: usize = 4;
const C_CONV_DIM: usize = C_D_SSM + 2 * C_GS;
const C_PROJ: usize = 2 * C_D_SSM + 2 * C_GS + C_SSM_HEADS;
const C_CAPACITY: usize = 32;
/// f32 on both sides; the conversion differs only in where each factor is
/// multiplied (into the weight or onto the activation), about 1e-6 here. An
/// open fold gap moves these logits by more than 50x this (checked below).
const C_TOL: f32 = 1e-4;
const C_PROMPTS: [&[i32]; 4] = [
    &[3, 17, 5],
    &[21, 4, 4, 19, 2],
    &[9, 30, 1, 12],
    &[14, 1, 27, 6, 6, 25],
];
const C_NEXT: [i32; 4] = [8, 11, 23, 7];

/// `(name, shape, f32 values)`, row-major.
type Tensor = (String, Vec<usize>, Vec<f32>);
type Tensors = Vec<Tensor>;

#[derive(Clone, Copy)]
struct Mup {
    embedding: f32,
    lm_head: f32,
    attention_in: f32,
    attention_out: f32,
    ssm_in: f32,
    ssm_out: f32,
    ssm: [f32; 5],
    mlp: [f32; 2],
}

impl Mup {
    fn of(v: &serde_json::Value) -> Self {
        let f = |key: &str| v[key].as_f64().unwrap() as f32;
        let list = |key: &str| -> Vec<f32> {
            v[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        Self {
            embedding: f("embedding_multiplier"),
            lm_head: f("lm_head_multiplier"),
            attention_in: f("attention_in_multiplier"),
            attention_out: f("attention_out_multiplier"),
            ssm_in: f("ssm_in_multiplier"),
            ssm_out: f("ssm_out_multiplier"),
            ssm: list("ssm_multipliers").try_into().unwrap(),
            mlp: list("mlp_multipliers").try_into().unwrap(),
        }
    }
}

fn conversion_config(tied: bool, group: Option<usize>) -> serde_json::Value {
    let mut v: serde_json::Value = serde_json::from_str(TINY_CONFIG).unwrap();
    v["tie_word_embeddings"] = serde_json::json!(tied);
    for key in [
        "attention_bias",
        "mlp_bias",
        "projectors_bias",
        "mamba_proj_bias",
    ] {
        v[key] = serde_json::json!(true);
    }
    if let Some(group) = group {
        v["quantization"] = serde_json::json!({"bits": 4, "group_size": group});
    }
    v
}

fn spread(count: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 7 + seed * 13) % 31) as f32 - 15.5) / 15.5 * scale)
        .collect()
}

fn ranged(count: usize, seed: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..count)
        .map(|i| lo + (hi - lo) * (((i * 5 + seed * 3) % 11) as f32 / 10.0))
        .collect()
}

/// A raw Hugging Face checkpoint (PyTorch `[C, 1, K]` conv, nothing folded)
/// with non-zero weights and every bias.
fn raw_falcon_checkpoint(tied: bool) -> Tensors {
    let mut t: Tensors = vec![(
        "model.embed_tokens.weight".into(),
        vec![C_VOCAB, C_HIDDEN],
        spread(C_VOCAB * C_HIDDEN, 1, 0.8),
    )];
    if !tied {
        t.push((
            "lm_head.weight".into(),
            vec![C_VOCAB, C_HIDDEN],
            spread(C_VOCAB * C_HIDDEN, 2, 0.8),
        ));
    }
    t.push((
        "model.final_layernorm.weight".into(),
        vec![C_HIDDEN],
        ranged(C_HIDDEN, 3, 0.6, 1.4),
    ));
    for layer in 0..C_LAYERS {
        let p = format!("model.layers.{layer}.");
        let s = 10 * (layer + 1);
        for (i, norm) in ["input_layernorm", "pre_ff_layernorm"].iter().enumerate() {
            t.push((
                format!("{p}{norm}.weight"),
                vec![C_HIDDEN],
                ranged(C_HIDDEN, s + i, 0.6, 1.4),
            ));
        }
        for (i, (name, out, input)) in [
            ("self_attn.q_proj", C_Q * C_HEAD_DIM, C_HIDDEN),
            ("self_attn.k_proj", C_KV * C_HEAD_DIM, C_HIDDEN),
            ("self_attn.v_proj", C_KV * C_HEAD_DIM, C_HIDDEN),
            ("self_attn.o_proj", C_HIDDEN, C_Q * C_HEAD_DIM),
            ("feed_forward.gate_proj", C_INTER, C_HIDDEN),
            ("feed_forward.up_proj", C_INTER, C_HIDDEN),
            ("feed_forward.down_proj", C_HIDDEN, C_INTER),
            ("mamba.in_proj", C_PROJ, C_HIDDEN),
            ("mamba.out_proj", C_HIDDEN, C_D_SSM),
        ]
        .into_iter()
        .enumerate()
        {
            t.push((
                format!("{p}{name}.weight"),
                vec![out, input],
                spread(out * input, s + 2 + i, 0.5),
            ));
            t.push((
                format!("{p}{name}.bias"),
                vec![out],
                spread(out, s + 20 + i, 0.4),
            ));
        }
        let m = format!("{p}mamba.");
        t.extend([
            (
                format!("{m}conv1d.weight"),
                vec![C_CONV_DIM, 1, C_KERNEL],
                spread(C_CONV_DIM * C_KERNEL, s + 40, 0.6),
            ),
            (
                format!("{m}conv1d.bias"),
                vec![C_CONV_DIM],
                spread(C_CONV_DIM, s + 41, 0.1),
            ),
            (
                format!("{m}dt_bias"),
                vec![C_SSM_HEADS],
                ranged(C_SSM_HEADS, s + 42, -2.0, 0.0),
            ),
            (
                format!("{m}A_log"),
                vec![C_SSM_HEADS],
                ranged(C_SSM_HEADS, s + 43, -1.0, 0.5),
            ),
            (
                format!("{m}D"),
                vec![C_SSM_HEADS],
                ranged(C_SSM_HEADS, s + 44, 0.5, 1.5),
            ),
        ]);
    }
    t
}

/// The `mup_vector` segment (`z, x, B, C, dt`) of an `in_proj` row.
fn in_proj_segment(row: usize) -> usize {
    match row {
        r if r < C_D_SSM => 0,
        r if r < 2 * C_D_SSM => 1,
        r if r < 2 * C_D_SSM + C_GS => 2,
        r if r < 2 * C_D_SSM + 2 * C_GS => 3,
        _ => 4,
    }
}

/// The factor mlx-lm `falcon_h1.py` `sanitize()` (0.32.2) multiplies row
/// `row` of tensor `name` by: every multiplier except `key_multiplier`, but
/// `attention_in_multiplier` on `q_proj` and `k_proj` only, and `*.weight`
/// tensors only.
fn mlx_lm_factor(name: &str, row: usize, mup: &Mup) -> f32 {
    if name.ends_with("embed_tokens.weight") {
        mup.embedding
    } else if name.ends_with("lm_head.weight") {
        mup.lm_head
    } else if name.ends_with("q_proj.weight") || name.ends_with("k_proj.weight") {
        mup.attention_in
    } else if name.ends_with("o_proj.weight") {
        mup.attention_out
    } else if name.ends_with("out_proj.weight") {
        mup.ssm_out
    } else if name.ends_with("gate_proj.weight") {
        mup.mlp[0]
    } else if name.ends_with("down_proj.weight") {
        mup.mlp[1]
    } else if name.ends_with("in_proj.weight") {
        mup.ssm_in * mup.ssm[in_proj_segment(row)]
    } else {
        1.0
    }
}

/// Scale every row of every tensor by `factor(name, row)` (a row is the last
/// axis; a rank-1 tensor is one row per element).
fn scale_rows(t: &[Tensor], factor: impl Fn(&str, usize) -> f32) -> Tensors {
    t.iter()
        .map(|(name, shape, data)| {
            let width = if shape.len() == 2 { shape[1] } else { 1 };
            let data = data
                .chunks(width)
                .enumerate()
                .flat_map(|(row, values)| {
                    let f = factor(name, row);
                    values.iter().map(move |v| v * f)
                })
                .collect();
            (name.clone(), shape.clone(), data)
        })
        .collect()
}

/// mlx-lm's conversion of a raw checkpoint: the fold above, and `conv1d`
/// moved to `[C, K, 1]` (the same row-major bytes).
fn mlx_lm_conversion(raw: &[Tensor], mup: &Mup) -> Tensors {
    scale_rows(raw, |name, row| mlx_lm_factor(name, row, mup))
        .into_iter()
        .map(|(name, shape, data)| {
            let shape = if name.ends_with("conv1d.weight") {
                vec![shape[0], shape[2], shape[1]]
            } else {
                shape
            };
            (name, shape, data)
        })
        .collect()
}

/// Every fold gap the reader closes, one factor each: `v_proj`'s
/// `attention_in_multiplier`, then the output factor of each bias, the
/// `mamba.in_proj` bias once per `mup_vector` segment (`z, x, B, C, dt`).
const FOLD_GAPS: [(&str, Option<usize>); 10] = [
    ("v_proj.weight", None),
    ("o_proj.bias", None),
    ("out_proj.bias", None),
    ("gate_proj.bias", None),
    ("down_proj.bias", None),
    ("in_proj.bias", Some(0)),
    ("in_proj.bias", Some(1)),
    ("in_proj.bias", Some(2)),
    ("in_proj.bias", Some(3)),
    ("in_proj.bias", Some(4)),
];

/// The raw checkpoint whose reference forward equals reading `raw`'s mlx-lm
/// conversion with the one fold gap `gap` ([`FOLD_GAPS`]) left open: its
/// tensor (or `in_proj` segment) divided by the factor the reader owes it.
/// (`o_proj.bias` does not match `out_proj.bias`, nor `in_proj.bias`
/// `out_proj.bias`.)
fn with_fold_gap_open(raw: &[Tensor], mup: &Mup, gap: (&str, Option<usize>)) -> Tensors {
    let (suffix, segment) = gap;
    scale_rows(raw, |name, row| {
        if !name.ends_with(suffix) {
            return 1.0;
        }
        let owed = match (suffix, segment) {
            ("v_proj.weight", _) => mup.attention_in,
            ("o_proj.bias", _) => mup.attention_out,
            ("out_proj.bias", _) => mup.ssm_out,
            ("gate_proj.bias", _) => mup.mlp[0],
            ("down_proj.bias", _) => mup.mlp[1],
            ("in_proj.bias", Some(segment)) if in_proj_segment(row) == segment => mup.ssm[segment],
            ("in_proj.bias", Some(_)) => 1.0,
            _ => unreachable!("{suffix}"),
        };
        1.0 / owed
    })
}

/// One safetensors entry: name, dtype, shape and little-endian bytes.
type Entry = (String, safetensors::Dtype, Vec<usize>, Vec<u8>);

fn f32_entries(t: &[Tensor]) -> Vec<Entry> {
    t.iter()
        .map(|(name, shape, data)| {
            let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            (name.clone(), safetensors::Dtype::F32, shape.clone(), bytes)
        })
        .collect()
}

/// MLX affine 4-bit quantization of every embedding and projection weight
/// (what mlx-lm quantizes): packed `U32` `[out, in / 8]`, low nibble first,
/// with BF16 `scales` and `biases` `[out, in / group]`. Each group's bias is
/// its minimum rounded down to BF16 and its scale a power of two, so both are
/// exact in BF16 and every dequantized value `q * scale + bias` is exact in
/// f32. Returns the entries and the dequantized tensors (other tensors
/// unchanged).
fn quantize_4bit(t: &[Tensor], group: usize) -> (Vec<Entry>, Tensors) {
    let bf16 = |v: f32| {
        let bits = v.to_bits();
        assert_eq!(bits & 0xffff, 0, "{v} is not exact in bf16");
        ((bits >> 16) as u16).to_le_bytes()
    };
    // The largest BF16 value not above `v`.
    let floor_bf16 = |v: f32| {
        let truncated = f32::from_bits(v.to_bits() & 0xffff_0000);
        if truncated > v {
            f32::from_bits((v.to_bits() & 0xffff_0000) + 0x1_0000)
        } else {
            truncated
        }
    };
    let mut entries = Vec::new();
    let mut dequantized = Tensors::new();
    for (name, shape, data) in t {
        let quantized = shape.len() == 2 && name.ends_with(".weight");
        if !quantized {
            let tensor = (name.clone(), shape.clone(), data.clone());
            entries.extend(f32_entries(std::slice::from_ref(&tensor)));
            dequantized.push(tensor);
            continue;
        }
        let (out, input) = (shape[0], shape[1]);
        assert_eq!(input % group, 0, "{name}");
        let (mut packed, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
        let mut values = Vec::with_capacity(data.len());
        for row in data.chunks(input) {
            let mut nibbles = Vec::with_capacity(input);
            for g in row.chunks(group) {
                let lo = g.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let bias = floor_bf16(lo);
                let scale = ((hi - bias) / 15.0).max(1e-3).log2().ceil().exp2();
                scales.extend(bf16(scale));
                biases.extend(bf16(bias));
                for &v in g {
                    let q = ((v - bias) / scale).round().clamp(0.0, 15.0) as u32;
                    nibbles.push(q);
                    values.push(q as f32 * scale + bias);
                }
            }
            for word in nibbles.chunks(8) {
                let w = word
                    .iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, &q)| acc | (q << (4 * i)));
                packed.extend(w.to_le_bytes());
            }
        }
        let prefix = name.strip_suffix(".weight").unwrap();
        entries.push((
            name.clone(),
            safetensors::Dtype::U32,
            vec![out, input / 8],
            packed,
        ));
        for (suffix, bytes) in [("scales", scales), ("biases", biases)] {
            entries.push((
                format!("{prefix}.{suffix}"),
                safetensors::Dtype::BF16,
                vec![out, input / group],
                bytes,
            ));
        }
        dequantized.push((name.clone(), shape.clone(), values));
    }
    (entries, dequantized)
}

fn write_falcon_model(config: &serde_json::Value, entries: &[Entry]) -> tempfile::TempDir {
    use safetensors::tensor::TensorView;
    let dir = tempfile::tempdir().expect("temporary model directory");
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("config");
    let views: std::collections::HashMap<&str, TensorView<'_>> = entries
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), bytes).expect("valid tensor view"),
            )
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("model weights");
    dir
}

fn conversion_device() -> String {
    std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".into())
}

/// Prefill logits of every prompt (one ragged slot each), then one ragged
/// decode step's logits for every slot.
fn ragged_prefill_and_decode(dir: &std::path::Path) -> Vec<Vec<f32>> {
    let mut engine =
        IreeRaggedLlama::load(dir, &conversion_device(), 4, C_CAPACITY).expect("load ragged");
    let vocab = engine.vocab();
    let mut rows: Vec<Vec<f32>> = C_PROMPTS
        .iter()
        .enumerate()
        .map(|(slot, prompt)| engine.prefill_slot_logits(slot, prompt).expect("prefill"))
        .collect();
    let positions: Vec<i32> = C_PROMPTS.iter().map(|p| p.len() as i32).collect();
    let step = engine
        .decode_ragged_logits_with_modes(&[0; 4], &C_NEXT, &positions, &positions)
        .expect("decode");
    rows.extend(step.chunks(vocab).map(<[f32]>::to_vec));
    rows
}

/// Greedy ids from the single-sequence engine (the CLI path), five decode
/// steps after the prefill token.
fn single_greedy(dir: &std::path::Path) -> Vec<Vec<i32>> {
    let mut engine = IreeLlama::load(dir, &conversion_device(), C_CAPACITY).expect("load single");
    C_PROMPTS
        .iter()
        .map(|prompt| {
            let mut ids = vec![engine.prefill_first(prompt).expect("prefill")];
            for step in 0..5 {
                let last = *ids.last().unwrap();
                ids.push(
                    engine
                        .decode(last, (prompt.len() + step) as i32)
                        .expect("decode"),
                );
            }
            ids
        })
        .collect()
}

/// The largest `|got - want|` over every logit, after checking that both
/// hold the same number of rows (four prefills and four decode rows), each a
/// full vocabulary, and that every logit on both sides is finite, so no row
/// or NaN is skipped.
fn largest_gap(got: &[Vec<f32>], want: &[Vec<f32>], label: &str) -> f32 {
    let rows = 2 * C_PROMPTS.len();
    assert_eq!(got.len(), rows, "{label}: rows read");
    assert_eq!(want.len(), rows, "{label}: reference rows");
    for (side, logits) in [("read", got), ("reference", want)] {
        for (row, values) in logits.iter().enumerate() {
            assert_eq!(values.len(), C_VOCAB, "{label}: {side} row {row} width");
            assert!(
                values.iter().all(|x| x.is_finite()),
                "{label}: {side} row {row} has a non-finite logit"
            );
        }
    }
    got.iter()
        .zip(want)
        .map(|(x, y)| max_abs(x, y))
        .fold(0.0, f32::max)
}

/// Issue #3806: the mlx-lm conversion of a tiny raw Falcon-H1 checkpoint
/// with non-unit multipliers and every bias gives the raw checkpoint's
/// logits on prefill and on a ragged decode step, and the same greedy ids
/// on the single-sequence path: untied and tied, f32 and real `U32`-packed
/// 4-bit (whose reference is the raw checkpoint of the dequantized weights).
/// The conversion is mlx-lm's own fold, so `v_proj` lacks
/// `attention_in_multiplier` and no bias is scaled; reading it with any one
/// of the ten gaps the reader closes left open misses the raw logits by more
/// than 10 x the tolerance, which the f32 untied case checks gap by gap.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn falcon_h1_mlx_lm_conversion_reads_as_its_raw_checkpoint() {
    for tied in [false, true] {
        for group in [None, Some(8)] {
            let label = format!("tied {tied}, quantized {group:?}");
            let raw_config = conversion_config(tied, None);
            let mup = Mup::of(&raw_config);
            let raw = raw_falcon_checkpoint(tied);
            let converted = mlx_lm_conversion(&raw, &mup);
            let (raw, converted_entries) = match group {
                None => (raw, f32_entries(&converted)),
                Some(group) => {
                    let (entries, dequantized) = quantize_4bit(&converted, group);
                    // The raw checkpoint these packed weights came from: the
                    // dequantized values with mlx-lm's fold divided back out.
                    let raw = scale_rows(&dequantized, |name, row| {
                        1.0 / mlx_lm_factor(name, row, &mup)
                    })
                    .into_iter()
                    .map(|(name, shape, data)| {
                        let shape = if name.ends_with("conv1d.weight") {
                            vec![shape[0], shape[2], shape[1]]
                        } else {
                            shape
                        };
                        (name, shape, data)
                    })
                    .collect();
                    (raw, entries)
                }
            };
            let raw_dir = write_falcon_model(&raw_config, &f32_entries(&raw));
            let mlx_dir = write_falcon_model(&conversion_config(tied, group), &converted_entries);

            let want = ragged_prefill_and_decode(raw_dir.path());
            let got = ragged_prefill_and_decode(mlx_dir.path());
            let gap = largest_gap(&got, &want, &label);
            eprintln!("{label}: max |conversion - raw| over prefill + decode = {gap:.3e}");
            assert!(gap < C_TOL, "{label}: conversion logits differ by {gap}");
            for (row, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(argmax(g), argmax(w), "{label}: row {row}");
            }
            assert_eq!(
                single_greedy(mlx_dir.path()),
                single_greedy(raw_dir.path()),
                "{label}: single-sequence greedy ids"
            );

            if tied || group.is_some() {
                continue;
            }
            for gap in FOLD_GAPS {
                let open = with_fold_gap_open(&raw, &mup, gap);
                let open_dir = write_falcon_model(&raw_config, &f32_entries(&open));
                let open = ragged_prefill_and_decode(open_dir.path());
                let name = format!("{} {:?}", gap.0, gap.1);
                let moved = largest_gap(&open, &want, &format!("{label}, {name} open"));
                eprintln!("{label}: the {name} gap left open moves the logits by {moved:.3e}");
                assert!(
                    moved > 10.0 * C_TOL,
                    "{label}: leaving the {name} gap open moves the logits by only {moved}"
                );
            }
        }
    }
}

/// Write `raw` and its mlx-lm conversion (untied f32) and check that the
/// conversion reads as `raw` on prefill, a ragged decode step and the
/// single-sequence greedy ids, and that `raw` differs from `dropped`, the
/// same checkpoint without the terms under test, by more than 10 x the
/// tolerance.
fn assert_conversion_reads_as_raw(
    config: &serde_json::Value,
    raw: &[Tensor],
    dropped: &[Tensor],
    label: &str,
) {
    let mup = Mup::of(config);
    let raw_dir = write_falcon_model(config, &f32_entries(raw));
    let mlx_dir = write_falcon_model(config, &f32_entries(&mlx_lm_conversion(raw, &mup)));
    let want = ragged_prefill_and_decode(raw_dir.path());
    let got = ragged_prefill_and_decode(mlx_dir.path());
    let gap = largest_gap(&got, &want, label);
    eprintln!("{label}: max |conversion - raw| over prefill + decode = {gap:.3e}");
    assert!(gap < C_TOL, "{label}: conversion logits differ by {gap}");
    assert_eq!(
        single_greedy(mlx_dir.path()),
        single_greedy(raw_dir.path()),
        "{label}: single-sequence greedy ids"
    );
    let dropped_dir = write_falcon_model(config, &f32_entries(dropped));
    let moved = largest_gap(&ragged_prefill_and_decode(dropped_dir.path()), &want, label);
    eprintln!("{label}: dropping the terms under test moves the logits by {moved:.3e}");
    assert!(
        moved > 10.0 * C_TOL,
        "{label}: dropping the terms under test moves the logits by only {moved}"
    );
}

/// `raw` with every tensor whose name ends with a suffix in `values` filled
/// with that suffix's value.
fn filled(raw: &[Tensor], values: &[(String, f32)]) -> Tensors {
    raw.iter()
        .map(|(name, shape, data)| {
            let data = match values.iter().find(|(suffix, _)| name.ends_with(suffix)) {
                Some(&(_, value)) => vec![value; data.len()],
                None => data.clone(),
            };
            (name.clone(), shape.clone(), data)
        })
        .collect()
}

/// An f32 cancellation fixture: `modules`' weights at zero and their biases
/// at `2^26`, with each of `factors` (a config key, and an entry of a list)
/// at `2^-26`, so each of those projections outputs exactly 1 in the
/// reference; checked against the same checkpoint with those biases at zero.
fn assert_owed_biases_survive_cancellation(
    modules: &[&str],
    factors: &[(&str, Option<usize>)],
    label: &str,
) {
    let small = serde_json::json!(2f32.powi(-26));
    let raw = raw_falcon_checkpoint(false);
    let mut config = conversion_config(false, None);
    for &(key, entry) in factors {
        match entry {
            Some(i) => config[key][i] = small.clone(),
            None => config[key] = small.clone(),
        }
    }
    let mut biased: Vec<(String, f32)> = Vec::new();
    let mut zeroed: Vec<(String, f32)> = Vec::new();
    for module in modules {
        for values in [&mut biased, &mut zeroed] {
            values.push((format!(".{module}.weight"), 0.0));
        }
        biased.push((format!(".{module}.bias"), 2f32.powi(26)));
        zeroed.push((format!(".{module}.bias"), 0.0));
    }
    assert_conversion_reads_as_raw(
        &config,
        &filled(&raw, &biased),
        &filled(&raw, &zeroed),
        label,
    );
}

/// Issue #3806, f32 cancellation: the bias a conversion owes its output
/// factor is scaled before its one add, so it survives next to a large
/// stored bias. With the weight at zero, a stored bias of `2^26` and an
/// output factor of `2^-26`, the reference adds exactly 1, and so does the
/// conversion; correcting `W' x + b` by `(factor - 1) * b` after the add
/// gives 0 instead (`2^-26 - 1` rounds to `-1`), the logits of the same
/// checkpoint with those biases at zero, which differ by far more than the
/// tolerance. This one covers the projections that write the residual
/// stream (`o_proj`, `mamba.out_proj`, `down_proj`); the next one those
/// that feed them, whose output a zero outer weight would hide.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn falcon_h1_mlx_lm_conversion_scales_owed_output_biases_before_adding_them() {
    assert_owed_biases_survive_cancellation(
        &["o_proj", "out_proj", "down_proj"],
        &[
            ("attention_out_multiplier", None),
            ("ssm_out_multiplier", None),
            ("mlp_multipliers", Some(1)),
        ],
        "o_proj, out_proj, down bias 2^26 x 2^-26",
    );
}

/// The same for `gate_proj` and all five `mamba.in_proj` segments
/// (`z, x, B, C, dt`), with the projections after them left as they are.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn falcon_h1_mlx_lm_conversion_scales_owed_inner_biases_before_adding_them() {
    let mut factors = vec![("mlp_multipliers", Some(0))];
    factors.extend((0..5).map(|segment| ("ssm_multipliers", Some(segment))));
    assert_owed_biases_survive_cancellation(
        &["gate_proj", "in_proj"],
        &factors,
        "gate, in_proj bias 2^26 x 2^-26",
    );
}

/// Issue #3806, f32 cancellation on V: the conversion's `W_v x` is scaled by
/// `attention_in_multiplier` before `b_v` is added once. With `q_proj`,
/// `k_proj` and `v_proj` at zero, `b_v = 1` and `attention_in_multiplier =
/// 2^26`, the reference V is exactly 1, and so is the conversion's;
/// `attention_in * v + (1 - attention_in) * b_v` gives 0 instead (`1 - 2^26`
/// rounds to `-2^26`), the logits of the same checkpoint with `b_v = 0`.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn falcon_h1_mlx_lm_conversion_scales_w_v_x_before_adding_b_v() {
    let raw = raw_falcon_checkpoint(false);
    let mut config = conversion_config(false, None);
    config["attention_in_multiplier"] = serde_json::json!(2f32.powi(26));
    let values = |b_v: f32| -> Vec<(String, f32)> {
        vec![
            (".q_proj.weight".into(), 0.0),
            (".k_proj.weight".into(), 0.0),
            (".v_proj.weight".into(), 0.0),
            (".v_proj.bias".into(), b_v),
        ]
    };
    assert_conversion_reads_as_raw(
        &config,
        &filled(&raw, &values(1.0)),
        &filled(&raw, &values(0.0)),
        "V 2^26, b_v 1",
    );
}

/// Issue #3806: the tied head of an mlx-lm conversion applies a subnormal
/// `lm_head_multiplier / embedding_multiplier` rather than refusing or
/// flushing it. At `2^-126 / 2 = 2^-127` and `2^-110 / 2^20 = 2^-130` (both
/// exact), every prefill and ragged decode logit is the logit of the same
/// conversion with a ratio of 1.0 times the ratio, bit for bit wherever that
/// product is a normal f32 (a subnormal product may be flushed to zero by the
/// backend). The second pair puts every logit in the normal range, the first
/// one only some of them (`2 * 2^-127 = 2^-126`).
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn falcon_h1_mlx_lm_conversion_applies_a_subnormal_tied_logit_ratio() {
    let raw = raw_falcon_checkpoint(true);
    for (lm_head, embedding, all_normal) in [
        (f32::MIN_POSITIVE, 2.0, false),
        (2f32.powi(-110), 2f32.powi(20), true),
    ] {
        let ratio = lm_head / embedding;
        assert!(ratio != 0.0 && !ratio.is_normal(), "{ratio} is subnormal");
        let read = |lm_head: f32| {
            let mut config = conversion_config(true, None);
            config["lm_head_multiplier"] = serde_json::json!(lm_head);
            config["embedding_multiplier"] = serde_json::json!(embedding);
            let converted = mlx_lm_conversion(&raw, &Mup::of(&config));
            let dir = write_falcon_model(&config, &f32_entries(&converted));
            ragged_prefill_and_decode(dir.path())
        };
        let label = format!("{lm_head} / {embedding}");
        let base = read(embedding);
        let got = read(lm_head);
        largest_gap(&base, &base, &label);
        assert_eq!(got.len(), base.len(), "{label}: rows");
        let mut normal = 0;
        let mut total = 0;
        for (row, (g, b)) in got.iter().zip(&base).enumerate() {
            assert_eq!(g.len(), b.len(), "{label}: row {row} width");
            for (i, (g, b)) in g.iter().zip(b).enumerate() {
                total += 1;
                // Exact: the ratio is a power of two.
                let want = (f64::from(*b) * f64::from(ratio)) as f32;
                if want.is_normal() {
                    normal += 1;
                    assert_eq!(g.to_bits(), want.to_bits(), "{label}: row {row} logit {i}");
                } else {
                    assert!(
                        g.to_bits() == want.to_bits() || *g == 0.0,
                        "{label}: row {row} logit {i} is {g}, want {want} or a flushed zero"
                    );
                }
            }
        }
        eprintln!("{label}: {normal} of {total} logits normal, all bit-exact");
        if all_normal {
            assert_eq!(normal, total, "{label}: every logit is normal");
        } else {
            assert!(normal > 0, "{label}: some logit is normal");
        }
    }
}
