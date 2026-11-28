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

//! Load-time shape contract of a Lille 130M checkpoint. The MLX ops behind
//! `mlxcel_core` abort the whole process on a shape or broadcast error, and
//! the embedding gather does not bounds-check, so every tensor the forward
//! reads is checked against the config before any op touches it. The MLP width
//! is not stored in `config.json`; it is derived, so the `gate_proj` /
//! `up_proj` / `down_proj` shapes are what proves the derivation right.

use mlxcel_core::MlxArray;
use mlxcel_core::layers::{UnifiedEmbedding, UnifiedLinear};

use super::{Lille130mModel, ModelArgs};

/// Logical `[rows, cols]` of a stored matrix: a packed quantized plane holds
/// `32 / bits` values per `u32` word, so its logical width is
/// `packed * 32 / bits`. `None` for a rank other than 2 or a width that does
/// not unpack evenly.
fn logical_dims(weight: &MlxArray, bits: Option<i32>) -> Option<(i64, i64)> {
    let shape = mlxcel_core::array_shape(weight);
    let [rows, cols] = shape[..] else {
        return None;
    };
    let (rows, cols) = (i64::from(rows), i64::from(cols));
    match bits {
        None => Some((rows, cols)),
        Some(b) if b > 0 && (cols * 32) % i64::from(b) == 0 => {
            Some((rows, cols * 32 / i64::from(b)))
        }
        Some(_) => None,
    }
}

fn expect_dims(
    name: &str,
    got: Option<(i64, i64)>,
    rows: usize,
    cols: usize,
    hint: &str,
) -> Result<(), String> {
    let want = (rows as i64, cols as i64);
    if got == Some(want) {
        return Ok(());
    }
    Err(format!(
        "lille-130m: {name} has logical shape {got:?}, expected [{rows}, {cols}]{hint}"
    ))
}

pub(super) fn linear_dims(l: &UnifiedLinear) -> Option<(i64, i64)> {
    match l {
        UnifiedLinear::Quantized { weight, .. } => logical_dims(&weight.weight, Some(weight.bits)),
        UnifiedLinear::Regular(lin) => logical_dims(&lin.weight, None),
    }
}

fn embedding_dims(e: &UnifiedEmbedding) -> Option<(i64, i64)> {
    match e {
        UnifiedEmbedding::Quantized(q) => logical_dims(&q.weight, Some(q.bits)),
        UnifiedEmbedding::Regular(r) => logical_dims(&r.weight, None),
    }
}

/// `n` elements in rank 1. Any other extent broadcasts the activation it
/// scales into a different shape, or aborts on the broadcast.
pub(super) fn expect_norm_len(name: &str, w: &MlxArray, n: usize) -> Result<(), String> {
    let shape = mlxcel_core::array_shape(w);
    if shape == [n as i32] {
        return Ok(());
    }
    Err(format!(
        "lille-130m: {name} has shape {shape:?}, expected [{n}]"
    ))
}

/// Check every matrix of a built model against `args`. The embedding must
/// have exactly `vocab_size` rows: the server bounds request token ids by the
/// config vocabulary, and a shorter table would let a valid id gather past
/// its end on the GPU.
pub(super) fn check_matrices(model: &Lille130mModel, args: &ModelArgs) -> Result<(), String> {
    let hidden = args.n_embd;
    let head_dim = args.head_dim();
    let q_dim = args.n_head * head_dim;
    let qkv_rows = (args.n_head + 2 * args.n_kv_heads) * head_dim;
    let inter = args.mlp_hidden();
    let hint = format!(
        " (the MLP width is derived from n_embd {hidden} as {inter}; a checkpoint with another width cannot be loaded)"
    );
    expect_dims(
        "transformer.tok_embeddings.weight",
        embedding_dims(&model.tok_embeddings),
        args.vocab_size,
        hidden,
        "",
    )?;
    expect_norm_len("transformer.norm.weight", &model.norm.weight, hidden)?;
    for (i, layer) in model.layers.iter().enumerate() {
        let p = format!("transformer.layers.{i}");
        let (attn, ffn) = (&layer.attention, &layer.feed_forward);
        let qkv = attn.qkv.qkv_proj.fused().and_then(linear_dims);
        expect_dims(
            &format!("{p}.attention.qkv_proj.weight"),
            qkv,
            qkv_rows,
            hidden,
            "",
        )?;
        for (name, layer, rows, cols, hint) in [
            ("attention.out_proj", &attn.out_proj, hidden, q_dim, ""),
            (
                "feed_forward.gate_proj",
                &ffn.gate_proj,
                inter,
                hidden,
                hint.as_str(),
            ),
            (
                "feed_forward.up_proj",
                &ffn.up_proj,
                inter,
                hidden,
                hint.as_str(),
            ),
            (
                "feed_forward.down_proj",
                &ffn.down_proj,
                hidden,
                inter,
                hint.as_str(),
            ),
        ] {
            expect_dims(
                &format!("{p}.{name}.weight"),
                linear_dims(layer),
                rows,
                cols,
                hint,
            )?;
        }
        expect_norm_len(
            &format!("{p}.attention.norm.weight"),
            &attn.norm.weight,
            hidden,
        )?;
        expect_norm_len(
            &format!("{p}.feed_forward.norm.weight"),
            &ffn.norm.weight,
            hidden,
        )?;
    }
    Ok(())
}
