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

//! Prompt-cache snapshots for `qwen4_exp` (issue #2885).
//!
//! One [`ModelStateSnapshot`] tagged [`SNAPSHOT_FAMILY`] holds a sequence's
//! whole per-sequence state, every tensor at its stored dtype:
//!
//! | Key under `layer{i}.` | State |
//! |---|---|
//! | `kind` | linear or attention, checked against the model's layer |
//! | `conv_state`, `state_cache` | `GatedDeltaCache` |
//! | `ple.conv_state` | the PLE dilated convolution window |
//! | `ple.contexts` | the host-side n-gram contexts, see [`encode_contexts`] |
//! | `kv.keys`, `kv.values`, `kv.offset`, `kv.mode` | the QSA layer's `KVCache` |
//! | `qsa.raw_keys`, `qsa.positions`, `qsa.block_keys` | `QsaIndexCache` |
//!
//! The n-gram row table is never captured: a snapshot is per-sequence state,
//! so a restore works the same over the resident table and the external
//! (`ple_storage`) one.
//!
//! ## Speculative state
//!
//! A snapshot describes the state the sequence holds for exactly `token_len`
//! tokens. A verify block that has run but not yet been rewound leaves
//! positions past that length, so a capture whose attention offset differs
//! from `token_len` is refused with a named reason rather than stored under a
//! prefix it does not describe. The rollback log is deliberately not part of
//! a snapshot: the log unwinds into the forward that just ran on this
//! sequence, and a restored sequence has run none, so
//! [`Qwen4ExpModel::restore_sequence_snapshot`] installs an empty log and a
//! rewind past the restore point is refused instead of replayed against a
//! capture of some other state.
//!
//! ## Image and video requests
//!
//! Reuse is declined for them: [`Qwen4ExpModel::sequence_snapshot`] returns
//! `None` with a named reason while the sequence carries image or video MRoPE
//! state. Text-only sequences have no such state, and the whole conversation
//! suffix after a text-only restore takes the ordinary text positions. A
//! request with media therefore always prefills cold, the default behavior
//! without `--enable-vlm-prefix-cache`, and with the flag it finds no stored
//! entry to adopt.

use mlxcel_core::cache::{LayerState, Qwen4ExpSnapshotConfig, RecurrentState};
use mlxcel_core::generate::ModelStateSnapshot;
use mlxcel_core::{MlxArray, UniquePtr};

use super::qsa::QsaIndexCache;
use super::{PLE_CONV_SLOT, QSA_SLOTS};
#[cfg(test)]
use super::{Qwen4ExpCache, Qwen4ExpModel};
use crate::models::gated_delta::{GATED_DELTA_SLOTS, GatedDeltaCache};
use crate::models::kv_snapshot::{KvSnapshotNames, restore_standard, snapshot_standard};
#[cfg(test)]
use crate::models::recurrent_snapshot::push_optional;
use crate::models::recurrent_snapshot::{push_i32, restore_i32, restore_optional};

/// Family tag of every snapshot this module writes.
pub(crate) const SNAPSHOT_FAMILY: &str = "qwen4_exp";

/// Tensor-name vocabulary for the attention layers' KV cache. This family has
/// no rotating KV cache, so the second name is unused.
const KV_NAMES: KvSnapshotNames = KvSnapshotNames::new("Qwen4-Exp", "kv", "rotating");

const LAYER_KIND_LINEAR: i32 = 0;
const LAYER_KIND_ATTENTION: i32 = 1;

/// Which pieces of state a capture stores.
///
/// Production always stores all of them ([`SnapshotParts::ALL`]). The
/// snapshot tests switch one piece off. Without the n-gram contexts the
/// cold-prefill comparison fails: the text stays fluent and differs. Without
/// the block keys the logits still match, because the next selection
/// recomputes them from the stored raw keys and positions; they are stored
/// anyway so a restore holds exactly the state of a cold run and does not pay
/// for that recomputation.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SnapshotParts {
    /// The PLE n-gram contexts; when off the capture stores none.
    pub(crate) ple_contexts: bool,
    /// The QSA pooled block keys; when off the capture leaves them out.
    pub(crate) qsa_block_keys: bool,
}

#[cfg(test)]
impl SnapshotParts {
    pub(crate) const ALL: Self = Self {
        ple_contexts: true,
        qsa_block_keys: true,
    };
}

/// The contexts as one int32 tensor `[rows, len_0, tokens_0.., len_1, ..]`.
///
/// A single flat tensor keeps rows of different lengths and the empty state
/// representable without a zero-sized array, and the container already copes
/// with it. An empty cache encodes as `[0]`.
fn encode_contexts(contexts: &[Vec<i64>]) -> Result<UniquePtr<MlxArray>, String> {
    let mut encoded =
        Vec::with_capacity(1 + contexts.len() + contexts.iter().map(Vec::len).sum::<usize>());
    encoded.push(contexts.len() as i32);
    for row in contexts {
        encoded.push(row.len() as i32);
        for &token in row {
            let token = i32::try_from(token)
                .map_err(|_| format!("n-gram context token {token} does not fit int32"))?;
            encoded.push(token);
        }
    }
    Ok(mlxcel_core::from_slice_i32(
        &encoded,
        &[encoded.len() as i32],
    ))
}

/// Inverse of [`encode_contexts`]; `Err` names what is malformed.
fn decode_contexts(array: &MlxArray) -> Result<Vec<Vec<i64>>, String> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::INT32);
    mlxcel_core::eval(&array);
    let flat: Vec<i32> = mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
        .collect();
    let mut values = flat.iter().copied();
    let rows = values
        .next()
        .ok_or_else(|| "empty n-gram context tensor".to_string())?;
    let mut contexts = Vec::with_capacity(rows.max(0) as usize);
    for _ in 0..rows {
        let len = values
            .next()
            .ok_or_else(|| "truncated n-gram context tensor".to_string())?;
        let mut row = Vec::with_capacity(len.max(0) as usize);
        for _ in 0..len {
            let token = values
                .next()
                .ok_or_else(|| "truncated n-gram context tensor".to_string())?;
            row.push(i64::from(token));
        }
        contexts.push(row);
    }
    if values.next().is_some() {
        return Err("n-gram context tensor has trailing values".to_string());
    }
    Ok(contexts)
}

/// Whether a snapshot tensor belongs in a turn-boundary state checkpoint:
/// everything but the per-token attention rows (`kv.*`) and the QSA index
/// (`qsa.*`), which a longer snapshot of the same conversation carries.
pub(crate) fn is_checkpoint_tensor(name: &str) -> bool {
    !(name.contains(".kv.") || name.contains(".qsa."))
}

fn check_shape(
    layer: &str,
    what: &str,
    array: &MlxArray,
    expected: &[Option<i32>],
) -> Result<(), String> {
    let shape = mlxcel_core::array_shape(array);
    let matches = shape.len() == expected.len()
        && shape
            .iter()
            .zip(expected)
            .all(|(actual, wanted)| wanted.is_none_or(|wanted| wanted == *actual));
    if matches {
        Ok(())
    } else {
        Err(format!(
            "Qwen4-Exp snapshot restore, {layer}: {what} has shape {shape:?}, expected {expected:?}"
        ))
    }
}

#[cfg(test)]
impl Qwen4ExpModel {
    /// Copy `caches` into a snapshot of the state for `token_len` tokens.
    ///
    /// Used by: [`Self::sequence_snapshot`], the snapshot tests.
    pub(crate) fn capture_snapshot(
        &self,
        caches: &[Qwen4ExpCache],
        token_len: usize,
        parts: SnapshotParts,
    ) -> Result<ModelStateSnapshot, String> {
        let offset = Qwen4ExpCache::offset(caches);
        if usize::try_from(offset).ok() != Some(token_len) {
            return Err(format!(
                "attention offset is {offset} but the snapshot would describe {token_len} tokens (an unrewound speculative block or a prefix mismatch)"
            ));
        }
        let mut snapshot = ModelStateSnapshot::new(SNAPSHOT_FAMILY, token_len);
        push_i32(&mut snapshot, "layers", caches.len() as i32);
        for (idx, cache) in caches.iter().enumerate() {
            let prefix = format!("layer{idx}");
            match cache {
                Qwen4ExpCache::Linear { delta, ple } => {
                    push_i32(&mut snapshot, format!("{prefix}.kind"), LAYER_KIND_LINEAR);
                    delta.snapshot_into(&mut snapshot, &prefix);
                    if let Some(ple) = ple {
                        push_optional(
                            &mut snapshot,
                            format!("{prefix}.ple.conv_state"),
                            &ple.conv_state,
                        );
                        let contexts: &[Vec<i64>] = if parts.ple_contexts {
                            &ple.contexts
                        } else {
                            &[]
                        };
                        let encoded =
                            encode_contexts(contexts).map_err(|err| format!("{prefix}: {err}"))?;
                        snapshot.push_tensor(
                            format!("{prefix}.ple.contexts"),
                            encoded.as_ref().expect("from_slice_i32 returns an array"),
                        );
                    }
                }
                Qwen4ExpCache::Attention { kv, index } => {
                    push_i32(
                        &mut snapshot,
                        format!("{prefix}.kind"),
                        LAYER_KIND_ATTENTION,
                    );
                    snapshot_standard(kv, &mut snapshot, &prefix, KV_NAMES)?;
                    push_optional(
                        &mut snapshot,
                        format!("{prefix}.qsa.raw_keys"),
                        &index.raw_keys,
                    );
                    push_optional(
                        &mut snapshot,
                        format!("{prefix}.qsa.positions"),
                        &index.positions,
                    );
                    if parts.qsa_block_keys {
                        push_optional(
                            &mut snapshot,
                            format!("{prefix}.qsa.block_keys"),
                            &index.block_keys,
                        );
                    }
                }
            }
        }
        Ok(snapshot)
    }

    /// The caches `snapshot` describes, validated against this model. Fails
    /// with a named error on a foreign family, a layer-count or layer-kind
    /// mismatch, a shape that does not fit this configuration, or a KV mode
    /// other than the live one; the caller then runs a cold prefill.
    ///
    /// Used by: [`Self::restore_sequence_snapshot`], the snapshot tests.
    pub(crate) fn restore_snapshot_caches(
        &self,
        snapshot: &ModelStateSnapshot,
    ) -> Result<Vec<Qwen4ExpCache>, String> {
        if snapshot.family() != SNAPSHOT_FAMILY {
            return Err(format!(
                "cannot restore a {} snapshot into Qwen4-Exp",
                snapshot.family()
            ));
        }
        let token_len = i32::try_from(snapshot.token_len()).map_err(|_| {
            format!(
                "Qwen4-Exp snapshot restore: token length {} does not fit int32",
                snapshot.token_len()
            )
        })?;
        let layers = restore_i32(snapshot, "layers")
            .ok_or_else(|| "Qwen4-Exp snapshot restore: missing layer count".to_string())?;
        let mut caches = self.make_internal_caches();
        if layers as usize != caches.len() {
            return Err(format!(
                "Qwen4-Exp snapshot restore: layer count {layers} does not match the model's {}",
                caches.len()
            ));
        }
        let raw = &self.config.raw;
        let as_dim = |value: usize| Some(value as i32);
        for (idx, cache) in caches.iter_mut().enumerate() {
            let prefix = format!("layer{idx}");
            let kind = restore_i32(snapshot, format!("{prefix}.kind")).ok_or_else(|| {
                format!("Qwen4-Exp snapshot restore, {prefix}: missing layer kind")
            })?;
            match cache {
                Qwen4ExpCache::Linear { delta, ple } => {
                    if kind != LAYER_KIND_LINEAR {
                        return Err(format!(
                            "Qwen4-Exp snapshot restore, {prefix}: layer kind {kind} does not match a linear layer"
                        ));
                    }
                    self.restore_linear_layer(snapshot, &prefix, token_len, delta, ple)?;
                }
                Qwen4ExpCache::Attention { kv, index } => {
                    if kind != LAYER_KIND_ATTENTION {
                        return Err(format!(
                            "Qwen4-Exp snapshot restore, {prefix}: layer kind {kind} does not match an attention layer"
                        ));
                    }
                    for (name, array) in [
                        ("kv.keys", snapshot.tensor(&format!("{prefix}.kv.keys"))),
                        ("kv.values", snapshot.tensor(&format!("{prefix}.kv.values"))),
                    ] {
                        if let Some(array) = array {
                            check_shape(
                                &prefix,
                                name,
                                array,
                                &[
                                    Some(1),
                                    as_dim(raw.num_key_value_heads),
                                    None,
                                    as_dim(
                                        raw.head_dim
                                            .unwrap_or(raw.hidden_size / raw.num_attention_heads),
                                    ),
                                ],
                            )?;
                        }
                    }
                    restore_standard(kv, snapshot, &prefix, KV_NAMES)?;
                    if kv.offset != token_len {
                        return Err(format!(
                            "Qwen4-Exp snapshot restore, {prefix}: KV offset {} does not match the snapshot's {token_len} tokens",
                            kv.offset
                        ));
                    }
                    let head_dim = raw.indexer_head_dim as i32;
                    let raw_keys = snapshot
                        .tensor(&format!("{prefix}.qsa.raw_keys"))
                        .ok_or_else(|| {
                            format!("Qwen4-Exp snapshot restore, {prefix}: missing QSA raw keys")
                        })?;
                    check_shape(
                        &prefix,
                        "qsa.raw_keys",
                        raw_keys,
                        &[Some(1), Some(token_len), Some(head_dim)],
                    )?;
                    let positions = snapshot
                        .tensor(&format!("{prefix}.qsa.positions"))
                        .ok_or_else(|| {
                            format!("Qwen4-Exp snapshot restore, {prefix}: missing QSA positions")
                        })?;
                    check_shape(
                        &prefix,
                        "qsa.positions",
                        positions,
                        &[Some(3), Some(1), Some(token_len)],
                    )?;
                    if let Some(block_keys) = snapshot.tensor(&format!("{prefix}.qsa.block_keys")) {
                        check_shape(
                            &prefix,
                            "qsa.block_keys",
                            block_keys,
                            &[Some(1), Some(1), None, Some(head_dim)],
                        )?;
                        let blocks = mlxcel_core::array_shape(block_keys)[2];
                        let complete = token_len / raw.indexer_compress_ratio as i32;
                        if blocks > complete {
                            return Err(format!(
                                "Qwen4-Exp snapshot restore, {prefix}: {blocks} block keys for {complete} complete blocks"
                            ));
                        }
                    }
                    index.raw_keys = restore_optional(snapshot, format!("{prefix}.qsa.raw_keys"));
                    index.positions = restore_optional(snapshot, format!("{prefix}.qsa.positions"));
                    index.block_keys =
                        restore_optional(snapshot, format!("{prefix}.qsa.block_keys"));
                }
            }
        }
        Ok(caches)
    }

    /// The turn-boundary state checkpoint of a whole snapshot (issue #3047):
    /// every tensor except the attention layers' KV cache and QSA index.
    ///
    /// Those two hold one row per token, and a longer snapshot of the same
    /// conversation holds the same rows at its front, so
    /// [`Self::checkpoint_caches`] takes them from there. What stays is the
    /// state a longer snapshot cannot give back: the GatedDeltaNet state and
    /// convolution window, the PLE window and n-gram contexts, and the layer
    /// table that validates the rest.
    pub(crate) fn state_checkpoint(
        &self,
        snapshot: &ModelStateSnapshot,
    ) -> Option<ModelStateSnapshot> {
        if snapshot.family() != SNAPSHOT_FAMILY {
            return None;
        }
        Some(snapshot.subset(is_checkpoint_tensor))
    }

    /// The caches for `checkpoint.token_len()` tokens, built from a state
    /// checkpoint and a longer whole snapshot of the same conversation (issue
    /// #3047).
    ///
    /// The donor is restored and validated like any snapshot, its attention
    /// layers are cut back to the checkpoint's length with the same trim the
    /// speculative rollback uses (KV rows, QSA raw keys and positions, and the
    /// block summaries of blocks no longer complete), and every linear layer
    /// takes the checkpoint's state. `Err` names what does not fit; nothing is
    /// installed.
    ///
    /// Used by: [`Self::restore_sequence_checkpoint`], the checkpoint tests.
    pub(crate) fn checkpoint_caches(
        &self,
        checkpoint: &ModelStateSnapshot,
        donor: &ModelStateSnapshot,
    ) -> Result<Vec<Qwen4ExpCache>, String> {
        if checkpoint.family() != SNAPSHOT_FAMILY {
            return Err(format!(
                "cannot restore a {} checkpoint into Qwen4-Exp",
                checkpoint.family()
            ));
        }
        let keep = checkpoint.token_len();
        let have = donor.token_len();
        if keep == 0 || keep > have {
            return Err(format!(
                "Qwen4-Exp checkpoint restore: a {keep}-token checkpoint cannot be rebuilt from a {have}-token snapshot"
            ));
        }
        let keep = i32::try_from(keep)
            .map_err(|_| format!("Qwen4-Exp checkpoint restore: {keep} does not fit int32"))?;
        let trim = i32::try_from(have)
            .map_err(|_| format!("Qwen4-Exp checkpoint restore: {have} does not fit int32"))?
            - keep;
        let mut caches = self.restore_snapshot_caches(donor)?;
        let layers = restore_i32(checkpoint, "layers")
            .ok_or_else(|| "Qwen4-Exp checkpoint restore: missing layer count".to_string())?;
        if layers as usize != caches.len() {
            return Err(format!(
                "Qwen4-Exp checkpoint restore: layer count {layers} does not match the model's {}",
                caches.len()
            ));
        }
        for (idx, cache) in caches.iter_mut().enumerate() {
            let prefix = format!("layer{idx}");
            let kind = restore_i32(checkpoint, format!("{prefix}.kind")).ok_or_else(|| {
                format!("Qwen4-Exp checkpoint restore, {prefix}: missing layer kind")
            })?;
            match cache {
                Qwen4ExpCache::Linear { delta, ple } => {
                    if kind != LAYER_KIND_LINEAR {
                        return Err(format!(
                            "Qwen4-Exp checkpoint restore, {prefix}: layer kind {kind} does not match a linear layer"
                        ));
                    }
                    self.restore_linear_layer(checkpoint, &prefix, keep, delta, ple)?;
                }
                Qwen4ExpCache::Attention { .. } => {
                    if kind != LAYER_KIND_ATTENTION {
                        return Err(format!(
                            "Qwen4-Exp checkpoint restore, {prefix}: layer kind {kind} does not match an attention layer"
                        ));
                    }
                    if trim > 0 {
                        self.layers[idx].trim_cache_to_prefill_state(cache, trim)?;
                    }
                    if let Qwen4ExpCache::Attention { kv, index } = cache
                        && (kv.offset != keep || index.len() != keep)
                    {
                        return Err(format!(
                            "Qwen4-Exp checkpoint restore, {prefix}: attention holds {} rows and the index {} after the cut to {keep}",
                            kv.offset,
                            index.len()
                        ));
                    }
                }
            }
        }
        Ok(caches)
    }

    /// Restores a linear layer's state into `RecurrentState`, validated against `cfg`.
    fn restore_linear_layer(
        &self,
        snapshot: &ModelStateSnapshot,
        prefix: &str,
        token_len: i32,
        delta: &mut GatedDeltaCache,
        ple: &mut Option<super::ple::PleCache>,
    ) -> Result<(), String> {
        restore_linear_parts(
            snapshot,
            prefix,
            token_len,
            self.snapshot_config(),
            delta,
            ple,
        )
    }
}

fn restore_linear_parts(
    snapshot: &ModelStateSnapshot,
    prefix: &str,
    token_len: i32,
    cfg: Qwen4ExpSnapshotConfig,
    delta: &mut GatedDeltaCache,
    ple: &mut Option<super::ple::PleCache>,
) -> Result<(), String> {
    let as_dim = |value: usize| Some(value as i32);
    if let Some(state) = snapshot.tensor(&format!("{prefix}.state_cache")) {
        check_shape(
            prefix,
            "state_cache",
            state,
            &[
                Some(1),
                as_dim(cfg.linear_num_value_heads),
                as_dim(cfg.linear_value_head_dim),
                as_dim(cfg.linear_key_head_dim),
            ],
        )?;
    }
    if let Some(window) = snapshot.tensor(&format!("{prefix}.conv_state")) {
        let conv_dim = 2 * cfg.linear_key_head_dim * cfg.linear_num_key_heads
            + cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        check_shape(
            prefix,
            "conv_state",
            window,
            &[
                Some(1),
                as_dim(cfg.linear_conv_kernel_dim - 1),
                as_dim(conv_dim),
            ],
        )?;
    }
    if token_len > 0
        && (snapshot.tensor(&format!("{prefix}.state_cache")).is_none()
            || snapshot.tensor(&format!("{prefix}.conv_state")).is_none())
    {
        return Err(format!(
            "Qwen4-Exp snapshot restore, {prefix}: missing GatedDeltaNet state for {token_len} tokens"
        ));
    }
    *delta = GatedDeltaCache::new();
    delta.restore_from(snapshot, prefix);
    if let Some(ple) = ple {
        let window_rows = (cfg.ple_conv_kernel_size as i32 - 1) * cfg.ngram_size as i32;
        if let Some(window) = snapshot.tensor(&format!("{prefix}.ple.conv_state")) {
            check_shape(
                prefix,
                "ple.conv_state",
                window,
                &[Some(1), Some(window_rows), None],
            )?;
        }
        if token_len > 0
            && snapshot
                .tensor(&format!("{prefix}.ple.conv_state"))
                .is_none()
        {
            return Err(format!(
                "Qwen4-Exp snapshot restore, {prefix}: missing PLE window for {token_len} tokens"
            ));
        }
        ple.conv_state = restore_optional(snapshot, format!("{prefix}.ple.conv_state"));
        let contexts = snapshot
            .tensor(&format!("{prefix}.ple.contexts"))
            .ok_or_else(|| {
                format!("Qwen4-Exp snapshot restore, {prefix}: missing n-gram contexts")
            })?;
        ple.contexts = decode_contexts(contexts)
            .map_err(|err| format!("Qwen4-Exp snapshot restore, {prefix}: {err}"))?;
        let context_len = cfg.ngram_size - 1;
        if ple.contexts.iter().any(|row| row.len() != context_len) {
            return Err(format!(
                "Qwen4-Exp snapshot restore, {prefix}: n-gram contexts are not {context_len} tokens long"
            ));
        }
    }
    Ok(())
}

fn restore_linear_recurrent(
    rec: &mut RecurrentState,
    snapshot: &ModelStateSnapshot,
    prefix: &str,
    token_len: i32,
    cfg: Qwen4ExpSnapshotConfig,
) -> Result<(), String> {
    let mut delta = GatedDeltaCache::new();
    let has_ple = rec.token_contexts.is_some();
    let mut ple = has_ple.then(super::ple::PleCache::default);
    restore_linear_parts(snapshot, prefix, token_len, cfg, &mut delta, &mut ple)?;
    rec.put(GATED_DELTA_SLOTS[0], delta.conv_state);
    rec.put(GATED_DELTA_SLOTS[1], delta.state_cache);
    rec.offset = delta.offset;
    if let Some(ple) = ple {
        rec.put(PLE_CONV_SLOT, ple.conv_state);
        rec.token_contexts = Some(ple.contexts);
    }
    Ok(())
}

/// Capture scheduler-owned `layers` into a `qwen4_exp` snapshot with the exact
/// tensor names, shapes and scalars the model-owned encoder writes (issue #3327).
pub(crate) fn snapshot_layer_state(
    layers: &[LayerState],
    token_len: usize,
) -> Result<ModelStateSnapshot, String> {
    let offset = layers
        .iter()
        .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
        .unwrap_or(0);
    if usize::try_from(offset).ok() != Some(token_len) {
        return Err(format!(
            "attention offset is {offset} but the snapshot would describe {token_len} tokens (an unrewound speculative block or a prefix mismatch)"
        ));
    }
    let mut snapshot = ModelStateSnapshot::new(SNAPSHOT_FAMILY, token_len);
    push_i32(&mut snapshot, "layers", layers.len() as i32);
    for (idx, layer) in layers.iter().enumerate() {
        let prefix = format!("layer{idx}");
        match layer {
            LayerState::Recurrent(rec) => {
                push_i32(&mut snapshot, format!("{prefix}.kind"), LAYER_KIND_LINEAR);
                if let Some(conv) = rec.get(GATED_DELTA_SLOTS[0]) {
                    snapshot.push_tensor(format!("{prefix}.conv_state"), conv);
                }
                if let Some(state) = rec.get(GATED_DELTA_SLOTS[1]) {
                    snapshot.push_tensor(format!("{prefix}.state_cache"), state);
                }
                if let Some(contexts) = &rec.token_contexts {
                    if let Some(ple_conv) = rec.get(PLE_CONV_SLOT) {
                        snapshot.push_tensor(format!("{prefix}.ple.conv_state"), ple_conv);
                    }
                    let encoded =
                        encode_contexts(contexts).map_err(|err| format!("{prefix}: {err}"))?;
                    snapshot.push_tensor(
                        format!("{prefix}.ple.contexts"),
                        encoded.as_ref().expect("from_slice_i32 returns an array"),
                    );
                }
            }
            LayerState::KvWithAux { kv, aux } => {
                push_i32(
                    &mut snapshot,
                    format!("{prefix}.kind"),
                    LAYER_KIND_ATTENTION,
                );
                snapshot_standard(kv, &mut snapshot, &prefix, KV_NAMES)?;
                if let Some(raw_keys) = aux.get(QSA_SLOTS[0]) {
                    snapshot.push_tensor(format!("{prefix}.qsa.raw_keys"), raw_keys);
                }
                if let Some(positions) = aux.get(QSA_SLOTS[1]) {
                    snapshot.push_tensor(format!("{prefix}.qsa.positions"), positions);
                }
                if let Some(block_keys) = aux.get(QSA_SLOTS[2]) {
                    snapshot.push_tensor(format!("{prefix}.qsa.block_keys"), block_keys);
                }
            }
            other => {
                return Err(format!(
                    "Qwen4-Exp snapshot, {prefix}: unexpected {} layer storage",
                    other.storage_name()
                ));
            }
        }
    }
    Ok(snapshot)
}

/// Restore `snapshot` into `fresh` scheduler-owned `LayerState`s, validating
/// every shape and scalar against `cfg`.
pub(crate) fn restore_layer_state(
    mut fresh: Vec<LayerState>,
    snapshot: &ModelStateSnapshot,
    cfg: Qwen4ExpSnapshotConfig,
) -> Result<Vec<LayerState>, String> {
    if snapshot.family() != SNAPSHOT_FAMILY {
        return Err(format!(
            "cannot restore a {} snapshot into Qwen4-Exp",
            snapshot.family()
        ));
    }
    let token_len = i32::try_from(snapshot.token_len()).map_err(|_| {
        format!(
            "Qwen4-Exp snapshot restore: token length {} does not fit int32",
            snapshot.token_len()
        )
    })?;
    let layers = restore_i32(snapshot, "layers")
        .ok_or_else(|| "Qwen4-Exp snapshot restore: missing layer count".to_string())?;
    if layers as usize != fresh.len() {
        return Err(format!(
            "Qwen4-Exp snapshot restore: layer count {layers} does not match the model's {}",
            fresh.len()
        ));
    }
    let as_dim = |value: usize| Some(value as i32);
    for (idx, layer) in fresh.iter_mut().enumerate() {
        let prefix = format!("layer{idx}");
        let kind = restore_i32(snapshot, format!("{prefix}.kind"))
            .ok_or_else(|| format!("Qwen4-Exp snapshot restore, {prefix}: missing layer kind"))?;
        match layer {
            LayerState::Recurrent(rec) => {
                if kind != LAYER_KIND_LINEAR {
                    return Err(format!(
                        "Qwen4-Exp snapshot restore, {prefix}: layer kind {kind} does not match a linear layer"
                    ));
                }
                restore_linear_recurrent(rec, snapshot, &prefix, token_len, cfg)?;
            }
            LayerState::KvWithAux { kv, aux } => {
                if kind != LAYER_KIND_ATTENTION {
                    return Err(format!(
                        "Qwen4-Exp snapshot restore, {prefix}: layer kind {kind} does not match an attention layer"
                    ));
                }
                for (name, array) in [
                    ("kv.keys", snapshot.tensor(&format!("{prefix}.kv.keys"))),
                    ("kv.values", snapshot.tensor(&format!("{prefix}.kv.values"))),
                ] {
                    if let Some(array) = array {
                        check_shape(
                            &prefix,
                            name,
                            array,
                            &[
                                Some(1),
                                as_dim(cfg.num_key_value_heads),
                                None,
                                as_dim(cfg.head_dim),
                            ],
                        )?;
                    }
                }
                restore_standard(kv, snapshot, &prefix, KV_NAMES)?;
                if kv.offset != token_len {
                    return Err(format!(
                        "Qwen4-Exp snapshot restore, {prefix}: KV offset {} does not match the snapshot's {token_len} tokens",
                        kv.offset
                    ));
                }
                let head_dim = cfg.indexer_head_dim as i32;
                let raw_keys = snapshot
                    .tensor(&format!("{prefix}.qsa.raw_keys"))
                    .ok_or_else(|| {
                        format!("Qwen4-Exp snapshot restore, {prefix}: missing QSA raw keys")
                    })?;
                check_shape(
                    &prefix,
                    "qsa.raw_keys",
                    raw_keys,
                    &[Some(1), Some(token_len), Some(head_dim)],
                )?;
                let positions = snapshot
                    .tensor(&format!("{prefix}.qsa.positions"))
                    .ok_or_else(|| {
                        format!("Qwen4-Exp snapshot restore, {prefix}: missing QSA positions")
                    })?;
                check_shape(
                    &prefix,
                    "qsa.positions",
                    positions,
                    &[Some(3), Some(1), Some(token_len)],
                )?;
                if let Some(block_keys) = snapshot.tensor(&format!("{prefix}.qsa.block_keys")) {
                    check_shape(
                        &prefix,
                        "qsa.block_keys",
                        block_keys,
                        &[Some(1), Some(1), None, Some(head_dim)],
                    )?;
                    let blocks = mlxcel_core::array_shape(block_keys)[2];
                    let complete = token_len / cfg.indexer_compress_ratio as i32;
                    if blocks > complete {
                        return Err(format!(
                            "Qwen4-Exp snapshot restore, {prefix}: {blocks} block keys for {complete} complete blocks"
                        ));
                    }
                }
                aux.put(
                    QSA_SLOTS[0],
                    restore_optional(snapshot, format!("{prefix}.qsa.raw_keys")),
                );
                aux.put(
                    QSA_SLOTS[1],
                    restore_optional(snapshot, format!("{prefix}.qsa.positions")),
                );
                aux.put(
                    QSA_SLOTS[2],
                    restore_optional(snapshot, format!("{prefix}.qsa.block_keys")),
                );
                aux.offset = token_len;
            }
            other => {
                return Err(format!(
                    "Qwen4-Exp snapshot restore, {prefix}: unexpected {} layer storage",
                    other.storage_name()
                ));
            }
        }
    }
    Ok(fresh)
}

/// Rebuild `fresh` scheduler-owned `LayerState`s from a turn-boundary state
/// checkpoint and a longer donor snapshot (issue #3047, #3327).
pub(crate) fn restore_layer_state_from_checkpoint(
    fresh: Vec<LayerState>,
    checkpoint: &ModelStateSnapshot,
    donor: &ModelStateSnapshot,
    cfg: Qwen4ExpSnapshotConfig,
) -> Result<Vec<LayerState>, String> {
    if checkpoint.family() != SNAPSHOT_FAMILY {
        return Err(format!(
            "cannot restore a {} checkpoint into Qwen4-Exp",
            checkpoint.family()
        ));
    }
    let keep = checkpoint.token_len();
    let have = donor.token_len();
    if keep == 0 || keep > have {
        return Err(format!(
            "Qwen4-Exp checkpoint restore: a {keep}-token checkpoint cannot be rebuilt from a {have}-token snapshot"
        ));
    }
    let keep = i32::try_from(keep)
        .map_err(|_| format!("Qwen4-Exp checkpoint restore: {keep} does not fit int32"))?;
    let trim = i32::try_from(have)
        .map_err(|_| format!("Qwen4-Exp checkpoint restore: {have} does not fit int32"))?
        - keep;
    let mut state = restore_layer_state(fresh, donor, cfg)?;
    let layers = restore_i32(checkpoint, "layers")
        .ok_or_else(|| "Qwen4-Exp checkpoint restore: missing layer count".to_string())?;
    if layers as usize != state.len() {
        return Err(format!(
            "Qwen4-Exp checkpoint restore: layer count {layers} does not match the model's {}",
            state.len()
        ));
    }
    for (idx, layer) in state.iter_mut().enumerate() {
        let prefix = format!("layer{idx}");
        let kind = restore_i32(checkpoint, format!("{prefix}.kind"))
            .ok_or_else(|| format!("Qwen4-Exp checkpoint restore, {prefix}: missing layer kind"))?;
        match layer {
            LayerState::Recurrent(rec) => {
                if kind != LAYER_KIND_LINEAR {
                    return Err(format!(
                        "Qwen4-Exp checkpoint restore, {prefix}: layer kind {kind} does not match a linear layer"
                    ));
                }
                restore_linear_recurrent(rec, checkpoint, &prefix, keep, cfg)?;
            }
            LayerState::KvWithAux { kv, aux } => {
                if kind != LAYER_KIND_ATTENTION {
                    return Err(format!(
                        "Qwen4-Exp checkpoint restore, {prefix}: layer kind {kind} does not match an attention layer"
                    ));
                }
                let mut index = QsaIndexCache {
                    raw_keys: aux.take(QSA_SLOTS[0]),
                    positions: aux.take(QSA_SLOTS[1]),
                    block_keys: aux.take(QSA_SLOTS[2]),
                };
                if trim > 0 {
                    kv.trim(trim);
                    index.trim(trim, cfg.indexer_compress_ratio as i32, true);
                    if index.len() / cfg.indexer_compress_ratio as i32
                        <= cfg.indexer_block_topk as i32
                    {
                        index.block_keys = None;
                    }
                }
                let index_len = index.len();
                aux.put(QSA_SLOTS[0], index.raw_keys);
                aux.put(QSA_SLOTS[1], index.positions);
                aux.put(QSA_SLOTS[2], index.block_keys);
                aux.offset = index_len;
                if kv.offset != keep || index_len != keep {
                    return Err(format!(
                        "Qwen4-Exp checkpoint restore, {prefix}: attention holds {} rows and the index {} after the cut to {keep}",
                        kv.offset, index_len
                    ));
                }
            }
            other => {
                return Err(format!(
                    "Qwen4-Exp checkpoint restore, {prefix}: unexpected {} layer storage",
                    other.storage_name()
                ));
            }
        }
    }
    Ok(state)
}
