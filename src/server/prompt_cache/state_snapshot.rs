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

//! Snapshot, restore, truncation and turn-boundary checkpoints of
//! scheduler-owned sequence state (issue #3254, ADR 0010).
//!
//! A scheduler-owned family reports one [`LayerStateKind`] per layer and the
//! pool holds one [`LayerState`] per layer. Everything the prompt cache does
//! with a sequence's state is written here once, over that per-layer storage,
//! instead of once per family inside the model wrapper:
//!
//! | Layer kind | Whole snapshot | Truncation | Checkpoint |
//! |---|---|---|---|
//! | `Full` | every row | always | rebuilt from the donor, cut back |
//! | `Sliding` | the ring and its scalars | while the ring is unwrapped | the ring itself (#3255) |
//! | `Chunked` | the visible chunk and its scalars | while the front is untrimmed | none |
//! | `Recurrent` | every slot | never | the slots themselves (#3047) |
//! | `Composite` | each part under `layer{i}` (or `.part{j}`) | when every part truncates | per-part checkpoint |
//! | `None` | nothing | always | nothing, restores fresh |
//!
//! No tensor is encoded here. The encoders are the ones the model-owned
//! families use (`models::kv_snapshot`, `models::kv_ring_checkpoint`,
//! `models::hybrid_snapshot`), selected by the family's
//! [`LayerStateSnapshotSpec`], so a snapshot written by this path has the
//! tensor names, shapes and scalars the family stored before it was migrated.
//!
//! A restore fills a fresh state vector and returns it. The caller installs
//! it only on `Ok`, so a mismatch leaves the sequence untouched and the
//! scheduler falls back to a cold prefill.

use crate::models::kv_snapshot::{self, KvSnapshotNames};
use crate::models::recurrent_snapshot::{push_optional, restore_optional};
use crate::models::{hybrid_snapshot, kv_ring_checkpoint};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateKind, LayerStateSnapshotSpec,
    RecurrentState,
};
use mlxcel_core::generate::ModelStateSnapshot;
use mlxcel_core::layers::{KVCache, RotatingKVCache};

/// Whether a composite layer's parts can share the layer's `layer{i}` prefix
/// without colliding: no nested composite and at most one part of each storage
/// category (full, sliding, chunked, recurrent). When two parts share a
/// category, each part gets a `.part{j}` sub-prefix so tensor names stay unique.
fn composite_uses_flat_prefix_kinds(parts: &[LayerStateKind]) -> bool {
    let (mut full, mut sliding, mut chunked, mut recurrent) = (0usize, 0usize, 0usize, 0usize);
    for kind in parts {
        match kind {
            LayerStateKind::Full => full += 1,
            LayerStateKind::Sliding { .. } => sliding += 1,
            LayerStateKind::Chunked { .. } => chunked += 1,
            LayerStateKind::Recurrent => recurrent += 1,
            LayerStateKind::FullAndRecurrent => {
                full += 1;
                recurrent += 1;
            }
            LayerStateKind::None => {}
            LayerStateKind::Composite(_) => return false,
        }
    }
    full <= 1 && sliding <= 1 && chunked <= 1 && recurrent <= 1
}

fn composite_uses_flat_prefix_states(parts: &[LayerState]) -> bool {
    let (mut full, mut sliding, mut chunked, mut recurrent) = (0usize, 0usize, 0usize, 0usize);
    for state in parts {
        match state {
            LayerState::Kv(_) => full += 1,
            LayerState::Rotating(_) | LayerState::PagedSliding(_) => sliding += 1,
            LayerState::Chunked(_) => chunked += 1,
            LayerState::Recurrent(_) => recurrent += 1,
            LayerState::KvWithAux { .. } | LayerState::KvAndRecurrent { .. } => {
                full += 1;
                recurrent += 1;
            }
            LayerState::Empty => {}
            LayerState::Composite(_) => return false,
        }
    }
    full <= 1 && sliding <= 1 && chunked <= 1 && recurrent <= 1
}

fn has_buffered_rotating_cache(layer: &LayerState) -> bool {
    match layer {
        LayerState::Rotating(cache) => cache.buffer_size > 0,
        LayerState::Composite(parts) => parts.iter().any(has_buffered_rotating_cache),
        _ => false,
    }
}

fn composite_part_prefix(prefix: &str, flat: bool, part_idx: usize) -> String {
    if flat {
        prefix.to_string()
    } else {
        format!("{prefix}.part{part_idx}")
    }
}

/// What the generic snapshot code needs to know about a family: its snapshot
/// vocabulary and its per-layer kinds.
#[derive(Debug, Clone)]
pub(crate) struct StatePolicy {
    spec: LayerStateSnapshotSpec,
    kinds: Vec<LayerStateKind>,
}

impl StatePolicy {
    pub(crate) fn new(spec: LayerStateSnapshotSpec, kinds: Vec<LayerStateKind>) -> Self {
        Self { spec, kinds }
    }

    fn label(&self) -> &'static str {
        self.spec.label
    }

    /// The `kv_snapshot` name table of a windowed family.
    fn windowed_names(&self) -> Option<KvSnapshotNames> {
        match self.spec.encoding {
            LayerStateEncoding::Windowed { standard, rotating } => {
                Some(KvSnapshotNames::new(self.spec.label, standard, rotating))
            }
            LayerStateEncoding::Chunked { .. }
            | LayerStateEncoding::Hybrid
            | LayerStateEncoding::Qwen4Exp(_)
            | LayerStateEncoding::RecurrentHybrid { .. }
            | LayerStateEncoding::LiveWindowAndRecurrent => None,
        }
    }

    /// The `kv_snapshot` name table of a chunked family.
    fn chunked_names(&self) -> Option<KvSnapshotNames> {
        match self.spec.encoding {
            LayerStateEncoding::Chunked { standard, chunked } => Some(
                KvSnapshotNames::new(self.spec.label, standard, "rotating").with_chunked(chunked),
            ),
            LayerStateEncoding::Windowed { .. }
            | LayerStateEncoding::Hybrid
            | LayerStateEncoding::Qwen4Exp(_)
            | LayerStateEncoding::RecurrentHybrid { .. }
            | LayerStateEncoding::LiveWindowAndRecurrent => None,
        }
    }

    fn rotating_names(&self, rotating: &'static str) -> KvSnapshotNames {
        KvSnapshotNames::new(self.spec.label, "attention", rotating)
    }

    fn check_family(&self, snapshot: &ModelStateSnapshot) -> Result<(), String> {
        if snapshot.family() == self.spec.family {
            Ok(())
        } else {
            Err(format!(
                "cannot restore {} snapshot into {}",
                snapshot.family(),
                self.label()
            ))
        }
    }

    /// The layer count and every layer's storage must be what the family's
    /// table says, before anything is read from or written to it.
    fn check_layers(&self, layers: &[LayerState]) -> Result<(), String> {
        if layers.len() != self.kinds.len() {
            return Err(format!(
                "{} state: {} layers of state, the model has {}",
                self.label(),
                layers.len(),
                self.kinds.len()
            ));
        }
        for (layer_idx, (layer, kind)) in layers.iter().zip(&self.kinds).enumerate() {
            if !layer.matches_kind(kind) {
                return Err(format!(
                    "{} state layer{layer_idx}: holds {} storage, the model declares {kind:?}",
                    self.label(),
                    layer.storage_name()
                ));
            }
        }
        Ok(())
    }

    fn unsupported(&self, layer_idx: usize, layer: &LayerState) -> String {
        format!(
            "{} state layer{layer_idx}: {} storage has no {:?} snapshot encoding",
            self.label(),
            layer.storage_name(),
            self.spec.encoding
        )
    }

    fn snapshot_layer(
        &self,
        layer_idx: usize,
        layer: &LayerState,
        prefix: &str,
        snapshot: &mut ModelStateSnapshot,
    ) -> Result<(), String> {
        match (layer, self.spec.encoding) {
            (LayerState::Empty, _) => Ok(()),
            (LayerState::Kv(cache), LayerStateEncoding::Windowed { standard, rotating }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, rotating);
                kv_snapshot::snapshot_standard(cache, snapshot, prefix, names)
            }
            (LayerState::Rotating(cache), LayerStateEncoding::Windowed { standard, rotating }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, rotating);
                kv_snapshot::snapshot_rotating(cache, snapshot, prefix, names)
            }
            (LayerState::Kv(cache), LayerStateEncoding::Chunked { standard, chunked }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, "rotating")
                    .with_chunked(chunked);
                kv_snapshot::snapshot_standard(cache, snapshot, prefix, names)
            }
            (LayerState::Chunked(cache), LayerStateEncoding::Chunked { standard, chunked }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, "rotating")
                    .with_chunked(chunked);
                kv_snapshot::snapshot_chunked(cache, snapshot, prefix, names)
            }
            (LayerState::Kv(cache), LayerStateEncoding::Hybrid) => {
                hybrid_snapshot::snapshot_attention(cache, snapshot, prefix)
            }
            (LayerState::Recurrent(state), LayerStateEncoding::Hybrid) => {
                hybrid_snapshot::snapshot_recurrent(state, snapshot, prefix);
                Ok(())
            }
            (
                LayerState::Kv(cache),
                LayerStateEncoding::RecurrentHybrid {
                    attention: Some(seg),
                    attention_modes,
                    ..
                },
            ) => {
                if attention_modes {
                    debug_assert_eq!(seg, "attention");
                    hybrid_snapshot::snapshot_attention(cache, snapshot, prefix)
                } else {
                    snapshot_plain_attention(cache, snapshot, prefix, seg);
                    Ok(())
                }
            }
            (
                LayerState::Rotating(cache),
                LayerStateEncoding::RecurrentHybrid {
                    rotating: Some(rot),
                    ..
                },
            ) => kv_snapshot::snapshot_rotating(cache, snapshot, prefix, self.rotating_names(rot)),
            (
                LayerState::Recurrent(state),
                LayerStateEncoding::RecurrentHybrid { recurrent, .. },
            ) => {
                snapshot_recurrent_slots(state, snapshot, prefix, recurrent);
                Ok(())
            }
            (
                LayerState::KvAndRecurrent { kv, recurrent },
                LayerStateEncoding::RecurrentHybrid {
                    attention: Some(seg),
                    attention_modes,
                    recurrent: rec_seg,
                    ..
                },
            ) => {
                snapshot_recurrent_slots(recurrent, snapshot, prefix, rec_seg);
                if attention_modes {
                    debug_assert_eq!(seg, "attention");
                    hybrid_snapshot::snapshot_attention(kv, snapshot, prefix)
                } else {
                    snapshot_plain_attention(kv, snapshot, prefix, seg);
                    Ok(())
                }
            }
            (
                LayerState::KvAndRecurrent { kv, recurrent },
                LayerStateEncoding::LiveWindowAndRecurrent,
            ) => {
                snapshot_live_window_and_recurrent(kv, recurrent, snapshot, prefix);
                Ok(())
            }
            (LayerState::Composite(parts), _) => {
                let flat = composite_uses_flat_prefix_states(parts);
                for (part_idx, part) in parts.iter().enumerate() {
                    let sub_prefix = composite_part_prefix(prefix, flat, part_idx);
                    self.snapshot_layer(layer_idx, part, &sub_prefix, snapshot)?;
                }
                Ok(())
            }
            _ => Err(self.unsupported(layer_idx, layer)),
        }
    }

    fn restore_layer(
        &self,
        layer_idx: usize,
        layer: &mut LayerState,
        prefix: &str,
        snapshot: &ModelStateSnapshot,
    ) -> Result<(), String> {
        match (&mut *layer, self.spec.encoding) {
            (LayerState::Empty, _) => return Ok(()),
            (LayerState::Kv(cache), LayerStateEncoding::Windowed { standard, rotating }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, rotating);
                kv_snapshot::restore_standard(cache, snapshot, prefix, names)?;
            }
            (LayerState::Rotating(cache), LayerStateEncoding::Windowed { standard, rotating }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, rotating);
                kv_snapshot::restore_rotating(cache, snapshot, prefix, names)?;
            }
            (LayerState::Kv(cache), LayerStateEncoding::Chunked { standard, chunked }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, "rotating")
                    .with_chunked(chunked);
                kv_snapshot::restore_standard(cache, snapshot, prefix, names)?;
            }
            (LayerState::Chunked(cache), LayerStateEncoding::Chunked { standard, chunked }) => {
                let names = KvSnapshotNames::new(self.spec.label, standard, "rotating")
                    .with_chunked(chunked);
                kv_snapshot::restore_chunked(cache, snapshot, prefix, names)?;
            }
            (LayerState::Kv(cache), LayerStateEncoding::Hybrid) => {
                hybrid_snapshot::restore_attention(cache, snapshot, prefix)?;
            }
            (LayerState::Recurrent(state), LayerStateEncoding::Hybrid) => {
                hybrid_snapshot::restore_recurrent(state, snapshot, prefix);
            }
            (
                LayerState::Kv(cache),
                LayerStateEncoding::RecurrentHybrid {
                    attention: Some(seg),
                    attention_modes,
                    ..
                },
            ) => {
                if attention_modes {
                    debug_assert_eq!(seg, "attention");
                    hybrid_snapshot::restore_attention(cache, snapshot, prefix)?;
                } else {
                    restore_plain_attention(cache, snapshot, prefix, seg);
                }
            }
            (
                LayerState::Rotating(cache),
                LayerStateEncoding::RecurrentHybrid {
                    rotating: Some(rot),
                    ..
                },
            ) => {
                kv_snapshot::restore_rotating(cache, snapshot, prefix, self.rotating_names(rot))?;
            }
            (
                LayerState::Recurrent(state),
                LayerStateEncoding::RecurrentHybrid { recurrent, .. },
            ) => {
                restore_recurrent_slots(state, snapshot, prefix, recurrent);
            }
            (
                LayerState::KvAndRecurrent { kv, recurrent },
                LayerStateEncoding::RecurrentHybrid {
                    attention: Some(seg),
                    attention_modes,
                    recurrent: rec_seg,
                    ..
                },
            ) => {
                restore_recurrent_slots(recurrent, snapshot, prefix, rec_seg);
                if attention_modes {
                    debug_assert_eq!(seg, "attention");
                    hybrid_snapshot::restore_attention(kv, snapshot, prefix)?;
                } else {
                    restore_plain_attention(kv, snapshot, prefix, seg);
                }
            }
            (
                LayerState::KvAndRecurrent { kv, recurrent },
                LayerStateEncoding::LiveWindowAndRecurrent,
            ) => {
                restore_live_window_and_recurrent(kv, recurrent, snapshot, prefix)?;
            }
            (LayerState::Composite(parts), _) => {
                let flat = composite_uses_flat_prefix_states(parts);
                for (part_idx, part) in parts.iter_mut().enumerate() {
                    let sub_prefix = composite_part_prefix(prefix, flat, part_idx);
                    self.restore_layer(layer_idx, part, &sub_prefix, snapshot)?;
                }
                return Ok(());
            }
            _ => return Err(self.unsupported(layer_idx, layer)),
        }
        self.check_restored_layer(layer, prefix)
    }

    /// Capture `layers` at `token_len` tokens.
    ///
    /// `Ok(None)` means there is nothing to store (a windowed family whose
    /// layers are all empty).
    ///
    /// # Errors
    ///
    /// A layer whose storage or KV mode the snapshot container cannot carry.
    /// The caller logs it and skips the donation.
    pub(crate) fn snapshot(
        &self,
        layers: &[LayerState],
        token_len: usize,
    ) -> Result<Option<ModelStateSnapshot>, String> {
        self.check_layers(layers)?;
        // A rotating cache in speculative-rollback buffered mode stores
        // chronological keys rather than physical ring order; restoring it into
        // classic decode or suffix prefill would bypass the verify-only layout
        // correction. Decline donation while buffered mode is active.
        if layers.iter().any(has_buffered_rotating_cache) {
            return Ok(None);
        }
        if let LayerStateEncoding::Qwen4Exp(_) = self.spec.encoding {
            return crate::models::qwen4_exp::snapshot::snapshot_layer_state(layers, token_len)
                .map(Some);
        }
        let mut snapshot = ModelStateSnapshot::new(self.spec.family, token_len);
        let skip_empty_index = matches!(
            self.spec.encoding,
            LayerStateEncoding::RecurrentHybrid {
                skip_empty_index: true,
                ..
            }
        );
        let mut dense_idx = 0usize;
        for (layer_idx, layer) in layers.iter().enumerate() {
            if matches!(layer, LayerState::Empty) {
                continue;
            }
            let prefix_idx = if skip_empty_index {
                let idx = dense_idx;
                dense_idx += 1;
                idx
            } else {
                layer_idx
            };
            let prefix = format!("layer{prefix_idx}");
            self.snapshot_layer(layer_idx, layer, &prefix, &mut snapshot)?;
        }
        // A windowed or chunked family with nothing stored donates nothing; a
        // hybrid always stored its snapshot, whose token length is its state.
        if (self.windowed_names().is_some() || self.chunked_names().is_some())
            && snapshot.is_empty()
        {
            return Ok(None);
        }
        Ok(Some(snapshot))
    }

    /// Fill `fresh` (a state vector from the model's `make_layer_state`) from
    /// the whole of `snapshot` and return it.
    ///
    /// # Errors
    ///
    /// Another family's snapshot, a layer layout that differs from the
    /// model's table, or a tensor the per-layer decoder refuses.
    pub(crate) fn restore(
        &self,
        mut fresh: Vec<LayerState>,
        snapshot: &ModelStateSnapshot,
    ) -> Result<Vec<LayerState>, String> {
        self.check_family(snapshot)?;
        self.check_layers(&fresh)?;
        if let LayerStateEncoding::Qwen4Exp(cfg) = self.spec.encoding {
            let restored =
                crate::models::qwen4_exp::snapshot::restore_layer_state(fresh, snapshot, cfg)?;
            for (layer_idx, layer) in restored.iter().enumerate() {
                self.check_restored_layer(layer, &format!("layer{layer_idx}"))?;
            }
            return Ok(restored);
        }
        let skip_empty_index = matches!(
            self.spec.encoding,
            LayerStateEncoding::RecurrentHybrid {
                skip_empty_index: true,
                ..
            }
        );
        let mut dense_idx = 0usize;
        for (layer_idx, layer) in fresh.iter_mut().enumerate() {
            if matches!(layer, LayerState::Empty) {
                continue;
            }
            let prefix_idx = if skip_empty_index {
                let idx = dense_idx;
                dense_idx += 1;
                idx
            } else {
                layer_idx
            };
            let prefix = format!("layer{prefix_idx}");
            self.restore_layer(layer_idx, layer, &prefix, snapshot)?;
        }
        Ok(fresh)
    }

    /// [`check_kv_tensors`] with the layer named in the error. Every restore
    /// (whole, truncated and from a checkpoint) runs it on every layer before
    /// the state is installed.
    fn check_restored_layer(&self, layer: &LayerState, prefix: &str) -> Result<(), String> {
        check_kv_tensors(layer).map_err(|err| format!("{} {prefix}: {err}", self.label()))
    }

    fn windowed_kind_truncatable_to(
        kind: &LayerStateKind,
        snapshot: &ModelStateSnapshot,
        prefix: &str,
        target: i32,
        names: KvSnapshotNames,
    ) -> bool {
        match kind {
            // Each helper is vacuously true when its own tensors are
            // absent, so both are asked whatever the kind.
            LayerStateKind::Full | LayerStateKind::Sliding { .. } | LayerStateKind::None => {
                kv_snapshot::rotating_truncatable_to(snapshot, prefix, target, names)
                    && kv_snapshot::standard_truncatable_to(snapshot, prefix, target, names)
            }
            LayerStateKind::Composite(parts) => {
                let flat = composite_uses_flat_prefix_kinds(parts);
                parts.iter().enumerate().all(|(part_idx, part)| {
                    let sub_prefix = composite_part_prefix(prefix, flat, part_idx);
                    Self::windowed_kind_truncatable_to(part, snapshot, &sub_prefix, target, names)
                })
            }
            LayerStateKind::Chunked { .. }
            | LayerStateKind::Recurrent
            | LayerStateKind::FullAndRecurrent => false,
        }
    }

    fn chunked_kind_truncatable_to(
        kind: &LayerStateKind,
        snapshot: &ModelStateSnapshot,
        prefix: &str,
        target: i32,
        names: KvSnapshotNames,
    ) -> bool {
        match kind {
            LayerStateKind::Full | LayerStateKind::Chunked { .. } | LayerStateKind::None => {
                kv_snapshot::chunked_truncatable_to(snapshot, prefix, target, names)
                    && kv_snapshot::standard_truncatable_to(snapshot, prefix, target, names)
            }
            LayerStateKind::Composite(parts) => {
                let flat = composite_uses_flat_prefix_kinds(parts);
                parts.iter().enumerate().all(|(part_idx, part)| {
                    let sub_prefix = composite_part_prefix(prefix, flat, part_idx);
                    Self::chunked_kind_truncatable_to(part, snapshot, &sub_prefix, target, names)
                })
            }
            LayerStateKind::Sliding { .. }
            | LayerStateKind::Recurrent
            | LayerStateKind::FullAndRecurrent => false,
        }
    }

    fn truncate_layer(
        layer: &mut LayerState,
        target: i32,
        names: KvSnapshotNames,
    ) -> Result<(), String> {
        match layer {
            LayerState::Kv(cache) => kv_snapshot::truncate_standard(cache, target, names),
            LayerState::Rotating(cache) => kv_snapshot::truncate_rotating(cache, target, names),
            LayerState::Chunked(cache) => kv_snapshot::truncate_chunked(cache, target, names),
            LayerState::Empty => Ok(()),
            LayerState::Composite(parts) => {
                for part in parts.iter_mut() {
                    Self::truncate_layer(part, target, names)?;
                }
                Ok(())
            }
            LayerState::KvWithAux { .. }
            | LayerState::PagedSliding(_)
            | LayerState::Recurrent(_)
            | LayerState::KvAndRecurrent { .. } => {
                Err("this storage cannot be truncated".to_string())
            }
        }
    }

    /// Whether `snapshot` can be restored covering only its first
    /// `target_len` tokens (issue #1145).
    ///
    /// Answered per layer from the snapshot's own scalars, because the store
    /// decides before a sequence exists: a full layer truncates always, a
    /// sliding layer while its ring is unwrapped at `target_len`, and a
    /// recurrent layer never, so a family that holds one cannot truncate.
    pub(crate) fn truncatable_to(&self, snapshot: &ModelStateSnapshot, target_len: usize) -> bool {
        if snapshot.family() != self.spec.family || target_len > snapshot.token_len() {
            return false;
        }
        let Ok(target) = i32::try_from(target_len) else {
            return false;
        };
        if let Some(names) = self.windowed_names() {
            return self.kinds.iter().enumerate().all(|(layer_idx, kind)| {
                let prefix = format!("layer{layer_idx}");
                Self::windowed_kind_truncatable_to(kind, snapshot, &prefix, target, names)
            });
        }
        if let Some(names) = self.chunked_names() {
            return self.kinds.iter().enumerate().all(|(layer_idx, kind)| {
                let prefix = format!("layer{layer_idx}");
                Self::chunked_kind_truncatable_to(kind, snapshot, &prefix, target, names)
            });
        }
        false
    }

    /// [`Self::restore`], then cut every layer back to `target_len` tokens.
    ///
    /// # Errors
    ///
    /// As [`Self::restore`], and a snapshot that [`Self::truncatable_to`]
    /// refuses: the check is repeated here rather than trusted, because a
    /// partially truncated state would corrupt generation silently.
    pub(crate) fn restore_truncated(
        &self,
        fresh: Vec<LayerState>,
        snapshot: &ModelStateSnapshot,
        target_len: usize,
    ) -> Result<Vec<LayerState>, String> {
        self.check_family(snapshot)?;
        let label = self.label();
        let target = i32::try_from(target_len)
            .map_err(|_| format!("{label} truncated restore: target {target_len} out of range"))?;
        let names = match self.windowed_names().or_else(|| self.chunked_names()) {
            Some(names) if self.truncatable_to(snapshot, target_len) => names,
            _ => {
                return Err(format!(
                    "{label} truncated restore: snapshot cannot be truncated to {target_len} tokens"
                ));
            }
        };
        let mut state = self.restore(fresh, snapshot)?;
        for (layer_idx, layer) in state.iter_mut().enumerate() {
            Self::truncate_layer(layer, target, names)
                .map_err(|err| format!("layer{layer_idx}: {err}"))?;
        }
        Ok(state)
    }

    /// The turn-boundary state checkpoint of `snapshot`: the part a longer
    /// snapshot of the same conversation cannot give back.
    ///
    /// For a windowed family that is the sliding rings, once one has wrapped
    /// (#3255); before that the whole snapshot truncates on its own and there
    /// is no checkpoint. For a hybrid it is the recurrent slots (#3047).
    /// Chunked families have no checkpoint representation.
    pub(crate) fn state_checkpoint(
        &self,
        snapshot: &ModelStateSnapshot,
    ) -> Option<ModelStateSnapshot> {
        match self.spec.encoding {
            LayerStateEncoding::Windowed { standard, rotating } => {
                let names = KvSnapshotNames::new(self.spec.label, standard, rotating);
                kv_ring_checkpoint::ring_checkpoint(
                    snapshot,
                    self.spec.family,
                    self.kinds.len(),
                    names,
                )
            }
            LayerStateEncoding::Chunked { .. } => None,
            LayerStateEncoding::Hybrid => (snapshot.family() == self.spec.family)
                .then(|| snapshot.subset(hybrid_snapshot::is_checkpoint_tensor)),
            LayerStateEncoding::Qwen4Exp(_) => (snapshot.family() == self.spec.family)
                .then(|| snapshot.subset(crate::models::qwen4_exp::snapshot::is_checkpoint_tensor)),
            LayerStateEncoding::RecurrentHybrid {
                rotating: Some(_), ..
            }
            | LayerStateEncoding::LiveWindowAndRecurrent => None,
            LayerStateEncoding::RecurrentHybrid {
                attention: None,
                rotating: None,
                ..
            } => (snapshot.family() == self.spec.family).then(|| snapshot.subset(|_| true)),
            LayerStateEncoding::RecurrentHybrid {
                attention: Some(_),
                rotating: None,
                recurrent: Some(seg),
                ..
            } => {
                let marker = format!(".{seg}.");
                (snapshot.family() == self.spec.family)
                    .then(|| snapshot.subset(|name| name.contains(&marker)))
            }
            LayerStateEncoding::RecurrentHybrid {
                attention: Some(_),
                rotating: None,
                recurrent: None,
                ..
            } => None,
        }
    }

    fn restore_windowed_checkpoint_layer(
        &self,
        layer_idx: usize,
        layer: &mut LayerState,
        prefix: &str,
        checkpoint: &ModelStateSnapshot,
        donor: &ModelStateSnapshot,
        target: i32,
        names: KvSnapshotNames,
    ) -> Result<(), String> {
        match &mut *layer {
            LayerState::Kv(cache) => kv_ring_checkpoint::restore_standard_from_donor(
                cache, donor, prefix, target, names,
            )?,
            LayerState::Rotating(cache) => {
                kv_ring_checkpoint::restore_rotating_from_checkpoint(
                    cache, checkpoint, donor, prefix, target, names,
                )?;
            }
            LayerState::Empty => {}
            LayerState::Composite(parts) => {
                let flat = composite_uses_flat_prefix_states(parts);
                for (part_idx, part) in parts.iter_mut().enumerate() {
                    let sub_prefix = composite_part_prefix(prefix, flat, part_idx);
                    self.restore_windowed_checkpoint_layer(
                        layer_idx,
                        part,
                        &sub_prefix,
                        checkpoint,
                        donor,
                        target,
                        names,
                    )?;
                }
                return Ok(());
            }
            other => return Err(self.unsupported(layer_idx, other)),
        }
        self.check_restored_layer(layer, prefix)
    }

    fn restore_hybrid_checkpoint_layer(
        &self,
        layer_idx: usize,
        layer: &mut LayerState,
        prefix: &str,
        checkpoint: &ModelStateSnapshot,
        donor: &ModelStateSnapshot,
        keep: usize,
        have: usize,
    ) -> Result<(), String> {
        match &mut *layer {
            LayerState::Recurrent(state) => {
                hybrid_snapshot::require_checkpoint_fields(checkpoint, prefix, state.names())?;
                hybrid_snapshot::restore_recurrent(state, checkpoint, prefix);
            }
            LayerState::Kv(cache) => {
                hybrid_snapshot::restore_attention_from_donor(cache, donor, prefix, keep, have)?
            }
            LayerState::Empty => {}
            LayerState::Composite(parts) => {
                let flat = composite_uses_flat_prefix_states(parts);
                for (part_idx, part) in parts.iter_mut().enumerate() {
                    let sub_prefix = composite_part_prefix(prefix, flat, part_idx);
                    self.restore_hybrid_checkpoint_layer(
                        layer_idx,
                        part,
                        &sub_prefix,
                        checkpoint,
                        donor,
                        keep,
                        have,
                    )?;
                }
                return Ok(());
            }
            other => return Err(self.unsupported(layer_idx, other)),
        }
        self.check_restored_layer(layer, prefix)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_recurrent_hybrid_checkpoint_layer(
        &self,
        layer_idx: usize,
        layer: &mut LayerState,
        prefix: &str,
        checkpoint: &ModelStateSnapshot,
        donor: &ModelStateSnapshot,
        attention: Option<&'static str>,
        attention_modes: bool,
        rec_seg: Option<&'static str>,
        keep: usize,
        have: usize,
    ) -> Result<(), String> {
        match (&mut *layer, attention) {
            (LayerState::Empty, _) => return Ok(()),
            (LayerState::Recurrent(state), _) => {
                require_recurrent_slots(checkpoint, prefix, rec_seg, state.names())?;
                restore_recurrent_slots(state, checkpoint, prefix, rec_seg);
            }
            (LayerState::Kv(cache), Some(seg)) => {
                if attention_modes {
                    debug_assert_eq!(seg, "attention");
                    hybrid_snapshot::restore_attention_from_donor(
                        cache, donor, prefix, keep, have,
                    )?;
                } else {
                    restore_plain_attention_from_donor(cache, donor, prefix, seg, keep, have)?;
                }
            }
            (LayerState::KvAndRecurrent { kv, recurrent }, Some(seg)) => {
                require_recurrent_slots(checkpoint, prefix, rec_seg, recurrent.names())?;
                restore_recurrent_slots(recurrent, checkpoint, prefix, rec_seg);
                if attention_modes {
                    debug_assert_eq!(seg, "attention");
                    hybrid_snapshot::restore_attention_from_donor(kv, donor, prefix, keep, have)?;
                } else {
                    restore_plain_attention_from_donor(kv, donor, prefix, seg, keep, have)?;
                }
            }
            (LayerState::Composite(parts), _) => {
                let flat = composite_uses_flat_prefix_states(parts);
                for (part_idx, part) in parts.iter_mut().enumerate() {
                    let sub_prefix = composite_part_prefix(prefix, flat, part_idx);
                    self.restore_recurrent_hybrid_checkpoint_layer(
                        layer_idx,
                        part,
                        &sub_prefix,
                        checkpoint,
                        donor,
                        attention,
                        attention_modes,
                        rec_seg,
                        keep,
                        have,
                    )?;
                }
                return Ok(());
            }
            (other, _) => return Err(self.unsupported(layer_idx, other)),
        }
        self.check_restored_layer(layer, prefix)
    }

    /// Fill `fresh` with the state for `checkpoint.token_len()` tokens: the
    /// checkpoint's rings or recurrent slots, and the full layers of `donor`
    /// cut back to that length.
    ///
    /// # Errors
    ///
    /// A family mismatch, a donor shorter than the checkpoint, a layer the
    /// checkpoint should hold and does not, or a donor layer that cannot be
    /// cut back.
    pub(crate) fn restore_from_checkpoint(
        &self,
        mut fresh: Vec<LayerState>,
        checkpoint: &ModelStateSnapshot,
        donor: &ModelStateSnapshot,
    ) -> Result<Vec<LayerState>, String> {
        self.check_layers(&fresh)?;
        match self.spec.encoding {
            LayerStateEncoding::Qwen4Exp(cfg) => {
                let restored =
                    crate::models::qwen4_exp::snapshot::restore_layer_state_from_checkpoint(
                        fresh, checkpoint, donor, cfg,
                    )?;
                for (layer_idx, layer) in restored.iter().enumerate() {
                    self.check_restored_layer(layer, &format!("layer{layer_idx}"))?;
                }
                return Ok(restored);
            }
            LayerStateEncoding::Windowed { standard, rotating } => {
                let names = KvSnapshotNames::new(self.spec.label, standard, rotating);
                let target = kv_ring_checkpoint::checkpoint_target(
                    checkpoint,
                    donor,
                    self.spec.family,
                    names,
                )?;
                for (layer_idx, layer) in fresh.iter_mut().enumerate() {
                    let prefix = format!("layer{layer_idx}");
                    self.restore_windowed_checkpoint_layer(
                        layer_idx, layer, &prefix, checkpoint, donor, target, names,
                    )?;
                }
            }
            LayerStateEncoding::Chunked { .. } => {
                return Err(format!(
                    "{} does not support state checkpoints",
                    self.label()
                ));
            }
            LayerStateEncoding::Hybrid => {
                let family = self.spec.family;
                if checkpoint.family() != family || donor.family() != family {
                    return Err(format!(
                        "cannot restore a {} checkpoint over a {} snapshot into {}",
                        checkpoint.family(),
                        donor.family(),
                        self.label()
                    ));
                }
                for (layer_idx, layer) in fresh.iter_mut().enumerate() {
                    let prefix = format!("layer{layer_idx}");
                    let (keep, have) =
                        hybrid_snapshot::checkpoint_lengths(checkpoint, donor, &prefix)?;
                    self.restore_hybrid_checkpoint_layer(
                        layer_idx, layer, &prefix, checkpoint, donor, keep, have,
                    )?;
                }
            }
            LayerStateEncoding::RecurrentHybrid {
                attention,
                attention_modes,
                rotating: None,
                recurrent: rec_seg,
                skip_empty_index,
            } => {
                let family = self.spec.family;
                if checkpoint.family() != family || donor.family() != family {
                    return Err(format!(
                        "cannot restore a {} checkpoint over a {} snapshot into {}",
                        checkpoint.family(),
                        donor.family(),
                        self.label()
                    ));
                }
                let mut dense_idx = 0usize;
                for (layer_idx, layer) in fresh.iter_mut().enumerate() {
                    if matches!(layer, LayerState::Empty) {
                        continue;
                    }
                    let prefix_idx = if skip_empty_index {
                        let idx = dense_idx;
                        dense_idx += 1;
                        idx
                    } else {
                        layer_idx
                    };
                    let prefix = format!("layer{prefix_idx}");
                    let (keep, have) =
                        hybrid_snapshot::checkpoint_lengths(checkpoint, donor, &prefix)?;
                    self.restore_recurrent_hybrid_checkpoint_layer(
                        layer_idx,
                        layer,
                        &prefix,
                        checkpoint,
                        donor,
                        attention,
                        attention_modes,
                        rec_seg,
                        keep,
                        have,
                    )?;
                }
            }
            LayerStateEncoding::RecurrentHybrid {
                rotating: Some(_), ..
            }
            | LayerStateEncoding::LiveWindowAndRecurrent => {
                return Err(format!(
                    "{}: checkpoint restore is not supported for {:?}",
                    self.label(),
                    self.spec.encoding
                ));
            }
        }
        Ok(fresh)
    }
}

fn recurrent_slot_key(prefix: &str, seg: Option<&str>, slot: &str) -> String {
    match seg {
        Some(seg) => format!("{prefix}.{seg}.{slot}"),
        None => format!("{prefix}.{slot}"),
    }
}

fn snapshot_plain_attention(
    kv: &KVCache,
    snapshot: &mut ModelStateSnapshot,
    prefix: &str,
    seg: &str,
) {
    push_optional(snapshot, format!("{prefix}.{seg}.keys"), &kv.keys);
    push_optional(snapshot, format!("{prefix}.{seg}.values"), &kv.values);
}

fn restore_plain_attention(
    kv: &mut KVCache,
    snapshot: &ModelStateSnapshot,
    prefix: &str,
    seg: &str,
) {
    kv.keys = restore_optional(snapshot, format!("{prefix}.{seg}.keys"));
    kv.values = restore_optional(snapshot, format!("{prefix}.{seg}.values"));
    kv.offset = snapshot.token_len() as i32;
}

fn restore_plain_attention_from_donor(
    kv: &mut KVCache,
    donor: &ModelStateSnapshot,
    prefix: &str,
    seg: &str,
    keep: usize,
    have: usize,
) -> Result<(), String> {
    restore_plain_attention(kv, donor, prefix, seg);
    if kv.keys.is_none() || kv.values.is_none() {
        return Err(format!(
            "{prefix}.{seg}: the {have}-token snapshot holds no attention rows"
        ));
    }
    let trim = (have - keep) as i32;
    if trim > 0 && kv.trim(trim) != trim {
        return Err(format!(
            "{prefix}.{seg}: could not cut {have} rows back to {keep}"
        ));
    }
    if kv.offset != keep as i32 {
        return Err(format!(
            "{prefix}.{seg}: {} rows after the cut, expected {keep}",
            kv.offset
        ));
    }
    Ok(())
}

fn snapshot_recurrent_slots(
    state: &RecurrentState,
    snapshot: &mut ModelStateSnapshot,
    prefix: &str,
    seg: Option<&str>,
) {
    for (name, tensor) in state.slots() {
        if let Some(tensor) = tensor {
            snapshot.push_tensor(recurrent_slot_key(prefix, seg, name), tensor);
        }
    }
}

fn restore_recurrent_slots(
    state: &mut RecurrentState,
    snapshot: &ModelStateSnapshot,
    prefix: &str,
    seg: Option<&str>,
) {
    let names: Vec<&'static str> = state.names().collect();
    for name in names {
        state.put(
            name,
            restore_optional(snapshot, recurrent_slot_key(prefix, seg, name)),
        );
    }
    state.offset = snapshot.token_len() as i32;
}

fn require_recurrent_slots<'a>(
    checkpoint: &ModelStateSnapshot,
    prefix: &str,
    seg: Option<&str>,
    fields: impl IntoIterator<Item = &'a str>,
) -> Result<(), String> {
    let keep = checkpoint.token_len();
    for field in fields {
        let key = recurrent_slot_key(prefix, seg, field);
        if checkpoint.tensor(&key).is_none() {
            return Err(format!(
                "{key}: checkpoint has no {field} for {keep} tokens"
            ));
        }
    }
    Ok(())
}

fn snapshot_live_window_and_recurrent(
    kv: &KVCache,
    recurrent: &RecurrentState,
    snapshot: &mut ModelStateSnapshot,
    prefix: &str,
) {
    if let Some((keys, values)) = kv.visible_state() {
        snapshot.push_tensor(format!("{prefix}.keys"), &keys);
        snapshot.push_tensor(format!("{prefix}.values"), &values);
    }
    let offset = mlxcel_core::from_slice_i32(&[kv.offset], &[1]);
    if let Some(offset) = offset.as_ref() {
        snapshot.push_tensor(format!("{prefix}.offset"), offset);
    }
    snapshot_recurrent_slots(recurrent, snapshot, prefix, None);
}

fn restore_live_window_and_recurrent(
    kv: &mut KVCache,
    recurrent: &mut RecurrentState,
    snapshot: &ModelStateSnapshot,
    prefix: &str,
) -> Result<(), String> {
    let keys = snapshot
        .tensor(&format!("{prefix}.keys"))
        .map(mlxcel_core::copy);
    let values = snapshot
        .tensor(&format!("{prefix}.values"))
        .map(mlxcel_core::copy);
    let offset = snapshot
        .tensor(&format!("{prefix}.offset"))
        .map(mlxcel_core::item_i32)
        .unwrap_or(snapshot.token_len() as i32);
    kv.restore_fp16_live_window(keys, values, offset)?;
    restore_recurrent_slots(recurrent, snapshot, prefix, None);
    recurrent.offset = offset;
    Ok(())
}

/// The restored keys and values of an attention layer must be one pair: both
/// present or both absent, rank 4, the same dtype and the same batch, head
/// and row counts. A full layer's buffer must also hold at least `offset`
/// rows, since attention reads its first `offset` rows, so a full layer with
/// no buffer must be at offset 0 (a ring's offset counts every token it has
/// seen, so it is not bounded by its rows). A snapshot that fails this was
/// not written by this layer's encoder.
///
/// That is the layout of a layer that stores plain rows. A quantized layer
/// (issue #3250) holds a different set of buffers, of different dtypes: an
/// `Int8` full layer keeps scales beside int8 rows, `Turbo4Asym` has packed V
/// and no values, symmetric `Turbo4` has neither keys nor values. Those are
/// checked against their own mode's layout instead, by the same check the
/// encoder ran. A sliding ring is judged by the mode it stores, since every
/// label but an aligned `Turbo4Asym` leaves it holding plain rows.
fn check_kv_tensors(layer: &LayerState) -> Result<(), String> {
    if let LayerState::Composite(parts) = layer {
        for part in parts {
            check_kv_tensors(part)?;
        }
        return Ok(());
    }
    match layer {
        LayerState::Kv(cache)
        | LayerState::KvWithAux { kv: cache, .. }
        | LayerState::KvAndRecurrent { kv: cache, .. }
            if cache.mode != KVCacheMode::Fp16 =>
        {
            let parts = cache.snapshot_parts();
            if !parts.holds_no_rows() {
                return parts.validate();
            }
            return if parts.offset > 0 {
                Err(format!("no rows behind an offset of {}", parts.offset))
            } else {
                Ok(())
            };
        }
        LayerState::Rotating(cache)
            if RotatingKVCache::stored_mode(cache.max_size, cache.mode) != KVCacheMode::Fp16 =>
        {
            return cache.snapshot_parts().check_layout();
        }
        _ => {}
    }
    let (keys, values, required_rows) = match layer {
        LayerState::Kv(cache)
        | LayerState::KvWithAux { kv: cache, .. }
        | LayerState::KvAndRecurrent { kv: cache, .. } => (
            cache.keys.as_deref(),
            cache.values.as_deref(),
            Some(cache.seq_len()),
        ),
        LayerState::Rotating(cache) => (cache.keys.as_deref(), cache.values.as_deref(), None),
        LayerState::Chunked(cache) => (
            cache.keys.as_deref(),
            cache.values.as_deref(),
            Some(cache.offset - cache.start_position),
        ),
        _ => return Ok(()),
    };
    let (keys, values) = match (keys, values) {
        // A full or chunked layer with no rows cannot claim tokens: attention
        // would read rows that were never restored.
        (None, None) => {
            return match required_rows {
                Some(rows) if rows > 0 => {
                    Err(format!("no keys or values behind an offset of {rows}"))
                }
                _ => Ok(()),
            };
        }
        (Some(keys), Some(values)) => (keys, values),
        _ => return Err("the snapshot holds only one of keys and values".to_string()),
    };
    let (k_shape, v_shape) = (
        mlxcel_core::array_shape(keys),
        mlxcel_core::array_shape(values),
    );
    if k_shape.len() != 4 || v_shape.len() != 4 || k_shape[..3] != v_shape[..3] {
        return Err(format!(
            "keys {k_shape:?} and values {v_shape:?} are not one [B, H, T, D] pair"
        ));
    }
    let (k_dtype, v_dtype) = (
        mlxcel_core::array_dtype(keys),
        mlxcel_core::array_dtype(values),
    );
    if k_dtype != v_dtype {
        return Err(format!(
            "keys dtype {k_dtype} and values dtype {v_dtype} differ"
        ));
    }
    if let Some(rows) = required_rows
        && k_shape[2] < rows
    {
        return Err(format!(
            "{} rows of keys cannot cover an offset of {rows}",
            k_shape[2]
        ));
    }
    Ok(())
}

#[path = "state_snapshot_dispatch.rs"]
mod dispatch;
pub(crate) use dispatch::{
    LayerStateCapture, restore_sequence_state, restore_sequence_state_from_checkpoint,
    restore_sequence_state_truncated, snapshot_sequence_state, snapshot_truncatable_to,
    state_checkpoint_from_snapshot,
};

#[cfg(test)]
#[path = "state_snapshot_tests.rs"]
mod tests;
