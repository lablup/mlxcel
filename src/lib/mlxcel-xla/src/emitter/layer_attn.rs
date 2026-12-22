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

//! The per-layer attention table (#4199).
//!
//! The shared attention core reads each layer's attention shape from one
//! [`LayerAttn`] row: sliding or full, window, head size, KV-head count,
//! whether the value is the key projection, which RoPE table it rotates with
//! and over how many dims, and which layer's K/V it reads when it shares them.
//!
//! A uniform family has no stored table: [`Config::layer_attn`] builds its
//! row from the config's global fields, so every layer gets the same shape
//! and its emitted graphs are byte-identical to the pre-table emitter. A
//! family whose layers differ (Gemma 4: 256-wide sliding heads and 512-wide
//! full heads with their own KV-head count) stores a table in
//! [`Config::layer_attn_table`].
//!
//! Llama 4 (#4201) stores a table for its schedule rather than its shapes:
//! RoPE layers attend in chunks ([`AttnKind::Chunked`]) and NoPE layers
//! attend to the full context without RoPE.
//!
//! The KV cache stays one `[slabs, capacity, cache_heads, cache_dim]`
//! tensor. A table whose rows differ in shape stores a cache row as
//! `[1, max(n_kv * head_dim)]` (the MLA precedent) and each layer reads and
//! writes its own `n_kv * head_dim` prefix of it, so the runtime's cache
//! contract does not change. A table whose rows all have the global shape
//! (Llama 4) keeps the standard `[n_kv, head_dim]` row.
//!
//! A row with `kv_source` (Gemma 4 E2B / E4B, #4234) projects only its query
//! and reads the donor layer's keys and values from the cache. Such a layer
//! owns no cache slab: [`Config::attn_layer_index`] maps it to its donor's
//! slab and [`Config::attn_layer_count`] counts only the layers that write
//! one, so the slab axis is shorter than the layer count.

use super::config::Config;

/// Which earlier keys a layer attends to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Every key at or before the query.
    Full,
    /// The trailing `window` keys: key `s` iff `pos - s < window`.
    Sliding,
    /// The query's own block of `window` positions (Llama 4
    /// `chunked_attention`): key `s` iff `s <= pos` and
    /// `s / window == pos / window`.
    Chunked,
}

/// The key mask a graph builds once for its windowed layers: one config has
/// sliding layers or chunked layers, never both
/// ([`Config::validate_layer_attn`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnWindow {
    Sliding(usize),
    Chunked(usize),
}

/// Which baked RoPE table a layer rotates with. `Global` is the config's
/// `rope` scheme at `rope_theta`; `Local` is the plain table at
/// `rope_local_base` (Gemma 3 / OLMo 3 / Gemma 4 sliding layers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeTableId {
    Global,
    Local,
}

/// One layer's attention shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerAttn {
    pub kind: AttnKind,
    /// The sliding window or attention chunk (`None` on a full-attention
    /// layer).
    pub window: Option<usize>,
    pub head_dim: usize,
    pub n_kv: usize,
    /// The value is the raw key projection: the layer has no `v_proj`.
    pub k_eq_v: bool,
    /// The RoPE table the layer rotates q and k with; `None` skips RoPE.
    pub rope: Option<RopeTableId>,
    /// How many leading dims of each head the table rotates.
    pub rotary_width: usize,
    /// The layer whose K/V this layer reads instead of projecting its own.
    pub kv_source: Option<usize>,
}

/// The largest per-layer head size a stored table may declare. Real hybrid
/// families use at most 512; the cap only stops a malformed config from
/// overflowing the cache-row and RoPE-table arithmetic.
pub const MAX_LAYER_HEAD_DIM: usize = 1 << 14;

/// The widest `n_layers * hidden_size_per_layer_input` a config may declare
/// (#4234). E4B uses 42 * 256; the cap only stops a malformed config from
/// asking for an absurd embedding table.
pub const MAX_PER_LAYER_INPUT_WIDTH: usize = 1 << 20;

impl LayerAttn {
    /// Elements of one position's K (or V) row: `n_kv * head_dim`.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.n_kv * self.head_dim
    }
}

impl Config {
    /// Layer `li`'s attention row: the stored row of a heterogeneous family,
    /// else the row the global fields describe (identical on every layer up
    /// to the sliding schedule).
    #[must_use]
    pub fn layer_attn(&self, li: usize) -> LayerAttn {
        if let Some(row) = self
            .layer_attn_table
            .as_ref()
            .and_then(|table| table.get(li))
        {
            return *row;
        }
        let sliding = self.is_sliding_layer(li);
        LayerAttn {
            kind: if sliding {
                AttnKind::Sliding
            } else {
                AttnKind::Full
            },
            window: self.sliding_window.filter(|_| sliding),
            head_dim: self.head_dim,
            n_kv: self.n_kv,
            k_eq_v: false,
            rope: self.derived_rope_gate(li).then(|| {
                if self.local_rope_layer(li) {
                    RopeTableId::Local
                } else {
                    RopeTableId::Global
                }
            }),
            rotary_width: self.rotary_width(),
            kv_source: None,
        }
    }

    /// Whether layer `li` reads the windowed key mask: a sliding or chunked
    /// layer. Keyed on [`Config::is_sliding_layer`] for a family without a
    /// table, so its plamo2 / RecurrentGemma rules apply unchanged.
    #[must_use]
    pub fn is_windowed_layer(&self, li: usize) -> bool {
        match &self.layer_attn_table {
            Some(table) => table.get(li).is_some_and(|row| row.kind != AttnKind::Full),
            None => self.is_sliding_layer(li),
        }
    }

    /// The windowed key mask the config's graphs build: the sliding window,
    /// or the attention chunk of a table with chunked rows. `None` when no
    /// layer is windowed (the mask is then not emitted at all).
    #[must_use]
    pub fn attn_window(&self) -> Option<AttnWindow> {
        let chunk = self.layer_attn_table.as_ref().and_then(|table| {
            table
                .iter()
                .find(|row| row.kind == AttnKind::Chunked)
                .and_then(|row| row.window)
        });
        match chunk {
            Some(chunk) => Some(AttnWindow::Chunked(chunk)),
            None => self.sliding_window.map(AttnWindow::Sliding),
        }
    }

    /// One row per layer. A uniform family's rows are identical.
    #[must_use]
    pub fn attn_table(&self) -> Vec<LayerAttn> {
        (0..self.n_layers).map(|li| self.layer_attn(li)).collect()
    }

    /// Query heads per KV head on layer `li`; 0 when the layer has no KV head.
    #[must_use]
    pub fn layer_group(&self, li: usize) -> usize {
        self.n_q.checked_div(self.layer_attn(li).n_kv).unwrap_or(0)
    }

    /// Whether the stored table has a row whose KV shape differs from the
    /// global `[n_kv, head_dim]` (Gemma 4), which flattens the cache row. A
    /// table of global-shaped rows (Llama 4) keeps the standard row.
    #[must_use]
    pub fn table_flattens_cache(&self) -> bool {
        self.layer_attn_table.as_ref().is_some_and(|table| {
            table
                .iter()
                .any(|row| (row.n_kv, row.head_dim) != (self.n_kv, self.head_dim))
        })
    }

    /// The `(heads, width)` slice of a cache row layer `li` reads and
    /// writes: the whole `[n_kv, head_dim]` row of a family with one KV
    /// shape, the `[1, n_kv * head_dim]` prefix of the widest row under a
    /// shape-heterogeneous table.
    #[must_use]
    pub fn kv_row_dims(&self, li: usize) -> (usize, usize) {
        let row = self.layer_attn(li);
        if self.table_flattens_cache() {
            (1, row.kv_width())
        } else {
            (row.n_kv, row.head_dim)
        }
    }

    /// The widest `n_kv * head_dim` of a shape-heterogeneous table: its
    /// cache row width.
    pub(super) fn table_cache_width(&self) -> Option<usize> {
        if !self.table_flattens_cache() {
            return None;
        }
        self.layer_attn_table
            .as_ref()
            .map(|table| table.iter().map(LayerAttn::kv_width).max().unwrap_or(0))
    }

    /// The column count of RoPE table `id`: the rotary width of the layers
    /// that use it (one width per table, checked by
    /// [`Config::validate_layer_attn`]). A table no layer uses, and every
    /// uniform family, takes [`Config::rotary_width`].
    #[must_use]
    pub fn rope_table_width(&self, id: RopeTableId) -> usize {
        self.layer_attn_table
            .as_ref()
            .and_then(|table| table.iter().find(|row| row.rope == Some(id)))
            .map_or_else(|| self.rotary_width(), |row| row.rotary_width)
    }

    /// The head size the layers on RoPE table `id` have, which is the
    /// dimension a proportional table normalizes its exponents by.
    #[must_use]
    pub fn rope_table_head_dim(&self, id: RopeTableId) -> usize {
        self.layer_attn_table
            .as_ref()
            .and_then(|table| table.iter().find(|row| row.rope == Some(id)))
            .map_or(self.head_dim, |row| row.head_dim)
    }

    /// Check a stored table against what the shared core can emit. A uniform
    /// family has nothing to check.
    pub(crate) fn validate_layer_attn(&self) -> Result<(), String> {
        let Some(table) = &self.layer_attn_table else {
            return Ok(());
        };
        if table.len() != self.n_layers {
            return Err(format!(
                "per-layer attention table has {} rows for {} layers",
                table.len(),
                self.n_layers
            ));
        }
        for (li, row) in table.iter().enumerate() {
            // Untrusted config: keep every per-layer width a small exact
            // product, so the cache row and RoPE tables cannot wrap or ask for
            // an absurd allocation (release builds wrap silently).
            if row.head_dim > MAX_LAYER_HEAD_DIM
                || self.n_q.checked_mul(row.head_dim).is_none()
                || row.n_kv.checked_mul(row.head_dim).is_none()
            {
                return Err(format!(
                    "layer {li}: head size {} with {} query / {} KV heads is out of range \
                     (at most {MAX_LAYER_HEAD_DIM} per head)",
                    row.head_dim, self.n_q, row.n_kv
                ));
            }
            if row.head_dim == 0 || row.n_kv == 0 || !self.n_q.is_multiple_of(row.n_kv) {
                return Err(format!(
                    "layer {li}: {} query heads cannot group over {} KV heads of width {}",
                    self.n_q, row.n_kv, row.head_dim
                ));
            }
            if row.rotary_width > row.head_dim || !row.rotary_width.is_multiple_of(2) {
                return Err(format!(
                    "layer {li}: RoPE rotates {} of {} head dims; the width must be even \
                     and at most the head size",
                    row.rotary_width, row.head_dim
                ));
            }
            if (row.kind == AttnKind::Full) == row.window.is_some() {
                return Err(format!(
                    "layer {li}: a sliding or chunked layer needs a window and a full layer \
                     has none"
                ));
            }
            if row.kind == AttnKind::Sliding && row.window != self.sliding_window {
                return Err(format!(
                    "layer {li}: window {:?} differs from the config's sliding_window {:?}",
                    row.window, self.sliding_window
                ));
            }
            if row.kind == AttnKind::Chunked {
                // One chunk mask per graph: every chunked row shares the
                // config's chunk, and no table mixes chunked and sliding rows.
                let chunk = self.attn_window();
                if chunk != row.window.map(AttnWindow::Chunked) {
                    return Err(format!(
                        "layer {li}: chunk {:?} differs from the config's attention chunk \
                         {chunk:?}",
                        row.window
                    ));
                }
                if table.iter().any(|other| other.kind == AttnKind::Sliding) {
                    return Err(
                        "a per-layer attention table cannot mix sliding and chunked layers"
                            .to_string(),
                    );
                }
                if row
                    .window
                    .is_some_and(|w| w == 0 || i32::try_from(w).is_err())
                {
                    return Err(format!(
                        "layer {li}: attention chunk {:?} must be a positive i32",
                        row.window
                    ));
                }
            }
            if row.rope == Some(RopeTableId::Local) && self.rope_local_base.is_none() {
                return Err(format!(
                    "layer {li} rotates with the local RoPE table, which the config lacks"
                ));
            }
            if let Some(id) = row.rope
                && (row.rotary_width != self.rope_table_width(id)
                    || row.head_dim != self.rope_table_head_dim(id))
            {
                return Err(format!(
                    "layer {li}: layers sharing one RoPE table must share its head size and \
                     rotary width"
                ));
            }
            if let Some(source) = row.kv_source {
                let donor = table.get(source).filter(|_| source < li);
                let compatible = donor.is_some_and(|donor| {
                    donor.kv_source.is_none()
                        && donor.head_dim == row.head_dim
                        && donor.n_kv == row.n_kv
                        && donor.kind == row.kind
                        && donor.rope == row.rope
                });
                if !compatible {
                    return Err(format!(
                        "layer {li} shares K/V with layer {source}, which is not an earlier \
                         layer of the same shape, attention kind and RoPE table that owns its K/V"
                    ));
                }
                // The query-only attention of a shared layer is the plain
                // q projection, q norm and RoPE.
                if self.q_gate
                    || self.mla.is_some()
                    || self.phi4_lora.is_some()
                    || self.falcon_h1.is_some()
                    || self.plamo2.is_some()
                {
                    return Err(format!(
                        "layer {li} shares K/V with layer {source}, which this family's \
                         attention block does not support"
                    ));
                }
                // A shared layer projects only its query: it has no value to
                // alias and no key to rotate.
                if row.k_eq_v {
                    return Err(format!(
                        "layer {li} shares K/V with layer {source} and cannot also alias \
                         its own key projection as the value"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Check the per-layer input embedding sizes and the per-layer MLP
    /// widths (#4234) against the layer count. A config with neither has
    /// nothing to check.
    pub(crate) fn validate_layer_extras(&self) -> Result<(), String> {
        if let Some(widths) = &self.layer_mlp_widths {
            if widths.len() != self.n_layers {
                return Err(format!(
                    "per-layer MLP widths have {} entries for {} layers",
                    widths.len(),
                    self.n_layers
                ));
            }
            if let Some(li) = widths.iter().position(|&width| width == 0) {
                return Err(format!("layer {li}: the MLP width is zero"));
            }
        }
        if let Some(ple) = self.per_layer_input {
            // Untrusted config: the table is `[vocab, n_layers * width]` and
            // the graphs index it with i32 token ids.
            let table_width = self.n_layers.checked_mul(ple.width);
            let in_range = ple.width > 0
                && ple.vocab > 0
                && i32::try_from(ple.vocab).is_ok()
                && table_width.is_some_and(|width| width <= MAX_PER_LAYER_INPUT_WIDTH);
            if !in_range {
                return Err(format!(
                    "per-layer input embeddings of width {} over {} layers with a {}-row \
                     table are out of range",
                    ple.width, self.n_layers, ple.vocab
                ));
            }
        }
        Ok(())
    }

    /// `Err` when this config has per-layer input embeddings and `graph` has
    /// no input for them (#4234): they are a function of the token ids, which
    /// an embeddings entry does not receive.
    pub(crate) fn reject_per_layer_input(&self, graph: &str) -> Result<(), String> {
        if self.per_layer_input.is_some() {
            return Err(format!(
                "the OpenXLA {graph} graph does not support per-layer input embeddings \
                 (Gemma 4 E2B / E4B); only the token prefill and the decode graphs build them"
            ));
        }
        Ok(())
    }

    /// The layer whose K/V layer `li` reads instead of projecting its own
    /// (#4234); `None` for a layer that owns its K/V.
    #[must_use]
    pub fn kv_source(&self, li: usize) -> Option<usize> {
        self.layer_attn_table
            .as_ref()
            .and_then(|table| table.get(li))
            .and_then(|row| row.kv_source)
    }

    /// Layer `li`'s MLP width: its entry of [`Config::layer_mlp_widths`], or
    /// the global `inter` every layer of a uniform family shares.
    #[must_use]
    pub fn layer_inter(&self, li: usize) -> usize {
        self.layer_mlp_widths
            .as_ref()
            .and_then(|widths| widths.get(li).copied())
            .unwrap_or(self.inter)
    }
}

#[cfg(test)]
#[path = "layer_attn_tests.rs"]
mod tests;
