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

//! Gemma 4 per-layer attention facts.
//!
//! Gemma 4 layers are not uniform. `layer_types` marks each layer sliding or
//! full attention, and the two kinds differ in head size
//! (`head_dim` / `global_head_dim`), KV-head count
//! (`num_key_value_heads` / `num_global_key_value_heads`), whether the value
//! is the key projection (`attention_k_eq_v`, full layers only), RoPE
//! (`rope_parameters[<layer type>]`) and window. The E2B / E4B checkpoints
//! also share K/V: the last `num_kv_shared_layers` layers read the keys and
//! values of the last earlier layer of their own type.
//!
//! These rules are read by the MLX model (`src/models/gemma4.rs`
//! `TextConfig`) and by the OpenXLA emitter (`mlxcel-xla`
//! `emitter/gemma4_config.rs`), so both build the same layers from one
//! `config.json` (#4199). Port of `Attention.__init__` and
//! `Gemma4TextModel.__init__` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4/language.py>.

use serde_json::Value;

use crate::gemma4_per_layer::gemma4_global_attention_from_per_layer_config;
use crate::kv_sharing::{first_kv_shared_layer, kv_donor};

/// `layer_types` entry of a sliding-window layer.
pub const SLIDING_ATTENTION: &str = "sliding_attention";
/// `layer_types` entry of a full-attention layer.
pub const FULL_ATTENTION: &str = "full_attention";

/// `rope_parameters` defaults (mlx-vlm `RopeParameters`).
pub const DEFAULT_ROPE_THETA: f64 = 10_000.0;
pub const DEFAULT_PARTIAL_ROTARY_FACTOR: f64 = 1.0;
/// `rope_type` of a plain RoPE over `head_dim * partial_rotary_factor` dims.
pub const ROPE_TYPE_DEFAULT: &str = "default";
/// `rope_type` of the full-head RoPE whose exponents are normalized by the
/// whole head size and whose non-rotated tail passes through.
pub const ROPE_TYPE_PROPORTIONAL: &str = "proportional";

/// How many frequency pairs proportional RoPE rotates:
/// `floor(partial_rotary_factor * head_dim / 2)`, at most `head_dim / 2`.
/// Pair `i` is `(x[i], x[head_dim / 2 + i])` with frequency
/// `theta^-(2i / head_dim)`; the remaining pairs are not rotated.
///
/// Used by: `mlxcel_core::rope_proportional` (the MLX frequency table) and
/// the OpenXLA proportional RoPE table (`mlxcel-xla` `emitter/rope.rs`).
#[must_use]
pub fn proportional_rope_pairs(head_dim: usize, partial_rotary_factor: f64) -> usize {
    let pairs = (partial_rotary_factor * head_dim as f64 / 2.0).floor();
    if pairs.is_nan() || pairs <= 0.0 {
        return 0;
    }
    (pairs as usize).min(head_dim / 2)
}

/// The rotated width of a `rope_type: "default"` layer:
/// `trunc(head_dim * partial_rotary_factor)`, computed in f32 as the MLX
/// model does.
#[must_use]
pub fn default_rope_dims(head_dim: usize, partial_rotary_factor: f32) -> usize {
    (head_dim as f32 * partial_rotary_factor) as usize
}

/// One `rope_parameters` entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gemma4Rope {
    pub theta: f64,
    pub partial_rotary_factor: f64,
    /// `rope_type == "proportional"`.
    pub proportional: bool,
}

impl Gemma4Rope {
    /// The entry a layer type without a `rope_parameters` block takes.
    pub const DEFAULT: Self = Self {
        theta: DEFAULT_ROPE_THETA,
        partial_rotary_factor: DEFAULT_PARTIAL_ROTARY_FACTOR,
        proportional: false,
    };

    /// Read `rope_parameters[<layer type>]` from a Gemma 4 `text_config`,
    /// with the mlx-vlm defaults for an absent block or field.
    pub fn from_text_config(text_config: &Value, layer_type: &str) -> Result<Self, String> {
        let Some(entry) = text_config
            .get("rope_parameters")
            .and_then(|params| params.get(layer_type))
        else {
            return Ok(Self::DEFAULT);
        };
        let number = |key: &str, default: f64| match entry.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(value) => value
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| {
                    format!("rope_parameters.{layer_type}.{key} must be a non-negative number")
                }),
        };
        let rope_type = match entry.get("rope_type") {
            None | Some(Value::Null) => ROPE_TYPE_DEFAULT,
            Some(value) => value.as_str().ok_or_else(|| {
                format!("rope_parameters.{layer_type}.rope_type must be a string")
            })?,
        };
        let proportional = match rope_type {
            ROPE_TYPE_PROPORTIONAL => true,
            ROPE_TYPE_DEFAULT => false,
            other => {
                return Err(format!(
                    "rope_parameters.{layer_type}.rope_type `{}` is not `default` or \
                     `proportional`",
                    other.chars().take(32).collect::<String>()
                ));
            }
        };
        Ok(Self {
            theta: number("rope_theta", DEFAULT_ROPE_THETA)?,
            partial_rotary_factor: number("partial_rotary_factor", DEFAULT_PARTIAL_ROTARY_FACTOR)?,
            proportional,
        })
    }
}

/// The `text_config` fields that fix each layer's attention shape, borrowed
/// from whichever config struct the caller parsed. `global_head_dim` and
/// `num_global_key_value_heads` are the values after `per_layer_config` was
/// folded in ([`crate::gemma4_per_layer`]).
#[derive(Clone, Copy, Debug)]
pub struct Gemma4Geometry<'a, S: AsRef<str>> {
    pub layer_types: &'a [S],
    pub head_dim: usize,
    pub global_head_dim: Option<usize>,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub attention_k_eq_v: bool,
    /// The config carried a `per_layer_config` block (transformers 5.15+).
    pub has_per_layer_config: bool,
    pub num_kv_shared_layers: usize,
    pub sliding_window: usize,
    pub intermediate_size: usize,
    pub use_double_wide_mlp: bool,
}

/// Everything layer `index` needs to build its attention and MLP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4LayerFacts {
    pub sliding: bool,
    pub head_dim: usize,
    pub kv_heads: usize,
    /// The value is the raw key projection; the layer has no `v_proj`.
    pub k_eq_v: bool,
    /// The sliding window, `None` on a full-attention layer.
    pub window: Option<usize>,
    /// The layer reads another layer's K/V and has no `k_proj` / `v_proj`.
    pub kv_shared: bool,
    /// The layer whose K/V a KV-shared layer reads.
    pub kv_source: Option<usize>,
    /// The layer is the last of its type before the KV-shared tail, the one
    /// a KV-shared layer reads, so it keeps its K/V at full length even when
    /// it is a sliding layer. Also set when the tail is empty; then
    /// [`Gemma4Geometry::stored_kv_unread`] says nothing reads it.
    pub stores_shared_kv: bool,
    pub mlp_intermediate: usize,
}

impl<S: AsRef<str>> Gemma4Geometry<'_, S> {
    fn layer_type(&self, layer: usize) -> &str {
        self.layer_types[layer].as_ref()
    }

    /// The first layer that reads shared K/V (`num_hidden_layers` when the
    /// checkpoint shares none).
    #[must_use]
    pub fn first_kv_shared_layer_idx(&self) -> usize {
        first_kv_shared_layer(self.layer_types.len(), self.num_kv_shared_layers)
    }

    #[must_use]
    pub fn is_kv_shared_layer(&self, layer: usize) -> bool {
        self.num_kv_shared_layers > 0 && layer >= self.first_kv_shared_layer_idx()
    }

    #[must_use]
    pub fn is_sliding_layer(&self, layer: usize) -> bool {
        self.layer_type(layer) == SLIDING_ATTENTION
    }

    /// `global_head_dim` on a full-attention layer, `head_dim` otherwise.
    #[must_use]
    pub fn head_dim_for_layer(&self, layer: usize) -> usize {
        if self.layer_type(layer) == FULL_ATTENTION {
            self.global_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    /// A full-attention layer takes `num_global_key_value_heads` when
    /// `attention_k_eq_v` is set or the config carried `per_layer_config`
    /// (upstream `Attention.__init__`, Blaizzy/mlx-vlm#2719); otherwise, and
    /// on every sliding layer, the base `num_key_value_heads`.
    #[must_use]
    pub fn num_kv_heads_for_layer(&self, layer: usize) -> usize {
        if (self.attention_k_eq_v || self.has_per_layer_config) && !self.is_sliding_layer(layer) {
            self.num_global_key_value_heads
                .unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    /// `attention_k_eq_v` applies to the full-attention layers only.
    #[must_use]
    pub fn uses_k_eq_v(&self, layer: usize) -> bool {
        self.attention_k_eq_v && !self.is_sliding_layer(layer)
    }

    /// The last layer of `layer`'s type before the KV-shared tail.
    fn last_unshared_of_type(&self, layer: usize) -> Option<usize> {
        let layer_type = self.layer_type(layer);
        kv_donor(self.first_kv_shared_layer_idx(), |candidate| {
            self.layer_type(candidate) == layer_type
        })
    }

    /// The layer whose K/V a KV-shared layer reads: the last layer of its
    /// own type before the shared tail. `None` for a layer that owns its
    /// K/V; an error when the unshared prefix has no layer of that type.
    pub fn kv_shared_source(&self, layer: usize) -> Result<Option<usize>, String> {
        if !self.is_kv_shared_layer(layer) {
            return Ok(None);
        }
        self.last_unshared_of_type(layer).map(Some).ok_or_else(|| {
            format!("Failed to locate KV-sharing source layer for Gemma4 layer {layer}")
        })
    }

    /// Whether this layer is the donor position of its type (see
    /// [`Gemma4LayerFacts::stores_shared_kv`]).
    #[must_use]
    pub fn stores_shared_kv(&self, layer: usize) -> bool {
        !self.is_kv_shared_layer(layer)
            && self.first_kv_shared_layer_idx() > 0
            && self.last_unshared_of_type(layer) == Some(layer)
    }

    /// No layer reads shared K/V at all.
    #[must_use]
    pub fn stored_kv_unread(&self) -> bool {
        self.first_kv_shared_layer_idx() >= self.layer_types.len()
    }

    /// The sliding window of a sliding layer.
    #[must_use]
    pub fn window(&self, layer: usize) -> Option<usize> {
        self.is_sliding_layer(layer).then_some(self.sliding_window)
    }

    /// `use_double_wide_mlp` doubles the MLP of the KV-shared layers. An
    /// error when the doubled width does not fit a `usize`.
    pub fn mlp_intermediate_size(&self, layer: usize) -> Result<usize, String> {
        if self.use_double_wide_mlp && self.is_kv_shared_layer(layer) {
            self.intermediate_size.checked_mul(2).ok_or_else(|| {
                format!(
                    "Gemma4 layer {layer}: double-wide `intermediate_size = {}` overflows",
                    self.intermediate_size
                )
            })
        } else {
            Ok(self.intermediate_size)
        }
    }

    /// The `rope_parameters` key of `layer`.
    #[must_use]
    pub fn rope_key(&self, layer: usize) -> &'static str {
        if self.is_sliding_layer(layer) {
            SLIDING_ATTENTION
        } else {
            FULL_ATTENTION
        }
    }

    /// Every fact of one layer.
    pub fn layer(&self, layer: usize) -> Result<Gemma4LayerFacts, String> {
        if layer >= self.layer_types.len() {
            return Err(format!(
                "Gemma4 layer {layer} is past layer_types ({} entries)",
                self.layer_types.len()
            ));
        }
        Ok(Gemma4LayerFacts {
            sliding: self.is_sliding_layer(layer),
            head_dim: self.head_dim_for_layer(layer),
            kv_heads: self.num_kv_heads_for_layer(layer),
            k_eq_v: self.uses_k_eq_v(layer),
            window: self.window(layer),
            kv_shared: self.is_kv_shared_layer(layer),
            kv_source: self.kv_shared_source(layer)?,
            stores_shared_kv: self.stores_shared_kv(layer),
            mlp_intermediate: self.mlp_intermediate_size(layer)?,
        })
    }

    /// One row per layer, in layer order.
    pub fn table(&self) -> Result<Vec<Gemma4LayerFacts>, String> {
        (0..self.layer_types.len())
            .map(|layer| self.layer(layer))
            .collect()
    }
}

/// The geometry fields of a Gemma 4 `text_config`, parsed from JSON with
/// `per_layer_config` already folded in. The MLX model parses the same
/// fields with serde and borrows them into a [`Gemma4Geometry`]; a reader
/// without that struct (the OpenXLA emitter) uses this one.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4TextGeometry {
    pub layer_types: Vec<String>,
    pub head_dim: usize,
    pub global_head_dim: Option<usize>,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub attention_k_eq_v: bool,
    pub has_per_layer_config: bool,
    pub num_kv_shared_layers: usize,
    pub sliding_window: usize,
    pub intermediate_size: usize,
    pub use_double_wide_mlp: bool,
    pub sliding_rope: Gemma4Rope,
    pub full_rope: Gemma4Rope,
}

impl Gemma4TextGeometry {
    /// Parse the geometry of a Gemma 4 `text_config` object.
    pub fn from_text_config(text_config: &Value) -> Result<Self, String> {
        let required = |key: &str| -> Result<usize, String> {
            text_config
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("Gemma4 text_config missing integer `{key}`"))
        };
        let optional = |key: &str| -> Result<Option<usize>, String> {
            match text_config.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(value) => value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .map(Some)
                    .ok_or_else(|| format!("Gemma4 text_config `{key}` must be an integer")),
            }
        };
        let flag = |key: &str| -> Result<bool, String> {
            match text_config.get(key) {
                None | Some(Value::Null) => Ok(false),
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| format!("Gemma4 text_config `{key}` must be a boolean")),
            }
        };
        let layer_types: Vec<String> = text_config
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| "Gemma4 text_config missing array `layer_types`".to_string())?
            .iter()
            .map(|entry| {
                entry
                    .as_str()
                    .filter(|name| matches!(*name, SLIDING_ATTENTION | FULL_ATTENTION))
                    .map(str::to_string)
                    .ok_or_else(|| {
                        "Gemma4 text_config `layer_types` entries must be \
                         `sliding_attention` or `full_attention`"
                            .to_string()
                    })
            })
            .collect::<Result<_, _>>()?;
        let layers = required("num_hidden_layers")?;
        if layer_types.len() != layers {
            return Err(format!(
                "Gemma4 text_config has {} layer_types for {layers} layers",
                layer_types.len()
            ));
        }
        let head_dim = required("head_dim")?;
        let num_key_value_heads = required("num_key_value_heads")?;
        let mut global_head_dim = optional("global_head_dim")?;
        let mut num_global_key_value_heads = optional("num_global_key_value_heads")?;
        let per_layer_config = match text_config.get("per_layer_config") {
            None | Some(Value::Null) => None,
            Some(Value::Object(map)) => Some(map),
            Some(_) => return Err("Gemma4 text_config `per_layer_config` must be an object".into()),
        };
        let layer_type_refs: Vec<&str> = layer_types.iter().map(String::as_str).collect();
        if let Some((full_head_dim, full_kv_heads)) = gemma4_global_attention_from_per_layer_config(
            per_layer_config,
            &layer_type_refs,
            head_dim,
            num_key_value_heads,
        )? {
            global_head_dim = Some(full_head_dim);
            num_global_key_value_heads = Some(full_kv_heads);
        }
        Ok(Self {
            head_dim,
            global_head_dim,
            num_key_value_heads,
            num_global_key_value_heads,
            attention_k_eq_v: flag("attention_k_eq_v")?,
            has_per_layer_config: per_layer_config.is_some(),
            num_kv_shared_layers: optional("num_kv_shared_layers")?.unwrap_or(0),
            sliding_window: required("sliding_window")?,
            intermediate_size: required("intermediate_size")?,
            use_double_wide_mlp: flag("use_double_wide_mlp")?,
            sliding_rope: Gemma4Rope::from_text_config(text_config, SLIDING_ATTENTION)?,
            full_rope: Gemma4Rope::from_text_config(text_config, FULL_ATTENTION)?,
            layer_types,
        })
    }

    /// The borrowed view the per-layer rules run on.
    #[must_use]
    pub fn geometry(&self) -> Gemma4Geometry<'_, String> {
        Gemma4Geometry {
            layer_types: &self.layer_types,
            head_dim: self.head_dim,
            global_head_dim: self.global_head_dim,
            num_key_value_heads: self.num_key_value_heads,
            num_global_key_value_heads: self.num_global_key_value_heads,
            attention_k_eq_v: self.attention_k_eq_v,
            has_per_layer_config: self.has_per_layer_config,
            num_kv_shared_layers: self.num_kv_shared_layers,
            sliding_window: self.sliding_window,
            intermediate_size: self.intermediate_size,
            use_double_wide_mlp: self.use_double_wide_mlp,
        }
    }

    /// The RoPE entry of `layer`'s type.
    #[must_use]
    pub fn rope_for_layer(&self, layer: usize) -> Gemma4Rope {
        if self.geometry().is_sliding_layer(layer) {
            self.sliding_rope
        } else {
            self.full_rope
        }
    }
}

#[cfg(test)]
#[path = "gemma4_layout_tests.rs"]
mod tests;
