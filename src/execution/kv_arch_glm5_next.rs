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

//! GLM-5 Next (`glm5_next`) state sizing (issue #3880).
//!
//! The stack interleaves KDA linear-attention layers with sparse NoPE MLA
//! layers (`models::glm5_next`). Nothing lives in a `KVCache`: every layer
//! keeps named recurrent slots. Only the sparse layers grow with the context:
//!
//! - every sparse layer keeps a `[1, S, kv_lora_rank]` latent;
//! - a sparse layer that runs its own indexer (`indexer_types` `full`) also
//!   keeps `[1, S / index_kpool, index_head_dim]` pooled keys, plus at most
//!   `index_kpool - 1` pending key and gate rows.
//!
//! The latent and the pending rows are in the activation dtype; the pooled
//! keys are float32 always (issue #3895). Both per-token buffers grow
//! `KV_CACHE_ALLOC_STEP` tokens at a time, which [`super::sum_groups`] already
//! rounds the context to. A KDA layer holds a fixed `[H, D, D]` state and a
//! `[K - 1, 3 * H * D]` conv window in the activation dtype, charged once per
//! sequence like Raon-1's RDA state. The state stays in the activation dtype
//! only where the Metal gated-delta kernel stores it so
//! (`metal_gated_delta_forward_impl` casts it to the dtype of `q`); every
//! other backend keeps it in float32 (issue #3953).
//!
//! The activation dtype is read from the checkpoint's safetensors headers, not
//! from the config's `dtype`: the loader never casts weights to it, and MLX
//! promotes a half-precision norm with float16 quantization scales to float32
//! (issue #3953). The declared dtype is used only when the headers give no
//! answer.
//!
//! Without this arm the config's `kv_lora_rank` sent GLM-5 Next down the
//! DeepSeek-V2 decompressed branch, sizing all 45 layers at 64 per-head K/V
//! rows per token.

use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use serde_json::Value;

use super::KvGroup;
use crate::execution::config_fields::kv_decoder_model_type;
use crate::models::glm5_next::attention::POOLED_KEY_BYTES;
use crate::models::glm5_next::sanitize::{is_final_norm_key, is_kv_a_proj_scales_key};
use crate::models::glm5_next::{Glm5NextMixer, Glm5NextTextConfig};

/// Whether `model_type` (lowercased) is a GLM-5 Next decoder.
pub(super) fn is_glm5_next(model_type: &str) -> bool {
    matches!(model_type, "glm5_next" | "glm5_next_text")
}

/// Normalize one declared dtype value to a name sizing understands.
///
/// A leading `torch.` is stripped; only `float32`, `bfloat16` and `float16`
/// are accepted. Anything else (`auto`, an empty string, an unknown name) is
/// skipped so the caller keeps looking (issue #3953).
fn normalize_dtype(value: Option<&Value>) -> Option<&'static str> {
    let value = value?.as_str()?;
    let value = value.strip_prefix("torch.").unwrap_or(value);
    match value {
        "float32" => Some("float32"),
        "bfloat16" => Some("bfloat16"),
        "float16" => Some("float16"),
        _ => None,
    }
}

/// The strict declared dtype of one config section: `dtype`, then `torch_dtype`.
fn section_dtype(section: &Value) -> Option<&'static str> {
    ["dtype", "torch_dtype"]
        .iter()
        .find_map(|k| normalize_dtype(section.get(*k)))
}

/// The declared dtype of the checkpoint: the text section's `dtype` then
/// `torch_dtype`, then the same keys on the wrapper (issue #3953).
fn declared_dtype_name(text: &Value, wrapper: &Value) -> Option<&'static str> {
    section_dtype(text).or_else(|| section_dtype(wrapper))
}

/// Bytes of one activation element: 4 for a float32 checkpoint, else 2.
fn act_bytes(text: &Value, wrapper: &Value) -> u64 {
    if declared_dtype_name(text, wrapper) == Some("float32") {
        4
    } else {
        2
    }
}

/// Promote the final norm's tag and the `kv_a_proj_with_mqa` scales' tag the
/// way MLX promotes them: equal tags keep their dtype, float16 with bfloat16
/// gives float32, and anything with float32 gives float32. Without scales the
/// norm's tag alone decides. `None` when the norm tag is missing or unknown.
///
/// Applied on every backend. The CUDA build types bfloat16 with float32 as
/// bfloat16, so on CUDA this can overestimate the activation width, the safe
/// direction for a memory budget (issue #3953).
fn activation_dtype_from_tags(norm: Option<&str>, scales: Option<&str>) -> Option<&'static str> {
    let norm = match norm? {
        "F32" => "float32",
        "BF16" => "bfloat16",
        "F16" => "float16",
        _ => return None,
    };
    let scales = match scales {
        Some("F32") => Some("float32"),
        Some("BF16") => Some("bfloat16"),
        Some("F16") => Some("float16"),
        _ => None,
    };
    match (norm, scales) {
        ("float32", _) | (_, Some("float32")) => Some("float32"),
        (a, None) => Some(a),
        (a, Some(b)) if a == b => Some(a),
        // float16 with bfloat16 promotes to float32.
        _ => Some("float32"),
    }
}

/// Read the activation dtype from the checkpoint's shard headers: the final
/// norm tag plus the sparse attention `kv_a_proj_with_mqa` (or fused
/// `qkv_a_proj`) scales tag, promoted with MLX rules (issue #3953). MTP layers
/// at or past `num_hidden_layers` are skipped, since the loader drops them.
fn read_activation_dtype(
    dir: &Path,
    num_hidden_layers: Option<usize>,
) -> Result<Option<&'static str>, String> {
    let mut norm = |name: &str| is_final_norm_key(name);
    let mut scales = |name: &str| is_kv_a_proj_scales_key(name, num_hidden_layers);
    let answers = mlxcel_core::weights::dir_tensor_dtype(dir, &mut [&mut norm, &mut scales])?;
    Ok(activation_dtype_from_tags(
        answers[0].as_deref(),
        answers[1].as_deref(),
    ))
}

/// Identity of one model directory's weight files for the header lookup: the
/// directory, and the name, length and modification time of the index and of
/// every top-level `*.safetensors` (issue #3953), plus the text layer count
/// that decides which scales are read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HeaderKey {
    dir: PathBuf,
    num_hidden_layers: Option<usize>,
    files: Vec<(String, u64, Option<SystemTime>)>,
}

fn header_key(dir: &Path, num_hidden_layers: Option<usize>) -> HeaderKey {
    let mut files = Vec::new();
    let mut add = |name: String, path: &Path| {
        let meta = std::fs::metadata(path).ok();
        let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified = meta.and_then(|m| m.modified().ok());
        files.push((name, len, modified));
    };
    let index = dir.join("model.safetensors.index.json");
    if std::fs::symlink_metadata(&index).is_ok() {
        add("model.safetensors.index.json".to_string(), &index);
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "safetensors")
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
            {
                add(name.to_string(), &path);
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    HeaderKey {
        dir: dir.to_path_buf(),
        num_hidden_layers,
        files,
    }
}

/// One-entry process-global cache of the header-derived activation dtype.
///
/// A repeated sizing call over an unchanged directory reads the shard headers
/// once; a rewritten shard (new length or modification time) or a different
/// directory reads them again. A failed lookup is cached too (issue #3953).
#[derive(Default)]
pub(super) struct ActivationDtypeCache {
    slot: Mutex<Option<(HeaderKey, Result<Option<&'static str>, String>)>>,
}

impl ActivationDtypeCache {
    /// Answer from the cache when the directory's key is unchanged, else run
    /// `read` and remember its result. `read` is the counting hook in tests.
    pub(super) fn get(
        &self,
        dir: &Path,
        num_hidden_layers: Option<usize>,
        read: impl FnOnce() -> Result<Option<&'static str>, String>,
    ) -> Result<Option<&'static str>, String> {
        let key = header_key(dir, num_hidden_layers);
        if let Ok(guard) = self.slot.lock()
            && let Some((cached, result)) = guard.as_ref()
            && *cached == key
        {
            return result.clone();
        }
        let result = read();
        if let Ok(mut guard) = self.slot.lock() {
            *guard = Some((key, result.clone()));
        }
        result
    }
}

static ACTIVATION_DTYPE_CACHE: LazyLock<ActivationDtypeCache> =
    LazyLock::new(ActivationDtypeCache::default);

/// Write the checkpoint's activation dtype into the GLM-5 Next decoder section
/// (issue #3953).
///
/// The header-derived dtype (promoted norm and scales tags) wins over the
/// declared one, because the loader never casts to the declared dtype; the
/// strict declared dtype (text section, then wrapper) is written when the
/// headers give no answer. A failed or empty header lookup leaves the config
/// alone, and so the size at two bytes per element unless a dtype is declared.
///
/// Other model families return before touching a weight file.
pub(super) fn fill_dtype_from_weights(config: &mut Value, model_dir: &Path) {
    let model_type = kv_decoder_model_type(config).unwrap_or_default();
    if !is_glm5_next(&model_type.to_ascii_lowercase()) {
        return;
    }
    let text_section = config.get("text_config").unwrap_or(config);
    let num_hidden_layers = text_section
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());
    let from_headers = ACTIVATION_DTYPE_CACHE
        .get(model_dir, num_hidden_layers, || {
            read_activation_dtype(model_dir, num_hidden_layers)
        })
        .ok()
        .flatten();
    let dtype =
        from_headers.or_else(|| section_dtype(text_section).or_else(|| section_dtype(config)));
    let Some(dtype) = dtype else {
        return;
    };
    let text = if config.get("text_config").is_some() {
        &mut config["text_config"]
    } else {
        config
    };
    if let Some(text) = text.as_object_mut() {
        text.insert("dtype".to_string(), Value::from(dtype));
    }
}

/// The resolved text config, or `None` when it does not parse.
fn config(text: &Value) -> Option<Glm5NextTextConfig> {
    Glm5NextTextConfig::from_value(text.clone()).ok()
}

/// `(sparse layers with their own indexer, shared sparse layers, KDA layers)`.
fn layer_counts(config: &Glm5NextTextConfig) -> (u64, u64, u64) {
    let (mut full, mut shared, mut linear) = (0, 0, 0);
    for i in 0..config.num_hidden_layers {
        match config.mixer(i) {
            Glm5NextMixer::SparseFull => full += 1,
            Glm5NextMixer::SparseShared => shared += 1,
            Glm5NextMixer::Linear => linear += 1,
        }
    }
    (full, shared, linear)
}

/// Per-token groups of the sparse layers: latent plus pooled key for the
/// indexer layers, latent alone for the shared ones.
pub(super) fn groups(text: &Value, wrapper: &Value) -> Option<Vec<KvGroup>> {
    let cfg = config(text)?;
    let (full, shared, _) = layer_counts(&cfg);
    let bytes = act_bytes(text, wrapper);
    let latent = cfg.kv_lora_rank as u64;
    let pooled = (cfg.index_head_dim as u64).div_ceil(cfg.index_kpool.max(1) as u64);
    let group = |layers: u64, pooled: u64| KvGroup {
        layers,
        elems_per_token: latent.saturating_add(pooled),
        window: None,
        // The slots keep these dtypes whatever the KV mode is.
        fixed_bytes_per_token: Some(
            latent
                .saturating_mul(bytes)
                .saturating_add(pooled.saturating_mul(POOLED_KEY_BYTES)),
        ),
    };
    Some(
        [group(full, pooled), group(shared, 0)]
            .into_iter()
            .filter(|g| g.layers > 0)
            .collect(),
    )
}

/// Per-sequence bytes that do not grow with the context: every KDA layer's
/// SSM state and conv window, and the indexer layers' pending pool rows.
pub(super) fn fixed_state_bytes(text: &Value, wrapper: &Value) -> Option<u64> {
    let cfg = config(text)?;
    let (full, _, linear) = layer_counts(&cfg);
    let bytes = act_bytes(text, wrapper);
    let heads = cfg.linear_num_heads as u64;
    let head_dim = cfg.linear_head_dim as u64;
    let kernel = cfg.linear_conv_kernel_dim as u64;
    // The standard Metal gated-delta kernel stores the recurrent state in the
    // dtype of `q` (`metal_gated_delta_forward_impl`), which is the activation
    // dtype here; every other backend (the ops fallback) keeps it in float32.
    let metal_state = cfg!(target_os = "macos")
        && crate::models::gated_delta::supports_metal_gated_delta_kernel(
            heads as i32,
            heads as i32,
            head_dim as i32,
            head_dim as i32,
        );
    let state_bytes = if metal_state { bytes } else { 4 };
    let ssm = heads
        .saturating_mul(head_dim)
        .saturating_mul(head_dim)
        .saturating_mul(state_bytes);
    let conv = kernel
        .saturating_sub(1)
        .saturating_mul(3)
        .saturating_mul(heads)
        .saturating_mul(head_dim)
        .saturating_mul(bytes);
    // Pending keys and gate logits: at most `kpool - 1` rows each.
    let pending = (cfg.index_kpool as u64)
        .saturating_sub(1)
        .saturating_mul(2)
        .saturating_mul(cfg.index_head_dim as u64)
        .saturating_mul(bytes);
    Some(
        linear
            .saturating_mul(ssm.saturating_add(conv))
            .saturating_add(full.saturating_mul(pending)),
    )
}
