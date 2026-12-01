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

//! Signed blockwise Hadamard rotation for Prism `prism_hadamard_qwen35` packs.
//!
//! A Prism Hadamard pack stores ordinary MLX 2-bit affine weights with a
//! signed, blockwise, normalized Walsh-Hadamard rotation folded into each
//! packed projection's *input* axis. Inference applies the same rotation to
//! the activations before the quantized matmul (and the inverse rotation to an
//! embedding lookup, because the table rows live in the rotated basis).
//!
//! The pack's `config.json` names which modules are rotated in a `modules`
//! manifest. This module parses and validates that manifest
//! ([`manifest_from_config`]), implements the rotation itself
//! ([`prism_hadamard_rotate`]), and carries the staging registry the layer
//! constructors consult ([`stage`], [`claim`]) so no model file has to thread
//! the manifest through dozens of call sites.
//!
//! Sign placement follows upstream mlx-lm/mlx-vlm exactly: cast to f32,
//! multiply by `signs` before the transform when forward and after it when
//! inverse, run `hadamard_transform` over `[-1, block]` with
//! `scale = 1/sqrt(block)`, then cast back.

use crate::dtype::FLOAT32;
use crate::ffi;
use crate::ffi::MlxArray;
use cxx::UniquePtr;
use std::cell::RefCell;

/// The block sizes the packs may declare. mlx-vlm stops at 4096 and mlx-lm
/// allows 8192, so the union is accepted.
pub const HADAMARD_BLOCKS: [i32; 6] = [0, 512, 1024, 2048, 4096, 8192];

/// The exact quantization block every Hadamard pack must declare.
fn expected_quantization() -> serde_json::Value {
    serde_json::json!({"bits": 2, "group_size": 128, "mode": "affine"})
}

/// One record of the pack's `modules` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HadamardModule {
    /// Normalized module path in the text model's key space, e.g.
    /// `model.layers.23.mlp.up_proj`.
    pub path: String,
    /// Rotation block; `0` means the module is not rotated and carries no
    /// `signs` tensor.
    pub block: i32,
    /// `true` for an embedding table, `false` for a linear projection.
    pub embedding: bool,
}

/// A validated `prism_hadamard_qwen35` manifest.
#[derive(Debug, Clone)]
pub struct HadamardManifest {
    /// Pack schema: `1` is the text-only mlx-lm layout, `2` the mlx-vlm
    /// vision-language layout.
    pub schema_version: u32,
    pub modules: Vec<HadamardModule>,
}

/// What kind of module a claim is for, used to check the manifest's
/// `embedding` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HadamardKind {
    Linear,
    Embedding,
}

/// The rotation parameters of one claimed manifest record.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HadamardClaim {
    pub block: i32,
}

struct StagedModule {
    path: String,
    block: i32,
    embedding: bool,
    claimed: bool,
}

struct StagedScope {
    modules: Vec<StagedModule>,
}

thread_local! {
    /// Stack of staged manifests. Only the innermost scope is searched, and
    /// each scope is popped by [`HadamardScope::finish`] or by its `Drop`.
    static STAGED: RefCell<Vec<StagedScope>> = const { RefCell::new(Vec::new()) };
}

/// RAII scope for one model construction.
///
/// Push with [`stage`]; finish with [`HadamardScope::finish`] after the model
/// is built so an unclaimed manifest path fails the load. Dropping without
/// finishing pops the scope silently, which is what a failed construction
/// does: the next load must not inherit stale claims.
pub struct HadamardScope {
    active: bool,
}

impl HadamardScope {
    /// Pop the scope and fail when any manifest path was never claimed by a
    /// constructed layer.
    ///
    /// # Errors
    ///
    /// Returns an error naming every unclaimed path.
    pub fn finish(mut self) -> Result<(), String> {
        self.active = false;
        let scope = STAGED.with(|staged| staged.borrow_mut().pop());
        let Some(scope) = scope else {
            return Err("Hadamard manifest scope was already popped".to_string());
        };
        let unclaimed: Vec<&str> = scope
            .modules
            .iter()
            .filter(|module| !module.claimed)
            .map(|module| module.path.as_str())
            .collect();
        if unclaimed.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "Hadamard pack names modules that no packed layer claimed (not a packed linear or \
                 embedding): {}",
                unclaimed.join(", ")
            ))
        }
    }
}

impl Drop for HadamardScope {
    fn drop(&mut self) {
        if self.active {
            STAGED.with(|staged| {
                staged.borrow_mut().pop();
            });
        }
    }
}

/// Stage a validated manifest for the model construction that follows.
///
/// Every [`crate::layers::UnifiedLinear`] and
/// [`crate::layers::UnifiedEmbedding`] built while the scope is alive claims
/// its own prefix, so the loader needs no per-projection changes.
pub fn stage(manifest: &HadamardManifest) -> HadamardScope {
    let scope = StagedScope {
        modules: manifest
            .modules
            .iter()
            .map(|module| StagedModule {
                path: module.path.clone(),
                block: module.block,
                embedding: module.embedding,
                claimed: false,
            })
            .collect(),
    };
    STAGED.with(|staged| staged.borrow_mut().push(scope));
    HadamardScope { active: true }
}

/// Claim the staged manifest record for `prefix`, if any.
///
/// Searches the innermost staged scope only. A claimed path with the wrong
/// module kind is a named error; claiming the same path twice is not an
/// error (the same layer may be probed more than once).
///
/// # Errors
///
/// Returns an error when the manifest marks `prefix` as the other module kind.
pub(crate) fn claim(prefix: &str, kind: HadamardKind) -> Result<Option<HadamardClaim>, String> {
    STAGED.with(|staged| {
        let mut stack = staged.borrow_mut();
        let Some(scope) = stack.last_mut() else {
            return Ok(None);
        };
        let Some(module) = scope
            .modules
            .iter_mut()
            .find(|module| module.path == prefix)
        else {
            return Ok(None);
        };
        let wants_embedding = kind == HadamardKind::Embedding;
        if module.embedding != wants_embedding {
            return Err(format!(
                "Hadamard pack module {prefix} is marked embedding={} in the manifest but was \
                 loaded as {}",
                module.embedding,
                if wants_embedding {
                    "an embedding"
                } else {
                    "a linear"
                }
            ));
        }
        module.claimed = true;
        Ok(Some(HadamardClaim {
            block: module.block,
        }))
    })
}

/// Validate the pack's manifest from a checkpoint `config.json` value.
///
/// Returns `Ok(None)` when the config's `model_type` is not
/// `prism_hadamard_qwen35`. A bare `schema_version` is deliberately not a
/// trigger: only a Prism pack declares one, and keying on it would fail the
/// load of some future non-Prism Qwen3.5 config that happens to carry the key.
/// Every violation is a named error that mentions the offending field, and
/// the module path where one applies.
///
/// # Errors
///
/// Returns an error for an unsupported schema, namespace, GDN layout or base
/// model, a quantization block other than 2-bit affine group size 128, a
/// malformed or duplicate module record, and an empty manifest.
pub fn manifest_from_config(
    config: &serde_json::Value,
) -> Result<Option<HadamardManifest>, String> {
    let is_hadamard =
        config.get("model_type").and_then(|v| v.as_str()) == Some("prism_hadamard_qwen35");
    if !is_hadamard {
        return Ok(None);
    }

    // Upstream mlx-lm defaults an absent schema to 2. A pack that names the
    // model type but omits the schema still has to validate against one.
    let schema_version = match config.get("schema_version") {
        Some(value) => {
            let schema = value.as_u64().ok_or_else(|| {
                format!("Hadamard pack schema_version must be 1 or 2, got {}", value)
            })?;
            if schema != 1 && schema != 2 {
                return Err(format!(
                    "Hadamard pack schema_version must be 1 or 2, got {schema}"
                ));
            }
            schema as u32
        }
        None => 2,
    };

    let expected_namespace = match schema_version {
        1 => "mlx-lm-text",
        _ => "mlx-vlm-qwen3_5",
    };
    let namespace = config
        .get("tensor_namespace")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            format!(
                "Hadamard pack schema {schema_version} requires tensor_namespace \
                 {expected_namespace:?}, but the key is missing"
            )
        })?;
    if namespace != expected_namespace {
        return Err(format!(
            "Hadamard pack schema {schema_version} requires tensor_namespace \
             {expected_namespace:?}, got {namespace:?}"
        ));
    }

    // Absent means the default; present with any other type is a named error,
    // so a mistyped field cannot silently fall back to the accepted value.
    let gdn_layout = match config.get("gdn_activation_layout") {
        Some(value) => value.as_str().ok_or_else(|| {
            format!(
                "Hadamard packs require gdn_activation_layout=\"grouped\", but the key is not a \
                 string: {value}"
            )
        })?,
        None => "grouped",
    };
    if gdn_layout != "grouped" {
        return Err(format!(
            "Hadamard packs require gdn_activation_layout=\"grouped\", got {gdn_layout:?}"
        ));
    }

    if schema_version == 2 {
        let base_model_type = match config.get("base_model_type") {
            Some(value) => value.as_str().ok_or_else(|| {
                format!(
                    "Hadamard packs require base_model_type=\"qwen3_5\", but the key is not a \
                     string: {value}"
                )
            })?,
            None => "qwen3_5",
        };
        if base_model_type != "qwen3_5" {
            return Err(format!(
                "Hadamard packs require base_model_type=\"qwen3_5\", got {base_model_type:?}"
            ));
        }
    }

    let quantization = config.get("quantization").ok_or_else(|| {
        "Hadamard packs require quantization {bits: 2, group_size: 128, mode: \"affine\"}, but the \
         key is missing"
            .to_string()
    })?;
    if *quantization != expected_quantization() {
        return Err(format!(
            "Hadamard packs require quantization {{bits: 2, group_size: 128, mode: \"affine\"}}, \
             got {quantization}"
        ));
    }

    let records = config
        .get("modules")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            "Hadamard pack is missing its packed module manifest (modules)".to_string()
        })?;
    if records.is_empty() {
        return Err(
            "Hadamard pack is missing its packed module manifest (modules is empty)".to_string(),
        );
    }

    let mut modules = Vec::with_capacity(records.len());
    let mut seen = std::collections::HashSet::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let object = record.as_object().ok_or_else(|| {
            format!("Hadamard pack modules[{index}] must be an object, got {record}")
        })?;
        let raw_path = object
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Hadamard pack modules[{index}] is missing a string path"))?;
        if raw_path.is_empty() {
            return Err(format!("Hadamard pack modules[{index}] has an empty path"));
        }
        let path = normalize_module_path(raw_path);

        let block_value = object
            .get("block")
            .ok_or_else(|| format!("Hadamard pack module {path} is missing block"))?;
        let block_i64 = block_value.as_i64().ok_or_else(|| {
            format!("Hadamard pack module {path} block must be an integer, got {block_value}")
        })?;
        let block = i32::try_from(block_i64).map_err(|_| {
            format!("Hadamard pack module {path} block is out of range: {block_i64}")
        })?;
        if !HADAMARD_BLOCKS.contains(&block) {
            return Err(format!(
                "Hadamard pack module {path} has invalid block {block}; expected one of \
                 {HADAMARD_BLOCKS:?}"
            ));
        }

        let embedding = object
            .get("embedding")
            .and_then(|v| v.as_bool())
            .ok_or_else(|| format!("Hadamard pack module {path} embedding must be a boolean"))?;
        let dtype = object
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Hadamard pack module {path} is missing a string dtype"))?;
        if dtype != "float16" {
            return Err(format!(
                "Hadamard pack module {path} declares unsupported activation dtype {dtype:?}; \
                 expected \"float16\""
            ));
        }

        if !seen.insert(path.clone()) {
            return Err(format!("Duplicate Hadamard packed module: {path}"));
        }
        modules.push(HadamardModule {
            path,
            block,
            embedding,
        });
    }

    Ok(Some(HadamardManifest {
        schema_version,
        modules,
    }))
}

/// Normalize the two namespaced spellings the packs use to the text model's
/// key space. Every other path is returned unchanged.
fn normalize_module_path(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = path.strip_prefix("language_model.model.") {
        format!("model.{rest}")
    } else {
        path.to_string()
    }
}

/// Pure width checks for one packed module.
///
/// The packed plane must describe a width divisible by the 128-element group,
/// and a non-zero block must divide that width. Both are checked at load so a
/// mismatched packing fails with a name instead of aborting inside MLX at the
/// first forward.
///
/// # Errors
///
/// Returns an error naming `path` when either width rule fails.
pub fn validate_hadamard_width(path: &str, in_features: usize, block: i32) -> Result<(), String> {
    if in_features == 0 || !in_features.is_multiple_of(128) {
        return Err(format!(
            "Hadamard packed module {path} has input width {in_features}, which is not divisible \
             by the 128-element quantization group"
        ));
    }
    if !HADAMARD_BLOCKS.contains(&block) {
        return Err(format!(
            "Hadamard packed module {path} has invalid block {block}; expected one of \
             {HADAMARD_BLOCKS:?}"
        ));
    }
    if block != 0 && !in_features.is_multiple_of(block as usize) {
        return Err(format!(
            "Hadamard packed module {path} has input width {in_features}, which is not divisible \
             by its rotation block {block}"
        ));
    }
    Ok(())
}

/// Load and validate the sign vector of one packed module.
///
/// For `block > 0` the `<prefix>.signs` tensor is required, must be an f32
/// 1-D vector of `in_features` entries, and every entry must be exactly -1 or
/// +1 (a NaN fails the check too). For `block == 0` nothing is required and
/// `None` is returned.
///
/// # Errors
///
/// Returns an error naming the missing or malformed key.
pub(crate) fn load_signs(
    weights: &crate::weights::WeightMap,
    prefix: &str,
    block: i32,
    in_features: usize,
) -> Result<Option<UniquePtr<MlxArray>>, String> {
    if block == 0 {
        return Ok(None);
    }
    let signs_name = format!("{prefix}.signs");
    let signs = weights
        .get(&signs_name)
        .map(|signs| ffi::copy(signs))
        .ok_or_else(|| format!("Missing Hadamard sign vector: {signs_name}"))?;

    let dtype = ffi::array_dtype(&signs);
    if dtype != FLOAT32 {
        return Err(format!(
            "Hadamard sign vector {signs_name} has dtype {dtype}, expected float32"
        ));
    }
    let expected_shape = [in_features as i32];
    let shape = ffi::array_shape(&signs);
    if shape.as_slice() != expected_shape.as_slice() {
        return Err(format!(
            "Hadamard sign vector {signs_name} has shape {shape:?}, expected {expected_shape:?}"
        ));
    }

    let squared = ffi::multiply(&signs, &signs);
    let ones = ffi::full_f32(&expected_shape, 1.0, FLOAT32);
    let not_one = ffi::not_equal(&squared, &ones);
    let any_bad = ffi::any_all(&not_one);
    if ffi::item_bool(&any_bad) {
        return Err(format!(
            "Hadamard sign vector {signs_name} must contain only -1 and +1"
        ));
    }
    Ok(Some(signs))
}

/// Signed, normalized blockwise Walsh-Hadamard rotation of the last axis.
///
/// Casts to f32, multiplies by `signs` first (forward) or last (inverse), runs
/// the normalized transform over `[-1, block]`, reshapes back, and casts to
/// the input dtype. `block == 0` is not rotated and returns a copy.
///
/// # Panics
///
/// Panics when `block` is not a power of two (inherited from
/// [`crate::ops::wht_scaled`]) or when the last axis is not a multiple of
/// `block`. Both are load-time-validated invariants of a Hadamard pack.
pub fn prism_hadamard_rotate(
    x: &MlxArray,
    block: i32,
    signs: &MlxArray,
    inverse: bool,
) -> UniquePtr<MlxArray> {
    if block <= 0 {
        return ffi::copy(x);
    }
    let dtype = ffi::array_dtype(x);
    let shape = ffi::array_shape(x);
    let xf = ffi::astype(x, FLOAT32);
    let xf = if inverse {
        xf
    } else {
        ffi::multiply(&xf, signs)
    };
    let flat = ffi::reshape(&xf, &[-1, block]);
    let scale = (1.0f64 / (block as f64).sqrt()) as f32;
    let transformed = crate::ops::wht_scaled(&flat, scale);
    let out = ffi::reshape(&transformed, &shape);
    let out = if inverse {
        ffi::multiply(&out, signs)
    } else {
        out
    };
    ffi::astype(&out, dtype)
}
