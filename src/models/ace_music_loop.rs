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

//! The ACE-Music language model: a 24-layer Qwen 3.5 text decoder whose middle
//! eight layers run one to three times (issue #3938).
//!
//! `config.json` declares a plain `qwen3_5` model. The loop is only visible in
//! the `loop/` directory beside the weights, so everything that reads the
//! config from a directory (detection, sizing, the context window) asks this
//! module too.
//!
//! At depth `d` the visits are `0..8`, then `8..16` repeated `d` times, then
//! `16..24`. The walk is the Qwen 3.5 visit walker; the state injection in
//! front of every core entry is the shared
//! [`LoopBoundary`](crate::models::loop_boundary::LoopBoundary). This module
//! owns what is specific to the checkpoint: file and tensor names, the layout,
//! the derivation of the constants, and the initial-state table.
//!
//! Derived from `acemusic/lm/flash_loop.py` and `acemusic/lm/loop_config.py`
//! of ACE-Music (Apache License 2.0). See `NOTICE`.

use std::path::{Path, PathBuf};

use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::models::layer_visits::LayerVisitPlan;
use crate::models::loop_boundary::{LoopBoundary, LoopBoundaryParams};
use crate::models::qwen3_5::{
    LoopInstall, MAX_ERROR_VALUE_CHARS, Qwen35Config, Qwen35Model, truncate_for_error,
};

/// Physical layers before, inside and after the looped core.
const LAYOUT: [usize; 3] = [8, 8, 8];

/// Rows of the initial-state table: the hard context limit.
pub(crate) const CONTEXT_POSITIONS: usize = 24_576;

/// Core passes when neither the caller nor `loop/config.json` names a depth.
const DEFAULT_DEPTH: usize = 2;

/// Most core passes the checkpoint supports.
const MAX_DEPTH: usize = 3;

/// Seed of the generated initial-state table.
const INITIAL_STATE_SEED: u64 = 42;

/// The width the pinned rows below belong to.
const PINNED_WIDTH: usize = 2048;

/// Position and SHA-256 of the little-endian bf16 bytes of four whole rows of
/// the table Python mlx generates for [`PINNED_WIDTH`]. A generated table must
/// reproduce them.
///
/// The whole table is not pinned: MLX's CPU and Metal backends round 43 of its
/// 50,331,648 values differently (by at most two steps), so one digest over it
/// would refuse a correct table on another backend. These rows are equal on
/// both.
const PINNED_ROWS: [(i32, &str); 4] = [
    (
        0,
        "4dc6a64a19afe757211461a85f936fc34a34e2608396e9c81deafa0be7697c6a",
    ),
    (
        1,
        "a223765484f77fb1ddcc1e52f176ff3ac657e3159c5eb97a76fd447bf694c513",
    ),
    (
        12_345,
        "63000b4a1ae1fa8f89baed905b15ba2114c5440239805178e2bc0936e24471f3",
    ),
    (
        24_575,
        "9f96ea3dca795741d4cd12ea6055a6e050f2f50fb59e99be2efa7d74cc1e6e5b",
    ),
];

const LOOP_DIR: &str = "loop";
const LOOP_CONFIG: &str = "config.json";
const LOOP_WEIGHTS: &str = "weights.safetensors";
const LOOP_INITIAL_STATE: &str = "initial_state.safetensors";

const FAMILY: &str = "ACE-Music language model";

/// Why the speculative paths do not run on this model.
pub const ACE_MUSIC_SPECULATIVE_REFUSAL: &str = "The ACE-Music language model does not support speculative decoding: the Qwen 3.5 verify, \
     capture and MTP paths run the physical layers once each, without the loop. Omit \
     --draft-model / --draft-kind / --draft-block-size / --prompt-lookup to run classic decode.";

fn err(detail: impl std::fmt::Display) -> String {
    format!("{FAMILY}: {detail}")
}

/// An untrusted config value as an error message shows it, capped.
fn shown(value: &Value) -> String {
    truncate_for_error(&value.to_string(), MAX_ERROR_VALUE_CHARS)
}

/// Files whose presence marks a looped checkpoint, relative to its directory.
pub(crate) const LOOP_MARKERS: [[&str; 2]; 2] = [[LOOP_DIR, LOOP_CONFIG], [LOOP_DIR, LOOP_WEIGHTS]];

/// Whether `model_dir` holds the loop of an ACE-Music language model.
///
/// Used by: detection, and the plain Qwen 3.5 loaders, which would otherwise
/// run the 24 physical layers once each.
pub(crate) fn has_loop(model_dir: &Path) -> bool {
    LOOP_MARKERS
        .iter()
        .any(|[dir, file]| model_dir.join(dir).join(file).is_file())
}

/// Whether `config` (the whole `config.json` of `model_dir`) is an ACE-Music
/// language model.
pub(crate) fn is_ace_music_lm(model_dir: &Path, config: &Value) -> bool {
    matches!(
        config.get("model_type").and_then(Value::as_str),
        Some("qwen3_5" | "qwen3_5_text")
    ) && has_loop(model_dir)
}

/// `Err` when a loader that runs each physical layer once is pointed at a
/// looped checkpoint.
///
/// Used by: `Qwen35Model::load`, `Qwen35Model::load_text_backbone` and
/// `Qwen35StageModel::load`.
pub(crate) fn refuse_plain_load(model_dir: &Path) -> Result<(), String> {
    if has_loop(model_dir) {
        return Err(err(format!(
            "{} has a {LOOP_DIR}/ directory, so it is not a plain Qwen 3.5 checkpoint and this \
             loader would run it without its loop",
            model_dir.display()
        )));
    }
    Ok(())
}

/// The validated `loop/config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct LoopConfig {
    depth: Option<usize>,
    /// `Some` for orthogonal injection, `None` for additive injection.
    ortho_eps: Option<f32>,
}

fn parse_loop_config(config: &Value) -> Result<LoopConfig, String> {
    let object = config
        .as_object()
        .ok_or_else(|| err("loop/config.json must hold an object"))?;
    if let Some(layout) = object.get("layout")
        && *layout != serde_json::json!(LAYOUT)
    {
        return Err(err(format!(
            "loop/config.json layout must be {LAYOUT:?}, found {}",
            shown(layout)
        )));
    }
    let depth = match object.get("depth") {
        None => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|depth| usize::try_from(depth).ok())
                .filter(|depth| (1..=MAX_DEPTH).contains(depth))
                .ok_or_else(|| {
                    err(format!(
                        "loop/config.json depth must be 1 to {MAX_DEPTH}, found {}",
                        shown(value)
                    ))
                })?,
        ),
    };
    // The reference treats a missing field as additive injection.
    let ortho_eps = match object.get("injection") {
        None => None,
        Some(Value::String(name)) if name == "orthoinj" => {
            let value = object.get("ortho_eps").unwrap_or(&Value::Null);
            // Checked after the f32 narrowing, where a tiny value becomes 0
            // and a large one infinite.
            let eps = value.as_f64().map(|eps| eps as f32);
            match eps {
                Some(eps) if eps.is_finite() && eps > 0.0 => Some(eps),
                _ => {
                    return Err(err(format!(
                        "loop/config.json ortho_eps must be a positive number that float32 can \
                         hold, found {}",
                        shown(value)
                    )));
                }
            }
        }
        Some(other) => {
            return Err(err(format!(
                "loop/config.json injection must be \"orthoinj\" or absent, found {}",
                shown(other)
            )));
        }
    };
    Ok(LoopConfig { depth, ortho_eps })
}

/// Read `loop/config.json`; a missing file means every default, as in the
/// reference.
fn read_loop_config(model_dir: &Path) -> Result<LoopConfig, String> {
    let path = model_dir.join(LOOP_DIR).join(LOOP_CONFIG);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(LoopConfig::default());
        }
        Err(error) => return Err(err(format!("cannot read {}: {error}", path.display()))),
    };
    let value = serde_json::from_str(&text)
        .map_err(|error| err(format!("cannot parse {}: {error}", path.display())))?;
    parse_loop_config(&value)
}

/// The core passes to run: the caller's choice, else the checkpoint's, else
/// [`DEFAULT_DEPTH`].
fn resolve_depth(requested: Option<usize>, config: &LoopConfig) -> Result<usize, String> {
    match requested {
        Some(depth) if !(1..=MAX_DEPTH).contains(&depth) => Err(err(format!(
            "loop depth must be 1 to {MAX_DEPTH}, found {depth}"
        ))),
        Some(depth) => Ok(depth),
        None => Ok(config.depth.unwrap_or(DEFAULT_DEPTH)),
    }
}

/// The text section of a whole `config.json`.
fn text_section(config: &Value) -> &Value {
    config.get("text_config").unwrap_or(config)
}

/// The visits a checkpoint with this text config runs at `depth`.
fn visit_plan(text_config: &Value, depth: usize) -> Result<LayerVisitPlan, String> {
    let layers: usize = LAYOUT.iter().sum();
    let declared = text_config.get("num_hidden_layers").unwrap_or(&Value::Null);
    if declared.as_u64() != Some(layers as u64) {
        return Err(err(format!(
            "config.json num_hidden_layers must be {layers}, found {}",
            shown(declared)
        )));
    }
    crate::models::qwen3_5::validate_layer_types_declaration(text_config)
        .map_err(|error| err(error.to_string()))?;
    let config: Qwen35Config = serde_json::from_value(text_config.clone())
        .map_err(|error| err(format!("config.json: {error}")))?;
    let kinds: Vec<bool> = (0..layers)
        .map(|layer| config.is_linear_layer(layer))
        .collect();
    // The boundary reads the token position from an attention layer that runs
    // before the core.
    if kinds[..LAYOUT[0]].iter().all(|linear| *linear) {
        return Err(err(format!(
            "config.json declares no full_attention layer among the first {}",
            LAYOUT[0]
        )));
    }
    let core = LAYOUT[0]..LAYOUT[0] + LAYOUT[1];
    Ok(LayerVisitPlan::looped(&kinds, core, depth))
}

/// Load the looped model. `depth` overrides the checkpoint's own depth.
///
/// Used by: `loading::nonstandard` (`ModelType::AceMusicLM`) and the parity
/// tests.
pub(crate) fn load(
    model_dir: &Path,
    depth: Option<usize>,
) -> Result<(Qwen35Model, Qwen35Config), String> {
    let loop_config = read_loop_config(model_dir)?;
    let depth = resolve_depth(depth, &loop_config)?;
    let config = crate::execution::config_fields::read_config(model_dir)
        .ok_or_else(|| err("cannot read config.json"))?;
    // Everything that can be refused from the configs is, before any weight
    // is read.
    let visits = visit_plan(text_section(&config), depth)?;
    let (mut model, config) = Qwen35Model::load_physical_layers(model_dir)?;
    let boundary = load_boundary(
        &model_dir.join(LOOP_DIR),
        config.hidden_size,
        loop_config.ortho_eps,
        depth,
    )?;
    model.install_visits(LoopInstall {
        family: FAMILY,
        visits: &visits,
        boundary: Some(boundary),
        speculative_refusal: ACE_MUSIC_SPECULATIVE_REFUSAL,
    })?;
    tracing::info!(
        "[ACE-Music] loop depth {depth}: {} visits over {} layers",
        visits.plan.len(),
        visits.plan.len() - (depth - 1) * LAYOUT[1]
    );
    Ok((model, config))
}

/// A floating-point tensor of the loop files with the expected shape.
fn loop_tensor<'a>(
    weights: &'a WeightMap,
    name: &str,
    shape: &[i32],
) -> Result<&'a MlxArray, String> {
    let tensor = weights
        .get(name)
        .ok_or_else(|| err(format!("{LOOP_DIR}/{LOOP_WEIGHTS} has no tensor {name}")))?;
    let found = mlxcel_core::array_shape(tensor);
    if found != shape {
        return Err(err(format!(
            "{name} has shape {found:?}, expected {shape:?}"
        )));
    }
    let kind = mlxcel_core::array_dtype(tensor);
    if ![dtype::BFLOAT16, dtype::FLOAT16, dtype::FLOAT32].contains(&kind) {
        return Err(err(format!("{name} is not a floating-point tensor")));
    }
    Ok(tensor)
}

/// Build the boundary from `loop/weights.safetensors`: the step and decay
/// vectors are derived in float32 and, like the projection, held in bf16.
fn load_boundary(
    loop_dir: &Path,
    hidden: usize,
    ortho_eps: Option<f32>,
    depth: usize,
) -> Result<LoopBoundary, String> {
    let width = i32::try_from(hidden).map_err(|_| err(format!("hidden size {hidden}")))?;
    let path = loop_dir.join(LOOP_WEIGHTS);
    if !path.is_file() {
        return Err(err(format!("{} is missing", path.display())));
    }
    let weights = load_safetensors(&path).map_err(err)?;
    let projection = loop_tensor(&weights, "projection.weight", &[width, width])?;
    let dt_bias = loop_tensor(&weights, "dt_bias", &[width])?;
    let log_a = loop_tensor(&weights, "log_a", &[width])?;

    let step = mlxcel_core::softplus(&mlxcel_core::astype(dt_bias, dtype::FLOAT32));
    let rate = mlxcel_core::exp(&mlxcel_core::astype(log_a, dtype::FLOAT32));
    let decay = mlxcel_core::exp(&mlxcel_core::multiply(&mlxcel_core::negative(&step), &rate));
    let params = LoopBoundaryParams {
        projection: mlxcel_core::astype(projection, dtype::BFLOAT16),
        scale: mlxcel_core::astype(&step, dtype::BFLOAT16),
        decay: mlxcel_core::astype(&decay, dtype::BFLOAT16),
        initial: initial_state(loop_dir, width)?,
        ortho_eps,
        entry_visits: (0..depth)
            .map(|pass| LAYOUT[0] + pass * LAYOUT[1])
            .collect(),
    };
    for tensor in [
        &params.projection,
        &params.scale,
        &params.decay,
        &params.initial,
    ] {
        mlxcel_core::try_eval(tensor).map_err(|error| err(error.to_string()))?;
    }
    LoopBoundary::new(params, hidden).map_err(err)
}

/// The state the first core entry starts from, one row per token position:
/// the checkpoint's own table when it ships one, else the generated one.
fn initial_state(loop_dir: &Path, width: i32) -> Result<UniquePtr<MlxArray>, String> {
    let path = loop_dir.join(LOOP_INITIAL_STATE);
    if path.is_file() {
        let mut weights = load_safetensors(&path).map_err(err)?;
        let table = weights
            .remove("initial_state")
            .ok_or_else(|| err(format!("{} has no tensor initial_state", path.display())))?;
        let shape = mlxcel_core::array_shape(&table);
        let expected = [CONTEXT_POSITIONS as i32, width];
        if shape != expected {
            return Err(err(format!(
                "initial_state has shape {shape:?}, expected {expected:?}"
            )));
        }
        if mlxcel_core::array_dtype(&table) != dtype::BFLOAT16 {
            return Err(err("initial_state must be bfloat16"));
        }
        return Ok(table);
    }
    if width != PINNED_WIDTH as i32 {
        return Err(err(format!(
            "{LOOP_DIR}/{LOOP_INITIAL_STATE} is missing, and a generated initial state can only \
             be checked for hidden size {PINNED_WIDTH}, found {width}"
        )));
    }
    let table = generated_initial_state(width);
    check_pinned_rows(&table)?;
    Ok(table)
}

/// `normal(key 42) / sqrt(width)` in bf16. The division is not replaced by a
/// multiplication with the reciprocal, which rounds some entries differently.
fn generated_initial_state(width: i32) -> UniquePtr<MlxArray> {
    let key = mlxcel_core::random_key(INITIAL_STATE_SEED);
    let shape = [CONTEXT_POSITIONS as i32, width];
    // SAFETY: `key` is a live array for the whole call, which only reads it.
    let normal = unsafe { mlxcel_core::random_normal(&shape, dtype::BFLOAT16, &*key) };
    let root = mlxcel_core::full_f32(&[1], f64::from(width).sqrt() as f32, dtype::BFLOAT16);
    mlxcel_core::divide(&normal, &root)
}

/// `Err` when a generated table differs from [`PINNED_ROWS`], which means this
/// build's random generator is not the one the checkpoint was trained with.
fn check_pinned_rows(table: &MlxArray) -> Result<(), String> {
    for (row, expected) in PINNED_ROWS {
        let values = mlxcel_core::slice(table, &[row, 0], &[row + 1, i32::MAX]);
        let digest = Sha256::digest(mlxcel_core::array_to_raw_bytes(&values));
        let found: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        if found != expected {
            return Err(err(format!(
                "the generated initial state differs from the reference at position {row}; \
                 provide {LOOP_DIR}/{LOOP_INITIAL_STATE}"
            )));
        }
    }
    Ok(())
}

/// `config` as code that sizes per-layer state should see it: one decoder
/// layer per visit at the checkpoint's own depth. Any other model's config,
/// and a loop the loader would refuse, comes back unchanged.
///
/// Used by: `execution::config_fields::read_sizing_config`.
pub(crate) fn sizing_config(model_dir: &Path, mut config: Value) -> Value {
    if !is_ace_music_lm(model_dir, &config) {
        return config;
    }
    let view = read_loop_config(model_dir)
        .and_then(|loop_config| resolve_depth(None, &loop_config))
        .and_then(|depth| visit_plan(text_section(&config), depth))
        .ok()
        .and_then(|visits| visits.kv_config_view(text_section(&config)));
    match (view, config.get_mut("text_config")) {
        (Some(view), Some(text)) => *text = view,
        (Some(view), None) => return view,
        (None, _) => {}
    }
    config
}

/// Bytes the loop keeps resident beside the weight shards: its tensors and the
/// initial-state table. 0 for any other model.
///
/// Used by: `execution::memory_estimate`.
pub(crate) fn resident_bytes(model_dir: &Path) -> u64 {
    if !has_loop(model_dir) {
        return 0;
    }
    let file_bytes = |name: &str| -> Option<u64> {
        let path: PathBuf = model_dir.join(LOOP_DIR).join(name);
        std::fs::metadata(path).ok().map(|meta| meta.len())
    };
    let table = file_bytes(LOOP_INITIAL_STATE)
        .unwrap_or((CONTEXT_POSITIONS * PINNED_WIDTH * size_of::<u16>()) as u64);
    file_bytes(LOOP_WEIGHTS).unwrap_or(0).saturating_add(table)
}

/// Why a server or CLI configuration cannot run on this model, or `None`.
///
/// Used by: `looped_runtime`.
pub(crate) fn unsupported_runtime_reason(
    speculative: bool,
    tensor_parallel: bool,
    pipeline_parallel: bool,
) -> Option<&'static str> {
    if speculative {
        return Some(ACE_MUSIC_SPECULATIVE_REFUSAL);
    }
    if tensor_parallel {
        return Some(
            "The ACE-Music language model does not support tensor-parallel inference: the \
             tensor-parallel Qwen 3.5 runtime runs the physical layers once each, without the \
             loop; use --tp-size 1",
        );
    }
    if pipeline_parallel {
        return Some(
            "The ACE-Music language model does not support pipeline-parallel inference: a stage \
             runs a contiguous range of physical layers, which cannot express the loop; remove \
             the --pp-* flags",
        );
    }
    None
}

#[cfg(test)]
#[path = "ace_music_loop_test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "ace_music_loop_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "ace_music_loop_parity_tests.rs"]
mod parity_tests;
