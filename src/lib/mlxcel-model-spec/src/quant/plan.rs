// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! The quantization descriptor of a checkpoint: what `config.json` declares and
//! how one packed tensor resolves against it (issue #4193).
//!
//! [`QuantPlan`] holds the mlx-lm `quantization` block (its top-level
//! `{bits, group_size, mode}` plus the per-module overrides mlx-lm writes for
//! every module that differs) and the Hugging Face `quantization_config.quant_method`
//! of a checkpoint that is not an MLX conversion. [`QuantPlan::for_tensor`]
//! resolves one tensor to a [`QuantSpec`] from its safetensors header alone,
//! with the MLX loader's rules: an absent `mode` is affine, the mode string is
//! checked by [`validate_quantization_mode`], a `uint8` bias-free scale plane is
//! block-float with the layout [`block_float_layout`] reads off its shapes, and
//! an affine plane's bits are solved from its shapes by
//! [`infer_quantization_bits`].

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::layout::{LOADABLE_AFFINE_BITS, block_float_layout, infer_quantization_bits};
use super::{QuantMode, validate_quantization_mode};

/// How one quantized tensor is packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantSpec {
    pub mode: QuantMode,
    pub bits: usize,
    pub group_size: usize,
    /// An NVFP4 plane carries a per-tensor (per-expert, for a stacked bank)
    /// `.global_scale` that MLX folds into the block scales as
    /// `global_scale / (448 * 6)`. mlx-lm marks it with `"global_scale": true`
    /// on the module's override.
    pub global_scale: bool,
}

impl QuantSpec {
    /// An affine spec, the only kind an mlx-lm block with no `mode` declares.
    #[must_use]
    pub const fn affine(bits: usize, group_size: usize) -> Self {
        Self {
            mode: QuantMode::Affine,
            bits,
            group_size,
            global_scale: false,
        }
    }

    /// The `(group_size, bits)` MLX's `to_quantized` uses for `mode` when the
    /// override leaves them out.
    #[must_use]
    pub const fn mode_defaults(mode: QuantMode) -> (usize, usize) {
        match mode {
            QuantMode::Affine => (64, 4),
            QuantMode::Mxfp4 => (32, 4),
            QuantMode::Mxfp8 => (32, 8),
            QuantMode::Nvfp4 => (16, 4),
        }
    }
}

impl std::fmt::Display for QuantSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {}-bit group {}{}",
            self.mode,
            self.bits,
            self.group_size,
            if self.global_scale {
                " with global_scale"
            } else {
                ""
            }
        )
    }
}

/// One per-module entry of an mlx-lm `quantization` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleQuant {
    /// The module is quantized with this spec (an object entry, or `true`,
    /// which means the top-level spec).
    Quantized(QuantSpec),
    /// `false`: the module was left in floating point.
    Unquantized,
}

/// The quantization a checkpoint's `config.json` declares.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantPlan {
    top: Option<QuantSpec>,
    overrides: BTreeMap<String, ModuleQuant>,
    quant_method: Option<String>,
    header_block_float_experts: bool,
}

fn integer(block: &Map<String, Value>, key: &str, what: &str) -> Result<Option<usize>, String> {
    match block.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| format!("{what} `{key}` must be a non-negative integer, got {value}")),
    }
}

fn mode_of(block: &Map<String, Value>, what: &str) -> Result<QuantMode, String> {
    match block.get("mode") {
        // Absent means affine (`QuantizationArgs::get_mode`).
        None | Some(Value::Null) => Ok(QuantMode::Affine),
        Some(Value::String(mode)) => {
            validate_quantization_mode(mode).map_err(|e| format!("{what}: {e}"))?;
            QuantMode::from_mlx_name(mode)
                .ok_or_else(|| format!("{what}: quantization mode {mode:?} is not an MLX mode"))
        }
        Some(other) => Err(format!("{what} `mode` must be a string, got {other}")),
    }
}

fn global_scale_of(block: &Map<String, Value>, what: &str) -> Result<bool, String> {
    match block.get("global_scale") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(format!(
            "{what} `global_scale` must be a boolean, got {other}"
        )),
    }
}

/// The override entry `{bits, group_size, mode, global_scale}`: `mode` defaults
/// to affine (mlx-lm passes the dict to `to_quantized`, whose `mode` default is
/// affine) and missing widths to that mode's defaults.
fn module_spec(block: &Map<String, Value>, what: &str) -> Result<QuantSpec, String> {
    let mode = mode_of(block, what)?;
    let (default_group, default_bits) = QuantSpec::mode_defaults(mode);
    Ok(QuantSpec {
        mode,
        bits: integer(block, "bits", what)?.unwrap_or(default_bits),
        group_size: integer(block, "group_size", what)?.unwrap_or(default_group),
        global_scale: global_scale_of(block, what)?,
    })
}

/// An object member of `obj` that is present and not null.
fn member<'a>(obj: &'a Value, key: &str) -> Option<&'a Value> {
    obj.get(key).filter(|v| !v.is_null())
}

impl QuantPlan {
    /// A plan with one spec for every tensor and no overrides.
    #[must_use]
    pub fn uniform(spec: QuantSpec) -> Self {
        Self {
            top: Some(spec),
            ..Self::default()
        }
    }

    /// Parse an mlx-lm `quantization` block: integer `bits` and `group_size`,
    /// an optional `mode`, and per-module overrides keyed by module path (an
    /// object, or `false` for a module left unquantized).
    pub fn from_mlx_block(block: &Value) -> Result<Self, String> {
        let block = block
            .as_object()
            .ok_or_else(|| "config.json quantization must be an object".to_string())?;
        let what = "quantization";
        let required = |key: &str| {
            integer(block, key, what)?
                .ok_or_else(|| format!("config.json quantization missing integer `{key}`"))
        };
        let top = QuantSpec {
            mode: mode_of(block, what)?,
            bits: required("bits")?,
            group_size: required("group_size")?,
            global_scale: global_scale_of(block, what)?,
        };
        let mut overrides = BTreeMap::new();
        for (key, value) in block {
            let entry = match value {
                Value::Object(module) => {
                    ModuleQuant::Quantized(module_spec(module, &format!("quantization.{key}"))?)
                }
                Value::Bool(false) => ModuleQuant::Unquantized,
                // `true` is the top-level spec; scalars are the block's own keys.
                _ => continue,
            };
            overrides.insert(key.clone(), entry);
        }
        Ok(Self {
            top: Some(top),
            overrides,
            ..Self::default()
        })
    }

    /// The quantization `config` declares, or `None` for a floating-point
    /// checkpoint.
    ///
    /// The mlx-lm block is `quantization`, read from `text_config` first and
    /// then the root, as the MLX loaders do for a multimodal wrapper; mlx-lm
    /// also copies it to `quantization_config`, which stands in when
    /// `quantization` is absent. A `quantization_config` that carries a
    /// `quant_method` (ModelOpt, fp8, GPTQ, ...) is a Hugging Face scheme, not
    /// an MLX layout: the plan records the method and has no top-level spec,
    /// so [`QuantPlan::for_tensor`] refuses every packed tensor by name.
    pub fn from_config(config: &Value) -> Result<Option<Self>, String> {
        let text = member(config, "text_config").filter(|t| t.is_object());
        let scopes: Vec<&Value> = text.into_iter().chain(std::iter::once(config)).collect();
        let quant_method = scopes.iter().find_map(|scope| {
            member(scope, "quantization_config")
                .and_then(|qc| member(qc, "quant_method"))
                .map(|m| m.as_str().map_or_else(|| m.to_string(), str::to_string))
        });
        if let Some(block) = scopes
            .iter()
            .find_map(|scope| member(scope, "quantization"))
        {
            let mut plan = Self::from_mlx_block(block)?;
            plan.quant_method = quant_method;
            return Ok(Some(plan));
        }
        if let Some(method) = quant_method {
            return Ok(Some(Self {
                quant_method: Some(method),
                ..Self::default()
            }));
        }
        match scopes
            .iter()
            .find_map(|scope| member(scope, "quantization_config"))
        {
            Some(block) => Self::from_mlx_block(block).map(Some),
            None => Ok(None),
        }
    }

    /// Opt in at the family reader, never from a checkpoint flag. Some exports
    /// describe only the dense layers in config.json: stacked NVFP4 weights
    /// require one global scale per expert despite the missing declaration.
    /// As with a declared scale, the loader must check the sidecar itself.
    pub fn use_header_block_float_experts(&mut self) {
        self.header_block_float_experts = true;
    }

    /// Whether the reader chose the stacked block-float header convention.
    #[must_use]
    pub fn header_block_float_experts(&self) -> bool {
        self.header_block_float_experts
    }

    /// The top-level spec of an MLX checkpoint; `None` for a Hugging Face
    /// scheme ([`QuantPlan::external_method`]).
    #[must_use]
    pub fn top(&self) -> Option<QuantSpec> {
        self.top
    }

    /// `quantization_config.quant_method`, when the config carries one.
    #[must_use]
    pub fn quant_method(&self) -> Option<&str> {
        self.quant_method.as_deref()
    }

    /// The Hugging Face quantization method of a checkpoint that has no mlx-lm
    /// `quantization` block (for example `modelopt` or `fp8`): its tensors are
    /// not in any MLX layout.
    #[must_use]
    pub fn external_method(&self) -> Option<&str> {
        if self.top.is_none() {
            self.quant_method()
        } else {
            None
        }
    }

    /// The per-module overrides, keyed by module path.
    pub fn overrides(&self) -> impl Iterator<Item = (&str, ModuleQuant)> {
        self.overrides.iter().map(|(k, v)| (k.as_str(), *v))
    }

    /// Every mode the plan declares, top-level and overrides.
    #[must_use]
    pub fn declared_modes(&self) -> Vec<QuantMode> {
        let mut modes: Vec<QuantMode> = self
            .top
            .iter()
            .map(|spec| spec.mode)
            .chain(self.overrides.values().filter_map(|entry| match entry {
                ModuleQuant::Quantized(spec) => Some(spec.mode),
                ModuleQuant::Unquantized => None,
            }))
            .collect();
        modes.sort_by_key(|mode| mode.as_str());
        modes.dedup();
        modes
    }

    /// The override for the module `prefix` (a tensor name without `.weight`),
    /// matching a `language_model.`-wrapped name against an unwrapped key and
    /// the reverse.
    #[must_use]
    pub fn module(&self, prefix: &str) -> Option<ModuleQuant> {
        if let Some(entry) = self.overrides.get(prefix) {
            return Some(*entry);
        }
        let alternate = match prefix.strip_prefix("language_model.") {
            Some(inner) => inner.to_string(),
            None => format!("language_model.{prefix}"),
        };
        self.overrides.get(&alternate).copied()
    }

    /// What `config.json` declares for the module `prefix`: its override, or
    /// the top-level spec. `Ok(None)` for a module marked `false`.
    pub fn declared_for(&self, prefix: &str) -> Result<Option<QuantSpec>, String> {
        match self.module(prefix) {
            Some(ModuleQuant::Quantized(spec)) => Ok(Some(spec)),
            Some(ModuleQuant::Unquantized) => Ok(None),
            None => match (self.top, self.quant_method.as_deref()) {
                (Some(top), _) => Ok(Some(top)),
                (None, Some(method)) => Err(format!(
                    "{prefix} is quantized with quantization_config.quant_method {method:?}, \
                     which is not an MLX layout"
                )),
                (None, None) => Err(format!(
                    "{prefix} is quantized but config.json declares no quantization"
                )),
            },
        }
    }

    /// Resolve the packed tensor `name` (`<module>.weight`) from its
    /// safetensors header: the packed weight's shape, its `.scales` shape and
    /// dtype (a safetensors dtype name such as `"U8"`, `"F16"` or `"BF16"`),
    /// and whether a `.biases` plane is present.
    ///
    /// A `uint8` bias-free scale plane is block-float and takes the layout its
    /// shapes describe, as the MLX loaders pick the mode from the plane rather
    /// than the declared default. A floating scale plane is affine, needs
    /// `.biases`, and takes the declared `group_size` with bits solved from the
    /// shapes, which is how an mlx-lm mixed-bit export loads. Anything else is
    /// an error that names the tensor.
    pub fn for_tensor(
        &self,
        name: &str,
        weight_shape: &[usize],
        scales_shape: &[usize],
        scales_dtype: &str,
        has_biases: bool,
    ) -> Result<QuantSpec, String> {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let declared = self.declared_for(prefix)?.ok_or_else(|| {
            format!(
                "{prefix} is packed, but config.json quantization marks it unquantized (`false`)"
            )
        })?;
        let to_i32 = |shape: &[usize]| -> Result<Vec<i32>, String> {
            shape
                .iter()
                .map(|&d| i32::try_from(d))
                .collect::<Result<_, _>>()
                .map_err(|_| format!("{prefix}: shape {shape:?} exceeds i32"))
        };
        let (ws, ss) = (to_i32(weight_shape)?, to_i32(scales_shape)?);
        let leading_match = ws.len() == ss.len()
            && !ws.is_empty()
            && ws[..ws.len() - 1] == ss[..ss.len() - 1]
            && ws.iter().chain(&ss).all(|&d| d > 0);
        if !leading_match {
            return Err(format!(
                "{prefix}: packed weight {weight_shape:?} and scales {scales_shape:?} do not \
                 describe one quantized plane"
            ));
        }
        let spec = if scales_dtype == "U8" {
            if has_biases {
                return Err(format!(
                    "{prefix}: uint8 block-float scales with a .biases plane; block-float \
                     modes carry no biases"
                ));
            }
            let (mode, group_size, bits) = block_float_layout(true, &ws, &ss).ok_or_else(|| {
                format!(
                    "{prefix}: uint8 scales {scales_shape:?} for packed weight {weight_shape:?} \
                     match no block-float layout (nvfp4 group 16, mxfp4 / mxfp8 group 32)"
                )
            })?;
            let mode = QuantMode::from_mlx_name(mode).unwrap_or(QuantMode::Affine);
            if declared.global_scale && mode != QuantMode::Nvfp4 {
                return Err(format!(
                    "{prefix}: global_scale is declared, but the plane is {mode}; only nvfp4 \
                     has a global scale"
                ));
            }
            QuantSpec {
                mode,
                bits: bits as usize,
                group_size: group_size as usize,
                global_scale: declared.global_scale
                    || (self.header_block_float_experts
                        && ws.len() == 3
                        && mode == QuantMode::Nvfp4),
            }
        } else {
            if !matches!(scales_dtype, "F16" | "BF16" | "F32") {
                return Err(format!(
                    "{prefix}: scales dtype {scales_dtype}, expected uint8 block-float or \
                     F16 / BF16 / F32 affine scales"
                ));
            }
            if !has_biases {
                return Err(format!(
                    "{prefix}: {scales_dtype} affine scales without a .biases plane"
                ));
            }
            if declared.global_scale {
                return Err(format!(
                    "{prefix}: global_scale is declared on an affine plane"
                ));
            }
            let group_size = i32::try_from(declared.group_size)
                .ok()
                .filter(|&g| g > 0)
                .ok_or_else(|| format!("{prefix}: invalid group_size {}", declared.group_size))?;
            let caller_bits = i32::try_from(declared.bits).unwrap_or(i32::MAX);
            let bits = infer_quantization_bits(&ws, &ss, group_size, caller_bits)
                .map_err(|e| format!("{prefix}: {e}"))?;
            if !LOADABLE_AFFINE_BITS.contains(&bits) {
                return Err(format!("{prefix}: affine bits {bits} are not loadable"));
            }
            QuantSpec::affine(bits as usize, declared.group_size)
        };
        // The MLX packing invariant: words * 32 == bits * groups * group_size.
        let words = *weight_shape.last().unwrap_or(&0);
        let groups = *scales_shape.last().unwrap_or(&0);
        let holds = words
            .checked_mul(32)
            .zip(
                groups
                    .checked_mul(spec.group_size)
                    .and_then(|v| v.checked_mul(spec.bits)),
            )
            .is_some_and(|(lhs, rhs)| lhs == rhs);
        if !holds {
            return Err(format!(
                "{prefix}: packed weight {weight_shape:?} and scales {scales_shape:?} are \
                 inconsistent with {spec}"
            ));
        }
        Ok(spec)
    }
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
