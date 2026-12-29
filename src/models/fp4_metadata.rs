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

//! FP4 checkpoint metadata normalization.
//!
//! Vendor configs describe FP4 at the root, group and per-module levels while
//! MLX exports use a root quantization triple with per-module overrides. This
//! module turns both into the projection facts consumed by
//! [`mlxcel_core::fp4_policy`] without consulting an environment variable or a
//! device. It also matches both the checkpoint namespace and the normalized
//! namespaces used by text and VLM loaders.

use fancy_regex::Regex;
use mlxcel_core::fp4_policy::{
    Fp4ActivationScheme, Fp4Exclusion, Fp4Format, Fp4Operation, Fp4Projection,
};
use serde_json::Value;

#[derive(Debug)]
struct PrefixPattern {
    raw: String,
    regex: Option<Regex>,
    descendants: bool,
}

impl PrefixPattern {
    fn new(raw: &str, descendants: bool) -> Result<Self, String> {
        let regex = raw
            .strip_prefix("re:")
            .map(Regex::new)
            .transpose()
            .map_err(|error| format!("invalid FP4 metadata pattern {raw:?}: {error}"))?;
        Ok(Self {
            raw: raw.to_string(),
            regex,
            descendants,
        })
    }

    fn matches(&self, aliases: &[String]) -> bool {
        if let Some(regex) = &self.regex {
            return aliases
                .iter()
                .any(|alias| regex.is_match(alias).unwrap_or(false));
        }
        if self.raw == "Linear" {
            return true;
        }
        if let Some(stem) = self.raw.strip_suffix('*') {
            return aliases.iter().any(|alias| alias.starts_with(stem));
        }
        aliases.iter().any(|alias| {
            alias == &self.raw
                || (self.descendants
                    && alias
                        .strip_prefix(&self.raw)
                        .is_some_and(|rest| rest.starts_with('.')))
        })
    }

    fn specificity(&self) -> usize {
        self.raw.len()
    }
}

#[derive(Debug)]
struct Rule {
    targets: Vec<PrefixPattern>,
    weight_format: Option<Fp4Format>,
    activation: Option<Fp4ActivationScheme>,
    compatible: bool,
}

impl Rule {
    fn matches(&self, aliases: &[String]) -> bool {
        self.targets.is_empty() || self.targets.iter().any(|target| target.matches(aliases))
    }

    fn specificity(&self) -> usize {
        self.targets
            .iter()
            .map(PrefixPattern::specificity)
            .max()
            .unwrap_or(0)
    }
}

/// Normalized FP4 declarations from one `config.json`.
#[derive(Debug, Default)]
pub(crate) struct Fp4CheckpointMetadata {
    groups: Vec<Rule>,
    modules: Vec<Rule>,
    exclusions: Vec<PrefixPattern>,
}

impl Fp4CheckpointMetadata {
    /// Parse top-level and `text_config` declarations. Identical copies are
    /// harmless; conflicts are resolved per projection rather than globally.
    pub(crate) fn from_config(config: Option<&Value>) -> Result<Self, String> {
        let Some(config) = config else {
            return Ok(Self::default());
        };
        let mut metadata = Self::default();
        for root in std::iter::once(config).chain(config.get("text_config")) {
            for key in ["quantization", "quantization_config"] {
                let Some(declaration) = root.get(key).and_then(Value::as_object) else {
                    continue;
                };
                let declaration = Value::Object(declaration.clone());
                metadata.parse_declaration(&declaration)?;
            }
        }
        Ok(metadata)
    }

    /// Facts for one projection. A conflict in required weight format is a
    /// load error. Conflicting activation declarations and activation/weight
    /// format mismatches remain explicit through `compatible = false`, so no
    /// execution-mode override can promote the projection from W4A16.
    pub(crate) fn projection(
        &self,
        prefix: &str,
        operation: Fp4Operation,
    ) -> Result<Fp4Projection, String> {
        let aliases = projection_aliases(prefix);
        let group_rules: Vec<&Rule> = self
            .groups
            .iter()
            .filter(|rule| rule.matches(&aliases))
            .collect();
        let max_specificity = self
            .modules
            .iter()
            .filter(|rule| rule.matches(&aliases))
            .map(Rule::specificity)
            .max();
        let module_rules: Vec<&Rule> = max_specificity
            .map(|specificity| {
                self.modules
                    .iter()
                    .filter(|rule| rule.specificity() == specificity && rule.matches(&aliases))
                    .collect()
            })
            .unwrap_or_default();

        let weight_rules = if module_rules.is_empty() {
            &group_rules
        } else {
            &module_rules
        };
        let weight_format = merge_weight_formats(prefix, weight_rules.iter().copied())?;
        let (module_activation, merged_module_compatible) =
            merge_activations(module_rules.iter().filter_map(|r| r.activation));
        let module_compatible =
            merged_module_compatible && module_rules.iter().all(|rule| rule.compatible);
        let (group_activation, merged_group_compatible) =
            merge_activations(group_rules.iter().filter_map(|r| r.activation));
        let group_compatible =
            merged_group_compatible && group_rules.iter().all(|rule| rule.compatible);
        let (activation, declarations_compatible) = if let Some(activation) = module_activation {
            (activation, module_compatible)
        } else if let Some(activation) = group_activation {
            (activation, group_compatible)
        } else {
            (Fp4ActivationScheme::WeightOnly, true)
        };
        let format_compatible = match activation {
            Fp4ActivationScheme::WeightOnly => true,
            Fp4ActivationScheme::Static(format) | Fp4ActivationScheme::Dynamic(format) => {
                weight_format == Some(format)
            }
            _ => false,
        };
        let exclusion = if self
            .exclusions
            .iter()
            .any(|pattern| pattern.matches(&aliases))
        {
            Fp4Exclusion::Excluded
        } else {
            Fp4Exclusion::Included
        };
        Ok(Fp4Projection {
            weight_format,
            activation,
            operation,
            exclusion,
            compatible: declarations_compatible && format_compatible,
        })
    }

    /// A packed expert bank must honor every original exclusion. Stacking
    /// removes the expert number and GPT-OSS splits a gate/up projection.
    pub(crate) fn excludes_bank(&self, prefix: &str, experts: i32) -> bool {
        if self.exclusions.is_empty() {
            return false;
        }
        let matches = |name: &str| {
            let aliases = projection_aliases(name);
            self.exclusions
                .iter()
                .any(|pattern| pattern.matches(&aliases))
        };
        let bank = prefix
            .replace(".switch_glu.", ".experts.")
            .replace(".switch_mlp.", ".experts.");
        let Some((root, leaf)) = bank.rsplit_once(".experts.") else {
            return matches(prefix);
        };
        let excluded = |leaf: &str| {
            matches(&format!("{root}.experts.{leaf}"))
                || (0..experts).any(|i| matches(&format!("{root}.experts.{i}.{leaf}")))
        };
        matches(prefix)
            || excluded(leaf)
            || (matches!(leaf, "gate_proj" | "up_proj") && excluded("gate_up_proj"))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.groups.is_empty() && self.modules.is_empty() && self.exclusions.is_empty()
    }

    fn parse_declaration(&mut self, declaration: &Value) -> Result<(), String> {
        for key in ["ignore", "exclude_modules"] {
            if let Some(patterns) = declaration.get(key).and_then(Value::as_array) {
                for pattern in patterns.iter().filter_map(Value::as_str) {
                    self.exclusions.push(PrefixPattern::new(pattern, false)?);
                }
            }
        }
        let vendor = declaration.get("config_groups").is_some()
            || declaration.get("quantized_layers").is_some()
            || text(declaration, "quant_method").is_some()
            || text(declaration, "format").is_some();
        if vendor {
            self.parse_vendor(declaration)?;
        } else {
            self.parse_mlx(declaration)?;
        }
        Ok(())
    }

    fn parse_vendor(&mut self, declaration: &Value) -> Result<(), String> {
        let root_hint = format_hint(declaration);
        let compressed_tensors = text(declaration, "quant_method")
            .is_some_and(|method| method.eq_ignore_ascii_case("compressed-tensors"));
        let root_weight_only = text(declaration, "quant_algo")
            .is_some_and(|algorithm| algorithm.trim().to_ascii_uppercase().starts_with("W4A16"));
        if let Some(groups) = declaration.get("config_groups").and_then(Value::as_object) {
            for (name, group) in groups {
                // compressed-tensors uses the same `config_groups` shape for
                // integer, FP8 and FP4 exports. Do not infer FP4 from a group
                // size when its container format names another encoding.
                // Once the container names FP4, malformed required weight
                // fields still return the contextual error below.
                let group_hint = format_hint(group);
                let hint = group_hint.or(root_hint);
                if compressed_tensors && hint.is_none() {
                    continue;
                }
                let weight = vendor_weight_format(group.get("weights").unwrap_or(group), hint)
                    .map_err(|error| format!("FP4 config group {name}: {error}"))?;
                let Some(weight_format) = weight else {
                    continue;
                };
                let (declared_activation, compatible) = if root_weight_only
                    || text(group, "quant_algo").is_some_and(|algorithm| {
                        algorithm.trim().to_ascii_uppercase().starts_with("W4A16")
                    }) {
                    (Fp4ActivationScheme::WeightOnly, true)
                } else {
                    activation_scheme(group.get("input_activations"), weight_format)
                };
                // Keep a mismatching activation format intact. `projection`
                // records it as incompatible instead of collapsing it to the
                // explicitly overridable weight-only state.
                let activation = Some(declared_activation);
                let targets = parse_patterns(group.get("targets"), true)?;
                self.groups.push(Rule {
                    targets,
                    weight_format: Some(weight_format),
                    activation,
                    compatible,
                });
            }
        } else if let Some(weight_format) = root_hint {
            self.groups.push(Rule {
                targets: Vec::new(),
                weight_format: Some(weight_format),
                activation: Some(Fp4ActivationScheme::WeightOnly),
                compatible: true,
            });
        }

        if let Some(layers) = declaration
            .get("quantized_layers")
            .and_then(Value::as_object)
        {
            for (path, entry) in layers {
                let algorithm = text(entry, "quant_algo").unwrap_or_default();
                let upper = algorithm.to_ascii_uppercase();
                let weight_format = algorithm_format(&upper);
                let activation = if upper.starts_with("W4A16") || weight_format.is_none() {
                    Some(Fp4ActivationScheme::WeightOnly)
                } else {
                    None
                };
                self.modules.push(Rule {
                    targets: vec![PrefixPattern::new(path, true)?],
                    weight_format,
                    activation,
                    compatible: true,
                });
            }
        }
        Ok(())
    }

    fn parse_mlx(&mut self, declaration: &Value) -> Result<(), String> {
        let root_format = mlx_format(declaration);
        if let Some(weight_format) = root_format {
            self.groups.push(Rule {
                targets: Vec::new(),
                weight_format: Some(weight_format),
                activation: Some(Fp4ActivationScheme::WeightOnly),
                compatible: true,
            });
        }
        let Some(entries) = declaration.as_object() else {
            return Ok(());
        };
        for (path, entry) in entries {
            if matches!(
                path.as_str(),
                "group_size" | "bits" | "mode" | "global_scale"
            ) || !entry.is_object()
            {
                continue;
            }
            // In MLX maps a mode-less exact override is affine; it does not
            // inherit an mxfp4 root (the canonical GPT-OSS routers rely on it).
            self.modules.push(Rule {
                targets: vec![PrefixPattern::new(path, true)?],
                weight_format: mlx_format(entry),
                activation: Some(Fp4ActivationScheme::WeightOnly),
                compatible: true,
            });
        }
        Ok(())
    }
}

fn parse_patterns(value: Option<&Value>, descendants: bool) -> Result<Vec<PrefixPattern>, String> {
    let Some(values) = value.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    values
        .iter()
        .filter_map(Value::as_str)
        .map(|pattern| PrefixPattern::new(pattern, descendants))
        .collect()
}

fn merge_weight_formats<'a>(
    prefix: &str,
    rules: impl Iterator<Item = &'a Rule>,
) -> Result<Option<Fp4Format>, String> {
    let mut resolved = None;
    for format in rules.map(|rule| rule.weight_format) {
        match (resolved, format) {
            (None, format) => resolved = Some(format),
            (Some(current), format) if current == format => {}
            (Some(current), format) => {
                return Err(format!(
                    "conflicting FP4 weight metadata for {prefix}: {current:?} and {format:?}"
                ));
            }
        }
    }
    Ok(resolved.flatten())
}

fn merge_activations(
    values: impl Iterator<Item = Fp4ActivationScheme>,
) -> (Option<Fp4ActivationScheme>, bool) {
    let values: Vec<_> = values.collect();
    let has_weight_only = values.contains(&Fp4ActivationScheme::WeightOnly);
    let mut resolved = None;
    let mut compatible = true;
    // A generated MLX `quantization` block describes the stored weights and
    // commonly sits beside the producer's richer `quantization_config`.
    // Its lack of activation metadata must not erase an explicit static or
    // dynamic vendor declaration. An exact per-module W4A16 rule is handled
    // separately as the most-specific module rule.
    for value in values
        .into_iter()
        .filter(|value| *value != Fp4ActivationScheme::WeightOnly)
    {
        resolved = Some(match resolved {
            None => value,
            Some(current) if current == value => current,
            Some(current) => {
                compatible = false;
                current
            }
        });
    }
    (
        resolved.or(has_weight_only.then_some(Fp4ActivationScheme::WeightOnly)),
        compatible,
    )
}

fn activation_scheme(
    value: Option<&Value>,
    weight_format: Fp4Format,
) -> (Fp4ActivationScheme, bool) {
    let Some(value) = value else {
        return (Fp4ActivationScheme::WeightOnly, true);
    };
    // Activation entries commonly omit `format` and inherit their group's
    // weight encoding. Supplying that hint also makes an explicitly dynamic
    // or static non-FP4 activation fail closed instead of looking like an
    // overridable weight-only declaration.
    let (format, compatible) =
        match vendor_weight_format(value, format_hint(value).or(Some(weight_format))) {
            Ok(Some(format)) => (format, true),
            Ok(None) => return (Fp4ActivationScheme::WeightOnly, true),
            Err(_) => {
                // Recover the declaration without its conflicting outer hint so
                // the normalized projection retains the actual mismatch instead
                // of becoming an explicitly overridable weight-only plane.
                let Some(format) = vendor_weight_format(value, None).ok().flatten() else {
                    return (Fp4ActivationScheme::WeightOnly, false);
                };
                (format, false)
            }
        };
    let activation = match value.get("dynamic") {
        Some(Value::Bool(false)) => Fp4ActivationScheme::Static(format),
        Some(Value::Bool(true) | Value::String(_)) => Fp4ActivationScheme::Dynamic(format),
        _ => Fp4ActivationScheme::WeightOnly,
    };
    (activation, compatible)
}

fn vendor_weight_format(
    spec: &Value,
    hint: Option<Fp4Format>,
) -> Result<Option<Fp4Format>, String> {
    let bits = spec
        .get("num_bits")
        .or_else(|| spec.get("bits"))
        .and_then(Value::as_i64);
    let group = spec.get("group_size").and_then(Value::as_i64);
    let float = text(spec, "type").is_none_or(|kind| kind.eq_ignore_ascii_case("float"));
    if !float || bits.is_some_and(|bits| bits != 4) {
        return if hint.is_some() {
            Err(format!(
                "declares FP4 but has type {:?}, bits {bits:?}",
                text(spec, "type")
            ))
        } else {
            Ok(None)
        };
    }
    let by_group = match group {
        Some(16) => Some(Fp4Format::NvFp4),
        Some(32) => Some(Fp4Format::MxFp4),
        Some(other) if hint.is_some() => {
            return Err(format!("declares FP4 with incompatible group_size {other}"));
        }
        _ => None,
    };
    if let (Some(hint), Some(by_group)) = (hint, by_group)
        && hint != by_group
    {
        return Err(format!(
            "format {hint:?} conflicts with group_size {group:?} ({by_group:?})"
        ));
    }
    Ok(hint.or(by_group))
}

fn format_hint(value: &Value) -> Option<Fp4Format> {
    text(value, "format")
        .or_else(|| text(value, "quant_algo"))
        .and_then(|name| algorithm_format(&name.to_ascii_uppercase()))
}

fn algorithm_format(name: &str) -> Option<Fp4Format> {
    if name.contains("NVFP4") {
        Some(Fp4Format::NvFp4)
    } else if name.contains("MXFP4") {
        Some(Fp4Format::MxFp4)
    } else {
        None
    }
}

fn mlx_format(value: &Value) -> Option<Fp4Format> {
    text(value, "mode").and_then(|mode| match mode.trim().to_ascii_lowercase().as_str() {
        "nvfp4" => Some(Fp4Format::NvFp4),
        "mxfp4" => Some(Fp4Format::MxFp4),
        _ => None,
    })
}

fn text<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str).map(str::trim)
}

fn projection_aliases(prefix: &str) -> Vec<String> {
    let mut aliases = vec![prefix.to_string()];
    let mut add = |alias: String| {
        if !aliases.contains(&alias) {
            aliases.push(alias);
        }
    };
    if let Some(rest) = prefix.strip_prefix("model.language_model.") {
        add(format!("language_model.model.{rest}"));
        add(format!("model.{rest}"));
    } else if let Some(rest) = prefix.strip_prefix("language_model.model.") {
        add(format!("model.language_model.{rest}"));
        add(format!("model.{rest}"));
    } else if let Some(rest) = prefix.strip_prefix("model.") {
        add(format!("language_model.model.{rest}"));
        add(format!("model.language_model.{rest}"));
    }
    aliases
}

#[cfg(test)]
#[path = "fp4_metadata_tests.rs"]
mod tests;
