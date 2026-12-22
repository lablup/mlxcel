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

//! The root a checkpoint nests one family's tensors under (issue #4191).
//!
//! Expected-name lists are written in one fixed form (the Hugging Face form
//! for a `WeightScheme`, the canonical MLX form for Gemma 3n audio). A
//! checkpoint that nests the same tensors under another root is resolved once
//! with the shared rule in `mlxcel_model_spec::tensor_names`, the one the MLX
//! sanitize applies key by key; each expected name is then rewritten to that
//! root, so a missing tensor still fails naming its exact checkpoint name.

use mlxcel_model_spec::tensor_names::{NameLayout, TensorFamily, resolve_root, translate};

#[cfg(any(feature = "iree", test))]
use crate::emitter::WeightScheme;

/// The resolved root of one checkpoint: rewrites expected names to the
/// checkpoint's own (`model.language_model.*` to `language_model.model.*` for
/// the mlx-vlm conversion of `WeightScheme::Qwen35`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CheckpointRoot {
    /// The layout expected names are written in; `None` is the canonical form.
    from: Option<&'static NameLayout>,
    /// The layout the checkpoint uses; `None` keeps names unchanged.
    to: Option<&'static NameLayout>,
}

impl CheckpointRoot {
    /// The identity rewrite: the checkpoint uses the expected names as written.
    pub(crate) const IDENTITY: Self = Self {
        from: None,
        to: None,
    };

    /// Resolve the root of `scheme` against a checkpoint's tensor names.
    #[cfg(any(feature = "iree", test))]
    /// Schemes without alternative roots resolve to [`Self::IDENTITY`].
    pub(crate) fn resolve(
        scheme: WeightScheme,
        has_tensor: &dyn Fn(&str) -> bool,
    ) -> Result<Self, String> {
        let family = match scheme {
            WeightScheme::Qwen35 => TensorFamily::Qwen35Text,
            _ => return Ok(Self::IDENTITY),
        };
        let found = resolve_root(family, has_tensor)?;
        let expected = family.hf_layout();
        Ok(if std::ptr::eq(found, expected) {
            Self::IDENTITY
        } else {
            Self {
                from: Some(expected),
                to: Some(found),
            }
        })
    }

    /// Resolve the root of `family` for expected names written in the
    /// family's canonical form (the names the MLX models load).
    pub(crate) fn resolve_canonical(
        family: TensorFamily,
        has_tensor: &dyn Fn(&str) -> bool,
    ) -> Result<Self, String> {
        Ok(Self {
            from: None,
            to: Some(resolve_root(family, has_tensor)?),
        })
    }

    /// The checkpoint name of an expected name (a full name or a prefix).
    pub(crate) fn name(&self, expected: &str) -> String {
        match (self.from, self.to) {
            (_, None) => expected.to_string(),
            (Some(from), Some(to)) => translate(from, to, expected),
            (None, Some(to)) => to.to_checkpoint(expected),
        }
    }

    /// The expected (canonical-form) name of a checkpoint name; the inverse of
    /// [`Self::name`] for a root resolved by [`Self::resolve_canonical`].
    pub(crate) fn canonical(&self, checkpoint: &str) -> String {
        match (self.from, self.to) {
            (_, None) => checkpoint.to_string(),
            (Some(from), Some(to)) => translate(to, from, checkpoint),
            (None, Some(to)) => to.to_canonical(checkpoint),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mlx-vlm conversion (`language_model.model.*`, qwen3.5-0.8b-4bit)
    /// resolves to its root and rewrites every expected name to it (#4191).
    #[test]
    fn qwen3_5_root_resolves_the_mlx_vlm_layout() {
        let has = |n: &str| n == "language_model.model.embed_tokens.weight";
        let root = CheckpointRoot::resolve(WeightScheme::Qwen35, &has).unwrap();
        assert_eq!(
            root.name("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            "language_model.model.layers.0.linear_attn.in_proj_qkv.weight"
        );
        let hf = |n: &str| n == "model.language_model.embed_tokens.weight";
        let root = CheckpointRoot::resolve(WeightScheme::Qwen35, &hf).unwrap();
        assert_eq!(
            root.name("model.language_model.norm.weight"),
            "model.language_model.norm.weight"
        );
        // Other schemes never probe.
        let root = CheckpointRoot::resolve(WeightScheme::Llama, &|_| false).unwrap();
        assert_eq!(root.name("model.norm.weight"), "model.norm.weight");
    }

    /// A checkpoint under neither root fails, naming the expected tensor.
    #[test]
    fn qwen3_5_root_without_a_match_names_the_expected_tensor() {
        let error = CheckpointRoot::resolve(WeightScheme::Qwen35, &|_| false).unwrap_err();
        assert!(
            error.contains("model.language_model.embed_tokens.weight"),
            "{error}"
        );
    }

    #[test]
    fn gemma3n_canonical_names_map_to_the_hf_root_and_back() {
        let has = |n: &str| n == "model.audio_tower.subsample_conv_projection.conv_0.conv.weight";
        let root = CheckpointRoot::resolve_canonical(TensorFamily::Gemma3n, &has).unwrap();
        let name = root.name("audio_tower.conformer.0.norm.weight");
        assert_eq!(name, "model.audio_tower.conformer.0.norm.weight");
        assert_eq!(root.canonical(&name), "audio_tower.conformer.0.norm.weight");
    }

    /// Gemma 3n resolves the mlx-vlm top-level root to an identity rewrite and
    /// fails, naming the probe, when neither root is present.
    #[test]
    fn gemma3n_top_level_root_is_unchanged_and_a_miss_is_named() {
        let has = |n: &str| n == "audio_tower.subsample_conv_projection.conv_0.conv.weight";
        let root = CheckpointRoot::resolve_canonical(TensorFamily::Gemma3n, &has).unwrap();
        assert_eq!(root.name("audio_tower.x"), "audio_tower.x");
        assert_eq!(root.canonical("audio_tower.x"), "audio_tower.x");
        let error =
            CheckpointRoot::resolve_canonical(TensorFamily::Gemma3n, &|_| false).unwrap_err();
        assert!(
            error.contains("audio_tower.subsample_conv_projection"),
            "{error}"
        );
    }

    #[test]
    fn identity_root_leaves_names_alone() {
        let root = CheckpointRoot::IDENTITY;
        assert_eq!(root.name("model.norm.weight"), "model.norm.weight");
        assert_eq!(root.canonical("model.norm.weight"), "model.norm.weight");
    }
}
