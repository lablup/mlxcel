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

//! Qwen4 zero-centered norm storage, decided before any tensor renaming.

/// Tensor-name prefixes of the `qwen4_exp` MTP head in every checkpoint
/// layout: raw Hugging Face (`mtp.`), the canonical text layout
/// (`model.mtp.`) and the mlx-vlm VLM wrapper (`language_model.mtp.`),
/// the three upstream's drafter `sanitize` strips.
pub const QWEN4_EXP_MTP_PREFIXES: [&str; 3] = ["mtp.", "model.mtp.", "language_model.mtp."];

fn is_mtp_key(key: &str) -> bool {
    QWEN4_EXP_MTP_PREFIXES
        .iter()
        .any(|&prefix| key.starts_with(prefix))
}

/// Norm weights the checkpoint stores as `w` for a `1 + w` scale.
/// `linear_attn.norm` is a conventional gated norm and is not one of them.
pub const ZERO_CENTERED_NORM_SUFFIXES: [&str; 8] = [
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
];

/// How a checkpoint stores the zero-centered norm weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormStorage {
    /// `w`, as Hugging Face and mlx-vlm checkpoints store it. The model adds
    /// the one.
    ZeroCentered,
    /// `1 + w`, as mlx-lm conversions (OptiQ among them) store it.
    Folded,
}

impl NormStorage {
    /// Prepare the final f32 RMSNorm scale for a backend that multiplies
    /// directly by the scale rather than adding one inside the graph.
    pub fn fold_scale(self, values: &mut [f32]) {
        if self == Self::ZeroCentered {
            for value in values {
                *value += 1.0;
            }
        }
    }
}

/// The text-key prefix family of one checkpoint key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TextPrefix {
    /// `model.language_model.*`
    HuggingFace,
    /// `language_model.*`
    MlxVlm,
    /// bare `model.*`
    MlxLm,
}

impl TextPrefix {
    fn describe(self) -> &'static str {
        match self {
            Self::HuggingFace => "model.language_model.* (Hugging Face, norms stored as w)",
            Self::MlxVlm => "language_model.* (mlx-vlm, norms stored as w)",
            Self::MlxLm => "model.* (mlx-lm, norms stored as 1 + w)",
        }
    }

    fn norm_storage(self) -> NormStorage {
        match self {
            Self::HuggingFace | Self::MlxVlm => NormStorage::ZeroCentered,
            Self::MlxLm => NormStorage::Folded,
        }
    }
}

/// Conflicting checkpoint evidence. The MLX adapter preserves its public
/// layout error variants and diagnostics for these cases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormLayoutError {
    AmbiguousNormLayout {
        first: &'static str,
        first_key: String,
        second: &'static str,
        second_key: String,
    },
    ConflictingNormLayout {
        norm_key: String,
        artifact: String,
    },
    PerHeadTablesUnderMlxVlmPrefix {
        norm_key: String,
        artifact: String,
    },
}

fn text_prefix(key: &str) -> Option<TextPrefix> {
    if key.starts_with("model.language_model.") {
        Some(TextPrefix::HuggingFace)
    } else if key.starts_with("language_model.") {
        Some(TextPrefix::MlxVlm)
    } else if key.starts_with("model.") {
        Some(TextPrefix::MlxLm)
    } else {
        None
    }
}

/// Whether `key` is a text tensor only an unconverted Hugging Face export
/// carries. mlx-lm's `sanitize` stacks the experts into `switch_mlp` and
/// renames `shard_K` to `shards.K` (or folds the shards into per-head
/// tables), so neither survives a conversion that also folds the norms.
///
/// The n-gram hash state (`layer_multipliers`, `ngram_heads_vocab_sizes`,
/// `ngram_heads_offsets`) is deliberately not listed: the OptiQ
/// Qwen3.8-Flash-Next checkpoint keeps it under bare `model.*`, so treating it
/// as Hugging Face evidence would refuse a text-only OptiQ build that has no
/// `optiq_vision` marker.
fn is_hugging_face_only_tensor(key: &str) -> bool {
    key.contains(".mlp.experts.") || key.contains(".ngram_embedding.shard_")
}

/// Whether `key` is one of mlx-lm's per-head n-gram tables
/// (`...ngram_embedding.<h>.weight`, ml-explore/mlx-lm#2140).
pub fn is_per_head_ngram_table(key: &str) -> bool {
    key.split_once(".ngram_embedding.")
        .and_then(|(_, rest)| rest.strip_suffix(".weight"))
        .is_some_and(|head| !head.is_empty() && head.bytes().all(|b| b.is_ascii_digit()))
}

fn is_text_zero_centered_norm(key: &str) -> bool {
    // Vision towers and the MTP head carry norms of their own; only the text
    // stack's are folded.
    !key.starts_with("model.visual.")
        && !key.starts_with("model.vision_tower.")
        && !is_mtp_key(key)
        && ZERO_CENTERED_NORM_SUFFIXES
            .iter()
            .any(|suffix| key.ends_with(suffix))
}

/// Decide how the checkpoint stores its zero-centered norms from the
/// **original** (unsanitized) keys.
///
/// The rule follows mlx-lm's `fold`: `model.language_model.*` and
/// `language_model.*` hold `w`; bare `model.*` holds `1 + w`. mlx-lm reads
/// `language_model.*` as `w` only beside `shards.K` row shards; mlxcel reads
/// it as `w` whenever the tables are not per-head (an mlx-vlm save with
/// external `ple_storage` has no table at all and still stores `w`), and
/// refuses `language_model.*` beside per-head tables, where the two rules
/// would disagree
/// ([`NormLayoutError::PerHeadTablesUnderMlxVlmPrefix`]). `optiq_marker`
/// (a `config.json` `optiq_vision` block) is OptiQ's own statement that its
/// converter folded the norms, and stays authoritative.
///
/// `Ok(None)` means the checkpoint has no zero-centered text norm at all, so
/// there is nothing to decide. Two shapes are refused rather than guessed:
/// norms under more than one prefix
/// ([`NormLayoutError::AmbiguousNormLayout`]), and bare `model.*` keys
/// beside a tensor only an unconverted Hugging Face export carries
/// ([`NormLayoutError::ConflictingNormLayout`]). The second is a
/// text-only Hugging Face export, which mlx-vlm's text-only sanitize reads
/// as `w` and mlx-lm's prefix rule would read as `1 + w`.
pub fn detect_norm_storage<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    optiq_marker: bool,
) -> Result<Option<NormStorage>, NormLayoutError> {
    let mut seen: Vec<(TextPrefix, &'a str)> = Vec::new();
    let mut bare_hugging_face_tensor: Option<&'a str> = None;
    let mut mlx_vlm_per_head_table: Option<&'a str> = None;
    for key in keys {
        if mlx_vlm_per_head_table.is_none()
            && text_prefix(key) == Some(TextPrefix::MlxVlm)
            && is_per_head_ngram_table(key)
        {
            mlx_vlm_per_head_table = Some(key);
        }
        if bare_hugging_face_tensor.is_none()
            && text_prefix(key) == Some(TextPrefix::MlxLm)
            && !is_mtp_key(key)
            && is_hugging_face_only_tensor(key)
        {
            bare_hugging_face_tensor = Some(key);
        }
        if !is_text_zero_centered_norm(key) {
            continue;
        }
        let Some(prefix) = text_prefix(key) else {
            continue;
        };
        if !seen.iter().any(|(known, _)| *known == prefix) {
            seen.push((prefix, key));
        }
    }
    seen.sort_by_key(|(prefix, _)| *prefix);
    match seen.as_slice() {
        [] => Ok(None),
        [(_, _)] if optiq_marker => Ok(Some(NormStorage::Folded)),
        [(TextPrefix::MlxLm, norm_key)] if bare_hugging_face_tensor.is_some() => {
            Err(NormLayoutError::ConflictingNormLayout {
                norm_key: (*norm_key).to_string(),
                artifact: bare_hugging_face_tensor.unwrap_or_default().to_string(),
            })
        }
        [(TextPrefix::MlxVlm, norm_key)] if mlx_vlm_per_head_table.is_some() => {
            Err(NormLayoutError::PerHeadTablesUnderMlxVlmPrefix {
                norm_key: (*norm_key).to_string(),
                artifact: mlx_vlm_per_head_table.unwrap_or_default().to_string(),
            })
        }
        [(prefix, _)] => Ok(Some(prefix.norm_storage())),
        [(first, first_key), (second, second_key), ..] => {
            Err(NormLayoutError::AmbiguousNormLayout {
                first: first.describe(),
                first_key: (*first_key).to_string(),
                second: second.describe(),
                second_key: (*second_key).to_string(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_depends_on_original_text_keys_only() {
        use NormStorage::*;
        let hf = "model.language_model.layers.0.hc_norm.weight";
        let vlm = "language_model.model.layers.0.hc_norm.weight";
        let lm = "model.layers.0.hc_norm.weight";
        let mtp = "model.mtp.layers.0.q_norm.weight";
        let vision = "model.visual.q_norm.weight";
        assert_eq!(detect_norm_storage([vision, mtp], false), Ok(None));
        for key in [hf, vlm] {
            assert_eq!(
                detect_norm_storage([key, mtp, vision], false),
                Ok(Some(ZeroCentered))
            );
            assert_eq!(detect_norm_storage([key], true), Ok(Some(Folded)));
        }
        assert_eq!(detect_norm_storage([lm], false), Ok(Some(Folded)));
        assert!(matches!(
            detect_norm_storage([lm, hf], true),
            Err(NormLayoutError::AmbiguousNormLayout { .. })
        ));
    }

    #[test]
    fn both_layouts_produce_the_same_scale() {
        for (key, mut values) in [
            ("model.language_model.hc_norm.weight", [-0.5, 0.0, 0.25]),
            ("model.hc_norm.weight", [0.5, 1.0, 1.25]),
        ] {
            let storage = detect_norm_storage([key], false).unwrap().unwrap();
            storage.fold_scale(&mut values);
            assert_eq!(values, [0.5, 1.0, 1.25]);
        }
    }

    #[test]
    fn conflicting_artifacts_require_a_marker() {
        let lm = "model.layers.1.norm_query.weight";
        let shard = "model.layers.1.ngram_embedding.shard_0.weight";
        let vlm = "language_model.model.layers.1.norm_query.weight";
        let head = "language_model.model.layers.1.ngram_embedding.0.weight";
        assert!(matches!(
            detect_norm_storage([shard, lm], false),
            Err(NormLayoutError::ConflictingNormLayout { .. })
        ));
        assert!(matches!(
            detect_norm_storage([vlm, head], false),
            Err(NormLayoutError::PerHeadTablesUnderMlxVlmPrefix { .. })
        ));
        assert_eq!(
            detect_norm_storage([head, vlm], true),
            Ok(Some(NormStorage::Folded))
        );
    }
}
