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

//! Per-family tensor-name roots: which wrapper prefixes a checkpoint may nest
//! a family's tensors under (issue #4191).
//!
//! A Hugging Face VLM export, an mlx-vlm conversion, and a text-only export of
//! the same model put the same tensors under different roots. The MLX loaders
//! strip those roots key by key in their `sanitize`; the OpenXLA loader builds
//! an exact expected-name list and has to know the root the checkpoint uses.
//! Both read the rules here, so the two backends accept the same layouts.
//!
//! Names are written in a family's *canonical* form, the one the MLX models
//! load (`model.layers.0...` for Qwen3.5 text, `audio_tower...` for Gemma 3n).
//! A [`NameLayout`] maps that form to one checkpoint layout and back;
//! [`resolve_root`] picks the layout a checkpoint uses, once, from a probe
//! tensor. Everything here works on names only.

/// One checkpoint layout: ordered `(checkpoint prefix, canonical prefix)`
/// renames. A name matching none of them is the same in both forms.
#[derive(Debug, PartialEq, Eq)]
pub struct NameLayout {
    /// Short label used in error text (`"hf-vlm"`, `"mlx-vlm"`, `"text"`).
    pub label: &'static str,
    /// `(checkpoint prefix, canonical prefix)` pairs.
    pub renames: &'static [(&'static str, &'static str)],
}

impl NameLayout {
    /// The checkpoint name of the canonical `name` (a full name or a prefix).
    /// The longest matching canonical prefix wins.
    #[must_use]
    pub fn to_checkpoint(&self, name: &str) -> String {
        longest(
            self.renames.iter().map(|(ckpt, canon)| (*canon, *ckpt)),
            name,
        )
    }

    /// The canonical name of the checkpoint `name` in this layout.
    #[must_use]
    pub fn to_canonical(&self, name: &str) -> String {
        longest(self.renames.iter().copied(), name)
    }
}

/// Rewrite the longest `from` prefix of `name` to its `to`; unchanged when no
/// pair matches.
fn longest<'a>(pairs: impl Iterator<Item = (&'a str, &'a str)>, name: &str) -> String {
    pairs
        .filter(|(from, _)| name.starts_with(from))
        .max_by_key(|(from, _)| from.len())
        .map_or_else(
            || name.to_string(),
            |(from, to)| format!("{to}{}", &name[from.len()..]),
        )
}

/// A family whose tensors a checkpoint may nest under more than one root.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TensorFamily {
    /// Qwen3.5 (and Qwen3.5-MoE) text: `model.language_model.*` (Hugging Face
    /// VLM), `language_model.model.*` (mlx-vlm), or bare `model.*` (text-only).
    Qwen35Text,
    /// Gemma 3n: every tower under `model.*` (Hugging Face), or at the top
    /// level (mlx-vlm conversions).
    Gemma3n,
}

/// The root rule of one [`TensorFamily`].
#[derive(Debug)]
pub struct RootRule {
    /// Family label used in error text.
    pub family: &'static str,
    /// Canonical name whose presence identifies the layout.
    pub probe: &'static str,
    /// Accepted layouts, in resolution order.
    pub layouts: &'static [NameLayout],
}

const QWEN35_TEXT: RootRule = RootRule {
    family: "Qwen3.5",
    probe: "model.embed_tokens.weight",
    layouts: &[
        NameLayout {
            label: "hf-vlm",
            renames: &[("model.language_model.", "model.")],
        },
        NameLayout {
            label: "mlx-vlm",
            renames: &[("language_model.", "")],
        },
        NameLayout {
            label: "text",
            renames: &[],
        },
    ],
};

const GEMMA3N: RootRule = RootRule {
    family: "Gemma3n",
    probe: "audio_tower.subsample_conv_projection.conv_0.conv.weight",
    layouts: &[
        NameLayout {
            label: "hf",
            renames: &[("model.", "")],
        },
        NameLayout {
            label: "mlx-vlm",
            renames: &[],
        },
    ],
};

impl TensorFamily {
    /// This family's root rule.
    #[must_use]
    pub const fn rule(self) -> &'static RootRule {
        match self {
            Self::Qwen35Text => &QWEN35_TEXT,
            Self::Gemma3n => &GEMMA3N,
        }
    }

    /// The layout the Hugging Face export uses, the first of [`RootRule::layouts`].
    #[must_use]
    pub const fn hf_layout(self) -> &'static NameLayout {
        &self.rule().layouts[0]
    }

    /// The canonical form of one checkpoint key, whatever layout it came from.
    /// This is the key-by-key rewrite the MLX sanitize applies: the longest
    /// checkpoint prefix of any layout is replaced.
    #[must_use]
    pub fn to_canonical(self, key: &str) -> String {
        longest(
            self.rule()
                .layouts
                .iter()
                .flat_map(|layout| layout.renames.iter().copied()),
            key,
        )
    }
}

/// Resolve which layout a checkpoint uses, from the probe tensor of its
/// family. Called once per checkpoint; `has_tensor` answers for checkpoint
/// names. Refused, naming every probe name tried, when no layout matches or
/// when more than one does (both roots present).
pub fn resolve_root(
    family: TensorFamily,
    has_tensor: &dyn Fn(&str) -> bool,
) -> Result<&'static NameLayout, String> {
    let rule = family.rule();
    let mut found: Option<&'static NameLayout> = None;
    for layout in rule.layouts {
        let probe = layout.to_checkpoint(rule.probe);
        if has_tensor(&probe) {
            if let Some(first) = found {
                return Err(format!(
                    "{} checkpoint has both the {} root ({}) and the {} root ({probe}); \
                     refusing to guess which tensors belong to the model",
                    rule.family,
                    first.label,
                    first.to_checkpoint(rule.probe),
                    layout.label
                ));
            }
            found = Some(layout);
        }
    }
    found.ok_or_else(|| {
        let tried = rule
            .layouts
            .iter()
            .map(|layout| layout.to_checkpoint(rule.probe))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{} checkpoint has no tensor {}: none of the known roots matches (tried {tried})",
            rule.family,
            rule.hf_probe()
        )
    })
}

impl RootRule {
    /// The probe name in the first (Hugging Face) layout.
    fn hf_probe(&self) -> String {
        self.layouts[0].to_checkpoint(self.probe)
    }
}

/// Rewrite `name` from one layout of `family` to another (for example the
/// Hugging Face form an expected-name list is written in to the layout
/// [`resolve_root`] found).
#[must_use]
pub fn translate(from: &NameLayout, to: &NameLayout, name: &str) -> String {
    to.to_checkpoint(&from.to_canonical(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn has(names: &[&str]) -> impl Fn(&str) -> bool {
        let set: HashSet<String> = names.iter().map(|s| (*s).to_string()).collect();
        move |name| set.contains(name)
    }

    #[test]
    fn qwen35_resolves_each_root() {
        let hf = has(&["model.language_model.embed_tokens.weight"]);
        let layout = resolve_root(TensorFamily::Qwen35Text, &hf).unwrap();
        assert_eq!(layout.label, "hf-vlm");
        assert_eq!(
            layout.to_checkpoint("model.layers.0.linear_attn.in_proj_qkv.weight"),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        );
        assert_eq!(layout.to_checkpoint("lm_head.weight"), "lm_head.weight");

        let mlx = has(&["language_model.model.embed_tokens.weight"]);
        let layout = resolve_root(TensorFamily::Qwen35Text, &mlx).unwrap();
        assert_eq!(layout.label, "mlx-vlm");
        assert_eq!(
            layout.to_checkpoint("model.layers.0.linear_attn.in_proj_qkv.weight"),
            "language_model.model.layers.0.linear_attn.in_proj_qkv.weight"
        );
        assert_eq!(
            layout.to_checkpoint("lm_head.weight"),
            "language_model.lm_head.weight"
        );

        let text = has(&["model.embed_tokens.weight"]);
        assert_eq!(
            resolve_root(TensorFamily::Qwen35Text, &text).unwrap().label,
            "text"
        );
    }

    #[test]
    fn hf_names_translate_to_the_resolved_root() {
        let hf = TensorFamily::Qwen35Text.hf_layout();
        let mlx = &TensorFamily::Qwen35Text.rule().layouts[1];
        assert_eq!(
            translate(hf, mlx, "model.language_model.layers.3."),
            "language_model.model.layers.3."
        );
        assert_eq!(
            translate(hf, hf, "model.language_model.norm.weight"),
            "model.language_model.norm.weight"
        );
    }

    #[test]
    fn gemma3n_resolves_both_roots() {
        let hf = has(&["model.audio_tower.subsample_conv_projection.conv_0.conv.weight"]);
        let layout = resolve_root(TensorFamily::Gemma3n, &hf).unwrap();
        assert_eq!(
            layout.to_checkpoint("audio_tower.conformer.0.norm.weight"),
            "model.audio_tower.conformer.0.norm.weight"
        );
        assert_eq!(
            layout.to_checkpoint("embed_audio.embedding.weight"),
            "model.embed_audio.embedding.weight"
        );
        let mlx = has(&["audio_tower.subsample_conv_projection.conv_0.conv.weight"]);
        let layout = resolve_root(TensorFamily::Gemma3n, &mlx).unwrap();
        assert_eq!(
            layout.to_checkpoint("audio_tower.conformer.0.norm.weight"),
            "audio_tower.conformer.0.norm.weight"
        );
    }

    #[test]
    fn neither_root_fails_naming_the_expected_tensor() {
        let error = resolve_root(TensorFamily::Qwen35Text, &has(&["x.weight"])).unwrap_err();
        assert!(
            error.contains("model.language_model.embed_tokens.weight")
                && error.contains("language_model.model.embed_tokens.weight"),
            "{error}"
        );
        let error = resolve_root(TensorFamily::Gemma3n, &has(&[])).unwrap_err();
        assert!(
            error.contains("model.audio_tower.subsample_conv_projection.conv_0.conv.weight"),
            "{error}"
        );
    }

    #[test]
    fn both_roots_present_is_refused() {
        let both = has(&[
            "model.language_model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
        ]);
        let error = resolve_root(TensorFamily::Qwen35Text, &both).unwrap_err();
        assert!(error.contains("both"), "{error}");
    }

    /// The key-by-key rewrite reproduces the MLX sanitize renames: Qwen3.5
    /// maps `model.language_model.` to `model.` and strips `language_model.`;
    /// Gemma 3n strips `model.`.
    #[test]
    fn key_rewrite_matches_the_mlx_sanitize() {
        let q = TensorFamily::Qwen35Text;
        for (key, want) in [
            ("model.language_model.layers.0.x", "model.layers.0.x"),
            ("language_model.model.layers.0.x", "model.layers.0.x"),
            ("language_model.lm_head.weight", "lm_head.weight"),
            ("model.layers.0.x", "model.layers.0.x"),
            ("lm_head.weight", "lm_head.weight"),
            ("mtp.fc.weight", "mtp.fc.weight"),
        ] {
            assert_eq!(q.to_canonical(key), want, "{key}");
        }
        let g = TensorFamily::Gemma3n;
        for (key, want) in [
            ("model.audio_tower.a", "audio_tower.a"),
            ("model.language_model.b", "language_model.b"),
            ("language_model.model.b", "language_model.model.b"),
            ("audio_tower.a", "audio_tower.a"),
        ] {
            assert_eq!(g.to_canonical(key), want, "{key}");
        }
    }

    /// The longest matching prefix wins and a layout round-trips a name.
    #[test]
    fn layouts_round_trip_and_prefer_the_longest_prefix() {
        let hf = TensorFamily::Qwen35Text.hf_layout();
        assert_eq!(hf.label, "hf-vlm");
        assert_eq!(
            hf.to_canonical("model.language_model.norm.weight"),
            "model.norm.weight"
        );
        assert_eq!(
            hf.to_checkpoint("model.norm.weight"),
            "model.language_model.norm.weight"
        );
        assert_eq!(hf.to_checkpoint("lm_head.weight"), "lm_head.weight");
        static OVERLAP: NameLayout = NameLayout {
            label: "overlap",
            renames: &[("a.", "b."), ("a.deep.", "c.")],
        };
        assert_eq!(OVERLAP.to_canonical("a.deep.x"), "c.x");
        assert_eq!(OVERLAP.to_canonical("a.x"), "b.x");
    }

    #[test]
    fn translate_rewrites_between_layouts_and_keeps_unrelated_names() {
        let rule = TensorFamily::Qwen35Text.rule();
        let (hf, mlx, text) = (&rule.layouts[0], &rule.layouts[1], &rule.layouts[2]);
        assert_eq!(
            translate(hf, mlx, "model.language_model.norm.weight"),
            "language_model.model.norm.weight"
        );
        assert_eq!(
            translate(hf, text, "model.language_model.norm.weight"),
            "model.norm.weight"
        );
        assert_eq!(translate(hf, text, "mtp.fc.weight"), "mtp.fc.weight");
    }
}
