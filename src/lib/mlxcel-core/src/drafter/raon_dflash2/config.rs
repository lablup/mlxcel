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

//! [`RaonDFlash2Config`]: the `config.json` contract of a DFlash2 drafter,
//! the Raon-1 mini one (issue #3436) or the SpecForge Qwen4-35B-A3B one
//! (issue #3771); `parse.rs` resolves either layout.
//!
//! `config.json` is untrusted input. Every width that sizes an allocation
//! or a reshape is bounded here, before any weight is read, because an MLX
//! shape or allocation failure crosses the cxx bridge as a process abort.

use std::path::Path;

/// `architectures[0]` of the published drafter.
pub const RAON_DFLASH2_ARCHITECTURE: &str = "DFlash2DraftModel";

/// Verify width (one bonus row and two drafts) when `--draft-block-size` is
/// not given: the fastest width of 3, 5 and 7 on the mean of the prompts and
/// checkpoints of `docs/benchmark_results/raon-perf-m3ultra-2026-11-26.md`.
/// It was 5 while a decode step took 30 ms; with the 18 ms step of #3458 a
/// verify block costs about 2.4 decode steps at width 5 and 1.9 at width 3,
/// and width 5 fell below plain decode on low-acceptance prose.
pub const DEFAULT_VERIFY_WIDTH: usize = 3;

/// Verify width of a mixed-hidden drafter (the Qwen4-35B-A3B one) when
/// `--draft-block-size` is not given; see `docs/supported-models.md` for the
/// measurement behind it.
pub const MIXED_HIDDEN_DEFAULT_VERIFY_WIDTH: usize = 3;

/// Verify width of a non-causal one-row-per-tap drafter (the Muse Glimmer
/// DFlash2 ones, issue #4133) when `--draft-block-size` is not given: the
/// fastest of 2, 3, 4, 6, 8, 10, 12 and 16 on the prompts of the issue's
/// measurement (M3 Ultra, Glimmer 1.0 and 1.5 4-bit targets), see
/// `docs/supported-models.md`.
pub const LAYER_OUTPUT_DEFAULT_VERIFY_WIDTH: usize = 8;

/// Largest draft block (bonus plus proposals) the drafter serves. The vendor
/// runtime drafts 5 or 7 tokens (blocks of 6 or 8); the target's
/// row-invariant verify covers up to 16 rows.
pub const MAX_BLOCK_SIZE: usize = 16;

/// Upper bound on any single width read from the config.
const MAX_WIDTH: usize = 1 << 20;

/// Affine weight quantization of an MLX-converted drafter (`quantization`
/// in `config.json`), or of a `fractional_q4` one after the binary crate's
/// loader converted it (issue #4133).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2WeightQuant {
    pub group_size: i32,
    pub bits: i32,
}

/// What `fc` reads at each tap layer of the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2FeatureLayout {
    /// Every mHC residual stream of the layer, before the target's mixer:
    /// `target_streams_per_layer * hidden_size` features (Raon-1 mini, issue
    /// #3436).
    PreMixerStreams,
    /// One `hidden_size` row per tap layer: the layer's output collapsed by
    /// the target's hyper-connection mixer (the SpecForge Qwen4-35B-A3B
    /// drafter, issue #3771), or the plain residual output of the layer on a
    /// single-stream target that declares it feeds DFlash2 drafters that way
    /// (Muse Glimmer, issue #4133; `LanguageModel::feeds_dflash2_layer_outputs`).
    MixedHidden,
}

/// Validated DFlash2 drafter configuration.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RaonDFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    /// Trained block width (bonus plus `block_size - 1` masks).
    pub block_size: usize,
    pub mask_token_id: i32,
    /// Context positions each layer keeps (`swa_window_size`).
    pub window: usize,
    /// Taps of the grouped convolution (`conv_kernel_size`).
    pub conv_taps: usize,
    /// Channels per convolution group (`conv_group_size`).
    pub conv_group_size: usize,
    pub selector_top_k: usize,
    pub selector_rank: usize,
    /// Zero-based target decoder layers whose output streams feed `fc`.
    pub target_layer_ids: Vec<usize>,
    /// mHC streams captured per target layer.
    pub target_streams_per_layer: usize,
    /// `len(target_layer_ids) * target_streams_per_layer * hidden_size`.
    pub target_feature_size: usize,
    /// Which target state `fc` reads ([`DFlash2FeatureLayout`]).
    pub layout: DFlash2FeatureLayout,
    /// Whether a block row attends only the rows before it (and the context
    /// inside its sliding window), as sglang runs an `is_causal` draft.
    pub causal: bool,
    /// Target depth the drafter was trained against, when the config says.
    pub num_target_layers: Option<usize>,
    /// `dflash_config.output_multiplier`: scales the head logits before the
    /// soft cap (1.0 when absent). The Muse Glimmer 1.0 drafter repeats its
    /// target's `0.196...` (issue #4133).
    pub output_multiplier: f32,
    /// `dflash_config.final_logit_softcapping`: `cap * tanh(logits / cap)`
    /// after the multiplier, when set.
    pub final_logit_softcapping: Option<f32>,
    /// Affine weight quantization of the linears, `None` for a dense
    /// checkpoint.
    pub weight_quant: Option<DFlash2WeightQuant>,
}

impl RaonDFlash2Config {
    /// Whether a raw `config.json` declares this drafter.
    pub fn is_raon_dflash2_config(config: &serde_json::Value) -> bool {
        config
            .get("architectures")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|archs| {
                archs
                    .iter()
                    .any(|a| a.as_str() == Some(RAON_DFLASH2_ARCHITECTURE))
            })
    }

    /// Whether `path/config.json` declares this drafter.
    pub fn is_raon_dflash2_dir(path: &Path) -> bool {
        Self::read_dir_json(path).is_some_and(|config| Self::is_raon_dflash2_config(&config))
    }

    /// `path/config.json` as JSON, read through
    /// [`crate::weights::read_regular_file_bounded`] so a FIFO or an
    /// oversized file named `config.json` in an untrusted drafter directory
    /// can neither block the caller nor make it buffer gigabytes (#3954).
    /// `None` when the file is missing, not a regular file, over
    /// [`crate::weights::MAX_CONFIG_JSON_BYTES`], or not JSON.
    pub fn read_dir_json(path: &Path) -> Option<serde_json::Value> {
        let text = crate::weights::read_regular_file_bounded(
            &path.join("config.json"),
            crate::weights::MAX_CONFIG_JSON_BYTES,
        )
        .ok()?;
        let text = mlxcel_model_spec::config::sanitize_config_json(&text);
        serde_json::from_str(&text).ok()
    }

    /// Parse and validate.
    ///
    /// # Errors
    /// Returns a message naming the offending field.
    pub fn from_json(value: &serde_json::Value) -> Result<Self, String> {
        super::parse::resolve(value)
    }

    /// The verify width to run when `--draft-block-size` is not given.
    pub fn default_verify_width(&self) -> usize {
        match self.layout {
            DFlash2FeatureLayout::PreMixerStreams => DEFAULT_VERIFY_WIDTH,
            // The Glimmer drafters are the only non-causal ones of this
            // layout; the SpecForge export drafts causally.
            DFlash2FeatureLayout::MixedHidden if !self.causal => LAYER_OUTPUT_DEFAULT_VERIFY_WIDTH,
            DFlash2FeatureLayout::MixedHidden => MIXED_HIDDEN_DEFAULT_VERIFY_WIDTH,
        }
        .min(self.block_size)
    }

    /// The parsed config of `path/config.json`, when it is a DFlash2 one.
    pub fn from_dir(path: &Path) -> Option<Self> {
        let json = Self::read_dir_json(path)?;
        Self::is_raon_dflash2_config(&json)
            .then(|| Self::from_json(&json).ok())
            .flatten()
    }

    /// Bounds and cross-field consistency.
    ///
    /// # Errors
    /// Returns a message naming the offending field.
    pub fn validate(&self) -> Result<(), String> {
        let widths = [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            (
                "context window (swa_window_size / sliding_window)",
                self.window,
            ),
            ("dflash_config.conv_kernel_size", self.conv_taps),
            ("dflash_config.conv_group_size", self.conv_group_size),
            ("dflash_config.selector_top_k", self.selector_top_k),
            ("dflash_config.selector_rank", self.selector_rank),
            (
                "dflash_config.target_streams_per_layer",
                self.target_streams_per_layer,
            ),
        ];
        for (name, value) in widths {
            if value == 0 || value > MAX_WIDTH {
                return Err(format!(
                    "DFlash2 config.json: {name} = {value} is outside 1..={MAX_WIDTH}"
                ));
            }
        }
        // Tensor dimensions are i32 on the MLX side; a product that does
        // not fit would wrap in `expected_shapes` and let a crafted tensor
        // pass the shape check.
        let fits = |n: Option<usize>| n.is_some_and(|n| n <= i32::MAX as usize);
        let products = [
            (
                "num_attention_heads x head_dim",
                self.num_attention_heads.checked_mul(self.head_dim),
            ),
            (
                "num_key_value_heads x head_dim",
                self.num_key_value_heads.checked_mul(self.head_dim),
            ),
            (
                "2 x conv_kernel_size x hidden_size / conv_group_size",
                (2 * self.conv_taps).checked_mul(self.hidden_size / self.conv_group_size.max(1)),
            ),
            (
                "dflash_config.target_feature_size",
                Some(self.target_feature_size),
            ),
        ];
        for (name, value) in products {
            if !fits(value) {
                return Err(format!(
                    "DFlash2 config.json: {name} does not fit an i32 tensor dimension"
                ));
            }
        }
        if self.vocab_size == 0 || self.vocab_size > i32::MAX as usize {
            return Err(format!(
                "DFlash2 config.json: vocab_size = {} is outside 1..=i32::MAX",
                self.vocab_size
            ));
        }
        if self.mask_token_id < 0 || self.mask_token_id as usize >= self.vocab_size {
            return Err(format!(
                "DFlash2 config.json: dflash_config.mask_token_id {} is outside the \
                 vocabulary (vocab_size {})",
                self.mask_token_id, self.vocab_size
            ));
        }
        if !(2..=MAX_BLOCK_SIZE).contains(&self.block_size) {
            return Err(format!(
                "DFlash2 config.json: dflash_config.block_size {} is outside \
                 2..={MAX_BLOCK_SIZE}",
                self.block_size
            ));
        }
        if !self.hidden_size.is_multiple_of(self.conv_group_size) {
            return Err(format!(
                "DFlash2 config.json: hidden_size {} is not a multiple of \
                 dflash_config.conv_group_size {}",
                self.hidden_size, self.conv_group_size
            ));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "DFlash2 config.json: num_attention_heads {} is not a multiple of \
                 num_key_value_heads {}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.selector_top_k > self.vocab_size {
            return Err(format!(
                "DFlash2 config.json: dflash_config.selector_top_k {} exceeds \
                 vocab_size {}",
                self.selector_top_k, self.vocab_size
            ));
        }
        if self.window < MAX_BLOCK_SIZE {
            return Err(format!(
                "DFlash2 config.json: the context window {} is smaller than the widest \
                 block ({MAX_BLOCK_SIZE})",
                self.window
            ));
        }
        self.validate_logit_scaling()?;
        self.validate_target_layer_ids()
    }

    /// The logit knobs and the weight quantization: a non-finite or
    /// non-positive multiplier or cap would turn every score into NaN or
    /// flip the ranking, and an unsupported affine width throws inside MLX.
    fn validate_logit_scaling(&self) -> Result<(), String> {
        if !(self.output_multiplier.is_finite() && self.output_multiplier > 0.0) {
            return Err(format!(
                "DFlash2 config.json: dflash_config.output_multiplier {} must be a positive \
                 finite number",
                self.output_multiplier
            ));
        }
        // The forward multiplies by `1 / cap`: a subnormal cap overflows it to
        // infinity and turns a zero logit into NaN.
        if let Some(cap) = self.final_logit_softcapping
            && !(cap.is_finite() && cap > 0.0 && cap.recip().is_finite())
        {
            return Err(format!(
                "DFlash2 config.json: dflash_config.final_logit_softcapping {cap} must be a \
                 positive finite number with a finite reciprocal"
            ));
        }
        if let Some(q) = self.weight_quant
            && (![2, 3, 4, 5, 6, 8].contains(&q.bits) || ![32, 64, 128].contains(&q.group_size))
        {
            return Err(format!(
                "DFlash2 config.json: affine quantization bits {} / group_size {} is not one \
                 MLX runs (bits 2, 3, 4, 5, 6 or 8; group_size 32, 64 or 128)",
                q.bits, q.group_size
            ));
        }
        Ok(())
    }

    /// `target_layer_ids` must be distinct, ascending, and account for
    /// exactly `target_feature_size` features.
    fn validate_target_layer_ids(&self) -> Result<(), String> {
        let ids = &self.target_layer_ids;
        if ids.is_empty() || ids.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!(
                "DFlash2 config.json: dflash_config.target_layer_ids {ids:?} must be a \
                 non-empty, strictly ascending list"
            ));
        }
        let expected = ids
            .len()
            .checked_mul(self.target_streams_per_layer)
            .and_then(|n| n.checked_mul(self.hidden_size));
        if expected != Some(self.target_feature_size) {
            return Err(format!(
                "DFlash2 config.json: dflash_config.target_layer_ids {ids:?} x \
                 target_streams_per_layer {} x hidden_size {} does not equal \
                 target_feature_size {}",
                self.target_streams_per_layer, self.hidden_size, self.target_feature_size
            ));
        }
        if let (Some(depth), Some(&last)) = (self.num_target_layers, ids.last())
            && last >= depth
        {
            return Err(format!(
                "DFlash2 config.json: dflash_config.target_layer_ids {ids:?} names layer \
                 {last}, but num_target_layers is {depth}"
            ));
        }
        Ok(())
    }

    /// Whether the target can feed this drafter: every tap layer exists, the
    /// hidden widths and the vocabularies agree, and, for the stream layout,
    /// the target carries `target_streams_per_layer` residual streams. The
    /// mixed layout reads each tap layer's collapsed `hidden_size` row, so it
    /// needs a target with more than one residual stream (a mixer to
    /// collapse them) but not a particular count.
    ///
    /// # Errors
    /// Returns a message naming the mismatch (`target_layer_ids`,
    /// `target_streams_per_layer`, `hidden_size` or `vocab_size`).
    pub fn validate_target(
        &self,
        target_layers: usize,
        target_streams: Option<usize>,
        target_hidden: usize,
        target_vocab: usize,
    ) -> Result<(), String> {
        if let Some(&last) = self.target_layer_ids.last()
            && last >= target_layers
        {
            return Err(format!(
                "DFlash2 drafter target_layer_ids {:?} names layer {last}, but the \
                 target has {target_layers} decoder layers",
                self.target_layer_ids
            ));
        }
        if self.layout == DFlash2FeatureLayout::PreMixerStreams
            && target_streams != Some(self.target_streams_per_layer)
        {
            return Err(format!(
                "DFlash2 drafter reads target_streams_per_layer = {} residual streams \
                 per tap layer, but the target carries {}",
                self.target_streams_per_layer,
                target_streams.map_or_else(|| "none".to_string(), |n| n.to_string())
            ));
        }
        // The mixed layout reads the target's hyper-connection mixer output,
        // so the target must carry residual streams for there to be a mixer.
        // A plain-residual target of the same widths (Qwen3.5-35B-A3B: 40
        // layers, hidden 2048, vocabulary 248320) would otherwise pass every
        // check below and feed the drafter features it was not trained on.
        if self.layout == DFlash2FeatureLayout::MixedHidden
            && !target_streams.is_some_and(|n| n > 1)
        {
            return Err(
                "DFlash2 drafter reads each tap layer's hyper-connection mixer output, but the \
                 target carries no hyper-connection residual streams (it is not a qwen4_exp \
                 target)"
                    .to_string(),
            );
        }
        if target_hidden != self.hidden_size {
            return Err(format!(
                "DFlash2 drafter hidden_size {} differs from the target's {target_hidden}",
                self.hidden_size
            ));
        }
        if target_vocab != self.vocab_size {
            return Err(format!(
                "DFlash2 drafter vocab_size {} differs from the target's {target_vocab}",
                self.vocab_size
            ));
        }
        Ok(())
    }

    /// [`Self::validate_target`] for a single-stream target that feeds each
    /// tap layer's residual output (Muse Glimmer, issue #4133): the mixed
    /// layout only, every tap below the target's depth, and the hidden width
    /// and vocabulary equal to the target's.
    ///
    /// # Errors
    /// Returns a message naming the mismatch.
    pub fn validate_layer_output_target(
        &self,
        target_layers: usize,
        target_hidden: usize,
        target_vocab: usize,
    ) -> Result<(), String> {
        if self.layout != DFlash2FeatureLayout::MixedHidden {
            return Err(format!(
                "DFlash2 drafter reads target_streams_per_layer = {} pre-mixer residual \
                 streams per tap layer, but this target feeds one hidden row per tap layer",
                self.target_streams_per_layer
            ));
        }
        if let Some(&last) = self.target_layer_ids.last()
            && last >= target_layers
        {
            return Err(format!(
                "DFlash2 drafter target_layer_ids {:?} names layer {last}, but the \
                 target has {target_layers} decoder layers",
                self.target_layer_ids
            ));
        }
        if let Some(depth) = self.num_target_layers
            && depth != target_layers
        {
            return Err(format!(
                "DFlash2 drafter was trained on a {depth}-layer target (num_target_layers), \
                 but the target has {target_layers} decoder layers"
            ));
        }
        if target_hidden != self.hidden_size {
            return Err(format!(
                "DFlash2 drafter hidden_size {} differs from the target's {target_hidden}",
                self.hidden_size
            ));
        }
        if target_vocab != self.vocab_size {
            return Err(format!(
                "DFlash2 drafter vocab_size {} differs from the target's {target_vocab}",
                self.vocab_size
            ));
        }
        Ok(())
    }

    /// `(group_size, bits)` the linears load with: the declared affine
    /// quantization, or MLX's 4-bit default, which a dense checkpoint never
    /// reads.
    pub fn linear_quant(&self) -> (i32, i32) {
        self.weight_quant
            .map_or((64, 4), |q| (q.group_size, q.bits))
    }

    /// Convolution groups per row (`hidden_size / conv_group_size`).
    pub fn conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }
}
