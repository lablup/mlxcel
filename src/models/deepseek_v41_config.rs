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

//! DeepSeek-V4.1 configuration.
//!
//! A top-level `deepseek_v41` config nests the text decoder under
//! `text_config` (and carries the vision tower beside it). The deserializer
//! here merges `text_config` up and keeps the top-level `model_type`, so both
//! the nested VLM config and a bare `deepseek_v41_text` config parse into the
//! same struct.
//!
//! Validation rejects every scalar that could size an allocation, divide, or
//! reach an MLX kernel with a caller-controlled value. The published configs
//! also carry `compress_ratios` for the MTP layers; they are truncated to
//! `num_hidden_layers` exactly as the reference `__post_init__` does.

use serde::Deserialize;
use serde::de::IntoDeserializer;

use crate::models::bailing_moe::TokenIdField;
use crate::models::deepseek_v4::{QuantizationV4, RopeScalingV4};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScoringFunc {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
#[serde(default)]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub q_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: String,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<i64>,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub compress_rope_theta: f32,
    pub candidate_source_layer_id: i64,
    pub candidate_topk_blocks: i32,
    pub candidate_block_size: i32,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: i32,
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeScalingV4>,
    pub max_position_embeddings: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<i64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: usize,
    pub engram_compressed_vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub image_token_id: usize,
    /// Layers whose HyperConnection-mean input the bundled DSpark drafter taps
    /// (`dspark_target_layer_ids`, issue #3262). Empty on a checkpoint with no
    /// bundled head.
    pub dspark_target_layer_ids: Vec<usize>,
    /// Number of bundled DSpark stages (`num_nextn_predict_layers`), for
    /// information; the drafter parses its own config.
    pub num_nextn_predict_layers: usize,
    /// Vision tower dimensions, flattened from a nested `vision_config` the
    /// way the reference `from_dict` does. Defaults describe the published
    /// DeepSeek-V4.1 tower and are inert on a text-only checkpoint.
    pub vision_num_layers: usize,
    pub vision_hidden_size: usize,
    pub vision_num_heads: usize,
    pub vision_intermediate_size: usize,
    pub vision_patch_size: usize,
    pub vision_rope_theta: f32,
    pub vision_downsample_ratio: usize,
    pub vision_min_pixels: i64,
    pub vision_max_image_tokens: i64,
    pub vision_max_wh_ratio: Option<f64>,
    pub eos_token_id: Option<TokenIdField>,
    pub quantization: Option<QuantizationV4>,
    pub quantization_config: Option<QuantizationV4>,
}

impl Default for ModelArgs {
    fn default() -> Self {
        Self {
            model_type: "deepseek_v41".into(),
            vocab_size: 129280,
            hidden_size: 5120,
            num_hidden_layers: 40,
            num_attention_heads: 64,
            head_dim: 512,
            q_lora_rank: 1280,
            qk_rope_head_dim: 64,
            o_groups: 8,
            o_lora_rank: 1024,
            moe_intermediate_size: 2304,
            n_routed_experts: 384,
            num_experts_per_tok: 6,
            scoring_func: "sqrtsoftplus".into(),
            gate_temp: 1.0,
            norm_topk_prob: true,
            routed_scaling_factor: 1.5,
            swiglu_limit: 10.0,
            rms_norm_eps: 1e-20,
            sliding_window: 128,
            compress_ratios: Vec::new(),
            kv_source_layer_ids: Vec::new(),
            index_source_layer_ids: Vec::new(),
            compress_rope_theta: 160_000.0,
            candidate_source_layer_id: -1,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            rope_theta: 10_000.0,
            rope_scaling: None,
            max_position_embeddings: 1_048_576,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram_layer_ids: Vec::new(),
            engram_num_embeddings: Vec::new(),
            engram_max_ngram_size: 4,
            engram_vocab_size: 16_000_000,
            engram_n_heads: 8,
            engram_head_dim: 256,
            engram_pad_token_id: 2,
            engram_compressed_vocab_size: 99_092,
            tie_word_embeddings: false,
            image_token_id: 129_264,
            dspark_target_layer_ids: Vec::new(),
            num_nextn_predict_layers: 0,
            vision_num_layers: 32,
            vision_hidden_size: 1024,
            vision_num_heads: 16,
            vision_intermediate_size: 2816,
            vision_patch_size: 14,
            vision_rope_theta: 10_000.0,
            vision_downsample_ratio: 3,
            vision_min_pixels: 295_936,
            vision_max_image_tokens: 1024,
            vision_max_wh_ratio: None,
            eos_token_id: None,
            quantization: None,
            quantization_config: None,
        }
    }
}

impl<'de> Deserialize<'de> for ModelArgs {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut value = serde_json::Value::deserialize(deserializer)?;
        let flattened = value.get("text_config").is_none() && value.get("vision_config").is_none();
        if let serde_json::Value::Object(top) = &mut value {
            if let Some(serde_json::Value::Object(text)) = top.get("text_config").cloned() {
                let model_type = top.get("model_type").cloned();
                for (key, field) in text {
                    top.entry(key).or_insert(field);
                }
                if let Some(model_type) = model_type {
                    top.insert("model_type".into(), model_type);
                }
                top.remove("text_config");
            }
            // The reference `from_dict` prefixes every `vision_config` key with
            // `vision_`, renaming the two layer/head keys first. A text-only
            // export has no `vision_config`, so the defaults stay inert.
            if let Some(serde_json::Value::Object(vision)) = top.remove("vision_config") {
                for (key, field) in vision {
                    if key == "model_type" {
                        continue;
                    }
                    let name = match key.as_str() {
                        "num_hidden_layers" => "vision_num_layers".to_string(),
                        "num_attention_heads" => "vision_num_heads".to_string(),
                        other => format!("vision_{other}"),
                    };
                    top.entry(name).or_insert(field);
                }
            }
        }
        // After the merge, so a `rope_parameters` under `text_config` is read.
        mlxcel_core::rope_parameters::lift_rope_parameters(&mut value);
        // The flattened MLX Flash exports omit the native compressed-layer YaRN
        // block. Match their explicit geometry before serde fills missing fields.
        let flash_export = flattened
            && value["model_type"] == "deepseek_v41"
            && value["quantization"].is_object()
            && value["vision_num_layers"] == 32
            && value["hidden_size"] == 5120
            && value["num_hidden_layers"] == 40
            && value["max_position_embeddings"] == 1_048_576
            && value["compress_rope_theta"].as_f64() == Some(160_000.0)
            && value.get("rope_parameters").is_none()
            && value.get("rope_scaling").is_none();
        let mut args =
            <Self>::deserialize(value.into_deserializer()).map_err(serde::de::Error::custom)?;
        if flash_export {
            args.rope_scaling = Some(RopeScalingV4 {
                scaling_type: Some("yarn".into()),
                factor: Some(16.0),
                original_max_position_embeddings: Some(65_536),
                beta_fast: Some(32.0),
                beta_slow: Some(1.0),
            });
        }
        Ok(args)
    }
}

const DEFAULT_EOS_TOKEN_ID: i32 = 1;

impl ModelArgs {
    pub fn quantization_block(&self) -> Option<&QuantizationV4> {
        self.quantization
            .as_ref()
            .or(self.quantization_config.as_ref())
    }

    pub fn group_size(&self) -> i32 {
        self.quantization_block()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization_block().map(|q| q.bits).unwrap_or(4)
    }

    pub fn quantization_mode(&self) -> String {
        self.quantization_block()
            .and_then(|q| q.mode.clone())
            .unwrap_or_else(|| "affine".to_string())
    }

    pub(crate) fn quantization_override(&self, path: &str) -> Option<QuantOverrideV41> {
        let value = self.quantization_block()?.overrides.get(path)?;
        serde_json::from_value(value.clone()).ok()
    }

    pub(crate) fn expert_quantization(&self, path: &str) -> (i32, i32, String) {
        if let Some(override_) = self.quantization_override(path) {
            let mode = override_.mode.unwrap_or_else(|| "affine".to_string());
            return (override_.group_size, override_.bits, mode);
        }
        (self.group_size(), self.bits(), self.quantization_mode())
    }

    pub(crate) fn scoring_func_parsed(&self) -> Result<ScoringFunc, String> {
        match self.scoring_func.as_str() {
            "softmax" => Ok(ScoringFunc::Softmax),
            "sigmoid" => Ok(ScoringFunc::Sigmoid),
            "sqrtsoftplus" => Ok(ScoringFunc::SqrtSoftplus),
            other => Err(format!(
                "Unsupported DeepSeek-V4.1 scoring function: {other} (supported: softmax, \
                 sigmoid, sqrtsoftplus)"
            )),
        }
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(TokenIdField::Single(id)) => vec![*id],
            Some(TokenIdField::Multiple(ids)) if !ids.is_empty() => ids.clone(),
            _ => vec![DEFAULT_EOS_TOKEN_ID],
        }
    }

    pub(crate) fn validated_sliding_window(&self) -> Result<i32, String> {
        mlxcel_core::cache::cache_window(
            "DeepSeek-V4.1",
            self.sliding_window,
            self.num_hidden_layers > 0,
        )
    }

    /// Fill the reference `__post_init__` ratios, truncate the MTP tail, then
    /// validate.
    pub fn normalized(mut self) -> Result<Self, String> {
        if self.compress_ratios.is_empty() {
            self.compress_ratios = [vec![0, 0], vec![2; 18], vec![1; 20]].concat();
        }
        if self.compress_ratios.len() < self.num_hidden_layers {
            return Err(format!(
                "compress_ratios must cover every layer, got {} for {}",
                self.compress_ratios.len(),
                self.num_hidden_layers
            ));
        }
        self.compress_ratios.truncate(self.num_hidden_layers);
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("head_dim", self.head_dim),
            ("q_lora_rank", self.q_lora_rank),
            ("o_groups", self.o_groups),
            ("o_lora_rank", self.o_lora_rank),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("n_routed_experts", self.n_routed_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("hc_mult", self.hc_mult),
            ("index_n_heads", self.index_n_heads),
            ("index_head_dim", self.index_head_dim),
        ] {
            if value == 0 {
                return Err(format!("DeepSeek-V4.1 {name} must be positive"));
            }
        }
        if !self.head_dim.is_multiple_of(32) {
            return Err(format!(
                "head_dim must be a multiple of 32 for the FP8 window fake-quant, got {}",
                self.head_dim
            ));
        }
        if !self.index_head_dim.is_multiple_of(32) && !self.index_source_layer_ids.is_empty() {
            return Err(format!(
                "index_head_dim must be a multiple of 32, got {}",
                self.index_head_dim
            ));
        }
        if self.qk_rope_head_dim == 0
            || self.qk_rope_head_dim > self.head_dim
            || !self.qk_rope_head_dim.is_multiple_of(2)
        {
            return Err(format!(
                "qk_rope_head_dim must be a positive even number <= head_dim, got {}",
                self.qk_rope_head_dim
            ));
        }
        if self.o_groups == 0 || !self.num_attention_heads.is_multiple_of(self.o_groups) {
            return Err(format!(
                "o_groups {} must divide {} attention heads",
                self.o_groups, self.num_attention_heads
            ));
        }
        if !(self.gate_temp.is_finite() && self.gate_temp > 0.0) {
            return Err(format!("gate_temp must be > 0, got {}", self.gate_temp));
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return Err(format!(
                "rms_norm_eps must be > 0, got {}",
                self.rms_norm_eps
            ));
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return Err(format!(
                "num_experts_per_tok {} exceeds n_routed_experts {}",
                self.num_experts_per_tok, self.n_routed_experts
            ));
        }
        if !(self.routed_scaling_factor.is_finite() && self.routed_scaling_factor > 0.0) {
            return Err(format!(
                "routed_scaling_factor must be > 0, got {}",
                self.routed_scaling_factor
            ));
        }
        self.validated_sliding_window()?;
        self.scoring_func_parsed()?;
        for (index, &ratio) in self.compress_ratios.iter().enumerate() {
            if !(0..=4096).contains(&ratio) {
                return Err(format!(
                    "compress_ratios[{index}] must be in 0..=4096, got {ratio}"
                ));
            }
        }
        for &layer in &self.kv_source_layer_ids {
            if layer >= self.num_hidden_layers {
                return Err(format!("kv_source_layer_ids entry {layer} is out of range"));
            }
            if self.compress_ratios.get(layer).copied().unwrap_or(0) == 0 {
                return Err(format!(
                    "kv_source_layer_ids entry {layer} has compress_ratio 0, so it cannot compress"
                ));
            }
        }
        for &layer in &self.index_source_layer_ids {
            if layer >= self.num_hidden_layers {
                return Err(format!(
                    "index_source_layer_ids entry {layer} is out of range"
                ));
            }
            if self.compress_ratios.get(layer).copied().unwrap_or(0) == 0 {
                return Err(format!(
                    "index_source_layer_ids entry {layer} has compress_ratio 0, so it has no keys"
                ));
            }
        }
        if self.candidate_source_layer_id < -1
            || self.candidate_source_layer_id >= self.num_hidden_layers as i64
        {
            return Err(format!(
                "candidate_source_layer_id {} is out of range",
                self.candidate_source_layer_id
            ));
        }
        if self.candidate_topk_blocks > 0 && self.candidate_block_size <= 0 {
            return Err(format!(
                "candidate_block_size must be > 0 when blocks are selected, got {}",
                self.candidate_block_size
            ));
        }
        if self.index_topk < -1 {
            return Err(format!("index_topk must be >= -1, got {}", self.index_topk));
        }
        for &layer in &self.engram_layer_ids {
            if layer >= self.num_hidden_layers {
                return Err(format!("engram_layer_ids entry {layer} is out of range"));
            }
        }
        if !self.engram_layer_ids.is_empty() {
            if self.engram_num_embeddings.len() != self.engram_layer_ids.len() {
                return Err(format!(
                    "engram_num_embeddings must have one entry per engram layer, got {} for {}",
                    self.engram_num_embeddings.len(),
                    self.engram_layer_ids.len()
                ));
            }
            if self.engram_max_ngram_size < 2 {
                return Err("engram_max_ngram_size must be at least 2".into());
            }
            if !self.engram_head_dim.is_multiple_of(32) {
                return Err(format!(
                    "engram_head_dim must be a multiple of 32, got {}",
                    self.engram_head_dim
                ));
            }
            if self.engram_pad_token_id >= self.engram_compressed_vocab_size {
                return Err(format!(
                    "engram_pad_token_id {} is outside the compressed vocabulary {}",
                    self.engram_pad_token_id, self.engram_compressed_vocab_size
                ));
            }
        }
        for &layer in &self.dspark_target_layer_ids {
            if layer >= self.num_hidden_layers {
                return Err(format!(
                    "dspark_target_layer_ids entry {layer} is out of range for {} layers",
                    self.num_hidden_layers
                ));
            }
        }
        if let Some(quant) = self.quantization_block() {
            mlxcel_core::layers::validate_quantization_mode(
                &quant.mode.clone().unwrap_or_else(|| "affine".into()),
            )
            .map_err(|e| format!("DeepSeek-V4.1 quantization: {e}"))?;
        }
        for (name, value) in [
            ("vision_num_layers", self.vision_num_layers),
            ("vision_hidden_size", self.vision_hidden_size),
            ("vision_num_heads", self.vision_num_heads),
            ("vision_intermediate_size", self.vision_intermediate_size),
            ("vision_patch_size", self.vision_patch_size),
            ("vision_downsample_ratio", self.vision_downsample_ratio),
        ] {
            if value == 0 {
                return Err(format!("DeepSeek-V4.1 {name} must be positive"));
            }
        }
        if !self
            .vision_hidden_size
            .is_multiple_of(self.vision_num_heads)
        {
            return Err(format!(
                "vision_hidden_size {} must divide into {} vision heads",
                self.vision_hidden_size, self.vision_num_heads
            ));
        }
        if !(self.vision_rope_theta.is_finite() && self.vision_rope_theta > 0.0) {
            return Err(format!(
                "vision_rope_theta must be > 0, got {}",
                self.vision_rope_theta
            ));
        }
        Ok(())
    }

    /// Vision tower dimensions in the encoder's own config type.
    pub(crate) fn vision_config(
        &self,
    ) -> crate::vision::encoders::deepseek_v41::DeepSeekV41VisionConfig {
        crate::vision::encoders::deepseek_v41::DeepSeekV41VisionConfig {
            num_layers: self.vision_num_layers,
            hidden_size: self.vision_hidden_size,
            num_heads: self.vision_num_heads,
            intermediate_size: self.vision_intermediate_size,
            patch_size: self.vision_patch_size,
            rope_theta: self.vision_rope_theta,
            downsample_ratio: self.vision_downsample_ratio,
        }
    }

    /// Image processor dimensions in the processor's own config type.
    pub(crate) fn image_processor(
        &self,
    ) -> crate::vision::processors::deepseek_v41::DeepSeekV41Processor {
        crate::vision::processors::deepseek_v41::DeepSeekV41Processor {
            patch_size: self.vision_patch_size as i32,
            downsample_ratio: self.vision_downsample_ratio as i32,
            min_pixels: self.vision_min_pixels,
            max_image_tokens: self.vision_max_image_tokens,
            max_wh_ratio: self.vision_max_wh_ratio,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct QuantOverrideV41 {
    group_size: i32,
    bits: i32,
    #[serde(default)]
    mode: Option<String>,
}
