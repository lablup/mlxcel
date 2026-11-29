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

//! Lille 130M `config.json` parsing and validation.

use serde::Deserialize;

/// Lille 130M `config.json`. Every optional key defaults to the base model
/// value from the upstream reference (`n_embd` 768, 12 heads, 12 layers).
/// The published instruct checkpoints override most of them
/// (640 / 10 / 2 / 24 / 32768 / 512).
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_n_embd")]
    pub n_embd: usize,
    #[serde(default = "default_n_head")]
    pub n_head: usize,
    #[serde(default = "default_n_kv_heads")]
    pub n_kv_heads: usize,
    #[serde(default = "default_n_layer")]
    pub n_layer: usize,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    /// The maximum context length. Lille names it `block_size`; the
    /// context-window limit reads it through
    /// `loading::context_window_from_config`, gated on the model type.
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    /// Used as the RMSNorm epsilon, not a LayerNorm one.
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Lille always ties the output head to the embedding table. A config
    /// that says otherwise is rejected rather than served with wrong logits.
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

/// `eos_token_id` may be a single int or a list of ints.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i32),
    Multiple(Vec<i32>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_model_type() -> String {
    "lille-130m".to_string()
}
fn default_n_embd() -> usize {
    768
}
fn default_n_head() -> usize {
    12
}
fn default_n_kv_heads() -> usize {
    12
}
fn default_n_layer() -> usize {
    12
}
fn default_vocab_size() -> usize {
    50304
}
fn default_block_size() -> usize {
    2048
}
fn default_layer_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_true() -> bool {
    true
}

/// Upper bounds on architecture scalars read from an untrusted `config.json`.
/// Orders of magnitude above the published sizes.
const MAX_N_EMBD: usize = 1 << 16;
const MAX_LAYERS: usize = 1024;
const MAX_HEADS: usize = 1024;
const MAX_VOCAB: usize = 1 << 22;

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head.max(1)
    }

    /// The SwiGLU width, which the config does not store:
    /// `256 * round(int(8 * n_embd / 3) / 256)` with Python's `round`
    /// (ties to even). 640 gives 1792 and 768 gives 2048.
    pub fn mlp_hidden(&self) -> usize {
        let base = (8 * self.n_embd) / 3;
        let steps = (base as f64 / 256.0).round_ties_even() as usize;
        256 * steps
    }

    /// Stop ids from `config.json`; empty when it declares none, in which case
    /// the tokenizer's EOS applies.
    pub fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(EosTokenId::Single(id)) => vec![*id],
            Some(EosTokenId::Multiple(ids)) => ids.clone(),
            None => Vec::new(),
        }
    }

    /// Reject impossible scalars before any of them sizes an allocation,
    /// indexes a table, or divides.
    pub fn validate(&self) -> Result<(), String> {
        let bounded = |name: &str, v: usize, max: usize| {
            if v == 0 || v > max {
                Err(format!(
                    "lille-130m config: {name} = {v} is outside 1..={max}"
                ))
            } else {
                Ok(())
            }
        };
        bounded("n_embd", self.n_embd, MAX_N_EMBD)?;
        bounded("n_layer", self.n_layer, MAX_LAYERS)?;
        bounded("n_head", self.n_head, MAX_HEADS)?;
        bounded("n_kv_heads", self.n_kv_heads, MAX_HEADS)?;
        bounded("vocab_size", self.vocab_size, MAX_VOCAB)?;
        if !self.n_embd.is_multiple_of(self.n_head) {
            return Err(format!(
                "lille-130m config: n_embd {} is not divisible by n_head {}",
                self.n_embd, self.n_head
            ));
        }
        if !self.n_head.is_multiple_of(self.n_kv_heads) {
            return Err(format!(
                "lille-130m config: n_head {} is not a multiple of n_kv_heads {}",
                self.n_head, self.n_kv_heads
            ));
        }
        let head_dim = self.head_dim();
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(format!(
                "lille-130m config: head_dim {head_dim} must be even and at least 2 for RoPE"
            ));
        }
        if !self.tie_word_embeddings {
            return Err(
                "lille-130m config: tie_word_embeddings = false is not supported (the output head is always the tied embedding table)"
                    .to_string(),
            );
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(format!(
                "lille-130m config: rope_theta {} must be finite and positive",
                self.rope_theta
            ));
        }
        if !(self.layer_norm_eps.is_finite() && self.layer_norm_eps > 0.0) {
            return Err(format!(
                "lille-130m config: layer_norm_eps {} must be finite and positive",
                self.layer_norm_eps
            ));
        }
        if let Some(q) = &self.quantization
            && !((1..=32).contains(&q.bits) && q.group_size > 0)
        {
            return Err(format!(
                "lille-130m config: quantization bits {} / group_size {} out of range",
                q.bits, q.group_size
            ));
        }
        Ok(())
    }
}
