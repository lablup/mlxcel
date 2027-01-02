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

//! NemoChonk (Mistral 5 Nano, `model_type: "mistral_large5"`, issue #4663).
//!
//! A 40-block hybrid text decoder over a three-stream residual: 32 GDP
//! linear-attention mixers ([`gdp`]), 8 sparse multi-query attention mixers
//! ([`attention`]), and dense or 512-expert latent MoE feed-forwards
//! ([`moe`]). There is no positional embedding.
//!
//! ```text
//! s            = [embed(ids)] * 3
//! s1           = write_attn(s, mixer(norm(read_attn(s))))
//! s            = write_ffn(s1, ffn(norm(read_ffn(s1))))                         dense
//! s            = write_ffn(s1, moe(norm(read_ffn(s1)), norm(read_shortcut(s))))  MoE
//! logits       = lm_head(norm(readout(s)))                                       float32
//! ```
//!
//! The MoE's routed branch reads the streams as they were before the mixer
//! wrote to them.
//!
//! Only the oMLX conversion layout loads ([`layout`]). Its image tower and
//! MTP head are dropped.
//!
//! Ported from oMLX's `mistral_large5` patch
//! (https://github.com/jundot/omlx/tree/main/omlx/patches/mistral_large5,
//! Apache-2.0) and mlx-vlm's `mistral5`
//! (https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/mistral5,
//! MIT). See the top-level NOTICE.

mod attention;
mod config;
mod gdp;
mod layout;
mod lm;
mod loader;
mod moe;
mod residual;

pub use config::Mistral5Config;
use config::{Block, FfnKind, LM_HEAD, MixerKind, PREFIX};
use loader::Loader;
use mlxcel_core::cache::LayerState;
use mlxcel_core::generate::{RowSelection, select_rows};
use mlxcel_core::layers::{KVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, astype, dtype};
use residual::{Connection, Norm, Reader};
use std::cell::RefCell;
use std::path::Path;

use super::gated_delta::{GATED_DELTA_SLOTS, HybridLayerCache};
use super::recurrent_batch::{
    recurrent_slots_uniform, split_gated_delta_into_recurrent, stack_gated_delta_from_recurrent,
};

/// Answer to an image sent to a NemoChonk checkpoint. It ships an image tower,
/// so the generic "has no image tower" would be wrong.
pub const IMAGE_REFUSAL: &str = "image input is not supported - hint: this NemoChonk checkpoint has \
an image tower, but mlxcel runs only its text decoder and does not support its image input yet";

enum Mixer {
    Gdp(gdp::Gdp),
    Attention(attention::SparseMqa),
}

enum Ffn {
    None,
    Dense {
        mlp: moe::FeedForward,
        norm: Norm,
        streams: Connection,
    },
    Moe {
        moe: moe::LatentMoe,
        norm: Norm,
        streams: Connection,
        shortcut: Reader,
        shortcut_norm: Norm,
    },
}

struct DecoderBlock {
    mixer: Mixer,
    norm: Norm,
    streams: Connection,
    ffn: Ffn,
}

impl DecoderBlock {
    fn load(l: &Loader<'_>, index: usize, block: Block) -> Result<Self, String> {
        let p = format!("{PREFIX}.layers.{index}");
        let hidden = l.text().hidden_size;
        let attn = format!("{p}.self_attn");
        let mlp = format!("{p}.mlp");
        let ffn_norm = || Norm::load(l, &format!("{p}.post_attention_layernorm"), hidden);
        let ffn_streams = || Connection::load(l, &format!("{p}.ffn_wide_residual"));
        Ok(Self {
            mixer: match block.mixer {
                MixerKind::Gdp => Mixer::Gdp(gdp::Gdp::load(l, &attn)?),
                MixerKind::Attention => Mixer::Attention(attention::SparseMqa::load(l, &attn)?),
            },
            norm: Norm::load(l, &format!("{p}.input_layernorm"), hidden)?,
            streams: Connection::load(l, &format!("{p}.attention_wide_residual"))?,
            ffn: match block.ffn {
                FfnKind::None => Ffn::None,
                FfnKind::Dense => Ffn::Dense {
                    mlp: moe::FeedForward::load(l, &mlp, l.text().intermediate_size)?,
                    norm: ffn_norm()?,
                    streams: ffn_streams()?,
                },
                FfnKind::Moe => Ffn::Moe {
                    moe: moe::LatentMoe::load(l, &mlp)?,
                    norm: ffn_norm()?,
                    streams: ffn_streams()?,
                    shortcut: Reader::load(l, &format!("{mlp}.shortcut_wide_residual"))?,
                    shortcut_norm: Norm::load(l, &format!("{mlp}.shortcut_norm"), hidden)?,
                },
            },
        })
    }

    /// `rows[r]` is this block's state for batch row `r`.
    fn forward(&self, s: &MlxArray, rows: &mut [&mut LayerState]) -> UniquePtr<MlxArray> {
        let x = self.norm.forward(&self.streams.read(s));
        let y = match &self.mixer {
            Mixer::Gdp(gdp) => gdp_rows(gdp, &x, rows),
            Mixer::Attention(attn) => {
                let mut caches: Vec<&mut KVCache> = rows
                    .iter_mut()
                    .map(|row| {
                        row.as_kv_mut()
                            .expect("checked: an attention block's state")
                    })
                    .collect();
                attn.forward(&x, &mut caches)
            }
        };
        let s1 = self.streams.write(s, &y);
        match &self.ffn {
            Ffn::None => s1,
            Ffn::Dense { mlp, norm, streams } => {
                streams.write(&s1, &mlp.forward(&norm.forward(&streams.read(&s1))))
            }
            Ffn::Moe {
                moe,
                norm,
                streams,
                shortcut,
                shortcut_norm,
            } => {
                // `s`, not `s1`: the routed branch skips the mixer's write.
                let routed = shortcut_norm.forward(&shortcut.read(s));
                let x = norm.forward(&streams.read(&s1));
                streams.write(&s1, &moe.forward(&x, &routed))
            }
        }
    }
}

/// A GDP mixer over one row's state, or over several stacked for one step.
fn gdp_rows(gdp: &gdp::Gdp, x: &MlxArray, rows: &mut [&mut LayerState]) -> UniquePtr<MlxArray> {
    if let [row] = rows {
        return row
            .with_gated_delta_mut(|cache| gdp.forward(x, cache))
            .expect("checked: a GDP block's state");
    }
    let mut states: Vec<_> = rows
        .iter_mut()
        .map(|row| {
            row.as_recurrent_mut()
                .expect("checked: a GDP block's state")
        })
        .collect();
    let mut stacked =
        stack_gated_delta_from_recurrent(&states.iter().map(|s| &**s).collect::<Vec<_>>())
            .expect("checked: uniform GDP rows");
    let out = gdp.forward(x, &mut stacked);
    split_gated_delta_into_recurrent(&stacked, &mut states);
    out
}

pub struct Mistral5Model {
    embed_tokens: UnifiedEmbedding,
    blocks: Vec<DecoderBlock>,
    readout: Reader,
    norm: Norm,
    /// Scales, biases or dense weight in float32, for float32 logits.
    lm_head: UnifiedLinear,
    streams: usize,
    eos_token_ids: Vec<i32>,
    /// State of the single-sequence calls that pass none.
    fallback: RefCell<Vec<LayerState>>,
}

impl Mistral5Model {
    pub fn load<P: AsRef<Path>>(dir: P) -> Result<(Self, Mistral5Config), String> {
        let dir = dir.as_ref();
        let raw = std::fs::read(dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let raw: serde_json::Value =
            serde_json::from_slice(&crate::models::sanitize_config_json_bytes(&raw))
                .map_err(|e| format!("config.json: {e}"))?;
        layout::check(&raw, |fragment| {
            mlxcel_core::weights::dir_has_tensor_name(dir, |name| name.contains(fragment))
        })?;
        let config: Mistral5Config =
            serde_json::from_value(raw).map_err(|e| format!("NemoChonk config.json: {e}"))?;
        config.text_config.validate()?;
        let mut weights = super::load_text_weights(dir, None)?;
        let mut model = Self::from_weights(&mut weights, &config)?;
        let from_dir = crate::loading::read_eos_token_ids(dir);
        if !from_dir.is_empty() {
            model.eos_token_ids = from_dir;
        }
        Ok((model, config))
    }

    pub fn from_weights(weights: &mut WeightMap, config: &Mistral5Config) -> Result<Self, String> {
        let blocks = config.text_config.validate()?;
        drop_unused(weights);
        let l = Loader { weights, config };
        let c = l.text();
        let embed = format!("{PREFIX}.embed_tokens");
        let (group, bits, mode) = config.quant(&embed)?;
        if mode != "affine" {
            return Err(format!("{embed}: unsupported quantization mode {mode:?}"));
        }
        let embed_tokens = UnifiedEmbedding::from_weights(weights, &embed, group, bits)?;
        super::gpt2::validate_embedding_table(
            &embed_tokens,
            &embed,
            c.vocab_size,
            "vocab_size",
            c.hidden_size,
            "hidden_size",
        )?;
        // bf16 with float32 operands resolves to bf16 on CUDA, so casting the
        // hidden state alone would leave the logits in bf16.
        let head =
            crate::audio::f32_weights::promoted_subset(weights, &format!("{LM_HEAD}."), |_| true);
        let lm_head = loader::linear_from(&head, config, LM_HEAD, c.hidden_size, c.vocab_size)?;
        let blocks = blocks
            .into_iter()
            .enumerate()
            .map(|(i, block)| DecoderBlock::load(&l, i, block))
            .collect::<Result<Vec<_>, _>>()?;
        let model = Self {
            embed_tokens,
            readout: Reader::load(&l, &format!("{PREFIX}.wide_residual_readout"))?,
            norm: Norm::load(&l, &format!("{PREFIX}.norm"), c.hidden_size)?,
            lm_head,
            streams: c.num_residual_streams,
            eos_token_ids: match &c.eos_token_id {
                None => vec![2],
                Some(super::llama3::EosTokenId::Single(v)) => vec![*v],
                Some(super::llama3::EosTokenId::Multiple(v)) => v.clone(),
            },
            blocks,
            fallback: RefCell::new(Vec::new()),
        };
        *model.fallback.borrow_mut() = model.fresh_state();
        Ok(model)
    }

    fn fresh_state(&self) -> Vec<LayerState> {
        self.blocks
            .iter()
            .map(|block| match block.mixer {
                Mixer::Gdp(_) => super::gated_delta::fresh_gated_delta_layer_state(),
                Mixer::Attention(_) => LayerState::Kv(KVCache::new()),
            })
            .collect()
    }

    fn check_state(&self, state: &[LayerState]) -> Result<(), String> {
        for (i, (layer, block)) in state.iter().zip(&self.blocks).enumerate() {
            let ok = match block.mixer {
                Mixer::Gdp(_) => layer.as_recurrent().is_some(),
                Mixer::Attention(_) => layer.as_kv().is_some(),
            };
            if !ok {
                return Err(format!("NemoChonk: block {i} got another kind of state"));
            }
        }
        Ok(())
    }

    /// Whether every GDP block's rows stack into one state.
    fn rows_stack(&self, rows: &[&mut [LayerState]]) -> bool {
        self.blocks.iter().enumerate().all(|(i, block)| {
            matches!(block.mixer, Mixer::Attention(_))
                || recurrent_slots_uniform(
                    &rows
                        .iter()
                        .filter_map(|row| row[i].as_recurrent())
                        .collect::<Vec<_>>(),
                    &GATED_DELTA_SLOTS,
                )
        })
    }

    /// The decoder over `input_ids` (or `embeddings` in their place), one
    /// state per batch row, with float32 logits for the `keep` positions.
    fn run(
        &self,
        input_ids: &MlxArray,
        embeddings: Option<&MlxArray>,
        rows: &mut [&mut [LayerState]],
        keep: RowSelection<'_>,
    ) -> UniquePtr<MlxArray> {
        let h = match embeddings {
            Some(h) => mlxcel_core::copy(h),
            None => self.embed_tokens.forward(input_ids),
        };
        let mut s = residual::expand(&h, self.streams);
        for (i, block) in self.blocks.iter().enumerate() {
            let mut layer: Vec<&mut LayerState> = rows.iter_mut().map(|row| &mut row[i]).collect();
            s = block.forward(&s, &mut layer);
        }
        let h = select_rows(self.readout.read(&s), keep);
        self.lm_head
            .forward(&astype(&self.norm.forward(&h), dtype::FLOAT32))
    }
}

/// Release the tensors this decoder does not use, unread, with one log line.
fn drop_unused(weights: &mut WeightMap) {
    let before = weights.len();
    weights.retain(|name, _| {
        name.starts_with(&format!("{PREFIX}.")) || name.starts_with(&format!("{LM_HEAD}."))
    });
    let dropped = before - weights.len();
    if dropped > 0 {
        tracing::info!(
            "[Mistral5] ignoring {dropped} image-tower and MTP tensors; mlxcel runs the text \
             decoder only"
        );
    }
}

#[cfg(test)]
#[path = "mistral5/tests.rs"]
mod tests;
