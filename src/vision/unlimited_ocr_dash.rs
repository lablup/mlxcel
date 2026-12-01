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

//! Unlimited-OCR-2 per-sequence page routing and rotary coordinates.

use crate::models::gpt_oss_common::{YarnRopeParams, yarn_rope_freqs};
use mlxcel_core::{self as mx, MlxArray, UniquePtr, dtype};
use serde_json::Value;

type Array = UniquePtr<MlxArray>;

#[derive(Debug, Clone)]
pub(crate) struct DashParams {
    pub block_size: i32,
    pub local_blocks: i32,
    pub index_dim: i32,
    pub topk: i32,
    pub topm: i32,
    pub sigma: f32,
    pub idx_scale: Vec<f32>,
    pub floor: Vec<f32>,
    pub image_only: bool,
    pub image_token_id: i32,
    pub page_token_id: i32,
    per_page_image_tokens: i32,
    page2d: bool,
    rope_page_mod: i32,
    inv_tok: Vec<f32>,
    inv_page: Vec<f32>,
    inv_linear: Vec<f32>,
    attention_factor: f32,
}

impl DashParams {
    pub(crate) fn local_window(&self) -> i32 {
        self.local_blocks * self.block_size
    }
}

// Context candidates are [L, ceil(total / block_size)], None = all allowed.
// cos/sin are [1, 1, L, head_dim] in the model activation dtype.
pub(crate) struct DashContext {
    pub cos: Array,
    pub sin: Array,
    pub offset: i32,
    pub length: i32,
    pub candidates: Option<Array>,
}

pub(crate) struct DashState {
    rope: DashRope,
    prompt: PromptPages,
    page: Array,
    tok: Array,
    markers: Array,
}

fn sparse_config(config: &Value) -> &Value {
    config
        .get("sparse_attention_config")
        .or_else(|| config.pointer("/language_config/sparse_attention_config"))
        .unwrap_or(config)
}

pub(crate) fn is_dash_config(config: &Value) -> bool {
    let sp = sparse_config(config);
    sp["training_stage"] == "dash" && sp["use_sparse_attention"] == true
}

impl DashParams {
    pub(crate) fn from_config(
        config: &Value,
        num_layers: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        let sp = sparse_config(config);
        if !sp["dash_stage0"]
            .as_str()
            .unwrap_or("indexer")
            .eq_ignore_ascii_case("head_cls")
        {
            return Err(format!(
                "unsupported dash_stage0={} (expected head_cls)",
                sp["dash_stage0"]
            ));
        }
        let integer = |key: &str, default: i32| -> Result<i32, String> {
            match sp.get(key) {
                Some(value) if !value.is_null() => value
                    .as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| format!("invalid {key}: {value}")),
                _ => Ok(default),
            }
        };
        let number = |key: &str, default: f32| sp[key].as_f64().map_or(default, |v| v as f32);
        let index_dim = integer("sparse_index_dim", head_dim as i32)?;
        if head_dim == 0 || !head_dim.is_multiple_of(2) || index_dim != head_dim as i32 {
            return Err("DASH sparse_index_dim must equal the even attention head dimension for shared RoPE".into());
        }
        let block_size = integer("sparse_block_size", 128)?;
        let local_blocks = integer("sparse_local_block", 1)?.max(1);
        let topk = integer("dash_topk_blocks", 12)?;
        let sigma = number("dash_sigma", 1.0);
        if block_size <= 0
            || topk <= 0
            || sigma <= 0.0
            || block_size.checked_mul(local_blocks).is_none()
        {
            return Err("invalid DASH block size, top-k, local window or sigma".into());
        }
        let mut idx_scale = Vec::with_capacity(num_layers);
        let mut floor = Vec::with_capacity(num_layers);
        let frequency = sp["sparse_attention_freq"]
            .as_array()
            .filter(|v| !v.is_empty());
        let mut slot = 0;
        for layer in 0..num_layers {
            let per_layer = |key: &str, default: f32| {
                sp[key]
                    .get(slot)
                    .and_then(Value::as_f64)
                    .map_or(default, |v| v as f32)
            };
            idx_scale.push(
                per_layer("dash_scale_per_layer", number("dash_scaling_factor", 2.0))
                    / (index_dim as f32).sqrt(),
            );
            let prior_floor = per_layer("dash_floor_per_layer", number("dash_prior_floor", 0.01));
            if prior_floor <= 0.0 {
                return Err("DASH prior floor must be positive".into());
            }
            floor.push(prior_floor);
            if frequency.is_none_or(|freq| freq.get(layer).is_some_and(|v| *v != 0 && *v != false))
            {
                slot += 1;
            }
        }

        let page2d = sp["sparse_main_rope_mode"]
            .as_str()
            .is_some_and(|mode| mode.eq_ignore_ascii_case("page2d"));
        let half = head_dim / 2;
        let pairs = if page2d {
            integer("sparse_rope_page_pairs", 8)?
        } else {
            0
        };
        if !(0..=half as i32).contains(&pairs) {
            return Err("invalid sparse_rope_page_pairs for attention head dimension".into());
        }
        let pairs = pairs as usize;
        let token_pairs = half - pairs;
        let tok_dim = if sp["sparse_main_rope_tok_freq_mode"] == "resample" {
            token_pairs
        } else {
            half
        };
        let frequencies = |count: usize, dim: usize, theta: f32| {
            (0..count)
                .map(|i| theta.powf(-(i as f32) / dim as f32))
                .collect::<Vec<_>>()
        };
        let inv_tok = frequencies(
            token_pairs,
            tok_dim,
            number("sparse_rope_tok_theta", 10000.0),
        );
        let inv_page = frequencies(pairs, pairs, number("sparse_rope_page_theta", 256.0));

        let text = |key: &str| {
            config["language_config"]
                .get(key)
                .or_else(|| config.get(key))
                .unwrap_or(&Value::Null)
        };
        let base = text("rope_theta").as_f64().unwrap_or(10000.0) as f32;
        let scaling = text("rope_scaling");
        let (inv_linear, attention_factor) = if scaling.get("rope_type").unwrap_or(&scaling["type"])
            == "yarn"
        {
            let factor = scaling["factor"].as_f64().unwrap_or(1.0) as f32;
            let (wavelengths, _) = yarn_rope_freqs(&YarnRopeParams {
                dims: head_dim,
                base,
                factor,
                original_max_position_embeddings: scaling["original_max_position_embeddings"]
                    .as_f64()
                    .or_else(|| text("max_position_embeddings").as_f64())
                    .unwrap_or(32768.0) as f32,
                beta_fast: scaling["beta_fast"].as_f64().unwrap_or(32.0) as f32,
                beta_slow: scaling["beta_slow"].as_f64().unwrap_or(1.0) as f32,
                mscale: 1.0,
                mscale_all_dim: 0.0,
                truncate: true,
            });
            let amplitude = scaling["attention_factor"]
                .as_f64()
                .map_or_else(|| 1.0 + 0.1 * factor.max(1.0).ln(), |v| v as f32);
            (wavelengths.into_iter().map(f32::recip).collect(), amplitude)
        } else {
            (frequencies(half, half, base), 1.0)
        };
        Ok(Self {
            block_size,
            local_blocks,
            index_dim,
            topk,
            topm: 16,
            sigma,
            idx_scale,
            floor,
            image_only: sp["dash_image_only"].as_bool().unwrap_or(true),
            image_token_id: integer("image_token_id", 128815)?,
            page_token_id: integer("page_token_id", -1)?,
            per_page_image_tokens: integer("per_page_image_tokens", 273)?.max(1),
            page2d,
            rope_page_mod: integer("sparse_rope_page_mod", 0)?,
            inv_tok,
            inv_page,
            inv_linear,
            attention_factor,
        })
    }
}

fn vector(data: &[i32]) -> Array {
    mx::from_slice_i32(data, &[data.len() as i32])
}

fn int(value: i32) -> Array {
    mx::from_slice_i32(&[value], &[])
}

struct BlockPages {
    min: Array,
    max: Array,
}

impl BlockPages {
    fn new(pages: &[i32], block_size: usize) -> Self {
        let bounds = pages.chunks(block_size).map(|block| {
            let min = block
                .iter()
                .filter(|&&p| p >= 0)
                .min()
                .copied()
                .unwrap_or(-1);
            let max = *block.iter().max().unwrap();
            (min, max)
        });
        let (min, max): (Vec<_>, Vec<_>) = bounds.unzip();
        Self {
            min: vector(&min),
            max: vector(&max),
        }
    }

    /// A negative query page, or one without any matching image block, opens the row.
    fn candidates(&self, query: &MlxArray, blocks: i32) -> Array {
        let qp = mx::reshape(query, &[-1, 1]);
        let valid = mx::greater_equal(&self.min, &int(0));
        let same = mx::logical_and(
            &valid,
            &mx::logical_and(
                &mx::less_equal(&self.min, &qp),
                &mx::greater_equal(&self.max, &qp),
            ),
        );
        let open = mx::logical_not(&mx::any_axis(&same, -1, true));
        let extra = blocks - mx::array_shape(&self.min)[0];
        let same = if extra > 0 {
            mx::pad(&same, &[0, 0, 0, extra], 0.0)
        } else {
            same
        };
        mx::logical_or(&same, &open)
    }
}

struct PromptPages {
    length: i32,
    coords: Option<(Vec<i32>, Vec<i32>)>, // (token offset, page)
    pf_cnt: Array,
    query_pages: Vec<i32>,
    prefill_blocks: BlockPages,
    decode_blocks: BlockPages,
    page_aware: bool,
    prompt_pages: i32,
    marker_count: i32,
}

impl PromptPages {
    fn new(ids: &[i32], p: &DashParams) -> Self {
        let last_image = ids.iter().rposition(|&id| id == p.image_token_id);
        let prompt_pages = last_image.map_or(0, |end| {
            ids[..=end]
                .iter()
                .filter(|&&id| id == p.page_token_id)
                .count() as i32
        });
        let marker_mode = prompt_pages > 0;
        let mut coords = (marker_mode && p.page2d)
            .then(|| (Vec::with_capacity(ids.len()), Vec::with_capacity(ids.len())));
        let mut counts = Vec::<i32>::new();
        let mut pf_cnt = Vec::<i32>::new();
        let mut query_pages = Vec::with_capacity(ids.len());
        let mut image_pages = Vec::with_capacity(ids.len());
        let mut decode_pages = Vec::with_capacity(ids.len());
        let mut images = 0;
        let mut markers = 0;
        for (i, &id) in ids.iter().enumerate() {
            markers += i32::from(id == p.page_token_id);
            let prefill = last_image.is_some_and(|end| i <= end);
            let page = if prefill {
                markers
            } else {
                markers - prompt_pages
            };
            query_pages.push((page - 1).max(-1));
            if id == p.image_token_id {
                let counted = images / p.per_page_image_tokens;
                image_pages.push(if marker_mode { markers - 1 } else { counted });
                decode_pages.push(if markers > 0 { markers - 1 } else { counted });
                images += 1;
            } else {
                image_pages.push(-1);
                decode_pages.push(-1);
            }
            if let Some((tok, pg)) = &mut coords {
                let slot = page as usize;
                if slot >= counts.len() {
                    counts.resize(slot + 1, 0);
                    pf_cnt.resize(slot + 1, 0);
                }
                tok.push(counts[slot]);
                pg.push(page);
                counts[slot] += 1;
                pf_cnt[slot] += i32::from(prefill);
            }
        }
        let page_aware = images > 0 && query_pages.iter().any(|&v| v >= 0);
        Self {
            length: ids.len() as i32,
            coords,
            pf_cnt: vector(&pf_cnt),
            query_pages,
            prefill_blocks: BlockPages::new(&image_pages, p.block_size as usize),
            decode_blocks: BlockPages::new(&decode_pages, p.block_size as usize),
            page_aware,
            prompt_pages,
            marker_count: markers,
        }
    }
}

struct DashRope {
    inv_tok: Array,
    inv_page: Array,
    inv_linear: Array,
}

impl DashRope {
    fn new(p: &DashParams) -> Self {
        let freqs = |v: &[f32]| mx::from_slice_f32(v, &[v.len() as i32]);
        Self {
            inv_tok: freqs(&p.inv_tok),
            inv_page: freqs(&p.inv_page),
            inv_linear: freqs(&p.inv_linear),
        }
    }

    fn angles(positions: &MlxArray, freqs: &MlxArray) -> Array {
        mx::multiply(
            &mx::reshape(&mx::astype(positions, dtype::FLOAT32), &[-1, 1]),
            freqs,
        )
    }

    fn cos_sin(angles: &MlxArray, amplitude: f32, dtype: i32) -> (Array, Array) {
        let angles = mx::expand_dims_multi(&mx::concatenate(angles, angles, -1), &[0, 1]);
        let cast = |a: Array| {
            if amplitude == 1.0 {
                mx::astype(&a, dtype)
            } else {
                mx::astype(&mx::multiply_scalar(&a, amplitude), dtype)
            }
        };
        (cast(mx::cos(&angles)), cast(mx::sin(&angles)))
    }

    fn linear(&self, positions: &MlxArray, p: &DashParams, dtype: i32) -> (Array, Array) {
        Self::cos_sin(
            &Self::angles(positions, &self.inv_linear),
            p.attention_factor,
            dtype,
        )
    }

    fn page2d(
        &self,
        tok: &MlxArray,
        page: &MlxArray,
        p: &DashParams,
        dtype: i32,
    ) -> (Array, Array) {
        let parity = if p.rope_page_mod > 0 {
            mx::remainder(page, &int(p.rope_page_mod))
        } else {
            mx::copy(page)
        };
        let angles = mx::concatenate(
            &Self::angles(tok, &self.inv_tok),
            &Self::angles(&parity, &self.inv_page),
            -1,
        );
        Self::cos_sin(&angles, 1.0, dtype)
    }
}

pub(crate) fn apply_rope(x: &MlxArray, ctx: &DashContext) -> Array {
    let dim = *mx::array_shape(x)
        .last()
        .expect("RoPE input has a head dimension");
    let left = mx::utils::slice_axis(x, -1, 0, dim / 2);
    let right = mx::utils::slice_axis(x, -1, dim / 2, dim);
    let rotated = mx::concatenate(&mx::negative(&right), &left, -1);
    mx::add(
        &mx::multiply(x, &ctx.cos),
        &mx::multiply(&rotated, &ctx.sin),
    )
}

impl DashState {
    pub(crate) fn new(ids: &[i32], p: &DashParams) -> Self {
        let prompt = PromptPages::new(ids, p);
        let (tok, page) = prompt
            .coords
            .as_ref()
            .map_or((0, 0), |(t, g)| (*t.last().unwrap(), *g.last().unwrap()));
        Self {
            page: int(page),
            tok: int(tok),
            markers: int(prompt.marker_count),
            rope: DashRope::new(p),
            prompt,
        }
    }

    pub(crate) fn build_context(
        &mut self,
        p: &DashParams,
        input_ids: &MlxArray,
        offset: i32,
        dtype: i32,
    ) -> DashContext {
        let length = *mx::array_shape(input_ids)
            .last()
            .expect("prompt ids have a sequence dimension");
        let total = offset + length;
        let blocks = (total - 1) / p.block_size + 1;
        let decode = offset != 0;
        let ((cos, sin), candidates) = if !decode {
            assert_eq!(
                length, self.prompt.length,
                "DASH requires the full prompt at prefill"
            );
            let rope = match &self.prompt.coords {
                Some((tok, page)) => self.rope.page2d(&vector(tok), &vector(page), p, dtype),
                None => self.rope.linear(&mx::arange_i32(0, length, 1), p, dtype),
            };
            let candidates = self.prompt.page_aware.then(|| {
                self.prompt
                    .prefill_blocks
                    .candidates(&vector(&self.prompt.query_pages), blocks)
            });
            (rope, candidates)
        } else {
            assert_eq!(length, 1, "DASH only supports single-token decode");
            let token = mx::reshape(input_ids, &[]);
            let is_page = mx::equal(&token, &int(p.page_token_id));
            self.markers = mx::add(&self.markers, &mx::astype(&is_page, dtype::INT32));
            let rope = if self.prompt.coords.is_some() {
                let last_page = mx::array_shape(&self.prompt.pf_cnt)[0] - 1;
                let next = mx::minimum(&mx::add(&self.page, &int(1)), &int(last_page));
                self.page = mx::where_cond(&is_page, &next, &self.page);
                let restart = mx::take(&self.prompt.pf_cnt, &self.page, 0);
                self.tok = mx::where_cond(&is_page, &restart, &mx::add(&self.tok, &int(1)));
                self.rope.page2d(&self.tok, &self.page, p, dtype)
            } else {
                self.rope.linear(&int(offset), p, dtype)
            };
            let candidates = p.image_only.then(|| {
                let query = mx::subtract(&self.markers, &int(self.prompt.prompt_pages + 1));
                self.prompt.decode_blocks.candidates(&query, blocks)
            });
            (rope, candidates)
        };
        DashContext {
            cos,
            sin,
            offset,
            length,
            candidates,
        }
    }
}

#[cfg(test)]
#[path = "unlimited_ocr_dash_tests.rs"]
mod tests;
