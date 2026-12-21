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

//! Granite for Docling coarse-route inference. Derived from mlx-vlm's
//! granite_docling/granite_docling.py and language.py (MIT).
use super::feature_cache::{
    CacheKey, DeepStackFeatures, VisionFeatureCache, hash_with_grid_layout, image_hash_from_pixels,
};
use super::granite_docling_tower::GraniteDoclingTower;
use super::merge::InputEmbeddings;
use super::processors::granite_docling::GraniteDoclingProcessor;
use crate::models::GraniteModel;
use crate::server::prompt_cache::CacheSaltSeed;
use mlxcel_core as mx;
use mx::generate::{BatchedDecodeKind, LanguageModel};
use mx::layers::KVCache;
use mx::{MlxArray, UniquePtr};
use std::sync::Mutex;

pub struct GraniteDoclingVlModel {
    pub text_model: GraniteModel,
    pub vision_tower: GraniteDoclingTower,
    pub processor: GraniteDoclingProcessor,
    pub image_token_id: i32,
    pub hidden_size: i32,
    pub eos_token_ids: Vec<i32>,
}

impl GraniteDoclingVlModel {
    /// Encode each page independently, keeping the cache separate from the
    /// request-specific scatter positions. Pixels are all real tiles, not padding.
    pub fn get_input_embeddings_with_cache(
        &self,
        input_ids: &MlxArray,
        pages: &[UniquePtr<MlxArray>],
        cache: Option<&Mutex<VisionFeatureCache<DeepStackFeatures>>>,
        cache_salt_seed: Option<CacheSaltSeed>,
    ) -> Result<InputEmbeddings, String> {
        if pages.is_empty() {
            return Err("Granite Docling requires at least one page".into());
        }
        let mut encoded = Vec::with_capacity(pages.len());
        for page in pages {
            let entry = cached_page(page, cache, cache_salt_seed, || {
                self.vision_tower.forward(page)
            })?;
            encoded.push(entry);
        }
        let embeds = self.text_model.input_embeddings(input_ids);
        pack_features(input_ids, &embeds, self.image_token_id, &encoded)
    }
}

fn project(
    model: &GraniteModel,
    width: i32,
    embeds: &MlxArray,
    caches: &mut [KVCache],
    mask: Option<&MlxArray>,
    row: Option<usize>,
) -> UniquePtr<MlxArray> {
    let shape = mx::array_shape(embeds);
    let mut streams = (0..shape[2] / width).map(|i| {
        mx::slice(
            embeds,
            &[0, 0, i * width],
            &[shape[0], shape[1], (i + 1) * width],
        )
    });
    let main = streams.next().expect("Docling embedding stream");
    model.forward_with_embeddings_and_deepstack(
        &main,
        &streams.collect::<Vec<_>>(),
        caches,
        mask,
        row,
    )
}
fn cached_page(
    page: &MlxArray,
    cache: Option<&Mutex<VisionFeatureCache<DeepStackFeatures>>>,
    cache_salt_seed: Option<CacheSaltSeed>,
    encode: impl FnOnce() -> Result<DeepStackFeatures, String>,
) -> Result<DeepStackFeatures, String> {
    let Some(cache) = cache else {
        return encode();
    };
    // The model-local cache keys processed pixels and the connector route
    // (0 = coarse), never a request's prompt-dependent scatter positions.
    // A salted request keys under its `cache_salt` seed (issue #4155).
    let key = CacheKey::from_hash(hash_with_grid_layout(
        &image_hash_from_pixels(page),
        &[(0, mx::array_shape(page)[0], 0)],
    ))
    .salted(cache_salt_seed);
    if let Some(hit) = cache.lock().ok().and_then(|mut c| c.get(&key)) {
        return Ok(hit);
    }
    let entry = encode()?;
    mx::eval(&entry.hidden_states);
    for tap in &entry.deepstack {
        mx::eval(tap);
    }
    if let Ok(mut c) = cache.lock() {
        c.put(key, &entry);
    }
    Ok(entry)
}

/// Carry all branches inside the ordinary [batch, sequence, channels] prefill
/// payload. The scheduler can slice, pad, or interleave chunks without mutable
/// state on the model; decode never sees branches from the previous request.
fn pack_features(
    ids: &MlxArray,
    embeds: &MlxArray,
    image_id: i32,
    pages: &[DeepStackFeatures],
) -> Result<InputEmbeddings, String> {
    let shape = mx::array_shape(embeds);
    let hidden = shape[2];
    let taps = pages[0].deepstack.len();
    let mut packed = Vec::with_capacity(pages.len());
    let mut count = 0;
    for page in pages {
        let dims = mx::array_shape(&page.hidden_states);
        if dims.len() != 2 || dims[1] != hidden || dims[0] == 0 || page.deepstack.len() != taps {
            return Err(format!("invalid Docling image feature shape: {dims:?}"));
        }
        let mut streams = vec![page.hidden_states.as_ref().unwrap()];
        for tap in &page.deepstack {
            if mx::array_shape(tap) != dims {
                return Err("Docling tap shape differs from image features".into());
            }
            streams.push(tap.as_ref().unwrap());
        }
        packed.push(mx::concatenate_many(&streams, 1));
        count += dims[0];
    }
    let image_mask = mx::equal(ids, &mx::from_slice_i32(&[image_id], &[1]));
    let mask_i32 = mx::astype(&image_mask, mx::dtype::INT32);
    let slots = mx::item_i32(&mx::sum_all(&mask_i32));
    if slots != count {
        return Err(format!(
            "Granite Docling prompt has {slots} image tokens but the tower returned {count} features"
        ));
    }

    // Gather rows, rather than materializing a separate integer scatter index
    // for every hidden channel and every tap in a large document.
    let indices = mx::cumsum(&mx::flatten(&mask_i32), 0, false, true);
    let indices = mx::maximum(
        &mx::subtract(&indices, &mx::from_slice_i32(&[1], &[1])),
        &mx::from_slice_i32(&[0], &[1]),
    );
    let features = mx::concatenate_many(
        &packed
            .iter()
            .map(|p| p.as_ref().unwrap())
            .collect::<Vec<_>>(),
        0,
    );
    let width = hidden * (1 + taps as i32);
    let gathered = mx::reshape(
        &mx::take(&features, &indices, 0),
        &[shape[0], shape[1], width],
    );
    let dtype = mx::array_dtype(embeds);
    let text = if taps == 0 {
        mx::copy(embeds)
    } else {
        mx::concatenate(
            embeds,
            &mx::zeros(&[shape[0], shape[1], width - hidden], dtype),
            2,
        )
    };
    Ok(InputEmbeddings {
        inputs_embeds: mx::where_cond(
            &mx::expand_dims(&image_mask, -1),
            &mx::astype(&gathered, dtype),
            &text,
        ),
        attention_mask_4d: None,
    })
}

impl LanguageModel for GraniteDoclingVlModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        self.text_model.batched_decode_kind()
    }
    fn forward(
        &self,
        ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward(ids, caches, mask)
    }
    fn forward_with_embeddings(
        &self,
        ids: &MlxArray,
        embeds: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match embeds {
            Some(e) => project(&self.text_model, self.hidden_size, e, caches, mask, None),
            None => self.forward(ids, caches, mask),
        }
    }
    fn last_row_logits(
        &self,
        ids: &MlxArray,
        embeds: Option<&MlxArray>,
        seq: Option<mx::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        match embeds {
            Some(e) => Some(project(
                &self.text_model,
                self.hidden_size,
                e,
                caches,
                mask,
                Some(row),
            )),
            None => self
                .text_model
                .last_row_logits(ids, None, seq, caches, mask, row),
        }
    }
    fn make_caches(&self) -> Vec<KVCache> {
        self.text_model.make_caches()
    }
    fn num_layers(&self) -> usize {
        self.text_model.num_layers()
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
    fn embed_tokens(&self, ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        self.text_model.embed_tokens(ids)
    }
    fn forward_batched(
        &self,
        ids: &MlxArray,
        caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward_batched(ids, caches, mask)
    }
}

#[cfg(test)]
#[path = "granite_docling_tests.rs"]
mod tests;
