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

//! Granite Embedding Vision R2
//! (`model_type: modernvbertr2_granite_naflex_qformer`,
//! `ibm-granite/granite-embedding-748m-vision-r2`): a text and document-image
//! retrieval embedder served through `/v1/embeddings`.
//!
//! A SigLIP2 NaFlex vision tower (27 layers, the LFM2-VL packed-patch tower,
//! [`Lfm2VlVisionTower`]) encodes each image at its own aspect-preserving
//! patch grid; the window Q-Former connector
//! ([`GraniteEmbeddingConnector`]) compresses it 2x per side (`downsample_rate`
//! `2/4`) and projects it to the text width, with a newline vector after
//! every row when `use_image_newline` is set; those rows
//! replace the `<image>` tokens of the prompt, and a bidirectional ModernBERT
//! ([`ModernBertEncoder`], 22 layers) encodes the sequence. Text inputs run
//! the ModernBERT alone.
//!
//! The vector served is upstream's single-vector output: the `[CLS]` (first)
//! token of the final hidden state, L2-normalized by the engine, 768
//! dimensions (Sentence Transformers `1_Pooling` `cls` then `5_Normalize`).
//! The checkpoint's late-interaction head (`2_Dense`, 128-dimension token
//! vectors scored with MaxSim) is not served; mlx-vlm's `/v1/embeddings`
//! returns the same single vectors.
//!
//! # Layout notes
//!
//! - Token ids at or above `text_config.vocab_size` (262152) index a separate
//!   40-row `additional_embedding` table (the `<image>`, `<global-img>` and
//!   row/column markers). Upstream stores it under
//!   `text_model.embeddings.tok_embeddings.additional_embedding`; mlx-vlm
//!   conversions move it to `additional_embedding`. Both are read.
//! - `text_config.rope_parameters` carries the thetas (150000 on global
//!   layers, 160000 on sliding ones); they are lifted onto ModernBERT's
//!   `global_rope_theta` / `local_rope_theta`, as upstream's config does.
//! - The text model is a bare `ModernBertModel`: `text_config`'s classifier
//!   fields describe a head this checkpoint does not ship and are ignored.
//! - The connector's `pos_embed` is a bare parameter; it is renamed to
//!   `connector.pos_embed.weight` so the shared resampling table loads it.
//!
//! Reference: mlx-vlm `mlx_vlm/models/granite_embedding_vision`
//! (https://github.com/Blaizzy/mlx-vlm, MIT license) and IBM's Apache-2.0
//! checkpoint implementation
//! (https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2). See
//! the top-level NOTICE file.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use mlxcel_core::layers::UnifiedEmbedding;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Map, Value, json};

use crate::embeddings::loader::{load_embedding_weights, quantization_params};
use crate::embeddings::model::{EmbeddingBatch, EmbeddingModel, EmbeddingOutput, ImageInput};
use crate::embeddings::pooling::{PoolingMode, pool, resolve_pooling_mode};
use crate::models::modernbert::{
    DEFAULT_BITS, DEFAULT_GROUP_SIZE, ModernBertArgs, ModernBertEncoder,
};
use crate::tokenizer::load_tokenizer;
use crate::vision::connectors::granite_embedding_vision::{
    GraniteEmbeddingConnector, GraniteEmbeddingConnectorConfig,
};
use crate::vision::encoders::lfm2_vl::{Lfm2VlVisionConfig, Lfm2VlVisionTower};
use crate::vision::processors::granite_embedding_vision::GraniteEmbeddingImageProcessor;

/// Upstream's defaults for the fields `config.json` may omit.
const DEFAULT_ADDITIONAL_VOCAB_SIZE: u64 = 40;
const DEFAULT_IMAGE_TOKEN_ID: u64 = 262_191;
const DEFAULT_IMAGE_TOKEN: &str = "<image>";
const DEFAULT_GLOBAL_ROPE_THETA: f64 = 150_000.0;
const DEFAULT_LOCAL_ROPE_THETA: f64 = 160_000.0;
const DEFAULT_POS_EMBED_GRID: i64 = 32;

/// `text_config` keys that describe the upstream text checkpoint's
/// classification head, which this embedder neither ships nor runs.
const TEXT_HEAD_KEYS: &[&str] = &[
    "classifier_activation",
    "classifier_bias",
    "classifier_dropout",
    "classifier_pooling",
    "num_labels",
    "id2label",
    "label2id",
];

/// The parsed `config.json`.
#[derive(Debug, Clone)]
pub struct GraniteEmbeddingVisionConfig {
    pub text: ModernBertArgs,
    pub vision: Lfm2VlVisionConfig,
    pub connector: GraniteEmbeddingConnectorConfig,
    pub additional_vocab_size: usize,
    pub image_token_id: u32,
}

fn object<'a>(config: &'a Value, key: &str) -> Result<&'a Map<String, Value>> {
    config
        .get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("Granite Embedding Vision config.json has no `{key}` object"))
}

fn positive(section: &Map<String, Value>, key: &str, default: Option<u64>) -> Result<i32> {
    let value = match section.get(key) {
        Some(value) => value.as_u64(),
        None => default,
    };
    value
        .filter(|&v| v > 0)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| anyhow!("Granite Embedding Vision `{key}` must be a positive integer"))
}

fn finite_eps(section: &Map<String, Value>, key: &str, default: f64) -> Result<f32> {
    let eps = section.get(key).and_then(Value::as_f64).unwrap_or(default);
    ensure!(
        eps.is_finite() && eps > 0.0,
        "Granite Embedding Vision `{key}` must be finite and positive, got {eps}"
    );
    Ok(eps as f32)
}

/// `text_config` with upstream's `__post_init__` applied: the
/// `rope_parameters` thetas copied onto `global_rope_theta` (full attention)
/// and `local_rope_theta` (sliding attention), and the unused classifier
/// fields dropped.
pub(crate) fn text_config(config: &Value) -> Result<Value> {
    let mut text = object(config, "text_config")?.clone();
    for key in TEXT_HEAD_KEYS {
        text.remove(*key);
    }
    let rope = text
        .get("rope_parameters")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for (kind, key, default) in [
        (
            "full_attention",
            "global_rope_theta",
            DEFAULT_GLOBAL_ROPE_THETA,
        ),
        (
            "sliding_attention",
            "local_rope_theta",
            DEFAULT_LOCAL_ROPE_THETA,
        ),
    ] {
        let theta = rope
            .get(kind)
            .and_then(|section| section.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| text.get(key).and_then(Value::as_f64))
            .unwrap_or(default);
        text.insert(key.to_string(), json!(theta));
    }
    Ok(Value::Object(text))
}

/// Parse `downsample_rate` (`"q/w"`): `q >= 1` and `w` a multiple of `q`.
pub(crate) fn downsample_rate(config: &Value) -> Result<(i32, i32)> {
    let raw = config
        .get("downsample_rate")
        .and_then(Value::as_str)
        .unwrap_or("2/4");
    let parsed = raw
        .split_once('/')
        .and_then(|(q, w)| Some((q.trim().parse::<i32>().ok()?, w.trim().parse::<i32>().ok()?)));
    match parsed {
        Some((q, w)) if q >= 1 && w >= q && w % q == 0 && w <= 64 => Ok((q, w)),
        _ => bail!(
            "Granite Embedding Vision downsample_rate `{raw}` must be `q/w` with a positive \
             query side q dividing the window side w (w <= 64)"
        ),
    }
}

impl GraniteEmbeddingVisionConfig {
    pub fn from_config(config: &Value) -> Result<Self> {
        let text_value = text_config(config)?;
        let text = ModernBertArgs::from_config(&text_value).map_err(|e| anyhow!(e))?;
        // ModernBERT derives the local / global pattern from
        // `global_attn_every_n_layers`; a `layer_types` list that disagrees
        // would run the wrong mask and theta on some layers.
        if let Some(types) = text_value.get("layer_types").and_then(Value::as_array) {
            ensure!(
                types.len() == text.num_hidden_layers,
                "Granite Embedding Vision text_config.layer_types has {} entries for {} layers",
                types.len(),
                text.num_hidden_layers
            );
            for (layer, kind) in types.iter().enumerate() {
                let expected = if text.is_local_layer(layer) {
                    "sliding_attention"
                } else {
                    "full_attention"
                };
                ensure!(
                    kind.as_str() == Some(expected),
                    "Granite Embedding Vision text_config.layer_types[{layer}] is {kind}, but \
                     global_attn_every_n_layers = {} makes it {expected}",
                    text.global_attn_every_n_layers
                );
            }
        }

        let vision = object(config, "vision_config")?;
        let activation = vision
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("gelu_pytorch_tanh");
        ensure!(
            activation == "gelu_pytorch_tanh",
            "Granite Embedding Vision vision hidden_act `{activation}` is not supported; only \
             `gelu_pytorch_tanh` is"
        );
        ensure!(
            vision
                .get("num_channels")
                .and_then(Value::as_u64)
                .unwrap_or(3)
                == 3,
            "Granite Embedding Vision supports 3-channel (RGB) images only"
        );
        ensure!(
            vision
                .get("rope_scale")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                == 0.0,
            "Granite Embedding Vision: a nonzero vision rope_scale is not supported"
        );
        let num_patches = positive(vision, "num_patches", Some(4096))?;
        let side = (f64::from(num_patches)).sqrt().round() as i32;
        ensure!(
            side * side == num_patches,
            "Granite Embedding Vision vision num_patches {num_patches} is not a square grid"
        );
        let vision = Lfm2VlVisionConfig {
            hidden_size: positive(vision, "hidden_size", Some(1152))? as usize,
            intermediate_size: positive(vision, "intermediate_size", Some(4304))? as usize,
            num_hidden_layers: positive(vision, "num_hidden_layers", Some(27))? as usize,
            num_attention_heads: positive(vision, "num_attention_heads", Some(16))? as usize,
            patch_size: positive(vision, "patch_size", Some(16))? as usize,
            num_patches: num_patches as usize,
            layer_norm_eps: finite_eps(vision, "layer_norm_eps", 1e-6)?,
            vision_feature_layer: -1,
        };
        ensure!(
            vision
                .hidden_size
                .is_multiple_of(vision.num_attention_heads),
            "Granite Embedding Vision vision hidden_size {} is not divisible by {} heads",
            vision.hidden_size,
            vision.num_attention_heads
        );

        let qformer = object(config, "qformer_config")?;
        let qformer_hidden = positive(qformer, "hidden_size", Some(1152))?;
        let encoder_hidden = positive(qformer, "encoder_hidden_size", Some(1152))?;
        ensure!(
            qformer_hidden as usize == vision.hidden_size
                && encoder_hidden as usize == vision.hidden_size,
            "Granite Embedding Vision Q-Former widths ({qformer_hidden}, encoder \
             {encoder_hidden}) must equal the vision width {}",
            vision.hidden_size
        );
        let qformer_act = qformer
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("gelu");
        ensure!(
            qformer_act == "gelu",
            "Granite Embedding Vision Q-Former hidden_act `{qformer_act}` is not supported; only \
             `gelu` is"
        );
        if config
            .get("qformer_spatial_offset")
            .is_some_and(|v| !v.is_null())
        {
            bail!(
                "Granite Embedding Vision `qformer_spatial_offset` (strided query downsampling) \
                 is not supported; only the mean-pooled queries of the released checkpoint are"
            );
        }
        let (query_side, window_side) = downsample_rate(config)?;
        let top = config
            .as_object()
            .ok_or_else(|| anyhow!("Granite Embedding Vision config.json is not an object"))?;
        let use_pos_embed = config
            .get("use_projector_pos_embed")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let pos_embed_grid = if use_pos_embed {
            Some(positive(
                top,
                "projector_pos_embed_grid_size",
                Some(DEFAULT_POS_EMBED_GRID as u64),
            )?)
        } else {
            None
        };
        let connector = GraniteEmbeddingConnectorConfig {
            query_side,
            window_side,
            vision_hidden: vision.hidden_size as i32,
            text_hidden: text.hidden_size as i32,
            num_heads: positive(qformer, "num_attention_heads", Some(18))?,
            num_layers: positive(qformer, "num_hidden_layers", Some(1))? as usize,
            qformer_eps: finite_eps(qformer, "layer_norm_eps", 1e-5)?,
            pos_embed_grid,
            // Upstream's config and processor default to no newline row
            // (mlx-vlm defaults to one); the released checkpoints set it.
            use_image_newline: config
                .get("use_image_newline")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        };

        let additional_vocab_size = positive(
            top,
            "additional_vocab_size",
            Some(DEFAULT_ADDITIONAL_VOCAB_SIZE),
        )? as usize;
        let image_token_id = positive(top, "image_token_id", Some(DEFAULT_IMAGE_TOKEN_ID))? as u32;
        ensure!(
            (image_token_id as usize) < text.vocab_size + additional_vocab_size,
            "Granite Embedding Vision image_token_id {image_token_id} is outside the {} + {} \
             token vocabulary",
            text.vocab_size,
            additional_vocab_size
        );
        Ok(Self {
            text,
            vision,
            connector,
            additional_vocab_size,
            image_token_id,
        })
    }
}

/// Split the checkpoint into the ModernBERT map (prefix stripped), the
/// additional-vocabulary table and the rest (vision tower and connector, with
/// the connector's bare `pos_embed` renamed to `pos_embed.weight`).
pub(crate) fn split_weights(
    weights: WeightMap,
) -> Result<(WeightMap, UniquePtr<MlxArray>, Option<WeightMap>, WeightMap)> {
    const ADDITIONAL_KEYS: [&str; 2] = [
        "text_model.embeddings.tok_embeddings.additional_embedding",
        "additional_embedding",
    ];
    let mut text = WeightMap::new();
    let mut additional = WeightMap::new();
    let mut rest = WeightMap::new();
    for (key, value) in weights {
        if let Some(suffix) = ADDITIONAL_KEYS
            .iter()
            .find_map(|prefix| key.strip_prefix(prefix).filter(|s| s.starts_with('.')))
        {
            additional.insert(format!("additional_embedding{suffix}"), value);
        } else if let Some(stripped) = key.strip_prefix("text_model.") {
            text.insert(stripped.to_string(), value);
        } else if key == "connector.pos_embed" {
            rest.insert("connector.pos_embed.weight".to_string(), value);
        } else {
            rest.insert(key, value);
        }
    }
    let table = additional
        .remove("additional_embedding.weight")
        .ok_or_else(|| {
            anyhow!(
                "Weight not found: text_model.embeddings.tok_embeddings.additional_embedding.weight \
                 (or additional_embedding.weight)"
            )
        })?;
    // A quantized conversion would carry `.scales` / `.biases` siblings; the
    // reference conversion keeps this table dense, so those are kept aside
    // for `UnifiedEmbedding` rather than dropped.
    let quantized = (!additional.is_empty()).then_some(additional);
    Ok((text, table, quantized, rest))
}

/// Read a `[B, L]` integer array back to the host as `i32`.
fn host_ids(ids: &MlxArray) -> Vec<i32> {
    let as_i32 = mlxcel_core::astype(ids, dtype::INT32);
    mlxcel_core::eval(&as_i32);
    mlxcel_core::array_to_raw_bytes(&as_i32)
        .chunks_exact(4)
        .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Gather plan for one micro-batch: which row of
/// `[token rows; additional table; image features]` each position reads.
///
/// `ids` is the flattened `[B, L]` batch. Ids below `vocab` read their own
/// (already gathered) token row; other ids read
/// `additional_embedding[id - vocab]`, except the image token, whose `k`-th
/// occurrence (row-major) reads the `k`-th image feature row. Returns the
/// indices and the number of image slots.
pub(crate) fn gather_plan(
    ids: &[i32],
    vocab: usize,
    additional: usize,
    image_token_id: u32,
) -> Result<(Vec<i32>, usize)> {
    let total = ids.len();
    let limit = vocab + additional;
    ensure!(
        total + additional < i32::MAX as usize,
        "Granite Embedding Vision batch of {total} tokens is too large to gather"
    );
    let mut index = Vec::with_capacity(total);
    let mut images = 0usize;
    for (position, &id) in ids.iter().enumerate() {
        let id = usize::try_from(id)
            .ok()
            .filter(|&id| id < limit)
            .ok_or_else(|| {
                anyhow!("token id {id} is outside the model vocabulary ({vocab} + {additional})")
            })?;
        let row = if id == image_token_id as usize {
            let row = total + additional + images;
            images += 1;
            row
        } else if id >= vocab {
            total + (id - vocab)
        } else {
            position
        };
        index.push(i32::try_from(row).context("gather index overflows i32")?);
    }
    Ok((index, images))
}

/// Expand every image placeholder in `ids`, in order, to `counts[k]` copies.
pub(crate) fn expand_placeholders(
    ids: &[u32],
    image_token_id: u32,
    counts: &[usize],
) -> Result<Vec<u32>> {
    let placeholders = ids.iter().filter(|&&id| id == image_token_id).count();
    ensure!(
        placeholders == counts.len(),
        "the prompt carries {placeholders} image placeholder(s) for {} image(s)",
        counts.len()
    );
    let mut out = Vec::with_capacity(ids.len() + counts.iter().sum::<usize>());
    let mut next = counts.iter();
    for &id in ids {
        if id == image_token_id {
            let count = *next.next().expect("placeholder count checked above");
            out.extend(std::iter::repeat_n(id, count));
        } else {
            out.push(id);
        }
    }
    Ok(out)
}

/// Granite Embedding Vision R2 served through `/v1/embeddings`.
pub struct GraniteEmbeddingVisionModel {
    text: ModernBertEncoder,
    additional_embedding: UnifiedEmbedding,
    vision: Lfm2VlVisionTower,
    vision_dtype: i32,
    connector: GraniteEmbeddingConnector,
    processor: GraniteEmbeddingImageProcessor,
    image_token: String,
    image_token_id: u32,
    text_vocab: usize,
    additional_vocab: usize,
    hidden_size: usize,
    pooling: PoolingMode,
}

impl GraniteEmbeddingVisionModel {
    /// Load the checkpoint in `model_dir`.
    pub fn load(model_dir: &Path, config: &Value) -> Result<Self> {
        let parsed = GraniteEmbeddingVisionConfig::from_config(config)?;
        let (group_size, bits) = quantization_params(config)
            .map(|q| (q.group_size, q.bits))
            .unwrap_or((DEFAULT_GROUP_SIZE, DEFAULT_BITS));
        let (text_weights, table, table_quant, rest) =
            split_weights(load_embedding_weights(model_dir, config)?)?;

        let text = ModernBertEncoder::from_weights(
            &text_weights,
            &parsed.text,
            quantization_params(config),
        )
        .map_err(|e| anyhow!("Granite Embedding Vision text model: {e}"))?;

        let mut table_map = table_quant.unwrap_or_default();
        table_map.insert("additional_embedding.weight".to_string(), table);
        let additional_embedding =
            UnifiedEmbedding::from_weights(&table_map, "additional_embedding", group_size, bits)
                .map_err(|e| anyhow!("Granite Embedding Vision additional_embedding: {e}"))?;
        let rows = mlxcel_core::array_shape(&additional_embedding.dequantized_weight());
        ensure!(
            rows == [
                parsed.additional_vocab_size as i32,
                parsed.text.hidden_size as i32
            ],
            "Granite Embedding Vision additional_embedding has shape {rows:?}, expected [{}, {}]",
            parsed.additional_vocab_size,
            parsed.text.hidden_size
        );

        let vision = Lfm2VlVisionTower::from_weights(
            &rest,
            "vision_model",
            &parsed.vision,
            group_size,
            bits,
        )
        .map_err(|e| anyhow!("Granite Embedding Vision vision tower: {e}"))?;
        let vision_dtype = rest
            .get("vision_model.post_layernorm.weight")
            .map(|w| mlxcel_core::array_dtype(w))
            .ok_or_else(|| anyhow!("Weight not found: vision_model.post_layernorm.weight"))?;
        let connector = GraniteEmbeddingConnector::from_weights(
            &rest,
            "connector",
            parsed.connector,
            group_size,
            bits,
        )
        .map_err(|e| anyhow!("Granite Embedding Vision connector: {e}"))?;

        let processor = GraniteEmbeddingImageProcessor::from_dir(
            model_dir,
            parsed.connector.window_side as u32,
        )?;
        ensure!(
            processor.patch_size as usize == parsed.vision.patch_size,
            "Granite Embedding Vision processor patch_size {} differs from the vision tower's {}",
            processor.patch_size,
            parsed.vision.patch_size
        );
        let image_token = image_token(model_dir)?;
        // The prompt placeholder must tokenize to exactly the id the forward
        // pass replaces, or every image row would be silently dropped.
        let encoded = load_tokenizer(model_dir)?.encode(&image_token, false)?;
        ensure!(
            encoded == [parsed.image_token_id],
            "Granite Embedding Vision tokenizer encodes `{image_token}` as {encoded:?}, expected \
             [{}] (config.json image_token_id)",
            parsed.image_token_id
        );

        Ok(Self {
            text,
            additional_embedding,
            vision,
            vision_dtype,
            connector,
            processor,
            image_token,
            image_token_id: parsed.image_token_id,
            text_vocab: parsed.text.vocab_size,
            additional_vocab: parsed.additional_vocab_size,
            hidden_size: parsed.text.hidden_size,
            pooling: resolve_pooling_mode(model_dir, PoolingMode::Cls)?,
        })
    }

    /// Connector rows for one image, `(tokens, hidden)`.
    fn image_features(&self, image: &ImageInput) -> Result<UniquePtr<MlxArray>> {
        let (values, (h, w)) = self.processor.preprocess(&image.image)?;
        let (h, w) = (h as i32, w as i32);
        let patch_dim = (self.processor.patch_size * self.processor.patch_size * 3) as i32;
        let patches = mlxcel_core::from_slice_f32(&values, &[1, h * w, patch_dim]);
        let patches = mlxcel_core::astype(&patches, self.vision_dtype);
        let features = self.vision.forward(&patches, (h, w));
        let features = mlxcel_core::reshape(&features, &[h * w, -1]);
        self.connector
            .forward(&features, h, w)
            .map_err(|e| anyhow!(e))
    }

    /// Image tokens one image expands to.
    fn image_token_count(&self, image: &ImageInput) -> Result<usize> {
        let (h, w) = self
            .processor
            .patch_grid(image.image.height(), image.image.width())?;
        Ok(self.connector.config().num_image_tokens(h as i32, w as i32))
    }

    /// `[B, L, D]` input embeddings with extra-vocabulary rows and image
    /// features written over their token positions.
    fn input_embeddings(&self, batch: &EmbeddingBatch) -> Result<UniquePtr<MlxArray>> {
        let shape = mlxcel_core::array_shape(batch.input_ids);
        ensure!(
            shape.len() == 2,
            "Granite Embedding Vision expects [B, L] input_ids, got {shape:?}"
        );
        let ids = host_ids(batch.input_ids);
        let (index, slots) = gather_plan(
            &ids,
            self.text_vocab,
            self.additional_vocab,
            self.image_token_id,
        )?;
        let images = batch.images.unwrap_or(&[]);
        if images.is_empty() && slots > 0 {
            bail!(
                "the input contains {slots} `{}` token(s) but no image; image placeholders are \
                 only valid in image inputs",
                self.image_token
            );
        }

        let base: Vec<i32> = ids
            .iter()
            .map(|&id| {
                if (id as usize) < self.text_vocab {
                    id
                } else {
                    0
                }
            })
            .collect();
        let tokens = self
            .text
            .embed_tokens(&mlxcel_core::from_slice_i32(&base, &shape));
        let embed_dtype = mlxcel_core::array_dtype(&tokens);
        let d = self.hidden_size as i32;
        let flat = mlxcel_core::reshape(&tokens, &[shape[0] * shape[1], d]);
        let table =
            mlxcel_core::astype(&self.additional_embedding.dequantized_weight(), embed_dtype);

        let mut features = Vec::with_capacity(images.len());
        for image in images {
            let rows = self.image_features(image)?;
            features.push(mlxcel_core::astype(&rows, embed_dtype));
        }
        let rows: usize = features
            .iter()
            .map(|f| mlxcel_core::array_shape(f)[0] as usize)
            .sum();
        ensure!(
            rows == slots,
            "the input carries {slots} image token(s) for {rows} image feature row(s); the image \
             placeholders do not match the images"
        );

        let mut sources: Vec<&MlxArray> = vec![&flat, &table];
        sources.extend(features.iter().map(|f| &**f));
        let combined = mlxcel_core::concatenate_many(&sources, 0);
        let index = mlxcel_core::from_slice_i32(&index, &[index.len() as i32]);
        let gathered = mlxcel_core::take(&combined, &index, 0);
        Ok(mlxcel_core::reshape(&gathered, &[shape[0], shape[1], d]))
    }
}

/// The prompt placeholder from `processor_config.json` (`image_token`),
/// `<image>` when absent.
fn image_token(model_dir: &Path) -> Result<String> {
    let path = model_dir.join("processor_config.json");
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(DEFAULT_IMAGE_TOKEN.to_string());
        }
        Err(err) => return Err(err).with_context(|| format!("failed to read {}", path.display())),
    };
    let config: Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    Ok(config
        .get("image_token")
        .and_then(Value::as_str)
        .filter(|token| !token.is_empty())
        .unwrap_or(DEFAULT_IMAGE_TOKEN)
        .to_string())
}

impl EmbeddingModel for GraniteEmbeddingVisionModel {
    fn embed(&self, batch: &EmbeddingBatch) -> Result<EmbeddingOutput> {
        let embeddings = self.input_embeddings(batch)?;
        let hidden = self
            .text
            .encode_embeddings(&embeddings, batch.attention_mask)
            .map_err(|e| anyhow!(e))?;
        Ok(EmbeddingOutput {
            embeddings: pool(&hidden, batch.attention_mask, self.pooling),
            last_hidden_state: Some(hidden),
        })
    }

    fn default_pooling(&self) -> PoolingMode {
        PoolingMode::Cls
    }

    fn pooling(&self) -> PoolingMode {
        self.pooling
    }

    fn embedding_dim(&self) -> usize {
        self.hidden_size
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn reserved_text_tokens(&self) -> &[u32] {
        std::slice::from_ref(&self.image_token_id)
    }

    /// An empty text is the engine's image path (`embed_image` formats the
    /// empty string), which upstream encodes as the bare placeholder; a text
    /// item is encoded as given (upstream's document preprocessing). Text
    /// items are never empty: the route and the engine reject that first.
    fn format_text(&self, text: &str, _instruction: Option<&str>) -> String {
        if text.is_empty() {
            self.image_token.clone()
        } else {
            text.to_string()
        }
    }

    fn expand_image_tokens(&self, ids: &[u32], images: &[ImageInput]) -> Result<Vec<u32>> {
        if images.is_empty() {
            return Ok(ids.to_vec());
        }
        let counts = images
            .iter()
            .map(|image| self.image_token_count(image))
            .collect::<Result<Vec<_>>>()?;
        expand_placeholders(ids, self.image_token_id, &counts)
    }
}

#[cfg(test)]
#[path = "granite_embedding_vision_tests.rs"]
mod tests;
