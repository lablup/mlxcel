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

//! The FLUX.3 transformer: independent early streams, then one joint stream.
//!
//! A port of `Flux3Transformer` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux3/transformer.py>.
//! Each present mode (`image`, `image_cond`, `text`) is projected to the
//! hidden width and runs its own early blocks under its own modulation and
//! RoPE; the modes are then concatenated in that order and run through the
//! single blocks, each token modulated by its own mode's single-stream
//! modulation. Only the image tokens are projected out.
//!
//! Every block is the same: an affine-free layer norm modulated in the
//! activation dtype, bias-free q/k/v, a QK RMS norm and an interleaved RoPE
//! applied together in f32 and rounded once, attention at scale
//! `head_dim ** -0.5`, and a parallel SwiGLU MLP, all behind one gate.
//!
//! FLUX.2's `pos_embed`, `timestep_embedding`, `layer_norm`, `modulate` and
//! `apply_rope` are reused where their arithmetic is the reference's; see
//! [`flux3_timestep_embedding`] for the one difference in the time embedding.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail};
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::config::Flux3Config;
use crate::imagegen::flux2::attention::apply_rope;
use crate::imagegen::flux2::embeddings::{
    layer_norm, modulate, pos_embed, split_last, timestep_embedding,
};

/// Width of the sinusoidal time embedding.
pub const TIME_EMBED_DIM: i32 = 256;
/// Epsilon of the QK RMS norm.
const QK_NORM_EPS: f32 = 1e-6;

/// A stream of the transformer, in the order the joint stream concatenates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Image,
    ImageCond,
    Text,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Image, Mode::ImageCond, Mode::Text];

    /// The key of the mode's modulations (`txt` for text).
    #[must_use]
    pub fn modulation_key(self) -> &'static str {
        match self {
            Mode::Image => "image",
            Mode::ImageCond => "image_cond",
            Mode::Text => "txt",
        }
    }

    fn index(self) -> usize {
        match self {
            Mode::Image => 0,
            Mode::ImageCond => 1,
            Mode::Text => 2,
        }
    }
}

/// `timestep_embedding` of the reference: the timestep is held in the
/// activation dtype, `1000 * t` is rounded to that dtype before it meets the
/// f32 frequencies (BFL's order), and the `[cos, sin]` result is cast back.
///
/// `t` is `[B]` in the activation dtype; returns `[B, 1, 256]`.
#[must_use]
pub fn flux3_timestep_embedding(t: &MlxArray) -> UniquePtr<MlxArray> {
    let dt = mlxcel_core::array_dtype(t);
    let scaled = mlxcel_core::multiply(t, &mlxcel_core::full_f32(&[1], 1000.0, dt));
    let emb = timestep_embedding(
        &mlxcel_core::astype(&scaled, dtype::FLOAT32),
        TIME_EMBED_DIM,
    );
    let b = mlxcel_core::array_shape(&emb)[0];
    mlxcel_core::astype(&mlxcel_core::reshape(&emb, &[b, 1, TIME_EMBED_DIM]), dt)
}

/// A bias-free dense projection.
struct Linear(UnifiedLinear);

impl Linear {
    fn load(weights: &WeightMap, prefix: &str) -> Result<Self> {
        let layer = UnifiedLinear::from_weights(weights, prefix, 64, 4)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("FLUX.3 transformer weight {prefix}"))?;
        Ok(Self(layer))
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.0.forward(x)
    }
}

fn tensor(weights: &WeightMap, key: &str) -> Result<UniquePtr<MlxArray>> {
    weights
        .get(key)
        .map(|w| mlxcel_core::copy(w))
        .with_context(|| format!("FLUX.3 transformer weight not found: {key}"))
}

/// `MLPEmbedder`: `out_layer(silu(in_layer(x)))`.
struct MlpEmbedder {
    in_layer: Linear,
    out_layer: Linear,
}

impl MlpEmbedder {
    fn load(weights: &WeightMap, prefix: &str) -> Result<Self> {
        Ok(Self {
            in_layer: Linear::load(weights, &format!("{prefix}.in_layer"))?,
            out_layer: Linear::load(weights, &format!("{prefix}.out_layer"))?,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.out_layer
            .forward(&mlxcel_core::silu(&self.in_layer.forward(x)))
    }
}

/// `(shift, scale, gate)`.
pub type Modulation = [UniquePtr<MlxArray>; 3];

/// `ModeModulation`: `split(lin(silu(vec)), 3)`.
struct ModeModulation {
    lin: Linear,
}

impl ModeModulation {
    fn load(weights: &WeightMap, prefix: &str) -> Result<Self> {
        Ok(Self {
            lin: Linear::load(weights, &format!("{prefix}.lin"))?,
        })
    }

    fn forward(&self, vec: &MlxArray) -> Modulation {
        let m = self.lin.forward(&mlxcel_core::silu(vec));
        let shape = mlxcel_core::array_shape(&m);
        let third = shape[shape.len() - 1] / 3;
        let mut parts = split_last(&m, &[third, third, third]).into_iter();
        let mut next = || parts.next().expect("three chunks");
        [next(), next(), next()]
    }
}

/// `Block`: one early or single-stream block.
struct Block {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    mlp_in: Linear,
    attn_out: Linear,
    mlp_out: Linear,
    /// QK RMS-norm weights, in f32.
    query_norm: UniquePtr<MlxArray>,
    key_norm: UniquePtr<MlxArray>,
    heads: i32,
    head_dim: i32,
    mlp_hidden: i32,
}

impl Block {
    fn load(weights: &WeightMap, prefix: &str, config: &Flux3Config) -> Result<Self> {
        let f32_norm = |key: &str| -> Result<UniquePtr<MlxArray>> {
            Ok(mlxcel_core::astype(
                &*tensor(weights, &format!("{prefix}.norm.{key}.scale"))?,
                dtype::FLOAT32,
            ))
        };
        Ok(Self {
            q_proj: Linear::load(weights, &format!("{prefix}.q_proj"))?,
            k_proj: Linear::load(weights, &format!("{prefix}.k_proj"))?,
            v_proj: Linear::load(weights, &format!("{prefix}.v_proj"))?,
            mlp_in: Linear::load(weights, &format!("{prefix}.mlp_in"))?,
            attn_out: Linear::load(weights, &format!("{prefix}.attn_out"))?,
            mlp_out: Linear::load(weights, &format!("{prefix}.mlp_out"))?,
            query_norm: f32_norm("query_norm")?,
            key_norm: f32_norm("key_norm")?,
            heads: config.heads,
            head_dim: config.head_dim(),
            mlp_hidden: config.mlp_hidden(),
        })
    }

    /// `[B, L, hidden]` to heads `[B, heads, L, head_dim]`.
    fn split(&self, t: &MlxArray) -> UniquePtr<MlxArray> {
        let s = mlxcel_core::array_shape(t);
        let t = mlxcel_core::reshape(t, &[s[0], s[1], self.heads, self.head_dim]);
        mlxcel_core::transpose_axes(&t, &[0, 2, 1, 3])
    }

    /// `QKNorm._apply`: RMS norm and RoPE in f32, rounded once to `x`'s dtype.
    fn norm_rope(
        x: &MlxArray,
        weight: &MlxArray,
        rope: &(UniquePtr<MlxArray>, UniquePtr<MlxArray>),
    ) -> UniquePtr<MlxArray> {
        let y = mlxcel_core::fast_rms_norm(
            &mlxcel_core::astype(x, dtype::FLOAT32),
            weight,
            QK_NORM_EPS,
        );
        mlxcel_core::astype(
            &apply_rope(&y, &rope.0, &rope.1),
            mlxcel_core::array_dtype(x),
        )
    }

    fn forward(
        &self,
        x: &MlxArray,
        rope: &(UniquePtr<MlxArray>, UniquePtr<MlxArray>),
        modulation: &Modulation,
    ) -> UniquePtr<MlxArray> {
        let [shift, scale, gate] = modulation;
        let h = modulate(&layer_norm(x), shift, scale);
        let s = mlxcel_core::array_shape(&h);
        let (b, length, hidden) = (s[0], s[1], s[2]);
        let q = Self::norm_rope(
            &self.split(&self.q_proj.forward(&h)),
            &self.query_norm,
            rope,
        );
        let k = Self::norm_rope(&self.split(&self.k_proj.forward(&h)), &self.key_norm, rope);
        let v = self.split(&self.v_proj.forward(&h));
        let scale = (f64::from(self.head_dim)).powf(-0.5) as f32;
        let attn = mlxcel_core::layers::attention(&q, &k, &v, scale, None, 0.0, 0);
        let attn = mlxcel_core::reshape(
            &mlxcel_core::transpose_axes(&attn, &[0, 2, 1, 3]),
            &[b, length, hidden],
        );
        let mlp = split_last(
            &self.mlp_in.forward(&h),
            &[self.mlp_hidden, self.mlp_hidden],
        );
        let mlp = self
            .mlp_out
            .forward(&mlxcel_core::multiply(&mlxcel_core::silu(&mlp[0]), &mlp[1]));
        let branch = mlxcel_core::add(&self.attn_out.forward(&attn), &mlp);
        mlxcel_core::add(x, &mlxcel_core::multiply(gate, &branch))
    }
}

/// `LastLayer`: `linear(modulate(x, scale, shift))` with
/// `(shift, scale) = split(adaLN_modulation(silu(vec)), 2)`.
struct LastLayer {
    linear: Linear,
    ada: Linear,
}

impl LastLayer {
    fn forward(&self, x: &MlxArray, vec: &MlxArray) -> UniquePtr<MlxArray> {
        let m = self.ada.forward(&mlxcel_core::silu(vec));
        let shape = mlxcel_core::array_shape(&m);
        let half = shape[shape.len() - 1] / 2;
        let parts = split_last(&m, &[half, half]);
        self.linear
            .forward(&modulate(&layer_norm(x), &parts[0], &parts[1]))
    }
}

/// One mode's tokens `[B, L, C]` and its position ids `[L, 4]`.
pub struct ModeInput<'a> {
    pub tokens: &'a MlxArray,
    pub ids: &'a MlxArray,
}

/// The transformer's inputs; the image stream is always present.
pub struct Flux3Inputs<'a> {
    pub image: ModeInput<'a>,
    pub image_cond: Option<ModeInput<'a>>,
    pub text: ModeInput<'a>,
}

impl<'a> Flux3Inputs<'a> {
    /// Modes with at least one token, in joint-stream order.
    fn active(&self) -> Vec<(Mode, &ModeInput<'a>)> {
        let mut out = vec![(Mode::Image, &self.image)];
        if let Some(cond) = &self.image_cond {
            out.push((Mode::ImageCond, cond));
        }
        out.push((Mode::Text, &self.text));
        out.into_iter()
            .filter(|(_, m)| mlxcel_core::array_shape(m.tokens)[1] > 0)
            .collect()
    }
}

/// `Flux3Transformer`.
pub struct Flux3Transformer {
    config: Flux3Config,
    dtype: i32,
    emb_in: [Linear; 2],
    txt_in: Linear,
    time_in: MlpEmbedder,
    ref_time_in: Option<MlpEmbedder>,
    early: [ModeModulation; 3],
    single: [ModeModulation; 3],
    /// Early blocks of `image`, `image_cond` and `text`.
    mode_blocks: [Vec<Block>; 3],
    single_blocks: Vec<Block>,
    final_layer: LastLayer,
}

/// Names of every tensor a package must hold, and nothing else.
#[must_use]
pub fn expected_keys(config: &Flux3Config) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    let mut block = |prefix: String| {
        for p in [
            "q_proj", "k_proj", "v_proj", "mlp_in", "attn_out", "mlp_out",
        ] {
            keys.insert(format!("{prefix}.{p}.weight"));
        }
        keys.insert(format!("{prefix}.norm.query_norm.scale"));
        keys.insert(format!("{prefix}.norm.key_norm.scale"));
    };
    for i in 0..config.depth {
        block(format!("content_mode_blocks.image.{i}"));
        block(format!("content_mode_blocks.image_cond.{i}"));
        block(format!("txt_mode_blocks.{i}"));
    }
    for i in 0..config.depth_single {
        block(format!("single_blocks.{i}"));
    }
    for key in [
        "emb_in.image.weight",
        "emb_in.image_cond.weight",
        "txt_in.weight",
        "time_in.in_layer.weight",
        "time_in.out_layer.weight",
        "final_layer.image.linear.weight",
        "final_layer.image.adaLN_modulation.1.weight",
    ] {
        keys.insert(key.to_string());
    }
    if config.flow_map {
        keys.insert("ref_time_in.in_layer.weight".to_string());
        keys.insert("ref_time_in.out_layer.weight".to_string());
    }
    for m in Mode::ALL {
        keys.insert(format!(
            "early_stream_modulations.{}.lin.weight",
            m.modulation_key()
        ));
        keys.insert(format!(
            "single_stream_modulations.{}.lin.weight",
            m.modulation_key()
        ));
    }
    keys
}

/// The shape every expected tensor must have under `config`, keyed as the
/// package names it.
#[must_use]
pub fn expected_shapes(config: &Flux3Config) -> BTreeMap<String, Vec<i32>> {
    let h = config.hidden;
    let mlp = config.mlp_hidden();
    let d = config.head_dim();
    let ch = &config.in_channels;
    expected_keys(config)
        .into_iter()
        .map(|key| {
            let shape = if key.ends_with("_norm.scale") {
                vec![d]
            } else if key.ends_with("mlp_in.weight") {
                vec![2 * mlp, h]
            } else if key.ends_with("mlp_out.weight") {
                vec![h, mlp]
            } else if key.ends_with(".lin.weight") {
                vec![3 * h, h]
            } else if key.ends_with("adaLN_modulation.1.weight") {
                vec![2 * h, h]
            } else if key.ends_with("in_layer.weight") {
                vec![h, TIME_EMBED_DIM]
            } else if key == "emb_in.image.weight" {
                vec![h, ch.image]
            } else if key == "emb_in.image_cond.weight" {
                vec![h, ch.image_cond]
            } else if key == "txt_in.weight" {
                vec![h, ch.text]
            } else if key == "final_layer.image.linear.weight" {
                vec![ch.image, h]
            } else {
                vec![h, h]
            };
            (key, shape)
        })
        .collect()
}

/// Upstream `load_weights(strict=True)`: every expected tensor present and no
/// other, reporting all mismatches at once; then every tensor's shape against
/// the config, so a package whose weights disagree with its `config.json`
/// fails at load with the tensor named rather than inside a matmul.
pub fn check_keys(config: &Flux3Config, weights: &WeightMap) -> Result<()> {
    check_key_names(config, weights)?;
    let mut wrong: Vec<String> = expected_shapes(config)
        .into_iter()
        .filter_map(|(key, shape)| {
            let actual = mlxcel_core::array_shape(weights.get(&key)?);
            (actual != shape).then(|| format!("{key} is {actual:?}, expected {shape:?}"))
        })
        .collect();
    if wrong.is_empty() {
        return Ok(());
    }
    let more = wrong.len().saturating_sub(8);
    wrong.truncate(8);
    bail!(
        "FLUX.3 transformer weights do not match the config: {}{}",
        wrong.join("; "),
        if more > 0 {
            format!(" (and {more} more)")
        } else {
            String::new()
        }
    );
}

fn check_key_names(config: &Flux3Config, weights: &WeightMap) -> Result<()> {
    let expected = expected_keys(config);
    let mut missing: Vec<&str> = expected
        .iter()
        .filter(|k| !weights.contains_key(*k))
        .map(String::as_str)
        .collect();
    let mut unexpected: Vec<&str> = weights
        .keys()
        .filter(|k| !expected.contains(*k))
        .map(String::as_str)
        .collect();
    if missing.is_empty() && unexpected.is_empty() {
        return Ok(());
    }
    missing.sort_unstable();
    unexpected.sort_unstable();
    let show = |v: &[&str]| {
        let head: Vec<&str> = v.iter().take(8).copied().collect();
        let more = v.len().saturating_sub(head.len());
        if more > 0 {
            format!("{} (and {more} more)", head.join(", "))
        } else {
            head.join(", ")
        }
    };
    bail!(
        "FLUX.3 transformer weights do not match the config: missing [{}], unexpected [{}]",
        show(&missing),
        show(&unexpected)
    );
}

impl Flux3Transformer {
    /// Build from checkpoint tensors, casting every one to `compute_dtype`.
    pub fn from_weights(config: Flux3Config, raw: WeightMap, compute_dtype: i32) -> Result<Self> {
        check_keys(&config, &raw)?;
        let weights: WeightMap = raw
            .into_iter()
            .map(|(k, v)| {
                let v = if mlxcel_core::array_dtype(&v) == compute_dtype {
                    v
                } else {
                    mlxcel_core::astype(&v, compute_dtype)
                };
                (k, v)
            })
            .collect();
        let w = &weights;
        let blocks = |prefix: &str, n: usize| -> Result<Vec<Block>> {
            (0..n)
                .map(|i| Block::load(w, &format!("{prefix}.{i}"), &config))
                .collect()
        };
        let modulations = |group: &str| -> Result<[ModeModulation; 3]> {
            Ok([
                ModeModulation::load(w, &format!("{group}.image"))?,
                ModeModulation::load(w, &format!("{group}.image_cond"))?,
                ModeModulation::load(w, &format!("{group}.txt"))?,
            ])
        };
        Ok(Self {
            emb_in: [
                Linear::load(w, "emb_in.image")?,
                Linear::load(w, "emb_in.image_cond")?,
            ],
            txt_in: Linear::load(w, "txt_in")?,
            time_in: MlpEmbedder::load(w, "time_in")?,
            ref_time_in: config
                .flow_map
                .then(|| MlpEmbedder::load(w, "ref_time_in"))
                .transpose()?,
            early: modulations("early_stream_modulations")?,
            single: modulations("single_stream_modulations")?,
            mode_blocks: [
                blocks("content_mode_blocks.image", config.depth)?,
                blocks("content_mode_blocks.image_cond", config.depth)?,
                blocks("txt_mode_blocks", config.depth)?,
            ],
            single_blocks: blocks("single_blocks", config.depth_single)?,
            final_layer: LastLayer {
                linear: Linear::load(w, "final_layer.image.linear")?,
                ada: Linear::load(w, "final_layer.image.adaLN_modulation.1")?,
            },
            config,
            dtype: compute_dtype,
        })
    }

    #[must_use]
    pub fn config(&self) -> &Flux3Config {
        &self.config
    }

    /// The activation dtype.
    #[must_use]
    pub fn dtype(&self) -> i32 {
        self.dtype
    }

    /// `time_in(emb(t))`, `[B, 1, hidden]`.
    fn time_vec(&self, embedder: &MlpEmbedder, t: f32, batch: i32) -> UniquePtr<MlxArray> {
        let t = mlxcel_core::full_f32(&[batch], t, self.dtype);
        embedder.forward(&flux3_timestep_embedding(&t))
    }

    /// Velocity of the image tokens, `[B, L_image, in_channels.image]` in the
    /// activation dtype. `target` is the flow map's target time and must be
    /// given exactly when the checkpoint is a flow map.
    pub fn forward(
        &self,
        inputs: &Flux3Inputs<'_>,
        timestep: f32,
        target: Option<f32>,
    ) -> Result<UniquePtr<MlxArray>> {
        if target.is_some() != self.config.flow_map {
            bail!("target_timestep is required only for a FLUX.3 flow-map checkpoint");
        }
        let batch = mlxcel_core::array_shape(inputs.image.tokens)[0];
        let reference = match (&self.ref_time_in, target) {
            (Some(embedder), Some(target)) => Some(self.time_vec(embedder, target, batch)),
            _ => None,
        };
        let active = inputs.active();
        let mut xs = Vec::with_capacity(active.len());
        let mut vecs = Vec::with_capacity(active.len());
        let mut singles = Vec::with_capacity(active.len());
        let mut ropes = Vec::with_capacity(active.len());
        for (mode, input) in &active {
            let t = if *mode == Mode::Image { timestep } else { 0.0 };
            let mut vec = self.time_vec(&self.time_in, t, batch);
            if let Some(r) = &reference {
                vec = mlxcel_core::add(&vec, r);
            }
            let early = self.early[mode.index()].forward(&vec);
            singles.push(self.single[mode.index()].forward(&vec));
            let tokens = mlxcel_core::astype(input.tokens, self.dtype);
            let mut x = match mode {
                Mode::Text => self.txt_in.forward(&tokens),
                Mode::Image => self.emb_in[0].forward(&tokens),
                Mode::ImageCond => self.emb_in[1].forward(&tokens),
            };
            let rope = pos_embed(input.ids, self.config.theta, &self.config.axes_dim);
            for block in &self.mode_blocks[mode.index()] {
                x = block.forward(&x, &rope, &early);
            }
            xs.push(x);
            vecs.push(vec);
            ropes.push(rope);
        }
        let cat = |parts: Vec<&MlxArray>, axis: i32| mlxcel_core::concatenate_many(&parts, axis);
        let mut h = cat(xs.iter().map(|a| &**a).collect(), 1);
        let joint_rope = (
            cat(ropes.iter().map(|r| &*r.0).collect(), 0),
            cat(ropes.iter().map(|r| &*r.1).collect(), 0),
        );
        let joint_mod: Modulation = std::array::from_fn(|i| {
            let parts: Vec<UniquePtr<MlxArray>> = singles
                .iter()
                .zip(&xs)
                .map(|(m, x)| mlxcel_core::broadcast_to(&m[i], &mlxcel_core::array_shape(x)))
                .collect();
            cat(parts.iter().map(|a| &**a).collect(), 1)
        });
        for block in &self.single_blocks {
            h = block.forward(&h, &joint_rope, &joint_mod);
        }
        let s = mlxcel_core::array_shape(&h);
        let n_image = mlxcel_core::array_shape(&xs[0])[1];
        let image = mlxcel_core::slice(&h, &[0, 0, 0], &[s[0], n_image, s[2]]);
        Ok(self.final_layer.forward(&image, &vecs[0]))
    }
}

#[cfg(test)]
#[path = "transformer_tests.rs"]
mod tests;
