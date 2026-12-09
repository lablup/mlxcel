// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! IDOL transformer layers, adapted from speridlabs/idol-sdk (Apache-2.0) as
//! ported to MLX by mlx-vlm (`mlx_vlm/models/idol/layers.py`).
//!
//! Dtypes follow upstream's load policy: the linears inside the transformer
//! blocks run in f16, while embeddings, norms, learned rotary parameters and
//! every other tensor stay f32. Each boundary casts explicitly, as upstream
//! does, so no op ever meets two float dtypes.
use anyhow::{Context, Result, ensure};
use mlxcel_core::{self as mx, MlxArray, UniquePtr, weights::WeightMap};

pub(super) type Array = UniquePtr<MlxArray>;
pub(super) const F32: i32 = mx::dtype::FLOAT32;
pub(super) const F16: i32 = mx::dtype::FLOAT16;

/// Copy a floating tensor out of the checkpoint and cast it to `dtype`.
pub(super) fn tensor(w: &WeightMap, key: &str, dtype: i32) -> Result<Array> {
    let value = w
        .get(key)
        .with_context(|| format!("missing IDOL weight {key}"))?;
    ensure!(
        matches!(
            mx::array_dtype(value),
            mx::dtype::FLOAT32 | mx::dtype::FLOAT16 | mx::dtype::BFLOAT16
        ),
        "IDOL weight {key} must be floating point"
    );
    Ok(if mx::array_dtype(value) == dtype {
        mx::copy(value)
    } else {
        mx::astype(value, dtype)
    })
}

pub(super) fn shaped(w: &WeightMap, key: &str, dtype: i32, expected: &[i32]) -> Result<Array> {
    let value = tensor(w, key, dtype)?;
    let actual = mx::array_shape(&value);
    ensure!(
        actual == expected,
        "IDOL weight {key}: expected shape {expected:?}, got {actual:?}"
    );
    Ok(value)
}

/// A scalar in `dtype`, the way an MLX Python float operand is weakly typed.
pub(super) fn scalar(value: f64, dtype: i32) -> Array {
    mx::full_f32(&[], value as f32, dtype)
}

pub(super) fn add_scalar(x: &MlxArray, value: f64) -> Array {
    mx::add(x, &scalar(value, mx::array_dtype(x)))
}

pub(super) fn mul_scalar(x: &MlxArray, value: f64) -> Array {
    mx::multiply(x, &scalar(value, mx::array_dtype(x)))
}

pub(super) fn cast(x: &MlxArray, dtype: i32) -> Array {
    if mx::array_dtype(x) == dtype {
        mx::copy(x)
    } else {
        mx::astype(x, dtype)
    }
}

/// `count` equal slices of the last axis, like `mx.split(x, count, axis=-1)`.
pub(super) fn chunks(x: &MlxArray, count: i32) -> Result<Vec<Array>> {
    let shape = mx::array_shape(x);
    let last = *shape.last().context("IDOL split needs at least one axis")?;
    ensure!(
        count > 0 && last % count == 0,
        "IDOL cannot split {last} channels into {count} parts"
    );
    let width = last / count;
    let rank = shape.len();
    Ok((0..count)
        .map(|i| {
            let mut start = vec![0; rank];
            let mut stop = shape.clone();
            start[rank - 1] = i * width;
            stop[rank - 1] = (i + 1) * width;
            mx::slice(x, &start, &stop)
        })
        .collect())
}

/// `x[:, None]` for a `[B, C]` modulation vector.
fn per_batch(x: &MlxArray) -> Array {
    mx::expand_dims(x, 1)
}

pub(super) struct Linear {
    weight: Array,
    bias: Option<Array>,
}

impl Linear {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        dtype: i32,
        input: i32,
        output: i32,
        bias: bool,
    ) -> Result<Self> {
        let weight = shaped(w, &format!("{prefix}.weight"), dtype, &[output, input])?;
        let bias_key = format!("{prefix}.bias");
        ensure!(
            w.contains_key(&bias_key) == bias,
            "IDOL linear {prefix}: expected bias={bias}"
        );
        let bias = bias
            .then(|| shaped(w, &bias_key, dtype, &[output]))
            .transpose()?;
        Ok(Self { weight, bias })
    }

    /// The caller passes `x` in the weight dtype, as upstream's casts arrange.
    pub(super) fn forward(&self, x: &MlxArray) -> Array {
        let weight = mx::transpose(&self.weight);
        match &self.bias {
            Some(bias) => mx::addmm(bias, x, &weight, 1.0, 1.0),
            None => mx::matmul(x, &weight),
        }
    }
}

/// `LayerNorm32`: normalize in f32 and return the input dtype.
pub(super) struct LayerNorm32 {
    affine: Option<(Array, Array)>,
    eps: f32,
}

impl LayerNorm32 {
    pub(super) fn plain(eps: f32) -> Self {
        Self { affine: None, eps }
    }

    pub(super) fn load(w: &WeightMap, prefix: &str, channels: i32, eps: f32) -> Result<Self> {
        Ok(Self {
            affine: Some((
                shaped(w, &format!("{prefix}.weight"), F32, &[channels])?,
                shaped(w, &format!("{prefix}.bias"), F32, &[channels])?,
            )),
            eps,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> Array {
        let dtype = mx::array_dtype(x);
        let h = cast(x, F32);
        let y = match &self.affine {
            // SAFETY: both pointers refer to arrays owned by `self`.
            Some((weight, bias)) => unsafe {
                mx::fast_layer_norm(&h, &**weight, &**bias, self.eps)
            },
            None => layer_norm(&h, self.eps),
        };
        cast(&y, dtype)
    }
}

/// Parameter-free `mx.fast.layer_norm(x, None, None, eps)` in the input dtype.
pub(super) fn layer_norm(x: &MlxArray, eps: f32) -> Array {
    // SAFETY: null pointers select the non-affine layer norm.
    unsafe { mx::fast_layer_norm(x, std::ptr::null(), std::ptr::null(), eps) }
}

/// `MultiHeadRMSNorm`: L2 normalization with a clamped norm, a per-head gain
/// and `sqrt(head_dim)`, computed in f32 and returned in the input dtype.
pub(super) struct HeadNorm {
    gamma: Array,
    scale: f64,
}

impl HeadNorm {
    fn load(w: &WeightMap, prefix: &str, heads: i32, dim: i32) -> Result<Self> {
        Ok(Self {
            gamma: shaped(w, &format!("{prefix}.gamma"), F32, &[heads, dim])?,
            scale: f64::from(dim).sqrt(),
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> Array {
        let h = cast(x, F32);
        let norm = mx::sqrt(&mx::sum_axis(&mx::multiply(&h, &h), -1, true));
        let h = mx::divide(&h, &mx::maximum(&norm, &scalar(1e-12, F32)));
        let h = mul_scalar(&mx::multiply(&h, &self.gamma), self.scale);
        cast(&h, mx::array_dtype(x))
    }
}

/// `nn.GELU(approx="tanh")`: MLX compiles `gelu_approx` with its `Power(x, 3)`
/// primitive, and the fused kernel rounds differently in f16 from the same
/// formula run op by op (30 of the 8,193 f16 values in [-8, 8] move by an ulp).
/// IDOL's 24-block f16 denoiser with guidance carries such ulps into the
/// latent, so this uses the shared compiled port.
pub(super) fn gelu_tanh(x: &MlxArray) -> Result<Array> {
    Ok(mx::compiled_objects_gelu_tanh(x)?)
}

/// `FeedForwardNet`: Linear, tanh GELU, Linear, under `{prefix}.mlp.{0,2}`.
pub(super) struct FeedForward {
    fc1: Linear,
    fc2: Linear,
}

impl FeedForward {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        dtype: i32,
        channels: i32,
        ratio: f64,
    ) -> Result<Self> {
        let hidden = (f64::from(channels) * ratio) as i32;
        ensure!(hidden > 0, "IDOL MLP hidden width must be positive");
        Ok(Self {
            fc1: Linear::load(w, &format!("{prefix}.mlp.0"), dtype, channels, hidden, true)?,
            fc2: Linear::load(w, &format!("{prefix}.mlp.2"), dtype, hidden, channels, true)?,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> Result<Array> {
        Ok(self.fc2.forward(&*gelu_tanh(&self.fc1.forward(x))?))
    }
}

/// `MLP`: `layers - 1` Linear and tanh-GELU pairs, then a final Linear.
pub(super) struct Mlp {
    layers: Vec<Linear>,
}

impl Mlp {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        input: i32,
        inner: i32,
        output: i32,
        layers: usize,
    ) -> Result<Self> {
        ensure!(layers > 0, "IDOL MLP needs at least one layer");
        let mut linears = Vec::with_capacity(layers);
        for i in 0..layers {
            let from = if i == 0 { input } else { inner };
            let to = if i + 1 == layers { output } else { inner };
            linears.push(Linear::load(
                w,
                &format!("{prefix}.mlp.{}", 2 * i),
                F32,
                from,
                to,
                true,
            )?);
        }
        Ok(Self { layers: linears })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> Result<Array> {
        let mut h = mx::copy(x);
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h);
            if i + 1 < self.layers.len() {
                h = gelu_tanh(&h)?;
            }
        }
        Ok(h)
    }
}

/// Frequencies of `PcdAbsolutePositionEmbedder` (`2 ** logs`, angles times 2 pi).
pub(super) fn pcd_frequencies(channels: i32, in_channels: i32, max_res: i32) -> Array {
    let dim = channels / in_channels / 2;
    let extra = (dim - max_res).max(0);
    let base = mx::arange_f32(0.0, max_res as f32, 1.0);
    let ramp = mx::arange_f32(0.0, extra as f32, 1.0);
    let ramp = mul_scalar(
        &mx::divide(&ramp, &scalar(f64::from(extra.max(1)), F32)),
        f64::from(max_res),
    );
    let logs = mx::concatenate(&base, &ramp, 0);
    let logs = mx::slice(&logs, &[0], &[dim]);
    mx::power(&scalar(2.0, F32), &logs)
}

/// Frequencies of `PcdAbsolutePositionEmbedderv2`: `2 ** linspace(0, max_res) / 2`,
/// so the shared `2 pi` turns into the decoders' `pi`.
pub(super) fn pcd_frequencies_v2(channels: i32, in_channels: i32, max_res: i32) -> Array {
    let dim = channels / in_channels / 2;
    let logs = mx::linspace(0.0, max_res as f32, dim, F32);
    mx::divide(&mx::power(&scalar(2.0, F32), &logs), &scalar(2.0, F32))
}

/// `PcdAbsolutePositionEmbedder.__call__`: sin and cos of each coordinate times
/// each frequency (times 2 pi), flattened per point and zero-padded to `channels`.
pub(super) fn pcd_embed(x: &MlxArray, freqs: &MlxArray, channels: i32) -> Result<Array> {
    let shape = mx::array_shape(x);
    ensure!(
        !shape.is_empty(),
        "IDOL point positions need a channel axis"
    );
    let angles = mx::multiply(&mx::expand_dims(x, -1), freqs);
    let angles = mul_scalar(&angles, 2.0 * std::f64::consts::PI);
    let h = mx::concatenate(&mx::sin(&angles), &mx::cos(&angles), -1);
    let mut flat = shape[..shape.len() - 1].to_vec();
    flat.push(-1);
    let h = mx::reshape(&h, &flat);
    let width = *mx::array_shape(&h).last().unwrap_or(&0);
    ensure!(
        width <= channels,
        "IDOL position embedding width {width} exceeds {channels} channels"
    );
    let mut pad = vec![0; 2 * (shape.len() - 1)];
    pad.extend([0, channels - width]);
    Ok(mx::pad(&h, &pad, 0.0))
}

/// `SinusoidalEmbedder`: cos/sin of the time (or level) against geometric
/// frequencies, then Linear, SiLU, Linear. All f32.
pub(super) struct SinusoidalEmbedder {
    fc1: Linear,
    fc2: Linear,
    freqs: Array,
    two_pi: bool,
}

impl SinusoidalEmbedder {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        hidden: i32,
        max_period: f64,
        two_pi: bool,
    ) -> Result<Self> {
        const FREQUENCY_CHANNELS: i32 = 256;
        let half = FREQUENCY_CHANNELS / 2;
        let freqs = mul_scalar(&mx::arange_f32(0.0, half as f32, 1.0), -max_period.ln());
        let freqs = mx::exp(&mx::divide(&freqs, &scalar(f64::from(half), F32)));
        Ok(Self {
            fc1: Linear::load(
                w,
                &format!("{prefix}.mlp.0"),
                F32,
                FREQUENCY_CHANNELS,
                hidden,
                true,
            )?,
            fc2: Linear::load(w, &format!("{prefix}.mlp.2"), F32, hidden, hidden, true)?,
            freqs,
            two_pi,
        })
    }

    pub(super) fn forward(&self, t: &MlxArray) -> Array {
        let mut angles = mx::multiply(&mx::expand_dims(&cast(t, F32), 1), &self.freqs);
        if self.two_pi {
            angles = mul_scalar(&angles, 2.0 * std::f64::consts::PI);
        }
        let h = mx::concatenate(&mx::cos(&angles), &mx::sin(&angles), -1);
        self.fc2.forward(&mx::silu(&self.fc1.forward(&h)))
    }
}

/// `RePo3DRotaryEmbedding`: per-token 3D positions predicted from content,
/// returned as `(cos, sin)` tables of shape `[B, N, heads, head_dim / 2]`.
pub(super) struct RePo {
    norm: LayerNorm32,
    gate_map: Linear,
    content_map: Linear,
    final_map: Linear,
    freqs: [Array; 3],
    heads: i32,
}

impl RePo {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        channels: i32,
        heads: i32,
        head_dim: i32,
    ) -> Result<Self> {
        // `int(model_channels * repo_hidden_ratio)` with the 0.125 default.
        let hidden = channels / 8;
        let d = 2 * (head_dim / 6);
        let lengths = [d / 2, d / 2, (head_dim - 2 * d) / 2];
        ensure!(
            lengths.iter().sum::<i32>() * 2 == head_dim,
            "IDOL RePo head_dim {head_dim} does not split into three axes"
        );
        let freq = |i: usize| shaped(w, &format!("{prefix}.freqs_{i}"), F32, &[lengths[i]]);
        Ok(Self {
            norm: LayerNorm32::load(w, &format!("{prefix}.norm"), channels, 1e-5)?,
            gate_map: Linear::load(
                w,
                &format!("{prefix}.gate_map"),
                F32,
                channels,
                hidden,
                false,
            )?,
            content_map: Linear::load(
                w,
                &format!("{prefix}.content_map"),
                F32,
                channels,
                hidden,
                false,
            )?,
            final_map: Linear::load(
                w,
                &format!("{prefix}.final_map"),
                F32,
                hidden,
                3 * heads,
                false,
            )?,
            freqs: [freq(0)?, freq(1)?, freq(2)?],
            heads,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> (Array, Array) {
        let h = self.norm.forward(&cast(x, F32));
        let h = self.final_map.forward(&mx::multiply(
            &mx::silu(&self.gate_map.forward(&h)),
            &self.content_map.forward(&h),
        ));
        let s = mx::array_shape(&h);
        let pos = mx::reshape(&h, &[s[0], s[1], self.heads, 3]);
        let parts: Vec<Array> = (0..3)
            .map(|i| {
                let axis = mx::slice(&pos, &[0, 0, 0, i], &[s[0], s[1], self.heads, i + 1]);
                mx::multiply(&axis, &self.freqs[i as usize])
            })
            .collect();
        let angles = mx::concatenate_many(&[&*parts[0], &*parts[1], &*parts[2]], -1);
        let angles = mul_scalar(&angles, std::f64::consts::PI);
        (mx::cos(&angles), mx::sin(&angles))
    }
}

/// Interleaved-pair rotation in f32, returned in the input dtype.
pub(super) fn apply_rotary(x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> Array {
    let shape = mx::array_shape(x);
    let mut pairs = shape.clone();
    let last = pairs.pop().unwrap_or(0);
    pairs.extend([last / 2, 2]);
    let h = mx::reshape(&cast(x, F32), &pairs);
    let rank = pairs.len() as i32;
    let mut start = vec![0; pairs.len()];
    let mut stop = pairs.clone();
    stop[pairs.len() - 1] = 1;
    let a = mx::squeeze_axis(&mx::slice(&h, &start, &stop), rank - 1);
    start[pairs.len() - 1] = 1;
    stop[pairs.len() - 1] = 2;
    let b = mx::squeeze_axis(&mx::slice(&h, &start, &stop), rank - 1);
    let even = mx::subtract(&mx::multiply(&a, cos), &mx::multiply(&b, sin));
    let odd = mx::add(&mx::multiply(&a, sin), &mx::multiply(&b, cos));
    let out = mx::stack(&[&*even as *const MlxArray, &*odd as *const MlxArray], -1);
    cast(&mx::reshape(&out, &shape), mx::array_dtype(x))
}

/// Unmasked attention over `[B, N, heads, head_dim]` tensors.
pub(super) fn attention(q: &MlxArray, k: &MlxArray, v: &MlxArray) -> Array {
    let head_dim = *mx::array_shape(q).last().unwrap_or(&1);
    let scale = f64::from(head_dim).powf(-0.5) as f32;
    let bhnd = |x: &MlxArray| mx::transpose_axes(x, &[0, 2, 1, 3]);
    let (q, k, v) = (bhnd(q), bhnd(k), bhnd(v));
    // SAFETY: q, k and v are live BHND arrays; null selects no mask.
    let out = unsafe { mx::fast_scaled_dot_product_attention(&q, &k, &v, scale, std::ptr::null()) };
    bhnd(&out)
}

/// `x[:, :, index]` of a `[B, N, parts, heads, head_dim]` projection.
fn part(x: &MlxArray, index: i32) -> Array {
    let s = mx::array_shape(x);
    mx::squeeze_axis(
        &mx::slice(
            x,
            &[0, 0, index, 0, 0],
            &[s[0], s[1], index + 1, s[3], s[4]],
        ),
        2,
    )
}

/// `MultiHeadAttention` (self or cross) with per-head RMS norms on q and k.
pub(super) struct Attention {
    qkv: Option<Linear>,
    q: Option<Linear>,
    kv: Option<Linear>,
    q_norm: HeadNorm,
    k_norm: HeadNorm,
    out: Linear,
    heads: i32,
}

impl Attention {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        channels: i32,
        heads: i32,
        context: Option<i32>,
    ) -> Result<Self> {
        ensure!(
            heads > 0 && channels % heads == 0,
            "IDOL attention {prefix}: {channels} channels over {heads} heads"
        );
        let dim = channels / heads;
        let (qkv, q, kv) = match context {
            None => (
                Some(Linear::load(
                    w,
                    &format!("{prefix}.to_qkv"),
                    F16,
                    channels,
                    3 * channels,
                    true,
                )?),
                None,
                None,
            ),
            Some(ctx) => (
                None,
                Some(Linear::load(
                    w,
                    &format!("{prefix}.to_q"),
                    F16,
                    channels,
                    channels,
                    true,
                )?),
                Some(Linear::load(
                    w,
                    &format!("{prefix}.to_kv"),
                    F16,
                    ctx,
                    2 * channels,
                    true,
                )?),
            ),
        };
        Ok(Self {
            qkv,
            q,
            kv,
            q_norm: HeadNorm::load(w, &format!("{prefix}.q_rms_norm"), heads, dim)?,
            k_norm: HeadNorm::load(w, &format!("{prefix}.k_rms_norm"), heads, dim)?,
            out: Linear::load(
                w,
                &format!("{prefix}.to_out"),
                F16,
                channels,
                channels,
                true,
            )?,
            heads,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray, context: Option<&MlxArray>) -> Result<Array> {
        let s = mx::array_shape(x);
        let (b, n, c) = (s[0], s[1], s[2]);
        let (q, k, v) = match (&self.qkv, &self.q, &self.kv, context) {
            (Some(qkv), _, _, None) => {
                let h = mx::reshape(&qkv.forward(x), &[b, n, 3, self.heads, -1]);
                (part(&h, 0), part(&h, 1), part(&h, 2))
            }
            (None, Some(q), Some(kv), Some(context)) => {
                let m = mx::array_shape(context)[1];
                let q = mx::reshape(&q.forward(x), &[b, n, self.heads, -1]);
                let h = mx::reshape(&kv.forward(context), &[b, m, 2, self.heads, -1]);
                (q, part(&h, 0), part(&h, 1))
            }
            _ => anyhow::bail!("IDOL attention called with the wrong context"),
        };
        let h = attention(&self.q_norm.forward(&q), &self.k_norm.forward(&k), &v);
        Ok(self.out.forward(&mx::reshape(&h, &[b, n, c])))
    }
}

/// `RopeMultiHeadAttention`: fused qkv, rotary then RMS norm on q and k.
struct RopeAttention {
    qkv: Linear,
    q_norm: HeadNorm,
    k_norm: HeadNorm,
    out: Linear,
    heads: i32,
}

impl RopeAttention {
    fn load(w: &WeightMap, prefix: &str, channels: i32, heads: i32) -> Result<Self> {
        let dim = channels / heads;
        Ok(Self {
            qkv: Linear::load(
                w,
                &format!("{prefix}.qkv"),
                F16,
                channels,
                3 * channels,
                true,
            )?,
            q_norm: HeadNorm::load(w, &format!("{prefix}.q_norm"), heads, dim)?,
            k_norm: HeadNorm::load(w, &format!("{prefix}.k_norm"), heads, dim)?,
            out: Linear::load(w, &format!("{prefix}.out"), F16, channels, channels, true)?,
            heads,
        })
    }

    fn forward(&self, x: &MlxArray, rope: &(Array, Array)) -> Array {
        let s = mx::array_shape(x);
        let (b, n, c) = (s[0], s[1], s[2]);
        let h = mx::reshape(&self.qkv.forward(x), &[b, n, 3, self.heads, -1]);
        let q = self
            .q_norm
            .forward(&apply_rotary(&part(&h, 0), &rope.0, &rope.1));
        let k = self
            .k_norm
            .forward(&apply_rotary(&part(&h, 1), &rope.0, &rope.1));
        let h = attention(&q, &k, &part(&h, 2));
        self.out.forward(&mx::reshape(&h, &[b, n, c]))
    }
}

/// `norm(x) * (1 + scale) + shift`.
fn modulate(x: &MlxArray, scale: &MlxArray, shift: &MlxArray) -> Array {
    mx::add(&mx::multiply(x, &add_scalar(scale, 1.0)), shift)
}

/// `UnifiedTransformerBlock` of the denoiser.
pub(super) struct UnifiedBlock {
    norm1: LayerNorm32,
    norm2: LayerNorm32,
    attn: RopeAttention,
    mlp: FeedForward,
    shift_table: Option<Array>,
}

impl UnifiedBlock {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        channels: i32,
        heads: i32,
        mlp_ratio: f64,
        modulation: bool,
    ) -> Result<Self> {
        let norm = |name: &str| {
            if modulation {
                Ok(LayerNorm32::plain(1e-6))
            } else {
                LayerNorm32::load(w, &format!("{prefix}.{name}"), channels, 1e-6)
            }
        };
        Ok(Self {
            norm1: norm("norm1")?,
            norm2: norm("norm2")?,
            attn: RopeAttention::load(w, &format!("{prefix}.attn"), channels, heads)?,
            mlp: FeedForward::load(w, &format!("{prefix}.mlp"), F16, channels, mlp_ratio)?,
            shift_table: modulation
                .then(|| shaped(w, &format!("{prefix}.shift_table"), F32, &[1, 6 * channels]))
                .transpose()?,
        })
    }

    pub(super) fn forward(
        &self,
        x: &MlxArray,
        modulation: Option<&MlxArray>,
        rope: &(Array, Array),
    ) -> Result<Array> {
        let Some(table) = &self.shift_table else {
            let x = mx::add(x, &self.attn.forward(&self.norm1.forward(x), rope));
            return Ok(mx::add(&x, &*self.mlp.forward(&self.norm2.forward(&x))?));
        };
        let modulation = modulation.context("IDOL modulated block needs a time modulation")?;
        let parts = chunks(
            &mx::add(modulation, &cast(table, mx::array_dtype(modulation))),
            6,
        )?;
        let p: Vec<Array> = parts.iter().map(|p| per_batch(p)).collect();
        let h = self
            .attn
            .forward(&modulate(&self.norm1.forward(x), &p[1], &p[0]), rope);
        let x = mx::add(x, &mx::multiply(&h, &p[2]));
        let h = self
            .mlp
            .forward(&modulate(&self.norm2.forward(&x), &p[4], &p[3]))?;
        Ok(mx::add(&x, &mx::multiply(&h, &p[5])))
    }
}

/// `TransformerCrossBlock` of the Gaussian decoder.
pub(super) struct CrossBlock {
    norm1: LayerNorm32,
    norm2: LayerNorm32,
    norm3: LayerNorm32,
    self_attn: Attention,
    cross_attn: Attention,
    mlp: FeedForward,
}

impl CrossBlock {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        channels: i32,
        context: i32,
        heads: i32,
        mlp_ratio: f64,
    ) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm32::plain(1e-6),
            norm2: LayerNorm32::load(w, &format!("{prefix}.norm2"), channels, 1e-6)?,
            norm3: LayerNorm32::plain(1e-6),
            self_attn: Attention::load(w, &format!("{prefix}.self_attn"), channels, heads, None)?,
            cross_attn: Attention::load(
                w,
                &format!("{prefix}.cross_attn"),
                channels,
                heads,
                Some(context),
            )?,
            mlp: FeedForward::load(w, &format!("{prefix}.mlp"), F16, channels, mlp_ratio)?,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray, context: &MlxArray) -> Result<Array> {
        let x = mx::add(x, &*self.self_attn.forward(&self.norm1.forward(x), None)?);
        let x = mx::add(
            &x,
            &*self
                .cross_attn
                .forward(&self.norm2.forward(&x), Some(context))?,
        );
        Ok(mx::add(&x, &*self.mlp.forward(&self.norm3.forward(&x))?))
    }
}

/// `ModulatedTransformerCrossOnlyBlock` of the octree decoder.
pub(super) struct ModulatedCrossBlock {
    norm1: LayerNorm32,
    norm2: LayerNorm32,
    cross_attn: Attention,
    mlp: FeedForward,
}

impl ModulatedCrossBlock {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        channels: i32,
        context: i32,
        heads: i32,
        mlp_ratio: f64,
    ) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm32::plain(1e-6),
            norm2: LayerNorm32::plain(1e-6),
            cross_attn: Attention::load(
                w,
                &format!("{prefix}.cross_attn"),
                channels,
                heads,
                Some(context),
            )?,
            mlp: FeedForward::load(w, &format!("{prefix}.mlp"), F16, channels, mlp_ratio)?,
        })
    }

    pub(super) fn forward(
        &self,
        x: &MlxArray,
        modulation: &MlxArray,
        context: &MlxArray,
    ) -> Result<Array> {
        let p: Vec<Array> = chunks(modulation, 6)?
            .iter()
            .map(|p| per_batch(p))
            .collect();
        let h = self.cross_attn.forward(
            &modulate(&self.norm1.forward(x), &p[1], &p[0]),
            Some(context),
        )?;
        let x = mx::add(x, &mx::multiply(&h, &p[2]));
        let h = self
            .mlp
            .forward(&modulate(&self.norm2.forward(&x), &p[4], &p[3]))?;
        Ok(mx::add(&x, &mx::multiply(&h, &p[5])))
    }
}

#[cfg(test)]
#[path = "layers_tests.rs"]
mod tests;
