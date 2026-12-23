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

//! Cross-check a recurrent config against its checkpoint tensors (issue #3338).
//!
//! `SsmConfig::validate` only rules out overflow and non-finite parameters. An
//! untrusted `config.json` could still ask for state and graph shapes far
//! larger than the model it ships with, so every SSM dim is checked against
//! the safetensors headers before any graph is emitted: the checkpoint is the
//! real upper bound on what the config may request.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use super::config::{Config, ExpertAct, MoeScoring, QuantConfig, SsmKind, WeightScheme};
use crate::shard_path::index_shard_path;
use mlxcel_model_spec::falcon_h1_layout::{FalconH1ConvDims, FalconH1Layout, falcon_h1_layout};

/// Largest safetensors header this check reads (the format caps it at 100 MB).
const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Bits per element of a safetensors dtype, or `None` for one this check does
/// not know (and so cannot size).
fn dtype_bits(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 8,
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "U16" | "I16" | "F16" | "BF16" => 16,
        "U32" | "I32" | "F32" => 32,
        "U64" | "I64" | "F64" | "C64" => 64,
        _ => return None,
    })
}

/// The byte length a tensor of `dtype` and `shape` occupies, checked.
fn tensor_bytes(dtype: &str, shape: &[usize]) -> Option<u64> {
    let elements = shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(u64::try_from(dim).ok()?))?;
    let bits = elements.checked_mul(dtype_bits(dtype)?)?;
    bits.is_multiple_of(8).then_some(bits / 8)
}

/// Read the tensor shapes of one safetensors file from its JSON header.
///
/// Every declared tensor must occupy exactly `product(shape) * dtype` bytes
/// inside the file's data section, as the loader's `SafeTensors::deserialize`
/// requires. Without this a header alone could declare shapes far larger than
/// the file, and the cross-check would bound nothing: a few-KB checkpoint
/// would pass with any dims its `config.json` asks for.
pub(super) fn header_shapes(path: &Path) -> Result<HashMap<String, Vec<usize>>, String> {
    Ok(header_tensors(path)?
        .into_iter()
        .map(|(name, (_, shape))| (name, shape))
        .collect())
}

/// [`header_shapes`] with each tensor's safetensors dtype name, for the
/// quantization check that resolves every packed tensor from its header
/// (issue #4193).
pub(super) fn header_tensors(path: &Path) -> Result<HashMap<String, (String, Vec<usize>)>, String> {
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    let mut size = [0u8; 8];
    file.read_exact(&mut size)
        .map_err(|e| format!("read {} header size: {e}", path.display()))?;
    let size = u64::from_le_bytes(size);
    // The data section follows the 8-byte length and the header.
    let data_len = 8u64
        .checked_add(size)
        .and_then(|start| file_len.checked_sub(start))
        .filter(|_| size != 0 && size <= MAX_HEADER_BYTES)
        .ok_or_else(|| {
            format!(
                "{} has an invalid safetensors header size {size} for a {file_len}-byte file",
                path.display()
            )
        })?;
    let mut bytes = Vec::new();
    file.take(size)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("read {} header: {e}", path.display()))?;
    let header: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("parse {} header: {e}", path.display()))?;
    let object = header
        .as_object()
        .ok_or_else(|| format!("{} header is not an object", path.display()))?;
    let mut shapes = HashMap::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            continue;
        }
        let shape = entry
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| format!("{} tensor {name} has no shape", path.display()))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .and_then(|dim| usize::try_from(dim).ok())
                    .ok_or_else(|| format!("{} tensor {name} has a bad dim", path.display()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let dtype = entry
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let offsets = entry
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .and_then(|pair| match pair.as_slice() {
                [begin, end] => Some((begin.as_u64()?, end.as_u64()?)),
                _ => None,
            });
        let fits = match (tensor_bytes(dtype, &shape), offsets) {
            (Some(want), Some((begin, end))) => {
                begin <= end && end <= data_len && end - begin == want
            }
            _ => false,
        };
        if !fits {
            return Err(format!(
                "{} tensor {name} ({dtype} {shape:?}) does not match its data_offsets \
                 {offsets:?} in a {data_len}-byte data section",
                path.display()
            ));
        }
        shapes.insert(name.clone(), (dtype.to_string(), shape));
    }
    Ok(shapes)
}

/// The checkpoint files of `model_dir`: the single `model.safetensors`, or the
/// shards an index names, each a plain file name inside `model_dir`
/// ([`index_shard_path`], the loader's rule).
pub(super) fn checkpoint_files(model_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let single = model_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index_path = model_dir.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&index_path).map_err(|e| {
        format!(
            "{}: no model.safetensors and no readable index ({e})",
            model_dir.display()
        )
    })?;
    let index: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", index_path.display()))?;
    let map = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| format!("{} has no weight_map", index_path.display()))?;
    // A set, not `Vec::contains`: a hostile index may list a million names.
    let mut seen = std::collections::BTreeSet::new();
    let mut files: Vec<PathBuf> = Vec::new();
    for shard in map.values() {
        let shard = shard
            .as_str()
            .ok_or_else(|| format!("{} maps a tensor to a non-string", index_path.display()))?;
        let path = index_shard_path(model_dir, &index_path, shard)?;
        if seen.insert(path.clone()) {
            files.push(path);
        }
    }
    Ok(files)
}

/// The quantization `config.json` declares for the module of tensor `name`. A
/// mixed-width export packs some modules (an MoE router, a few layers' experts
/// or mixer projections) at their own width (issues #4200 and #4298), so each
/// tensor is checked at its module's spec. `None` means the module is dense.
pub(super) fn module_quant(quant: Option<&QuantConfig>, name: &str) -> Option<QuantConfig> {
    let q = quant?;
    match name
        .strip_suffix(".weight")
        .map(|m| q.plan().declared_for(m))
    {
        Some(Ok(Some(spec))) => Some(QuantConfig::affine(spec.bits, spec.group_size)),
        Some(Ok(None)) => None,
        _ => Some(q.clone()),
    }
}

/// Whether `shape` is a `[out, in]` projection, plain or MLX affine-packed.
pub(super) fn is_projection(
    shape: &[usize],
    out: usize,
    in_: usize,
    quant: Option<&QuantConfig>,
) -> bool {
    match shape {
        [o, i] if *o == out && *i == in_ => true,
        // `i` comes from an untrusted header, so its packed width is checked too.
        [o, i] => quant.is_some_and(|q| {
            *o == out
                && q.bits > 0
                && in_
                    .checked_mul(q.bits)
                    .is_some_and(|w| Some(w) == i.checked_mul(32))
        }),
        _ => false,
    }
}

/// Whether a rank-2 or stacked rank-3 projection is stored in MLX affine-packed
/// form. The leading dimensions are empty for `[out, in]` and `[experts]` for
/// `[experts, out, in]`.
pub(super) fn is_packed_projection(
    shape: &[usize],
    leading: &[usize],
    out: usize,
    in_: usize,
    quant: Option<&QuantConfig>,
) -> bool {
    let Some(q) = quant.filter(|q| q.bits > 0) else {
        return false;
    };
    let Some(width_bits) = in_.checked_mul(q.bits) else {
        return false;
    };
    if !width_bits.is_multiple_of(32) {
        return false;
    }
    let mut expected = leading.to_vec();
    expected.extend([out, width_bits / 32]);
    shape == expected
}

/// Validate the affine metadata paired with a packed projection. The loader
/// consumes both companions and dequantizes the whole rank-2 or rank-3 tensor,
/// so accepting only the packed base shape would still defer a malformed expert
/// bank until runtime.
pub(super) fn validate_affine_metadata(
    shapes: &HashMap<String, Vec<usize>>,
    name: &str,
    leading: &[usize],
    out: usize,
    in_: usize,
    quant: &QuantConfig,
) -> Result<(), String> {
    if quant.group_size == 0 || !in_.is_multiple_of(quant.group_size) {
        return Err(format!(
            "checkpoint tensor {name} is affine-packed but config.json group_size={} does not divide input width {in_}",
            quant.group_size
        ));
    }
    let stem = name
        .strip_suffix(".weight")
        .ok_or_else(|| format!("affine-packed checkpoint tensor {name} is not a `.weight`"))?;
    let mut expected = leading.to_vec();
    expected.extend([out, in_ / quant.group_size]);
    for suffix in ["scales", "biases"] {
        let companion = format!("{stem}.{suffix}");
        let got = shapes
            .get(&companion)
            .ok_or_else(|| format!("checkpoint has no tensor {companion}"))?;
        if got != &expected {
            return Err(format!(
                "checkpoint tensor {companion} has shape {got:?}, config.json implies {expected:?}"
            ));
        }
    }
    Ok(())
}

impl Config {
    /// Check every SSM dim against the checkpoint in `model_dir` (a no-op for
    /// a config without recurrent state). Called by [`Config::from_json`].
    ///
    /// Returns the Falcon-H1 checkpoint layout read from the `conv1d.weight`
    /// shapes (#3806), which decides which muP factors are already folded,
    /// and `None` for every other family.
    pub(crate) fn validate_recurrent_checkpoint(
        &self,
        model_dir: &Path,
    ) -> Result<Option<FalconH1Layout>, String> {
        // RWKV7 has no `SsmConfig`; its own reader checks every tensor it takes
        // (issue #3355).
        if self.rwkv7.is_some() {
            if self.weight_scheme != WeightScheme::Rwkv7 || !self.has_recurrent_state() {
                return Err(format!(
                    "an RWKV7 recurrent config cannot use the {:?} weight scheme",
                    self.weight_scheme
                ));
            }
            let mut shapes = HashMap::new();
            for file in checkpoint_files(model_dir)? {
                shapes.extend(header_shapes(&file)?);
            }
            return super::rwkv7_config::validate_checkpoint(self, &shapes).map(|()| None);
        }
        if self.rglru.is_some() {
            if !self.has_recurrent_state() {
                return Ok(None);
            }
            let mut shapes = HashMap::new();
            for file in checkpoint_files(model_dir)? {
                shapes.extend(header_shapes(&file)?);
            }
            return super::recurrent_gemma_checkpoint::validate_checkpoint(self, &shapes)
                .map(|()| None);
        }
        // Kimi-Linear has its own KDA + MLA + MoE tensor list (issue #3354).
        // Check it before the generic delta-rule branch below, whose
        // `validate_delta_checkpoint` rejects every weight scheme other than
        // Llama / Qwen35 and would otherwise mis-handle a KimiLinear config.
        if self.weight_scheme == WeightScheme::KimiLinear {
            let mut shapes = HashMap::new();
            for file in checkpoint_files(model_dir)? {
                shapes.extend(header_shapes(&file)?);
            }
            return super::kimi_linear_config::validate_checkpoint(self, &shapes).map(|()| None);
        }
        // An LFM2 short-conv hybrid checks its conv mixers, whose kernel sizes
        // the threaded state (issue #4200).
        if self.short_conv.is_some() && self.has_recurrent_state() {
            let mut shapes = HashMap::new();
            for file in checkpoint_files(model_dir)? {
                shapes.extend(header_shapes(&file)?);
            }
            return super::short_conv_checkpoint::validate_checkpoint(self, &shapes).map(|()| None);
        }
        // A GatedDeltaNet hybrid (Qwen3-Next / Qwen3.5) has its own tensor
        // contract (issue #3353).
        if self.delta.is_some() && self.has_recurrent_state() {
            return self.validate_delta_checkpoint(model_dir).map(|()| None);
        }
        let Some(ssm) = self.ssm.as_ref().filter(|_| self.has_recurrent_state()) else {
            return Ok(None);
        };
        let scheme_matches_kind = match ssm.kind {
            SsmKind::Mamba2 => matches!(
                self.weight_scheme,
                WeightScheme::Mamba2
                    | WeightScheme::NemotronH
                    | WeightScheme::FalconH1
                    | WeightScheme::GraniteMoeHybrid
            ),
            SsmKind::Mamba1 { .. } => matches!(
                self.weight_scheme,
                WeightScheme::Mamba1 | WeightScheme::Jamba
            ),
            SsmKind::Plamo2 { .. } => self.weight_scheme == WeightScheme::Plamo2,
        };
        if !scheme_matches_kind {
            return Err(format!(
                "a {:?} recurrent config cannot use the {:?} weight scheme",
                ssm.kind, self.weight_scheme
            ));
        }
        let mut shapes = HashMap::new();
        for file in checkpoint_files(model_dir)? {
            shapes.extend(header_shapes(&file)?);
        }
        if self.weight_scheme == WeightScheme::Plamo2 {
            return super::plamo2_config::validate_checkpoint(self, &shapes).map(|()| None);
        }
        let quant = self.quantization.as_ref();
        let (h, di, cd) = (self.hidden, ssm.d_inner(), ssm.conv_dim);
        let k = ssm.conv_kernel;
        let shape = |name: &str| -> Result<&Vec<usize>, String> {
            shapes
                .get(name)
                .ok_or_else(|| format!("checkpoint has no tensor {name}"))
        };
        let expect = |name: &str, ok: bool, want: String| -> Result<(), String> {
            if ok {
                Ok(())
            } else {
                Err(format!(
                    "checkpoint tensor {name} has shape {:?}, config.json implies {want}",
                    shapes.get(name)
                ))
            }
        };
        let proj = |name: &str, out: usize, in_: usize| -> Result<(), String> {
            let got = shape(name)?;
            let quant = module_quant(quant, name);
            let quant = quant.as_ref();
            let packed = is_packed_projection(got, &[], out, in_, quant);
            expect(
                name,
                is_projection(got, out, in_, quant),
                format!("[{out}, {in_}]"),
            )?;
            if packed {
                validate_affine_metadata(&shapes, name, &[], out, in_, quant.unwrap())?;
            }
            Ok(())
        };
        let stacked_proj =
            |name: &str, experts: usize, out: usize, in_: usize| -> Result<(), String> {
                let got = shape(name)?;
                let quant = module_quant(quant, name);
                let quant = quant.as_ref();
                let packed = is_packed_projection(got, &[experts], out, in_, quant);
                let plain = got.as_slice() == [experts, out, in_];
                expect(name, plain || packed, format!("[{experts}, {out}, {in_}]"))?;
                if packed {
                    validate_affine_metadata(&shapes, name, &[experts], out, in_, quant.unwrap())?;
                }
                Ok(())
            };
        let vector = |name: &str, len: usize| -> Result<(), String> {
            let ok = shape(name)?.as_slice() == [len];
            expect(name, ok, format!("[{len}]"))
        };
        // The recurrent state `ssm_h` is `H*P*N` f32 per layer, allocated on
        // the host and the device from the config alone. The shape checks
        // below bound `H*P` and `G*N` by the checkpoint, but not their
        // product, so a few-MB checkpoint with a wide `d_inner` and a wide
        // `state_size` could still ask for gigabytes of state per layer.
        // Bound it by the layer's own in_proj, which every real Mamba2 meets
        // with a wide margin (`N <= 2 * hidden_size` suffices).
        let state = di.checked_mul(ssm.state_size);
        let in_proj = ssm.in_proj_dim().checked_mul(h);
        if !matches!((state, in_proj), (Some(state), Some(in_proj)) if state <= in_proj) {
            return Err(format!(
                "SSM state D*N = {di} * {} exceeds the in_proj weight \
                 [{}, {h}] it is derived from",
                ssm.state_size,
                ssm.in_proj_dim()
            ));
        }
        let names = crate::weight_names::scheme_names(self.weight_scheme);
        let jamba = self.weight_scheme == WeightScheme::Jamba;
        // GraniteMoeHybrid (issue #4200) names its blocks like Jamba and also
        // ends every block, Mamba2 or attention, in a dense or MoE FFN.
        let granite = self.weight_scheme == WeightScheme::GraniteMoeHybrid;
        let every_block_ffn = jamba || granite;
        let named_blocks = self.falcon_h1.is_some() || every_block_ffn;
        let mut falcon_convs: Vec<(String, Vec<usize>)> = Vec::new();
        proj(names.embed, self.vocab, h)?;
        vector(names.final_norm, h)?;
        if !self.tie_word_embeddings {
            proj("lm_head.weight", self.vocab, h)?;
        }
        for li in 0..self.n_layers {
            let p = format!("{}{li}.", names.layer_stem);
            vector(&format!("{p}{}", names.input_layernorm), h)?;
            let m = format!("{p}{}.", if named_blocks { "mamba" } else { "mixer" });
            let attention = self.attn_layer_index(li).is_some();
            if attention {
                let m = format!("{p}{}.", if named_blocks { "self_attn" } else { "mixer" });
                for (name, out, input) in [
                    ("q_proj", self.n_q * self.head_dim, h),
                    ("k_proj", self.n_kv * self.head_dim, h),
                    ("v_proj", self.n_kv * self.head_dim, h),
                    ("o_proj", h, self.n_q * self.head_dim),
                ] {
                    proj(&format!("{m}{name}.weight"), out, input)?;
                    if self.qkv_bias {
                        vector(&format!("{m}{name}.bias"), out)?;
                    }
                }
                if !named_blocks {
                    continue;
                }
            }
            // Falcon-H1 and Jamba blocks normalize again before their FFN; a
            // Jamba MoE FFN is checked by the expert branch below.
            if named_blocks && (attention || every_block_ffn) {
                vector(&format!("{p}{}", names.post_attention_layernorm), h)?;
            }
            if named_blocks && (attention || every_block_ffn) && !self.is_moe_layer(li) {
                for (name, out, input) in [
                    (names.gate, self.inter, h),
                    (names.up, self.inter, h),
                    (names.down, h, self.inter),
                ] {
                    proj(&format!("{p}{name}"), out, input)?;
                    if self.mlp_bias {
                        let bias = name.replace(".weight", ".bias");
                        vector(&format!("{p}{bias}"), out)?;
                    }
                }
            }
            if self.is_moe_layer(li) {
                let moe = self
                    .moe
                    .as_ref()
                    .ok_or("a Nemotron-H E block has no MoE configuration")?;
                let mp = format!("{p}{}.", moe.weight_prefix);
                let router = moe
                    .names
                    .router
                    .unwrap_or_else(|| crate::weight_names::moe_router_stem(self.weight_scheme));
                proj(&format!("{mp}{router}.weight"), moe.n_experts, h)?;
                if matches!(
                    moe.scoring,
                    MoeScoring::Sigmoid {
                        correction_bias: true,
                        ..
                    }
                ) {
                    vector(&format!("{mp}{}", moe.names.correction_bias), moe.n_experts)?;
                }
                match moe.expert_act {
                    ExpertAct::SwiGlu | ExpertAct::ClampedSwiGlu { .. } | ExpertAct::GeGlu => {
                        for projection in ["gate_proj", "up_proj"] {
                            stacked_proj(
                                &format!("{mp}switch_mlp.{projection}.weight"),
                                moe.n_experts,
                                moe.intermediate,
                                h,
                            )?;
                        }
                        stacked_proj(
                            &format!("{mp}switch_mlp.down_proj.weight"),
                            moe.n_experts,
                            h,
                            moe.intermediate,
                        )?;
                    }
                    ExpertAct::Relu2 => {
                        stacked_proj(
                            &format!("{mp}switch_mlp.fc1.weight"),
                            moe.n_experts,
                            moe.intermediate,
                            h,
                        )?;
                        stacked_proj(
                            &format!("{mp}switch_mlp.fc2.weight"),
                            moe.n_experts,
                            h,
                            moe.intermediate,
                        )?;
                    }
                }
                if let (
                    Some(shared),
                    super::moe_families::SharedExpertLayout::LayerFusedGateUp { gate_up, down },
                ) = (moe.shared, moe.names.shared_layout)
                {
                    let fused = shared
                        .intermediate
                        .checked_mul(2)
                        .ok_or("the fused shared expert width overflows")?;
                    proj(&format!("{p}{gate_up}.weight"), fused, h)?;
                    proj(&format!("{p}{down}.weight"), h, shared.intermediate)?;
                } else if let Some(shared) = moe.shared {
                    let stem = if moe.expert_act == ExpertAct::Relu2 {
                        "shared_experts"
                    } else {
                        "shared_expert"
                    };
                    if moe.expert_act.has_gate() {
                        proj(
                            &format!("{mp}{stem}.gate_proj.weight"),
                            shared.intermediate,
                            h,
                        )?;
                    }
                    proj(
                        &format!("{mp}{stem}.up_proj.weight"),
                        shared.intermediate,
                        h,
                    )?;
                    proj(
                        &format!("{mp}{stem}.down_proj.weight"),
                        h,
                        shared.intermediate,
                    )?;
                    if shared.gated {
                        proj(&format!("{mp}shared_expert_gate.weight"), 1, h)?;
                    }
                }
                if !every_block_ffn {
                    continue;
                }
            }
            // A Jamba / GraniteMoeHybrid attention block has no recurrent mixer.
            if every_block_ffn && attention {
                continue;
            }
            if self.layer_mixer(li) == super::config::MixerKind::None {
                proj(&format!("{m}up_proj.weight"), self.inter, h)?;
                proj(&format!("{m}down_proj.weight"), h, self.inter)?;
                if self.mlp_bias {
                    vector(&format!("{m}up_proj.bias"), self.inter)?;
                    vector(&format!("{m}down_proj.bias"), h)?;
                }
                continue;
            }
            proj(&format!("{m}in_proj.weight"), ssm.in_proj_dim(), h)?;
            proj(&format!("{m}out_proj.weight"), h, di)?;
            if ssm.use_bias {
                vector(&format!("{m}in_proj.bias"), ssm.in_proj_dim())?;
            }
            if self.falcon_h1.as_ref().map_or(ssm.use_bias, |f| f.out_bias) {
                vector(&format!("{m}out_proj.bias"), h)?;
            }
            // torch `[C, 1, K]`, or the MLX conversion's `[C, K, 1]` (same bytes).
            let conv = format!("{m}conv1d.weight");
            let conv_shape = shape(&conv)?.as_slice();
            let ok = mlxcel_model_spec::layout::is_depthwise_conv_shape(conv_shape, cd, k);
            expect(&conv, ok, format!("[{cd}, 1, {k}]"))?;
            // The bytes agree, but the muP contract does not: Falcon-H1 reads
            // the orientation below to tell which factors are folded (#3806).
            if self.falcon_h1.is_some() {
                let dims = conv_shape.to_vec();
                falcon_convs.push((conv, dims));
            }
            if ssm.use_conv_bias {
                vector(&format!("{m}conv1d.bias"), cd)?;
            }
            match ssm.kind {
                SsmKind::Mamba2 => {
                    for name in ["dt_bias", "A_log", "D"] {
                        vector(&format!("{m}{name}"), ssm.n_heads)?;
                    }
                    if self.falcon_h1.as_ref().is_none_or(|f| f.rms_norm) {
                        vector(&format!("{m}norm.weight"), di)?;
                    }
                }
                SsmKind::Mamba1 { dt_rank, bcdt_norm } => {
                    if bcdt_norm == super::config::BcdtNorm::Weighted {
                        vector(&format!("{m}dt_layernorm.weight"), dt_rank)?;
                        vector(&format!("{m}b_layernorm.weight"), ssm.state_size)?;
                        vector(&format!("{m}c_layernorm.weight"), ssm.state_size)?;
                    }
                    proj(
                        &format!("{m}x_proj.weight"),
                        dt_rank + 2 * ssm.state_size,
                        di,
                    )?;
                    proj(&format!("{m}dt_proj.weight"), di, dt_rank)?;
                    vector(&format!("{m}dt_proj.bias"), di)?;
                    let a_log = format!("{m}A_log");
                    expect(
                        &a_log,
                        shape(&a_log)?.as_slice() == [di, ssm.state_size],
                        format!("[{di}, {}]", ssm.state_size),
                    )?;
                    vector(&format!("{m}D"), di)?;
                }
                SsmKind::Plamo2 { .. } => {
                    unreachable!("PLaMo 2 checkpoints are checked by plamo2_config")
                }
            }
        }
        let Some(falcon) = self.falcon_h1.as_ref() else {
            return Ok(None);
        };
        let dims = FalconH1ConvDims {
            d_ssm: di,
            n_groups: ssm.n_groups,
            d_state: ssm.state_size,
            d_conv: k,
        };
        falcon_h1_layout(
            falcon_convs
                .iter()
                .map(|(name, shape)| (name.as_str(), shape.as_slice())),
            dims,
            super::falcon_h1_config::raw_fold_is_identity(self, falcon),
        )
        .map(Some)
    }

    /// Check a GatedDeltaNet hybrid's dims against its checkpoint (issue #3353).
    ///
    /// The state `delta_s [Hv, Dk, Dv]` and conv tail `[K-1, conv_dim]` are
    /// allocated from the config alone, so they are bounded by the layer's
    /// projections here; the mixer and attention tensor shapes are checked so a
    /// config/checkpoint mismatch fails before a graph is emitted.
    fn validate_delta_checkpoint(&self, model_dir: &Path) -> Result<(), String> {
        let delta = self
            .delta
            .as_ref()
            .expect("a delta config carries a DeltaConfig");
        if !matches!(
            self.weight_scheme,
            WeightScheme::Llama | WeightScheme::Qwen35
        ) {
            return Err(format!(
                "a Qwen3-Next/Qwen3.5 delta config cannot use the {:?} weight scheme",
                self.weight_scheme
            ));
        }
        let mut shapes = HashMap::new();
        for file in checkpoint_files(model_dir)? {
            shapes.extend(header_shapes(&file)?);
        }
        let scheme = crate::weight_names::scheme_names(self.weight_scheme);
        // The checkpoint may nest the language model under another root
        // (`language_model.model.*`, #4191); resolve it once from the headers.
        let root = crate::checkpoint_root::CheckpointRoot::resolve(self.weight_scheme, &|name| {
            shapes.contains_key(name)
        })?;
        let li = (0..self.n_layers)
            .find(|&i| self.layer_mixer(i) == super::recurrent_config::MixerKind::GatedDelta)
            .ok_or("a delta config declares no linear_attention layer")?;
        let p = root.name(&format!("{}{li}.", scheme.layer_stem));
        let m = format!("{p}linear_attn.");
        let h = self.hidden;
        let (key_dim, value_dim, conv_dim) = (delta.key_dim(), delta.value_dim(), delta.conv_dim());
        let quant = self.quantization.as_ref();
        let shape = |name: &str| -> Result<&Vec<usize>, String> {
            shapes
                .get(name)
                .ok_or_else(|| format!("checkpoint has no tensor {name}"))
        };
        let expect = |name: &str, ok: bool, want: String| -> Result<(), String> {
            if ok {
                Ok(())
            } else {
                Err(format!(
                    "checkpoint tensor {name} has shape {:?}, config.json implies {want}",
                    shapes.get(name)
                ))
            }
        };
        let proj = |name: String, out: usize, in_: usize| -> Result<(), String> {
            let got = shape(&name)?;
            let quant = module_quant(quant, &name);
            expect(
                &name,
                is_projection(got, out, in_, quant.as_ref()),
                format!("[{out}, {in_}]"),
            )
        };
        if self.delta_fused_proj {
            proj(
                format!("{m}in_proj_qkvz.weight"),
                2 * key_dim + 2 * value_dim,
                h,
            )?;
            proj(format!("{m}in_proj_ba.weight"), 2 * delta.n_v_heads, h)?;
        } else {
            proj(format!("{m}in_proj_qkv.weight"), conv_dim, h)?;
            proj(format!("{m}in_proj_z.weight"), value_dim, h)?;
            proj(format!("{m}in_proj_b.weight"), delta.n_v_heads, h)?;
            proj(format!("{m}in_proj_a.weight"), delta.n_v_heads, h)?;
        }
        // torch `[C, 1, K]` or the MLX conversion's `[C, K, 1]` (same bytes,
        // #4191); the upload reshapes the MLX one to the graph's layout.
        let conv_name = format!("{m}conv1d.weight");
        expect(
            &conv_name,
            mlxcel_model_spec::layout::is_depthwise_conv_shape(
                shape(&conv_name)?,
                conv_dim,
                delta.conv_kernel,
            ),
            format!(
                "[{conv_dim}, 1, {k}] or [{conv_dim}, {k}, 1]",
                k = delta.conv_kernel
            ),
        )?;
        for (name, len) in [
            (format!("{m}dt_bias"), delta.n_v_heads),
            (format!("{m}A_log"), delta.n_v_heads),
            (format!("{m}norm.weight"), delta.head_v_dim),
        ] {
            expect(&name, shape(&name)?.as_slice() == [len], format!("[{len}]"))?;
        }
        proj(format!("{m}out_proj.weight"), h, value_dim)?;
        // Bound the per-layer state by the delta input projection.
        let state = delta
            .n_v_heads
            .checked_mul(delta.head_k_dim)
            .and_then(|n| n.checked_mul(delta.head_v_dim))
            .and_then(|n| {
                (delta.conv_kernel - 1)
                    .checked_mul(conv_dim)
                    .and_then(|c| n.checked_add(c))
            });
        let projection_bound = (2 * key_dim + 2 * value_dim).checked_mul(h);
        if !matches!((state, projection_bound), (Some(state), Some(bound)) if state <= bound) {
            return Err(format!(
                "delta state per layer = {delta:?} exceeds the layer's input projection"
            ));
        }
        // A full-attention layer's projections (the q gate doubles `q_proj`).
        if let Some(ai) = (0..self.n_layers).find(|&i| self.layer_mixer(i).has_attention()) {
            let ap = root.name(&format!("{}{ai}.", scheme.layer_stem));
            let d = self.head_dim;
            let q_width = if self.q_gate {
                2 * self.n_q * d
            } else {
                self.n_q * d
            };
            proj(format!("{ap}self_attn.q_proj.weight"), q_width, h)?;
            proj(format!("{ap}self_attn.k_proj.weight"), self.n_kv * d, h)?;
            proj(format!("{ap}self_attn.v_proj.weight"), self.n_kv * d, h)?;
            proj(format!("{ap}self_attn.o_proj.weight"), h, self.n_q * d)?;
            for name in ["q_norm", "k_norm"] {
                let full = format!("{ap}self_attn.{name}.weight");
                expect(&full, shape(&full)?.as_slice() == [d], format!("[{d}]"))?;
            }
        }
        Ok(())
    }
}

/// Read a gated-delta (Qwen3-Next / Qwen3.5) checkpoint's norm convention
/// (#4191). The raw Hugging Face export stores every RMSNorm weight as an
/// offset from one, applied as `(1 + w)`; an mlx-lm / mlx-vlm conversion has
/// already added the one, so its norms are plain `w`. The conversion moves the
/// conv1d out of the PyTorch layout in the same pass, which is the signal the
/// MLX sanitize reads (`mlxcel_model_spec::layout::is_raw_conv1d_layout`).
pub(crate) fn adopt_delta_norm_layout(config: &mut Config, model_dir: &Path) -> Result<(), String> {
    if config.delta.is_none() || !config.norm_one_plus {
        return Ok(());
    }
    let mut raw = false;
    let mut convs = 0usize;
    for file in checkpoint_files(model_dir)? {
        for (name, shape) in header_shapes(&file)? {
            if name.ends_with("linear_attn.conv1d.weight") {
                convs += 1;
                raw |= mlxcel_model_spec::layout::is_raw_conv1d_layout(&shape);
            }
        }
    }
    if convs > 0 && !raw {
        config.norm_one_plus = false;
        if let Some(qk) = config.qk_norm.as_mut() {
            qk.one_plus = false;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hostile packed width must not wrap into the expected one: with
    /// wrapping math `(2^59 + 2) * 32` equals `16 * 4` (hidden 16 at 4 bits).
    #[test]
    fn projection_packed_width_does_not_wrap() {
        let q = Some(QuantConfig::affine(4, 16));
        assert!(
            is_projection(&[8, 2], 8, 16, q.as_ref()),
            "16 * 4 / 32 = 2 words"
        );
        assert!(!is_projection(&[8, (1usize << 59) + 2], 8, 16, q.as_ref()));
    }

    #[test]
    fn tensor_bytes_is_checked_and_knows_sub_byte_dtypes() {
        assert_eq!(tensor_bytes("F32", &[3, 5]), Some(60));
        assert_eq!(tensor_bytes("BF16", &[]), Some(2));
        assert_eq!(tensor_bytes("F4", &[4]), Some(2));
        assert_eq!(tensor_bytes("F4", &[3]), None, "a partial byte");
        assert_eq!(tensor_bytes("F32", &[usize::MAX, 2]), None, "overflow");
        assert_eq!(tensor_bytes("Q4_K", &[4]), None, "unknown dtype");
    }

    #[test]
    fn stacked_affine_projection_requires_exact_companion_shapes() {
        let quant = QuantConfig::affine(4, 8);
        let name = "backbone.layers.2.mixer.switch_mlp.fc1.weight";
        let stem = name.strip_suffix(".weight").unwrap();
        let mut shapes = HashMap::from([
            (name.to_string(), vec![8, 12, 2]),
            (format!("{stem}.scales"), vec![8, 12, 2]),
            (format!("{stem}.biases"), vec![8, 12, 2]),
        ]);
        assert!(is_packed_projection(
            shapes.get(name).unwrap(),
            &[8],
            12,
            16,
            Some(&quant)
        ));
        validate_affine_metadata(&shapes, name, &[8], 12, 16, &quant).unwrap();

        shapes.insert(format!("{stem}.scales"), vec![8, 12, 1]);
        let error = validate_affine_metadata(&shapes, name, &[8], 12, 16, &quant).unwrap_err();
        assert!(error.contains("scales") && error.contains("[8, 12, 2]"));
    }

    /// An OptiQ Qwen3.5 export stores some `linear_attn` projections at 8 bits
    /// under a 4-bit default (issue #4298).
    #[test]
    fn a_mixed_width_delta_projection_is_checked_at_its_declared_width() {
        let module = "language_model.model.layers.0.linear_attn.in_proj_qkv";
        let config = |declared: bool| {
            let mut v: serde_json::Value =
                serde_json::from_str(include_str!("../../assets/qwen3-5-moe-tiny/config.json"))
                    .unwrap();
            v["quantization"] = serde_json::json!({"bits": 4, "group_size": 8});
            if declared {
                v["quantization"][module] = serde_json::json!({"bits": 8, "group_size": 8});
            }
            Config::from_json_str(&v.to_string()).unwrap()
        };
        let m = "language_model.model.layers.0.linear_attn.";
        let mut shapes: Vec<(String, Vec<usize>)> = [
            ("in_proj_qkv.weight", vec![16, 2]),
            ("in_proj_z.weight", vec![8, 1]),
            ("in_proj_b.weight", vec![2, 1]),
            ("in_proj_a.weight", vec![2, 1]),
            ("conv1d.weight", vec![16, 4, 1]),
            ("dt_bias", vec![2]),
            ("A_log", vec![2]),
            ("norm.weight", vec![4]),
            ("out_proj.weight", vec![8, 1]),
        ]
        .into_iter()
        .map(|(name, shape)| (format!("{m}{name}"), shape))
        .collect();
        let embed = "language_model.model.embed_tokens.weight";
        shapes.push((embed.to_string(), vec![10, 8]));
        let attention = [
            ("q_proj", vec![16, 1]),
            ("k_proj", vec![4, 1]),
            ("v_proj", vec![4, 1]),
            ("o_proj", vec![8, 1]),
            ("q_norm", vec![4]),
            ("k_norm", vec![4]),
        ];
        for (name, shape) in attention {
            let name = format!("language_model.model.layers.1.self_attn.{name}.weight");
            shapes.push((name, shape));
        }
        let dir = tempfile::tempdir().unwrap();
        super::super::recurrent_tests::write_safetensors(
            &dir.path().join("model.safetensors"),
            &shapes,
        );
        config(true)
            .validate_recurrent_checkpoint(dir.path())
            .expect("the declared width is honored");
        let error = config(false)
            .validate_recurrent_checkpoint(dir.path())
            .unwrap_err();
        assert!(error.contains(module), "{error}");
    }
}
