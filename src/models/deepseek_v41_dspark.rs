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

//! DeepSeek-V4.1 bundled DSpark drafter (issue #3262).
//!
//! Every DeepSeek-V4.1 checkpoint ships `num_nextn_predict_layers` DSpark
//! stages under `mtp.{0..n-1}.*`. Each stage is a V4.1 block with a
//! cross-attention layer that reads a projection of the target's
//! HyperConnection-mean hidden states, so the same checkpoint is passed as
//! both `-m` and `--draft-model`. This module is the binary-side drafter: it
//! imports the V4.1 decoder pieces (`V41Moe`, `V41LayerCache`, `V41Rope`,
//! `fake_quant_fp8_ue8m0`, the HyperConnections and
//! `crate::models::deepseek_v41::hc_collapse`) rather than copying them, and
//! implements [`Drafter`] as a DFlash-kind drafter driven by
//! [`VanillaMarkovHead`].
//!
//! Ported from mlx-vlm's
//! [deepseek_v41_dspark](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/deepseek_v41_dspark/deepseek_v41_dspark.py)
//! and its base
//! [deepseek_v4_dspark](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/deepseek_v4_dspark/deepseek_v4_dspark.py)
//! (Neywa-Labs/mlx-vlm#2678), with the target-side transaction from
//! [deepseek_v41/language.py](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/deepseek_v41/language.py).
//!
//! Layout:
//!
//! * [`DeepseekV41DsparkConfig`] reads the published `dspark_*` fields from a
//!   target checkpoint, or the flat `DeepseekV4DsparkConfig` layout from a
//!   split `deepseek_v41_dspark` directory.
//! * [`sanitize_dspark_weights`] maps `mtp.N.*` onto `stages.N.*`, repacks the
//!   native `.scale` sidecars, stacks the MoE experts and drops the unused
//!   confidence head.
//! * [`DSparkAttention`] / [`DsparkStage`] are the V4.1 cross-attention stage.
//! * [`DeepseekV41DsparkDrafter`] binds the target's embedding table and LM
//!   head and proposes a block through [`VanillaMarkovHead`].

use std::path::Path;

use mlxcel_core::drafter::dflash::drafter::sampler_is_greedy;
use mlxcel_core::drafter::dflash::markov::VanillaMarkovHead;
use mlxcel_core::drafter::{DeepseekV41DsparkBinding, Drafter, DrafterError, DrafterKind};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::layers::RMSNorm;
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::{WeightMap, load_weights_from_dir_index_filtered};
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::deepseek_v4::hyper::{HyperConnection, hc_expand};
use crate::models::deepseek_v41::{
    ModelArgs, V41Moe, V41Rope, fake_quant_fp8_ue8m0, hc_collapse, repack_source_weight,
    split_o_a_groups,
};
use crate::models::switch_layers::{SwitchLinear, prepare_gather_indices};

fn drafter_config_error(reason: String) -> DrafterError {
    DrafterError::Config(reason)
}

fn load_failed(reason: String) -> DrafterError {
    DrafterError::LoadFailed { reason }
}

/// The DSpark fields of a DeepSeek-V4.1 config, plus the two derived block
/// widths.
#[derive(Debug, Clone)]
pub(crate) struct DeepseekV41DsparkConfig {
    /// The target checkpoint's normalized geometry (all 40 layers).
    pub target: ModelArgs,
    /// The one-layer draft copy every stage is built from.
    pub draft: ModelArgs,
    /// Number of bundled stages (`num_nextn_predict_layers`, or
    /// `n_mtp_layers` on a split directory).
    pub stages: usize,
    /// Rank of the Markov token-transition head.
    pub markov_rank: usize,
    /// Learned noise id stamped into the proposal positions.
    pub mask_token_id: i32,
    /// Layers whose HyperConnection-mean input the stages read.
    pub target_layer_ids: Vec<usize>,
    /// Trained verify width in rows, anchor included (`dspark_block_size + 1`).
    pub verify_block: usize,
    /// Width the drafter runs at when `--draft-block-size` is not passed.
    ///
    /// The binary crate's `resolve_draft_block_size_detailed` reads the same
    /// value through `peek_deepseek_v41_dspark_configured_block_size`, so the
    /// field is consumed there rather than here; keep it so the config parse
    /// and the CLI peek cannot drift.
    #[allow(dead_code)]
    pub runtime_block: usize,
    /// Checkpoint quantization, for the unified loaders.
    pub group_size: i32,
    pub bits: i32,
}

fn json_usize(value: &serde_json::Value, key: &str) -> Option<usize> {
    value
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
}

fn json_i64(value: &serde_json::Value, key: &str) -> Option<i64> {
    value.get(key).and_then(serde_json::Value::as_i64)
}

/// Read `key` at the root first, then under `text_config`.
fn scoped_usize(config: &serde_json::Value, key: &str) -> Option<usize> {
    json_usize(config, key).or_else(|| {
        config
            .get("text_config")
            .and_then(|text| json_usize(text, key))
    })
}

fn scoped_i64(config: &serde_json::Value, key: &str) -> Option<i64> {
    json_i64(config, key).or_else(|| {
        config
            .get("text_config")
            .and_then(|text| json_i64(text, key))
    })
}

fn scoped_usize_vec(config: &serde_json::Value, key: &str) -> Option<Vec<usize>> {
    let read = |value: &serde_json::Value| {
        value
            .get(key)
            .and_then(serde_json::Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(serde_json::Value::as_u64)
                    .map(|n| n as usize)
                    .collect::<Vec<_>>()
            })
    };
    read(config).or_else(|| config.get("text_config").and_then(read))
}

impl DeepseekV41DsparkConfig {
    /// Parse a target checkpoint's `config.json`, or a split
    /// `deepseek_v41_dspark` directory's.
    pub(crate) fn from_dir(dir: &Path) -> Result<Self, String> {
        let raw = std::fs::read(dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let json: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        Self::from_json(&json)
    }

    pub(crate) fn from_json(json: &serde_json::Value) -> Result<Self, String> {
        let model_type = json
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("deepseek_v41");
        let target = serde_json::from_value::<ModelArgs>(json.clone())
            .map_err(|e| format!("Failed to parse the DeepSeek-V4.1 config: {e}"))?
            .normalized()?;

        let stages = scoped_usize(json, "n_mtp_layers")
            .filter(|&n| n > 0)
            .or_else(|| scoped_usize(json, "num_nextn_predict_layers"))
            .unwrap_or(0);
        if stages == 0 {
            return Err(
                "the config declares no DSpark stages (num_nextn_predict_layers is 0); \
                 pass a DeepSeek-V4.1 checkpoint that bundles its mtp.* head"
                    .into(),
            );
        }
        let verify_block = match scoped_usize(json, "block_size").filter(|&n| n > 0) {
            Some(block) => block,
            None => {
                let proposals = scoped_usize(json, "dspark_block_size").unwrap_or(0);
                if proposals == 0 {
                    return Err(
                        "the config declares neither block_size nor dspark_block_size; the \
                         DSpark verify width cannot be derived"
                            .into(),
                    );
                }
                proposals
                    .checked_add(1)
                    .ok_or("DSpark verify width overflow")?
            }
        };
        if verify_block < 2 {
            return Err(format!(
                "the DSpark verify width is {verify_block}; at least 2 rows (an anchor and one \
                 proposal) are required"
            ));
        }
        let runtime_block = scoped_usize(json, "runtime_block_size")
            .filter(|&n| n > 0)
            .unwrap_or(verify_block.min(2));
        let mask_token_id = match scoped_i64(json, "mask_token_id") {
            Some(id) if id >= 0 => {
                i32::try_from(id).map_err(|_| format!("mask_token_id {id} does not fit in i32"))?
            }
            _ => i32::try_from(scoped_i64(json, "dspark_noise_token_id").unwrap_or(0))
                .map_err(|_| "dspark_noise_token_id does not fit in i32".to_string())?,
        };
        if mask_token_id < 0 || mask_token_id as usize >= target.vocab_size {
            return Err(format!(
                "the DSpark mask token id {mask_token_id} is outside the target vocabulary \
                 [0, {})",
                target.vocab_size
            ));
        }
        let markov_rank = scoped_usize(json, "markov_rank")
            .filter(|&n| n > 0)
            .or_else(|| scoped_usize(json, "dspark_markov_rank"))
            .unwrap_or(256);
        let mut target_layer_ids = scoped_usize_vec(json, "target_layer_ids")
            .filter(|ids| !ids.is_empty())
            .or_else(|| scoped_usize_vec(json, "dspark_target_layer_ids"))
            .unwrap_or_default();
        if target_layer_ids.is_empty() {
            return Err(
                "the config declares no DSpark target taps (dspark_target_layer_ids); the \
                 drafter has no hidden input to read"
                    .into(),
            );
        }
        // The target returns its captures in ascending layer order, so the
        // concatenation the drafter's `main_proj` reads is ascending too. Sort
        // here rather than trusting the declaration's order, and refuse a
        // duplicate: it would build a `main_proj` input narrower than the
        // checkpoint expects.
        target_layer_ids.sort_unstable();
        if target_layer_ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(format!(
                "the DSpark target taps {target_layer_ids:?} contain a duplicate; each layer is \
                 captured once"
            ));
        }
        for &layer in &target_layer_ids {
            if layer >= target.num_hidden_layers {
                return Err(format!(
                    "DSpark target tap {layer} is out of range for {} layers",
                    target.num_hidden_layers
                ));
            }
        }
        let n_routed_experts = scoped_usize(json, "dspark_n_routed_experts")
            .filter(|&n| n > 0)
            .unwrap_or(target.n_routed_experts);
        let num_experts_per_tok = scoped_usize(json, "dspark_num_experts_per_tok")
            .filter(|&n| n > 0)
            .unwrap_or(target.num_experts_per_tok);

        // The stage is one V4.1 block: no compression source, no indexer, no
        // engram, and the DSpark expert counts.
        let mut draft = target.clone();
        draft.model_type = model_type.to_string();
        draft.num_hidden_layers = 1;
        draft.compress_ratios = vec![0];
        draft.kv_source_layer_ids.clear();
        draft.index_source_layer_ids.clear();
        draft.engram_layer_ids.clear();
        draft.engram_num_embeddings.clear();
        draft.dspark_target_layer_ids.clear();
        draft.num_nextn_predict_layers = 0;
        // The target's candidate source is a layer index; one layer cannot
        // hold it.
        draft.candidate_source_layer_id = -1;
        draft.n_routed_experts = n_routed_experts;
        draft.num_experts_per_tok = num_experts_per_tok;
        let draft = draft.normalized()?;

        let (group_size, bits) = target
            .quantization_block()
            .map(|quant| (quant.group_size, quant.bits))
            .unwrap_or((64, 4));
        Ok(Self {
            target,
            draft,
            stages,
            markov_rank,
            mask_token_id,
            target_layer_ids,
            verify_block,
            runtime_block,
            group_size,
            bits,
        })
    }

    fn vocab_size(&self) -> usize {
        self.target.vocab_size
    }
}

/// Whether `name` belongs to a DeepSeek-V4.1 DSpark head. Used by the
/// index-filtered loader, so a 238 GB target checkpoint reads only its `mtp.*`
/// stages instead of the whole backbone.
pub(crate) fn is_dspark_weight_name(name: &str) -> bool {
    let name = name.strip_prefix("language_model.").unwrap_or(name);
    ["mtp.", "stages.", "markov_head.", "confidence_head."]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// Map a stage body's native DeepSeek names onto the canonical names the
/// imported V4.1 modules read.
fn rename_stage_body(body: &str) -> String {
    let body = format!(".{body}");
    body.replace(".attn.wo_a.", ".self_attn.o_a_proj.")
        .replace(".attn.wo_b.", ".self_attn.o_b_proj.")
        .replace(".attn.wq_a.", ".self_attn.q_a_proj.")
        .replace(".attn.wq_b.", ".self_attn.q_b_proj.")
        .replace(".attn.wkv.", ".self_attn.kv_proj.")
        .replace(".attn.wgate.", ".self_attn.gate_proj.")
        .replace(".attn.q_norm.", ".self_attn.q_a_norm.")
        .replace(".attn.kv_norm.", ".self_attn.kv_norm.")
        .replace(".attn.attn_sink", ".self_attn.sinks")
        .replace(".attn.sinks", ".self_attn.sinks")
        .replace(".attn_sink", ".self_attn.sinks")
        .replace(".attn.", ".self_attn.")
        .replace(".ffn.gate.bias", ".mlp.gate.e_score_correction_bias")
        .replace(".ffn.shared_experts.w1.", ".mlp.shared_experts.gate_proj.")
        .replace(".ffn.shared_experts.w2.", ".mlp.shared_experts.down_proj.")
        .replace(".ffn.shared_experts.w3.", ".mlp.shared_experts.up_proj.")
        .replace(".ffn.", ".mlp.")
        .replace(".attn_norm.", ".input_layernorm.")
        .replace(".ffn_norm.", ".post_attention_layernorm.")
        .replace(".hc_attn_fn", ".attn_hc.fn")
        .replace(".hc_attn_base", ".attn_hc.base")
        .replace(".hc_attn_scale", ".attn_hc.scale")
        .replace(".hc_ffn_fn", ".ffn_hc.fn")
        .replace(".hc_ffn_base", ".ffn_hc.base")
        .replace(".hc_ffn_scale", ".ffn_hc.scale")
        .trim_start_matches('.')
        .to_string()
}

/// Rename the Markov head's two factors.
fn rename_markov(body: &str) -> String {
    body.replace("markov_head.embed.", "markov_head.markov_w1.")
        .replace("markov_head.head.", "markov_head.markov_w2.")
}

/// Split a `mtp.N.*` / `stages.N.*` / `markov_head.*` map into the canonical
/// stage layout.
fn collect_stage_parts(raw: &WeightMap, stage_count: usize) -> (Vec<WeightMap>, WeightMap) {
    let mut stages: Vec<WeightMap> = Vec::new();
    let mut global: WeightMap = WeightMap::new();
    for (key, value) in raw {
        let key = key.strip_prefix("language_model.").unwrap_or(key);
        if key.starts_with("markov_head.") || key.starts_with("confidence_head.") {
            global.insert(key.to_string(), mlxcel_core::copy(value));
            continue;
        }
        let rest = key
            .strip_prefix("mtp.")
            .or_else(|| key.strip_prefix("stages."));
        let Some(rest) = rest else {
            continue;
        };
        let Some((stage, body)) = rest.split_once('.') else {
            continue;
        };
        let Ok(stage) = stage.parse::<usize>() else {
            continue;
        };
        if stage >= stage_count {
            continue;
        }
        if stages.len() <= stage {
            stages.resize_with(stage + 1, WeightMap::new);
        }
        if body.starts_with("confidence_head.") {
            continue;
        }
        if body.starts_with("markov_head.") {
            global.insert(rename_markov(body), mlxcel_core::copy(value));
            continue;
        }
        stages[stage].insert(rename_stage_body(body), mlxcel_core::copy(value));
    }
    (stages, global)
}

/// Repack every native `.scale` sidecar in one stage map, leaving the
/// hyper-connection gate scales (which have no `.weight` sibling) alone.
fn repack_stage_sidecars(stage: &mut WeightMap) {
    let stems: Vec<String> = stage
        .keys()
        .filter_map(|key| key.strip_suffix(".scale").map(str::to_string))
        .filter(|stem| stage.contains_key(&format!("{stem}.weight")))
        .collect();
    for stem in stems {
        let weight = stage
            .remove(&format!("{stem}.weight"))
            .expect("stem came from a present weight");
        let scale = stage
            .remove(&format!("{stem}.scale"))
            .expect("stem came from a present scale");
        let (packed, scales) = repack_source_weight(&weight, &scale);
        stage.insert(format!("{stem}.weight"), packed);
        stage.insert(format!("{stem}.scales"), scales);
    }
}

/// Stack the per-expert planes of one stage's MoE into the SwitchLinear
/// layout the V4.1 MoE loader expects.
fn stack_stage_experts(stage: &mut WeightMap, n_experts: usize) -> Result<(), String> {
    // Already-stacked layouts: `experts.{gate,down,up}_proj.*` moves onto
    // `switch_mlp.*`.
    for projection in ["gate_proj", "down_proj", "up_proj"] {
        for suffix in ["weight", "scales", "biases"] {
            for from in [
                format!("mlp.experts.{projection}.{suffix}"),
                format!("mlp.experts.switch_mlp.{projection}.{suffix}"),
            ] {
                if let Some(value) = stage.remove(&from) {
                    stage.insert(format!("mlp.switch_mlp.{projection}.{suffix}"), value);
                }
            }
        }
    }

    let prefix = "mlp.experts".to_string();
    for (source, destination) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
        for suffix in ["weight", "scales", "biases"] {
            let key0 = format!("{prefix}.0.{source}.{suffix}");
            if !stage.contains_key(&key0) {
                continue;
            }
            let mut planes: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(n_experts);
            for expert in 0..n_experts {
                let key = format!("{prefix}.{expert}.{source}.{suffix}");
                let Some(value) = stage.remove(&key) else {
                    return Err(format!(
                        "{key}: the checkpoint provides fewer than {n_experts} experts; the \
                         DSpark stage expects every expert"
                    ));
                };
                planes.push(value);
            }
            let refs: Vec<*const MlxArray> = planes
                .iter()
                .map(|plane| &**plane as *const MlxArray)
                .collect();
            // SAFETY: every pointer names a live array of the same shape for
            // the duration of the call.
            let stacked = mlxcel_core::stack(&refs, 0);
            stage.insert(format!("mlp.switch_mlp.{destination}.{suffix}"), stacked);
        }
    }
    // Any per-expert key left behind is a suffix the loop does not know;
    // drop it rather than letting it reach the loader.
    stage.retain(|key, _| !key.starts_with(&format!("{prefix}.")));
    Ok(())
}

/// Canonicalize a raw DeepSeek-V4.1 DSpark head into the map the drafter
/// builds from.
///
/// * `mtp.N.*` / `stages.N.*` becomes `stages.N.*` with the imported V4.1
///   module names.
/// * The Markov head becomes global `markov_head.markov_w1/w2.*`; a dense
///   factor is promoted to f32 as upstream does, a quantized one is left
///   packed so it loads through the unified loaders.
/// * Native `.scale` sidecars are repacked into MLX's quantized layout, the
///   routed experts are stacked, `mlp.gate.weight` is promoted to f32, and a
///   flattened 2-D `o_a_proj` is split into `[o_groups, o_lora_rank, -1]`.
/// * `confidence_head.*` is dropped: the round loop never reads it.
pub(crate) fn sanitize_dspark_weights(
    raw: &WeightMap,
    config: &DeepseekV41DsparkConfig,
) -> Result<WeightMap, String> {
    if config.stages > raw.len() {
        return Err(format!(
            "too few weight tensors for {} DSpark stages",
            config.stages
        ));
    }
    let (stages, mut global) = collect_stage_parts(raw, config.stages);
    if stages.len() < config.stages {
        return Err(format!(
            "the checkpoint provides {} DSpark stage(s) but the config declares {}",
            stages.len(),
            config.stages
        ));
    }

    let o_groups = config.target.o_groups;
    let mut out: WeightMap = WeightMap::new();
    for (stage_index, mut stage) in stages.into_iter().enumerate() {
        let prefix = format!("stages.{stage_index}");
        repack_stage_sidecars(&mut stage);
        stage.retain(|key, _| !key.starts_with("confidence_head."));
        stack_stage_experts(&mut stage, config.draft.n_routed_experts)?;

        // Router weights are held in f32, exactly once at load.
        let gate = "mlp.gate.weight".to_string();
        if let Some(weight) = stage.remove(&gate) {
            let promoted = if mlxcel_core::array_dtype(&weight) != mlxcel_core::dtype::FLOAT32 {
                mlxcel_core::astype(&weight, mlxcel_core::dtype::FLOAT32)
            } else {
                weight
            };
            stage.insert(gate, promoted);
        }
        // The grouped output projection plane is stored flat in native
        // checkpoints; the SwitchLinear loader wants one plane per group.
        for suffix in ["weight", "scales", "biases"] {
            let key = format!("self_attn.o_a_proj.{suffix}");
            if let Some(value) = stage.remove(&key) {
                let value = if mlxcel_core::array_shape(&value).len() == 2 {
                    split_o_a_groups(&value, o_groups)?
                } else {
                    value
                };
                stage.insert(key, value);
            }
        }

        for (key, value) in stage {
            out.insert(format!("{prefix}.{key}"), value);
        }
    }

    for (key, value) in global.drain() {
        if key.starts_with("confidence_head.") {
            continue;
        }
        out.insert(rename_markov(&key), value);
    }
    // Dense Markov factors are promoted to f32 once, as upstream's
    // `astype(mx.float32)` does; a quantized factor keeps its packed planes so
    // `VanillaMarkovHead` loads it through the unified loaders, which is what
    // the MLX 2-bit pack needs.
    let dense_markov: Vec<String> = out
        .keys()
        .filter(|key| key.starts_with("markov_head.") && key.ends_with(".weight"))
        .cloned()
        .collect();
    for key in dense_markov {
        let Some(factor) = key
            .strip_prefix("markov_head.")
            .and_then(|rest| rest.strip_suffix(".weight"))
        else {
            continue;
        };
        if out.contains_key(&format!("markov_head.{factor}.scales")) {
            continue;
        }
        let value = out.remove(&key).expect("key came from the map");
        if mlxcel_core::array_dtype(&value) == mlxcel_core::dtype::FLOAT32 {
            out.insert(key, value);
        } else {
            out.insert(
                key,
                mlxcel_core::astype(&value, mlxcel_core::dtype::FLOAT32),
            );
        }
    }
    Ok(out)
}

/// The per-stage context K/V cache (upstream `RotatingKVCache`).
struct DsparkKvCache {
    kv: Option<UniquePtr<MlxArray>>,
    offset: i32,
}

impl DsparkKvCache {
    fn new() -> Self {
        Self {
            kv: None,
            offset: 0,
        }
    }

    /// Append the context rows and return the newest `window` of them.
    fn append(&mut self, kv: &MlxArray, window: i32) -> UniquePtr<MlxArray> {
        self.offset += mlxcel_core::array_shape(kv)[2];
        let all = match self.kv.take() {
            Some(previous) => mlxcel_core::concatenate(&previous, kv, 2),
            None => mlxcel_core::copy(kv),
        };
        let total = mlxcel_core::array_shape(&all)[2];
        let keep = total.min(window);
        let windowed = mlxcel_core::utils::slice_axis(&all, 2, total - keep, total);
        self.kv = Some(mlxcel_core::copy(&windowed));
        windowed
    }
}

/// Upstream `DSparkAttention`: V4.1 window attention with the target's
/// projected hidden as the accumulated KV context and the draft block as
/// non-causal queries.
struct DSparkAttention {
    num_heads: i32,
    head_dim: i32,
    o_groups: i32,
    o_lora_rank: i32,
    window: i32,
    scale: f32,
    q_a_proj: UnifiedLinear,
    q_a_norm: RMSNorm,
    q_b_proj: UnifiedLinear,
    kv_proj: UnifiedLinear,
    kv_norm: RMSNorm,
    o_a_proj: SwitchLinear,
    o_b_proj: UnifiedLinear,
    sinks: UniquePtr<MlxArray>,
    rope: V41Rope,
}

impl DSparkAttention {
    fn from_weights(
        weights: &WeightMap,
        config: &DeepseekV41DsparkConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let args = &config.draft;
        let sinks = weights
            .get(&format!("{prefix}.sinks"))
            .map(|value| mlxcel_core::copy(value))
            .ok_or_else(|| format!("Weight not found: {prefix}.sinks"))?;
        let sink_shape = mlxcel_core::array_shape(&sinks);
        if sink_shape != [args.num_attention_heads as i32] {
            return Err(format!(
                "{prefix}.sinks: expected [{}], got {sink_shape:?}",
                args.num_attention_heads
            ));
        }
        Ok(Self {
            num_heads: args.num_attention_heads as i32,
            head_dim: args.head_dim as i32,
            o_groups: args.o_groups as i32,
            o_lora_rank: args.o_lora_rank as i32,
            window: args.sliding_window as i32,
            scale: (args.head_dim as f32).powf(-0.5),
            q_a_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_a_proj"),
                config.group_size,
                config.bits,
            )?,
            q_a_norm: RMSNorm::new(
                weights
                    .get(&format!("{prefix}.q_a_norm.weight"))
                    .map(|value| mlxcel_core::copy(value))
                    .ok_or_else(|| format!("Weight not found: {prefix}.q_a_norm.weight"))?,
                args.rms_norm_eps,
            ),
            q_b_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_b_proj"),
                config.group_size,
                config.bits,
            )?,
            kv_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.kv_proj"),
                config.group_size,
                config.bits,
            )?,
            kv_norm: RMSNorm::new(
                weights
                    .get(&format!("{prefix}.kv_norm.weight"))
                    .map(|value| mlxcel_core::copy(value))
                    .ok_or_else(|| format!("Weight not found: {prefix}.kv_norm.weight"))?,
                args.rms_norm_eps,
            ),
            o_a_proj: SwitchLinear::from_weights(
                weights,
                &format!("{prefix}.o_a_proj"),
                config.group_size,
                config.bits,
            )?,
            o_b_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.o_b_proj"),
                config.group_size,
                config.bits,
            )?,
            sinks,
            rope: V41Rope::new(args.qk_rope_head_dim, args.rope_theta, None)?,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        context: &MlxArray,
        cache: &mut DsparkKvCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let count = mlxcel_core::array_shape(context)[1];
        let offset = cache.offset;

        let context =
            fake_quant_fp8_ue8m0(context, 32).expect("the target hidden width is a multiple of 32");
        // Rope the context as a rank-3 `[B, S, D]` tensor: `V41Rope::apply`
        // rotates along the second-to-last axis, which is S here, and transposes
        // a rank-4 input on the assumption that it is `[B, L, H, D]` (upstream
        // rotates `[B, 1, S, D]` directly along S). Adding the head axis after
        // rotation keeps both conventions exact.
        let kv = self.kv_norm.forward(&self.kv_proj.forward(&context));
        let kv = self.rope.apply(&kv, offset, 1.0, false);
        let kv = mlxcel_core::expand_dims(&kv, 1);
        let kv = fake_quant_fp8_ue8m0(&kv, 32).expect("head width is a multiple of 32");
        let kv = cache.append(&kv, self.window);

        let q = fake_quant_fp8_ue8m0(x, 32).expect("hidden width is a multiple of 32");
        let q = self.q_a_norm.forward(&self.q_a_proj.forward(&q));
        let q = fake_quant_fp8_ue8m0(&q, 32).expect("q lora width is a multiple of 32");
        let q = self.q_b_proj.forward(&q);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let q = self.rope.apply(&q, offset + count, 1.0, false);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);

        let block_kv = fake_quant_fp8_ue8m0(x, 32).expect("hidden width is a multiple of 32");
        let block_kv = self.kv_norm.forward(&self.kv_proj.forward(&block_kv));
        let block_kv = self.rope.apply(&block_kv, offset + count, 1.0, false);
        let block_kv = mlxcel_core::expand_dims(&block_kv, 1);
        let block_kv = fake_quant_fp8_ue8m0(&block_kv, 32).expect("head width is a multiple of 32");
        let keys = mlxcel_core::concatenate(&kv, &block_kv, 2);

        let out = attention_with_sinks(&q, &keys, &self.sinks, self.scale);
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        let out = self.rope.apply(&out, offset + count, 1.0, true);

        let heads_per_group = self.num_heads / self.o_groups;
        let grouped =
            mlxcel_core::reshape(&out, &[b, l, self.o_groups, heads_per_group, self.head_dim]);
        let grouped = mlxcel_core::reshape(
            &grouped,
            &[b * l, self.o_groups, 1, heads_per_group * self.head_dim],
        );
        // Upstream fake-quantizes the projection input on both `wo_a` and
        // `wo_b`; the main V4.1 attention does not, so this is DSpark-specific.
        let grouped = fake_quant_fp8_ue8m0(&grouped, 32)
            .expect("the grouped output width is a multiple of 32");
        let group_ids = mlxcel_core::broadcast_to(
            &mlxcel_core::reshape(
                &mlxcel_core::arange_i32(0, self.o_groups, 1),
                &[1, self.o_groups],
            ),
            &[b * l, self.o_groups],
        );
        let gather = prepare_gather_indices(&grouped, &group_ids);
        let projected =
            self.o_a_proj
                .forward_indexed(&grouped, gather.lhs.as_deref(), &gather.rhs, false);
        let projected = mlxcel_core::reshape(&projected, &[b, l, self.o_groups * self.o_lora_rank]);
        let projected = fake_quant_fp8_ue8m0(&projected, 32)
            .expect("the grouped output width is a multiple of 32");
        self.o_b_proj.forward(&projected)
    }
}

/// Non-causal attention over `q` (`[B, H, L, D]`) and `keys` (`[B, 1, S+L, D]`)
/// with the learned per-head log-normalizers, matching V4.1's sink math.
fn attention_with_sinks(
    q: &MlxArray,
    keys: &MlxArray,
    sinks: &MlxArray,
    scale: f32,
) -> UniquePtr<MlxArray> {
    let q_shape = mlxcel_core::array_shape(q);
    let heads = q_shape[1];
    let q_f = mlxcel_core::astype(q, mlxcel_core::dtype::FLOAT32);
    let keys_t = mlxcel_core::transpose_axes(keys, &[0, 1, 3, 2]);
    let scores = mlxcel_core::multiply_scalar(&mlxcel_core::matmul(&q_f, &keys_t), scale);
    let normalizer = mlxcel_core::logsumexp_axis(&scores, -1, true);
    let sinks = mlxcel_core::reshape(
        &mlxcel_core::astype(sinks, mlxcel_core::dtype::FLOAT32),
        &[1, heads, 1, 1],
    );
    let normalizer = mlxcel_core::logaddexp(&normalizer, &sinks);
    let weights = mlxcel_core::exp(&mlxcel_core::subtract(&scores, &normalizer));
    let keys_f = mlxcel_core::astype(keys, mlxcel_core::dtype::FLOAT32);
    let out = mlxcel_core::matmul(&weights, &keys_f);
    mlxcel_core::astype(&out, mlxcel_core::array_dtype(q))
}

/// One DSpark stage: a V4.1 HyperConnection block whose attention reads the
/// projected target hidden.
struct DsparkStage {
    attn: DSparkAttention,
    mlp: V41Moe,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    attn_hc: HyperConnection,
    ffn_hc: HyperConnection,
    main_proj: Option<UnifiedLinear>,
    main_norm: Option<RMSNorm>,
    norm: Option<RMSNorm>,
}

impl DsparkStage {
    fn from_weights(
        weights: &WeightMap,
        config: &DeepseekV41DsparkConfig,
        stage: usize,
    ) -> Result<Self, String> {
        let prefix = format!("stages.{stage}");
        let args = &config.draft;
        let is_first = stage == 0;
        let is_last = stage + 1 == config.stages;
        let norm = |name: &str| -> Result<RMSNorm, String> {
            let key = format!("{prefix}.{name}.weight");
            weights
                .get(&key)
                .map(|value| RMSNorm::new(mlxcel_core::copy(value), args.rms_norm_eps))
                .ok_or_else(|| format!("Weight not found: {key}"))
        };
        let main_proj = if is_first {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.main_proj"),
                config.group_size,
                config.bits,
            )?)
        } else {
            None
        };
        let main_norm = is_first.then(|| norm("main_norm")).transpose()?;
        let stage_norm = is_last.then(|| norm("norm")).transpose()?;
        Ok(Self {
            attn: DSparkAttention::from_weights(weights, config, &format!("{prefix}.self_attn"))?,
            mlp: V41Moe::from_weights(weights, args, &format!("{prefix}.mlp"))?,
            input_layernorm: norm("input_layernorm")?,
            post_attention_layernorm: norm("post_attention_layernorm")?,
            attn_hc: HyperConnection::from_weights(
                weights,
                &format!("{prefix}.attn_hc"),
                args.hidden_size as i32,
                args.hc_mult as i32,
                args.hc_sinkhorn_iters as i32,
                args.hc_eps,
                args.rms_norm_eps,
            )?,
            ffn_hc: HyperConnection::from_weights(
                weights,
                &format!("{prefix}.ffn_hc"),
                args.hidden_size as i32,
                args.hc_mult as i32,
                args.hc_sinkhorn_iters as i32,
                args.hc_eps,
                args.rms_norm_eps,
            )?,
            main_proj,
            main_norm,
            norm: stage_norm,
        })
    }

    /// Upstream `DSparkStage.__call__`: `(streams, next pre-mix)`.
    fn forward(
        &self,
        streams: &MlxArray,
        pre_mix: &MlxArray,
        context: &MlxArray,
        cache: &mut DsparkKvCache,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let (attn_pre, attn_post, attn_comb) = self.attn_hc.coefficients(streams);
        let x = hc_collapse(streams, pre_mix);
        let x = self.input_layernorm.forward(&x);
        let x = self.attn.forward(&x, context, cache);
        let streams = hc_expand(&x, streams, &attn_post, &attn_comb);

        let (ffn_pre, ffn_post, ffn_comb) = self.ffn_hc.coefficients(&streams);
        // Upstream `DSparkStage.__call__` collapses the FFN input with the
        // *attention* pre-mix and hands `next_pre` (the FFN pre-mix) to the
        // next stage, exactly as `V41Block::forward` does.
        let x = hc_collapse(&streams, &attn_pre);
        let x = self.post_attention_layernorm.forward(&x);
        let x = self.mlp.forward(&x, None);
        let streams = hc_expand(&x, &streams, &ffn_post, &ffn_comb);
        (streams, ffn_pre)
    }
}

/// The DeepSeek-V4.1 DSpark drafter behind the [`Drafter`] trait.
pub struct DeepseekV41DsparkDrafter {
    config: DeepseekV41DsparkConfig,
    stages: Vec<DsparkStage>,
    markov_head: VanillaMarkovHead,
    caches: Vec<DsparkKvCache>,
    binding: Option<DeepseekV41DsparkBinding>,
}

impl DeepseekV41DsparkDrafter {
    /// Load a target checkpoint's bundled head, or a split
    /// `deepseek_v41_dspark` directory.
    pub fn from_path(dir: &Path) -> Result<Self, DrafterError> {
        let config = DeepseekV41DsparkConfig::from_dir(dir).map_err(drafter_config_error)?;
        let raw = load_weights_from_dir_index_filtered(dir, is_dspark_weight_name)
            .map_err(|reason| DrafterError::WeightLoad { reason })?;
        Self::from_weights(config, &raw)
    }

    pub(crate) fn from_weights(
        config: DeepseekV41DsparkConfig,
        raw: &WeightMap,
    ) -> Result<Self, DrafterError> {
        let weights = sanitize_dspark_weights(raw, &config).map_err(load_failed)?;
        let stages = (0..config.stages)
            .map(|stage| DsparkStage::from_weights(&weights, &config, stage))
            .collect::<Result<Vec<_>, _>>()
            .map_err(load_failed)?;
        let markov_head = VanillaMarkovHead::from_weights(
            &weights,
            "markov_head",
            config.vocab_size(),
            config.markov_rank,
            config.group_size,
            config.bits,
        )
        .map_err(load_failed)?;
        let mut drafter = Self {
            caches: (0..config.stages).map(|_| DsparkKvCache::new()).collect(),
            config,
            stages,
            markov_head,
            binding: None,
        };
        drafter.reset_caches();
        Ok(drafter)
    }

    fn reset_caches(&mut self) {
        self.caches = (0..self.stages.len())
            .map(|_| DsparkKvCache::new())
            .collect();
    }

    fn checked_binding(
        &self,
        target: &dyn LanguageModel,
    ) -> Result<DeepseekV41DsparkBinding, DrafterError> {
        let binding =
            target
                .deepseek_v41_dspark_binding()
                .ok_or_else(|| DrafterError::BindFailed {
                    reason: "the DeepSeek-V4.1 DSpark drafter requires its matching DeepSeek-V4.1 \
                         target; this target does not expose a V4.1 embedding table and LM head"
                        .to_string(),
                })?;
        if binding.hidden_size != self.config.target.hidden_size {
            return Err(DrafterError::BindFailed {
                reason: format!(
                    "the DSpark drafter was built for hidden size {}, the target's is {}",
                    self.config.target.hidden_size, binding.hidden_size
                ),
            });
        }
        if binding.vocab_size != self.config.vocab_size() {
            return Err(DrafterError::BindFailed {
                reason: format!(
                    "the DSpark drafter scores {} ids, the target's vocabulary is {}",
                    self.config.vocab_size(),
                    binding.vocab_size
                ),
            });
        }
        if let Some(&tap) = self
            .config
            .target_layer_ids
            .iter()
            .find(|&&layer| layer >= binding.num_layers)
        {
            return Err(DrafterError::BindFailed {
                reason: format!(
                    "the DSpark drafter taps layer {tap}, but the target has only {} layers",
                    binding.num_layers
                ),
            });
        }
        Ok(binding)
    }

    /// Upstream `Model.draft_block`, greedy: `[1, block_size - 1]` proposals
    /// for the anchor `last_bonus` and the target's captured hidden rows.
    fn draft_block_tokens(
        &mut self,
        last_bonus: i32,
        hidden: &MlxArray,
        block_size: usize,
    ) -> Result<UniquePtr<MlxArray>, DrafterError> {
        if block_size < 2 || block_size > self.config.verify_block {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "the DeepSeek-V4.1 DSpark drafter serves verify blocks of 2..={} rows \
                     (its trained width); got {block_size}",
                    self.config.verify_block
                ),
            });
        }
        let shape = mlxcel_core::array_shape(hidden);
        let width = (self.config.target_layer_ids.len() * self.config.target.hidden_size) as i32;
        if shape.len() != 3 || shape[0] != 1 || shape[1] < 1 || shape[2] != width {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "the DeepSeek-V4.1 DSpark drafter needs captured hidden rows [1, L >= 1, \
                     {width}], got {shape:?}"
                ),
            });
        }
        let Some(binding) = self.binding.as_ref() else {
            return Err(DrafterError::DraftFailed {
                reason: "bind the DeepSeek-V4.1 target before drafting".to_string(),
            });
        };
        let proposals = block_size - 1;
        let hidden_size = self.config.target.hidden_size as i32;
        let hc_mult = self.config.draft.hc_mult as i32;

        let context = {
            let first = &self.stages[0];
            let projected = first
                .main_proj
                .as_ref()
                .expect("stage 0 owns main_proj")
                .forward(
                    &fake_quant_fp8_ue8m0(hidden, 32)
                        .expect("the target hidden width is a multiple of 32"),
                );
            first
                .main_norm
                .as_ref()
                .expect("stage 0 owns main_norm")
                .forward(&projected)
        };

        let anchor = mlxcel_core::from_slice_i32(&[last_bonus], &[1, 1]);
        let draft_inputs = if proposals == 1 {
            anchor
        } else {
            let mask_values = vec![self.config.mask_token_id; proposals - 1];
            let masks = mlxcel_core::from_slice_i32(&mask_values, &[1, proposals as i32 - 1]);
            mlxcel_core::concatenate(&anchor, &masks, 1)
        };
        let h = binding.embed_tokens.forward(&draft_inputs);
        let h = mlxcel_core::expand_dims(&h, 2);
        let mut h = mlxcel_core::broadcast_to(&h, &[1, proposals as i32, hc_mult, hidden_size]);
        h = mlxcel_core::contiguous(&h, false);
        let zeros = mlxcel_core::zeros(
            &[1, proposals as i32, hc_mult - 1],
            mlxcel_core::dtype::FLOAT32,
        );
        let ones =
            mlxcel_core::full_f32(&[1, proposals as i32, 1], 1.0, mlxcel_core::dtype::FLOAT32);
        let mut pre_mix = mlxcel_core::concatenate(&ones, &zeros, -1);

        for (stage, cache) in self.stages.iter().zip(self.caches.iter_mut()) {
            let (next, next_pre) = stage.forward(&h, &pre_mix, &context, cache);
            h = next;
            pre_mix = next_pre;
        }
        let last = self.stages.last().expect("at least one stage");
        let out = hc_collapse(&h, &pre_mix);
        let out = last
            .norm
            .as_ref()
            .expect("the last stage owns norm")
            .forward(&out);
        let base_logits = match &binding.lm_head {
            Some(head) => head.forward(&out),
            None => binding.embed_tokens.as_linear(&out),
        };
        Ok(self
            .markov_head
            .sample_block_array(&base_logits, last_bonus))
    }
}

impl Drafter for DeepseekV41DsparkDrafter {
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }

    fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
        // The checkpoint is canonicalized once, at construction
        // (`sanitize_dspark_weights`); the trait hook has nothing left to do.
        Ok(())
    }

    fn bind(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        let binding = self.checked_binding(target)?;
        self.binding = Some(binding);
        Ok(())
    }

    fn validate_target_compat(&self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        self.checked_binding(target).map(|_| ())
    }

    fn reset(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        self.bind(target)?;
        self.reset_caches();
        Ok(())
    }

    fn dflash_target_layer_ids(&self) -> Option<&[usize]> {
        Some(&self.config.target_layer_ids)
    }

    fn dflash_vocab_size(&self) -> Option<usize> {
        Some(self.config.vocab_size())
    }

    fn configured_block_size(&self) -> Option<usize> {
        Some(self.config.verify_block)
    }

    fn prefer_requested_block_size(&self) -> bool {
        true
    }

    fn greedy_only(&self) -> bool {
        true
    }

    fn is_deepseek_v41_dspark(&self) -> bool {
        true
    }

    fn draft_block(
        &mut self,
        last_bonus: i32,
        hidden: Option<&MlxArray>,
        block_size: usize,
        sampler: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        let tokens = self.draft_block_array(last_bonus, hidden, block_size, sampler)?;
        mlxcel_core::eval(&tokens);
        let count = mlxcel_core::array_shape(&tokens)
            .iter()
            .product::<i32>()
            .max(0) as usize;
        Ok((0..count)
            .map(|i| {
                mlxcel_core::item_i32(&mlxcel_core::slice(
                    &tokens,
                    &[0, i as i32],
                    &[1, i as i32 + 1],
                ))
            })
            .collect())
    }

    fn draft_block_array(
        &mut self,
        last_bonus: i32,
        hidden: Option<&MlxArray>,
        block_size: usize,
        sampler: &SamplingConfig,
    ) -> Result<UniquePtr<MlxArray>, DrafterError> {
        if !sampler_is_greedy(sampler) {
            return Err(DrafterError::GreedyOnly {
                kind: self.kind(),
                temperature: sampler.temperature,
                top_k: sampler.top_k,
            });
        }
        let hidden = hidden.ok_or_else(|| DrafterError::DraftFailed {
            reason: "the DeepSeek-V4.1 DSpark drafter requires the captured target hidden rows"
                .to_string(),
        })?;
        self.draft_block_tokens(last_bonus, hidden, block_size)
    }
}

#[cfg(test)]
#[path = "deepseek_v41_dspark_tests.rs"]
mod deepseek_v41_dspark_tests;
