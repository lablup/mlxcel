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

//! Inference-entrypoint helpers for tensor-parallel configuration.
//!
//! These helpers are used by the CLI generate path and the HTTP server startup
//! path so TP flags are parsed, validated, and resolved consistently before
//! the model-loading path begins.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::models::{ModelType, get_model_type, sanitize_config_json};

use super::{EmbeddingMode, ModelShardPlan, MoeShardMode, ShardConfig, generate_shard_plan};

#[derive(Debug, Clone)]
pub struct TensorParallelPlanSummary {
    pub model_type: ModelType,
    pub architecture: String,
    pub num_layers: usize,
    pub shard_config: ShardConfig,
    pub plan: ModelShardPlan,
}

impl TensorParallelPlanSummary {
    pub fn summary_line(&self) -> String {
        format!(
            "architecture={} model_type={:?} layers={} tp_size={} shard_rules={}",
            self.architecture,
            self.model_type,
            self.num_layers,
            self.shard_config.tp_size,
            self.plan.layer_plans.len()
        )
    }
}

pub fn shard_config_from_cli(
    tp_size: usize,
    tp_moe_mode: &str,
    tp_embedding_mode: &str,
    tp_lm_head_mode: &str,
) -> Result<ShardConfig> {
    let shard_config = ShardConfig {
        tp_size,
        moe_mode: tp_moe_mode.parse::<MoeShardMode>()?,
        embedding_mode: tp_embedding_mode.parse::<EmbeddingMode>()?,
        lm_head_mode: tp_lm_head_mode.parse::<EmbeddingMode>()?,
    };
    shard_config.validate()?;
    Ok(shard_config)
}

pub fn resolve_model_shard_plan(
    model_path: &Path,
    shard_config: ShardConfig,
) -> Result<TensorParallelPlanSummary> {
    let model_dir = if model_path.is_file() {
        model_path.parent().with_context(|| {
            format!(
                "missing model directory parent for {}",
                model_path.display()
            )
        })?
    } else {
        model_path
    };
    let config = read_model_config(model_dir)?;
    let model_type = get_model_type(model_dir)?;
    let architecture = detect_plan_architecture(&config, model_type);
    // Single-rank execution never consumes the layer count downstream
    // (`generate_shard_plan` returns a replicated plan immediately for
    // `tp_size == 1`, and `validate_supported_runtime` returns its default
    // support struct without inspecting the summary). VLM wrappers like
    // LLaVA ship a partial `text_config` that omits `num_hidden_layers` and
    // defers to a referenced base model, so strict detection would block
    // the entire single-rank generate path for those models. Tolerate a
    // missing layer count here and only fail when a real shard plan is
    // actually needed.
    let num_layers = match detect_num_layers(&config) {
        Ok(n) => n,
        Err(_) if shard_config.tp_size == 1 => 0,
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to determine layer count for tensor-parallel planning in {}",
                    model_dir.display()
                )
            });
        }
    };
    let plan = generate_shard_plan(&architecture, num_layers, &shard_config)?;

    Ok(TensorParallelPlanSummary {
        model_type,
        architecture,
        num_layers,
        shard_config,
        plan,
    })
}

pub fn ensure_single_rank_runtime(
    summary: &TensorParallelPlanSummary,
    entrypoint: &str,
) -> Result<()> {
    if summary.shard_config.tp_size > 1 {
        anyhow::bail!(
            "{entrypoint} accepted tensor-parallel flags and generated a shard plan \
             ({summary}), but multi-rank inference is not wired into the active \
             execution path yet",
            summary = summary.summary_line()
        );
    }
    Ok(())
}

fn read_model_config(model_dir: &Path) -> Result<Value> {
    let config_path = model_dir.join("config.json");
    // A Diffusers-style image checkpoint has no top-level `config.json`; point
    // at `mlxcel generate-image` instead of reporting a missing file.
    if !config_path.exists()
        && let Some(redirect) = crate::imagegen::image_checkpoint_redirect_error(model_dir)
    {
        return Err(redirect);
    }
    let config_str = std::fs::read_to_string(&config_path)
        .with_context(|| format!("failed to read {}", config_path.display()))?;
    let config_str = sanitize_config_json(&config_str);
    let config = serde_json::from_str::<Value>(&config_str)
        .with_context(|| format!("failed to parse {}", config_path.display()))?;
    if config["model_type"].is_null()
        && let Some(redirect) = crate::musicgen::music_checkpoint_redirect_error(model_dir)
    {
        return Err(redirect);
    }
    Ok(config)
}

fn detect_plan_architecture(config: &Value, model_type: ModelType) -> String {
    config
        .get("text_config")
        .and_then(|text| text.get("model_type"))
        .and_then(Value::as_str)
        .or_else(|| config.get("model_type").and_then(Value::as_str))
        .map(str::to_string)
        .unwrap_or_else(|| fallback_architecture(model_type).to_string())
}

fn fallback_architecture(model_type: ModelType) -> &'static str {
    match model_type {
        ModelType::Llama | ModelType::Mistral3 | ModelType::Mistral3VLM => "llama",
        // Deliberately not "llama": `is_llama_style_architecture` gates the
        // tensor-parallel Llama runtime on this string, and the IQuest-Coder
        // route has not been validated on a multi-rank host. The label is the
        // one its `config.json` carries, so this only decides what a config
        // with no architecture at all reports.
        ModelType::IQuestCoder => "iquestcoder",
        // Deliberately not "llama", for the reason above and one more: the
        // Loop decoder runs its stack twice with a per-layer gate, so the TP
        // Llama runtime could not serve it even if it were validated. The
        // refusal itself comes from `runtime_kind_for`, which has no arm for
        // this variant; this arm only keeps the dispatch table total.
        ModelType::IQuestLoopCoder => "iquestloopcoder",
        ModelType::Llama4 | ModelType::Llama4VLM => "llama4",
        ModelType::Gear => "gear",
        ModelType::Qwen2 | ModelType::Qwen2VL | ModelType::Qwen25VL | ModelType::LlavaOnevisionVLM | ModelType::FastVLM => "qwen2",
        ModelType::Qwen3 | ModelType::Qwen3VL => "qwen3",
        ModelType::Qwen3Moe | ModelType::Qwen3VLMoe | ModelType::Qwen3OmniMoe => "qwen3_moe",
        // Not shardable by the generic transformer plan: the Compass decoder
        // is a parallel Command block whose attention and MLP read one norm,
        // and no multi-rank host has run it. The label is the one its
        // `config.json` carries.
        ModelType::CohereCompassVLM => "cohere_compass",
        ModelType::Qwen3Next => "qwen3_next",
        ModelType::Qwen35 | ModelType::Qwen35VLM => "qwen3_5",
        ModelType::Qwen35Moe | ModelType::Qwen35MoeVLM => "qwen3_5_moe",
        ModelType::Qwen4ExpVLM => "qwen4_exp",
        // Not "qwen3_5": the looped, mHC-routed decoder is not a Qwen 3.5 TP
        // runtime, and the server refuses tensor parallelism for it at
        // startup (#3217). This arm only keeps the dispatch table total.
        ModelType::SenseNovaLoopVLM => "sensenova_loop",
        // Refused at startup for the same reason (#3938).
        ModelType::AceMusicLM => "ace_music_lm",
        ModelType::Gemma | ModelType::PaliGemmaVLM => "gemma",
        ModelType::Gemma2 => "gemma2",
        ModelType::Gemma3 | ModelType::Gemma3VLM => "gemma3",
        ModelType::Gemma4 | ModelType::Gemma4VLM | ModelType::Gemma4Unified => "gemma4",
        ModelType::Gemma3n | ModelType::Gemma3nVLM => "gemma3n",
        ModelType::Phi => "phi",
        // Not shardable by the generic transformer plan: attention arrives
        // fused as `mixer.Wqkv` rather than separate q/k/v, and the experts
        // live under `moe.switch_mlp`, neither of which the shard rules
        // name. This arm only keeps the dispatch table total.
        ModelType::Phixtral => "phixtral",
        ModelType::Phi3 | ModelType::Phi3VLM => "phi3",
        ModelType::Phi4MMVLM | ModelType::Phi4SigLipVLM => "phi4mm",
        ModelType::Phi3Small => "phi3small",
        ModelType::PhiMoe => "phimoe",
        ModelType::GptOss => "gpt_oss",
        ModelType::MiniMax => "minimax",
        ModelType::MiniMaxM3 => "minimax_m3",
        ModelType::MiniMaxM3VL => "minimax_m3",
        ModelType::MuseGlimmer | ModelType::MuseGlimmerVLM => "muse_glimmer",
        ModelType::Mixtral => "mixtral",
        // DBRX is not TP-enabled and this arm only keeps the dispatch table
        // total; the refusal comes from `validate_supported_runtime`, whose
        // `runtime_kind_for` match has no `ModelType::Dbrx` arm and so returns
        // `None`. Sharding it would need rules of its own: the fused `Wqkv`
        // packs 48 query heads and 8 KV heads into one tensor, so a row split at
        // any offset a generic plan would pick lands inside the Q block instead
        // of between whole heads, and the `clip_qkv` clamp has to be applied to
        // the rank-local slice before the split rather than after the gather.
        ModelType::Dbrx => "dbrx",
        ModelType::Qwen2Moe => "qwen2_moe",
        ModelType::OLMoE => "olmoe",
        ModelType::DeepSeek => "deepseek",
        ModelType::DeepSeekV2 => "deepseek_v2",
        ModelType::DeepSeekV3 => "deepseek_v3",
        ModelType::DeepSeekV32 => "deepseek_v32",
        // Hy4 is not TP-enabled; this arm keeps the dispatch table total.
        ModelType::HyV4 => "hy_v4",
        ModelType::DeepSeekV4 => "deepseek_v4",
        // V4.1 is not TP-enabled; this arm keeps the dispatch table total.
        ModelType::DeepSeekV41 => "deepseek_v41",
        ModelType::DeepSeekV41VLM => "deepseek_v41",
        ModelType::Xing40 => "xing4_0",
        ModelType::Dots1 => "dots1",
        ModelType::Cohere => "cohere",
        ModelType::Cohere2 => "cohere2",
        ModelType::Cohere2Moe => "cohere2_moe",
        ModelType::InternLM2 => "internlm2",
        ModelType::InternLM3 => "internlm3",
        ModelType::Baichuan => "baichuan",
        // GLM is not TP-enabled (no `glm` plan); this arm keeps the dispatch
        // table total.
        ModelType::Glm => "glm",
        ModelType::Glm4 | ModelType::Glm4v | ModelType::GlmOcr => "glm4",
        ModelType::Glm4Moe | ModelType::Glm4vMoe => "glm4_moe",
        // GLM-5 Next is not TP-enabled; this arm keeps the dispatch table total.
        ModelType::Glm5NextVLM => "glm5_next",
        ModelType::Glm4MoeLite => "glm4_moe_lite",
        ModelType::GlmMoeDsa => "glm_moe_dsa",
        ModelType::Ernie45 | ModelType::PaddleOcrVL => "ernie4_5",
        ModelType::DotsOcrVL => "qwen2",
        ModelType::OxrVL => "qwen3",
        // Falcon-OCR has no separate text backbone: the early-fusion decoder is
        // the model. TP refuses VLM-kind models before this table is read.
        ModelType::FalconOcrVL => "falcon_ocr",
        // Jina VLM's text backbone is Qwen2-class; TP refuses VLM-kind models
        // before this table is read, so this only keeps the dispatch total.
        ModelType::JinaVLM => "qwen2",
        ModelType::Ernie45Moe => "ernie4_5_moe",
        // ERNIE-4.5-VL text backbone; TP is refused for VLM-kind models earlier,
        // this keeps the dispatch table total.
        ModelType::Ernie45MoeVLM => "ernie4_5_moe",
        // Hunyuan-VL text backbone is the Hunyuan dense stack; TP is refused
        // for VLM-kind models earlier, this keeps the dispatch table total.
        ModelType::HunyuanVLM => "hunyuan_v1_dense",
        ModelType::HunyuanMoe => "hunyuan_moe",
        ModelType::HunyuanV1Dense => "hunyuan_v1_dense",
        ModelType::MiMo => "mimo",
        // Not shardable by the generic transformer plan: the experts live under
        // `mlp.switch_mlp`, the V projection has its own head width, and the
        // sliding layers carry a rotating cache and learned sinks, none of
        // which the shard rules name. This arm only keeps the dispatch table
        // total; the refusal comes from `validate_supported_runtime`.
        ModelType::MiMoV2Flash => "mimo_v2_flash",
        ModelType::MiMoV2VLM => "mimo_v2",
        // Bailing MoE is not shardable by the generic transformer plan: its
        // attention projection is the fused `attention.query_key_value` rather
        // than separate q/k/v, and its routed experts live under
        // `mlp.experts.{idx}` / `mlp.switch_mlp`, neither of which the shard
        // rules name. The refusal comes from `validate_supported_runtime`, whose
        // `runtime_kind_for` match has no arm for `ModelType::BailingMoe` and so
        // returns `None`; this arm only keeps the dispatch table total.
        ModelType::BailingMoe => "bailing_moe",
        // Same refusal as `BailingMoe`, plus a second reason: the linear layers
        // carry a recurrent state rather than a KV cache, which the generic
        // transformer plan has no shard rule for at all.
        ModelType::BailingMoeLinear => "bailing_moe_linear",
        // Same refusal as `BailingMoeLinear`, plus the MLA layers' `kv_b_proj`
        // split and the model-owned per-sequence state, neither of which the
        // generic shard rules name.
        ModelType::BailingHybrid => "bailing_hybrid",
        // Same refusal as `BailingHybrid`: the KDA layers carry a recurrent
        // state and the MLA layers a split `kv_b_proj`. The config shares its
        // `model_type` string.
        ModelType::BailingMoeV3 => "bailing_hybrid",
        ModelType::Omoikane => "omoikane",
        // Not shardable by the generic transformer plan: the experts live
        // under `mlp.experts` and the sliding layers carry a rotating cache,
        // neither of which the shard rules name. This arm only keeps the
        // dispatch table total.
        ModelType::Afmoe => "afmoe",
        // Not "llama": the TP runtime builds a SwiGLU `llama3` decoder from
        // `config.json` and would load this gate-free squared-ReLU MLP wrong.
        // The refusal comes from `runtime_kind_for`, which has no arm for it.
        ModelType::Arcee => "arcee",
        // Not shardable by the generic transformer plan: the experts live
        // under `mlp.experts` and the shared branch is blended rather than
        // added, neither of which the shard rules name. This arm only keeps
        // the dispatch table total.
        ModelType::Klear => "klear",
        // Not shardable by the generic transformer plan, for AFMoE's reasons:
        // stacked experts under `mlp.switch_mlp` and rotating sliding caches.
        // This arm only keeps the dispatch table total.
        ModelType::Kolibri1 => "kolibri1",
        // Not shardable by the generic transformer plan: the fused
        // `q_k_v_proj`, the per-head `g_proj` gate and the rotating sliding
        // caches are not in the shard rules. This arm only keeps the table total.
        ModelType::Spark25 => "spark2_5",
        ModelType::Apertus => "apertus",
        ModelType::SeedOss => "seed_oss",
        ModelType::Granite => "granite",
        // Not shardable by the generic transformer plan: the experts live
        // under `block_sparse_moe.switch_mlp` with a Granite router, neither
        // of which the shard rules name. This arm only keeps the dispatch
        // table total; the refusal comes from `validate_supported_runtime`,
        // whose `runtime_kind_for` match has no `ModelType::GraniteMoe` arm and
        // so returns `None`.
        ModelType::GraniteMoe => "granitemoe",
        ModelType::BitNet => "bitnet",
        ModelType::ExaOne => "exaone",
        ModelType::ExaOne4 => "exaone4",
        ModelType::ExaOneMoe => "exaone_moe",
        ModelType::SolarOpen => "solar_open",
        ModelType::Olmo => "olmo",
        ModelType::Olmo2 => "olmo2",
        ModelType::Olmo3 => "olmo3",
        ModelType::OlmoHybrid => "olmo_hybrid",
        // OpenELM is not TP-enabled and this arm only keeps the dispatch table
        // total; the refusal comes from `validate_supported_runtime`, whose
        // `runtime_kind_for` match has no `ModelType::OpenElm` arm. Layer-wise
        // scaling is the obstacle: a generic shard plan assumes one head count
        // for the whole stack, but OpenELM's query heads run 16 through 32 and
        // its KV heads 4 through 8 across the layers, so a single tp_size
        // divisibility check cannot describe the model.
        ModelType::OpenElm => "openelm",
        // GPT-2's fused `c_attn` and Conv1D key names have no shard rules, so
        // the planner's supported-architecture validation rejects this string
        // before any TP load is attempted. It keeps the dispatch table total.
        ModelType::Gpt2 => "gpt2",
        // nanochat is not tensor-parallel enabled: weightless norms and the
        // `c_q` / `c_k` / `c_v` key names have no shard rules, so the planner
        // rejects this string. It keeps the dispatch table total.
        ModelType::NanoChat => "nanochat",
        // Talkie is not tensor-parallel enabled: its `attn_query` / `mlp_gate`
        // key names and scalar gains have no shard rules, so the planner
        // rejects this string. It keeps the dispatch table total.
        ModelType::Talkie => "talkie",
        // Nanbeige is not tensor-parallel enabled: its looped stack reuses
        // every layer `num_loops` times with its own caches, which the shard
        // planner does not model. It keeps the dispatch table total.
        ModelType::Nanbeige => "nanbeige",
        // GPT-BigCode shares GPT-2's fused `c_attn` key names, and its
        // multi-query KV block cannot be split across ranks anyway, but this
        // string is not rejected here: `generate_shard_plan`'s architecture
        // match has no `gpt_bigcode` arm, so it falls into the `_ =>` case
        // and still produces a generic transformer plan. The actual refusal
        // happens later, in `validate_supported_runtime`, whose
        // `runtime_kind_for` match has no arm for `ModelType::GptBigCode`
        // and so returns `None`, which that function turns into an
        // unsupported-architecture error before any TP load is attempted.
        // This arm keeps the dispatch table total.
        ModelType::GptBigCode => "gpt_bigcode",
        ModelType::GptJ => "gptj",
        // GPT-NeoX is in the same position as GPT-BigCode above:
        // `generate_shard_plan` has no `gpt_neox` arm and falls into its
        // generic `_ =>` case, and the refusal comes from
        // `validate_supported_runtime`, whose `runtime_kind_for` match has no
        // arm for `ModelType::GptNeoX` and so returns `None`. Sharding this
        // family would need its own rules regardless: the fused
        // `query_key_value` projection is laid out head-major
        // (`[q_i | k_i | v_i]` per head), so a row split at any offset a
        // generic plan would pick cuts through the middle of a head's Q, K and
        // V rather than between whole heads. This arm keeps the dispatch table
        // total.
        ModelType::GptNeoX => "gpt_neox",
        // Helium is structurally a shardable dense Llama, but TP is refused for
        // it on purpose and this arm only keeps the dispatch table total. The
        // refusal comes from `validate_supported_runtime`, whose
        // `runtime_kind_for` match has no arm for `ModelType::Helium` and so
        // returns `None`.
        //
        // The original reason (`llama3::ModelArgs::rope_traditional` was not
        // deserializable) no longer holds: #931 made the field parse from
        // `config.json`, and `local_llama_args` clones the parsed args into
        // every rank, which `tensor_parallel_llama_propagates_rope_traditional_
        // to_every_rank` pins. The refusal survives the change for a different
        // reason. Helium's convention is fixed in upstream code, not in its
        // config: upstream builds `nn.RoPE(..., traditional=True)` and the
        // published `config.json` carries no `rope_traditional` key at all, so
        // `helium::ModelArgs::to_llama3_args` supplies it. The TP runtime parses
        // `config.json` straight into `llama3::ModelArgs` and never goes through
        // that conversion, so a sharded Helium would still parse `false` and
        // still rotate split-half against a single-process path that rotates
        // interleaved. Enabling TP for Helium means routing the rank-local
        // config through `to_llama3_args`, which is a change to how the runtime
        // builds its config and not something deserializing a key can deliver.
        ModelType::Helium => "helium",
        // Lille 130M is not tensor-parallel enabled: its fused `qkv_proj`
        // under `attention.` and the in-sublayer norm key names have no shard
        // rules, so the planner rejects this string. It keeps the dispatch
        // table total.
        ModelType::Lille130m => "lille_130m",
        // Not "llama": the TP runtime parses `config.json` straight into
        // `llama3::ModelArgs` and would skip `K2HorizonConfig::validate`, so a
        // grouped-norm or MoE variant would shard and decode wrongly. The
        // refusal comes from `runtime_kind_for`, which has no arm for it.
        ModelType::K2Horizon => "k2_horizon",
        // TeleChat3 is not TP-enabled and this arm only keeps the dispatch table
        // total; the refusal comes from `validate_supported_runtime`, whose
        // `runtime_kind_for` match has no `ModelType::TeleChat3` arm. The
        // obstacle is the same one that stops it reusing the llama3 decoder:
        // the TP runtime parses `config.json` straight into `llama3::ModelArgs`,
        // which implements `default`, `linear` and `llama3` but not YaRN
        // (#1355), so a sharded TeleChat3 would rotate at the unscaled base
        // while the single-process path applies YaRN.
        ModelType::TeleChat3 => "telechat3",
        ModelType::StarCoder2 => "starcoder2",
        ModelType::Mellum => "mellum",
        ModelType::Flint => "flint",
        ModelType::Laguna => "laguna",
        ModelType::Limite => "limite",
        ModelType::Ricursive => "ricursive",
        ModelType::MiniCPM | ModelType::MiniCPMOVLM => "minicpm",
        ModelType::MiniCPM3 => "minicpm3",
        // Not tensor-parallel enabled; this arm keeps the dispatch table total
        // (the refusal comes from `runtime_kind_for`).
        ModelType::MiniCPM5Moe => "minicpm5_moe",
        ModelType::StableLM => "stablelm",
        ModelType::SmolLM3 => "smollm3",
        ModelType::Ministral3 => "ministral3",
        ModelType::Mistral4 => "mistral4",
        ModelType::Nemotron => "nemotron",
        ModelType::Mamba => "mamba",
        ModelType::Mamba2 => "mamba2",
        ModelType::Jamba => "jamba",
        ModelType::FalconH1 => "falcon_h1",
        ModelType::Lfm2 => "lfm2",
        ModelType::Lfm3 => "lfm3",
        // LFM3-VL's text backbone is LFM3; TP is refused for VLM-kind models
        // earlier, this keeps the dispatch table total.
        ModelType::Lfm3VL => "lfm3",
        ModelType::Lfm3Audio => "lfm3_audio",
        ModelType::Lfm3Omni => "lfm3_omni",
        ModelType::Lfm2Moe => "lfm2_moe",
        // LFM2-VL's text backbone is LFM2; TP is refused for VLM-kind models
        // earlier, this keeps the dispatch table total.
        ModelType::Lfm2VL => "lfm2",
        // Inkling uses model-owned short-convolution state and has no TP port.
        ModelType::Inkling | ModelType::InklingVLM => "inkling",
        // Inkling 2 keeps per-visit model-owned state and has no TP port.
        ModelType::Inkling2VLM => "inkling2",
        // PLaMo 2.1 VL's text backbone is PLaMo 2; TP is refused for
        // VLM-kind models earlier, this keeps the dispatch table total.
        ModelType::Plamo2 | ModelType::Plamo2VLM => "plamo2",
        // Not shardable by the generic transformer plan: packed qkv and
        // rotating sliding caches. This arm only keeps the dispatch table total.
        ModelType::Plamo3 => "plamo3",
        ModelType::GraniteMoeHybrid => "granitemoehybrid",
        ModelType::NemotronH => "nemotron_h",
        ModelType::NemotronHNanoOmniVLM => "nemotron_h_nano_omni",
        ModelType::NemotronNAS => "nemotron_nas",
        ModelType::Rwkv7 => "rwkv7",
        ModelType::KimiLinear => "kimi_linear",
        // Kimi K3 has no tensor-parallel port (issue #1334 scopes it to a
        // single device plus the pipeline profile); the label only decides what
        // a config with no architecture reports, and the plan generator
        // replicates this label rather than sharding it, next to `kimi_linear`.
        // Without the entry the generic transformer plan would claim to shard
        // `q_proj` / `k_proj` / `v_proj` / `gate_proj` on a model whose
        // projections are `qkv_proj`, `kv_a_proj_with_mqa`, `embed_q` and
        // `switch_mlp`.
        ModelType::KimiK3 | ModelType::KimiK3VLM => "kimi_k3",
        // Raon-1 mini is not TP-enabled; this arm keeps the dispatch table total.
        ModelType::Raon1Mini => "raon1_mini",
        ModelType::Raon1Nano => "raon1_nano",
        ModelType::Mistral5 => "mistral5",
        // Kimi-VL / Kimi-VL 2.5 use a DeepSeek-V3-style MoE text backbone.
        ModelType::KimiVL | ModelType::KimiK25 => "deepseek_v3",
        ModelType::LongcatFlash | ModelType::LongcatFlashNgram => "longcat_flash",
        // Replicated like the other LongCat types; no tensor-parallel port.
        ModelType::LongcatFlashSparse => "longcat_flash_sparse",
        ModelType::Step3p5 => "step3p5",
        // Step-3.7's text backbone is the Step-3.5 MoE stack; TP is refused for
        // VLM-kind models earlier, this keeps the dispatch table total.
        ModelType::Step3p7 => "step3p5",
        ModelType::RecurrentGemma => "recurrent_gemma",
        ModelType::Z1t => "z1t",
        ModelType::LlavaVLM
        | ModelType::LlavaBunnyVLM
        | ModelType::AyaVisionVLM
        | ModelType::PixtralVLM
        | ModelType::Moondream3VLM
        | ModelType::Moondream2VLM
        | ModelType::MolmoVLM
        | ModelType::Molmo2VLM
        | ModelType::MolmoPointVLM
        // InternVL's text backbone is Qwen2 (llama family). TP is not
        // supported for VLM-kind models (the loader refuses it earlier);
        // this keeps the planner dispatch table from panicking.
        | ModelType::InternVLChatVLM
        | ModelType::InternVLHfVLM
        // LocateAnything's text backbone is Qwen2 (llama family). TP is refused
        // for VLM-kind models earlier; this keeps the dispatch table total.
        | ModelType::LocateAnythingVLM
        // Llama 3.2 Vision's text backbone is Llama-3; TP is not supported for
        // VLM-kind models (the loader refuses it earlier).
        | ModelType::MllamaVLM => "llama",
        // SmolVLM's text backbone is SmolLM2 (llama family). TP is refused for
        // VLM-kind models earlier; this keeps the dispatch table total.
        | ModelType::SmolVLM
        // Idefics2's text backbone is Mistral (llama family). TP is refused for
        // VLM-kind models earlier; this keeps the dispatch table total.
        | ModelType::Idefics2 => "llama",
        // Granite Vision's text backbone is Granite; TP is refused for VLM-kind
        // models earlier, this keeps the dispatch table total.
        ModelType::GraniteVisionVLM | ModelType::GraniteDoclingVLM => "granite",
        // Granite 4 Vision's text backbone is granitemoehybrid; TP is refused for
        // VLM-kind models earlier, this keeps the dispatch table total.
        ModelType::Granite4VisionVLM => "granitemoehybrid",
        ModelType::DeepSeekOcrVLM => "deepseek",
        ModelType::DeepSeekOcr2VLM => "deepseek",
        // Unlimited-OCR's text backbone is the DeepSeek MoE decoder; TP is
        // refused for VLM-kind models earlier, this keeps the dispatch table
        // total.
        ModelType::UnlimitedOcrVLM => "deepseek",
        // DeepSeek-VL2's text backbone is deepseek_v2; TP is refused for VLM-kind
        // models earlier, this keeps the dispatch table total.
        ModelType::DeepSeekVL2 => "deepseek_v2",
        // Youtu-VL is not currently supported by tensor-parallel inference;
        // we return a placeholder architecture string here so the planner
        // does not panic on the dispatch table lookup. The actual loader
        // refuses TP routing earlier than this for VLM-kind models.
        ModelType::YoutuVLM => "youtu_vl",
        // LLM-jp-VL carries either a Llama or a Qwen3 decoder depending on the
        // checkpoint, so no single architecture string describes it. TP is
        // refused for VLM-kind models earlier; the placeholder keeps the
        // dispatch table total and the planner's supported-architecture
        // validation rejects this string.
        ModelType::LlmJpVLM => "llmjpvl",
        // Mage-VL's decoder is a plain Qwen3, but the Mage-ViT tower has no
        // sharded runtime and TP is refused for VLM-kind models earlier. The
        // placeholder keeps the dispatch table total; the planner's
        // supported-architecture validation rejects this string.
        ModelType::MageVLM => "mage_vl",
        // GOT-OCR 2.0's decoder is Qwen2, but the vision tower has no sharded
        // runtime and TP is refused for VLM-kind models before this point. The
        // placeholder keeps the dispatch table total; the planner's
        // supported-architecture validation rejects this string.
        ModelType::GotOcrVLM => "got",
        ModelType::NemotronParseV35VLM => "nemotron_parse_v3_5",
        // Text-only Youtu-LLM is not tensor-parallel enabled either: its MLA
        // decoder has no sharded runtime. The planner's supported-architecture
        // validation rejects this string before any TP load is attempted; the
        // arm exists so the dispatch table stays total.
        ModelType::YoutuLLM => "youtu",
        // MiniCPM-V 4.6 uses Qwen3.5 backbone; TP is not supported for VLM-kind
        // models and the loader refuses TP routing earlier. Return placeholder.
        ModelType::MiniCPMV46VLM => "minicpmv4_6",
        ModelType::MiniCPMV47VLM => "minicpmv4_7",
        ModelType::MiniCPMOcrVLM => "minicpm_ocr",
        // DiffusionGemma is not supported by tensor-parallel inference (the
        // planner's supported-architecture validation rejects this string
        // before any TP load is attempted).
        ModelType::DiffusionGemma => "diffusion_gemma",
        // LLaDA-2 MoE is a masked-diffusion model served through the diffusion
        // worker loop, never routed to tensor-parallel text inference; the
        // planner's supported-architecture validation rejects this string.
        ModelType::Llada2Moe => "llada2_moe",
        ModelType::NemotronLabsDiffusion => "nemotron_labs_diffusion",
        // Florence-2 is an encoder-decoder (seq2seq) VLM served through its
        // own CLI task pipeline and, on the server, its own single-stream
        // seq2seq worker (issue #1073); never routed to tensor-parallel text
        // inference, because the planner's supported-architecture validation
        // rejects this string. Placeholder keeps the dispatch table total.
        ModelType::Florence2VLM => "florence2",
        // Nemotron-Parse: same seq2seq routing as Florence-2 (CLI driver and
        // dedicated server worker); placeholder keeps the table total.
        ModelType::NemotronParseVLM => "nemotron_parse",
        // Whisper is an ASR model served through the audio endpoints, never
        // routed to tensor-parallel text inference; the loader rejects it
        // earlier. Return a placeholder so the dispatch table stays total.
        ModelType::Whisper => "whisper",
        // Kokoro is a TTS model served through /v1/audio/speech, never routed
        // to tensor-parallel text inference; placeholder keeps the table total.
        ModelType::Kokoro => "kokoro",
        // Nemotron VoiceChat runs its own duplex timeline, never tensor-parallel
        // text inference; placeholder keeps the table total.
        ModelType::NemotronVoiceChat => "nemotron_voicechat",
        // Embedding families are served through /v1/embeddings on their own
        // worker and never reach tensor-parallel text inference; the loader
        // rejects them earlier. Placeholder keeps the table total.
        ModelType::Bert
        | ModelType::XlmRoberta
        | ModelType::ModernBert
        | ModelType::SiglipText
        | ModelType::Gemma3Embedding
        | ModelType::EmbeddingGemma2
        | ModelType::Qwen3Embedding
        | ModelType::MistralContrastive
        | ModelType::GraniteEmbeddingVision
        | ModelType::Qwen3VLEmbedding
        | ModelType::Lfm2Embedding
        | ModelType::Ministral3Embedding
        | ModelType::LlamaBidirec
        | ModelType::LlamaNemotronVLEmbedding
        | ModelType::ColIdefics3
        | ModelType::ColQwen25 => "embedding",
        // Rerankers are served through /v1/rerank on their own worker and never
        // reach tensor-parallel text inference; the loader rejects them
        // earlier. Placeholder keeps the table total.
        ModelType::SequenceClassifier => "reranker",
    }
}

fn detect_num_layers(config: &Value) -> Result<usize> {
    for path in [
        &["text_config", "num_hidden_layers"][..],
        &["language_config", "num_hidden_layers"][..],
        &["num_hidden_layers"][..],
        &["n_layers"][..],
        &["num_layers"][..],
    ] {
        if let Some(value) = value_at_path(config, path).and_then(Value::as_u64) {
            return usize::try_from(value).context("num_layers exceeds usize");
        }
    }

    anyhow::bail!(
        "missing layer-count key; expected one of text_config.num_hidden_layers, \
         language_config.num_hidden_layers, num_hidden_layers, n_layers, or num_layers"
    )
}

fn value_at_path<'a>(value: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut current = value;
    for key in path {
        current = current.get(*key)?;
    }
    Some(current)
}

#[cfg(test)]
#[path = "inference_tests.rs"]
mod tests;
