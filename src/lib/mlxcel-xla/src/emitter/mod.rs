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

//! Rust-native StableHLO text emitter (issue #449 M3 Stage 2d, config.json-driven
//! emit). Ported verbatim from the issue #451 spike `spike/rust-emitter`, then
//! given a [`Config::from_json`](config::Config::from_json) reader so the engine
//! generates its prefill / decode / ragged-decode graphs from a model's
//! `config.json` at load, instead of being pinned to the bundled Llama-3.2-1B
//! `.mlir` assets.
//!
//! Scope: the dense families Llama, Qwen2, Qwen3, Gemma1/2/3, SmolLM3, OLMo2/3,
//! Seed-OSS, MiMo, InternLM3, ExaOne (issues #497 / #499), and the parallel-block
//! and norm-variant pack Cohere/Cohere2, Phi3, StableLM, StarCoder2, Granite,
//! MiniCPM (issue #498). The `Config` is parameterized by dimensions AND by
//! orthogonal architecture flags, so any checkpoint of a supported family (any
//! size) emits correctly and a new family is a flag combination rather than a new
//! code path. The switches the emitter branches on are the RoPE kind (llama3 vs
//! plain, an optional per-layer local base for Gemma3, and an interleaved / partial
//! variant for Cohere / StableLM), the q/k/v / o_proj / MLP biases, the LM-head tie,
//! MLX quantization, the Gemma embedding scale / `(1+w)` RMSNorm / GeGLU MLP, the
//! per-layer norm placement ([`NormStyle`](config::NormStyle): pre-norm, Gemma
//! four-norm, or OLMo reordered post-norm) plus the mean-subtract LayerNorm (with an
//! optional bias) for Cohere / StableLM / StarCoder2, an optional q/k normalization
//! ([`QkNorm`](config::QkNorm): per-head for Qwen3 / Gemma3, flat for OLMo2/3), the
//! sliding-window schedule, Gemma2/3 soft-caps, a per-layer NoPE mask (SmolLM3), the
//! block structure (sequential or Cohere's parallel attention+MLP), the dense
//! (StarCoder2) MLP, and the Granite / MiniCPM / Cohere scalar multipliers. The
//! single-token decode, ragged (continuous-batching) decode, and prefill graphs
//! share one per-layer core (issues #494 / #498), so a family is authored once and
//! reaches all three. MiniCPM3 (MLA attention) is rejected pending a follow-up.
//!
//! Pure Rust (no IREE), so it compiles and is unit-tested without the `iree`
//! feature; only the IREE engine consumes it. The bundled `.mlir` assets remain
//! as the byte-exact regression fixtures the test below checks the emitter against
//! (the spike that generated them produces identical output, proven here).

mod builder;
mod config;
mod config_bounds;
mod delta;
mod delta_chunk;
mod delta_model;
#[cfg(test)]
mod delta_tests;
mod dense_family;
mod dense_family_readers;
mod falcon_h1_config;
mod gemma3n;
mod gemma3n_audio_attention;
mod gemma3n_audio_emit;
mod gemma3n_audio_math;
mod gemma3n_audio_ops;
mod gemma3n_audio_schema;
mod gemma3n_decode;
mod gemma3n_emit;
mod gemma3n_emit_ops;
mod gemma3n_math;
mod gemma3n_qmv;
mod gemma3n_schema;
mod gemma3n_weights;
mod gemma4_config;
pub(crate) mod hyper_connection;
mod jamba_config;
mod kimi_linear_config;
mod layer_attn;
mod layer_loop;
mod lfm2_config;
mod llama4_config;
mod mamba1_config;
mod mistral3_config;
mod mla_config;
mod model;
mod moe;
mod moe_families;
mod moe_families_hybrid;
mod moe_packed;
mod moe_routing;
mod molmo2_config;
mod molmo2_vision;
mod molmo_vision;
mod molmo_vision_config;
mod molmo_vision_f16;
mod molmo_vision_ops;
mod nemotron_h_config;
pub(crate) mod numeric_ops;
mod phi4_audio;
mod plamo2_config;
mod ple;
mod prefill_plan;
pub(crate) mod production_probe_ops;
mod quant_plan;
mod quant_scale;
mod qwen2_5_vl;
mod qwen2_vl;
mod qwen3_next_config;
mod qwen3_vl;
mod qwen3_vl_ops;
mod recurrent_checkpoint;
mod recurrent_config;
mod recurrent_gemma_checkpoint;
mod recurrent_gemma_config;
mod rope;
mod rope_config;
mod rwkv7_config;
mod short_conv_checkpoint;
mod ssm;
mod ssm_mamba1;
mod ssm_plamo2;
mod ssm_rglru;
mod ssm_rwkv7;
mod ssm_scan;
mod ssm_short_conv;
#[cfg(test)]
mod ssm_tests;
mod vision;
mod vision_config;
mod youtu_vl;
mod youtu_vl_plan;

#[cfg(test)]
mod context_tests;
#[cfg(test)]
mod falcon_h1_tests;
#[cfg(test)]
mod gpt_oss_tests;
#[cfg(test)]
pub(crate) mod hlo_eval_tests;
#[cfg(test)]
mod jamba_tests;
#[cfg(test)]
mod kimi_linear_tests;
#[cfg(test)]
mod mla_absorb_tests;
#[cfg(test)]
mod moe_block_float_tests;
#[cfg(test)]
mod moe_compile_tests;
#[cfg(test)]
mod moe_families_tests;
#[cfg(test)]
mod moe_packed_tests;
#[cfg(test)]
mod nemotron_h_tests;
#[cfg(test)]
mod packed_layer_tests;
#[cfg(test)]
mod plamo2_tests;
#[cfg(test)]
mod prefill_chunk_tests;
#[cfg(test)]
mod recurrent_gemma_tests;
#[cfg(all(test, target_os = "macos"))]
mod recurrent_metal_compile_tests;
#[cfg(test)]
mod recurrent_ragged_tests;
#[cfg(test)]
mod recurrent_tests;
#[cfg(test)]
mod rope_hf_reference;
#[cfg(test)]
mod rope_tests;
#[cfg(test)]
mod rwkv7_tests;
#[cfg(test)]
mod short_conv_tests;

#[allow(unused_imports)]
pub(crate) use config::{
    Config, DeepStackConfig, MlaConfig, MropeConfig, MropeLayout, NormStyle, Phi4LoraConfig,
    QkNorm, QuantConfig, WeightScheme,
};
#[allow(unused_imports)]
pub(crate) use gemma3n::{
    Gemma3nConfig, Gemma3nLayerType, Gemma3nPleDType, Gemma3nPleMetadata, validate_gemma3n_ple,
};
#[allow(unused_imports)]
pub(crate) use gemma3n_audio_emit::{emit_gemma3n_audio_encode, emit_gemma3n_audio_merge_ple};
#[allow(unused_imports)]
pub(crate) use gemma3n_audio_schema::{
    WeightSpec as Gemma3nAudioGraphWeightSpec,
    encoder_weight_specs as gemma3n_audio_encoder_weights,
    merge_weight_specs as gemma3n_audio_merge_weights,
};
#[allow(unused_imports)]
pub(crate) use gemma3n_decode::{
    emit_gemma3n_decode, emit_gemma3n_decode_ragged, emit_gemma3n_decode_ragged_with,
    emit_gemma3n_decode_ragged_with_qmv, emit_gemma3n_decode_with, emit_gemma3n_decode_with_qmv,
};
#[cfg(feature = "diagnostics")]
pub use gemma3n_emit::{Gemma3nDiagnosticLayout, Gemma3nDiagnosticSegment};
#[cfg(feature = "diagnostics")]
pub(crate) use gemma3n_emit::{
    emit_gemma3n_all_layer_diagnostics_with_qmv, emit_gemma3n_prefill_diagnostics_with_qmv,
};
#[allow(unused_imports)]
pub(crate) use gemma3n_emit::{
    emit_gemma3n_prefill, emit_gemma3n_prefill_embeddings_ple,
    emit_gemma3n_prefill_embeddings_ple_with, emit_gemma3n_prefill_embeddings_ple_with_qmv,
    emit_gemma3n_prefill_with, emit_gemma3n_prefill_with_qmv,
};
#[allow(unused_imports)]
pub(crate) use gemma3n_qmv::{
    artifact_identity as gemma3n_qmv_artifact_identity, is_available as gemma3n_qmv_is_available,
};
#[cfg(all(feature = "diagnostics", xla_iree_cuda))]
pub use gemma3n_qmv::{
    run_altup_correct_diagnostic_probe as run_gemma3n_altup_correct_diagnostic_probe,
    run_altup_predict_diagnostic_probe as run_gemma3n_altup_predict_diagnostic_probe,
    run_attention_diagnostic_probe as run_gemma3n_attention_diagnostic_probe,
    run_decode_attention_diagnostic_probe as run_gemma3n_decode_attention_diagnostic_probe,
    run_dense_mlp_diagnostic_probe as run_gemma3n_dense_mlp_diagnostic_probe,
    run_diagnostic_probe as run_gemma3n_qmv_diagnostic_probe,
    run_initial_altup_diagnostic_probe as run_gemma3n_initial_altup_diagnostic_probe,
    run_ple_diagnostic_probe as run_gemma3n_ple_diagnostic_probe,
    run_ple_injection_all_planes_diagnostic_probe as run_gemma3n_ple_injection_all_planes_diagnostic_probe,
    run_ple_injection_diagnostic_probe as run_gemma3n_ple_injection_diagnostic_probe,
    run_post_attention_diagnostic_probe as run_gemma3n_post_attention_diagnostic_probe,
    run_rms_diagnostic_probe as run_gemma3n_rms_diagnostic_probe,
    run_sdpa_vector_context_diagnostic_probe as run_gemma3n_sdpa_vector_context_diagnostic_probe,
};
#[allow(unused_imports)]
pub(crate) use gemma3n_schema::gemma3n_graph_weight_shapes;
#[allow(unused_imports)]
pub(crate) use gemma3n_weights::{Gemma3nWeightSpec, gemma3n_weight_specs};
#[allow(unused_imports)]
pub(crate) use layer_loop::{LayerLoop, LayerVisit};
#[allow(unused_imports)]
pub(crate) use mla_config::mla_absorb_requested;
#[allow(unused_imports)]
pub(crate) use phi4_audio::{
    Phi4AudioConfig, Phi4AudioDiagnosticSpec, Phi4AudioWeightSpec, emit_phi4_audio,
    emit_phi4_audio_diagnostic_with, emit_phi4_audio_with, phi4_audio_diagnostic_specs,
    phi4_audio_weight_specs, validate_phi4_audio_weight_shapes,
};
#[allow(unused_imports)]
pub(crate) use quant_plan::{
    HeaderEntry, HeaderProbe, XLA_QUANT_MODES, check_packed_spec, check_tensor_spec,
    checkpoint_header, header_checkpoint_tensor, header_tensor, packed_spec_biases,
    parse_quantization, resolve_header_tensor, vision_tensor_packing,
};
#[allow(unused_imports)]
pub(crate) use quant_scale::{QuantScaleDtype, resolve_quant_scale_dtype};
#[cfg(feature = "diagnostics")]
pub(crate) use qwen2_5_vl::{Qwen25VlVisionDiagnosticLayout, emit_qwen2_5_vl_diagnostics};
#[allow(unused_imports)]
pub(crate) use qwen2_vl::{
    QWEN2_VL_PATCH_BUCKETS, Qwen2VlConfig, Qwen2VlGridPlan, Qwen2VlHostInputs, Qwen2VlWeightSpec,
    QwenVlVisionVariant, prepare_qwen2_vl_host_inputs,
};
#[allow(unused_imports)]
pub(crate) use qwen2_vl::{emit_qwen2_vl, emit_qwen2_vl_with};
#[allow(unused_imports)]
pub(crate) use qwen3_vl::emit_qwen3_vl;
#[cfg(feature = "diagnostics")]
pub(crate) use qwen3_vl::emit_qwen3_vl_diagnostics;
#[allow(unused_imports)]
pub(crate) use qwen3_vl::{
    QWEN3_VL_BLOCK_DIAGNOSTIC_STAGES, QWEN3_VL_DIAGNOSTIC_BLOCK, QWEN3_VL_FIRST_DIAGNOSTIC_BLOCK,
    QWEN3_VL_PATCH_BUCKETS, Qwen3VlConfig, Qwen3VlGridPlan, Qwen3VlHostInputs, Qwen3VlWeightSpec,
    prepare_qwen3_vl_host_inputs,
};
// MoE FFN config types (issue #500), read by the weight loader (`iree.rs`) and the
// validation harness. `SharedExpertConfig` is only named in some build cfgs.
#[allow(unused_imports)]
pub(crate) use config::{ExpertAct, MoeConfig, MoeScoring, SharedExpertConfig};
#[allow(unused_imports)]
pub(crate) use moe_families::{ExpertBank, MoeTensorNames, SharedExpertLayout};
#[allow(unused_imports)]
pub(crate) use moe_packed::{ExpertSlot, PackedExpertSpecs};
// SSM mixer types (issue #3337), consumed by the probe runner and #3338.
#[allow(unused_imports)]
pub(crate) use config::{BcdtNorm, SSM_DEFAULT_CHUNK_SIZE, SsmConfig, SsmKind};
// Per-layer mixer schedule and the threaded recurrent-state ABI (issue #3338),
// consumed by the IREE runtime (#3339) and the SSM model check.
#[allow(unused_imports)]
pub(crate) use config::{MixerKind, StateElem, StateTensorSpec};
#[allow(unused_imports)]
pub(crate) use rwkv7_config::Rwkv7Config;
#[allow(unused_imports)]
pub(crate) use ssm_scan::SsmPrefillForm;
// Gated delta-rule types (issue #3352), consumed by the probe runner and the
// #3353/#3354 model wiring.
#[allow(unused_imports)]
pub(crate) use delta::{DELTA_DEFAULT_CHUNK, DeltaConfig, DeltaGate};
// `resolve_precision` and the precision-taking `*_with` emit variants are consumed
// by the IREE execution path; the f32-default `emit_*` wrappers by the byte-exact
// regression tests. Which set is live depends on the build cfg (`iree` vs `test`),
// so allow the re-export to be unused in the other. `emit_decode_batched` (the
// superseded uniform-B Stage-1 graph) is re-exported for the validation harness.
#[allow(unused_imports)]
pub(crate) use builder::{
    PACKED_EXPERTS_ENV, Precision, ProjectionLayout, check_packed_supported, default_precision,
    packed_experts_default, packed_experts_with_override, packed_runs_on, precision_env_override,
    quant_in_graph, resolve_pinned_precision_with_override, resolve_precision,
    resolve_precision_checked, target_flags_with_rocm_target,
};
/// Test support only (issue #3060): toggle the single-sequence decode scalar ABI
/// per thread so the device gate can compile and run both the scalar and the
/// legacy buffer-view variants.
#[cfg(feature = "test-support")]
pub(crate) use model::set_decode_scalar_abi_for_thread;
#[allow(unused_imports)]
pub(crate) use model::{
    PREFILL_EMBEDDINGS_MASKED_VALUE, PositionInputMode, PrefillEmbeddingsDType,
    PrefillEmbeddingsInputMetadata, ProbeMode, emit_decode, emit_decode_batched,
    emit_decode_buffer_abi, emit_decode_ragged, emit_decode_ragged_with,
    emit_decode_ragged_with_native, emit_decode_with, emit_decode_with_native, emit_delta_probe,
    emit_delta_probe_with, emit_moe_probe, emit_moe_probe_with, emit_prefill,
    emit_prefill_embeddings, emit_prefill_embeddings_deepstack_diagnostics_with,
    emit_prefill_embeddings_deepstack_with, emit_prefill_embeddings_with, emit_prefill_with,
    emit_ssm_probe, emit_ssm_probe_with, graph_weight_shapes, mrope_axis_selector,
    validate_prefill_embeddings_attention_bias, validate_prefill_embeddings_metadata,
};
#[allow(unused_imports)]
pub(crate) use molmo_vision::emit_molmo_vision;
#[cfg(feature = "diagnostics")]
pub(crate) use molmo_vision::emit_molmo_vision_diagnostics;
#[allow(unused_imports)]
pub(crate) use molmo_vision_config::{
    MolmoVisionConfig, MolmoVisionWeightDType, MolmoVisionWeightSpec,
};
#[allow(unused_imports)]
pub(crate) use molmo2_config::{Molmo2VisionConfig, Molmo2VisionWeightSpec};
#[allow(unused_imports)]
pub(crate) use molmo2_vision::emit_molmo2_vision;
#[cfg(feature = "diagnostics")]
pub(crate) use molmo2_vision::emit_molmo2_vision_diagnostics;
#[cfg(feature = "test-support")]
pub(crate) use prefill_plan::set_prefill_chunk_for_thread;
#[allow(unused_imports)]
pub(crate) use prefill_plan::{
    OnePassReason, PrefillEntry, PrefillPlan, refuse_attention_past_chunk,
};
// Fixed contraction precision of each vision graph, shared with the runtime's
// operator numeric contract (issue #3211).
#[allow(unused_imports)]
pub(crate) use molmo_vision::MOLMO_VISION_PRECISION;
#[allow(unused_imports)]
pub(crate) use molmo2_vision::MOLMO2_VISION_PRECISION;
#[allow(unused_imports)]
pub(crate) use qwen3_vl::qwen3_vl_vision_precision;
#[allow(unused_imports)]
pub(crate) use vision::LLAVA_VISION_PRECISION;
#[allow(unused_imports)]
pub(crate) use vision::emit_vision;
#[allow(unused_imports)]
pub(crate) use youtu_vl::YOUTU_VL_VISION_PRECISION;
// The only consumer is `IreeVisionDiagnosticProjector` in `vision_runtime`, which
// is gated on `diagnostics` alone. The `test` arm is kept deliberately: it is the
// only thing that compiles `emit_vision_impl(config, true)` in a build that does
// not enable `diagnostics`, and `diagnostics` implies `iree`, which needs an IREE
// distribution and so is never on in CI. Keeping the arm therefore means the
// diagnostic emit path is still type-checked by `cargo test`, at the price of the
// re-export having no consumer there. Same reason as the sibling blocks above.
#[allow(unused_imports)]
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) use vision::emit_vision_diagnostics;
#[allow(unused_imports)]
pub(crate) use vision_config::{
    LlavaVisionConfig, VisionActivation, VisionProjector, VisionWeightSpec,
};
#[allow(unused_imports)]
pub(crate) use youtu_vl::emit_youtu_vl;
#[cfg(feature = "diagnostics")]
pub(crate) use youtu_vl::emit_youtu_vl_diagnostics;
#[cfg(feature = "diagnostics")]
pub use youtu_vl_plan::YOUTU_VL_DIAGNOSTIC_ABI_VERSION;
#[allow(unused_imports)]
pub(crate) use youtu_vl_plan::{
    YoutuVlHostInputs, YoutuVlVisionConfig, prepare_youtu_vl_host_inputs,
};

#[cfg(test)]
mod tests {
    use super::config::{NormStyle, Phi4LoraConfig, QkNorm, RopeScaling};
    use super::*;

    const CONFIG_JSON: &str = include_str!("../../assets/llama-3.2-1b/config.json");
    const QWEN_CONFIG_JSON: &str = include_str!("../../assets/qwen2.5-0.5b/config.json");
    // Dense arch pack (#498) synthetic fixtures.
    const COHERE_CFG: &str = include_str!("../../assets/cohere/config.json");
    const COHERE2_CFG: &str = include_str!("../../assets/cohere2/config.json");
    const PHI3_CFG: &str = include_str!("../../assets/phi3/config.json");
    const STABLELM_CFG: &str = include_str!("../../assets/stablelm/config.json");
    const STARCODER2_CFG: &str = include_str!("../../assets/starcoder2/config.json");
    const GRANITE_CFG: &str = include_str!("../../assets/granite/config.json");
    const MINICPM_CFG: &str = include_str!("../../assets/minicpm/config.json");

    fn occurs(haystack: &str, needle: &str) -> usize {
        haystack.matches(needle).count()
    }

    /// Arg count of an emitted module = the number of `loc("...")` markers, since
    /// the signature renders exactly one per func argument and the body carries
    /// none.
    fn arg_count(mlir: &str) -> usize {
        occurs(mlir, "loc(\"")
    }

    /// A tiny Qwen2-shaped config (plain RoPE + QKV bias) for the structural emit
    /// tests: small dims keep the emitted text tiny while exercising every
    /// bias-bearing path. `qkv_bias` is the only difference from the Llama-shaped
    /// counterpart, so a with/without diff isolates exactly the bias surface.
    fn qwen_like(qkv_bias: bool) -> Config {
        Config {
            hidden: 8,
            inter: 16,
            n_layers: 2,
            n_q: 2,
            n_kv: 1,
            head_dim: 4,
            eps: 1e-6,
            rope_theta: 1_000_000.0,
            vocab: 10,
            rope: RopeScaling::Plain,
            qkv_bias,
            tie_word_embeddings: true,
            quantization: None,
            embed_scale: false,
            norm_one_plus: false,
            mlp_geglu: false,
            norm_style: NormStyle::Plain,
            qk_norm: None,
            rope_local_base: None,
            query_pre_attn_scalar: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            sliding_window: None,
            // The #497 and #498 switches all default off for a Qwen-shaped config;
            // pull them (sliding_pattern, use_rope_layers, weight_scheme, and the
            // dense-arch-pack flags) from the reference Llama config.
            ..Config::llama_3_2_1b()
        }
    }

    fn phi4_like() -> Config {
        Config {
            context_capacity: 8,
            hidden: 8,
            inter: 16,
            n_layers: 2,
            n_q: 2,
            n_kv: 1,
            head_dim: 4,
            rotary_dim: Some(4),
            vocab: 32,
            tie_word_embeddings: true,
            fused_qkv: true,
            fused_gate_up: true,
            phi4_lora: Some(Phi4LoraConfig {
                speech_rank: 3,
                speech_scale: 2.0,
                vision_rank: 2,
                vision_scale: 2.5,
            }),
            ..Config::llama_3_2_1b()
        }
    }

    #[test]
    fn phi4mm_graphs_carry_explicit_scalar_and_per_row_adapter_modes() {
        let config = phi4_like();
        let prefill = emit_prefill(&config, false);
        let decode = emit_decode(&config, false);
        let ragged = emit_decode_ragged(&config, 4, false).unwrap();
        assert!(prefill.contains("tensor<i32> loc(\"adapter_mode\")"));
        assert!(decode.contains("tensor<i32> loc(\"adapter_mode\")"));
        assert!(ragged.contains("tensor<4xi32> loc(\"adapter_mode\")"));
        for graph in [&prefill, &decode, &ragged] {
            for adapter in ["speech", "vision"] {
                for projection in ["qkv", "o", "gate_up", "down"] {
                    assert!(
                        graph.contains(&format!("{projection}.lora_A.{adapter}")),
                        "missing {projection} A/{adapter}"
                    );
                    assert!(
                        graph.contains(&format!("{projection}.lora_B.{adapter}")),
                        "missing {projection} B/{adapter}"
                    );
                }
            }
            assert!(
                graph.contains("stablehlo.compare"),
                "mode gating must compare the request input"
            );
            assert!(
                graph.contains("stablehlo.select"),
                "mode gating must select adapter deltas without mutating base weights"
            );
        }
    }

    #[test]
    #[should_panic(expected = "Phi4MM requires per-row ragged decode")]
    fn phi4mm_rejects_uniform_batched_decode() {
        let _ = emit_decode_batched(&phi4_like(), 4, false).unwrap();
    }

    fn mrope_qwen(layout: MropeLayout) -> Config {
        Config {
            context_capacity: 8,
            hidden: 24,
            n_q: 2,
            head_dim: 12,
            mrope: Some(MropeConfig {
                sections: [2, 2, 2],
                layout,
            }),
            ..qwen_like(true)
        }
    }

    /// A tiny Gemma2-shaped config with every Gemma2 switch on: `(1 + w)` norm,
    /// four per-layer norms, GeGLU, embedding scale, attention / final logit
    /// soft-cap, and a non-square `o_proj` (`n_q*head_dim = 12 != hidden = 8`, as
    /// in real Gemma2) for the shared-attention-core coverage test (issue #494).
    /// `n_layers = 4` gives two local (even) and two global (odd) layers so the
    /// sliding-window alternation (issue #495) is observable; `sliding_window` is
    /// the only knob the window tests vary (the coverage test passes `None`). Small
    /// dims keep the emitted text tiny while exercising every Gemma2 path.
    fn gemma2_like(sliding_window: Option<usize>) -> Config {
        Config {
            hidden: 8,
            inter: 16,
            n_layers: 4,
            n_q: 2,
            n_kv: 1,
            head_dim: 6,
            eps: 1e-6,
            rope_theta: 1e4,
            vocab: 10,
            rope: RopeScaling::Plain,
            qkv_bias: false,
            tie_word_embeddings: true,
            quantization: None,
            embed_scale: true,
            norm_one_plus: true,
            mlp_geglu: true,
            norm_style: NormStyle::GemmaFf,
            qk_norm: None,
            rope_local_base: None,
            query_pre_attn_scalar: Some(6.0),
            attn_logit_softcap: Some(50.0),
            final_logit_softcap: Some(30.0),
            sliding_window,
            // sliding_pattern (2), use_rope_layers, weight_scheme, and the #498 flags
            // take their Llama defaults.
            ..Config::llama_3_2_1b()
        }
    }

    /// A tiny MoE config (issue #500): Qwen2-MoE-shaped attention (plain RoPE +
    /// q/k/v bias, untied head) with a 4-expert, top-2 MoE FFN. `shared` toggles the
    /// gated shared-expert branch (present for Qwen2-MoE, absent for Mixtral), the
    /// one knob the shared-expert tests vary. Small dims keep the emitted text tiny
    /// while exercising the router, the stacked experts, and the shared expert.
    fn moe_like(shared: bool) -> Config {
        Config {
            hidden: 8,
            inter: 16,
            n_layers: 2,
            n_q: 2,
            n_kv: 1,
            head_dim: 4,
            eps: 1e-6,
            rope_theta: 1_000_000.0,
            vocab: 10,
            rope: RopeScaling::Plain,
            qkv_bias: true,
            tie_word_embeddings: false,
            norm_style: NormStyle::Plain,
            moe: Some(MoeConfig {
                n_experts: 4,
                top_k: 2,
                intermediate: 12,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
                scoring: MoeScoring::Softmax,
                expert_act: ExpertAct::SwiGlu,
                shared: if shared {
                    Some(SharedExpertConfig {
                        intermediate: 10,
                        gated: true,
                    })
                } else {
                    None
                },
                first_k_dense: 0,
                layer_mask: None,
                weight_prefix: "mlp",
                names: crate::emitter::moe_families::MoeTensorNames::SWITCH_MLP,
                expert_bias: false,
                parallel_dense: false,
            }),
            // sliding_pattern (2), use_rope_layers, weight_scheme, and the #498
            // dense-arch-pack flags take their Llama defaults.
            ..Config::llama_3_2_1b()
        }
    }

    /// A `Config` parsed from the real Llama-3.2-1B-Instruct `config.json` emits
    /// every bundled graph byte-for-byte, so switching from `include_str!` to
    /// emit-at-load cannot change the compiled graphs for this model. Asserted
    /// through the reusable per-architecture validation harness (issue #496),
    /// which owns the golden fixtures (`crate::validation::LLAMA_3_2_1B`); adding
    /// a family is then a registry row rather than a copy of this test.
    #[test]
    fn from_json_reproduces_bundled_assets_byte_for_byte() {
        let report = crate::validation::check_arch(&crate::validation::LLAMA_3_2_1B)
            .expect("llama-3.2-1b fixture parses at the default precision");
        assert!(report.passed(), "{report}");
    }

    /// `from_json` reads the same values the spike hard-coded, so it emits
    /// identically to the in-code `llama_3_2_1b()` reference.
    #[test]
    fn from_json_matches_hardcoded_reference_config() {
        let from = Config::from_json_str(CONFIG_JSON).expect("parse");
        let hard = Config::llama_3_2_1b();
        assert_eq!(emit_prefill(&from, false), emit_prefill(&hard, false));
        assert_eq!(emit_decode(&from, true), emit_decode(&hard, true));
    }

    /// Stage B: the real Qwen2.5-0.5B `config.json` parses to the Qwen2
    /// architecture switches (plain RoPE + QKV bias) and the right dimensions.
    #[test]
    fn from_json_parses_qwen2_architecture() {
        let c = Config::from_json_str(QWEN_CONFIG_JSON).expect("parse Qwen2.5-0.5B config.json");
        assert!(c.qkv_bias, "Qwen2 carries a q/k/v projection bias");
        assert_eq!(c.rope, RopeScaling::Plain, "Qwen2.5-0.5B uses plain RoPE");
        assert_eq!(c.hidden, 896);
        assert_eq!(c.inter, 4864);
        assert_eq!(c.n_layers, 24);
        assert_eq!(c.n_q, 14);
        assert_eq!(c.n_kv, 2);
        assert_eq!(c.head_dim, 64, "no explicit head_dim -> hidden / n_q");
        assert_eq!(c.vocab, 151936);
        assert_eq!(c.rope_theta, 1_000_000.0);
        assert_eq!(c.eps, 1e-6);
    }

    /// An unsupported `rope_scaling` is rejected with a clear message rather
    /// than mis-emitted. (Mamba1 and the other supported families have their
    /// own parse tests.)
    #[test]
    fn from_json_rejects_unsupported_configs() {
        // yarn RoPE (e.g. OLMo3 at full size) is not supported yet.
        let yarn = r#"{"model_type":"qwen2","tie_word_embeddings":true,"hidden_size":8,
            "num_attention_heads":2,"intermediate_size":16,"num_hidden_layers":2,
            "num_key_value_heads":1,"rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10,
            "rope_scaling":{"rope_type":"yarn","factor":4.0}}"#;
        assert!(
            Config::from_json_str(yarn)
                .unwrap_err()
                .contains("rope_type")
        );
    }

    /// Gemma2 parses to its architecture switches: the soft-caps, the query
    /// pre-attention scale, plain RoPE, and the `gemma2` structural flag. Uses the
    /// Gemma2-9B values, where `query_pre_attn_scalar` (224) differs from `head_dim`
    /// (256), so the scale must come from the former, not the latter.
    #[test]
    fn from_json_parses_gemma2() {
        let g = r#"{"model_type":"gemma2","hidden_size":3584,"num_attention_heads":16,
            "num_key_value_heads":8,"head_dim":256,"intermediate_size":14336,
            "num_hidden_layers":42,"rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":256000,
            "query_pre_attn_scalar":224,"attn_logit_softcapping":50.0,
            "final_logit_softcapping":30.0,"hidden_activation":"gelu_pytorch_tanh"}"#;
        let c = Config::from_json_str(g).expect("gemma2 parses");
        assert_eq!(c.norm_style, NormStyle::GemmaFf);
        assert!(c.embed_scale && c.norm_one_plus && c.mlp_geglu);
        assert!(c.qk_norm.is_none(), "Gemma2 has no q/k norm");
        assert!(c.rope_local_base.is_none(), "Gemma2 has a single RoPE base");
        assert_eq!(c.rope, RopeScaling::Plain);
        assert_eq!(c.query_pre_attn_scalar, Some(224.0));
        assert_eq!(c.attn_logit_softcap, Some(50.0));
        assert_eq!(c.final_logit_softcap, Some(30.0));
        assert_eq!(c.head_dim, 256, "explicit head_dim (!= hidden/n_q)");
        assert!(c.tie_word_embeddings, "Gemma2 ties embeddings by default");
        assert_eq!(
            c.sliding_window,
            Some(4096),
            "absent sliding_window defaults to the HF Gemma2 4096"
        );
        // The scale is query_pre_attn_scalar^-0.5 (224), NOT head_dim^-0.5 (256).
        assert_eq!(c.scale(), (224.0f64.powf(-0.5)) as f32);
        assert_ne!(c.scale(), (256.0f32).powf(-0.5), "must not use head_dim");
    }

    /// Untied embeddings are supported (issue #449 M3 Stage 2d): `from_json` reads
    /// `tie_word_embeddings = false`, and an absent field defaults to tied (the HF
    /// `PretrainedConfig` default).
    #[test]
    fn from_json_accepts_untied_embeddings() {
        let untied = r#"{"model_type":"qwen2","tie_word_embeddings":false,"hidden_size":8,
            "num_attention_heads":2,"intermediate_size":16,"num_hidden_layers":2,
            "num_key_value_heads":1,"rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10}"#;
        let c = Config::from_json_str(untied).expect("untied qwen2 parses");
        assert!(
            !c.tie_word_embeddings,
            "tie_word_embeddings=false -> untied"
        );

        let absent = r#"{"model_type":"qwen2","hidden_size":8,
            "num_attention_heads":2,"intermediate_size":16,"num_hidden_layers":2,
            "num_key_value_heads":1,"rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10}"#;
        assert!(
            Config::from_json_str(absent)
                .expect("absent field parses")
                .tie_word_embeddings,
            "absent tie_word_embeddings defaults to tied"
        );
    }

    /// Turning on `qkv_bias` adds exactly the three q/k/v projection biases per
    /// layer to every graph kind, and the adds that consume them: the single-token
    /// decode adds one `stablehlo.add` per bias; the seq graphs (prefill / batched
    /// / ragged) add a broadcast + an add per bias. A with/without diff over an
    /// otherwise-identical config isolates exactly the bias surface, so nothing
    /// else in the graph shifted.
    #[test]
    fn qkv_bias_adds_three_biases_per_layer_to_every_graph() {
        let with = qwen_like(true);
        let without = qwen_like(false);
        let nl = with.n_layers;

        // single-token decode: +3*L args, +3*L adds, no extra broadcasts.
        let d_with = emit_decode(&with, false);
        let d_without = emit_decode(&without, false);
        assert_eq!(
            arg_count(&d_with) - arg_count(&d_without),
            3 * nl,
            "decode args"
        );
        assert_eq!(
            occurs(&d_with, "stablehlo.add ") - occurs(&d_without, "stablehlo.add "),
            3 * nl,
            "decode bias adds"
        );
        assert_eq!(
            occurs(&d_with, "broadcast_in_dim"),
            occurs(&d_without, "broadcast_in_dim"),
            "single-token bias is shape-matched, so no extra broadcast"
        );

        // seq graphs: +3*L args, +3*L adds, +3*L broadcasts.
        let seq = [
            (
                emit_prefill(&with, false),
                emit_prefill(&without, false),
                "prefill",
            ),
            (
                super::model::emit_decode_batched(&with, 4, false).unwrap(),
                super::model::emit_decode_batched(&without, 4, false).unwrap(),
                "batched",
            ),
            (
                emit_decode_ragged(&with, 4, false).unwrap(),
                emit_decode_ragged(&without, 4, false).unwrap(),
                "ragged",
            ),
        ];
        for (g_with, g_without, name) in seq {
            assert_eq!(
                arg_count(&g_with) - arg_count(&g_without),
                3 * nl,
                "{name} args"
            );
            assert_eq!(
                occurs(&g_with, "stablehlo.add ") - occurs(&g_without, "stablehlo.add "),
                3 * nl,
                "{name} bias adds"
            );
            assert_eq!(
                occurs(&g_with, "broadcast_in_dim") - occurs(&g_without, "broadcast_in_dim"),
                3 * nl,
                "{name} bias broadcasts"
            );
        }
    }

    /// The q/k/v bias args are appended after `wv` in k/q/v order for every layer,
    /// matching `weight_specs` (`weights.rs`) so the loaded weight buffers line up
    /// with the emitted graph args.
    #[test]
    fn qkv_bias_args_follow_wv_in_k_q_v_order() {
        let c = qwen_like(true);
        let mlir = emit_decode(&c, false);
        for li in 0..c.n_layers {
            let at = |k: &str| {
                mlir.find(&format!("params['layers'][{li}]['{k}']"))
                    .unwrap_or_else(|| panic!("layer {li} missing {k}"))
            };
            let (wv, bk, bq, bv) = (at("wv"), at("bk"), at("bq"), at("bv"));
            assert!(
                wv < bk && bk < bq && bq < bv,
                "layer {li}: expected wv < bk < bq < bv arg order"
            );
        }
    }

    /// The Llama path is bias-free: no bias args leak onto a `qkv_bias = false`
    /// architecture (the guard that keeps Llama byte-identical).
    #[test]
    fn llama_graph_has_no_qkv_bias_args() {
        let mlir = emit_decode(&Config::llama_3_2_1b(), true);
        assert!(!mlir.contains("['bq']"));
        assert!(!mlir.contains("['bk']"));
        assert!(!mlir.contains("['bv']"));
    }

    /// Issue #3043: the single-token decode graph holds its KV cache in two
    /// module-level mutable globals instead of the argument list, so IREE
    /// updates the cache in place and stops copying the full cache into a fresh
    /// output tensor every step. The graph must therefore take and return no
    /// cache at all, and it must export the seeding entry the shim probes for.
    /// The ragged and prefill graphs keep the full-cache ABI.
    ///
    /// Pinned to `Precision::F32` so the f32 global type asserted here does not
    /// depend on `MLXCEL_XLA_PRECISION`; the narrowed (f16/bf16) global is
    /// covered by `single_decode_cache_global_uses_the_contraction_precision`.
    #[test]
    fn single_decode_threads_kv_through_module_globals() {
        let c = Config::llama_3_2_1b();
        let mlir = emit_decode_with(&c, true, Precision::F32);
        let cache_ty = format!(
            "tensor<{}x{}x{}x{}xf32>",
            c.n_layers,
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim()
        );
        assert!(
            mlir.contains(&format!("util.global private mutable @kcache : {cache_ty}")),
            "decode must declare the K global: {cache_ty}"
        );
        assert!(
            mlir.contains(&format!("util.global private mutable @vcache : {cache_ty}")),
            "decode must declare the V global: {cache_ty}"
        );
        for symbol in ["kcache", "vcache"] {
            assert!(
                !mlir.contains(&format!("loc(\"{symbol}\")")),
                "the cache must not stay an argument: {symbol}"
            );
            assert!(
                mlir.contains(&format!("util.global.load @{symbol} : {cache_ty}")),
                "the step must read {symbol} from its global"
            );
        }
        assert!(
            mlir.contains(&format!("func.func public @kv_import(%k: {cache_ty}")),
            "the shim seeds the globals through @kv_import"
        );
        // One output (the sampled token), not the two full caches.
        let main_signature = mlir
            .split("func.func public @main(")
            .nth(1)
            .expect("decode main function")
            .split("{\n")
            .next()
            .expect("signature text");
        assert!(
            main_signature.contains(") -> tensor<i32>"),
            "decode returns the token only: {main_signature}"
        );

        // The other graph kinds keep the full-cache ABI: the ragged decode takes
        // the caches as arguments, and prefill still returns them.
        let ragged = emit_decode_ragged(&c, 4, false).unwrap();
        assert!(
            ragged.contains("loc(\"kcache\")"),
            "ragged decode keeps the full-cache argument ABI"
        );
        let prefill = emit_prefill(&c, false);
        let prefill_signature = prefill
            .split("func.func public @main(")
            .nth(1)
            .expect("prefill main function")
            .split("{\n")
            .next()
            .expect("signature text");
        assert!(
            prefill_signature.contains(&cache_ty),
            "prefill still returns the full caches: {prefill_signature}"
        );
    }

    /// Issue #2886: the single-sequence decode stores its KV globals in the
    /// contraction precision, so the f16/bf16 dot_generals read the cache
    /// without a per-step whole-slab `stablehlo.convert`. The import entry keeps
    /// the f32 prefill signature and narrows once per request.
    #[test]
    fn single_decode_cache_global_uses_the_contraction_precision() {
        let c = Config::llama_3_2_1b();
        let f32_graph = emit_decode_with(&c, true, Precision::F32);
        let f16_graph = emit_decode_with(&c, true, Precision::F16);
        let bf16_graph = emit_decode_with(&c, true, Precision::Bf16);
        let shape = format!(
            "{}x{}x{}x{}",
            c.n_layers,
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim()
        );
        let f32_ty = format!("tensor<{shape}xf32>");
        let f16_ty = format!("tensor<{shape}xf16>");
        let bf16_ty = format!("tensor<{shape}xbf16>");
        assert!(
            f32_graph.contains(&format!("util.global private mutable @kcache : {f32_ty}")),
            "f32 keeps the byte-identical f32 cache"
        );
        assert!(
            f16_graph.contains(&format!("util.global private mutable @kcache : {f16_ty}"))
                && f16_graph.contains(&format!("util.global private mutable @vcache : {f16_ty}")),
            "f16 stores both caches narrowed"
        );
        assert!(
            bf16_graph.contains(&format!("util.global private mutable @kcache : {bf16_ty}"))
                && bf16_graph.contains(&format!("util.global private mutable @vcache : {bf16_ty}")),
            "bf16 stores both caches in bf16"
        );
        // The import entry keeps the f32 prefill signature on every precision,
        // and converts exactly once per request when the global is narrowed.
        for (graph, narrow_ty) in [
            (&f32_graph, None),
            (&f16_graph, Some(&f16_ty)),
            (&bf16_graph, Some(&bf16_ty)),
        ] {
            assert!(
                graph.contains(&format!(
                    "func.func public @kv_import(%k: {f32_ty}, %v: {f32_ty})"
                )),
                "the import entry must keep the f32 prefill signature"
            );
            match narrow_ty {
                Some(ty) => {
                    for (arg, dst, global) in
                        [("k", "%k_narrow", "kcache"), ("v", "%v_narrow", "vcache")]
                    {
                        assert!(
                            graph.contains(&format!(
                                "{dst} = stablehlo.convert %{arg} : ({f32_ty}) -> {ty}"
                            )),
                            "the import must narrow %{arg} f32 -> {ty}"
                        );
                        assert!(
                            graph.contains(&format!("util.global.store {dst}, @{global} : {ty}")),
                            "the import must store {dst} into the narrowed @{global}"
                        );
                    }
                }
                None => {
                    assert!(
                        !graph.contains("stablehlo.convert %k : "),
                        "f32 must import without a conversion"
                    );
                    for (arg, global) in [("%k", "kcache"), ("%v", "vcache")] {
                        assert!(
                            graph.contains(&format!(
                                "util.global.store {arg}, @{global} : {f32_ty}"
                            )),
                            "{arg} must be stored into the f32 @{global}"
                        );
                    }
                }
            }
        }
        // The narrow graph no longer converts the whole cache slab into the
        // score and context contractions; only the new `[1, 1, nkv, d]` row is
        // narrowed, at the update site.
        let slab_f32 = format!(
            "tensor<{}x{}x{}xf32>",
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim()
        );
        let slab_f16 = format!(
            "tensor<{}x{}x{}xf16>",
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim()
        );
        let row_f32 = format!("tensor<1x1x{}x{}xf32>", c.cache_heads(), c.cache_dim());
        let row_f16 = format!("tensor<1x1x{}x{}xf16>", c.cache_heads(), c.cache_dim());
        assert!(
            !f16_graph.contains(&format!("({slab_f32}) -> {slab_f16}")),
            "the whole-slab cache conversion must be gone"
        );
        assert!(
            f16_graph.contains(&format!("({row_f32}) -> {row_f16}")),
            "the narrow graph converts only the new cache row"
        );
    }

    /// Issue #2886: the graph that ships on `hip`/`cuda` is the native
    /// packed-projection form, so the narrowed cache has to hold there too. The
    /// native block replaces the projection dispatches, not the cache, and
    /// `kv_import` keeps its f32 signature.
    #[test]
    fn native_decode_keeps_the_narrowed_cache_and_the_f32_import() {
        let mut c = Config::llama_3_2_1b();
        c.projection_layout = ProjectionLayout::InOut;
        c.packed_args = true;
        c.native_head = true;
        c.quantization = Some(super::config::QuantConfig::affine(4, 64));
        let native = Some(("#mlxcel_qmv_target = alias", "  source-block\n"));
        let shape = format!(
            "{}x{}x{}x{}",
            c.n_layers,
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim()
        );
        let f32_ty = format!("tensor<{shape}xf32>");
        let f16_ty = format!("tensor<{shape}xf16>");

        let f16_graph = emit_decode_with_native(&c, true, Precision::F16, native);
        assert!(
            f16_graph.contains("flow.dispatch @custom_qmv::@qmv4_kernel["),
            "the native projection dispatch is the graph under test"
        );
        assert!(
            f16_graph.contains(&format!("util.global private mutable @kcache : {f16_ty}")),
            "the native decode stores the cache in the contraction precision"
        );
        for (arg, dst, global) in [("k", "%k_narrow", "kcache"), ("v", "%v_narrow", "vcache")] {
            assert!(
                f16_graph.contains(&format!(
                    "{dst} = stablehlo.convert %{arg} : ({f32_ty}) -> {f16_ty}"
                )),
                "the native import must narrow %{arg} once per request"
            );
            assert!(
                f16_graph.contains(&format!("util.global.store {dst}, @{global} : {f16_ty}")),
                "the native import stores the narrowed {global}"
            );
        }

        // The f32 native graph is unchanged: f32 globals, no import conversion.
        let f32_graph = emit_decode_with_native(&c, true, Precision::F32, native);
        assert!(f32_graph.contains(&format!("util.global private mutable @kcache : {f32_ty}")));
        assert!(!f32_graph.contains("stablehlo.convert %k : "));
        assert!(f32_graph.contains(&format!("util.global.store %k, @kcache : {f32_ty}")));
    }

    /// Issue #2886 guards the other graph kinds: the ragged decode takes the
    /// full f32 cache through the ABI, because the batch engine's slot buffers
    /// and the prefill result are f32. The narrowing must not leak into it even
    /// when the contractions are f16, and its per-row update stays f32.
    #[test]
    fn ragged_decode_keeps_the_f32_cache_abi_under_f16() {
        let c = Config::llama_3_2_1b();
        let bsz = 4;
        let graph = emit_decode_ragged_with(&c, bsz, false, Precision::F16).unwrap();
        let cache_ty = format!(
            "tensor<{}x{}x{}x{}x{}xf32>",
            bsz,
            c.n_layers,
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim()
        );
        for symbol in ["kcache", "vcache"] {
            assert!(
                graph.contains(&format!(": {cache_ty} loc(\"{symbol}\")")),
                "ragged {symbol} keeps the f32 ABI under f16"
            );
        }
        let row_f32 = format!("tensor<1x1x1x{}x{}xf32>", c.cache_heads(), c.cache_dim());
        let row_f16 = format!("tensor<1x1x1x{}x{}xf16>", c.cache_heads(), c.cache_dim());
        assert!(
            !graph.contains(&format!("({row_f32}) -> {row_f16}")),
            "the ragged cache write must not narrow the row"
        );
    }

    /// Issue #2886: the MLA single-sequence decode shares the now-narrowed cache
    /// global, so its write site must narrow the new row too. Without this the
    /// `dynamic_update_slice` mixes an f16 operand with an f32 update and the
    /// graph does not compile under an explicit f16/bf16 precision override.
    #[test]
    fn mla_single_decode_narrows_the_cache_row() {
        let json = r#"{"model_type":"youtu_vl","hidden_size":64,"intermediate_size":128,
            "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,
            "vocab_size":128,"rms_norm_eps":1e-6,"rope_theta":500000,
            "kv_lora_rank":16,"q_lora_rank":24,"qk_nope_head_dim":8,
            "qk_rope_head_dim":4,"v_head_dim":8,"rope_interleave":true,
            "tie_word_embeddings":true,"attention_bias":false,"mlp_bias":false}"#;
        let c = Config::from_json_str(json)
            .unwrap()
            .with_context_capacity(16)
            .unwrap();
        let width = c.cache_dim();
        let cache_ty = format!(
            "tensor<{}x{}x{}x{}x",
            c.n_layers,
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim()
        );
        let f32_ty = format!("{cache_ty}f32>");
        let f16_ty = format!("{cache_ty}f16>");
        let g = emit_decode_with(&c, false, Precision::F16);
        let row_f32 = format!("tensor<1x1x1x{width}xf32>");
        let row_f16 = format!("tensor<1x1x1x{width}xf16>");
        assert!(
            g.contains(&format!("({row_f32}) -> {row_f16}")),
            "MLA single decode must narrow the new cache row under f16"
        );
        assert!(
            g.contains(&format!(
                "func.func public @kv_import(%k: {f32_ty}, %v: {f32_ty})"
            )),
            "the MLA import keeps the f32 prefill signature"
        );
        assert!(
            g.contains(&format!(
                "%k_narrow = stablehlo.convert %k : ({f32_ty}) -> {f16_ty}"
            )),
            "the MLA import narrows the f32 prefill cache once per request"
        );
        let g_f32 = emit_decode_with(&c, false, Precision::F32);
        assert!(
            g_f32.contains(&format!(
                "util.global private mutable @kcache : tensor<{}x{}x{}x{}xf32>",
                c.n_layers,
                c.context_capacity,
                c.cache_heads(),
                c.cache_dim()
            )),
            "f32 MLA keeps the f32 cache"
        );
        assert!(
            !g_f32.contains(&format!("({row_f32}) -> {row_f16}")),
            "f32 MLA emits no row conversion"
        );
    }

    /// Issue #3364: the single-sequence engine uploads `kv_b_proj` transposed
    /// (`[kv_lora_rank, n_q * (nope + v)]`, issue #2859). The latent expansion
    /// must split that layout on its own axes; reshaping it as the
    /// checkpoint's `[n_q, nope + v, kv_lora_rank]` scrambled every head and
    /// made the production Youtu-VL CLI repeat one token.
    #[test]
    fn mla_latent_expansion_follows_the_projection_layout() {
        // Distinct rank (12), heads (4) and head width (8 + 6) so each
        // reshape target names exactly one layout.
        let json = r#"{"model_type":"youtu_vl","hidden_size":64,"intermediate_size":128,
            "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,
            "vocab_size":128,"rms_norm_eps":1e-6,"rope_theta":500000,
            "kv_lora_rank":12,"q_lora_rank":24,"qk_nope_head_dim":8,
            "qk_rope_head_dim":4,"v_head_dim":6,"rope_interleave":true,
            "tie_word_embeddings":true,"attention_bias":false,"mlp_bias":false}"#;
        let base = Config::from_json_str(json)
            .unwrap()
            .with_context_capacity(16)
            .unwrap();
        let checkpoint = "(tensor<56x12xf32>) -> tensor<4x14x12xf32>";
        let transposed = "(tensor<12x56xf32>) -> tensor<12x4x14xf32>";
        let mut inout = base.clone();
        inout.projection_layout = ProjectionLayout::InOut;
        for graph in [
            emit_decode_with(&inout, false, Precision::F32),
            emit_prefill_with(&inout, false, Precision::F32),
        ] {
            assert!(
                graph.contains(transposed),
                "InOut must expand kv_b on its transposed axes"
            );
            assert!(
                !graph.contains(checkpoint),
                "InOut must not reshape kv_b as the checkpoint layout"
            );
        }
        let mut outin = base;
        outin.projection_layout = ProjectionLayout::OutIn;
        let graph = emit_decode_ragged(&outin, 2, false).unwrap();
        assert!(
            graph.contains(checkpoint),
            "OutIn keeps the checkpoint split"
        );
        assert!(!graph.contains(transposed));
    }

    fn main_signature<'a>(mlir: &'a str, graph: &str) -> &'a str {
        mlir.split("func.func public @main(")
            .nth(1)
            .unwrap_or_else(|| panic!("{graph} main function"))
            .split("{\n")
            .next()
            .unwrap_or_else(|| panic!("{graph} signature text"))
    }

    /// Issue #3060: the single-sequence decode takes token, position and
    /// cache_len as ABI-level `i32` arguments instead of rank-0 `tensor<i32>`
    /// buffer views, so IREE stops materializing a host-visible staging resource
    /// to bring them to the host. The prologue rebuilds the tensor operands, and
    /// the module exports the capability marker the shim probes. Every other
    /// graph keeps its current signature, and M-RoPE keeps its tensor position.
    #[test]
    fn single_decode_takes_its_scalars_as_abi_i32_arguments() {
        let c = Config::llama_3_2_1b();
        let mlir = emit_decode(&c, true);
        let sig = main_signature(&mlir, "decode");
        for (arg, loc) in [
            ("token", "token"),
            ("pos", "pos"),
            ("cache_len", "cache_len"),
        ] {
            assert!(
                sig.contains(&format!(": i32 loc(\"{loc}\")")),
                "decode must pass {arg} as a bare i32: {sig}"
            );
            assert!(
                !sig.contains(&format!("tensor<i32> loc(\"{loc}\")")),
                "{loc} must not stay a rank-0 tensor argument: {sig}"
            );
        }
        // The body still consumes rank-0 tensors: the prologue rebuilds one per
        // ABI scalar, so the op sequence after it is unchanged.
        let from_elements = mlir.matches("= tensor.from_elements %arg").count();
        assert_eq!(
            from_elements, 3,
            "each ABI scalar must be rebuilt with tensor.from_elements"
        );
        assert!(
            mlir.contains("func.func public @scalar_inputs()"),
            "the shim probes this marker to choose the scalar push path"
        );

        // M-RoPE carries a tensor<3xi32> position, so that decode path keeps the
        // whole buffer-argument ABI and does not export the marker.
        let mrope = emit_decode(&mrope_qwen(MropeLayout::Interleaved), true);
        let mrope_sig = main_signature(&mrope, "mrope decode");
        assert!(mrope_sig.contains("tensor<i32> loc(\"token\")"));
        assert!(mrope_sig.contains("tensor<3xi32> loc(\"pos\")"));
        assert!(mrope_sig.contains("tensor<i32> loc(\"cache_len\")"));
        assert!(!mrope.contains("@scalar_inputs"));

        // Ragged / lockstep batch decode and prefill keep their signatures.
        let ragged = emit_decode_ragged(&c, 4, false).unwrap();
        let ragged_sig = main_signature(&ragged, "ragged decode");
        assert!(ragged_sig.contains("tensor<4xi32> loc(\"token\")"));
        assert!(ragged_sig.contains("tensor<4xi32> loc(\"cache_len\")"));
        assert!(!ragged.contains("@scalar_inputs"));

        let batched = emit_decode_batched(&c, 4, false).unwrap();
        let batched_sig = main_signature(&batched, "batched decode");
        assert!(batched_sig.contains("tensor<4xi32> loc(\"token\")"));
        assert!(!batched.contains("@scalar_inputs"));

        let prefill = emit_prefill(&c, false);
        let prefill_sig = main_signature(&prefill, "prefill");
        assert!(prefill_sig.contains("tensor<") && prefill_sig.contains("loc(\"tokens\")"));
        assert!(prefill_sig.contains("loc(\"positions\")"));
        assert!(!prefill.contains("@scalar_inputs"));
    }

    /// The shared attention core (issue #494) keeps a family's attention / MLP
    /// deltas reaching every graph kind from one authoring site. Gemma2's GeGLU
    /// and its attention / final soft-caps are the only source of `stablehlo.tanh`
    /// in these graphs, so a Gemma2 config emits `tanh` in single decode, ragged
    /// decode, and prefill alike, while a Llama config (SwiGLU + no soft-cap)
    /// emits none in any of them. This locks the "authored once, reaches all three
    /// paths" guarantee for the one in-scope architecture with no committed byte
    /// asset.
    #[test]
    fn gemma2_deltas_reach_every_shared_core_kind() {
        let gemma = gemma2_like(None);
        let llama = Config::llama_3_2_1b();
        for (c, want_tanh) in [(&gemma, true), (&llama, false)] {
            let kinds = [
                ("decode", emit_decode(c, false)),
                ("ragged", emit_decode_ragged(c, 4, false).unwrap()),
                ("prefill", emit_prefill(c, false)),
            ];
            for (name, g) in kinds {
                assert_eq!(
                    g.contains("stablehlo.tanh"),
                    want_tanh,
                    "{name}: gemma2={want_tanh} tanh presence"
                );
            }
        }
    }

    /// Untied embeddings add exactly one weight arg — the `[V, H]`
    /// `params['lm_head']` — to every graph kind, positioned right after
    /// `final_norm` and before the layers (arg 2), and the final projection
    /// consumes it. A `tie_word_embeddings = true` config emits no such arg, so the
    /// arg counts differ by exactly one and a tied graph never names `lm_head` (the
    /// guard that keeps every shipped tied checkpoint byte-identical). Mirrors
    /// `weight_specs` (`weights.rs`), which adds `lm_head.weight` in the same slot.
    #[test]
    fn untied_adds_one_lm_head_arg_after_final_norm() {
        let tied = qwen_like(true);
        let mut untied = tied.clone();
        untied.tie_word_embeddings = false;

        let graphs = [
            (
                emit_decode(&untied, false),
                emit_decode(&tied, false),
                "decode",
            ),
            (
                emit_prefill(&untied, false),
                emit_prefill(&tied, false),
                "prefill",
            ),
            (
                super::model::emit_decode_batched(&untied, 4, false).unwrap(),
                super::model::emit_decode_batched(&tied, 4, false).unwrap(),
                "batched",
            ),
            (
                emit_decode_ragged(&untied, 4, false).unwrap(),
                emit_decode_ragged(&tied, 4, false).unwrap(),
                "ragged",
            ),
        ];
        for (g_untied, g_tied, name) in graphs {
            assert_eq!(
                arg_count(&g_untied) - arg_count(&g_tied),
                1,
                "{name}: untied adds exactly the lm_head arg"
            );
            assert_eq!(
                occurs(&g_untied, "params['lm_head']"),
                1,
                "{name}: lm_head declared exactly once (signature only)"
            );
            assert_eq!(
                occurs(&g_tied, "params['lm_head']"),
                0,
                "{name}: tied graph never names lm_head"
            );
            // arg order: final_norm (arg 1) < lm_head (arg 2) < layer 0's weights.
            let fnorm = g_untied.find("params['final_norm']").unwrap();
            let lm = g_untied.find("params['lm_head']").unwrap();
            let l0 = g_untied.find("params['layers'][0]").unwrap();
            assert!(
                fnorm < lm && lm < l0,
                "{name}: expected final_norm < lm_head < layer0 arg order"
            );
        }
    }

    /// Issue #495: Gemma2 parses its sliding-window size, defaulting to the HF
    /// Gemma2 default (4096) when the field is absent; a non-Gemma2 architecture
    /// gets `None` even when its own config carries a `sliding_window` (Qwen2.5
    /// ships `sliding_window = 32768` but the emitter serves it globally).
    #[test]
    fn from_json_parses_sliding_window() {
        // Explicit window on a gemma2 checkpoint (gemma2-2b ships 4096).
        let explicit = r#"{"model_type":"gemma2","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"intermediate_size":16,"num_hidden_layers":4,
            "rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10,"sliding_window":4096}"#;
        assert_eq!(
            Config::from_json_str(explicit)
                .expect("gemma2 parses")
                .sliding_window,
            Some(4096)
        );

        // Absent field -> HF Gemma2 default of 4096.
        let absent = r#"{"model_type":"gemma2","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"intermediate_size":16,"num_hidden_layers":4,
            "rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10}"#;
        assert_eq!(
            Config::from_json_str(absent)
                .expect("gemma2 parses")
                .sliding_window,
            Some(4096),
            "absent sliding_window defaults to 4096"
        );

        // Qwen2.5 ships a sliding_window (32768) but the emitter serves it with
        // global attention, so it must parse to None (not the config value).
        let qwen = Config::from_json_str(QWEN_CONFIG_JSON).expect("qwen parses");
        assert_eq!(qwen.sliding_window, None, "Qwen2 sliding_window is ignored");

        // Llama has no window.
        assert_eq!(Config::llama_3_2_1b().sliding_window, None);
    }

    /// The local/global schedule (issue #495): Gemma2 alternates starting local,
    /// so even layers are local (sliding) and odd layers global; a config with no
    /// window (Llama / Qwen2, or a Gemma2 control with the window off) has no local
    /// layer, so its graphs are unchanged.
    #[test]
    fn is_sliding_layer_alternates_even_local() {
        let g = gemma2_like(Some(4096));
        assert!(g.is_sliding_layer(0), "layer 0 local");
        assert!(!g.is_sliding_layer(1), "layer 1 global");
        assert!(g.is_sliding_layer(2), "layer 2 local");
        assert!(!g.is_sliding_layer(3), "layer 3 global");

        let none = gemma2_like(None);
        for li in 0..none.n_layers {
            assert!(!none.is_sliding_layer(li), "no window -> no local layer");
        }
        for li in 0..4 {
            assert!(!qwen_like(true).is_sliding_layer(li), "Qwen2 is global");
            assert!(
                !Config::llama_3_2_1b().is_sliding_layer(li),
                "Llama is global"
            );
        }
    }

    /// The sliding-window mask is built once per graph and only when a window is
    /// configured: turning the window on adds exactly one `subtract`, one
    /// `compare`, and one `select` (the one-time local-mask block) to each graph
    /// kind, and nothing when the window is `None`. A with/without diff over an
    /// otherwise-identical Gemma2 config isolates exactly the window surface, so
    /// the reused-across-local-layers design is confirmed and no stray op shifted.
    #[test]
    fn sliding_window_adds_one_local_mask_block_per_graph() {
        let with = gemma2_like(Some(4096));
        let without = gemma2_like(None);
        let graphs = [
            (
                emit_decode(&with, false),
                emit_decode(&without, false),
                "decode",
            ),
            (
                emit_prefill(&with, false),
                emit_prefill(&without, false),
                "prefill",
            ),
            (
                emit_decode_ragged(&with, 4, false).unwrap(),
                emit_decode_ragged(&without, 4, false).unwrap(),
                "ragged",
            ),
        ];
        for (g_with, g_without, name) in graphs {
            assert_eq!(
                occurs(&g_with, "stablehlo.subtract ") - occurs(&g_without, "stablehlo.subtract "),
                1,
                "{name}: one window age subtract"
            );
            assert_eq!(
                occurs(&g_with, "stablehlo.compare ") - occurs(&g_without, "stablehlo.compare "),
                1,
                "{name}: one window compare"
            );
            assert_eq!(
                occurs(&g_with, "stablehlo.select ") - occurs(&g_without, "stablehlo.select "),
                1,
                "{name}: one window select"
            );
        }
    }

    /// The configured window size is emitted into the graph (as the `i32` constant
    /// the key age is compared against), so a different window yields a different
    /// graph. Uses windows that do not collide with the layer-index constants.
    #[test]
    fn sliding_window_size_is_emitted_into_the_graph() {
        let g7 = emit_decode(&gemma2_like(Some(7)), false);
        let g9 = emit_decode(&gemma2_like(Some(9)), false);
        assert!(
            g7.contains("dense<7> : tensor<i32>"),
            "window 7 constant present"
        );
        assert!(!g7.contains("dense<9> : tensor<i32>"));
        assert!(
            g9.contains("dense<9> : tensor<i32>"),
            "window 9 constant present"
        );
        assert!(!g9.contains("dense<7> : tensor<i32>"));
    }

    /// The heart of #495: within one graph the even layers consume the LOCAL
    /// (sliding-window) mask and the odd layers the GLOBAL (causal) mask, proving
    /// the per-layer alternation is actually wired, not merely that a local mask
    /// exists. The score-mask broadcast is `[S] -> [nq, S]` (`dims = [1]`, here
    /// `tensor<256xf32> -> tensor<2x256xf32>` for the 2-query-head config), and it
    /// is the only broadcast with that signature; collecting its operand per layer
    /// in order shows even layers share one mask value, odd layers another, and the
    /// two differ.
    #[test]
    fn local_and_global_layers_use_distinct_masks_alternating() {
        let g = emit_decode(&gemma2_like(Some(4096)), false);
        let needle = ", dims = [1] : (tensor<256xf32>) -> tensor<2x256xf32>";
        let operands: Vec<&str> = g
            .lines()
            .filter(|l| l.contains("stablehlo.broadcast_in_dim") && l.contains(needle))
            .map(|l| {
                // "  %N = stablehlo.broadcast_in_dim %OP, dims = ..."
                let after = l
                    .split("stablehlo.broadcast_in_dim ")
                    .nth(1)
                    .expect("broadcast operand");
                after.split(',').next().expect("operand token").trim()
            })
            .collect();
        assert_eq!(operands.len(), 4, "one mask broadcast per layer");
        assert_eq!(operands[0], operands[2], "even layers share the local mask");
        assert_eq!(operands[1], operands[3], "odd layers share the global mask");
        assert_ne!(
            operands[0], operands[1],
            "local (even) and global (odd) masks are distinct values"
        );
    }

    /// Opt-in graph dump for the out-of-crate execution check (issues #495 / #498).
    /// Ignored by default; when run with `--ignored` and `MLXCEL_DUMP_CONFIG` /
    /// `MLXCEL_DUMP_OUT` set, it parses that `config.json` and writes the prefill
    /// (logits) StableHLO to `MLXCEL_DUMP_OUT`, so a `spike/openxla` harness
    /// (`gemma2_sliding_window_check.py`, `dense_arch_check.py`) can compile it with
    /// IREE and compare last-token logits to an HF fp32 oracle for that
    /// architecture. Arch-generic (any config `from_json_str` accepts), and a plain,
    /// scoped, pure-Rust entry point so the execution check never needs the
    /// heavyweight `iree` cargo feature.
    #[test]
    #[ignore = "opt-in: writes a graph to disk for the spike/openxla execution check"]
    fn dump_prefill_graph_for_execution_check() {
        let cfg_path = std::env::var("MLXCEL_DUMP_CONFIG")
            .expect("set MLXCEL_DUMP_CONFIG to a config.json path");
        let out_path =
            std::env::var("MLXCEL_DUMP_OUT").expect("set MLXCEL_DUMP_OUT to the target .mlir path");
        let text = std::fs::read_to_string(&cfg_path).expect("read MLXCEL_DUMP_CONFIG");
        let cfg = Config::from_json_str(&text).expect("parse config.json");
        std::fs::write(&out_path, emit_prefill(&cfg, false)).expect("write MLXCEL_DUMP_OUT");
    }

    /// Opt-in graph dump for the issue #499 dense-pack execution check. Ignored by
    /// default; with `MLXCEL_DUMP_CONFIG` (a checkpoint `config.json`) and
    /// `MLXCEL_DUMP_DIR` set, it writes the host-sampled prefill + decode logits
    /// graphs (`prefill_logits.mlir` / `decode_logits.mlir`) from the REAL config,
    /// so `spike/openxla/arch_execution_check.py` can compile them with IREE and
    /// drive a token-exact continuation against an HF fp32 oracle. Pure Rust /
    /// scoped, so the check never needs the `iree` cargo feature.
    #[test]
    #[ignore = "opt-in: writes prefill/decode graphs to disk for the spike/openxla execution check"]
    fn dump_dense_pack_graphs_for_execution_check() {
        let cfg_path =
            std::env::var("MLXCEL_DUMP_CONFIG").expect("set MLXCEL_DUMP_CONFIG to a config.json");
        let dir = std::env::var("MLXCEL_DUMP_DIR").expect("set MLXCEL_DUMP_DIR to an output dir");
        let text = std::fs::read_to_string(&cfg_path).expect("read MLXCEL_DUMP_CONFIG");
        let cfg = Config::from_json_str(&text).expect("parse config.json");
        let dir = std::path::Path::new(&dir);
        std::fs::write(dir.join("prefill_logits.mlir"), emit_prefill(&cfg, false))
            .expect("write prefill_logits.mlir");
        std::fs::write(dir.join("decode_logits.mlir"), emit_decode(&cfg, false))
            .expect("write decode_logits.mlir");
    }

    /// Opt-in graph dump for the real IREE token-vs-embeddings parity fixture.
    /// Both modules are emitted from the exact same config and precision so the
    /// fixture can feed one weight set to each and compare logits plus every K/V
    /// element. This stays pure Rust; the Python harness owns IREE compilation and
    /// execution.
    #[test]
    #[ignore = "opt-in: writes token and embeddings prefill graphs for IREE parity"]
    fn dump_prefill_embeddings_parity_graphs() {
        let cfg_path = std::env::var("MLXCEL_DUMP_CONFIG")
            .expect("set MLXCEL_DUMP_CONFIG to a config.json path");
        let dir = std::env::var("MLXCEL_DUMP_DIR").expect("set MLXCEL_DUMP_DIR");
        let text = std::fs::read_to_string(&cfg_path).expect("read MLXCEL_DUMP_CONFIG");
        let cfg = Config::from_json_str(&text).expect("parse config.json");
        let dir = std::path::Path::new(&dir);
        std::fs::write(dir.join("prefill_logits.mlir"), emit_prefill(&cfg, false))
            .expect("write token prefill graph");
        std::fs::write(
            dir.join("prefill_embeddings_logits.mlir"),
            emit_prefill_embeddings(&cfg, false).unwrap(),
        )
        .expect("write embeddings prefill graph");
        if cfg.deepstack.is_some() {
            std::fs::write(
                dir.join("prefill_embeddings_deepstack_logits.mlir"),
                emit_prefill_embeddings_deepstack_with(&cfg, false, super::builder::Precision::F32)
                    .unwrap(),
            )
            .expect("write DeepStack embeddings prefill graph");
            std::fs::write(
                dir.join("prefill_embeddings_deepstack_diagnostics.mlir"),
                emit_prefill_embeddings_deepstack_diagnostics_with(
                    &cfg,
                    super::builder::Precision::F32,
                )
                .unwrap(),
            )
            .expect("write DeepStack post-hook diagnostics graph");
        }
    }

    #[test]
    fn prefill_embeddings_schema_bypasses_lookup_and_embedding_scale() {
        let cfg = gemma2_like(None);
        let lp = cfg.context_capacity;
        let token = emit_prefill(&cfg, false);
        let embeddings = emit_prefill_embeddings(&cfg, false).unwrap();
        let sampled_embeddings = emit_prefill_embeddings(&cfg, true).unwrap();

        assert!(token.starts_with("module @prefill {"));
        assert!(embeddings.starts_with("module @prefill_embeddings {"));
        assert!(embeddings.contains(&format!("tensor<{lp}x8xf32> loc(\"embeddings\")")));
        assert!(embeddings.contains(&format!("tensor<{lp}xi32> loc(\"positions\")")));
        assert!(embeddings.contains("tensor<i32> loc(\"real_len\")"));
        assert!(embeddings.contains(&format!("tensor<{lp}x{lp}xf32> loc(\"attention_bias\")")));
        assert!(!embeddings.contains("loc(\"tokens\")"));
        assert!(
            sampled_embeddings.contains(&format!(
                ") -> (tensor<i32>, tensor<4x{lp}x1x6xf32>, tensor<4x{lp}x1x6xf32>)"
            )),
            "sampled embeddings prefill keeps the scalar argmax plus K/V return contract"
        );

        let ordered = [
            "loc(\"embeddings\")",
            "loc(\"positions\")",
            "loc(\"real_len\")",
            "loc(\"attention_bias\")",
        ];
        let offsets: Vec<_> = ordered
            .iter()
            .map(|needle| embeddings.find(needle).expect("schema arg present"))
            .collect();
        assert!(
            offsets.windows(2).all(|w| w[0] < w[1]),
            "runtime inputs keep their documented deterministic order"
        );

        assert!(
            token.contains("\"stablehlo.gather\"(%arg0,"),
            "token prefill gathers the embedding table"
        );
        assert!(
            !embeddings.contains("\"stablehlo.gather\"(%arg0,"),
            "embeddings prefill must not gather the embedding table"
        );
        let scale_hex = format!("0x{:08X}", cfg.embed_normalizer().to_bits());
        assert!(
            token.contains(&scale_hex),
            "token prefill emits Gemma scaling"
        );
        assert!(
            !embeddings.contains(&scale_hex),
            "post-scale embeddings must not be scaled a second time"
        );
    }

    #[test]
    fn prefill_embeddings_preserves_tied_and_untied_head_weights() {
        let tied = qwen_like(false);
        let tied_mlir = emit_prefill_embeddings(&tied, false).unwrap();
        assert!(tied_mlir.contains("loc(\"params['embed']\")"));
        assert!(!tied_mlir.contains("params['lm_head']"));
        let tied_tail = tied_mlir
            .lines()
            .rfind(|line| line.contains("stablehlo.dot_general"))
            .expect("tied logits dot");
        assert!(tied_tail.contains("%arg0"), "tied logits reuse embed");

        let mut untied = tied;
        untied.tie_word_embeddings = false;
        let untied_mlir = emit_prefill_embeddings(&untied, false).unwrap();
        assert!(untied_mlir.contains("loc(\"params['embed']\")"));
        assert!(untied_mlir.contains("loc(\"params['lm_head']\")"));
        let untied_tail = untied_mlir
            .lines()
            .rfind(|line| line.contains("stablehlo.dot_general"))
            .expect("untied logits dot");
        assert!(untied_tail.contains("%arg2"), "untied logits use lm_head");
    }

    #[test]
    fn deepstack_prefill_is_distinct_sparse_and_leaves_ordinary_graph_byte_exact() {
        let mut cfg = qwen_like(false);
        cfg.n_layers = 4;
        let ordinary = emit_prefill_embeddings(&cfg, false).unwrap();
        let token = emit_prefill(&cfg, false);
        let decode = emit_decode(&cfg, false);
        cfg.deepstack = Some(DeepStackConfig {
            target_layer_indices: vec![0, 2, 3],
            max_visual_positions: 5,
        });

        assert_eq!(
            emit_prefill_embeddings(&cfg, false).unwrap(),
            ordinary,
            "declaring DeepStack must not change the ordinary embeddings entry"
        );
        assert_eq!(
            emit_prefill(&cfg, false),
            token,
            "declaring DeepStack must not change token prefill"
        );
        assert_eq!(
            emit_decode(&cfg, false),
            decode,
            "declaring DeepStack must not change decode"
        );
        let deepstack =
            emit_prefill_embeddings_deepstack_with(&cfg, false, super::builder::Precision::F32)
                .unwrap();
        assert!(deepstack.starts_with("module @prefill_embeddings_deepstack {"));
        assert!(
            !deepstack.contains("tensor<4x2048x8xf32>"),
            "the ABI must not expose a dense [num_layers, Lp, hidden] payload"
        );

        let ordered = [
            "loc(\"embeddings\")",
            "loc(\"positions\")",
            "loc(\"real_len\")",
            "loc(\"attention_bias\")",
            "loc(\"deepstack.visual_positions\")",
            "loc(\"deepstack.layer_features\")",
            "loc(\"deepstack.layer_indices\")",
            "loc(\"deepstack.actual_layer_count\")",
            "loc(\"deepstack.actual_visual_count\")",
        ];
        let offsets = ordered
            .iter()
            .map(|needle| deepstack.find(needle).expect("DeepStack schema arg"))
            .collect::<Vec<_>>();
        assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(deepstack.contains("tensor<5xi32> loc(\"deepstack.visual_positions\")"));
        assert!(deepstack.contains("tensor<3x5x8xf32> loc(\"deepstack.layer_features\")"));
        assert!(deepstack.contains("tensor<3xi32> loc(\"deepstack.layer_indices\")"));
        assert_eq!(
            occurs(&deepstack, "stablehlo.select ") - occurs(&ordinary, "stablehlo.select "),
            3,
            "first, middle, and last target layers each get one sparse residual injection"
        );
        assert_eq!(
            occurs(&deepstack, "stablehlo.reduce(") - occurs(&ordinary, "stablehlo.reduce("),
            3,
            "each target reduces only across the compact visual-position axis"
        );

        let diagnostics = emit_prefill_embeddings_deepstack_diagnostics_with(
            &cfg,
            super::builder::Precision::F32,
        )
        .unwrap();
        assert!(diagnostics.starts_with("module @prefill_embeddings_deepstack_diagnostics {"));
        assert!(
            diagnostics.contains("tensor<3x256x8xf32>"),
            "diagnostics return every first/middle/last post-hook hidden state"
        );
    }

    #[test]
    fn deepstack_c_abi_pins_explicit_position_mode_rank_and_bytes() {
        let source = include_str!("../../csrc/xla_iree.c");
        let (_, implementation) = source
            .split_once("static int xla_llama_prefill_embeddings_deepstack_impl(")
            .expect("DeepStack C implementation");
        let (implementation, _) = implementation
            .split_once("int xla_llama_prefill_embeddings_deepstack(")
            .expect("DeepStack C public wrappers");
        assert!(
            implementation.contains("position_mode != c->position_mode"),
            "the native boundary must reject a caller mode that disagrees with the bundle"
        );
        assert!(
            implementation.contains("\"positions\", positions, 1, position_mode == 1 ? 2 : 1,")
        );
        assert!(
            implementation
                .contains("position_mode == 1 ? positions_mrope_dims : positions_1d_dims")
        );
        assert!(
            source.contains(
                "xla_ctx* c, int32_t adapter_mode, int32_t position_mode,\n    \
                 const xla_tensor_desc* embeddings,"
            ),
            "single DeepStack ABI must carry the explicit position mode"
        );
        assert!(
            source.contains(
                "xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,\n    \
                 const xla_tensor_desc* embeddings,"
            ),
            "ragged DeepStack ABI must carry the explicit position mode"
        );
        assert!(
            source.contains(
                "int xla_llama_prefill_embeddings_deepstack_slot_diagnostics(\n    xla_ctx* c, int32_t slot, int32_t adapter_mode, int32_t position_mode,"
            ),
            "diagnostic DeepStack ABI must preserve the production mode contract"
        );
        assert!(
            source.contains("desc->byte_length != expected_bytes"),
            "the shared descriptor validator must reject rank-correct truncated buffers"
        );
    }

    #[test]
    fn qwen_deepstack_config_parses_and_rejects_unstable_schema() {
        let valid = r#"{"model_type":"qwen3","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,
            "num_hidden_layers":4,"rms_norm_eps":1e-6,"rope_theta":1e6,
            "vocab_size":10,"tie_word_embeddings":true,
            "deepstack_language_layer_indices":[0,2,3],
            "deepstack_max_visual_positions":5}"#;
        let cfg = Config::from_json_str(valid).expect("canonical Qwen DeepStack config");
        assert_eq!(
            cfg.deepstack,
            Some(DeepStackConfig {
                target_layer_indices: vec![0, 2, 3],
                max_visual_positions: 5,
            })
        );
        assert!(
            format!("{cfg:?}").contains("target_layer_indices: [0, 2, 3]"),
            "target language layers participate in the compiled artifact identity"
        );

        let larger_bucket = valid.replace(
            "\"deepstack_max_visual_positions\":5",
            "\"deepstack_max_visual_positions\":300",
        );
        let parsed =
            Config::from_json_str(&larger_bucket).expect("capacity-independent schema parses");
        let selected = parsed
            .clone()
            .with_context_capacity(512)
            .expect("selected 512 capacity admits compact maximum 300");
        assert_eq!(selected.context_capacity, 512);
        assert_eq!(
            selected
                .deepstack
                .as_ref()
                .expect("DeepStack schema")
                .max_visual_positions,
            300
        );
        let error = parsed
            .with_context_capacity(256)
            .expect_err("selected capacity below compact maximum must fail");
        assert!(error.contains("exceeds selected context capacity 256"));

        for invalid in [
            valid.replace("[0,2,3]", "[0,2,2]"),
            valid.replace("[0,2,3]", "[0,2,4]"),
            valid.replace(",\n            \"deepstack_max_visual_positions\":5", ""),
            valid.replace(
                "\"deepstack_language_layer_indices\":[0,2,3],\n            ",
                "",
            ),
            valid.replace(
                "\"deepstack_max_visual_positions\":5",
                "\"deepstack_max_visual_positions\":0",
            ),
        ] {
            assert!(
                Config::from_json_str(&invalid).is_err(),
                "invalid DeepStack schema must fail closed: {invalid}"
            );
        }
    }

    #[test]
    fn qwen3_vl_wrapper_derives_dense_deepstack_text_contract() {
        let wrapper = r#"{
            "model_type":"qwen3_vl",
            "quantization":{"bits":4,"group_size":64},
            "text_config":{
                "model_type":"qwen3_vl_text",
                "hidden_size":12,
                "num_attention_heads":2,
                "num_key_value_heads":1,
                "head_dim":6,
                "intermediate_size":16,
                "num_hidden_layers":4,
                "rms_norm_eps":1e-6,
                "rope_theta":1e6,
                "rope_scaling":{
                    "rope_type":"default",
                    "mrope_interleaved":true,
                    "mrope_section":[1,1,1]
                },
                "vocab_size":10,
                "tie_word_embeddings":true
            },
            "vision_config":{"deepstack_visual_indexes":[5,11,17]}
        }"#;
        let cfg = Config::from_json_str(wrapper).expect("Qwen3-VL wrapper text graph");
        assert_eq!(
            cfg.deepstack,
            Some(DeepStackConfig {
                target_layer_indices: vec![0, 1, 2],
                max_visual_positions: 128,
            })
        );
        assert_eq!(cfg.quantization, Some(QuantConfig::affine(4, 64)));
        assert_eq!(
            cfg.mrope.expect("Qwen3-VL M-RoPE").layout,
            MropeLayout::Interleaved
        );
        assert!(cfg.qk_norm.is_some(), "Qwen3-VL uses Qwen3 q/k RMSNorm");

        let overridden = wrapper.replace(
            "\"tie_word_embeddings\":true",
            "\"tie_word_embeddings\":true,\n\
             \"deepstack_language_layer_indices\":[0,1,2],\n\
             \"deepstack_max_visual_positions\":64",
        );
        let error = Config::from_json_str(&overridden)
            .expect_err("architecture-defined mapping must reject overrides");
        assert!(error.contains("architecture-defined"));
    }

    #[test]
    fn prefill_embeddings_metadata_and_bias_fail_closed() {
        let cfg = qwen_like(false);
        let lp = cfg.context_capacity;
        let valid = PrefillEmbeddingsInputMetadata::canonical(&cfg);
        validate_prefill_embeddings_metadata(&cfg, &valid).expect("canonical metadata");

        let invalid = [
            PrefillEmbeddingsInputMetadata {
                embeddings_shape: [lp - 1, cfg.hidden],
                ..valid
            },
            PrefillEmbeddingsInputMetadata {
                embeddings_shape: [lp, cfg.hidden + 1],
                ..valid
            },
            PrefillEmbeddingsInputMetadata {
                embeddings_dtype: PrefillEmbeddingsDType::F16,
                ..valid
            },
            PrefillEmbeddingsInputMetadata {
                positions_shape: [lp - 1, 0],
                ..valid
            },
            PrefillEmbeddingsInputMetadata {
                attention_bias_shape: [lp, lp - 1],
                ..valid
            },
            PrefillEmbeddingsInputMetadata {
                attention_bias_dtype: PrefillEmbeddingsDType::Bf16,
                ..valid
            },
            PrefillEmbeddingsInputMetadata {
                real_len: 0,
                ..valid
            },
            PrefillEmbeddingsInputMetadata {
                real_len: lp + 1,
                ..valid
            },
        ];
        for metadata in invalid {
            assert!(
                validate_prefill_embeddings_metadata(&cfg, &metadata).is_err(),
                "invalid metadata must fail: {metadata:?}"
            );
        }

        let mut bias = vec![PREFILL_EMBEDDINGS_MASKED_VALUE; lp * lp];
        bias[0] = 0.0;
        validate_prefill_embeddings_attention_bias(&cfg, &bias).expect("canonical finite bias");
        for invalid_value in [f32::NEG_INFINITY, f32::NAN, -1.0] {
            bias[17] = invalid_value;
            assert!(
                validate_prefill_embeddings_attention_bias(&cfg, &bias).is_err(),
                "invalid bias value {invalid_value} must fail"
            );
        }
        assert!(validate_prefill_embeddings_attention_bias(&cfg, &bias[..bias.len() - 1]).is_err());
    }

    /// Plain RoPE base frequencies are the textbook `1 / theta^(2i/head_dim)`
    /// (Qwen2), distinct from the llama3-scaled table.
    #[test]
    fn plain_rope_inv_freq_is_theta_power_series() {
        let c = qwen_like(true); // theta 1e6, head_dim 4 -> half = 2
        let inv = super::rope::inv_freq(&c);
        assert_eq!(inv.len(), 2);
        assert!((inv[0] - 1.0).abs() < 1e-12, "i=0 -> theta^0 = 1");
        let theta = 1_000_000.0f64;
        assert!(
            (inv[1] - 1.0 / theta.powf(2.0 / 4.0)).abs() < 1e-12,
            "i=1 -> theta^(-1/2)"
        );
    }

    // The precision accuracy gate (structural). Guards the "targeted, not blanket"
    // invariant that makes f16 token-exact: only matmuls are demoted; RMSNorm
    // (rsqrt) and softmax (exponential) stay f32. A blanket f32->f16 (which
    // regressed accuracy and was slower) would demote those and fail this.
    #[test]
    fn f16_precision_demotes_only_matmuls_not_norm_or_softmax() {
        use super::builder::Precision;
        let c = Config::llama_3_2_1b();

        let f16 = emit_decode_with(&c, true, Precision::F16);
        assert!(f16.contains("xf16"), "f16 mode emitted no f16");
        for line in f16.lines().filter(|l| l.contains("stablehlo.dot_general")) {
            assert!(line.contains("f16>"), "matmul not demoted to f16: {line}");
            assert!(
                line.trim_end().ends_with("f32>"),
                "matmul output not f32 (accumulate lost): {line}"
            );
        }
        for line in f16
            .lines()
            .filter(|l| l.contains("stablehlo.rsqrt") || l.contains("stablehlo.exponential"))
        {
            assert!(
                !line.contains("f16"),
                "norm/softmax wrongly demoted to f16 (blanket regression): {line}"
            );
        }

        // The f32 default carries no f16 at all (byte-exact path preserved).
        assert!(!emit_decode_with(&c, true, Precision::F32).contains("f16"));
    }

    /// issue #2921: the ROCm tuning spec (`match_gqa_score` in
    /// `assets/rocm/bigk_vecmat_tuning.mlir`) selects the single-sequence score
    /// dispatch by contraction shape: a batched f16 by f16 into f32 dot of
    /// `[nkv, group, d]` against `[seq, nkv, d]` with group 4 and head_dim 64.
    /// That config is what drops the dispatch from about 74 us to about 1.5 us
    /// on gfx1151, so the emitter must keep producing that exact shape. A
    /// non-batched dot, other operand dtypes, or another rank would silently
    /// stop matching and put the attention cost back. The softmax order after
    /// the dot (add mask, reduce max, subtract, exp) is asserted alongside it
    /// because that sequence is what the same dispatch chain feeds.
    #[test]
    fn single_decode_score_contraction_keeps_the_tuning_spec_shape() {
        use super::builder::Precision;
        let c = Config::llama_3_2_1b();
        let (nq, nkv, g, d, seq) = (c.n_q, c.n_kv, c.group(), c.head_dim, c.context_capacity);
        assert_eq!((nq, nkv, g, d, seq), (32, 8, 4, 64, 256));
        let mlir = emit_decode_with(&c, false, Precision::F16);

        let score_dot = format!(
            "batching_dims = [0] x [1], contracting_dims = [2] x [2] : (tensor<{nkv}x{g}x{d}xf16>, tensor<{seq}x{nkv}x{d}xf16>) -> tensor<{nkv}x{g}x{seq}xf32>"
        );
        let score_dots = mlir.lines().filter(|l| l.contains(&score_dot)).count();
        assert_eq!(
            score_dots, 16,
            "one tuned score contraction per layer, got {score_dots}"
        );

        let after_dot = &mlir[mlir.find(&score_dot).expect("score dot")..];
        let scale_at = after_dot
            .find(&format!(
                "dims = [] : (tensor<f32>) -> tensor<{nq}x{seq}xf32>"
            ))
            .expect("attention scale broadcast");
        let mask_at = after_dot
            .find(&format!(
                "dims = [1] : (tensor<{seq}xf32>) -> tensor<{nq}x{seq}xf32>"
            ))
            .expect("mask broadcast");
        let max_at = after_dot
            .find("applies stablehlo.maximum across dimensions = [1]")
            .expect("key-axis max");
        let sub_at = after_dot.find("stablehlo.subtract").expect("max subtract");
        let exp_at = after_dot.find("stablehlo.exponential").expect("exp");
        assert!(
            scale_at < mask_at && mask_at < max_at && max_at < sub_at && sub_at < exp_at,
            "scale, then mask, then max-subtract, then exp"
        );

        // The context contraction reuses the same batched layout in the other
        // direction, which is why its dispatch is already fast; assert it stays
        // that shape so the two dots are not silently re-associated.
        assert!(
            mlir.contains(&format!(
                "batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<{nkv}x{g}x{seq}xf16>, tensor<{seq}x{nkv}x{d}xf16>) -> tensor<{nkv}x{g}x{d}xf32>"
            )),
            "the context dot keeps its tuned shape"
        );
    }

    /// issue #572: under f16 precision exactly the 7 per-layer linear projections
    /// (down/gate/up/wk/wo/wq/wv) are declared f16 weight args (uploaded f16-resident);
    /// embed / lm_head / norms / caches stay f32. Each signature arg renders as
    /// `%argN: <ty> loc("...")`, so an f16 weight arg is the substring `xf16> loc(`;
    /// counting them pins down that ONLY the projections are narrowed.
    #[test]
    fn f16_precision_declares_the_projection_weight_args_f16() {
        use super::builder::Precision;
        let c = Config::llama_3_2_1b();
        let f16 = emit_prefill_with(&c, true, Precision::F16);
        assert_eq!(
            f16.matches("xf16> loc(").count(),
            7 * c.n_layers,
            "expected exactly the 7 per-layer projections as f16 weight args"
        );
        // The f32 default declares no f16 weight args (byte-exact goldens preserved).
        let f32 = emit_prefill_with(&c, true, Precision::F32);
        assert_eq!(f32.matches("xf16> loc(").count(), 0);
    }

    /// issue #2863: with the `InOut` layout the single-sequence graphs take the
    /// LM head as one transposed `[H, V]` operand and contract the hidden axis,
    /// so IREE never materializes the per-step weight transpose and convert. The
    /// `OutIn` graph keeps the checkpoint `[V, H]` head and its `[0] x [1]` form
    /// (and therefore its byte-exact goldens).
    #[test]
    fn inout_graphs_take_the_lm_head_transposed() {
        use super::builder::Precision;
        let mut c = Config::llama_3_2_1b();
        c.projection_layout = ProjectionLayout::InOut;
        let mlir = emit_decode_with(&c, false, Precision::F16);
        assert!(
            mlir.contains("tensor<2048x128256xf16> loc(\"params['embed']\")"),
            "the InOut head is one transposed f16 arg"
        );
        let head = mlir
            .lines()
            .find(|line| line.contains("stablehlo.dot_general") && line.contains("128256"))
            .expect("head dot");
        assert!(
            head.contains("contracting_dims = [0] x [0]"),
            "head dot contracts the hidden axis: {head}"
        );
        assert!(
            head.contains("tensor<2048xf16>, tensor<2048x128256xf16>"),
            "head operands are the hidden vector and the transposed head: {head}"
        );

        let out = emit_decode_with(&Config::llama_3_2_1b(), false, Precision::F16);
        assert!(!out.contains("tensor<2048x128256xf16>"));
        let head = out
            .lines()
            .find(|line| line.contains("stablehlo.dot_general") && line.contains("128256"))
            .expect("head dot");
        assert!(
            head.contains("contracting_dims = [0] x [1]"),
            "the OutIn head keeps the checkpoint layout: {head}"
        );
    }

    // ======================================================================
    // dense arch pack (issue #498)
    // ======================================================================

    /// issue #2889: the native decode graph keeps the projections packed and
    /// dispatches the native GEMV; the f16 path stays the default. issue #2891:
    /// the packed LM head joins the same dispatch, with its grid rounded to the
    /// rows one workgroup reduces.
    #[test]
    fn native_decode_emits_the_packed_projection_dispatch() {
        use super::builder::Precision;
        let mut c = Config::llama_3_2_1b();
        c.projection_layout = ProjectionLayout::InOut;
        c.packed_args = true;
        c.native_head = true;
        c.quantization = Some(super::config::QuantConfig::affine(4, 64));
        let mlir = emit_decode_with_native(
            &c,
            true,
            Precision::F16,
            Some(("#mlxcel_qmv_target = alias", "  source-block\n")),
        );
        assert!(
            mlir.contains("flow.dispatch @custom_qmv::@qmv4_kernel"),
            "the native dispatch is emitted"
        );
        assert!(
            mlir.contains("tensor<8192x256xi32>"),
            "the gate projection stays packed [out, in/8] as a signless i32 operand"
        );
        assert!(
            mlir.contains("tensor<8192x32xf16>"),
            "scales/biases are declared per group"
        );
        assert!(
            mlir.contains("tensor<128256x256xi32>"),
            "the packed LM head is [vocab, hidden/8]"
        );
        assert!(
            mlir.contains("tensor<128256x32xf16>"),
            "the LM head scales/biases are per group"
        );
        assert!(
            mlir.contains(&format!(
                "arith.constant {} : index",
                128256usize.div_ceil(crate::native_qmv::ROWS_PER_BLOCK)
            )),
            "the head dispatch covers one workgroup per rows-per-block"
        );
        assert!(
            mlir.starts_with("#mlxcel_qmv_target = alias") && mlir.contains("  source-block"),
            "the alias precedes the module and the executable source sits inside it"
        );

        // issue #2895: q/k/v and gate/up are each one launch. llama-3.2-1b has
        // q 2048 + k 512 + v 512 and gate 8192 + up 8192, all at K = 2048, so both
        // groups use the warp export with `ceil(total / rows-per-block)` groups.
        assert!(mlir.contains("flow.dispatch @custom_qmv_qkv::@qmv4_qkv_kernel["));
        assert!(mlir.contains("flow.dispatch @custom_qmv_gateup::@qmv4_gateup_kernel["));
        assert!(mlir.contains("arith.constant 384 : index"), "q/k/v grid");
        assert!(mlir.contains("arith.constant 2048 : index"), "gate/up grid");
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv_qkv::@qmv4_qkv_kernel[")
                .count(),
            16,
            "one q/k/v launch per layer"
        );
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv_gateup::@qmv4_gateup_kernel[")
                .count(),
            16,
            "one gate/up launch per layer"
        );
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv::@qmv4_kernel[")
                .count(),
            17,
            "o_proj per layer plus the LM head"
        );
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv::@qmv4_row_kernel[")
                .count(),
            16,
            "down_proj per layer, on the long-row export"
        );

        // Without the native module the same config keeps the packed projection
        // dequant path and uses the loader-dequantized f16 head operand (the
        // prefill form), never the dispatch.
        let fallback = emit_decode_with(&c, true, Precision::F16);
        assert!(!fallback.contains("@custom_qmv"));
        assert!(
            fallback.contains("tensor<128256x256xui32>")
                && fallback.contains("tensor<2048x128256xf16>"),
            "the fallback declares the packed head and reads the f16 operand"
        );
    }

    /// issue #2905: the emitter is device-agnostic, so the CUDA decode graph is
    /// the hip one with only the target alias and the embedded object swapped.
    /// Every dispatch, grid and operand type is shared.
    #[test]
    fn native_decode_graph_is_the_same_on_cuda_apart_from_the_embedded_object() {
        use super::builder::Precision;
        let mut c = Config::llama_3_2_1b();
        c.projection_layout = ProjectionLayout::InOut;
        c.packed_args = true;
        c.native_head = true;
        c.quantization = Some(super::config::QuantConfig::affine(4, 64));
        let object = b"object";
        let (hip_alias, hip_source) = crate::native_qmv::module_parts(object, "gfx1151");
        let (cuda_alias, cuda_source) = crate::native_qmv::cuda_module_parts(object);
        let hip =
            emit_decode_with_native(&c, true, Precision::F16, Some((&hip_alias, &hip_source)));
        let cuda =
            emit_decode_with_native(&c, true, Precision::F16, Some((&cuda_alias, &cuda_source)));
        assert!(cuda.starts_with(
            "#mlxcel_qmv_target = #hal.executable.target<\"cuda\", \"cuda-nvptx-fb\">"
        ));
        assert_eq!(
            cuda,
            hip.replace(&hip_alias, &cuda_alias)
                .replace("qmv4-gfx1151.hsaco", "qmv4_compute80.ptx")
        );
        assert_eq!(cuda.matches("flow.dispatch @custom_qmv").count(), 65);
    }

    /// issue #2922: the ragged batch engine keeps the projections packed and
    /// dispatches the multi-row HIP GEMV. q/k/v and gate/up stay one launch per
    /// layer instead of one per row, and the f16 graph is emitted unchanged when
    /// the native module is absent.
    #[test]
    fn native_ragged_decode_emits_multi_row_dispatches() {
        use super::builder::Precision;
        let mut c = Config::llama_3_2_1b();
        c.projection_layout = ProjectionLayout::OutIn;
        c.packed_args = true;
        c.quantization = Some(super::config::QuantConfig::affine(4, 64));
        let mlir = emit_decode_ragged_with_native(
            &c,
            8,
            true,
            Precision::F16,
            Some((
                "#mlxcel_qmv_target = #hal.executable.target<\"rocm\", \"rocm-hsaco-fb\">\n",
                "  source-block\n",
            )),
        )
        .unwrap();
        assert!(
            mlir.starts_with("#mlxcel_qmv_target = #hal.executable.target")
                && mlir.contains("  source-block")
                && mlir.contains("\nmodule @decode_step {"),
            "the alias precedes the module and the executable source sits inside it"
        );
        // llama-3.2-1b: o_proj and down_proj per layer through the single-output
        // multi-row export (down has K = 8192, so it takes the block-per-row
        // export); q/k/v and gate/up through the fused multi-row exports.
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv_multi::@qmv4_multi_kernel[")
                .count(),
            16,
            "o_proj per layer"
        );
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv_multi::@qmv4_multi_row_kernel[")
                .count(),
            16,
            "down_proj per layer on the long-row export"
        );
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv_qkv_multi::@qmv4_qkv_multi_kernel[")
                .count(),
            16,
            "one q/k/v launch per layer, not one per row"
        );
        assert_eq!(
            mlir.matches("flow.dispatch @custom_qmv_gateup_multi::@qmv4_gateup_multi_kernel[")
                .count(),
            16,
            "one gate/up launch per layer, not one per row"
        );
        assert!(
            !mlir.contains("@custom_qmv::@qmv4_kernel")
                && !mlir.contains("@custom_qmv::@qmv4_row_kernel"),
            "the rank-1 exports are not used by the ragged graph"
        );
        assert!(
            mlir.contains("arith.constant 8 : i32"),
            "the batch size travels as the kernel's B constant"
        );
        assert!(mlir.contains("arith.constant 384 : index"), "q/k/v grid");
        assert!(mlir.contains("arith.constant 2048 : index"), "gate/up grid");
        assert!(
            mlir.contains("tensor<8x8192xf32>"),
            "fused multi-row outputs keep the [B, N] shape"
        );

        // The other bundled graph (B=4) keeps the same launch structure: one
        // dispatch per projection group, so the count does not grow with the
        // batch, and only the B constant and output rows change. A regression
        // that multiplies launches by B or hardcodes the B=8 constant fails here.
        let b4 = emit_decode_ragged_with_native(
            &c,
            4,
            true,
            Precision::F16,
            Some((
                "#mlxcel_qmv_target = #hal.executable.target<\"rocm\", \"rocm-hsaco-fb\">\n",
                "  source-block\n",
            )),
        )
        .unwrap();
        for dispatch in [
            "flow.dispatch @custom_qmv_multi::@qmv4_multi_kernel[",
            "flow.dispatch @custom_qmv_multi::@qmv4_multi_row_kernel[",
            "flow.dispatch @custom_qmv_qkv_multi::@qmv4_qkv_multi_kernel[",
            "flow.dispatch @custom_qmv_gateup_multi::@qmv4_gateup_multi_kernel[",
        ] {
            assert_eq!(
                b4.matches(dispatch).count(),
                mlir.matches(dispatch).count(),
                "the ragged launch count is independent of B: {dispatch}"
            );
        }
        assert!(
            b4.contains("arith.constant 4 : i32"),
            "the B=4 graph carries its batch size as the kernel's B constant"
        );
        assert!(
            b4.contains("tensor<4x8192xf32>"),
            "the B=4 graph writes [4, N] outputs"
        );

        // Without the native module the graph is the same f16 one emitted before
        // this issue: the packed operands are never registered and no dispatch is
        // emitted.
        let mut fallback_cfg = Config::llama_3_2_1b();
        fallback_cfg.projection_layout = ProjectionLayout::OutIn;
        let fallback = emit_decode_ragged_with(&fallback_cfg, 8, true, Precision::F16).unwrap();
        assert!(!fallback.contains("@custom_qmv"));
        assert!(fallback.contains("stablehlo.dot_general"));
        assert!(fallback.contains("tensor<8192x2048xf16>"));
    }

    /// Each dense-pack family parses to its architecture switches. Cohere/Cohere2
    /// are LayerNorm + parallel-block + interleaved-RoPE with a logit multiply
    /// (Cohere2 adds sliding layers + NoPE on the full ones); Phi3 fuses q/k/v and
    /// gate/up; StableLM is LayerNorm-with-bias + partial RoPE + q/k/v bias;
    /// StarCoder2 is LayerNorm-with-bias + all biases + a dense GELU MLP; Granite is
    /// RMSNorm + four scalar multipliers.
    #[test]
    fn from_json_parses_dense_arch_pack() {
        let co = Config::from_json_str(COHERE_CFG).expect("cohere");
        assert!(co.layernorm && !co.norm_bias && co.parallel_block && co.rope_interleaved);
        assert_eq!(co.logit_mul, Some(0.25));
        assert!(co.tie_word_embeddings);

        let c2 = Config::from_json_str(COHERE2_CFG).expect("cohere2");
        assert!(c2.parallel_block && c2.rope_interleaved && c2.rope_on_sliding_only);
        assert_eq!(c2.sliding_pattern, 2);
        assert!(c2.sliding_window.is_some());

        let p3 = Config::from_json_str(PHI3_CFG).expect("phi3");
        assert!(p3.fused_qkv && p3.fused_gate_up && !p3.tie_word_embeddings);
        assert!(!p3.layernorm && p3.rotary_dim.is_none()); // RMSNorm, full RoPE

        let sl = Config::from_json_str(STABLELM_CFG).expect("stablelm");
        assert!(sl.layernorm && sl.norm_bias && sl.qkv_bias && !sl.tie_word_embeddings);
        assert_eq!(sl.rotary_dim, Some(2)); // head_dim 8 * 0.25

        let sc = Config::from_json_str(STARCODER2_CFG).expect("starcoder2");
        assert!(sc.layernorm && sc.norm_bias && sc.dense_mlp);
        assert!(sc.qkv_bias && sc.attn_o_bias && sc.mlp_bias && sc.tie_word_embeddings);

        let gr = Config::from_json_str(GRANITE_CFG).expect("granite");
        assert_eq!(gr.embedding_multiplier, Some(12.0));
        assert_eq!(gr.residual_multiplier, Some(0.22));
        assert_eq!(gr.attention_multiplier, Some(0.125));
        assert_eq!(gr.logit_div, Some(8.0));
        assert_eq!(
            gr.scale(),
            0.125,
            "granite uses attention_multiplier as the scale"
        );
    }

    /// A `model_type = "minicpm"` checkpoint applies `scale_emb` / `scale_depth`
    /// / `dim_model_base`: the residual multiplier is
    /// `scale_depth / sqrt(num_layers)` and the logit divide is
    /// `hidden / dim_model_base`. A "llama-format" MiniCPM conversion
    /// (`model_type = "llama"`) has those scalars folded into its weights and
    /// keeps the fields as leftovers, so it gets none of them (#4190).
    #[test]
    fn minicpm_config_detects_scalars() {
        let m = Config::from_json_str(MINICPM_CFG).expect("minicpm");
        assert_eq!(m.embedding_multiplier, Some(12.0)); // scale_emb
        // scale_depth 1.4 / sqrt(2 layers).
        let want = (1.4f64 / (m.n_layers as f64).sqrt()) as f32;
        assert_eq!(m.residual_multiplier, Some(want));
        assert_eq!(m.logit_div, Some(4.0)); // hidden 32 / dim_model_base 8
        assert!(!m.tie_word_embeddings);
        // The llama-format conversion keeps the fields but folds the scalars.
        let llama_format = MINICPM_CFG.replace(r#""minicpm""#, r#""llama""#);
        let lf = Config::from_json_str(&llama_format).expect("llama-format minicpm");
        assert!(lf.embedding_multiplier.is_none() && lf.residual_multiplier.is_none());
        assert!(lf.logit_div.is_none());
        // A plain Llama (no scale_emb) gets none of these.
        let llama = Config::llama_3_2_1b();
        assert!(llama.embedding_multiplier.is_none() && llama.residual_multiplier.is_none());
        assert!(llama.logit_div.is_none());
    }

    /// MiniCPM3 is an MLA family since #4197: a config without its MLA
    /// dimensions is refused by the missing field rather than mis-emitted
    /// through the standard-attention core.
    #[test]
    fn from_json_rejects_minicpm3_without_mla_dims() {
        let j = r#"{"model_type":"minicpm3","hidden_size":32,"num_attention_heads":4,
            "num_key_value_heads":4,"intermediate_size":64,"num_hidden_layers":2,
            "rms_norm_eps":1e-5,"rope_theta":1e4,"vocab_size":32}"#;
        let e = Config::from_json_str(j).unwrap_err();
        assert!(
            e.contains("minicpm3") && e.contains("kv_lora_rank"),
            "got: {e}"
        );
    }

    #[test]
    fn youtu_vl_selects_dense_mla_and_interleaved_rope() {
        let json = r#"{"model_type":"youtu_vl","hidden_size":64,"intermediate_size":128,
            "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,
            "vocab_size":128,"rms_norm_eps":1e-6,"rope_theta":500000,
            "kv_lora_rank":16,"q_lora_rank":24,"qk_nope_head_dim":8,
            "qk_rope_head_dim":4,"v_head_dim":8,"rope_interleave":true,
            "tie_word_embeddings":true,"attention_bias":false,"mlp_bias":false}"#;
        let config = Config::from_json_str(json)
            .unwrap()
            .with_context_capacity(16)
            .unwrap();
        let mla = config.mla.expect("Youtu-VL must select MLA");
        assert_eq!(config.head_dim, 12);
        assert_eq!(config.rotary_width(), 4);
        assert_eq!(config.cache_heads(), 1);
        assert_eq!(config.cache_dim(), 20);
        assert!(config.rope_interleaved);
        assert_eq!(mla.q_head_dim(), 12);
        let prefill = emit_prefill(&config, false);
        assert!(prefill.contains("['mla_q_a']"));
        assert!(prefill.contains("['mla_kv_b']"));
        assert!(!prefill.contains("['wq']"));

        let biased = json.replace("\"attention_bias\":false", "\"attention_bias\":true");
        let error = Config::from_json_str(&biased)
            .expect_err("Youtu-VL attention biases must fail closed until they are emitted");
        assert!(
            error.contains("attention_bias")
                && error.contains("q_a_proj")
                && error.contains("kv_a_proj_with_mqa")
                && error.contains("o_proj"),
            "unexpected Youtu-VL bias rejection: {error}"
        );
    }

    #[test]
    #[ignore = "requires YOUTU_VL_MODEL_DIR and IREE_CUDA_COMPILE"]
    fn pinned_youtu_vl_mla_prefill_and_decode_compile_with_iree() {
        let model_dir =
            std::env::var("YOUTU_VL_MODEL_DIR").expect("set YOUTU_VL_MODEL_DIR to the checkpoint");
        let compiler =
            std::env::var("IREE_CUDA_COMPILE").expect("set IREE_CUDA_COMPILE to iree-compile");
        let config = Config::from_json(std::path::Path::new(&model_dir))
            .unwrap()
            .with_context_capacity(16)
            .unwrap();
        let directory = std::env::temp_dir().join(format!(
            "mlxcel-youtu-vl-mla-compile-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        for (name, graph) in [
            ("prefill", emit_prefill(&config, false)),
            ("decode", emit_decode(&config, false)),
            ("ragged", emit_decode_ragged(&config, 2, false).unwrap()),
        ] {
            let mlir_path = directory.join(format!("{name}.mlir"));
            let vmfb_path = directory.join(format!("{name}.vmfb"));
            std::fs::write(&mlir_path, graph).unwrap();
            let output = crate::tool_process::tool_command(&compiler)
                .arg(&mlir_path)
                .args([
                    "--iree-hal-target-device=local",
                    "--iree-hal-local-target-device-backends=llvm-cpu",
                ])
                .arg("-o")
                .arg(&vmfb_path)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{name} iree-compile failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let _ = std::fs::remove_dir_all(directory);
    }

    /// The parallel-block archs (Cohere/Cohere2) carry a single `input_layernorm`
    /// per layer and NO `post_attention_layernorm`; the sequential archs carry both.
    /// Holds across every shared-core graph kind.
    #[test]
    fn parallel_block_omits_post_attention_layernorm() {
        let co = Config::from_json_str(COHERE_CFG).expect("cohere");
        let ll = Config::llama_3_2_1b();
        for kind in ["decode", "prefill", "ragged"] {
            let g_co = match kind {
                "decode" => emit_decode(&co, false),
                "prefill" => emit_prefill(&co, false),
                _ => emit_decode_ragged(&co, 4, false).unwrap(),
            };
            assert!(
                g_co.contains("['in_ln']"),
                "{kind}: cohere has input_layernorm"
            );
            assert!(
                !g_co.contains("['post_ln']"),
                "{kind}: cohere has no post-attn norm"
            );
        }
        assert!(
            emit_decode(&ll, false).contains("['post_ln']"),
            "llama is sequential"
        );
    }

    /// The dense (StarCoder2) MLP has no gate projection and uses a `gelu_tanh`
    /// activation (`stablehlo.tanh`), unlike the gated SwiGLU of the Llama family.
    #[test]
    fn dense_mlp_has_no_gate_and_uses_gelu_tanh() {
        let sc = Config::from_json_str(STARCODER2_CFG).expect("starcoder2");
        for kind in ["decode", "prefill", "ragged"] {
            let g = match kind {
                "decode" => emit_decode(&sc, false),
                "prefill" => emit_prefill(&sc, false),
                _ => emit_decode_ragged(&sc, 4, false).unwrap(),
            };
            assert!(!g.contains("['gate']"), "{kind}: dense MLP has no gate");
            assert!(
                g.contains("stablehlo.tanh"),
                "{kind}: dense MLP is gelu_tanh"
            );
        }
        // A Llama SwiGLU MLP has a gate and no tanh.
        assert!(emit_decode(&Config::llama_3_2_1b(), false).contains("['gate']"));
    }

    /// Partial RoPE (StableLM) rotates only `rotary_dim` of each head: the baked
    /// cos/sin table is `[256, rotary_dim]`, narrower than the `head_dim`-wide
    /// Llama table, and a full-rope arch's is `[256, head_dim]`.
    #[test]
    fn partial_rope_shrinks_the_rope_table() {
        let sl = Config::from_json_str(STABLELM_CFG).expect("stablelm");
        assert_eq!(sl.rotary_width(), 2);
        let g = emit_decode(&sl, false);
        assert!(
            g.contains("tensor<256x2xf32>"),
            "partial rope table is [256, 2]"
        );
        assert!(
            !g.contains("tensor<256x8xf32>"),
            "not the full head_dim (8) table"
        );
    }

    /// Cohere2 applies RoPE only on the sliding (local) layers and leaves the
    /// full-attention layers position-free (NoPE): with `sliding_window_pattern = 2`
    /// the odd layers are full, so they skip the rotation.
    #[test]
    fn cohere2_ropes_only_sliding_layers() {
        let c2 = Config::from_json_str(COHERE2_CFG).expect("cohere2");
        // pattern 2: layer 0 sliding (RoPE), layer 1 full (NoPE). The merged RoPE
        // gate `layer_uses_rope` folds Cohere2's rope-on-sliding-only into the
        // SmolLM3 NoPE mask, so it captures the same per-layer decision.
        assert!(c2.is_sliding_layer(0) && c2.layer_uses_rope(0));
        assert!(!c2.is_sliding_layer(1) && !c2.layer_uses_rope(1));
        // Cohere v1 has no such gate: every layer is RoPE'd.
        let co = Config::from_json_str(COHERE_CFG).expect("cohere");
        assert!(co.layer_uses_rope(0) && co.layer_uses_rope(1));
    }

    /// Granite / MiniCPM scalars reach the graph: the embedding multiplier and the
    /// per-residual multiplier are baked constants, and the final logits are divided
    /// (Granite `logits_scaling`) rather than left unscaled (Llama).
    #[test]
    fn granite_scalars_are_emitted() {
        let gr = Config::from_json_str(GRANITE_CFG).expect("granite");
        let g = emit_decode(&gr, false);
        // The same dims with the scalars off isolates exactly the scalar surface.
        let mut plain = gr.clone();
        plain.embedding_multiplier = None;
        plain.residual_multiplier = None;
        plain.logit_div = None;
        plain.attention_multiplier = None;
        let base = emit_decode(&plain, false);
        // logits_scaling adds exactly one logit divide; the embed / residual
        // multipliers add multiplies (embed once, residual twice per layer).
        assert_eq!(
            g.matches("stablehlo.divide").count(),
            base.matches("stablehlo.divide").count() + 1,
            "granite divides the logits once (logits_scaling)"
        );
        assert_eq!(
            g.matches("stablehlo.multiply").count() - base.matches("stablehlo.multiply").count(),
            1 + 2 * gr.n_layers,
            "embed multiplier once + residual multiplier on each sublayer"
        );
        // The scalar constants are baked into the graph.
        assert!(
            g.contains(&super::builder::f32_hex(12.0)),
            "embedding multiplier 12.0"
        );
        assert!(
            g.contains(&super::builder::f32_hex(8.0)),
            "logits_scaling 8.0"
        );
    }

    // ===================================================================
    // issue #497: dense arch pack (Qwen3, Gemma1/3, SmolLM3, OLMo2/3)
    // ===================================================================

    /// A small Plain (Llama-shaped) config to derive the new families from. Tiny
    /// dims keep the emitted text small while exercising every shared-core path;
    /// `head_dim` (4) deliberately differs from `hidden / n_q`, and `n_q*head_dim`
    /// (12) from `hidden` (8), so the flat q-norm and non-square o_proj widths are
    /// genuinely distinct (as in real checkpoints).
    fn dense_base() -> Config {
        Config {
            hidden: 8,
            inter: 16,
            n_layers: 4,
            n_q: 3,
            n_kv: 1,
            head_dim: 4,
            eps: 1e-6,
            rope_theta: 1e4,
            vocab: 12,
            rope: RopeScaling::Plain,
            qkv_bias: false,
            tie_word_embeddings: true,
            quantization: None,
            embed_scale: false,
            norm_one_plus: false,
            mlp_geglu: false,
            norm_style: NormStyle::Plain,
            qk_norm: None,
            rope_local_base: None,
            query_pre_attn_scalar: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            sliding_window: None,
            // sliding_pattern (2), use_rope_layers, weight_scheme, and the #498
            // dense-arch-pack flags all take their Llama defaults.
            ..Config::llama_3_2_1b()
        }
    }

    #[test]
    fn mrope_axis_selection_matches_qwen2_and_qwen3_layouts() {
        let chunked = mrope_axis_selector(&mrope_qwen(MropeLayout::Chunked)).unwrap();
        assert_eq!(chunked, [0, 0, 1, 1, 2, 2]);

        let interleaved = mrope_axis_selector(&mrope_qwen(MropeLayout::Interleaved)).unwrap();
        assert_eq!(interleaved, [0, 1, 2, 0, 1, 2]);
    }

    fn eager_mrope_half_split(
        input: &[f32],
        rows: usize,
        rotary_width: usize,
        positions: &[[i32; 3]],
        axes: &[usize],
        theta: f64,
    ) -> Vec<f32> {
        let half = rotary_width / 2;
        let mut output = vec![0.0; input.len()];
        for row in 0..rows {
            for column in 0..half {
                let inv = 1.0 / theta.powf((2 * column) as f64 / rotary_width as f64);
                let angle = positions[row][axes[column]] as f64 * inv;
                let (sin, cos) = angle.sin_cos();
                let left = input[row * rotary_width + column] as f64;
                let right = input[row * rotary_width + half + column] as f64;
                output[row * rotary_width + column] = (left * cos - right * sin) as f32;
                output[row * rotary_width + half + column] = (right * cos + left * sin) as f32;
            }
        }
        output
    }

    #[test]
    fn mrope_qk_rotation_matches_independent_eager_oracle() {
        let positions = [[3, 5, 7], [11, 13, 17]];
        let q = (0..24)
            .map(|index| index as f32 * 0.03125 - 0.4)
            .collect::<Vec<_>>();
        let k = (0..24)
            .map(|index| 0.7 - index as f32 * 0.021)
            .collect::<Vec<_>>();

        for (layout, oracle_axes) in [
            (MropeLayout::Chunked, [0, 0, 1, 1, 2, 2]),
            (MropeLayout::Interleaved, [0, 1, 2, 0, 1, 2]),
        ] {
            let cfg = mrope_qwen(layout);
            let emitted_axes = mrope_axis_selector(&cfg).unwrap();
            for tensor in [&q, &k] {
                let actual = eager_mrope_half_split(
                    tensor,
                    2,
                    cfg.rotary_width(),
                    &positions,
                    &emitted_axes,
                    cfg.rope_theta,
                );
                let expected = eager_mrope_half_split(
                    tensor,
                    2,
                    cfg.rotary_width(),
                    &positions,
                    &oracle_axes,
                    cfg.rope_theta,
                );
                assert!(
                    actual
                        .iter()
                        .zip(expected.iter())
                        .all(|(left, right)| (left - right).abs() < 1.0e-6),
                    "{layout:?} transformed Q/K must match the independent eager oracle"
                );
            }
        }
    }

    #[test]
    fn mrope_graphs_have_explicit_position_shapes_and_dynamic_trig() {
        let mut cfg = mrope_qwen(MropeLayout::Chunked);
        cfg.deepstack = Some(DeepStackConfig {
            target_layer_indices: vec![0],
            max_visual_positions: 2,
        });
        let prefill = emit_prefill(&cfg, false);
        let embeddings = emit_prefill_embeddings(&cfg, false).unwrap();
        let deepstack =
            emit_prefill_embeddings_deepstack_with(&cfg, false, super::builder::Precision::F32)
                .unwrap();
        let decode = emit_decode(&cfg, false);
        let ragged = emit_decode_ragged(&cfg, 4, false).unwrap();

        for graph in [&prefill, &embeddings, &deepstack] {
            assert!(
                graph.contains("tensor<3x8xi32>"),
                "every prefill entry must carry explicit M-RoPE [3,L] positions"
            );
            assert!(graph.contains("stablehlo.cosine"));
            assert!(graph.contains("stablehlo.sine"));
        }
        assert!(
            decode.contains("tensor<3xi32>"),
            "single decode carries one explicit T/H/W coordinate"
        );
        assert!(
            ragged.contains("tensor<4x3xi32>"),
            "ragged decode carries one T/H/W coordinate per slot"
        );
        for graph in [&decode, &ragged] {
            assert!(graph.contains("stablehlo.cosine"));
            assert!(graph.contains("stablehlo.sine"));
        }

        let metadata = PrefillEmbeddingsInputMetadata::canonical(&cfg);
        assert_eq!(metadata.position_mode, PositionInputMode::Mrope3D);
        assert_eq!(metadata.positions_shape, [3, 8]);
        assert_eq!(metadata.positions_rank, 2);
        validate_prefill_embeddings_metadata(&cfg, &metadata).unwrap();
        assert!(
            validate_prefill_embeddings_metadata(
                &cfg,
                &PrefillEmbeddingsInputMetadata {
                    position_mode: PositionInputMode::OneD,
                    positions_shape: [8, 0],
                    positions_rank: 1,
                    ..metadata
                }
            )
            .is_err()
        );
    }

    fn qwen3_like() -> Config {
        Config {
            qk_norm: Some(QkNorm {
                per_head: true,
                one_plus: false,
                weightless: false,
                rope_layers_only: false,
            }),
            ..dense_base()
        }
    }

    fn gemma1_like() -> Config {
        Config {
            embed_scale: true,
            norm_one_plus: true,
            mlp_geglu: true,
            ..dense_base()
        }
    }

    fn gemma3_like() -> Config {
        Config {
            embed_scale: true,
            norm_one_plus: true,
            mlp_geglu: true,
            norm_style: NormStyle::GemmaFf,
            qk_norm: Some(QkNorm {
                per_head: true,
                one_plus: true,
                weightless: false,
                rope_layers_only: false,
            }),
            rope_local_base: Some(1e3),
            query_pre_attn_scalar: Some(4.0),
            sliding_window: Some(2),
            sliding_pattern: 3,
            ..dense_base()
        }
    }

    fn olmo2_like() -> Config {
        Config {
            norm_style: NormStyle::OlmoPost,
            qk_norm: Some(QkNorm {
                per_head: false,
                one_plus: false,
                weightless: false,
                rope_layers_only: false,
            }),
            tie_word_embeddings: false,
            ..dense_base()
        }
    }

    /// The three shared-core graph kinds (single decode, ragged decode, prefill),
    /// as `(name, emitter)` pairs, so a family delta is checked reaching all of them.
    fn shared_core_kinds(c: &Config) -> [(&'static str, String); 3] {
        [
            ("decode", emit_decode(c, false)),
            ("ragged", emit_decode_ragged(c, 4, false).unwrap()),
            ("prefill", emit_prefill(c, false)),
        ]
    }

    /// Qwen3's per-head q/k RMSNorm reaches every shared-core graph kind: turning it
    /// on adds exactly the two `[head_dim]` norm weights per layer and the two extra
    /// `rsqrt`s (one for q, one for k) that normalize each head before RoPE, and
    /// nothing else. A with/without diff over an otherwise-identical config isolates
    /// exactly the q/k-norm surface.
    #[test]
    fn qwen3_per_head_qk_norm_reaches_every_shared_core_kind() {
        let with = qwen3_like();
        let without = dense_base();
        let nl = with.n_layers;
        for ((_, g_with), (name, g_without)) in shared_core_kinds(&with)
            .iter()
            .zip(shared_core_kinds(&without))
        {
            assert_eq!(
                arg_count(g_with) - arg_count(&g_without),
                2 * nl,
                "{name}: q_norm + k_norm per layer"
            );
            assert_eq!(occurs(g_with, "['q_norm']"), nl, "{name}: one q_norm/layer");
            assert_eq!(occurs(g_with, "['k_norm']"), nl, "{name}: one k_norm/layer");
            assert_eq!(
                occurs(g_with, "stablehlo.rsqrt") - occurs(&g_without, "stablehlo.rsqrt"),
                2 * nl,
                "{name}: one rsqrt each for the q and k head-norm per layer"
            );
            // Per-head: the norm weight is [head_dim] (4), not the flat n_q*head_dim.
            assert!(
                g_with.contains("tensor<4xf32> loc(\"params['layers'][0]['q_norm']\")"),
                "{name}: qwen3 q_norm is per-head [head_dim]"
            );
        }
    }

    /// OLMo2 is the reordered post-norm structure with a FLAT q/k norm and an untied
    /// head: no `input_layernorm`, the q/k norm sized over the whole projection
    /// (`n_q*head_dim` = 12, `n_kv*head_dim` = 4), a `post_feedforward_layernorm` but
    /// no `pre_feedforward_layernorm`, and a separate `lm_head`. Asserted on every
    /// shared-core kind so the post-norm reaches all of them.
    #[test]
    fn olmo2_flat_qk_norm_and_post_norm_structure() {
        let c = olmo2_like();
        let nl = c.n_layers;
        for (name, g) in shared_core_kinds(&c) {
            assert_eq!(
                occurs(&g, "['in_ln']"),
                0,
                "{name}: OLMo2 has no input norm"
            );
            assert_eq!(occurs(&g, "['q_norm']"), nl, "{name}: one q_norm/layer");
            assert_eq!(occurs(&g, "['k_norm']"), nl, "{name}: one k_norm/layer");
            assert_eq!(
                occurs(&g, "['post_ff_ln']"),
                nl,
                "{name}: post-feedforward norm/layer"
            );
            assert_eq!(occurs(&g, "['pre_ff_ln']"), 0, "{name}: no pre-ff norm");
            assert_eq!(occurs(&g, "params['lm_head']"), 1, "{name}: untied head");
            // Flat: q_norm is [n_q*head_dim] (12), NOT [head_dim].
            assert!(
                g.contains("tensor<12xf32> loc(\"params['layers'][0]['q_norm']\")"),
                "{name}: olmo2 q_norm is flat [n_q*head_dim]"
            );
        }
    }

    /// Gemma1 has the Gemma activation/scale surface (GeGLU `tanh`, `(1+w)` norm,
    /// embedding scale) but the Llama TWO-norm layer (an `input_layernorm`, no
    /// pre/post feed-forward norms) and no q/k norm, distinguishing it from Gemma2/3.
    /// The embedding scale is isolated by a with/without diff.
    #[test]
    fn gemma1_is_two_norm_geglu_with_embed_scale() {
        let g1 = gemma1_like();
        let nl = g1.n_layers;
        for (name, g) in shared_core_kinds(&g1) {
            assert!(g.contains("stablehlo.tanh"), "{name}: GeGLU emits tanh");
            assert_eq!(
                occurs(&g, "['in_ln']"),
                nl,
                "{name}: Gemma1 keeps input norm"
            );
            assert_eq!(
                occurs(&g, "['pre_ff_ln']"),
                0,
                "{name}: no pre-ff norm (2-norm)"
            );
            assert_eq!(
                occurs(&g, "['post_ff_ln']"),
                0,
                "{name}: no post-ff norm (2-norm)"
            );
            assert_eq!(
                occurs(&g, "['q_norm']"),
                0,
                "{name}: Gemma1 has no q/k norm"
            );
        }
        // The embedding scale is one const + broadcast + multiply in the head.
        let no_scale = Config {
            embed_scale: false,
            ..gemma1_like()
        };
        let d_with = emit_decode(&g1, false);
        let d_without = emit_decode(&no_scale, false);
        assert_eq!(
            occurs(&d_with, "stablehlo.multiply") - occurs(&d_without, "stablehlo.multiply"),
            1,
            "embed scale adds exactly one head multiply"
        );
    }

    /// SmolLM3's NoPE mask skips RoPE on the marked layers: the rotate-half
    /// `concatenate` (two per rope'd layer, q and k) drops by exactly two per NoPE
    /// layer, and nothing else changes. A with/without diff over the NoPE mask
    /// isolates it on every shared-core kind.
    #[test]
    fn smollm3_nope_skips_rope_on_marked_layers() {
        // Layer 3 is NoPE (the SmolLM3 every-fourth-layer pattern at n_layers = 4).
        let with_nope = Config {
            use_rope_layers: Some(vec![true, true, true, false]),
            ..dense_base()
        };
        assert!(!with_nope.layer_uses_rope(3), "layer 3 is NoPE");
        assert!(with_nope.layer_uses_rope(0), "layer 0 keeps RoPE");
        let all_rope = dense_base();
        for ((_, g_nope), (name, g_all)) in shared_core_kinds(&with_nope)
            .iter()
            .zip(shared_core_kinds(&all_rope))
        {
            assert_eq!(
                occurs(&g_all, "stablehlo.concatenate") - occurs(g_nope, "stablehlo.concatenate"),
                2,
                "{name}: the one NoPE layer drops the q and k rotate-half concatenates"
            );
        }
    }

    /// Gemma3 pairs the Gemma2 four-norm layer and a per-head `(1+w)` q/k norm with a
    /// DUAL RoPE base: the sliding layers rotate on a local-base table distinct from
    /// the global one, so the graph carries two extra `[context_capacity, head_dim]` constant
    /// tables (cos_local, sin_local) versus a single-RoPE twin.
    #[test]
    fn gemma3_dual_rope_and_qk_norm_reach_the_shared_core() {
        let g3 = gemma3_like();
        let nl = g3.n_layers;
        for (name, g) in shared_core_kinds(&g3) {
            assert_eq!(occurs(&g, "['q_norm']"), nl, "{name}: per-head q norm");
            assert_eq!(
                occurs(&g, "['pre_ff_ln']"),
                nl,
                "{name}: Gemma 4-norm (pre)"
            );
            assert_eq!(
                occurs(&g, "['post_ff_ln']"),
                nl,
                "{name}: Gemma 4-norm (post)"
            );
            assert!(g.contains("stablehlo.tanh"), "{name}: GeGLU tanh");
        }
        // Dual RoPE: two extra dense hex-blob constant tables (the local cos/sin).
        let single = Config {
            rope_local_base: None,
            ..gemma3_like()
        };
        for ((_, g_dual), (name, g_single)) in shared_core_kinds(&g3)
            .iter()
            .zip(shared_core_kinds(&single))
        {
            assert_eq!(
                occurs(g_dual, "stablehlo.constant dense<\"0x")
                    - occurs(&g_single, "stablehlo.constant dense<\"0x"),
                2,
                "{name}: dual-RoPE adds the local cos + sin tables"
            );
        }
    }

    /// The local (sliding) layers rotate on the local RoPE table and the global
    /// layers on the global table (Gemma3 dual-RoPE). With `sliding_pattern = 3` and
    /// `n_layers = 4`, layers 0/1/3 are sliding and layer 2 is global, so
    /// `local_rope_layer` selects the local table on exactly the sliding layers.
    #[test]
    fn gemma3_local_rope_selected_on_sliding_layers() {
        let g3 = gemma3_like(); // sliding_pattern = 3
        assert!(g3.local_rope_layer(0), "layer 0 sliding -> local rope");
        assert!(g3.local_rope_layer(1), "layer 1 sliding -> local rope");
        assert!(
            !g3.local_rope_layer(2),
            "layer 2 global (3rd) -> global rope"
        );
        assert!(g3.local_rope_layer(3), "layer 3 sliding -> local rope");
    }

    /// Each new family's real `config.json` shape parses to the expected flags.
    #[test]
    fn from_json_parses_new_dense_families() {
        // Qwen3: per-head q/k norm, no bias, explicit head_dim, plain RoPE.
        let qwen3 = r#"{"model_type":"qwen3","hidden_size":1024,"num_attention_heads":16,
            "num_key_value_heads":8,"head_dim":128,"intermediate_size":3072,
            "num_hidden_layers":28,"rms_norm_eps":1e-6,"rope_theta":1000000,"vocab_size":151936,
            "attention_bias":false,"tie_word_embeddings":true}"#;
        let c = Config::from_json_str(qwen3).expect("qwen3 parses");
        assert_eq!(
            c.qk_norm,
            Some(QkNorm {
                per_head: true,
                one_plus: false,
                weightless: false,
                rope_layers_only: false,
            })
        );
        assert!(!c.qkv_bias, "Qwen3 drops the Qwen2 bias");
        assert_eq!(c.head_dim, 128, "explicit head_dim != hidden/heads");
        assert_eq!(c.norm_style, NormStyle::Plain);

        // Gemma1: Plain norm, embed scale + (1+w) + GeGLU, no q/k norm, no sliding.
        let gemma = r#"{"model_type":"gemma","hidden_size":2048,"num_attention_heads":8,
            "num_key_value_heads":1,"head_dim":256,"intermediate_size":16384,
            "num_hidden_layers":18,"rms_norm_eps":1e-6,"rope_theta":10000.0,"vocab_size":256000,
            "hidden_activation":"gelu_pytorch_tanh"}"#;
        let c = Config::from_json_str(gemma).expect("gemma parses");
        assert_eq!(
            c.norm_style,
            NormStyle::Plain,
            "Gemma1 is Llama-shaped 2-norm"
        );
        assert!(c.embed_scale && c.norm_one_plus && c.mlp_geglu);
        assert!(c.qk_norm.is_none() && c.sliding_window.is_none());

        // Gemma3: GemmaFf 4-norm, per-head (1+w) q/k norm, dual RoPE, 5:1 sliding.
        let gemma3 = r#"{"model_type":"gemma3_text","hidden_size":1152,"num_attention_heads":4,
            "num_key_value_heads":1,"head_dim":256,"intermediate_size":6912,
            "num_hidden_layers":26,"rms_norm_eps":1e-6,"rope_theta":1000000,
            "rope_local_base_freq":10000,"sliding_window":512,"sliding_window_pattern":6,
            "query_pre_attn_scalar":256,"attn_logit_softcapping":null,
            "final_logit_softcapping":null,"vocab_size":262144,
            "hidden_activation":"gelu_pytorch_tanh"}"#;
        let c = Config::from_json_str(gemma3).expect("gemma3 parses");
        assert_eq!(c.norm_style, NormStyle::GemmaFf);
        assert_eq!(
            c.qk_norm,
            Some(QkNorm {
                per_head: true,
                one_plus: true,
                weightless: false,
                rope_layers_only: false,
            })
        );
        assert_eq!(c.rope_local_base, Some(10000.0), "distinct local RoPE base");
        assert_eq!(c.sliding_window, Some(512));
        assert_eq!(c.sliding_pattern, 6, "5 local : 1 global");
        assert!(c.attn_logit_softcap.is_none(), "Gemma3 drops the soft-caps");

        // SmolLM3: NoPE mask (every 4th layer), no q/k norm.
        let smollm3 = r#"{"model_type":"smollm3","hidden_size":2048,"num_attention_heads":16,
            "num_key_value_heads":4,"intermediate_size":11008,"num_hidden_layers":8,
            "rms_norm_eps":1e-6,"rope_theta":5000000.0,"vocab_size":128256,
            "no_rope_layers":[1,1,1,0,1,1,1,0]}"#;
        let c = Config::from_json_str(smollm3).expect("smollm3 parses");
        assert!(c.qk_norm.is_none());
        let rope = c.use_rope_layers.as_ref().expect("NoPE mask present");
        assert_eq!(rope, &[true, true, true, false, true, true, true, false]);
        assert!(!c.layer_uses_rope(3) && c.layer_uses_rope(0));

        // OLMo2: reordered post-norm, flat q/k norm, untied.
        let olmo2 = r#"{"model_type":"olmo2","hidden_size":4096,"num_attention_heads":32,
            "num_key_value_heads":32,"intermediate_size":11008,"num_hidden_layers":32,
            "rms_norm_eps":1e-6,"rope_theta":500000,"vocab_size":100352,
            "tie_word_embeddings":false}"#;
        let c = Config::from_json_str(olmo2).expect("olmo2 parses");
        assert_eq!(c.norm_style, NormStyle::OlmoPost);
        assert_eq!(
            c.qk_norm,
            Some(QkNorm {
                per_head: false,
                one_plus: false,
                weightless: false,
                rope_layers_only: false,
            })
        );
        assert!(!c.tie_word_embeddings);

        // A plain-RoPE OLMo3 (structure only; the full checkpoint's yarn RoPE is a
        // documented follow-up rejected by the rope guard).
        let olmo3 = r#"{"model_type":"olmo3","hidden_size":5120,"num_attention_heads":40,
            "num_key_value_heads":8,"intermediate_size":27648,"num_hidden_layers":64,
            "rms_norm_eps":1e-6,"rope_theta":500000,"vocab_size":100278,
            "sliding_window":4096,"sliding_window_pattern":4,"tie_word_embeddings":false}"#;
        let c = Config::from_json_str(olmo3).expect("plain-rope olmo3 parses");
        assert_eq!(c.norm_style, NormStyle::OlmoPost);
        assert_eq!(
            c.qk_norm,
            Some(QkNorm {
                per_head: false,
                one_plus: false,
                weightless: false,
                rope_layers_only: false,
            })
        );
        assert_eq!(c.sliding_window, Some(4096));
        assert_eq!(c.sliding_pattern, 4, "3 sliding : 1 global");
    }

    /// OLMo3 at full size uses yarn RoPE, which reads as the YaRN scheme
    /// (#4195; this test asserted the refusal before YaRN was implemented).
    #[test]
    fn from_json_accepts_yarn_olmo3() {
        let olmo3_yarn = r#"{"model_type":"olmo3","hidden_size":5120,"num_attention_heads":40,
            "num_key_value_heads":8,"intermediate_size":27648,"num_hidden_layers":64,
            "rms_norm_eps":1e-6,"rope_theta":500000,"vocab_size":100278,"sliding_window":4096,
            "tie_word_embeddings":false,"rope_scaling":{"rope_type":"yarn","factor":8.0,
            "original_max_position_embeddings":8192}}"#;
        assert!(
            matches!(
                Config::from_json_str(olmo3_yarn).unwrap().rope,
                RopeScaling::Yarn { factor, orig_ctx, .. } if factor == 8.0 && orig_ctx == 8192.0
            ),
            "yarn RoPE is accepted"
        );
    }

    // ---- MoE FFN primitive (issue #500) -----------------------------------

    /// A MoE config replaces the dense MLP with the routed experts + shared expert
    /// in EVERY graph kind (single decode, prefill, ragged, batched), so the FFN
    /// choice reaches them all from one authoring site: the router / stacked expert
    /// / shared-expert args appear, and no dense `mlp.{gate,up,down}` arg does.
    #[test]
    fn moe_replaces_dense_mlp_across_every_graph_kind() {
        let c = moe_like(true);
        let graphs = [
            ("decode", emit_decode(&c, false)),
            ("prefill", emit_prefill(&c, false)),
            ("ragged", emit_decode_ragged(&c, 4, false).unwrap()),
            (
                "batched",
                super::model::emit_decode_batched(&c, 4, false).unwrap(),
            ),
        ];
        for (name, g) in graphs {
            assert!(g.contains("['moe_router']"), "{name}: router arg");
            assert!(
                g.contains("['moe_gate']")
                    && g.contains("['moe_up']")
                    && g.contains("['moe_down']"),
                "{name}: stacked expert args"
            );
            assert!(
                g.contains("['moe_shared_gate']") && g.contains("['moe_shared_expert_gate']"),
                "{name}: shared-expert args"
            );
            // A MoE layer takes no dense MLP weights.
            assert!(
                !g.contains("['down']") && !g.contains("['gate']") && !g.contains("['up']"),
                "{name}: no dense MLP args on a MoE layer"
            );
        }
    }

    /// A dense (non-MoE) config emits NO MoE op or arg, in any graph kind: the guard
    /// that keeps every shipped dense checkpoint byte-for-byte unchanged.
    #[test]
    fn dense_config_emits_no_moe_ops() {
        for g in [
            emit_decode(&Config::llama_3_2_1b(), true),
            emit_prefill(&qwen_like(true), false),
            emit_decode_ragged(&qwen_like(true), 4, false).unwrap(),
        ] {
            assert!(!g.contains("moe_"), "a dense config must emit no MoE arg");
        }
    }

    /// `num_experts_per_tok` drives the number of top-k picks: each MoE layer emits
    /// one iterative-argmax `reducer` block per selected expert, so raising `top_k`
    /// by one adds exactly `n_layers` reducer blocks. Uses the logits graph
    /// (sample = false) so no final-token argmax is counted.
    #[test]
    fn top_k_drives_the_number_of_argmax_reducers() {
        let mut k2 = moe_like(false);
        let mut k3 = moe_like(false);
        k2.moe.as_mut().unwrap().top_k = 2;
        k3.moe.as_mut().unwrap().top_k = 3;
        let count = |g: &str| occurs(g, "reducer(");
        let (g2, g3) = (emit_decode(&k2, false), emit_decode(&k3, false));
        assert_eq!(
            count(&g3) - count(&g2),
            k2.n_layers,
            "one extra top-k argmax per MoE layer per added expert"
        );
    }

    /// The shared-expert args (and gate) appear only when the family has a shared
    /// expert; a Mixtral-shaped MoE (no shared expert) emits the routed experts but
    /// no `moe_shared*` arg.
    #[test]
    fn shared_expert_args_only_when_configured() {
        let with = emit_decode(&moe_like(true), false);
        let without = emit_decode(&moe_like(false), false);
        assert!(with.contains("moe_shared_gate") && with.contains("moe_shared_expert_gate"));
        assert!(
            !without.contains("moe_shared"),
            "no shared-expert arg without a shared expert"
        );
        assert!(
            with.contains("moe_router") && without.contains("moe_router"),
            "both route experts"
        );
    }

    /// The MoE expert bank follows the attention weights / biases in the canonical
    /// per-layer order the emitter and `weight_names` (`iree.rs`) share, so the
    /// loaded buffers line up with the emitted args: wv < bv < router < gate < up <
    /// down < shared_gate < shared_up < shared_down < shared_expert_gate.
    #[test]
    fn moe_expert_args_follow_attention_in_canonical_order() {
        let c = moe_like(true);
        let mlir = emit_decode(&c, false);
        let order = [
            "wv",
            "bv",
            "moe_router",
            "moe_gate",
            "moe_up",
            "moe_down",
            "moe_shared_gate",
            "moe_shared_up",
            "moe_shared_down",
            "moe_shared_expert_gate",
        ];
        for li in 0..c.n_layers {
            let at = |k: &str| {
                mlir.find(&format!("params['layers'][{li}]['{k}']"))
                    .unwrap_or_else(|| panic!("layer {li} missing {k}"))
            };
            let positions: Vec<usize> = order.iter().map(|k| at(k)).collect();
            for w in positions.windows(2) {
                assert!(
                    w[0] < w[1],
                    "layer {li}: expected the canonical MoE arg order"
                );
            }
        }
    }

    /// A Qwen3-MoE config composes the shared qk-norm attention (#497) with the shared
    /// MoE FFN (#500) in every graph kind: the per-head q/k norm args and the router /
    /// stacked-expert args both appear, and neither a dense MLP arg nor a shared-expert
    /// arg does (Qwen3-MoE has no shared expert). OLMoE composes the FLAT q/k norm with
    /// the MoE FFN the same way. This is the #501 composition the block-level oracle and
    /// the byte-exact fixtures back.
    #[test]
    fn qwen3_moe_and_olmoe_compose_qk_norm_with_moe_ffn() {
        let qwen3 = r#"{"model_type":"qwen3_moe","hidden_size":8,"num_attention_heads":3,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"moe_intermediate_size":12,
            "num_hidden_layers":2,"num_experts":4,"num_experts_per_tok":2,"norm_topk_prob":true,
            "rms_norm_eps":1e-6,"rope_theta":1e6,"vocab_size":10,"tie_word_embeddings":false}"#;
        let olmoe = r#"{"model_type":"olmoe","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":12,"num_hidden_layers":2,
            "num_experts":4,"num_experts_per_tok":2,"norm_topk_prob":true,"rms_norm_eps":1e-6,
            "rope_theta":5e5,"vocab_size":10,"tie_word_embeddings":false}"#;
        for (name, json) in [("qwen3_moe", qwen3), ("olmoe", olmoe)] {
            let c = Config::from_json_str(json).unwrap_or_else(|e| panic!("{name}: {e}"));
            for (kind, g) in [
                ("decode", emit_decode(&c, false)),
                ("prefill", emit_prefill(&c, false)),
                ("ragged", emit_decode_ragged(&c, 4, false).unwrap()),
            ] {
                assert!(
                    g.contains("['q_norm']") && g.contains("['k_norm']"),
                    "{name} {kind}: q/k norm args"
                );
                assert!(
                    g.contains("['moe_router']") && g.contains("['moe_gate']"),
                    "{name} {kind}: MoE router / expert args"
                );
                assert!(
                    !g.contains("moe_shared"),
                    "{name} {kind}: no shared-expert arg"
                );
                assert!(
                    !g.contains("['down']") && !g.contains("['gate']") && !g.contains("['up']"),
                    "{name} {kind}: no dense MLP arg on a MoE layer"
                );
            }
        }
    }

    /// `from_json` parses the supported MoE architectures to their routing knobs:
    /// Qwen2-MoE (softmax-before-top-k, norm_topk_prob, a gated shared expert, q/k/v
    /// bias) and Mixtral (8 experts top-2, always-renormalized, no shared expert, no
    /// attention bias, `block_sparse_moe` weight prefix).
    #[test]
    fn from_json_parses_moe_architectures() {
        let c = Config::from_json_str(include_str!("../../assets/qwen2-moe-tiny/config.json"))
            .expect("qwen2-moe-tiny parses");
        let m = c.moe.as_ref().expect("qwen2_moe -> MoeConfig");
        assert_eq!(m.n_experts, 4);
        assert_eq!(m.top_k, 2);
        assert!(m.norm_topk_prob);
        assert_eq!(m.intermediate, 12);
        assert_eq!(m.weight_prefix, "mlp");
        let sh = m.shared.expect("qwen2_moe has a shared expert");
        assert_eq!(sh.intermediate, 10);
        assert!(sh.gated, "Qwen2-MoE gates the shared expert");
        assert!(c.qkv_bias, "Qwen2-MoE carries a q/k/v bias");
        assert!(!c.tie_word_embeddings);

        let mix = r#"{"model_type":"mixtral","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"intermediate_size":16,"num_hidden_layers":2,
            "num_local_experts":8,"num_experts_per_tok":2,"rms_norm_eps":1e-6,
            "rope_theta":1e6,"vocab_size":10}"#;
        let cm = Config::from_json_str(mix).expect("mixtral parses");
        let mm = cm.moe.as_ref().expect("mixtral -> MoeConfig");
        assert_eq!(mm.n_experts, 8);
        assert_eq!(mm.top_k, 2);
        assert_eq!(mm.intermediate, 16);
        assert!(
            mm.norm_topk_prob,
            "Mixtral always renormalizes the top-k weights"
        );
        assert!(mm.shared.is_none(), "Mixtral has no shared expert");
        assert_eq!(mm.weight_prefix, "block_sparse_moe");
        assert!(!cm.qkv_bias, "Mixtral has no attention bias");
    }

    /// Qwen3-MoE and OLMoE parse to the shared MoE FFN primitive on top of the shared
    /// attention core (issue #501): Qwen3-MoE reuses Qwen3 attention (per-head q/k
    /// RMSNorm, no bias), OLMoE the flat q/k RMSNorm on the standard pre-norm block,
    /// both with a no-shared, softmax-before-top-k router. The MoE FFN primitive (#500)
    /// plus the qk-norm attention (#497) unblocked them. OLMoE `clip_qkv` (q/k/v
    /// clamping) is a follow-up and is rejected.
    #[test]
    fn from_json_parses_qwen3_moe_and_olmoe() {
        let qwen3 = r#"{"model_type":"qwen3_moe","hidden_size":8,"num_attention_heads":3,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"moe_intermediate_size":12,
            "num_hidden_layers":2,"num_experts":8,"num_experts_per_tok":2,"norm_topk_prob":true,
            "rms_norm_eps":1e-6,"rope_theta":1e6,"vocab_size":10,"tie_word_embeddings":false}"#;
        let c = Config::from_json_str(qwen3).expect("qwen3_moe parses");
        let m = c.moe.as_ref().expect("qwen3_moe -> MoeConfig");
        assert_eq!(m.n_experts, 8);
        assert_eq!(m.top_k, 2);
        assert_eq!(
            m.intermediate, 12,
            "qwen3_moe experts use moe_intermediate_size"
        );
        assert!(m.norm_topk_prob);
        assert!(m.shared.is_none(), "Qwen3-MoE has no shared expert");
        assert_eq!(m.weight_prefix, "mlp");
        assert!(!c.qkv_bias, "Qwen3 drops the q/k/v bias");
        let qk = c.qk_norm.expect("Qwen3-MoE has a q/k norm");
        assert!(
            qk.per_head && !qk.one_plus,
            "Qwen3 q/k norm is per-head, raw weight"
        );

        let olmoe = r#"{"model_type":"olmoe","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":12,"num_hidden_layers":2,
            "num_experts":8,"num_experts_per_tok":4,"norm_topk_prob":true,"rms_norm_eps":1e-6,
            "rope_theta":5e5,"vocab_size":10,"tie_word_embeddings":false}"#;
        let o = Config::from_json_str(olmoe).expect("olmoe parses");
        let mo = o.moe.as_ref().expect("olmoe -> MoeConfig");
        assert_eq!(mo.n_experts, 8);
        assert_eq!(mo.top_k, 4);
        assert_eq!(mo.intermediate, 12, "OLMoE experts use intermediate_size");
        assert!(mo.shared.is_none(), "OLMoE has no shared expert");
        let qk = o.qk_norm.expect("OLMoE has a q/k norm");
        assert!(
            !qk.per_head && !qk.one_plus,
            "OLMoE q/k norm is flat, raw weight"
        );
        assert!(
            matches!(o.norm_style, NormStyle::Plain),
            "OLMoE is standard pre-norm"
        );
        // clip_qkv is a follow-up: an OLMoE config that sets it is rejected.
        let clipped = olmoe.replace(
            "\"tie_word_embeddings\":false",
            "\"tie_word_embeddings\":false,\"clip_qkv\":8.0",
        );
        assert!(
            Config::from_json_str(&clipped)
                .unwrap_err()
                .contains("clip_qkv"),
            "OLMoE clip_qkv is deferred"
        );
    }

    /// MoE families whose routing or attention the shared MoE FFN primitive / attention
    /// core does not reproduce are deferred with a specific message rather than
    /// mis-emitted: DeepSeek-V2/V3 without their MLA dimensions (served since
    /// #4197 when present), PhiMoE (sparsemixer routing), Qwen4-MoE
    /// (hyper-connections). GLM4-MoE, dots1 and ERNIE-4.5-MoE are served since
    /// #4196, gpt-oss since #4198. Each error names its blocker.
    #[test]
    fn from_json_defers_unsupported_moe_families() {
        let base = |mt: &str| {
            format!(
                r#"{{"model_type":"{mt}","hidden_size":8,"num_attention_heads":2,
                "num_key_value_heads":1,"intermediate_size":16,"num_hidden_layers":2,
                "rms_norm_eps":1e-6,"rope_theta":1e6,"vocab_size":10}}"#
            )
        };
        for (mt, needle) in [
            ("deepseek_v2", "kv_lora_rank"),
            ("deepseek_v3", "kv_lora_rank"),
            ("phimoe", "sparsemixer"),
            ("qwen4_moe", "hyper-connections"),
        ] {
            let err = Config::from_json_str(&base(mt)).unwrap_err();
            assert!(
                err.contains(needle),
                "{mt} deferral should name {needle:?}: {err}"
            );
        }
    }

    /// The `norm_topk_prob` flag emits the top-k renormalization (a divide of each
    /// selected weight by their sum). With it off the router adds no such divide, so
    /// a with/without diff over an otherwise-identical config isolates exactly the
    /// renormalization.
    #[test]
    fn norm_topk_prob_toggles_the_renormalization_divide() {
        let mut on = moe_like(false);
        let mut off = moe_like(false);
        on.moe.as_mut().unwrap().norm_topk_prob = true;
        off.moe.as_mut().unwrap().norm_topk_prob = false;
        let (g_on, g_off) = (emit_decode(&on, false), emit_decode(&off, false));
        assert!(
            occurs(&g_on, "stablehlo.divide ") > occurs(&g_off, "stablehlo.divide "),
            "norm_topk_prob adds the renormalization divide"
        );
    }

    /// Opt-in graph dump for the out-of-crate MoE execution check (issue #500).
    /// Ignored by default; when run with `--ignored` and `MLXCEL_DUMP_CONFIG` /
    /// `MLXCEL_DUMP_OUT` set, it parses that MoE `config.json` and writes the
    /// standalone MoE-block probe (`emit_moe_probe`) to `MLXCEL_DUMP_OUT`, so the
    /// `spike/openxla` harness (`moe_oracle.py`) can compile it with IREE and compare
    /// the block output to an HF MoE block's fp32 forward. Pure, scoped, no `iree`
    /// cargo feature. `MLXCEL_MOE_N` sets the row count (default 4). Issue #3585:
    /// `MLXCEL_DUMP_PACKED_EXPERTS=1` emits the packed expert bank of a quantized
    /// config, with `MLXCEL_MOE_DISPATCH=decode` for the selected-expert gather
    /// (default: the chunked prefill dispatch).
    #[test]
    #[ignore = "opt-in: writes the MoE probe graph to disk for the spike/openxla execution check"]
    fn dump_moe_probe_for_execution_check() {
        let cfg_path = std::env::var("MLXCEL_DUMP_CONFIG")
            .expect("set MLXCEL_DUMP_CONFIG to a MoE config.json path");
        let out_path =
            std::env::var("MLXCEL_DUMP_OUT").expect("set MLXCEL_DUMP_OUT to the target .mlir path");
        let n: usize = std::env::var("MLXCEL_MOE_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let text = std::fs::read_to_string(&cfg_path).expect("read MLXCEL_DUMP_CONFIG");
        let mut cfg = Config::from_json_str(&text).expect("parse MoE config.json");
        cfg.declare_packed_experts(
            std::env::var("MLXCEL_DUMP_PACKED_EXPERTS").as_deref() == Ok("1"),
        );
        let dispatch = match std::env::var("MLXCEL_MOE_DISPATCH").as_deref() {
            Ok("decode") => moe::MoeDispatch::Decode,
            _ => moe::MoeDispatch::Prefill { chunk: None },
        };
        let mlir = model::emit_moe_probe_dispatch(&cfg, n, builder::precision_from_env(), dispatch);
        std::fs::write(&out_path, mlir).expect("write MLXCEL_DUMP_OUT");
    }

    /// Opt-in graph dump for the out-of-crate SSM execution check (issue
    /// #3337). Ignored by default; with `--ignored` and `MLXCEL_DUMP_OUT` set it
    /// writes the single-layer Mamba2 mixer probe (`emit_ssm_probe`) for the
    /// `ssm_oracle.py` tiny config, so the graph can be inspected or compiled
    /// with a stock `iree-compile`. `MLXCEL_SSM_MODE` is `prefill` (default) or
    /// `decode`; `MLXCEL_SSM_T` sets the rows (default 16). The executing check
    /// is `examples/xla_ssm_probe.rs`, which emits the same graph in-process.
    #[test]
    #[ignore = "opt-in: writes the SSM probe graph to disk for the spike/openxla execution check"]
    fn dump_ssm_probe_for_execution_check() {
        let out_path =
            std::env::var("MLXCEL_DUMP_OUT").expect("set MLXCEL_DUMP_OUT to the target .mlir path");
        let t: usize = std::env::var("MLXCEL_SSM_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let mode = match std::env::var("MLXCEL_SSM_MODE").as_deref() {
            Ok("decode") => ProbeMode::Decode,
            _ => ProbeMode::Prefill,
        };
        let cfg = SsmConfig::tiny_mamba2();
        std::fs::write(&out_path, emit_ssm_probe(&cfg, 16, t, mode))
            .expect("write MLXCEL_DUMP_OUT");
    }

    /// Opt-in graph dump for the out-of-crate delta-rule execution check (issue
    /// #3352). Ignored by default; with `--ignored` and `MLXCEL_DUMP_OUT` set it
    /// writes the delta-rule probe (`emit_delta_probe`) for the tiny config.
    /// `MLXCEL_DELTA_GATE` is `scalar` (default) or `per_channel`;
    /// `MLXCEL_DELTA_MODE` is `prefill` (default) or `decode`; `MLXCEL_DELTA_T`
    /// sets the rows (default 16). The executing check is
    /// `examples/xla_ssm_probe.rs --kernel delta`.
    #[test]
    #[ignore = "opt-in: writes the delta probe graph to disk for the spike/openxla execution check"]
    fn dump_delta_probe_for_execution_check() {
        let out_path =
            std::env::var("MLXCEL_DUMP_OUT").expect("set MLXCEL_DUMP_OUT to the target .mlir path");
        let t: usize = std::env::var("MLXCEL_DELTA_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let gate = match std::env::var("MLXCEL_DELTA_GATE").as_deref() {
            Ok("per_channel") => DeltaGate::PerChannel,
            _ => DeltaGate::Scalar,
        };
        let mode = match std::env::var("MLXCEL_DELTA_MODE").as_deref() {
            Ok("decode") => ProbeMode::Decode,
            _ => ProbeMode::Prefill,
        };
        let cfg = DeltaConfig::tiny(gate);
        std::fs::write(&out_path, emit_delta_probe(&cfg, t, mode)).expect("write MLXCEL_DUMP_OUT");
    }
}
