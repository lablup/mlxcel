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

//! Unit tests for the model-free pieces of the DiffusionGemma serving loop:
//! the server -> engine options mapping, audio/video rejection, sampler
//! parsing, and finish-reason mapping.

use super::*;
use crate::models::diffusion_gemma::{DiffusionFinishReason, DiffusionSamplerKind};

fn defaults() -> DiffusionServeDefaults {
    DiffusionServeDefaults {
        sampler: DiffusionSamplerKind::ConfidenceThreshold,
        confidence_threshold: 0.75,
        threshold_override: Some(0.75),
        max_denoising_steps: Some(24),
        diffusing_interval: 1,
    }
}

#[test]
fn build_diffusion_options_maps_core_fields_and_serve_defaults() {
    let opts = build_diffusion_options(128, 0.7, &[], &defaults(), &[]);
    assert_eq!(opts.max_new_tokens, 128);
    assert_eq!(opts.temperature, 0.7);
    assert_eq!(opts.sampler, DiffusionSamplerKind::ConfidenceThreshold);
    assert_eq!(opts.confidence_threshold, 0.75);
    assert_eq!(opts.max_denoising_steps, Some(24));
    // Canvas knobs keep their engine defaults (not exposed at serve level).
    assert_eq!(opts.min_canvas_length, 64);
    assert_eq!(opts.max_canvas_length, None);
    assert!(!opts.full_canvas);
    assert_eq!(opts.prefill_chunk_size, 512);
}

#[test]
fn build_diffusion_options_unions_stop_tokens_and_config_eos_dedup() {
    // Request stop tokens come first, then config EOS, with duplicates removed
    // while preserving first-seen order.
    let opts = build_diffusion_options(64, 0.0, &[7, 50], &defaults(), &[1, 50, 106]);
    assert_eq!(opts.extra_eos_token_ids, vec![7, 50, 1, 106]);
}

#[test]
fn build_diffusion_options_defaults_apply_with_empty_eos() {
    let opts = build_diffusion_options(32, 0.0, &[], &DiffusionServeDefaults::default(), &[]);
    assert!(opts.extra_eos_token_ids.is_empty());
    assert_eq!(opts.sampler, DiffusionSamplerKind::EntropyBound);
    assert_eq!(opts.confidence_threshold, 0.9);
    assert_eq!(opts.max_denoising_steps, None);
}

#[test]
fn reject_audio_video_flags_unsupported_modalities() {
    assert_eq!(reject_audio_video(false, false), None);
    assert_eq!(
        reject_audio_video(true, false),
        Some(AUDIO_VIDEO_UNSUPPORTED_MSG)
    );
    assert_eq!(
        reject_audio_video(false, true),
        Some(AUDIO_VIDEO_UNSUPPORTED_MSG)
    );
    assert_eq!(
        reject_audio_video(true, true),
        Some(AUDIO_VIDEO_UNSUPPORTED_MSG)
    );
}

#[test]
fn parse_diffusion_sampler_accepts_known_samplers() {
    assert_eq!(
        parse_diffusion_sampler("entropy-bound"),
        Ok(DiffusionSamplerKind::EntropyBound)
    );
    assert_eq!(
        parse_diffusion_sampler("confidence-threshold"),
        Ok(DiffusionSamplerKind::ConfidenceThreshold)
    );
    assert!(parse_diffusion_sampler("nonsense").is_err());
}

#[test]
fn finish_reason_maps_to_server_strings() {
    assert_eq!(
        diffusion_finish_reason_str(DiffusionFinishReason::Length),
        "length"
    );
    assert_eq!(
        diffusion_finish_reason_str(DiffusionFinishReason::Stop),
        "stop"
    );
    // An aborted (client-cancelled) run has no distinct server reason string;
    // it maps to "stop".
    assert_eq!(
        diffusion_finish_reason_str(DiffusionFinishReason::Aborted),
        "stop"
    );
}

#[test]
fn diffusion_serve_defaults_default_is_entropy_bound() {
    let d = DiffusionServeDefaults::default();
    assert_eq!(d.sampler, DiffusionSamplerKind::EntropyBound);
    assert_eq!(d.confidence_threshold, 0.9);
    assert_eq!(d.max_denoising_steps, None);
    assert_eq!(d.diffusing_interval, 1);
}

#[test]
fn diffusion_usage_counts_the_engine_prompt_slice_after_image_expansion() {
    let expanded_prompt = [1, 2, 32000, 32001, 3, 4];
    assert_eq!(
        prompt_tokens_for_usage(&expanded_prompt),
        expanded_prompt.len()
    );
}

// -------------------------------------------------------------------------
// LLaDA-2 MoE serving (issue #546)
// -------------------------------------------------------------------------

#[test]
fn build_llada2_options_maps_core_fields_and_step_override() {
    let opts = build_llada2_options(128, 0.7, 40, 0.9, &[], Some(24), &[]);
    assert_eq!(opts.max_new_tokens, 128);
    assert_eq!(opts.temperature, 0.7);
    assert_eq!(opts.top_k, 40);
    assert_eq!(opts.top_p, 0.9);
    assert_eq!(
        opts.steps, 24,
        "--max-denoising-steps overrides the step count"
    );
    assert!(opts.extra_eos_token_ids.is_empty());
}

#[test]
fn build_llada2_options_unions_stop_tokens_and_config_eos_dedup() {
    // Request stop ids and generation_config EOS ids union with de-duplication.
    let opts = build_llada2_options(64, 0.0, 0, 1.0, &[7, 50], None, &[1, 50, 106]);
    assert_eq!(opts.extra_eos_token_ids, vec![7, 50, 1, 106]);
    // No override -> the engine default step count.
    assert_eq!(opts.steps, Llada2GenerateOptions::default().steps);
}

#[test]
fn reject_llada2_media_rejects_any_modality() {
    assert_eq!(reject_llada2_media(false, false, false), None);
    assert!(
        reject_llada2_media(true, false, false).is_some(),
        "image rejected"
    );
    assert!(
        reject_llada2_media(false, true, false).is_some(),
        "audio rejected"
    );
    assert!(
        reject_llada2_media(false, false, true).is_some(),
        "video rejected"
    );
}

#[test]
fn llada2_usage_count_is_text_prompt_only_because_media_is_rejected() {
    assert_eq!(
        reject_llada2_media(true, false, false),
        Some(LLADA2_MEDIA_UNSUPPORTED_MSG)
    );
    let text_prompt = [1, 2, 3, 4];
    assert_eq!(prompt_tokens_for_usage(&text_prompt), text_prompt.len());
}

#[test]
fn llada2_finish_reason_maps_to_server_strings() {
    assert_eq!(
        llada2_finish_reason_str(Llada2FinishReason::Length),
        "length"
    );
    assert_eq!(llada2_finish_reason_str(Llada2FinishReason::Stop), "stop");
    // An aborted (client-cancelled) run maps to "stop".
    assert_eq!(
        llada2_finish_reason_str(Llada2FinishReason::Aborted),
        "stop"
    );
}

#[test]
fn diffusion_request_controls_reach_both_completion_endpoints() {
    use crate::server::routes::chat::build_generate_options_with_live;
    use crate::server::types::{ChatCompletionRequest, CompletionRequest};
    use serde_json::json;

    let mut body = json!({
        "model": "diffusiongemma",
        "prompt": "Hello",
        "max_denoising_steps": 15,
        "diffusion_sampler": "entropy-bound",
        "diffusion_threshold": 0.25
    });
    let completion: CompletionRequest = serde_json::from_value(body.clone()).unwrap();
    body["messages"] = json!([{"role":"user","content":"Hello"}]);
    let chat: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
    let config = crate::server::ServerConfig::default();
    for params in [chat.params, completion.params] {
        let options =
            build_generate_options_with_live(&params, &config, &config.live_settings(), false);
        for (server_cap, expected) in [(Some(24), 15), (Some(8), 8), (None, 10)] {
            let mut defaults = defaults();
            defaults.max_denoising_steps = server_cap;
            let engine = diffusion_options_from_server(&options, &defaults, &[], 10);
            assert_eq!(engine.max_denoising_steps, Some(expected));
            assert_eq!(engine.sampler, DiffusionSamplerKind::EntropyBound);
            assert_eq!(engine.confidence_threshold, 0.25);
        }
    }

    for (key, bad) in [
        ("max_denoising_steps", json!(0)),
        ("diffusion_sampler", json!("unknown")),
        ("diffusion_threshold", json!(1.1)),
    ] {
        let mut invalid = body.clone();
        invalid[key] = bad;
        assert!(serde_json::from_value::<ChatCompletionRequest>(invalid.clone()).is_err());
        assert!(serde_json::from_value::<CompletionRequest>(invalid).is_err());
    }
}

// ---------------------------------------------------------------------------
// Nemotron-Labs-Diffusion (#3792)
// ---------------------------------------------------------------------------

/// A config-only Nemotron-Labs-Diffusion checkpoint directory.
pub(crate) fn nld_config_dir(extra: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    let config = format!(
        r#"{{"model_type": "nemotron_labs_diffusion", "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
            "intermediate_size": 16, "vocab_size": 16, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64, "mask_token_id": 3{extra}}}"#
    );
    std::fs::write(dir.path().join("config.json"), config).unwrap();
    dir
}

#[test]
fn nld_queue_admission_follows_the_resolved_generation_mode() {
    use crate::server::model_provider::uses_single_stream_queue_admission as single_stream;

    // No `default_generation_mode`: `ar`, the batched scheduler.
    let ar = nld_config_dir("");
    assert!(!single_stream(ar.path(), None));
    assert!(!single_stream(ar.path(), Some("ar")));
    assert!(single_stream(ar.path(), Some("diffusion")));
    assert!(single_stream(ar.path(), Some("linear_speculative")));

    // The checkpoint default decides without the flag, and the flag wins.
    let diffusion = nld_config_dir(r#", "default_generation_mode": "diffusion""#);
    assert!(single_stream(diffusion.path(), None));
    assert!(!single_stream(diffusion.path(), Some("ar")));
    assert!(single_stream(diffusion.path(), Some("diffusion")));
    let spec = nld_config_dir(r#", "default_generation_mode": "linear_speculative""#);
    assert!(single_stream(spec.path(), None));

    // Other families do not read the argument.
    let other = tempfile::tempdir().unwrap();
    std::fs::write(
        other.path().join("config.json"),
        r#"{"model_type": "llama"}"#,
    )
    .unwrap();
    assert!(!single_stream(other.path(), None));
    assert!(!single_stream(other.path(), Some("diffusion")));
    let llada = tempfile::tempdir().unwrap();
    std::fs::write(
        llada.path().join("config.json"),
        r#"{"model_type": "llada2_moe"}"#,
    )
    .unwrap();
    assert_eq!(
        single_stream(llada.path(), None),
        single_stream(llada.path(), Some("ar"))
    );
}

#[test]
fn nld_options_take_the_request_then_the_serve_flag_then_the_checkpoint() {
    use crate::models::nemotron_labs_diffusion::NldSampler;
    use crate::server::nld_serve::NldServeOptions;
    use crate::server::routes::chat::build_generate_options_with_live;
    use crate::server::types::CompletionRequest;
    use serde_json::json;

    let config = crate::server::ServerConfig::default();
    let options = |body: serde_json::Value| {
        let request: CompletionRequest = serde_json::from_value(body).unwrap();
        build_generate_options_with_live(&request.params, &config, &config.live_settings(), false)
    };
    let plain = options(json!({"model": "nld", "prompt": "Hello", "max_tokens": 40}));
    let with_request = options(json!({
        "model": "nld", "prompt": "Hello", "max_tokens": 40, "temperature": 0.7,
        "top_k": 20, "top_p": 0.9,
        "max_denoising_steps": 15, "diffusion_threshold": 0.25,
        // DiffusionGemma's sampler names and canvas previews do not apply.
        "diffusion_sampler": "entropy-bound", "diffusing": true
    }));
    let settings = NldServeSettings::default();
    let unset = DiffusionServeDefaults::default();
    let flags = DiffusionServeDefaults::from_flags(
        DiffusionSamplerKind::EntropyBound,
        Some(0.8),
        Some(24),
        1,
    );

    // Nothing set: the engine falls back to the checkpoint, then 0.9.
    let engine = nld::nld_options_from_server(&plain, &unset, &settings, &[11]);
    assert_eq!(engine.steps, None);
    assert_eq!(engine.threshold, None);
    assert_eq!(engine.max_new_tokens, 40);
    assert_eq!(engine.extra_eos_token_ids, vec![11]);
    assert_eq!(engine.sampler, None);
    assert_eq!(engine.num_to_transfer, 1);
    assert_eq!(engine.ar_weight, 0.0);
    // The serve flags, when given.
    let engine = nld::nld_options_from_server(&plain, &flags, &settings, &[]);
    assert_eq!(engine.steps, Some(24));
    assert_eq!(engine.threshold, Some(0.8));
    // The request wins over both, uncapped.
    for defaults in [&unset, &flags] {
        let engine = nld::nld_options_from_server(&with_request, defaults, &settings, &[11, 7]);
        assert_eq!(engine.steps, Some(15));
        assert_eq!(engine.threshold, Some(0.25));
        assert_eq!(engine.temperature, 0.7);
        assert_eq!(engine.top_k, 20);
        assert_eq!(engine.top_p, 0.9);
        assert_eq!(engine.extra_eos_token_ids, vec![11, 7]);
        assert_eq!(engine.sampler, None);
    }

    // The serve-level sampler flags apply to every request.
    let settings = NldServeSettings::from_options(&NldServeOptions {
        sampler: Some("optimized".to_string()),
        min_threshold: Some(0.3),
        scaling_factor: Some(1.5),
        num_to_transfer: Some(4),
        max_transfer_per_step: Some(8),
        ar_weight: Some(0.5),
    })
    .unwrap();
    let engine = nld::nld_options_from_server(&with_request, &flags, &settings, &[]);
    assert_eq!(engine.sampler, Some(NldSampler::ConfidenceThresholdBound));
    assert_eq!(engine.min_threshold, Some(0.3));
    assert_eq!(engine.sampling_scaling_factor, Some(1.5));
    assert_eq!(engine.num_to_transfer, 4);
    assert_eq!(engine.max_transfer_per_step, Some(8));
    assert_eq!(engine.ar_weight, 0.5);
    assert!(
        NldServeSettings::from_options(&NldServeOptions {
            sampler: Some("entropy-bound".to_string()),
            ..NldServeOptions::default()
        })
        .is_err()
    );
}

#[test]
fn diffusion_gemma_keeps_0_9_when_the_threshold_flag_is_unset() {
    let unset =
        DiffusionServeDefaults::from_flags(DiffusionSamplerKind::EntropyBound, None, None, 1);
    assert_eq!(unset.confidence_threshold, 0.9);
    assert_eq!(unset.threshold_override, None);
    assert_eq!(unset, DiffusionServeDefaults::default());
    let set =
        DiffusionServeDefaults::from_flags(DiffusionSamplerKind::EntropyBound, Some(0.7), None, 1);
    assert_eq!(set.confidence_threshold, 0.7);
    assert_eq!(set.threshold_override, Some(0.7));
    // The live settings report 0.9 until something sets the knob.
    let live = crate::server::ServerConfig::default().live_settings();
    assert_eq!(live.diffusion_threshold, None);
    let runtime = crate::server::model_provider::RequestRuntimeDefaults::from_live(&live);
    assert_eq!(runtime.diffusion.confidence_threshold, 0.9);
    assert_eq!(runtime.diffusion.threshold_override, None);
}

#[test]
fn nld_media_and_finish_reasons() {
    use crate::models::nemotron_labs_diffusion::NldFinishReason;
    assert_eq!(nld::reject_nld_media(false, false, false), None);
    for (image, audio, video) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        assert_eq!(
            nld::reject_nld_media(image, audio, video),
            Some(nld::NLD_MEDIA_UNSUPPORTED_MSG)
        );
    }
    assert_eq!(
        nld::nld_finish_reason_str(NldFinishReason::Length),
        "length"
    );
    assert_eq!(nld::nld_finish_reason_str(NldFinishReason::Stop), "stop");
    assert_eq!(nld::nld_finish_reason_str(NldFinishReason::Aborted), "stop");
}

/// Only a run its cancellation flag cut short did not run to its end (#4307).
#[test]
fn a_run_reports_whether_its_cancel_cut_it_short() {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    for leaves_at in [None, Some(1)] {
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        serve_streaming_request(&tokenizer, &[], 8, &tx, &cancelled, false, |on_token| {
            for (index, byte) in b"abc".iter().enumerate() {
                if leaves_at == Some(index) {
                    cancelled.store(true, Ordering::Relaxed);
                }
                if !on_token(i32::from(*byte)) {
                    break;
                }
            }
            Ok("stop")
        });
        let result = rx
            .try_iter()
            .find_map(|event| match event {
                GenerateEvent::Done(result) => Some(result),
                _ => None,
            })
            .expect("the run is answered");
        assert_eq!(result.ran_to_end, leaves_at.is_none());
        assert_eq!(result.text, if leaves_at.is_none() { "abc" } else { "ab" });
    }
}
