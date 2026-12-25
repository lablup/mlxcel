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

#[cfg(feature = "xla-backend")]
use super::decode_xla_cli_images;
use super::generation_preamble_echo;
#[cfg(feature = "xla-backend")]
use super::xla_sizing_budget;
use super::{
    BannerLayers, CliPromptMedia, CliSamplingFlagState, CliVideoFrameGroup, CliVideoFrames,
    OfflineDraftRoute, apply_user_chat_template, apply_vlm_chat_template,
    build_cli_sampling_config_with_flags, cli_pipeline_requested, cli_video_content_part_count,
    collect_tokens_until_eos, ensure_mtp_prompt_not_empty, estimate_delta_label_and_bytes,
    generated_suffix, generation_stats_from_duration, kv_cache_mode_banner_suffix,
    load_offline_full_model_drafter, memory_preflight_ctx_len, render_reply_for_display,
    repl_drafter, resolve_cli_pipeline_assignments, resolve_cli_prompt,
    resolve_offline_draft_route, should_route_offline_mtp, strip_trailing_eos,
    validate_cli_reasoning_effort, validate_full_model_block_size,
    validate_muse_glimmer_cli_unsupported_options, validate_pipeline_parallel_args,
    validate_prompt_lookup_args, validate_tensor_parallel_args, validate_xla_cli_image_cardinality,
    validate_xla_output_audio,
};
use mlxcel::server::chat_template::{ChatMessage, ChatTemplateProcessor, flatten_template_text};
use mlxcel::server::chat_template_kwargs::ChatTemplateKwargs;
use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::drafter::{DrafterKind, resolve_drafter_kind};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

#[test]
fn xla_rejects_output_audio_before_generation() {
    assert!(validate_xla_output_audio(None).is_ok());
    let error = validate_xla_output_audio(Some(std::path::Path::new("out.wav"))).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("not supported by the OpenXLA backend")
    );
}

#[test]
fn xla_cli_rejects_partial_multi_image_decode() {
    let payloads = vec![
        include_bytes!("../../tests/fixtures/test_image.png").to_vec(),
        b"not-an-image".to_vec(),
    ];
    let images =
        mlxcel::decode_image_payloads_with_limits(&payloads, mlxcel::ImageInputLimits::default())
            .unwrap();
    assert_eq!(images.len(), 1, "the shared decoder remains tolerant");

    let error = validate_xla_cli_image_cardinality(payloads.len(), images.len())
        .unwrap_err()
        .to_string();
    assert!(error.contains("2 image path(s) provided"));
    assert!(error.contains("1 decoded"));
    assert!(error.contains("refusing partial image execution"));
    assert!(validate_xla_cli_image_cardinality(1, images.len()).is_ok());
}

#[cfg(feature = "xla-backend")]
#[test]
fn xla_cli_accepts_empty_image_list_for_audio_only_requests() {
    assert!(decode_xla_cli_images(&[]).unwrap().is_empty());
}

#[cfg(feature = "xla-backend")]
#[test]
fn xla_sizing_budget_bounds_only_the_unlimited_default() {
    // The default -n resolves to the whole window, so it sizes on the bounded
    // default instead; an explicit budget is kept verbatim.
    assert_eq!(
        xla_sizing_budget(131_066, true),
        mlxcel_xla::DEFAULT_XLA_GENERATION_BUDGET
    );
    assert_eq!(xla_sizing_budget(2_000, false), 2_000);
    assert_eq!(xla_sizing_budget(100, true), 100);
}

#[cfg(feature = "xla-backend")]
#[test]
fn xla_request_positions_adds_the_expanded_prompt_and_budget() {
    // The prompt is the expanded one (issue #3361): a 6-token text prompt whose
    // image expanded to 576 tokens needs 581 + budget, with no floor on top.
    assert_eq!(mlxcel::xla_request_positions(6, 512), 518);
    assert_eq!(mlxcel::xla_request_positions(6 - 1 + 576, 512), 1_093);
    assert_eq!(mlxcel::xla_request_positions(0, 0), 0);
    assert_eq!(mlxcel::xla_request_positions(usize::MAX, 1), usize::MAX);
}

// issue #166 / #1165: the offline MTP loop is constructed whenever the
// RESOLVED kind is MTP — an explicit `--draft-kind mtp`, or an auto-detected
// MTP `model_type` (`gemma4_assistant`, `gemma4_unified_assistant`,
// `qwen3_5_mtp`). These pins guard the routing decision without loading a
// model.
#[test]
fn should_route_offline_mtp_only_for_the_mtp_kind() {
    assert!(should_route_offline_mtp(DrafterKind::Mtp));
    assert!(!should_route_offline_mtp(DrafterKind::Dflash));
    assert!(!should_route_offline_mtp(DrafterKind::InternalMtp));
}

// =============================================================================
// Offline `--draft-model` routing (#1168, #2754)
// =============================================================================

/// Write a drafter fixture directory carrying `config`, and return it.
///
/// Backed by `tempfile::tempdir()` rather than a predictable path under
/// `env::temp_dir()`: the latter is a symlink/pre-existing-directory hazard
/// (CWE-377/379) on a shared `TMPDIR`, and only cleans up on the success path,
/// leaking the fixture on an assertion failure. `TempDir` removes the
/// directory on drop regardless of how the test exits, matching the pattern
/// the `mlxcel-core` `drafter::dflash::config` tests added in this same PR
/// already use.
fn drafter_fixture_dir(config: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    fs::write(dir.path().join("config.json"), config).unwrap();
    dir
}

/// The published DFlash drafter shape: `model_type` is an ordinary `qwen3`, and
/// the only honest markers are the architecture and the `dflash_config` block.
const DFLASH_DRAFTER_CONFIG: &str = r#"{
    "architectures": ["DFlashDraftModel"],
    "auto_map": {"AutoModel": "dflash.DFlashDraftModel"},
    "block_size": 16,
    "dflash_config": {"mask_token_id": 248070, "target_layer_ids": [1, 16, 31, 46, 61]},
    "model_type": "qwen3",
    "num_hidden_layers": 5
}"#;

const FULL_MODEL_CONFIG: &str = r#"{
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "num_hidden_layers": 28
}"#;

fn assert_names_every_alternative(error: &str) {
    for alternative in [
        "--draft-kind mtp",
        "--draft-kind dflash",
        "--draft-kind full-model",
        "--prompt-lookup",
    ] {
        assert!(
            error.contains(alternative),
            "must name {alternative}: {error}"
        );
    }
    for removed in ["classic", "SpeculativeGenerator", "omit --draft-kind"] {
        assert!(
            !error.to_lowercase().contains(&removed.to_lowercase()),
            "{removed}: {error}"
        );
    }
}

/// #2757: an ordinary full model routes to the engine's token-only loop,
/// auto-detected (the resolver's DFlash default plus the structural rule) or
/// under an explicit `--draft-kind full-model`, on any target.
#[test]
fn offline_route_takes_an_ordinary_full_model_drafter() {
    let dir = drafter_fixture_dir(FULL_MODEL_CONFIG);
    let resolved = resolve_drafter_kind(dir.path(), None).unwrap();
    assert_eq!(resolved, DrafterKind::Dflash);
    for target_has_arm in [true, false] {
        assert_eq!(
            resolve_offline_draft_route(dir.path(), None, resolved, target_has_arm).unwrap(),
            OfflineDraftRoute::FullModel
        );
        assert_eq!(
            resolve_offline_draft_route(
                dir.path(),
                Some(DrafterKind::FullModel),
                DrafterKind::FullModel,
                target_has_arm
            )
            .unwrap(),
            OfflineDraftRoute::FullModel
        );
    }
}

/// An explicit `--draft-kind dflash` on an ordinary model directory is not
/// rerouted behind the operator's back: it is refused, naming the kinds.
#[test]
fn offline_route_refuses_an_explicit_dflash_kind_on_an_ordinary_model() {
    let dir = drafter_fixture_dir(FULL_MODEL_CONFIG);
    let error = resolve_offline_draft_route(
        dir.path(),
        Some(DrafterKind::Dflash),
        DrafterKind::Dflash,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("not a DFlash drafter"), "{error}");
    assert_names_every_alternative(&error);
}

/// `--draft-kind full-model` on a DFlash drafter directory is refused before
/// any load: the structural check keeps a DFlash directory from loading as
/// a full model.
#[test]
fn offline_route_refuses_full_model_kind_on_a_dflash_directory() {
    let dir = drafter_fixture_dir(DFLASH_DRAFTER_CONFIG);
    for target_has_arm in [true, false] {
        let error = resolve_offline_draft_route(
            dir.path(),
            Some(DrafterKind::FullModel),
            DrafterKind::FullModel,
            target_has_arm,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("DFlash-family drafter"), "{error}");
        assert_names_every_alternative(&error);
    }
}

#[test]
fn offline_route_takes_an_auto_detected_dflash_drafter_on_a_target_with_an_arm() {
    let dir = drafter_fixture_dir(DFLASH_DRAFTER_CONFIG);
    let resolved = resolve_drafter_kind(dir.path(), None).unwrap();
    let route = resolve_offline_draft_route(dir.path(), None, resolved, true).unwrap();
    assert_eq!(route, OfflineDraftRoute::Dflash);
}

#[test]
fn offline_route_refuses_a_dflash_drafter_on_a_target_without_an_arm() {
    let dir = drafter_fixture_dir(DFLASH_DRAFTER_CONFIG);
    let error = resolve_offline_draft_route(dir.path(), None, DrafterKind::Dflash, false)
        .unwrap_err()
        .to_string();
    assert_names_every_alternative(&error);
    assert!(error.contains("DFlash-family drafter"), "{error}");
    assert!(error.contains("mlxcel-server"), "{error}");
    assert!(!error.contains("Weight not found"), "{error}");
}

#[test]
fn offline_route_recognizes_a_dflash_drafter_on_either_marker_alone() {
    for config in [
        r#"{"architectures": ["DFlashDraftModel"], "model_type": "qwen3"}"#,
        r#"{"dflash_config": {"mask_token_id": 1}, "model_type": "qwen3"}"#,
    ] {
        let dir = drafter_fixture_dir(config);
        let route = resolve_offline_draft_route(dir.path(), None, DrafterKind::Dflash, true);
        assert_eq!(route.unwrap(), OfflineDraftRoute::Dflash, "{config}");
    }
}

#[test]
fn offline_route_takes_mtp_for_an_explicit_or_auto_detected_kind() {
    let auto = drafter_fixture_dir(r#"{"model_type": "qwen3_5_mtp"}"#);
    let resolved = resolve_drafter_kind(auto.path(), None).unwrap();
    assert_eq!(
        resolve_offline_draft_route(auto.path(), None, resolved, false).unwrap(),
        OfflineDraftRoute::Mtp
    );
    // An explicit `--draft-kind mtp` resolves to MTP whatever the config says.
    let explicit = drafter_fixture_dir(FULL_MODEL_CONFIG);
    let resolved = resolve_drafter_kind(explicit.path(), Some(DrafterKind::Mtp)).unwrap();
    assert_eq!(
        resolve_offline_draft_route(explicit.path(), Some(DrafterKind::Mtp), resolved, false)
            .unwrap(),
        OfflineDraftRoute::Mtp
    );
}

#[test]
fn offline_route_reports_an_unusable_drafter_config_not_a_full_model() {
    let missing = tempfile::tempdir().expect("temp dir");
    let nonexistent = missing.path().join("does-not-exist");
    let empty = tempfile::tempdir().expect("temp dir");
    let malformed = drafter_fixture_dir(r#"{"model_type": "#);
    let non_object = drafter_fixture_dir("[1, 2]");
    for (explicit, kind) in [
        (None, DrafterKind::Dflash),
        (None, DrafterKind::InternalMtp),
        (Some(DrafterKind::FullModel), DrafterKind::FullModel),
    ] {
        for target_has_arm in [true, false] {
            for path in [
                nonexistent.as_path(),
                empty.path(),
                malformed.path(),
                non_object.path(),
            ] {
                let error = resolve_offline_draft_route(path, explicit, kind, target_has_arm)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains("config.json"), "{error}");
                assert!(!error.contains("ordinary full model"), "{error}");
                assert_names_every_alternative(&error);
            }
        }
    }
}

/// A valid config with no markers is an ordinary model directory: the
/// auto-detected default routes to the full-model loop, a kind that cannot
/// apply (`internal-mtp`) is refused by name.
#[test]
fn offline_route_treats_a_valid_config_with_no_markers_as_a_full_model() {
    let dir = drafter_fixture_dir("{}");
    assert_eq!(
        resolve_offline_draft_route(dir.path(), None, DrafterKind::Dflash, true).unwrap(),
        OfflineDraftRoute::FullModel
    );
    let error = resolve_offline_draft_route(dir.path(), None, DrafterKind::InternalMtp, true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("internal-mtp"), "{error}");
    assert_names_every_alternative(&error);
}

// issue #166: the offline MTP loop must exclude the terminal EOS / stop token so
// its output is byte-identical to the non-speculative `mlxcel generate` path,
// which breaks on EOS BEFORE pushing. `strip_trailing_eos` enforces that without
// loading a model.
#[test]
fn strip_trailing_eos_drops_terminal_stop_token() {
    // Common temp-0 case: the generator leaked the terminal EOS at the end.
    let tokens = vec![10, 20, 30, 2];
    assert_eq!(strip_trailing_eos(tokens, &[2]), vec![10, 20, 30]);
}

#[test]
fn strip_trailing_eos_leaves_output_without_eos_unchanged() {
    // max_tokens stop (no EOS emitted): nothing to strip.
    let tokens = vec![10, 20, 30];
    assert_eq!(strip_trailing_eos(tokens, &[2]), vec![10, 20, 30]);
}

#[test]
fn strip_trailing_eos_first_token_eos_yields_empty() {
    // EOS as the only / first token truncates to an empty output, mirroring the
    // server breaking at the first EOS occurrence.
    assert_eq!(strip_trailing_eos(vec![2], &[2]), Vec::<i32>::new());
    assert_eq!(strip_trailing_eos(vec![2, 10, 20], &[2]), Vec::<i32>::new());
}

#[test]
fn strip_trailing_eos_empty_eos_set_is_noop() {
    let tokens = vec![10, 20, 2, 30];
    assert_eq!(strip_trailing_eos(tokens, &[]), vec![10, 20, 2, 30]);
}

#[test]
fn generation_stats_from_duration_uses_elapsed_time_for_decode_rate() {
    let stats = generation_stats_from_duration(12, 6, Duration::from_secs(2));

    assert_eq!(stats.prompt_tokens, 12);
    assert_eq!(stats.generated_tokens, 6);
    assert_eq!(stats.decode_time_ms, 2000.0);
    assert_eq!(stats.decode_tok_per_sec, 3.0);
}

#[test]
fn generation_stats_from_duration_handles_zero_elapsed_time() {
    let stats = generation_stats_from_duration(4, 2, Duration::ZERO);

    assert_eq!(stats.decode_time_ms, 0.0);
    assert_eq!(stats.decode_tok_per_sec, 0.0);
}

#[test]
fn estimate_delta_labels_match_actual_direction() {
    assert_eq!(
        estimate_delta_label_and_bytes(100, 125),
        ("under-estimated by", 25)
    );
    assert_eq!(
        estimate_delta_label_and_bytes(125, 100),
        ("over-estimated by", 25)
    );
}

#[test]
fn memory_preflight_ctx_len_includes_prompt_and_generation_budget() {
    assert_eq!(memory_preflight_ctx_len(4096, 128), 4224);
    assert_eq!(memory_preflight_ctx_len(0, 0), 1);
}

/// A user turn carrying `images` of the caller's own images, `videos` native
/// `<|video|>` parts and `audios` audio clips, with no fallback frames.
fn media(images: usize, videos: usize, audios: usize) -> CliPromptMedia {
    CliPromptMedia {
        images,
        videos,
        audios,
        ..CliPromptMedia::default()
    }
}

#[test]
fn apply_user_chat_template_wraps_prompt_as_user_message() {
    let processor = ChatTemplateProcessor::with_template(
        "{{ messages[0].role }}: {{ messages[0].content }}".to_string(),
    );

    let rendered =
        apply_user_chat_template(&processor, "Hello", &ChatTemplateKwargs::new()).unwrap();

    assert_eq!(rendered, "user: Hello");
}

#[test]
fn resolve_cli_prompt_skips_template_when_disabled() {
    let processor = ChatTemplateProcessor::with_template("wrapped".to_string());

    let prompt = resolve_cli_prompt("Hello", true, Some(&processor), &media(0, 0, 0)).unwrap();

    assert_eq!(prompt, "Hello");
}

#[test]
fn resolve_cli_prompt_falls_back_on_template_errors() {
    let processor = ChatTemplateProcessor::with_template("{% if %}".to_string());

    let prompt = resolve_cli_prompt("Hello", false, Some(&processor), &media(0, 0, 0)).unwrap();

    assert_eq!(prompt, "Hello");
}

#[test]
fn resolve_cli_prompt_returns_template_rejections() {
    let processor = ChatTemplateProcessor::with_template(
        "{% if messages[0].content == 'bad' %}{{ raise_exception('unsupported caller value') }}{% endif %}ok"
            .to_string(),
    );

    let err = resolve_cli_prompt("bad", false, Some(&processor), &media(0, 0, 0))
        .expect_err("template rejection must stop CLI prompt resolution");

    assert_eq!(
        err.to_string(),
        "Chat template rejected the request: unsupported caller value"
    );
}

#[test]
fn vlm_chat_template_renders_video_content_part_in_user_turn() {
    // A template that handles both image and video content items. The video
    // marker must land alongside the text (inside the user turn), not before
    // it. That placement is what lets the Gemma 4 Unified video path produce a
    // grounded answer (issue #164).
    let template = "user: {% for item in messages[0]['content'] %}\
        {% if item['type'] == 'image' %}<IMG>\
        {% elif item['type'] == 'video' %}<VID>\
        {% elif item['type'] == 'text' %}{{ item['text'] }}\
        {% endif %}{% endfor %}"
        .to_string();
    let processor = ChatTemplateProcessor::with_template(template);

    // One video + the question: marker precedes the text within the turn.
    let prompt =
        apply_vlm_chat_template(&processor, "Describe this video.", &media(0, 1, 0)).unwrap();
    assert_eq!(prompt, "user: <VID>Describe this video.");

    // Image + video together render in image-then-video order.
    let mixed = apply_vlm_chat_template(&processor, "Q", &media(1, 1, 0)).unwrap();
    assert_eq!(mixed, "user: <IMG><VID>Q");
}

#[test]
fn cli_video_content_part_count_enables_qwen_vl_videos() {
    let dir = tempfile::tempdir().expect("temp dir");
    let config = serde_json::json!({
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "text_config": {"model_type": "qwen3_vl"},
        "vision_config": {"model_type": "qwen3_vl"}
    });
    fs::write(dir.path().join("config.json"), config.to_string()).unwrap();

    assert_eq!(cli_video_content_part_count(dir.path(), 2), 2);
    assert_eq!(cli_video_content_part_count(dir.path(), 0), 0);
}

/// GLM-5 Next (issue #2403) takes `--video` natively: the CLI renders a
/// video part, and the bundled release template places both media blocks in
/// the user turn ahead of the question, where the server puts them.
#[test]
fn glm5_next_cli_renders_media_blocks_inside_the_user_turn() {
    let dir = tempfile::tempdir().expect("temp dir");
    let config = serde_json::json!({
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"model_type": "glm5_next_text"},
        "vision_config": {"model_type": "glm5_next_vision"}
    });
    fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    assert_eq!(cli_video_content_part_count(dir.path(), 1), 1);

    let processor = ChatTemplateProcessor::with_template(
        include_str!("../server/glm5_next_chat_template.jinja").to_string(),
    );
    let prompt = apply_vlm_chat_template(&processor, "Q", &media(1, 1, 0)).unwrap();
    assert!(
        prompt.contains(
            "<|user|><|begin_of_image|><|image|><|end_of_image|>\
             <|begin_of_video|><|video|><|end_of_video|>Q<|assistant|>"
        ),
        "{prompt}"
    );
}

#[test]
fn vlm_chat_template_omits_video_when_template_lacks_video_support() {
    // A template that handles images but NOT video must not emit a video
    // content part (it would render the raw item as text). The ViT-backed
    // gemma4 VLM path relies on this: it keeps its splice-after-BOS behavior.
    let template = "user: {% for item in messages[0]['content'] %}\
        {% if item['type'] == 'image' %}<IMG>\
        {% elif item['type'] == 'text' %}{{ item['text'] }}\
        {% endif %}{% endfor %}"
        .to_string();
    let processor = ChatTemplateProcessor::with_template(template);
    assert!(!processor.supports_video_content());

    // num_videos > 0 but the template has no video branch: no marker emitted.
    let prompt = apply_vlm_chat_template(&processor, "Q", &media(0, 1, 0)).unwrap();
    assert_eq!(prompt, "user: Q");
}

#[test]
fn vlm_chat_template_renders_audio_content_part_in_user_turn() {
    // A Gemma-4-style template that handles image and audio content items. The
    // `<|audio|>` marker must land inside the user turn (an audio block in the
    // model turn forces an immediate EOS, issue #436) and, for Gemma 4, AFTER
    // the prompt text (issue #797): upstream mlx-vlm's `_format_list_with_image_type`
    // builds the user content as `[image]*n + [text] + [audio]*n`, and the
    // server audio path splices the block right before the user turn's closing
    // `<end_of_turn>`. Both land audio after the text.
    let template = "user: {% for item in messages[0]['content'] %}\
        {% if item['type'] == 'image' %}<IMG>\
        {% elif item['type'] == 'audio' %}<|audio|>\
        {% elif item['type'] == 'text' %}{{ item['text'] }}\
        {% endif %}{% endfor %}"
        .to_string();
    let processor = ChatTemplateProcessor::with_template(template);
    assert!(processor.supports_audio_content());

    // One audio clip + the question: the audio marker follows the text within
    // the user turn, so `expand_gemma4_audio_tokens` wraps it right after the
    // prompt, matching the server splice and the reference frame.
    let prompt =
        apply_vlm_chat_template(&processor, "Transcribe this audio.", &media(0, 0, 1)).unwrap();
    assert_eq!(prompt, "user: Transcribe this audio.<|audio|>");

    // Image + audio together render as image (before text) then text then audio.
    let mixed =
        apply_vlm_chat_template(&processor, "Transcribe this audio.", &media(1, 0, 1)).unwrap();
    assert_eq!(mixed, "user: <IMG>Transcribe this audio.<|audio|>");
}

#[test]
fn vlm_chat_template_omits_audio_when_template_lacks_audio_support() {
    // A template that handles images but NOT audio must not emit an audio
    // content part (it would render the raw item as text and break the prompt).
    let template = "user: {% for item in messages[0]['content'] %}\
        {% if item['type'] == 'image' %}<IMG>\
        {% elif item['type'] == 'text' %}{{ item['text'] }}\
        {% endif %}{% endfor %}"
        .to_string();
    let processor = ChatTemplateProcessor::with_template(template);
    assert!(!processor.supports_audio_content());

    // num_audios > 0 but the template has no audio branch: no marker emitted.
    let prompt = apply_vlm_chat_template(&processor, "Q", &media(0, 0, 1)).unwrap();
    assert_eq!(prompt, "user: Q");
}

#[test]
fn resolve_cli_prompt_routes_audio_through_vlm_template() {
    // Audio-bearing request on a Gemma-4-style template (image + audio content
    // support) renders the `<|audio|>` marker in the user turn (the VLM path),
    // even with no images or videos. `apply_vlm_chat_template` takes the
    // multimodal (content-list) path because the template handles image
    // content, as the real Gemma 4 template does.
    let template = "user: {% for item in messages[0]['content'] %}\
        {% if item['type'] == 'image' %}<IMG>\
        {% elif item['type'] == 'audio' %}<|audio|>\
        {% elif item['type'] == 'text' %}{{ item['text'] }}\
        {% endif %}{% endfor %}"
        .to_string();
    let processor = ChatTemplateProcessor::with_template(template);

    // Audio follows the text within the user turn (issue #797), matching the
    // reference frame and the server audio-after-text splice.
    let prompt =
        resolve_cli_prompt("Transcribe.", false, Some(&processor), &media(0, 0, 1)).unwrap();
    assert_eq!(prompt, "user: Transcribe.<|audio|>");
}

#[test]
fn resolve_cli_prompt_keeps_text_path_for_audio_on_plain_template() {
    // A plain (string-content) template that does NOT handle audio content must
    // keep the byte-identical text-only path even when an audio clip is present
    // (no regression for non-audio models). The per-family token expansion then
    // places the audio block instead.
    let processor = ChatTemplateProcessor::with_template(
        "{{ messages[0].role }}: {{ messages[0].content }}".to_string(),
    );
    assert!(!processor.supports_audio_content());

    let with_audio = resolve_cli_prompt("Hello", false, Some(&processor), &media(0, 0, 1)).unwrap();
    let without_audio =
        resolve_cli_prompt("Hello", false, Some(&processor), &media(0, 0, 0)).unwrap();
    assert_eq!(with_audio, without_audio);
    assert_eq!(with_audio, "user: Hello");
}

#[test]
fn gemma4_unified_audio_prompt_matches_reference_framing() {
    // Regression for issue #797. On the Gemma 4 12B Unified audio path the CLI
    // used to render the `<|audio|>` marker BEFORE the prompt text, an
    // out-of-distribution frame that deterministically flipped the model from
    // transcription into answering the perceived content on acoustically hard
    // clips. The reference (upstream mlx-vlm `_format_list_with_image_type` for
    // `gemma4`) and the server audio path both place the audio block AFTER the
    // text. This pins the rendered CLI prompt for a Gemma 4 12B Unified audio
    // request using the real template shape: BOS, the system-block guard, the
    // content-parts loop, and the closed thinking-channel scaffold that the
    // generation prompt emits when thinking defaults OFF (issue #686).
    let template = r#"{{- bos_token -}}
{%- if (enable_thinking is defined and enable_thinking) or tools or messages[0]['role'] in ['system', 'developer'] -%}
{{- '<|turn>system\n<turn|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
{{- '<|turn>' + message['role'] + '\n' -}}
{%- if message['content'] is string -%}
{{- message['content'] | trim -}}
{%- else -%}
{%- for item in message['content'] -%}
{%- if item['type'] == 'text' -%}{{- item['text'] | trim -}}
{%- elif item['type'] == 'image' -%}{{- '<|image|>' -}}
{%- elif item['type'] == 'audio' -%}{{- '<|audio|>' -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<turn|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|turn>model\n' -}}
{%- if not enable_thinking | default(false) -%}{{- '<|channel>thought\n<channel|>' -}}{%- endif -%}
{%- endif -%}"#
        .to_string();

    let processor = ChatTemplateProcessor::with_template(template);
    assert!(processor.supports_image_content());
    assert!(processor.supports_audio_content());

    const PROMPT: &str = "이 음성을 들리는 그대로 한국어로 받아쓰기 하세요.";
    let prompt = apply_vlm_chat_template(&processor, PROMPT, &media(0, 0, 1)).unwrap();

    // The audio marker lands AFTER the prompt text (issue #797).
    let text_pos = prompt.find("받아쓰기").expect("prompt text present");
    let audio_pos = prompt.find("<|audio|>").expect("audio marker present");
    assert!(
        text_pos < audio_pos,
        "audio marker must follow the prompt text: {prompt}"
    );

    // Thinking defaults OFF: the closed `<|channel>thought\n<channel|>` scaffold
    // primes a direct answer and no system turn is emitted (issue #686).
    assert!(
        prompt.contains("<|turn>model\n<|channel>thought\n<channel|>"),
        "closed thinking-channel scaffold must render: {prompt}"
    );
    assert!(
        !prompt.contains("<|turn>system"),
        "no system turn without a system message: {prompt}"
    );

    // The full rendered frame, pinned exactly.
    assert_eq!(
        prompt,
        "<|turn>user\n\
         이 음성을 들리는 그대로 한국어로 받아쓰기 하세요.<|audio|><turn|>\n\
         <|turn>model\n<|channel>thought\n<channel|>"
    );

    // CLI / server parity: the server renders the chat text-only and splices the
    // BOA/AUDIO/EOA block right before the user turn's closing `<end_of_turn>`
    // (`expand_gemma4_audio_tokens_for_server`). At the marker level that is the
    // text-only prompt with `<|audio|>` inserted before the user turn's first
    // `<turn|>`. It must equal the CLI audio prompt.
    let text_only =
        apply_user_chat_template(&processor, PROMPT, &ChatTemplateKwargs::new()).unwrap();
    let server_equiv = text_only.replacen("<turn|>", "<|audio|><turn|>", 1);
    assert_eq!(
        prompt, server_equiv,
        "CLI and server must frame the audio user turn identically"
    );
}

#[test]
fn generated_suffix_strips_prompt_prefix() {
    assert_eq!(generated_suffix("Hello, world", "Hello"), ", world");
}

#[test]
fn generated_suffix_falls_back_when_prefix_is_missing() {
    assert_eq!(generated_suffix("world", "Hello"), "world");
}

fn temp_model_dir(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mlxcel-generate-test-{name}-{}",
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn sample_generate_args(model_path: PathBuf) -> crate::GenerateArgs {
    crate::GenerateArgs {
        model: crate::ModelOptions {
            model: model_path,
            models_dir: None,
            revision: None,
            adapter: None,
            draft_model: None,
        },
        generation: crate::GenerationOptions {
            prompt: Some("Hello".to_string()),
            image: Vec::new(),
            image_soft_tokens: None,
            layout_detections: None,
            output_json: None,
            table_format: "html".to_string(),
            audio: None,
            video: Vec::new(),
            fps: 2.0,
            video_max_frames: mlxcel::video::DEFAULT_FALLBACK_MAX_FRAMES,
            video_num_frames: None,
            video_min_frames: None,
            output_audio: None,
            system_prompt: None,
            speech_mode: crate::SpeechModeArg::Auto,
            speaker: "ethan".to_string(),
            extra_decoding_seconds: 3.0,
            stream: false,
            max_streaming_seconds: None,
            max_tokens: 16,
            profile: false,
            no_chat_template: false,
            show_reasoning: false,
            reasoning_effort: None,
            recommend_quant: false,
            estimate_memory: false,
            force_memory: false,
            turbo: mlxcel::cli::turbo_args::TurboKvCacheArgs::default(),
            diffusion: crate::DiffusionCliOptions::default(),
        },
        sampling: crate::SamplingOptions {
            temp: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            top_n_sigma: 0.0,
            typical_p: 1.0,
            p_less: false,
            repetition_penalty: 1.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            repeat_last_n: -1,
            seed: None,
        },
        pipeline_parallel: crate::PipelineParallelOptions {
            pp_size: 1,
            pp_layers: None,
            pp_micro_batch_size: 1,
        },
        tensor_parallel: crate::TensorParallelOptions {
            tp_size: 1,
            tp_moe_mode: "expert_parallel".to_string(),
            tp_embedding_mode: "replicated".to_string(),
            tp_lm_head_mode: "replicated".to_string(),
        },
        lang_bias: mlxcel::lang_bias::LangBiasCliArgs::default(),
        speculative: mlxcel::cli::speculative_args::SpeculativeArgs::default(),
        prompt_lookup: crate::PromptLookupOptions::default(),
        // Default to None so existing tests stay on
        // the bit-exact baseline load path; tests that need surgery
        // override this field explicitly.
        #[cfg(feature = "surgery")]
        surgery: None,
    }
}

fn muse_generate_args() -> crate::GenerateArgs {
    let dir = temp_model_dir("muse-glimmer-guards");
    fs::write(dir.join("config.json"), r#"{"model_type":"muse_glimmer"}"#).unwrap();
    sample_generate_args(dir)
}

fn assert_muse_generate_rejects<F>(mutate: F, mode: KVCacheMode, expected: &str)
where
    F: FnOnce(&mut crate::GenerateArgs),
{
    let mut args = muse_generate_args();
    mutate(&mut args);
    let err = match validate_muse_glimmer_cli_unsupported_options(&args, mode) {
        Ok(()) => panic!("Muse Glimmer generate options unexpectedly accepted"),
        Err(err) => err.to_string(),
    };
    assert!(
        err.contains(expected),
        "expected error to contain {expected:?}, got {err:?}"
    );
}

/// A checkpoint that declares a video processor takes `--video` (issue #4131);
/// a conversion without one shares the model type and stays refused.
#[test]
fn muse_glimmer_cli_video_follows_the_declared_video_processor() {
    let processor = r#"{
      "image_processor": {"patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
                          "max_image_tokens": 4096},
      "video_processor": {"fps": 2.0, "num_frames": 600, "max_video_frame_tokens": 256,
                          "merge_size": 2, "patch_size": 14, "temporal_patch_size": 2,
                          "video_compression_ratio": 4}
    }"#;
    let mut args = muse_generate_args();
    fs::write(
        args.model.model.join("config.json"),
        r#"{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],
            "vision_config":{"model_type":"muse_glimmer_vision"}}"#,
    )
    .unwrap();
    args.generation.video.push(PathBuf::from("clip.mp4"));
    assert!(validate_muse_glimmer_cli_unsupported_options(&args, KVCacheMode::Fp16).is_err());
    assert_eq!(cli_video_content_part_count(&args.model.model, 1), 0);

    fs::write(args.model.model.join("processor_config.json"), processor).unwrap();
    if let Err(err) = validate_muse_glimmer_cli_unsupported_options(&args, KVCacheMode::Fp16) {
        panic!("Glimmer 1.5 should accept --video: {err}");
    }
    assert_eq!(cli_video_content_part_count(&args.model.model, 2), 2);

    // Glimmer 1.0 declares the same class without a ratio (issue #4323).
    let v10 = r#"{"video_processor": {"patch_size": 14, "merge_size": 2,
        "temporal_patch_size": 2, "max_video_frame_tokens": 144, "num_frames": 96,
        "video_processor_type": "MuseGlimmerVideoProcessor"}}"#;
    fs::write(args.model.model.join("processor_config.json"), v10).unwrap();
    if let Err(err) = validate_muse_glimmer_cli_unsupported_options(&args, KVCacheMode::Fp16) {
        panic!("Glimmer 1.0 should accept --video: {err}");
    }
    assert_eq!(cli_video_content_part_count(&args.model.model, 1), 1);

    // A ratio this runtime does not run is refused with its own reason.
    let ratio_2 = processor.replace(
        r#""video_compression_ratio": 4"#,
        r#""video_compression_ratio": 2"#,
    );
    fs::write(args.model.model.join("processor_config.json"), ratio_2).unwrap();
    match validate_muse_glimmer_cli_unsupported_options(&args, KVCacheMode::Fp16) {
        Ok(()) => panic!("compression 2 must be refused"),
        Err(err) => assert!(err.to_string().contains("video_compression_ratio"), "{err}"),
    }
}

#[test]
fn muse_glimmer_cli_generate_rejects_unsupported_baselines() {
    let args = muse_generate_args();
    if let Err(err) = validate_muse_glimmer_cli_unsupported_options(&args, KVCacheMode::Fp16) {
        panic!("baseline Muse Glimmer generate options should be accepted: {err}");
    }
    assert_muse_generate_rejects(
        |args| args.model.adapter = Some(PathBuf::from("adapter.safetensors")),
        KVCacheMode::Fp16,
        "LoRA/adapters",
    );
    assert_muse_generate_rejects(
        |args| args.model.draft_model = Some(PathBuf::from("draft")),
        KVCacheMode::Fp16,
        "DFlash2 drafter",
    );
    assert_muse_generate_rejects(
        |args| args.speculative.draft_block_size = Some(4),
        KVCacheMode::Fp16,
        "only together with",
    );
    assert_muse_generate_rejects(
        |args| args.generation.video.push(PathBuf::from("clip.mp4")),
        KVCacheMode::Fp16,
        "declares no video processor",
    );
    assert_muse_generate_rejects(|_| {}, KVCacheMode::Turbo4Asym, "INT8/Turbo KV");
    assert_muse_generate_rejects(
        |args| args.pipeline_parallel.pp_layers = Some("0-24,25-49".to_string()),
        KVCacheMode::Fp16,
        "pipeline-parallel",
    );
}

/// A DFlash2 drafter is the offline Muse Glimmer pairing (issue #4133), on
/// the DFlash round loop only.
#[test]
fn muse_glimmer_cli_generate_accepts_a_dflash2_drafter() {
    let drafter = temp_model_dir("muse-glimmer-dflash2-drafter");
    fs::write(
        drafter.join("config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3"}"#,
    )
    .unwrap();
    let mut args = muse_generate_args();
    args.model.draft_model = Some(drafter.clone());
    args.speculative.draft_block_size = Some(4);
    if let Err(err) = validate_muse_glimmer_cli_unsupported_options(&args, KVCacheMode::Fp16) {
        panic!("a DFlash2 drafter must be accepted on Muse Glimmer: {err}");
    }
    assert_muse_generate_rejects(
        |args| {
            args.model.draft_model = Some(drafter.clone());
            args.speculative.draft_kind = Some("mtp".to_string());
        },
        KVCacheMode::Fp16,
        "DFlash round loop only",
    );
}

#[test]
fn cli_sampling_uses_generation_config_when_flags_are_unset() {
    let dir = temp_model_dir("generation-defaults");
    fs::write(
        dir.join("generation_config.json"),
        include_str!("../../tests/fixtures/muse_glimmer/generation_config.json"),
    )
    .unwrap();
    let args = sample_generate_args(dir.clone());

    let sampling = build_cli_sampling_config_with_flags(
        &args,
        vec![200001, 200008],
        CliSamplingFlagState::default(),
    );

    assert_eq!(sampling.temperature, 1.0);
    assert_eq!(sampling.top_p, 0.95);
    assert_eq!(sampling.top_k, 64);
    assert_eq!(sampling.stop_token_ids, vec![200001, 200008]);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cli_sampling_explicit_flags_override_generation_config_per_key() {
    let dir = temp_model_dir("generation-override");
    fs::write(
        dir.join("generation_config.json"),
        include_str!("../../tests/fixtures/muse_glimmer/generation_config.json"),
    )
    .unwrap();
    let mut args = sample_generate_args(dir.clone());
    args.sampling.temp = 0.25;
    args.sampling.top_p = 0.75;
    args.sampling.top_k = 8;

    let sampling = build_cli_sampling_config_with_flags(
        &args,
        Vec::new(),
        CliSamplingFlagState {
            temperature: true,
            top_p: true,
            top_k: true,
            ..Default::default()
        },
    );

    assert_eq!(sampling.temperature, 0.25);
    assert_eq!(sampling.top_p, 0.75);
    assert_eq!(sampling.top_k, 8);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_single_rank() {
    let dir = temp_model_dir("tp1");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "llama",
            "num_hidden_layers": 32
        }"#,
    )
    .unwrap();

    let args = sample_generate_args(dir.clone());
    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_supported_multi_rank_runtime() {
    let dir = temp_model_dir("tp2");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "llama",
            "num_hidden_layers": 32
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_qwen2_multi_rank_runtime() {
    let dir = temp_model_dir("tp-qwen2");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen2",
            "num_hidden_layers": 24
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_qwen3_multi_rank_runtime() {
    let dir = temp_model_dir("tp-qwen3");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3",
            "num_hidden_layers": 28
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_qwen35_multi_rank_runtime() {
    let dir = temp_model_dir("tp-qwen35");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3_5",
            "num_hidden_layers": 24
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_ernie45_multi_rank_runtime() {
    let dir = temp_model_dir("tp-ernie45");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "ernie4_5",
            "num_hidden_layers": 18
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_hunyuan_v1_dense_multi_rank_runtime() {
    let dir = temp_model_dir("tp-hunyuan-v1-dense");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "hunyuan_v1_dense",
            "num_hidden_layers": 32
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_gemma3_multi_rank_runtime() {
    let dir = temp_model_dir("tp-gemma3");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "gemma3_text",
            "num_hidden_layers": 26
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_tensor_parallel_args_accepts_gemma4_multi_rank_runtime() {
    let dir = temp_model_dir("tp-gemma4");
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 26
            }
        }"#,
    )
    .unwrap();

    let mut args = sample_generate_args(dir.clone());
    args.tensor_parallel.tp_size = 2;

    validate_tensor_parallel_args(&args).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cli_pipeline_requested_is_disabled_by_default() {
    let args = sample_generate_args(temp_model_dir("pp-disabled"));
    assert!(!cli_pipeline_requested(&args));
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_pipeline_parallel_args_accepts_single_stage_and_manual_ranges() {
    // `--pp-size` 1 or 0 without `--pp-layers` leaves PP off and hits the early
    // return. A non-empty `--pp-layers` spec with `--pp-size 1` and TP off is
    // accepted too.
    let mut args = sample_generate_args(temp_model_dir("pp-too-small"));
    args.pipeline_parallel.pp_size = 1;

    assert!(validate_pipeline_parallel_args(&args).is_ok());

    args.pipeline_parallel.pp_layers = Some("0-1".to_string());
    assert!(validate_pipeline_parallel_args(&args).is_ok());

    args.pipeline_parallel.pp_layers = None;
    args.pipeline_parallel.pp_size = 0;
    assert!(validate_pipeline_parallel_args(&args).is_ok());

    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_pipeline_parallel_args_rejects_incompatible_modes() {
    let mut args = sample_generate_args(temp_model_dir("pp-incompatible"));
    // Speculative decoding + PP is still rejected (separate epic).
    args.pipeline_parallel.pp_size = 2;
    args.model.draft_model = Some(PathBuf::from("draft"));
    assert!(validate_pipeline_parallel_args(&args).is_err());
    args.model.draft_model = None;
    args.prompt_lookup.prompt_lookup = true;
    assert!(validate_pipeline_parallel_args(&args).is_err());
    args.prompt_lookup.prompt_lookup = false;

    // Tensor parallelism + PP is now accepted (2D PP × TP composition landed). Positive coverage for the 2D path lives in
    // `validate_pipeline_parallel_args_accepts_2d_pp_tp` below.

    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_pipeline_parallel_args_rejects_zero_micro_batch_empty_layers_and_media() {
    let mut args = sample_generate_args(temp_model_dir("pp-other-checks"));
    args.pipeline_parallel.pp_size = 2;

    args.pipeline_parallel.pp_micro_batch_size = 0;
    let err = validate_pipeline_parallel_args(&args)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--pp-micro-batch-size"), "got: {err}");
    args.pipeline_parallel.pp_micro_batch_size = 1;

    args.pipeline_parallel.pp_layers = Some("  ".to_string());
    let err = validate_pipeline_parallel_args(&args)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--pp-layers must not be empty"), "got: {err}");
    args.pipeline_parallel.pp_layers = None;

    args.generation.image = vec![PathBuf::from("a.png")];
    let err = validate_pipeline_parallel_args(&args)
        .unwrap_err()
        .to_string();
    assert!(err.contains("text-only"), "got: {err}");

    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_pipeline_parallel_args_accepts_adapter() {
    // LoRA + PP composition is supported: stage-local adapter loading is
    // wired through load_in_process_stage_worker_with_adapter. The CLI
    // validator must accept the combination so the runtime path can take
    // over. (v1 single-adapter composition.)
    let mut args = sample_generate_args(temp_model_dir("pp-with-adapter"));
    args.pipeline_parallel.pp_size = 2;
    args.model.adapter = Some(PathBuf::from("adapter"));
    assert!(validate_pipeline_parallel_args(&args).is_ok());
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_pipeline_parallel_args_accepts_2d_pp_tp() {
    // the validator no longer rejects PP + TP.
    let mut args = sample_generate_args(temp_model_dir("pp-tp-2d"));
    args.pipeline_parallel.pp_size = 2;
    args.tensor_parallel.tp_size = 2;
    let result = validate_pipeline_parallel_args(&args);
    assert!(
        result.is_ok(),
        "expected validator to accept 2D PPxTP, got: {result:?}"
    );
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_pipeline_parallel_args_accepts_tp_only_when_pp_disabled() {
    // TP-only (`--tp-size 2` with the default `--pp-size 1`) is a supported
    // path. The validator returns early when PP is disabled, so it accepts it.
    let mut args = sample_generate_args(temp_model_dir("tp-only"));
    args.pipeline_parallel.pp_size = 1;
    args.tensor_parallel.tp_size = 2;
    assert!(validate_pipeline_parallel_args(&args).is_ok());
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_pipeline_parallel_args_rejects_zero_pp_size_with_layers_and_tp() {
    // `--pp-size 0 --pp-layers 0-3,4-7 --tp-size 2` gets past the early return
    // (an explicit layer spec is present) but names an empty rank grid.
    let mut args = sample_generate_args(temp_model_dir("pp0-layers-tp"));
    args.pipeline_parallel.pp_size = 0;
    args.pipeline_parallel.pp_layers = Some("0-3,4-7".to_string());
    args.tensor_parallel.tp_size = 2;
    let err = validate_pipeline_parallel_args(&args)
        .unwrap_err()
        .to_string();
    assert!(err.contains("inconsistent 2D topology"), "got: {err}");
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn resolve_cli_pipeline_assignments_honors_manual_ranges() {
    let mut args = sample_generate_args(temp_model_dir("pp-manual"));
    args.pipeline_parallel.pp_size = 2;
    args.pipeline_parallel.pp_layers = Some("0-3,4-7".to_string());

    let model_dir = args.model.model.clone();
    let assignments = resolve_cli_pipeline_assignments(&model_dir, 8, &args).unwrap();

    assert_eq!(assignments.len(), 2);
    assert_eq!(assignments[0].layer_range, 0..4);
    assert_eq!(assignments[1].layer_range, 4..8);
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn resolve_cli_pipeline_assignments_auto_splits_layers_across_stages() {
    let mut args = sample_generate_args(temp_model_dir("pp-auto"));
    args.pipeline_parallel.pp_size = 3;

    let model_dir = args.model.model.clone();
    let assignments = resolve_cli_pipeline_assignments(&model_dir, 9, &args).unwrap();

    assert_eq!(assignments.len(), 3);
    assert_eq!(assignments[0].layer_range.start, 0);
    assert_eq!(assignments[2].layer_range.end, 9);
    assert!(
        assignments
            .iter()
            .all(|stage| !stage.layer_range.is_empty())
    );
    fs::remove_dir_all(args.model.model).unwrap();
}

// ─── Video-to-frames fallback (issue #1322) ──────────────────────────────────

fn model_dir_with_config(config: serde_json::Value) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    dir
}

fn gemma3_vlm_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gemma3",
        "architectures": ["Gemma3ForConditionalGeneration"],
        "text_config": {"model_type": "gemma3_text"},
        "vision_config": {"model_type": "siglip_vision_model", "image_size": 896}
    })
}

#[test]
fn cli_video_fallback_declines_native_and_text_only_checkpoints() {
    // A native video family keeps its clip so `prepare_local_vlm_embeddings` routes
    // it to the family's own temporal path, and a checkpoint with no vision
    // tower has nowhere to send frames. Neither reaches ffmpeg, which is why
    // this test needs none.
    let native = model_dir_with_config(serde_json::json!({
        "model_type": "qwen2_5_vl",
        "architectures": ["Qwen2_5_VLForConditionalGeneration"]
    }));
    assert!(
        super::expand_cli_videos_to_frames(
            native.path(),
            &[PathBuf::from("/no/such/clip.mp4")],
            2.0,
            8,
            None,
            None,
        )
        .unwrap()
        .is_none(),
        "Qwen2.5-VL has had a native video path since issue #1166"
    );

    let text_only = model_dir_with_config(serde_json::json!({"model_type": "llama"}));
    assert!(
        super::expand_cli_videos_to_frames(
            text_only.path(),
            &[PathBuf::from("/no/such/clip.mp4")],
            2.0,
            8,
            None,
            None,
        )
        .unwrap()
        .is_none(),
        "a text-only checkpoint must fall through to the existing --video refusal"
    );

    // No `--video` at all is a no-op for every family.
    let fallback = model_dir_with_config(gemma3_vlm_config());
    assert!(
        super::expand_cli_videos_to_frames(fallback.path(), &[], 2.0, 8, None, None)
            .unwrap()
            .is_none()
    );
}

/// `#[ignore]` for the reason `multimodal::video_tests` documents: an early
/// return on a host without ffmpeg counts as a pass, so the skip has to be the
/// kind that reaches the summary line. These tests live in the binary crate,
/// so run them with
/// `cargo test --features metal,accelerate --bin mlxcel commands::generate -- --ignored`.
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn cli_video_fallback_appends_frame_images_and_clears_video() {
    assert!(
        mlxcel::video::ffmpeg_available(),
        "this test was run explicitly, so a missing ffmpeg is a failure and not a skip"
    );
    let clip =
        std::env::temp_dir().join(format!("mlxcel-cli-fallback-{}.mp4", uuid::Uuid::new_v4()));
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=10",
            "-t",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&clip)
        .status()
        .expect("ffmpeg runs");
    assert!(status.success(), "ffmpeg could not build the fixture clip");
    let _clip_guard = mlxcel::video::TempFile::new(clip.clone());

    let model = model_dir_with_config(gemma3_vlm_config());
    // 4 s at --fps 2.0 samples to 8 frames, so a cap of 4 exercises the
    // subsample rather than the identity path.
    let expansion = super::expand_cli_videos_to_frames(
        model.path(),
        std::slice::from_ref(&clip),
        2.0,
        4,
        None,
        None,
    )
    .expect("the fallback decodes the clip")
    .expect("an image-only VLM must take the fallback");

    assert_eq!(expansion.clips.len(), 1);
    let clip_frames = &expansion.clips[0];
    assert_eq!(clip_frames.frame_paths.len(), 4);
    assert_eq!(
        clip_frames.lead_text,
        "Here is a video as a sequence of 4 frames in chronological order."
    );
    for path in &clip_frames.frame_paths {
        let bytes = fs::read(path).expect("each frame was written to disk");
        assert_eq!(
            &bytes[..8],
            b"\x89PNG\r\n\x1a\n",
            "{} is not a PNG",
            path.display()
        );
    }
    let first = clip_frames.frame_paths[0].clone();

    // What `run_generate_once` then does with it: the frames join `--image` and
    // the video list empties, so `prepare_local_vlm_embeddings` never sees a video.
    let mut images: Vec<PathBuf> = vec![PathBuf::from("user-own.png")];
    let mut videos: Vec<PathBuf> = vec![clip.clone()];
    let (groups, frame_dir) = expansion.splice_into(&mut images, &mut videos);
    assert_eq!(images.len(), 5);
    assert!(videos.is_empty());
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].frames, 4);

    // The directory guard removes the PNGs when the run ends.
    assert!(first.exists(), "splicing must not release the frames early");
    drop(frame_dir);
    assert!(
        !first.exists(),
        "the frame temp files must not outlive the run"
    );
}

/// A PNG-shaped payload. `CliVideoFrames` writes bytes and never decodes
/// them, so the tests below need no ffmpeg and no image encoder.
fn fake_png(tag: u8) -> Vec<u8> {
    let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
    bytes.push(tag);
    bytes
}

/// A Gemma-3-shaped template reduced to what matters here: image items render
/// as `<IMG>`, text items render bracketed so each one's extent is visible.
fn bracketed_text_image_template() -> ChatTemplateProcessor {
    ChatTemplateProcessor::with_template(
        "user: {% for item in messages[0]['content'] %}\
         {% if item['type'] == 'image' %}<IMG>\
         {% elif item['type'] == 'text' %}[{{ item['text'] }}]\
         {% endif %}{% endfor %}"
            .to_string(),
    )
}

#[test]
fn cli_video_fallback_leads_each_clip_with_its_own_frame_count() {
    // Issue #1766. Two `--video` clips used to reach the model as one undivided
    // run of frames announced by a single sentence naming their summed count,
    // rendered after every frame. The server sends the same two clips as two
    // runs, each preceded by its own sentence. The CLI now does the same.
    let mut expansion = CliVideoFrames::create().expect("the private frame directory is created");
    expansion
        .push_clip(&[fake_png(1), fake_png(2)])
        .expect("clip A is written");
    expansion
        .push_clip(&[fake_png(3), fake_png(4), fake_png(5)])
        .expect("clip B is written");

    let lead_a = "Here is a video as a sequence of 2 frames in chronological order.";
    let lead_b = "Here is a video as a sequence of 3 frames in chronological order.";
    assert_eq!(expansion.clips.len(), 2, "one entry per clip");
    assert_eq!(expansion.clips[0].lead_text, lead_a);
    assert_eq!(expansion.clips[1].lead_text, lead_b);

    let clip_a_frames = expansion.clips[0].frame_paths.clone();
    let clip_b_frames = expansion.clips[1].frame_paths.clone();
    let mut images: Vec<PathBuf> = vec![PathBuf::from("user-own.png")];
    let mut videos: Vec<PathBuf> = vec![PathBuf::from("a.mp4"), PathBuf::from("b.mp4")];
    let explicit_images = images.len();
    let (groups, _frame_dir) = expansion.splice_into(&mut images, &mut videos);

    // The vision tower reads the files in this order ...
    let mut expected_images = vec![PathBuf::from("user-own.png")];
    expected_images.extend(clip_a_frames);
    expected_images.extend(clip_b_frames);
    assert_eq!(images, expected_images);
    assert!(videos.is_empty());
    assert_eq!(
        groups,
        vec![
            CliVideoFrameGroup {
                lead_text: lead_a.to_string(),
                frames: 2,
            },
            CliVideoFrameGroup {
                lead_text: lead_b.to_string(),
                frames: 3,
            },
        ]
    );

    // ... and the prompt announces each clip right before its own frames, in
    // that same order, with the question last.
    let prompt = resolve_cli_prompt(
        "What moves?",
        false,
        Some(&bracketed_text_image_template()),
        &CliPromptMedia {
            images: explicit_images,
            video_frame_groups: groups,
            ..CliPromptMedia::default()
        },
    )
    .unwrap();
    assert_eq!(
        prompt,
        format!("user: <IMG>[{lead_a}]<IMG><IMG>[{lead_b}]<IMG><IMG><IMG>[What moves?]")
    );
}

#[test]
fn cli_video_fallback_keeps_the_lead_sentences_without_a_content_list() {
    // With no chat template there is no content list to interleave, so the
    // sentences go ahead of the text, one per clip, instead of being dropped.
    // They are flattened the way the server flattens a turn for a template
    // without image items, with no separator (issue #1766).
    let groups = vec![
        CliVideoFrameGroup {
            lead_text: "A".to_string(),
            frames: 2,
        },
        CliVideoFrameGroup {
            lead_text: "B".to_string(),
            frames: 1,
        },
    ];
    let media = CliPromptMedia {
        video_frame_groups: groups,
        ..CliPromptMedia::default()
    };
    let prompt = resolve_cli_prompt("Q", true, None, &media).unwrap();
    assert_eq!(prompt, "ABQ");
}

/// A template with no `image` content items, the shape the fallback families
/// InternVL3, DeepSeek-VL2, FastVLM, Molmo and dots.ocr ship. The server
/// renders such a template from its typed-message path, which flattens each
/// turn with `flatten_template_text`. The same template string is pinned in
/// `server::chat_request::tests::video_frames_render_for_an_imageless_template_is_the_flattened_turn`.
const IMAGELESS_TEMPLATE: &str = "{% for message in messages %}<|{{ message['role'] }}|>\
    {{ message['content'] }}<|end|>{% endfor %}\
    {% if add_generation_prompt %}<|assistant|>{% endif %}";

#[test]
fn cli_video_fallback_renders_the_server_prompt_for_an_imageless_template() {
    // Issue #1766 review: for a template without image items the CLI used to
    // join two clips' sentences and the question with `\n\n` while the server
    // concatenates them, so the two fronts prefilled different prompts for the
    // same two clips.
    let processor = ChatTemplateProcessor::with_template(IMAGELESS_TEMPLATE.to_string());
    assert!(!processor.supports_image_content());
    let lead_a = mlxcel::video::video_frames_lead_text(2);
    let lead_b = mlxcel::video::video_frames_lead_text(3);

    let cli = resolve_cli_prompt(
        "What moves?",
        false,
        Some(&processor),
        &CliPromptMedia {
            video_frame_groups: vec![
                CliVideoFrameGroup {
                    lead_text: lead_a.clone(),
                    frames: 2,
                },
                CliVideoFrameGroup {
                    lead_text: lead_b.clone(),
                    frames: 3,
                },
            ],
            ..CliPromptMedia::default()
        },
    )
    .unwrap();

    // The server's side: the turn `apply_video_frame_expansion` makes of a
    // body carrying the two clips ahead of the question, flattened by the
    // helper the typed-message render uses and rendered as one user message.
    // The server test named on `IMAGELESS_TEMPLATE` renders the same body
    // through `prepare_chat_request` and pins the same string.
    let server_turn = serde_json::json!([
        {"type": "text", "text": lead_a},
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": lead_b},
        {"type": "image"},
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": "What moves?"},
    ]);
    let server = processor
        .apply(
            &[ChatMessage {
                role: "user".to_string(),
                content: flatten_template_text(&server_turn),
            }],
            None,
        )
        .unwrap();

    assert_eq!(cli, server);
    assert_eq!(
        cli,
        format!("<|user|>{lead_a}{lead_b}What moves?<|end|><|assistant|>")
    );
}

/// A template with a `video` branch and no `image` branch (issue #1789). The
/// same template string is pinned in
/// `server::chat_request::tests::video_only_template_renders_the_cli_prompt`.
const VIDEO_ONLY_TEMPLATE: &str = "{% for message in messages %}<|{{ message['role'] }}|>\
    {% if message['content'] is string %}{{ message['content'] }}\
    {% else %}{% for item in message['content'] %}\
    {% if item['type'] == 'video' %}<VIDEO>\
    {% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}\
    {% endfor %}{% endif %}<|end|>{% endfor %}\
    {% if add_generation_prompt %}<|assistant|>{% endif %}";

#[test]
fn cli_video_only_template_renders_the_server_prompt() {
    // Issue #1789: the CLI used to flatten the turn because the template has no
    // `image` branch, dropping the video item the server hands the template.
    let processor = ChatTemplateProcessor::with_template(VIDEO_ONLY_TEMPLATE.to_string());
    assert!(!processor.supports_image_content());
    assert!(processor.supports_video_content());

    let cli = resolve_cli_prompt(
        "What moves?",
        false,
        Some(&processor),
        &CliPromptMedia {
            videos: 1,
            ..CliPromptMedia::default()
        },
    )
    .unwrap();
    assert_eq!(cli, "<|user|><VIDEO>What moves?<|end|><|assistant|>");

    // The server's raw render of the same request: a typed list with the
    // video item and the question.
    let server = processor
        .apply_raw(
            &serde_json::json!([{
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": "What moves?"}],
            }]),
            None,
        )
        .unwrap();
    assert_eq!(cli, server);

    // An image the template cannot render is left out, as the server does.
    let with_image = resolve_cli_prompt(
        "What moves?",
        false,
        Some(&processor),
        &CliPromptMedia {
            images: 1,
            videos: 1,
            ..CliPromptMedia::default()
        },
    )
    .unwrap();
    assert_eq!(with_image, cli);
}

#[cfg(unix)]
#[test]
fn cli_video_frames_are_private_and_removed_with_the_run() {
    // Issue #1766: the frames of a private clip used to land in the shared
    // temp directory at the default file mode (0644 minus umask), readable by
    // any local user for the life of the run.
    use std::os::unix::fs::PermissionsExt;

    let mut expansion = CliVideoFrames::create().expect("the private frame directory is created");
    expansion
        .push_clip(&[fake_png(1), fake_png(2)])
        .expect("clip A is written");
    expansion
        .push_clip(&[fake_png(3)])
        .expect("clip B is written");

    let frames: Vec<PathBuf> = expansion
        .clips
        .iter()
        .flat_map(|clip| clip.frame_paths.iter().cloned())
        .collect();
    assert_eq!(frames.len(), 3);
    let dir = frames[0]
        .parent()
        .expect("a frame sits in a directory")
        .to_path_buf();
    assert_ne!(
        dir,
        std::env::temp_dir(),
        "frames must go into a per-run directory, not the shared temp directory"
    );
    let dir_mode = fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(dir_mode, 0o700, "the frame directory is mode {dir_mode:o}");
    for frame in &frames {
        assert_eq!(frame.parent(), Some(dir.as_path()));
        let mode = fs::metadata(frame).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "{} is mode {mode:o}", frame.display());
    }

    // Splicing hands the directory guard to the run, which keeps it until the
    // vision tower has read the files; dropping it removes both layers.
    let (_groups, frame_dir) = expansion.splice_into(&mut Vec::new(), &mut Vec::new());
    assert!(dir.exists(), "splicing must not release the frames early");
    drop(frame_dir);
    for frame in &frames {
        assert!(!frame.exists(), "{} outlived the run", frame.display());
    }
    assert!(!dir.exists(), "the frame directory outlived the run");
}

#[test]
fn validate_prompt_lookup_args_is_a_no_op_without_the_flag() {
    let mut args = sample_generate_args(temp_model_dir("pl-disabled"));
    args.generation.image = vec![PathBuf::from("page.png")];
    args.prompt_lookup.prompt_lookup_ngram_min = 0;
    assert!(validate_prompt_lookup_args(&args).is_ok());
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn validate_prompt_lookup_args_refuses_before_the_model_loads() {
    let mut args = sample_generate_args(temp_model_dir("pl-refusals"));
    args.prompt_lookup.prompt_lookup = true;
    assert!(validate_prompt_lookup_args(&args).is_ok());

    args.prompt_lookup.prompt_lookup_ngram_min = 0;
    let err = validate_prompt_lookup_args(&args).unwrap_err().to_string();
    assert!(err.contains("ngram-min"), "{err}");
    args.prompt_lookup.prompt_lookup_ngram_min = 2;

    args.prompt_lookup.prompt_lookup_ngram_max =
        mlxcel_core::speculative::prompt_lookup::NGRAM_MAX_LIMIT + 1;
    let err = validate_prompt_lookup_args(&args).unwrap_err().to_string();
    assert!(err.contains("at most"), "{err}");
    args.prompt_lookup.prompt_lookup_ngram_max = 3;

    for media in ["image", "audio", "video"] {
        let mut args = sample_generate_args(args.model.model.clone());
        args.prompt_lookup.prompt_lookup = true;
        match media {
            "image" => args.generation.image = vec![PathBuf::from("page.png")],
            "audio" => args.generation.audio = Some(PathBuf::from("clip.wav")),
            _ => args.generation.video = vec![PathBuf::from("clip.mp4")],
        }
        let err = validate_prompt_lookup_args(&args).unwrap_err().to_string();
        assert!(err.contains("text-only"), "{media}: {err}");
    }
    fs::remove_dir_all(args.model.model).unwrap();
}

#[test]
fn the_repl_uses_a_drafter_only_with_an_explicit_server_kind() {
    // #2757: the REPL passes `--draft-model` to the in-process server as
    // `mlxcel run` does, with `--draft-kind` when one was given; the server
    // resolves the kind (an ordinary full model included) or refuses it.
    let mut args = sample_generate_args(PathBuf::from("/m"));
    assert_eq!(repl_drafter(&args), None, "no drafter");
    args.model.draft_model = Some(PathBuf::from("/d"));
    assert_eq!(
        repl_drafter(&args),
        Some((PathBuf::from("/d"), None)),
        "auto-detected kind"
    );
    for kind in ["dflash", "mtp", "full-model"] {
        args.speculative.draft_kind = Some(kind.to_string());
        assert_eq!(
            repl_drafter(&args),
            Some((PathBuf::from("/d"), Some(kind.to_string())))
        );
    }
    args.model.draft_model = None;
    args.speculative.draft_kind = Some("mtp".to_string());
    assert_eq!(repl_drafter(&args), None, "a kind without a drafter");
}

#[test]
fn preamble_echo_ends_the_prompt_line_before_a_chat_reply() {
    // A chat-templated reply is a new assistant turn: it must not run on from
    // the echoed prompt ("...on a laptop.Cores ablaze").
    assert_eq!(
        generation_preamble_echo("Write a haiku.", true),
        "Write a haiku.\n"
    );
    assert_eq!(
        generation_preamble_echo("Already ends\n", true),
        "Already ends\n"
    );
}

#[test]
fn preamble_echo_lets_a_raw_completion_continue_the_prompt() {
    // Without a chat template the completion continues the prompt text.
    assert_eq!(
        generation_preamble_echo("The capital of France is", false),
        "The capital of France is"
    );
}

// #2880: an empty prompt has no last position to sample the first bonus token
// from; the offline MTP path declines it by name instead of panicking in the
// target prefill.
#[test]
fn offline_mtp_declines_an_empty_prompt_by_name() {
    let err = ensure_mtp_prompt_not_empty(&[]).expect_err("empty prompt must decline");
    let msg = err.to_string();
    assert!(msg.contains("non-empty prompt"), "{msg}");
    assert!(msg.contains("--draft-model"), "{msg}");
    assert!(ensure_mtp_prompt_not_empty(&[1]).is_ok());
}

/// `MLXCEL_PRINT_TOKEN_IDS` prints the same two lines on every backend: a
/// label, the count, then the ids separated by single spaces. Scripts that
/// compare two runs split on that shape.
#[test]
fn token_ids_line_lists_the_count_then_the_ids() {
    assert_eq!(
        super::token_ids_line("prompt ids", &[128000, 791, 6864]),
        "[prompt ids (3): 128000 791 6864]"
    );
    assert_eq!(
        super::token_ids_line("token ids", &[42]),
        "[token ids (1): 42]"
    );
    assert_eq!(super::token_ids_line("token ids", &[]), "[token ids (0): ]");
}

/// A template that echoes the `reasoning_effort` kwarg the way Inkling 2's
/// reads it (a number or a level name), and refuses an unknown name.
const EFFORT_ECHO_TEMPLATE: &str = "{%- if reasoning_effort is string and reasoning_effort == 'bogus' -%}{{ raise_exception('Unknown reasoning_effort: bogus') }}{%- endif -%}{{ messages[0].content }}|{{ reasoning_effort if reasoning_effort is defined else 'default' }}";

fn effort_media(level: Option<&str>) -> CliPromptMedia {
    CliPromptMedia {
        reasoning_effort: level.map(str::to_string),
        ..CliPromptMedia::default()
    }
}

#[test]
fn reasoning_effort_reaches_the_cli_prompt_as_a_typed_kwarg() {
    let processor = ChatTemplateProcessor::with_template(EFFORT_ECHO_TEMPLATE.to_string());
    let render = |level| resolve_cli_prompt("hi", false, Some(&processor), &effort_media(level));
    assert_eq!(render(None).unwrap(), "hi|default");
    assert_eq!(render(Some("none")).unwrap(), "hi|none");
    assert_eq!(render(Some("0.5")).unwrap(), "hi|0.5");
}

#[test]
fn reasoning_effort_template_rejection_is_surfaced_unchanged() {
    let processor = ChatTemplateProcessor::with_template(EFFORT_ECHO_TEMPLATE.to_string());
    let err = resolve_cli_prompt("hi", false, Some(&processor), &effort_media(Some("bogus")))
        .expect_err("the template refuses an unknown level");
    assert_eq!(
        err.to_string(),
        "Chat template rejected the request: Unknown reasoning_effort: bogus"
    );
}

#[test]
fn reasoning_effort_leaves_a_template_that_ignores_it_byte_identical() {
    let processor = ChatTemplateProcessor::with_template(
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n".to_string(),
    );
    let plain = resolve_cli_prompt("hi", false, Some(&processor), &effort_media(None)).unwrap();
    for level in ["high", "none", "0.5"] {
        let with_flag =
            resolve_cli_prompt("hi", false, Some(&processor), &effort_media(Some(level))).unwrap();
        assert_eq!(with_flag, plain, "--reasoning-effort {level}");
    }
}

#[test]
fn kv_banner_counts_cache_visits_not_config_layers() {
    // Inkling 2 Mini: 24 physical layers in `config.json`, 48 per-visit caches,
    // all FP16.
    let stored = vec![Some(KVCacheMode::Fp16); 48];
    let layers = BannerLayers {
        num_layers: 24,
        storage_modes: Some(&stored),
    };
    assert_eq!(
        kv_cache_mode_banner_suffix(KVCacheMode::Fp16, KVCacheMode::Fp16, layers),
        " (applied to 48 of 48 layers)"
    );
    // An int8 request is not claimed for caches that store FP16.
    assert_eq!(
        kv_cache_mode_banner_suffix(KVCacheMode::Int8, KVCacheMode::Int8, layers),
        " (applied to 0 of 48 layers)"
    );
}

/// A per-layer Q4 family (Muse Glimmer) reports Q4 only on the layers that
/// store it; the sliding layers stay FP16 and are not counted (issue #4134).
#[test]
fn kv_banner_counts_only_the_q4_global_layers() {
    let mut stored = vec![Some(KVCacheMode::Fp16); 8];
    for idx in [2, 5, 7] {
        stored[idx] = Some(KVCacheMode::Q4);
    }
    let layers = BannerLayers {
        num_layers: 8,
        storage_modes: Some(&stored),
    };
    assert_eq!(
        kv_cache_mode_banner_suffix(KVCacheMode::Q4, KVCacheMode::Q4, layers),
        " (applied to 3 of 8 layers)"
    );
    // A family that refused q4 reports the substitution and counts zero.
    let all_fp16 = vec![Some(KVCacheMode::Fp16); 8];
    let layers = BannerLayers {
        num_layers: 8,
        storage_modes: Some(&all_fp16),
    };
    assert_eq!(
        kv_cache_mode_banner_suffix(KVCacheMode::Q4, KVCacheMode::Fp16, layers),
        " (requested q4; effective fp16; applied to 8 of 8 layers)"
    );
}

#[test]
fn kv_banner_without_a_storage_table_keeps_the_layer_count() {
    let layers = BannerLayers {
        num_layers: 24,
        storage_modes: None,
    };
    assert_eq!(
        kv_cache_mode_banner_suffix(KVCacheMode::Fp16, KVCacheMode::Fp16, layers),
        " (applied to 24 of 24 layers)"
    );
}

// ── audio refusal for a checkpoint with no audio encoder (issue #3376) ──────

/// A directory holding only an Inkling 2 `config.json`: there are no weights,
/// no tokenizer and no chat template, so a run that gets past the refusal would
/// fail somewhere else with a different message.
fn inkling2_config_only_dir() -> tempfile::TempDir {
    drafter_fixture_dir(r#"{"model_type": "inkling2", "architectures": ["Inkling2ForCausalLM"]}"#)
}

fn parse_generate_args(argv: Vec<String>) -> crate::GenerateArgs {
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser;
            match crate::Cli::try_parse_from(argv)
                .expect("generate args parse")
                .command
            {
                crate::Commands::Generate(args) => args,
                _ => panic!("expected the generate command"),
            }
        })
        .expect("spawn CLI parser thread")
        .join()
        .expect("CLI parser thread panicked")
}

#[test]
fn generate_refuses_audio_for_inkling2_before_loading_anything() {
    let dir = inkling2_config_only_dir();
    let model = dir.path().to_string_lossy().to_string();
    let wav = dir.path().join("x.wav");
    for prompt in [Some("hi"), None] {
        let mut argv: Vec<String> = ["mlxcel", "generate", "-m", &model, "--audio"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        argv.push(wav.to_string_lossy().to_string());
        if let Some(prompt) = prompt {
            argv.extend(["-p".to_string(), prompt.to_string()]);
        }
        let error = super::run_generate(parse_generate_args(argv))
            .expect_err("--audio on Inkling 2 must be refused")
            .to_string();
        assert_eq!(error, mlxcel::server::INKLING2_AUDIO_REFUSAL);
    }
}

#[test]
fn audio_refusal_leaves_other_families_and_audio_free_runs_alone() {
    let inkling2 = inkling2_config_only_dir();
    // No `--audio`: nothing to refuse, the run proceeds to its own loading.
    assert!(super::refuse_audio_without_encoder(inkling2.path(), false).is_ok());

    // A family with an audio path is not touched by the check.
    let qwen = drafter_fixture_dir(FULL_MODEL_CONFIG);
    assert!(super::refuse_audio_without_encoder(qwen.path(), true).is_ok());

    // An unreadable directory is left to the loader to report.
    let missing = qwen.path().join("missing");
    assert!(super::refuse_audio_without_encoder(&missing, true).is_ok());
}

#[test]
fn cli_reasoning_effort_is_checked_against_the_steering_block_before_load() {
    let steered = tempfile::tempdir().expect("temp dir");
    fs::write(
        steered.path().join("config.json"),
        r#"{"num_hidden_layers": 4, "reasoning_effort_steering": {
            "alpha": {"none": 0, "low": 0.3, "high": 0.05, "max": 0},
            "default": "high", "layers": [1, 2]}}"#,
    )
    .unwrap();
    assert!(validate_cli_reasoning_effort(steered.path(), None).is_ok());
    assert!(validate_cli_reasoning_effort(steered.path(), Some("LOW")).is_ok());
    let err = validate_cli_reasoning_effort(steered.path(), Some("minimal"))
        .unwrap_err()
        .to_string();
    assert!(err.starts_with("--reasoning-effort: "), "{err}");
    assert!(err.contains("none, low, high, max"), "{err}");

    // A model without a steering block leaves the level to its template.
    let plain = tempfile::tempdir().expect("temp dir");
    fs::write(
        plain.path().join("config.json"),
        r#"{"num_hidden_layers": 4}"#,
    )
    .unwrap();
    assert!(validate_cli_reasoning_effort(plain.path(), Some("minimal")).is_ok());
}

/// #3781: the pipeline-parallel CLI loop ends on an EOS sample without
/// appending it, so `--pp-size` prints and counts what the single-process loop
/// does, and the model is not advanced past the EOS.
#[test]
fn pipeline_decode_stops_on_eos_without_appending_it() {
    let samples = [11, 12, 2, 13];
    let mut seen = Vec::new();
    let tokens = collect_tokens_until_eos(8, &[2], |previous| {
        seen.push(previous);
        Ok(samples[seen.len() - 1])
    })
    .unwrap();
    assert_eq!(tokens, vec![11, 12]);
    assert_eq!(seen, vec![None, Some(11), Some(12)]);
}

#[test]
fn pipeline_decode_stops_at_max_tokens_without_an_extra_step() {
    let mut calls = 0;
    let tokens = collect_tokens_until_eos(3, &[2], |_| {
        calls += 1;
        Ok(100 + calls)
    })
    .unwrap();
    assert_eq!(tokens, vec![101, 102, 103]);
    assert_eq!(calls, 3);
    assert!(
        collect_tokens_until_eos(0, &[2], |_| unreachable!())
            .unwrap()
            .is_empty()
    );
}

/// `mlxcel generate` on a checkpoint whose `tokenizer_config.json` names
/// `chat_template_type: deepseek_v32` and ships no template (#4123): the CLI
/// prompt is the native DeepSeek-V3.2 render, not the raw text.
#[test]
fn cli_prompt_renders_through_the_configured_chat_template_type() {
    let dir = tempfile::tempdir().expect("temp dir");
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"add_bos_token": false, "chat_template_type": "deepseek_v32"}"#,
    )
    .expect("write tokenizer_config.json");
    let mut processor = ChatTemplateProcessor::from_model_path(dir.path())
        .expect("loads")
        .expect("the configured type is a template");
    let prompt = resolve_cli_prompt("Hello", false, Some(&processor), &media(0, 0, 0)).unwrap();
    assert_eq!(
        prompt,
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>Hello<\u{ff5c}Assistant\u{ff5c}></think>"
    );
    // A think-marker tokenizer turns the thinking default on
    // (`chat_front::apply_thinking_default`), as mlx-lm's `has_thinking` does.
    processor.set_default_enable_thinking(true);
    let prompt = resolve_cli_prompt("Hello", false, Some(&processor), &media(0, 0, 0)).unwrap();
    assert!(
        prompt.ends_with("<\u{ff5c}Assistant\u{ff5c}><think>"),
        "{prompt:?}"
    );
}

/// A complete Harmony reply holds `<|start|>assistant`, which the Muse
/// renderer's gate used to accept, printing the analysis block with its raw
/// markers (#4328).
#[test]
fn complete_harmony_replies_render_without_reasoning_or_markers() {
    let answer = concat!(
        "<|channel|>analysis<|message|>The user asks.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>Paris.<|return|>"
    );
    // The recipient may sit in the channel header or in the role header.
    let channel_call = concat!(
        "<|channel|>analysis<|message|>Need weather.<|end|>",
        "<|start|>assistant<|channel|>commentary to=functions.get_weather ",
        "<|constrain|>json<|message|>{\"city\":\"Seoul\"}<|call|>"
    );
    let role_call = concat!(
        "<|channel|>analysis<|message|>Need weather.<|end|>",
        "<|start|>assistant to=functions.get_weather<|channel|>commentary ",
        "json<|message|>{\"city\":\"Seoul\"}<|call|>"
    );
    for (text, hidden, shown) in [
        (answer, "Paris.", "The user asks.Paris."),
        (channel_call, "", "Need weather."),
        (role_call, "", "Need weather."),
    ] {
        assert_eq!(render_reply_for_display(text, false, false, false), hidden);
        assert_eq!(render_reply_for_display(text, false, true, false), shown);
    }
}

#[test]
fn muse_replies_keep_a_newline_between_shown_reasoning_and_content() {
    let text = concat!(
        " to=self<|message|>Think first.<|eom|>",
        "<|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    assert_eq!(render_reply_for_display(text, false, false, false), "Done.");
    assert_eq!(
        render_reply_for_display(text, false, true, false),
        "Think first.\nDone."
    );
}

/// A rewindable target whose exactness gate answers `allowed` and records the
/// widths it was asked about (#4426).
struct GatedTarget {
    allowed: bool,
    asked: std::cell::RefCell<Vec<usize>>,
}

impl mlxcel::LanguageModel for GatedTarget {
    fn forward(
        &self,
        _input_ids: &mlxcel_core::MlxArray,
        _caches: &mut [mlxcel_core::cache::KVCache],
        _mask: Option<&mlxcel_core::MlxArray>,
    ) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
        unreachable!("the drafter load runs no forward")
    }

    fn make_caches(&self) -> Vec<mlxcel_core::cache::KVCache> {
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        1
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }
}

impl mlxcel::models::qwen4_exp_token_only_gate::TokenOnlyExactness for GatedTarget {
    fn token_only_block_allowed(&self, width: usize) -> bool {
        self.asked.borrow_mut().push(width);
        self.allowed
    }
}

/// The error of a full-model drafter load for a gated target, and the widths
/// the gate was asked about. The drafter directory has a config and no
/// weights, so a load that is reached fails.
fn full_model_load_error(allowed: bool, block_size: usize) -> (String, Vec<usize>) {
    let config = r#"{"model_type": "qwen3", "vocab_size": 16}"#;
    let draft = drafter_fixture_dir(config);
    let target_dir = drafter_fixture_dir(config);
    let target = GatedTarget {
        allowed,
        asked: Default::default(),
    };
    let error =
        load_offline_full_model_drafter(&target, draft.path(), target_dir.path(), block_size)
            .err()
            .expect("there are no drafter weights to load")
            .to_string();
    (error, target.asked.into_inner())
}

#[test]
fn a_declining_gate_refuses_the_full_model_drafter_before_it_loads() {
    let (error, asked) = full_model_load_error(false, 4);
    // The current token plus four proposals.
    assert_eq!(asked, vec![5]);
    assert!(
        error.starts_with("--draft-kind full-model declined on Qwen4-Exp: a 5-wide"),
        "{error}"
    );
    assert!(error.contains("--draft-block-size"), "{error}");
    assert!(error.contains("MLXCEL_MTP_ALLOW_INEXACT"), "{error}");
}

#[test]
fn an_allowing_gate_goes_on_to_load_the_full_model_drafter() {
    let (error, asked) = full_model_load_error(true, 4);
    assert_eq!(asked, vec![5]);
    assert!(error.starts_with("--draft-model "), "{error}");
    assert!(!error.contains("declined"), "{error}");
}

#[test]
fn the_full_model_block_size_is_bounded_at_64() {
    let (error, asked) = full_model_load_error(true, 64);
    assert_eq!(asked, vec![65]);
    assert!(!error.contains("at most"), "{error}");

    let (error, asked) = full_model_load_error(true, 65);
    assert!(asked.is_empty(), "refused before the gate: {asked:?}");
    assert!(
        error.contains("--draft-block-size of at most 64"),
        "{error}"
    );
}

/// The check `mlxcel generate` runs before it loads the target.
#[test]
fn an_oversized_full_model_block_size_is_refused_before_any_load() {
    let draft = drafter_fixture_dir(FULL_MODEL_CONFIG);
    let mut args = sample_generate_args(PathBuf::from("/nonexistent/target"));
    args.model.draft_model = Some(draft.path().to_path_buf());
    // Auto-detected and explicit full-model drafters alike.
    for kind in [None, Some("full-model".to_string())] {
        args.speculative.draft_kind = kind;
        args.speculative.draft_block_size = Some(64);
        assert!(validate_full_model_block_size(&args).is_ok());
        args.speculative.draft_block_size = Some(65);
        let error = validate_full_model_block_size(&args)
            .unwrap_err()
            .to_string();
        assert!(error.contains("at most 64"), "{error}");
    }
    // Another kind keeps its own limits.
    args.speculative.draft_kind = Some("mtp".to_string());
    assert!(validate_full_model_block_size(&args).is_ok());
}
