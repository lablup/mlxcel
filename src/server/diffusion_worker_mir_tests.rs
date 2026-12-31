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

//! Tests for MIR's request loop: the option mapping, its refusals, and whole
//! requests over the tiny model with a tokenizer of words `w0`..`w39`.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde_json::json;

use super::*;
use crate::models::deepseek_v4::deepseek_v4_tests::{TINY_MASK, tiny_mir_model};
use crate::models::diffusion_gemma::DiffusionSamplerKind;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::server::model_provider::{GenerationResult, StopKind};
use crate::server::routes::chat::build_generate_options_with_live;
use crate::server::types::CompletionRequest;

const MODES: [NldGenerationMode; 2] = [
    NldGenerationMode::Diffusion,
    NldGenerationMode::LinearSpeculative,
];

fn server_options(extra: serde_json::Value) -> ServerGenerateOptions {
    let mut body = json!({"model": "mir", "prompt": "w2", "max_tokens": 40});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    let request: CompletionRequest = serde_json::from_value(body).unwrap();
    let config = crate::server::ServerConfig::default();
    build_generate_options_with_live(&request.params, &config, &config.live_settings(), false)
}

fn engine_options(
    options: &ServerGenerateOptions,
    defaults: &DiffusionServeDefaults,
    settings: &MirServeOptions,
) -> Result<MirGenerateOptions, String> {
    mir_options_from_server(
        options,
        NldGenerationMode::Diffusion,
        defaults,
        settings,
        &[7, 8],
        false,
    )
}

#[test]
fn options_take_the_request_then_the_serve_flag_then_the_default() {
    let unset = DiffusionServeDefaults::default();
    let flags = DiffusionServeDefaults::from_flags(
        DiffusionSamplerKind::EntropyBound,
        Some(0.8),
        Some(24),
        1,
    );
    let none = MirServeOptions::default();
    let plain = server_options(json!({}));
    let engine = engine_options(&plain, &unset, &none).unwrap();
    assert_eq!(engine.max_new_tokens, 40);
    assert_eq!((engine.block_length, engine.threshold), (16, 0.9));
    assert_eq!((engine.max_steps, engine.edit_threshold), (None, None));
    assert_eq!(engine.extra_eos_token_ids, [7, 8]);
    assert!(!engine.ignore_eos);

    let settings = MirServeOptions {
        block_length: Some(32),
        edit_threshold: Some(0.95),
    };
    let engine = engine_options(&plain, &flags, &settings).unwrap();
    assert_eq!((engine.block_length, engine.threshold), (32, 0.8));
    assert_eq!(
        (engine.max_steps, engine.edit_threshold),
        (Some(24), Some(0.95))
    );

    let own = server_options(json!({
        "max_denoising_steps": 5, "diffusion_threshold": 0.25, "ignore_eos": true
    }));
    let engine = engine_options(&own, &flags, &none).unwrap();
    assert_eq!((engine.max_steps, engine.threshold), (Some(5), 0.25));
    assert!(engine.ignore_eos);
}

/// The server default temperature is not zero, so only the request's own can
/// tell a sampling request from one that did not say.
#[test]
fn only_an_explicit_nonzero_temperature_is_refused() {
    let defaults = DiffusionServeDefaults::default();
    let none = MirServeOptions::default();
    let unset = server_options(json!({}));
    assert!(unset.sampling.temperature > 0.0);
    engine_options(&unset, &defaults, &none).unwrap();
    engine_options(&server_options(json!({"temperature": 0})), &defaults, &none).unwrap();
    let err = engine_options(
        &server_options(json!({"temperature": 0.7})),
        &defaults,
        &none,
    )
    .unwrap_err();
    assert!(err.contains("does not support temperature 0.7"), "{err}");

    // The client is told it sent a bad request.
    let response = crate::server::routes::generation_error_response(&anyhow::Error::msg(err));
    assert_eq!(response.status, axum::http::StatusCode::BAD_REQUEST);
    assert_eq!(response.error.error_type, "invalid_request_error");
}

fn word_tokenizer() -> MlxcelTokenizer {
    let vocab: serde_json::Map<String, serde_json::Value> =
        (0..80).map(|id| (format!("w{id}"), json!(id))).collect();
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"},
    });
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
    crate::tokenizer::load_tokenizer(dir.path()).expect("the tokenizer loads")
}

struct Answer {
    previews: Vec<String>,
    committed: String,
    end: Result<GenerationResult, String>,
}

/// Serve `requests` through the worker loop, in order. Nothing is received
/// before all of them are done.
fn serve(mode: NldGenerationMode, requests: Vec<ServerGenerateOptions>) -> Vec<Answer> {
    serve_within(None, mode, requests)
}

fn serve_within(
    context: Option<usize>,
    mode: NldGenerationMode,
    requests: Vec<ServerGenerateOptions>,
) -> Vec<Answer> {
    let requests = requests.into_iter().map(|options| (options, Vec::new()));
    serve_with_images(context, mode, requests.collect())
}

/// [`serve_within`], with each request's images.
fn serve_with_images(
    context: Option<usize>,
    mode: NldGenerationMode,
    requests: Vec<(ServerGenerateOptions, Vec<Vec<u8>>)>,
) -> Vec<Answer> {
    let (tx, rx) = mpsc::channel();
    let answers: Vec<_> = requests
        .into_iter()
        .map(|(options, images)| {
            let (response_tx, response_rx) = mpsc::channel();
            let request = ModelRequest::Generate {
                prompt: "w3 w10 w17 w24 w31".to_string(),
                prompt_token_ids: None,
                options,
                runtime: None,
                images,
                audio: Vec::new(),
                videos: Vec::new(),
                media: Default::default(),
                queue_reservation: None,
                response_tx,
                cancelled: Arc::new(AtomicBool::new(false)),
            };
            assert!(tx.send(request).is_ok());
            response_rx
        })
        .collect();
    assert!(tx.send(ModelRequest::Shutdown).is_ok());
    run_mir_worker_loop(
        &tiny_mir_model(&[0, 128, 4]),
        &word_tokenizer(),
        rx,
        mode,
        DiffusionServeDefaults::default(),
        MirServeOptions::default(),
        context,
        &[],
    );
    answers
        .into_iter()
        .map(|events| {
            let (mut previews, mut committed, mut end) = (Vec::new(), String::new(), None);
            for event in events.try_iter() {
                match event {
                    GenerateEvent::Preview(slot) => previews.extend(slot.take()),
                    GenerateEvent::Token(text, _) => committed.push_str(&text),
                    GenerateEvent::Done(done) => end = Some(Ok(done)),
                    GenerateEvent::Error(error) => end = Some(Err(error)),
                    _ => {}
                }
            }
            Answer {
                previews,
                committed,
                end: end.expect("every request is answered"),
            }
        })
        .collect()
}

/// Streaming, previews, a stop string and a refused request through one
/// worker, in both modes.
#[test]
fn requests_run_through_the_worker_loop() {
    let _guard = mlx_test_guard();
    for mode in MODES {
        let plain = json!({"ignore_eos": true});
        let first = serve(mode, vec![server_options(plain)]).remove(0);
        let text = first.end.unwrap().text;
        let words: Vec<&str> = text.split_whitespace().collect();
        assert_eq!(words.len(), 40);
        // A word that first appears inside a block, as the stop string.
        let at = (5..40)
            .find(|&at| {
                at % 16 != 0
                    && !text[..].starts_with(words[at])
                    && !words[..at].contains(&words[at])
            })
            .expect("the text is not one word");
        let stop = format!(" {}", words[at]);

        let mut preview = server_options(json!({"ignore_eos": true}));
        preview.diffusion.diffusing = true;
        let answers = serve(
            mode,
            vec![
                server_options(json!({"temperature": 0.5})),
                preview,
                server_options(json!({"ignore_eos": true, "stop": [stop]})),
            ],
        );

        // A refused request does not take the worker down.
        assert!(answers[0].end.as_ref().unwrap_err().contains("temperature"));

        let result = answers[1].end.as_ref().unwrap();
        assert_eq!(result.text, text, "previews do not change the answer");
        assert_eq!(answers[1].committed, "");
        assert_eq!(answers[1].previews.len(), 1, "unread previews do not queue");
        for word in answers[1]
            .previews
            .iter()
            .flat_map(|p| p.split_whitespace())
        {
            let id: i32 = word[1..].parse().unwrap();
            assert!(id < TINY_MASK, "{word} is a mask");
        }

        let result = answers[2].end.as_ref().unwrap();
        assert!(matches!(&result.stop_kind, StopKind::Word(word) if *word == stop));
        assert_eq!(result.finish_reason, "stop");
        assert_eq!(answers[2].committed, result.text);
        assert!(text.starts_with(&result.text));
        assert!(!result.text.contains(&stop));
    }
}

/// The room left for the answer is that of the batched scheduler, which serves
/// `ar` from the same checkpoint and flags.
#[test]
fn the_context_leaves_the_room_the_scheduler_would() {
    use crate::server::batch::finish::ContextBound;
    for max in 2..40 {
        let bound = ContextBound {
            max_kv_size: Some(max),
            ..ContextBound::default()
        };
        for prompt in 1..max {
            let stop = (1..).find(|&n| bound.stop_due(prompt, n, false)).unwrap();
            assert_eq!(
                context_room(prompt, Some(max)),
                Ok(stop),
                "{prompt} of {max}"
            );
        }
        assert!(context_room(max, Some(max)).is_err());
    }
    assert_eq!(context_room(1 << 20, None), Ok(usize::MAX));
}

#[test]
fn the_context_bounds_the_prompt_and_the_answer() {
    let _guard = mlx_test_guard();
    let request =
        |max_tokens: usize| server_options(json!({"ignore_eos": true, "max_tokens": max_tokens}));
    for mode in MODES {
        let text = |answer: &Answer| answer.end.as_ref().unwrap().text.clone();
        let free = serve(mode, vec![request(40)]).remove(0);

        // The prompt has 5 tokens; the answer ends inside its second block.
        let answers = serve_within(Some(26), mode, vec![request(40), request(12)]);
        let cut = answers[0].end.as_ref().unwrap();
        assert_eq!(cut.completion_tokens, 20);
        assert_eq!(cut.stop_kind, StopKind::ContextExhausted);
        assert_eq!(cut.finish_reason, "length");
        assert!(text(&free).starts_with(&cut.text));
        let own = answers[1].end.as_ref().unwrap();
        assert_eq!(
            (own.completion_tokens, &own.stop_kind),
            (12, &StopKind::Limit)
        );

        let refused = serve_within(Some(5), mode, vec![request(40)]).remove(0);
        let err = refused.end.unwrap_err();
        assert!(err.contains("exceeds the available context size"), "{err}");
        let response = crate::server::routes::generation_error_response(&anyhow::Error::msg(err));
        assert_eq!(response.status, axum::http::StatusCode::BAD_REQUEST);
    }
}

/// What the block modes cannot honor is refused by name, and the worker goes
/// on to the next request.
#[test]
fn media_and_constrained_output_are_refused() {
    let _guard = mlx_test_guard();
    let constraint = crate::server::structured::build_json_schema_constraint(
        &MlxcelTokenizer::stub_all_byte_fallback(),
        json!({"type": "object"}),
    )
    .expect("the schema compiles");
    for mode in MODES {
        let request = || server_options(json!({"max_tokens": 4, "ignore_eos": true}));
        let mut constrained = request();
        constrained.structured = Some(constraint.clone());
        let answers = serve_with_images(
            None,
            mode,
            vec![
                (request(), vec![vec![0]]),
                (constrained, Vec::new()),
                (request(), Vec::new()),
            ],
        );

        let err = answers[0].end.as_ref().unwrap_err();
        assert!(err.contains("text-only"), "{err}");
        let err = answers[1].end.as_ref().unwrap_err();
        assert!(err.contains("constrained output"), "{err}");
        let response =
            crate::server::routes::generation_error_response(&anyhow::Error::msg(err.clone()));
        assert_eq!(response.status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(answers[2].end.as_ref().unwrap().completion_tokens, 4);
    }
}

#[test]
fn self_speculation_has_its_own_default_block_length() {
    let length = |settings: &MirServeOptions, quantized: bool| {
        mir_options_from_server(
            &server_options(json!({})),
            NldGenerationMode::LinearSpeculative,
            &DiffusionServeDefaults::default(),
            settings,
            &[],
            quantized,
        )
        .unwrap()
        .block_length
    };
    let metal = mlxcel_core::metal_is_available();
    let unset = MirServeOptions::default();
    assert_eq!(length(&unset, false), if metal { 8 } else { 16 });
    assert_eq!(length(&unset, true), if metal { 6 } else { 16 });
    let given = MirServeOptions {
        block_length: Some(32),
        ..MirServeOptions::default()
    };
    assert_eq!(length(&given, true), 32);
}

/// The default depends on the weights, so the startup log names the length in
/// use and not only the flag.
#[test]
fn the_startup_log_names_the_block_length_in_use() {
    let _guard = mlx_test_guard();
    let ready = |mode| {
        let (log, collecting) = crate::distributed::test_log::Log::collect();
        serve(mode, Vec::new());
        drop(collecting);
        log.text()
    };
    let log = ready(NldGenerationMode::Diffusion);
    assert!(log.contains("block_length=16"), "{log}");
    let log = ready(NldGenerationMode::LinearSpeculative);
    let length = if mlxcel_core::metal_is_available() {
        8
    } else {
        16
    };
    assert!(log.contains(&format!("block_length={length}")), "{log}");
}

/// The request's fields win over `MLXCEL_LOOP_DETECTION`, also to turn it off,
/// and nothing is detected without either.
#[test]
fn loop_detection_is_the_requests_then_the_operators_then_off() {
    use mlxcel_core::LoopDetectionConfig;
    let resolve = |operator: Option<LoopDetectionConfig>, fields: serde_json::Value| {
        let mut body = json!({"model": "mir", "prompt": "w2"});
        for (key, value) in fields.as_object().unwrap() {
            body[key] = value.clone();
        }
        let request: CompletionRequest = serde_json::from_value(body).unwrap();
        let config = crate::server::ServerConfig {
            loop_detection: operator,
            ..Default::default()
        };
        let options = build_generate_options_with_live(
            &request.params,
            &config,
            &config.live_settings(),
            false,
        );
        engine_options(&options, &Default::default(), &Default::default())
            .unwrap()
            .loop_detection
    };
    let operator = LoopDetectionConfig::new(1, 20, 32);
    let own = json!({"max_pattern_size": 4, "min_count": 3});
    assert!(!resolve(None, json!({})).is_enabled());
    assert_eq!(resolve(Some(operator), json!({})), operator);
    assert_eq!(
        resolve(Some(operator), own),
        LoopDetectionConfig::new(0, 4, 3)
    );
    assert!(!resolve(Some(operator), json!({"max_pattern_size": 0})).is_enabled());
}

/// A repetition reports `stop`, as in the batched scheduler, and the answer
/// keeps what was final.
#[test]
fn a_repetition_ends_a_request_with_stop() {
    let _guard = mlx_test_guard();
    let mode = NldGenerationMode::LinearSpeculative;
    let mut previewed = server_options(json!({
        "ignore_eos": true, "max_pattern_size": 4, "min_count": 2
    }));
    previewed.diffusion.diffusing = true;
    let answers = serve(
        mode,
        vec![
            server_options(json!({"ignore_eos": true})),
            server_options(json!({"ignore_eos": true, "max_pattern_size": 4, "min_count": 2})),
            previewed,
        ],
    );
    let full = answers[0].end.as_ref().unwrap();
    assert_eq!(full.finish_reason, "length");
    let cut = answers[1].end.as_ref().unwrap();
    assert_eq!(cut.finish_reason, "stop");
    assert!(cut.text.len() < full.text.len() && full.text.starts_with(&cut.text));
    assert_eq!(answers[1].committed, cut.text);
    assert_eq!(answers[2].end.as_ref().unwrap().text, cut.text);
}
