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

//! Tests for the b10621 `/props` surface (issue #1440): the GET response
//! carries the upstream key set, GET is ungated, and `--props` gates POST.

use std::path::PathBuf;
use std::sync::{Arc, mpsc};

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use tower::ServiceExt;

use super::{default_generation_settings, default_generation_settings_with_live, geometry_block};
use crate::server::config::ServerConfig;
use crate::server::{
    AppState, ChatTemplateKwargs, ChatTemplateProcessor, ModelProvider, create_app,
};
use crate::tokenizer::MlxcelTokenizer;

fn state_with_template(
    config: ServerConfig,
    template: &str,
    runtime_geometry: Option<(usize, Option<usize>)>,
) -> AppState {
    let (options_tx, _options_rx) = mpsc::channel();
    let provider = Arc::new(ModelProvider::recording_for_route_tests(options_tx));
    let batch_metrics = provider.batch_metrics().clone();
    if let Some((context_size, max_kv_size)) = runtime_geometry {
        batch_metrics.publish_runtime_context_geometry(context_size, max_kv_size);
    }
    AppState::new(
        provider,
        config,
        ChatTemplateProcessor::with_template(template.to_string()),
        MlxcelTokenizer::stub(),
        PathBuf::from("props-test-model"),
        batch_metrics,
    )
}

fn app_with_runtime_geometry(
    config: ServerConfig,
    runtime_geometry: Option<(usize, Option<usize>)>,
) -> Router {
    create_app(state_with_template(config, "ok", runtime_geometry))
}

fn app_with(config: ServerConfig) -> Router {
    app_with_runtime_geometry(config, None)
}

async fn send(app: Router, method: Method, uri: &str) -> (StatusCode, serde_json::Value) {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from("{}"))
        .expect("request");
    let response = app.oneshot(request).await.expect("response");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null),
    )
}

#[test]
fn props_reports_the_resolved_dry_sequence_breakers() {
    let config = ServerConfig {
        default_dry_sequence_breakers: vec!["\n".to_string(), ":".to_string()],
        ..Default::default()
    };

    let settings = default_generation_settings(&config);

    assert_eq!(
        settings["dry_sequence_breakers"],
        serde_json::json!(["\n", ":"]),
        "an operator must be able to read back what --dry-sequence-breaker resolved to"
    );
}

#[test]
fn props_reports_the_b10621_default_breaker_set_when_the_flag_is_absent() {
    let settings = default_generation_settings(&ServerConfig::default());

    // #1485: an absent flag inherits b10621's default breaker set, and the
    // report shows the STRINGS (upstream's own value domain for the key);
    // `--dry-sequence-breaker none` empties the list, which stays present
    // rather than omitted (the #1103 posture).
    assert_eq!(
        settings["dry_sequence_breakers"],
        serde_json::json!(["\n", ":", "\"", "*"]),
        "the key must report the effective breaker strings"
    );
}

#[test]
fn props_reports_the_same_patched_defaults_as_live_settings() {
    let config = ServerConfig::default();
    let mut live = config.live_settings();
    live.default_max_tokens = 73;
    live.default_temperature = 0.27;
    live.default_top_k = 17;
    live.default_top_p = 0.81;
    live.default_min_p = 0.04;
    live.default_seed = Some(42);
    live.default_repetition_penalty = 1.12;
    live.default_repetition_context_size = 256;
    live.default_frequency_penalty = 0.13;
    live.default_presence_penalty = 0.29;
    live.default_dry_multiplier = 0.37;
    live.default_dry_base = 1.61;
    live.default_dry_allowed_length = 5;
    live.default_dry_penalty_last_n = 211;
    live.default_dry_sequence_breakers = vec!["\n".to_string(), "*".to_string()];

    let settings = default_generation_settings_with_live(&config, &live);

    assert_eq!(settings["n_predict"], serde_json::json!(73));
    assert_eq!(settings["max_tokens"], serde_json::json!(73));
    assert_eq!(settings["temperature"], serde_json::json!(0.27_f32));
    assert_eq!(settings["top_k"], serde_json::json!(17));
    assert_eq!(settings["top_p"], serde_json::json!(0.81_f32));
    assert_eq!(settings["min_p"], serde_json::json!(0.04_f32));
    assert_eq!(settings["seed"], serde_json::json!(42));
    assert_eq!(settings["repeat_penalty"], serde_json::json!(1.12_f32));
    assert_eq!(settings["repeat_last_n"], serde_json::json!(256));
    assert_eq!(settings["frequency_penalty"], serde_json::json!(0.13_f32));
    assert_eq!(settings["presence_penalty"], serde_json::json!(0.29_f32));
    assert_eq!(settings["dry_multiplier"], serde_json::json!(0.37_f32));
    assert_eq!(settings["dry_base"], serde_json::json!(1.61_f32));
    assert_eq!(settings["dry_allowed_length"], serde_json::json!(5));
    assert_eq!(settings["dry_penalty_last_n"], serde_json::json!(211));
    assert_eq!(
        settings["dry_sequence_breakers"],
        serde_json::json!(["\n", "*"])
    );
}

/// The reported key set is the contract this function was extracted to make
/// assertable, so assert it. Without this, a regression that dropped `top_k`
/// or `seed` from the payload would pass every other test in this file.
#[test]
fn params_reports_exactly_the_documented_key_set() {
    let settings = default_generation_settings(&ServerConfig::default());
    let mut keys: Vec<&str> = settings
        .as_object()
        .expect("default_generation_settings is a JSON object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();

    assert_eq!(
        keys,
        vec![
            "adaptive_decay",
            "adaptive_target",
            "dry_allowed_length",
            "dry_base",
            "dry_multiplier",
            "dry_penalty_last_n",
            "dry_sequence_breakers",
            "dynatemp_exponent",
            "dynatemp_range",
            "frequency_penalty",
            "grammar",
            "grammar_lazy",
            "grammar_triggers",
            "ignore_eos",
            "max_tokens",
            "min_p",
            "mirostat",
            "mirostat_eta",
            "mirostat_tau",
            "n_discard",
            "n_keep",
            "n_predict",
            "presence_penalty",
            "preserved_tokens",
            "repeat_last_n",
            "repeat_penalty",
            "seed",
            "temperature",
            "top_k",
            "top_n_sigma",
            "top_p",
            "typical_p",
            "xtc_probability",
            "xtc_threshold",
        ],
    );
}

/// The context/batch geometry that used to live inside
/// `default_generation_settings` stays reported, under the `geometry`
/// extension block (#1450).
#[test]
fn geometry_block_reports_batch_and_kv_bounds() {
    let config = ServerConfig {
        prefill_chunk_size: 512,
        max_batch_size: 4,
        max_kv_size: Some(4096),
        kv_unified: true,
        ..Default::default()
    };
    let block = geometry_block(&config);
    assert_eq!(block["n_batch"], 512);
    assert_eq!(block["n_ubatch"], 512);
    assert_eq!(block["n_batch_decode"], 4);
    assert_eq!(block["n_kv_max"], 4096);
    assert_eq!(block["kv_unified"], true);
}

/// `--batch-size` (b10621's `n_batch` spelling) is `aliased` rather than
/// merely accepted: it resolves onto `--prefill-chunk-size` and the resolved
/// value is what `/props` reports, so a caller can observe which chunk size
/// the server actually took. `--ubatch-size` is recorded as provided (the
/// startup notice's trigger) and never changes the number (#1472).
#[test]
fn geometry_block_reports_the_resolved_batch_size_alias() {
    let alias = 1024;
    let resolved =
        crate::server::cli_input::resolve_prefill_chunk_size(None, Some(alias), Some(256));
    assert_eq!(resolved.explicit, Some(alias));
    assert!(resolved.ubatch_size_provided);
    assert!(!resolved.batch_size_conflict);

    let block = geometry_block(&ServerConfig {
        prefill_chunk_size: alias,
        prefill_chunk_size_contended: alias,
        max_batch_size: 4,
        max_kv_size: Some(4096),
        ..Default::default()
    });
    assert_eq!(block["n_batch"], alias);
    assert_eq!(block["n_ubatch"], alias);
}

/// GET /props answers the b10621 key set. This is the golden-schema gate for
/// the manifest's `GET /props` entry: a key disappearing from this list is a
/// compatibility regression, not a refactor detail.
#[tokio::test]
async fn get_props_carries_the_b10621_key_set() {
    let (status, body) = send(
        app_with(ServerConfig {
            n_parallel: 3,
            context_size: 2048,
            ..Default::default()
        }),
        Method::GET,
        "/props",
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    for key in [
        "default_generation_settings",
        "total_slots",
        "model_alias",
        "model_ftype",
        "model_path",
        "modalities",
        "media_marker",
        "endpoint_slots",
        "endpoint_props",
        "endpoint_metrics",
        "ui",
        "ui_settings",
        "chat_template",
        "chat_template_caps",
        "bos_token",
        "eos_token",
        "build_info",
        "is_sleeping",
        "cors_proxy_enabled",
    ] {
        assert!(body.get(key).is_some(), "missing b10621 /props key {key}");
    }

    // b10621 shape details a schema-driven client depends on.
    assert_eq!(body["total_slots"], 3);
    assert_eq!(body["default_generation_settings"]["n_ctx"], 2048);
    assert_eq!(body["kv_unified"], false);
    assert_eq!(body["geometry"]["kv_unified"], false);
    assert!(body["default_generation_settings"]["params"].is_object());
    let modalities = body["modalities"].as_object().expect("modalities object");
    let mut modality_keys: Vec<&str> = modalities.keys().map(String::as_str).collect();
    modality_keys.sort_unstable();
    assert_eq!(
        modality_keys,
        vec!["audio", "video", "vision"],
        "modalities carries exactly b10621's three flags"
    );
    // b10621 `--sleep-idle-seconds` (#1440): reported from the serving worker's
    // own flag, so it cannot drift from what the next request will find. False
    // here because the route-test provider never sleeps, and false is also the
    // truthful answer for a server started without the flag.
    assert_eq!(body["is_sleeping"], false);
    // The `by_design` divergence on the manifest's `GET /props` entry:
    // mlxcel takes media as content parts and has no textual marker, so
    // `media_marker` is deliberately null where b10621 reports mtmd's
    // `<__media__>`. Null, not absent, and never an invented marker.
    assert!(
        body["media_marker"].is_null(),
        "media_marker must be null: {:?}",
        body["media_marker"]
    );
    let caps = body["chat_template_caps"].as_object().expect("caps object");
    assert_eq!(
        caps.len(),
        11,
        "nine b10621 keys plus two effort lists: {caps:?}"
    );
}

#[tokio::test]
async fn get_props_reports_qwen4_effort_rejections() {
    let template = include_str!("../../../tests/fixtures/qwen4_moe/chat_template.jinja");
    let app = create_app(state_with_template(ServerConfig::default(), template, None));
    let (status, body) = send(app, Method::GET, "/props").await;
    assert_eq!(status, StatusCode::OK);
    let rejected = body
        .pointer("/chat_template_caps/reasoning_effort_rejected")
        .and_then(serde_json::Value::as_array)
        .expect("client-visible rejection list");
    assert_eq!(rejected, &["minimal", "medium", "max"]);
    // The request pipeline maps "none" to enable_thinking=false; passing
    // "none" directly to this template would have raised.
    assert_eq!(
        body["chat_template_caps"]["reasoning_effort_levels"],
        serde_json::json!(["none", "low", "high", "xhigh"])
    );
}

#[tokio::test]
async fn get_props_reports_all_levels_when_template_ignores_effort() {
    let (status, body) = send(app_with(ServerConfig::default()), Method::GET, "/props").await;
    assert_eq!(status, StatusCode::OK);
    let caps = &body["chat_template_caps"];
    assert_eq!(caps["reasoning_effort_rejected"], serde_json::json!([]));
    assert_eq!(
        caps["reasoning_effort_levels"],
        serde_json::json!(["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    );
}

#[tokio::test]
async fn get_props_omits_effort_lists_when_live_defaults_reject_the_baseline() {
    let template = "{% if blocked or reasoning_strength == 'medium' %}{{ raise_exception('no') }}{% endif %}ok";
    let state = state_with_template(ServerConfig::default(), template, None);
    let app = create_app(state.clone());
    let (status, body) = send(app.clone(), Method::GET, "/props").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body["chat_template_caps"]["reasoning_effort_rejected"],
        serde_json::json!(["medium"])
    );

    let mut live = state.live();
    let mut kwargs = ChatTemplateKwargs::new();
    kwargs.set("blocked", serde_json::json!(true));
    Arc::make_mut(&mut live).chat_template_kwargs = Some(kwargs);
    *state.current_live.write().unwrap() = live;
    let (status, body) = send(app, Method::GET, "/props").await;
    assert_eq!(status, StatusCode::OK);
    let caps = body["chat_template_caps"].as_object().expect("caps object");
    assert_eq!(caps.len(), 9);
    assert!(!caps.contains_key("reasoning_effort_rejected"));
    assert!(!caps.contains_key("reasoning_effort_levels"));
}

#[tokio::test]
async fn get_props_resolves_ctx_size_zero_to_effective_context() {
    let (status, body) = send(
        app_with(ServerConfig {
            context_size: 0,
            ..Default::default()
        }),
        Method::GET,
        "/props",
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["default_generation_settings"]["n_ctx"], 4096);
}

#[tokio::test]
async fn get_props_reports_post_load_non_batching_context_geometry() {
    let (status, body) = send(
        app_with_runtime_geometry(
            ServerConfig {
                context_size: 5120,
                max_kv_size: Some(5120),
                ..Default::default()
            },
            Some((20_480, Some(20_480))),
        ),
        Method::GET,
        "/props",
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["default_generation_settings"]["n_ctx"], 20_480);
    assert_eq!(body["geometry"]["n_kv_max"], 20_480);
}

/// GET /props is ungated in b10621; `--props` gates POST only.
#[tokio::test]
async fn get_props_is_served_without_the_props_flag() {
    let (status, _) = send(
        app_with(ServerConfig {
            enable_props_endpoint: false,
            ..Default::default()
        }),
        Method::GET,
        "/props",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn post_props_without_the_flag_answers_the_b10621_diagnostic() {
    let (status, body) = send(
        app_with(ServerConfig {
            enable_props_endpoint: false,
            ..Default::default()
        }),
        Method::POST,
        "/props",
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(body["error"]["code"], 501);
    assert_eq!(
        body["error"]["message"],
        "This server does not support changing global properties. Start it with `--props`"
    );
}

#[tokio::test]
async fn post_props_with_the_flag_acknowledges_like_b10621() {
    let (status, body) = send(
        app_with(ServerConfig {
            enable_props_endpoint: true,
            ..Default::default()
        }),
        Method::POST,
        "/props",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, serde_json::json!({ "success": true }));
}

/// The endpoint toggle report follows the flags.
#[tokio::test]
async fn endpoint_toggles_reflect_the_flags() {
    let (_, body) = send(
        app_with(ServerConfig {
            enable_props_endpoint: true,
            enable_metrics_endpoint: true,
            enable_slots_endpoint: false,
            ..Default::default()
        }),
        Method::GET,
        "/props",
    )
    .await;
    assert_eq!(body["endpoint_props"], true);
    assert_eq!(body["endpoint_metrics"], true);
    assert_eq!(body["endpoint_slots"], false);
}
