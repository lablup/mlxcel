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

use super::*;
use crate::distributed::cluster_auth::ClusterSecret;
use crate::server::batch::BatchObservability;
use crate::server::startup::warmup_model;
use crate::server::{ModelProvider, ServerConfig};

fn role_config(mode: ServingMode) -> ServerConfig {
    ServerConfig {
        serving_mode: mode,
        serving_bind: Some("127.0.0.1:9302".parse().unwrap()),
        decode_peers: vec!["127.0.0.1:9303".parse().unwrap()],
        cluster_auth: Some(Arc::new(ClusterAuth::new(&ClusterSecret::random()))),
        ..ServerConfig::default()
    }
}

fn role_of(config: &ServerConfig) -> Result<Option<ServingRole>, String> {
    role_loop(
        config.serving_mode,
        config.serving_bind,
        &config.decode_peers,
        config.cluster_auth.as_ref(),
    )
    .map(|role_loop| role_loop.map(|role_loop| role_loop.role))
}

/// The provider `start_server` builds, over a directory that holds only
/// `config_json`: its worker fails the load, which no test here waits for.
fn provider(config: &ServerConfig, config_json: &str) -> (tempfile::TempDir, ModelProvider) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), config_json).unwrap();
    let provider = ModelProvider::new_with_server_config(
        dir.path().to_path_buf(),
        None,
        config,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
    )
    .expect("the provider starts before its model loads");
    (dir, provider)
}

#[test]
fn a_complete_role_configuration_starts_its_loop() {
    for (mode, role) in [
        (ServingMode::PrefillOnly, Some(ServingRole::Prefill)),
        (ServingMode::DecodeOnly, Some(ServingRole::Decode)),
        (ServingMode::Hybrid, None),
        (ServingMode::Router, None),
    ] {
        assert_eq!(role_of(&role_config(mode)), Ok(role), "{mode}");
    }
}

/// A role node that falls back to the single-node loop still generates over
/// HTTP, so it must be neither refused nor left without its warmup.
#[test]
fn a_misconfigured_role_starts_no_loop() {
    let complete = || role_config(ServingMode::PrefillOnly);
    let cases = [
        (
            "--serving-bind",
            ServerConfig {
                serving_bind: None,
                ..complete()
            },
        ),
        (
            "cluster secret",
            ServerConfig {
                cluster_auth: None,
                ..complete()
            },
        ),
        (
            "--decode-peers",
            ServerConfig {
                decode_peers: Vec::new(),
                ..complete()
            },
        ),
    ];
    for (missing, config) in cases {
        let reason = role_of(&config).expect_err("a misconfigured role has a reason");
        assert!(reason.contains(missing), "{reason}");
        let (_dir, provider) = provider(&config, r#"{"model_type":"llama"}"#);
        assert_eq!(provider.serving_role(), None, "{missing}");
    }
    // A decode node needs no decode peers.
    let decode = ServerConfig {
        decode_peers: Vec::new(),
        ..role_config(ServingMode::DecodeOnly)
    };
    assert_eq!(role_of(&decode), Ok(Some(ServingRole::Decode)));
}

/// The HTTP listener opens while the model still loads. A role node refuses
/// generation from the start instead of queueing it until the load ends.
#[test]
fn a_role_node_refuses_generation_before_its_model_has_loaded() {
    for (mode, role) in [
        (ServingMode::PrefillOnly, ServingRole::Prefill),
        (ServingMode::DecodeOnly, ServingRole::Decode),
    ] {
        let (_dir, provider) = provider(&role_config(mode), r#"{"model_type":"llama"}"#);
        let refused = warmup_model(&provider).unwrap_err();
        assert_eq!(
            refused.downcast_ref::<ServingRoleError>(),
            Some(&ServingRoleError(role)),
            "{refused:#}"
        );
        // The call every streaming route makes before its SSE headers.
        let refused = provider.reserve_single_stream_queue_slot().err().unwrap();
        assert!(refused.is::<ServingRoleError>(), "{refused:#}");
    }
}

/// The workers without a role loop generate over HTTP under every role.
#[test]
fn a_worker_without_a_role_loop_is_not_refused() {
    let role = || role_config(ServingMode::DecodeOnly);
    let (_dir, diffusion) = provider(&role(), r#"{"model_type":"diffusion_gemma"}"#);
    assert_eq!(diffusion.serving_role(), None);
    let no_batch = ServerConfig {
        no_batch: true,
        ..role()
    };
    let (_dir, no_batch) = provider(&no_batch, r#"{"model_type":"llama"}"#);
    assert_eq!(no_batch.serving_role(), None);
}

/// A large `--shutdown-timeout` must not outlast the join of the worker, which
/// would turn a clean stop into exit code 1.
#[test]
fn the_drain_follows_the_shutdown_timeout_up_to_a_cap() {
    let secs = Duration::from_secs;
    for (role, cap) in [(ServingRole::Prefill, 30), (ServingRole::Decode, 90)] {
        assert_eq!(role.drain(Duration::ZERO), Duration::ZERO);
        assert_eq!(role.drain(secs(7)), secs(7));
        assert_eq!(role.drain(secs(3600)), secs(cap));
    }
}

/// The typed refusal and the text the pump sends map to the same 503.
#[test]
fn a_role_refusal_is_a_503_that_names_the_role_and_the_router() {
    for role in [ServingRole::Prefill, ServingRole::Decode] {
        let typed = anyhow::Error::new(ServingRoleError(role));
        let text = anyhow::anyhow!(ServingRoleError(role).to_string());
        for err in [typed, text] {
            let response = crate::server::routes::generation_error_response(&err);
            assert_eq!(response.status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
            let message = &response.error.message;
            assert!(
                message.contains(&format!("--node-role {}", role.name()))
                    && message.contains("router"),
                "{message}"
            );
        }
    }
    assert_eq!(
        ServingRoleError::message_of(&anyhow::anyhow!("another failure")),
        None
    );
}
