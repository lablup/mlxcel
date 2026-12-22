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

fn role_config(mode: ServingMode) -> ServerConfig {
    ServerConfig {
        serving_mode: mode,
        serving_bind: Some("127.0.0.1:9302".parse().unwrap()),
        decode_peers: vec!["127.0.0.1:9303".parse().unwrap()],
        cluster_auth: Some(Arc::new(ClusterAuth::new(&ClusterSecret::random()))),
        ..ServerConfig::default()
    }
}

#[test]
fn a_complete_role_configuration_starts_its_loop() {
    for (mode, role) in [
        (ServingMode::PrefillOnly, Some(ServingRole::Prefill)),
        (ServingMode::DecodeOnly, Some(ServingRole::Decode)),
        (ServingMode::Hybrid, None),
        (ServingMode::Router, None),
    ] {
        assert_eq!(configured_role(&role_config(mode)), role, "{mode}");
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
        assert_eq!(configured_role(&config), None, "{missing}");
        let reason = role_loop(
            config.serving_mode,
            config.serving_bind,
            &config.decode_peers,
            config.cluster_auth.as_ref(),
        )
        .err()
        .expect("a misconfigured role has a reason");
        assert!(reason.contains(missing), "{reason}");
    }
    // A decode node needs no decode peers, and `--no-batch` has no role loop.
    let decode = ServerConfig {
        decode_peers: Vec::new(),
        ..role_config(ServingMode::DecodeOnly)
    };
    assert_eq!(configured_role(&decode), Some(ServingRole::Decode));
    let no_batch = ServerConfig {
        no_batch: true,
        ..decode
    };
    assert_eq!(configured_role(&no_batch), None);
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
