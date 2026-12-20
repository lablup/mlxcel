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

//! End-to-end test for the per-request `cache_salt` (issue #4106).
//!
//! Boots a real `mlxcel-server` and checks, through `cached_tokens` and the
//! `/v1/cache/stats` hit counter, that a cached prompt prefix is reused only
//! under the salt it was stored with, that unsalted traffic keeps sharing
//! among itself, that every inference endpoint accepts the field and refuses
//! a malformed one with a 400, that `--no-prompt-cache` still disables reuse,
//! and that the salt never reaches the server log, even with
//! `MLXCEL_APC_TRACE=1` and debug logging on.
//!
//! `#[ignore]`d because it needs the `mlxcel-server` binary and a local
//! `qwen3-0.6b-4bit` checkout:
//!
//! ```text
//! cargo test --test prompt_cache_salt_e2e --release -- --ignored --nocapture --test-threads=1
//! ```

mod common;

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use common::{repo_binary_path, repo_model_dir};
use serde_json::{Value, json};

const QWEN3_MODEL: &str = "qwen3-0.6b-4bit";
const ALIAS: &str = "qwen3-salt-e2e";
const SALT_A: &str = "tenant-a-4106-secret";
const SALT_B: &str = "tenant-b-4106-secret";
const SALT_C: &str = "tenant-c-4106-secret";
const SALT_D: &str = "tenant-d-4106-secret";
const SALT_NESTED: &str = "tenant-nested-4106-secret";

struct Server {
    child: Child,
    base_url: String,
    log: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn reserve_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

/// Start the server, or `None` (with a note) when the model or binary is
/// missing or the server never becomes healthy on this host.
async fn start(client: &reqwest::Client, extra_args: &[&str], tag: &str) -> Option<Server> {
    let model_dir = repo_model_dir(QWEN3_MODEL);
    let binary = repo_binary_path("mlxcel-server");
    if !model_dir.exists() || !binary.exists() {
        eprintln!(
            "Skipping: need {} and {}",
            model_dir.display(),
            binary.display()
        );
        return None;
    }
    let port = reserve_port().to_string();
    let log =
        std::env::temp_dir().join(format!("mlxcel-salt-e2e-{tag}-{}.log", std::process::id()));
    let log_file = std::fs::File::create(&log).expect("create server log");
    let model = model_dir.to_string_lossy().to_string();
    let mut args = vec![
        "--model",
        &model,
        "--alias",
        ALIAS,
        "--host",
        "127.0.0.1",
        "--port",
        &port,
        "--parallel",
        "1",
        "--batch-size",
        "1",
        "--no-warmup",
        "--prompt-cache-capacity-bytes",
        "268435456",
        "--prompt-cache-max-entries",
        "32",
        "--prompt-cache-min-prefix",
        "4",
    ];
    args.extend_from_slice(extra_args);
    let child = Command::new(binary)
        .args(&args)
        .env("MLXCEL_APC_TRACE", "1")
        .env("RUST_LOG", "debug")
        .env_remove("APC_ENABLED")
        .env_remove("APC_BLOCK_SIZE")
        .stdout(log_file.try_clone().expect("clone log handle"))
        .stderr(log_file)
        .spawn()
        .expect("spawn mlxcel-server");
    let server = Server {
        child,
        base_url: format!("http://127.0.0.1:{port}"),
        log,
    };
    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline {
        if let Ok(resp) = client
            .get(format!("{}/health", server.base_url))
            .send()
            .await
            && resp.status().is_success()
        {
            return Some(server);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    eprintln!("Skipping: mlxcel-server did not become healthy ({tag})");
    None
}

/// A system prompt long enough to span several APC blocks.
fn system_prompt() -> String {
    "You are a careful assistant for a shared engine test. ".repeat(12)
}

fn with_salt(mut body: Value, salt: Option<Value>) -> Value {
    if let Some(salt) = salt {
        body["cache_salt"] = salt;
    }
    body
}

fn chat_body(salt: Option<Value>) -> Value {
    with_salt(
        json!({
            "model": ALIAS,
            "messages": [
                {"role": "system", "content": system_prompt()},
                {"role": "user", "content": "Name one prime number."},
            ],
            "max_tokens": 4,
            "temperature": 0.0,
        }),
        salt,
    )
}

async fn post(client: &reqwest::Client, server: &Server, path: &str, body: &Value) -> (u16, Value) {
    let resp = client
        .post(format!("{}{path}", server.base_url))
        .json(body)
        .send()
        .await
        .expect("send request");
    let status = resp.status().as_u16();
    let value = resp.json().await.unwrap_or(Value::Null);
    (status, value)
}

/// `cached_tokens` of one chat request under `salt` (0 when absent).
async fn cached(client: &reqwest::Client, server: &Server, salt: Option<&str>) -> u64 {
    let (status, value) = post(
        client,
        server,
        "/v1/chat/completions",
        &chat_body(salt.map(|s| json!(s))),
    )
    .await;
    assert_eq!(status, 200, "chat failed: {value}");
    value["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0)
}

async fn stats_hits(client: &reqwest::Client, server: &Server) -> u64 {
    let resp = client
        .get(format!("{}/v1/cache/stats", server.base_url))
        .send()
        .await
        .expect("cache stats");
    let value: Value = resp.json().await.expect("cache stats JSON");
    value["hits"].as_u64().unwrap_or(0)
}

#[tokio::test]
#[ignore = "requires local model weights (qwen3-0.6b-4bit) and the mlxcel-server binary"]
async fn cache_salt_partitions_prefix_reuse() {
    let client = mlxcel::http_tls::client_builder()
        .timeout(Duration::from_secs(120))
        .build()
        .expect("client");
    let Some(server) = start(&client, &["--prompt-cache-enabled=true"], "on").await else {
        return;
    };

    // Same salt: the second request reuses the first one's prefix.
    assert_eq!(
        cached(&client, &server, Some(SALT_A)).await,
        0,
        "cold under A"
    );
    let hits_before = stats_hits(&client, &server).await;
    assert!(
        cached(&client, &server, Some(SALT_A)).await > 0,
        "same salt must hit"
    );
    assert_eq!(stats_hits(&client, &server).await, hits_before + 1);

    // Another salt and no salt share nothing with A, the first block included.
    let hits_before = stats_hits(&client, &server).await;
    assert_eq!(
        cached(&client, &server, Some(SALT_B)).await,
        0,
        "another salt must miss"
    );
    assert_eq!(
        cached(&client, &server, None).await,
        0,
        "unsalted must not hit a salted prefix"
    );
    assert_eq!(
        stats_hits(&client, &server).await,
        hits_before,
        "no hit was counted"
    );

    // Unsalted traffic still shares among itself, and "" means unsalted.
    assert!(
        cached(&client, &server, None).await > 0,
        "unsalted reuse is unchanged"
    );
    assert!(
        cached(&client, &server, Some("")).await > 0,
        "an empty salt is no salt"
    );

    // A nested `extra_body.cache_salt` is the same salt as the root field.
    let mut nested = chat_body(None);
    nested["extra_body"] = json!({ "cache_salt": SALT_NESTED });
    let (status, value) = post(&client, &server, "/v1/chat/completions", &nested).await;
    assert_eq!(status, 200, "nested salt refused: {value}");
    assert!(
        cached(&client, &server, Some(SALT_NESTED)).await > 0,
        "the root spelling must hit what the nested spelling stored"
    );

    // `/v1/completions` builds its own context; check it the same way.
    let raw = |salt: Option<&str>| {
        with_salt(
            json!({"model": ALIAS, "prompt": system_prompt(), "max_tokens": 2, "temperature": 0.0}),
            salt.map(|s| json!(s)),
        )
    };
    let completion_hits = |salt: Option<&'static str>| {
        let client = &client;
        let server = &server;
        let body = raw(salt);
        async move {
            let before = stats_hits(client, server).await;
            let (status, value) = post(client, server, "/v1/completions", &body).await;
            assert_eq!(status, 200, "completion failed: {value}");
            stats_hits(client, server).await - before
        }
    };
    assert_eq!(completion_hits(None).await, 0, "first raw prompt is cold");
    assert_eq!(
        completion_hits(Some(SALT_C)).await,
        0,
        "a salted completion must not reuse the unsalted one"
    );
    assert_eq!(completion_hits(Some(SALT_C)).await, 1, "same salt must hit");
    assert_eq!(
        completion_hits(Some(SALT_D)).await,
        0,
        "another salt must miss"
    );
    assert_eq!(
        completion_hits(None).await,
        1,
        "unsalted reuse is unchanged"
    );

    // Every inference endpoint accepts the field.
    let responses = with_salt(
        json!({"model": ALIAS, "input": "Name one prime number.", "max_output_tokens": 4}),
        Some(json!(SALT_A)),
    );
    let messages = with_salt(
        json!({"model": ALIAS, "max_tokens": 4,
               "messages": [{"role": "user", "content": "Name one prime number."}]}),
        Some(json!(SALT_A)),
    );
    let endpoints = [
        ("/v1/chat/completions", chat_body(Some(json!(SALT_A)))),
        ("/v1/completions", raw(Some(SALT_A))),
        ("/v1/responses", responses),
        ("/v1/messages", messages),
        (
            "/completion",
            with_salt(
                json!({"prompt": "Name one prime number.", "n_predict": 2}),
                Some(json!(SALT_A)),
            ),
        ),
    ];
    for (path, body) in &endpoints {
        let (status, value) = post(&client, &server, path, body).await;
        assert_eq!(status, 200, "{path} refused a valid salt: {value}");
        assert!(
            !value.to_string().contains(SALT_A),
            "{path} echoed the salt"
        );
    }

    // A non-string or over-long salt is a 400 everywhere, and the error does
    // not quote the value.
    let overlong = "z".repeat(257);
    for bad in [json!(42), json!(overlong)] {
        for (path, body) in &endpoints {
            let mut body = body.clone();
            body["cache_salt"] = bad.clone();
            let (status, value) = post(&client, &server, path, &body).await;
            assert_eq!(status, 400, "{path} on a malformed salt: {value}");
            assert!(
                !value.to_string().contains("zzzz"),
                "{path} echoed the salt"
            );
        }
    }
    let mut nested = chat_body(None);
    nested["extra_body"] = json!({"cache_salt": 7});
    let (status, _) = post(&client, &server, "/v1/chat/completions", &nested).await;
    assert_eq!(status, 400, "nested malformed salt must be refused");

    // The salt never reached the log, which did record debug lines and the
    // APC trace, so the scan covers the verbose paths.
    let log = std::fs::read_to_string(&server.log).unwrap_or_default();
    assert!(log.contains("DEBUG"), "debug logging was not active");
    assert!(log.contains("apc_event"), "MLXCEL_APC_TRACE was not active");
    for salt in [SALT_A, SALT_B, SALT_C, SALT_D, SALT_NESTED] {
        assert!(
            !log.contains(salt),
            "salt {salt} leaked into the server log"
        );
    }
    let _ = std::fs::remove_file(&server.log);
}

#[tokio::test]
#[ignore = "requires local model weights (qwen3-0.6b-4bit) and the mlxcel-server binary"]
async fn no_prompt_cache_disables_reuse_regardless_of_salt() {
    let client = mlxcel::http_tls::client_builder()
        .timeout(Duration::from_secs(120))
        .build()
        .expect("client");
    let Some(server) = start(&client, &["--no-prompt-cache"], "off").await else {
        return;
    };
    for _ in 0..2 {
        assert_eq!(cached(&client, &server, Some(SALT_A)).await, 0);
        assert_eq!(cached(&client, &server, None).await, 0);
    }
    let _ = std::fs::remove_file(&server.log);
}

/// A nested `extra_body.cache_salt` is the same salt as the root field on every
/// endpoint (native `/completion` included), not only Chat: a nested salt that was silently ignored would put
/// that tenant in the shared unsalted pool. One precedence rule applies
/// everywhere: a non-empty root salt wins over a nested one.
#[tokio::test]
#[ignore = "requires local model weights (qwen3-0.6b-4bit) and the mlxcel-server binary"]
async fn nested_cache_salt_matches_root_on_every_endpoint() {
    let client = mlxcel::http_tls::client_builder()
        .timeout(Duration::from_secs(120))
        .build()
        .expect("client");
    let Some(server) = start(&client, &["--prompt-cache-enabled=true"], "nested").await else {
        return;
    };
    // Each endpoint gets its own pair of salts and its own question, so no
    // endpoint can hit what another stored.
    let cases: [(&str, &str, &str, fn(&str) -> Value); 5] = [
        (
            "/v1/chat/completions",
            "nested-chat-4106-secret",
            "other-chat-4106-secret",
            |q| {
                json!({"model": ALIAS, "max_tokens": 4, "temperature": 0.0,
                   "messages": [{"role": "system", "content": system_prompt()},
                                {"role": "user", "content": q}]})
            },
        ),
        (
            "/v1/completions",
            "nested-cmpl-4106-secret",
            "other-cmpl-4106-secret",
            |q| {
                json!({"model": ALIAS, "max_tokens": 2, "temperature": 0.0,
                   "prompt": format!("{}{q}", system_prompt())})
            },
        ),
        (
            "/v1/responses",
            "nested-resp-4106-secret",
            "other-resp-4106-secret",
            |q| {
                json!({"model": ALIAS, "max_output_tokens": 4, "temperature": 0.0,
                   "instructions": system_prompt(), "input": q})
            },
        ),
        (
            "/v1/messages",
            "nested-msgs-4106-secret",
            "other-msgs-4106-secret",
            |q| {
                json!({"model": ALIAS, "max_tokens": 4, "temperature": 0.0,
                   "system": system_prompt(),
                   "messages": [{"role": "user", "content": q}]})
            },
        ),
        (
            "/completion",
            "nested-native-4106-secret",
            "other-native-4106-secret",
            |q| {
                json!({"n_predict": 2, "temperature": 0.0,
                       "prompt": format!("{}{q}", system_prompt())})
            },
        ),
    ];
    for (path, salt, other, build) in cases {
        let question = format!("Name one prime number for {path}.");
        let hits = |body: Value| {
            let client = &client;
            let server = &server;
            async move {
                let before = stats_hits(client, server).await;
                let (status, value) = post(client, server, path, &body).await;
                assert_eq!(status, 200, "{path} failed: {value}");
                stats_hits(client, server).await - before
            }
        };
        let nested = |nested_salt: Value, root: Option<&str>| {
            let mut body = build(&question);
            body["extra_body"] = json!({ "cache_salt": nested_salt });
            if let Some(root) = root {
                body["cache_salt"] = json!(root);
            }
            body
        };
        // An unsalted copy of the prompt is stored first, so the nested
        // request below would hit it if its salt were dropped. Its own hit
        // count is not asserted: the chat-shaped endpoints share a system
        // prompt, so it may reuse an earlier endpoint's unsalted prefix.
        hits(build(&question)).await;
        assert_eq!(
            hits(nested(json!(salt), None)).await,
            0,
            "{path}: a nested salt must not reuse the unsalted prefix"
        );
        assert_eq!(
            hits(with_salt(build(&question), Some(json!(salt)))).await,
            1,
            "{path}: the root spelling must hit what the nested spelling stored"
        );
        assert_eq!(
            hits(nested(json!(other), Some(salt))).await,
            1,
            "{path}: a non-empty root salt wins over the nested one"
        );
        assert_eq!(
            hits(nested(json!(other), None)).await,
            0,
            "{path}: another nested salt must miss"
        );
        let (status, value) = post(&client, &server, path, &nested(json!(7), None)).await;
        assert_eq!(
            status, 400,
            "{path}: a malformed nested salt must be refused: {value}"
        );
        let (status, value) = post(
            &client,
            &server,
            path,
            &nested(json!("y".repeat(257)), None),
        )
        .await;
        assert_eq!(
            status, 400,
            "{path}: an over-long nested salt must be refused"
        );
        assert!(
            !value.to_string().contains("yyyy"),
            "{path} echoed the salt"
        );
    }
    let log = std::fs::read_to_string(&server.log).unwrap_or_default();
    assert!(
        !log.contains("4106-secret"),
        "a nested salt leaked into the server log"
    );
    let _ = std::fs::remove_file(&server.log);
}
