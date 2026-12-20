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

//! Bounded loopback HTTP fixtures for the downloader tests (issue #4156).
//!
//! A test that serves canned responses and then joins the server thread must
//! not wait forever when the client gives up early: a blocking `accept()` for
//! a request that never comes once held a `cargo test` run at 0% CPU for 50
//! minutes. Every wait here ends at a deadline and becomes a test failure that
//! says which request never arrived.

use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::test_support::env_lock::env_lock;

use super::EXTRA_CA_CERTS_ENV;

/// How long a canned server waits for each expected request, and for each
/// read and write on an accepted connection. Longer than the downloader
/// client's 10 s connect timeout, so a slow but live client is not cut off on
/// a loaded machine, and finite, so a client that stopped early fails the test.
pub(super) const REQUEST_DEADLINE: Duration = Duration::from_secs(30);

const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Environment the downloader's HTTP client reads when it is built: the extra
/// trust anchors and the proxy variables reqwest honours.
const CLIENT_ENV_KEYS: [&str; 9] = [
    EXTRA_CA_CERTS_ENV,
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
];

/// Accept one connection on `listener`, or fail once `deadline` has passed.
///
/// The returned stream is blocking, with `deadline` as its read and write
/// timeout.
pub(super) fn accept_within(
    listener: &TcpListener,
    deadline: Duration,
) -> Result<TcpStream, String> {
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("cannot make the listener nonblocking: {e}"))?;
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                // BSD-derived stacks, macOS included, give the accepted socket
                // the listener's O_NONBLOCK flag.
                stream
                    .set_nonblocking(false)
                    .and_then(|()| stream.set_read_timeout(Some(deadline)))
                    .and_then(|()| stream.set_write_timeout(Some(deadline)))
                    .map_err(|e| format!("cannot configure the accepted connection: {e}"))?;
                return Ok(stream);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if start.elapsed() >= deadline {
                    return Err(format!("no client connected within {deadline:?}"));
                }
                std::thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("accept failed: {e}")),
        }
    }
}

/// A loopback server answering a fixed list of requests; see [`serve_responses`].
pub(super) struct CannedServer {
    handle: JoinHandle<Result<Vec<String>, String>>,
}

impl CannedServer {
    /// Wait for the server thread and return the request heads it saw, or an
    /// error naming the request that did not arrive before the deadline.
    pub(super) fn join(self) -> Result<Vec<String>, String> {
        self.handle.join().unwrap_or_else(|panic| {
            let message = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Err(format!("canned server thread panicked: {message}"))
        })
    }
}

/// Serve `responses` (status line, body) one per connection on loopback,
/// waiting at most [`REQUEST_DEADLINE`] for each request.
pub(super) fn serve_responses(responses: Vec<(&'static str, Vec<u8>)>) -> (String, CannedServer) {
    serve_responses_within(responses, REQUEST_DEADLINE)
}

/// [`serve_responses`] with an explicit per-request deadline.
pub(super) fn serve_responses_within(
    responses: Vec<(&'static str, Vec<u8>)>,
    deadline: Duration,
) -> (String, CannedServer) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("listener");
    let endpoint = format!("http://{}", listener.local_addr().expect("addr"));
    let handle = std::thread::spawn(move || {
        let total = responses.len();
        let mut requests = Vec::with_capacity(total);
        for (index, (status, body)) in responses.into_iter().enumerate() {
            let missed = |reason: String| {
                format!(
                    "request {} of {total} never completed: {reason}; the client stopped \
                     before sending every request the test expects (seen: {requests:?})",
                    index + 1
                )
            };
            let mut stream = accept_within(&listener, deadline).map_err(missed)?;
            let mut buf = [0u8; 4096];
            let n = stream
                .read(&mut buf)
                .map_err(|e| missed(format!("reading the request failed: {e}")))?;
            let head = String::from_utf8_lossy(&buf[..n]).into_owned();
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .and_then(|()| stream.write_all(&body))
            .map_err(|e| missed(format!("writing the response failed: {e}")))?;
            requests.push(head);
        }
        Ok(requests)
    });
    (endpoint, CannedServer { handle })
}

/// Holds the crate-wide env lock with the HTTP client's inputs cleared, and
/// restores them on drop.
///
/// Building the downloader client reads [`EXTRA_CA_CERTS_ENV`], which other
/// tests point at missing or malformed bundles under the same lock. A test that
/// builds a client without the lock can see one of those values and fail
/// before sending a request (the cause of issue #4156); a proxy variable in the
/// operator's shell can send a loopback request elsewhere.
pub(super) struct ClientEnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl ClientEnvGuard {
    pub(super) fn acquire() -> Self {
        let lock = env_lock();
        let saved = CLIENT_ENV_KEYS
            .iter()
            .map(|&key| (key, std::env::var(key).ok()))
            .collect();
        for key in CLIENT_ENV_KEYS {
            // SAFETY: serialized via the crate-wide ENV_LOCK held in `lock`.
            unsafe { std::env::remove_var(key) };
        }
        Self { saved, _lock: lock }
    }
}

impl Drop for ClientEnvGuard {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: the ENV_LOCK guard is a field, dropped after this body.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// A client that never connects fails the helper within its deadline instead
/// of blocking the joining test forever.
#[test]
fn serve_responses_fails_within_its_deadline_when_no_client_connects() {
    let deadline = Duration::from_millis(200);
    let (_endpoint, server) = serve_responses_within(vec![("200 OK", Vec::new())], deadline);
    let start = Instant::now();
    let err = server.join().expect_err("no request was sent");
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "join took {elapsed:?} for a {deadline:?} deadline"
    );
    assert!(err.contains("request 1 of 1 never completed"), "{err}");
    assert!(err.contains("no client connected within"), "{err}");
}

/// A client that stops after the first of two expected requests fails the
/// helper, and the failure names the missing request.
#[test]
fn serve_responses_names_the_request_a_client_skipped() {
    let (endpoint, server) = serve_responses_within(
        vec![("200 OK", b"one".to_vec()), ("200 OK", b"two".to_vec())],
        Duration::from_millis(200),
    );
    let addr = endpoint.trim_start_matches("http://");
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .write_all(b"GET /first HTTP/1.1\r\nHost: x\r\n\r\n")
        .expect("request");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("response");
    assert!(response.ends_with("one"), "{response}");

    let err = server.join().expect_err("second request was never sent");
    assert!(err.contains("request 2 of 2 never completed"), "{err}");
    assert!(err.contains("GET /first"), "{err}");
}
