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

//! Connection pooling with automatic reconnection for persistent TCP streams.
//!
//! Each peer address maintains up to [`PoolConfig::max_connections_per_peer`]
//! idle connections. When a connection fails, the pool transparently retries
//! with exponential backoff.
//!
//! Pooled connections are [`ProtectedStream`]s, not bare sockets: with
//! cluster authentication each one carries the frame keys and sequence
//! numbers the connect-time handshake derived for it (#2656), so a frame sent
//! on a reused connection continues that connection's sequence. A send that
//! fails or is cancelled drops its connection instead of releasing it, so a
//! half-written frame never leaves a pooled connection out of sequence; the
//! checked-out connection is a [`PooledStream`] guard whose drop gives the
//! peer's active slot back, so neither path leaks the count (#2712).
//!
//! An idle connection is reused only when it is really idle
//! ([`super::tcp_frame::IdleProbe::Idle`]): one the peer closed, or one with
//! unread input (an outbound connection has no legitimate pending input,
//! since RPC responses are consumed by the call that made the request), is
//! dropped and a fresh one opened. A handshake that ends in the typed
//! at-capacity verdict is retried with the same backoff as a refused
//! connect; every other handshake failure is terminal.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::net::TcpStream;
use tokio::sync::Mutex;

use super::cluster_auth::ClusterAuth;
use super::cluster_handshake::{ServerAtCapacity, client_handshake};
use super::frame_protection::FrameSuite;
use super::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed, handshake_warn_class};
use super::tcp_frame::{IdleProbe, ProtectedStream};

/// Configuration for the connection pool.
#[derive(Debug, Clone)]
pub struct PoolConfig {
    /// Maximum idle connections per peer.
    pub max_connections_per_peer: usize,
    /// Timeout for establishing a new connection.
    pub connect_timeout: Duration,
    /// Initial delay before the first reconnection attempt.
    pub reconnect_base_delay: Duration,
    /// Maximum delay between reconnection attempts.
    pub reconnect_max_delay: Duration,
    /// Maximum number of reconnection attempts before giving up.
    pub max_reconnect_attempts: u32,
    /// Enable TCP_NODELAY (disable Nagle's algorithm) for lower latency.
    pub tcp_nodelay: bool,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            max_connections_per_peer: 4,
            connect_timeout: Duration::from_secs(5),
            reconnect_base_delay: Duration::from_millis(100),
            reconnect_max_delay: Duration::from_secs(10),
            max_reconnect_attempts: 5,
            tcp_nodelay: true,
        }
    }
}

impl PoolConfig {
    /// The disaggregated router's profile (#2712). A refused connect to a
    /// prefill or decode node is the router's failover signal, so it is
    /// retried only twice from a 50 ms base delay (at most 150 ms of backoff
    /// instead of the default's 3.1 s) and a connect gets 2 s. The other
    /// fields keep their defaults.
    pub fn router() -> Self {
        Self {
            max_reconnect_attempts: 2,
            reconnect_base_delay: Duration::from_millis(50),
            connect_timeout: Duration::from_secs(2),
            ..Self::default()
        }
    }
}

/// A pool of TCP connections to a single peer.
struct PeerPool {
    /// Idle connections ready for reuse, each with its codec state.
    idle: Vec<ProtectedStream>,
    /// Number of connections currently checked out, shared with the
    /// [`PooledStream`] guards so a dropped guard decrements it.
    active: Arc<AtomicUsize>,
}

impl PeerPool {
    fn new() -> Self {
        Self {
            idle: Vec::new(),
            active: Arc::new(AtomicUsize::new(0)),
        }
    }
}

/// A connection checked out of a [`ConnectionPool`].
///
/// Dereferences to the [`ProtectedStream`]. Dropping it, whether after a
/// write error or because the future holding it was cancelled, gives the
/// peer's active slot back; only [`ConnectionPool::release`] returns the
/// connection itself for reuse. An explicit discard on the error paths
/// alone would miss cancellation.
pub struct PooledStream {
    stream: Option<ProtectedStream>,
    active: Arc<AtomicUsize>,
}

impl PooledStream {
    fn checkout(stream: ProtectedStream, active: &Arc<AtomicUsize>) -> Self {
        active.fetch_add(1, Ordering::SeqCst);
        Self {
            stream: Some(stream),
            active: Arc::clone(active),
        }
    }

    /// Take the connection out of the guard; the guard's drop still gives
    /// the active slot back.
    fn into_inner(mut self) -> ProtectedStream {
        self.stream
            .take()
            .expect("a pooled stream is taken out of its guard at most once")
    }
}

impl Deref for PooledStream {
    type Target = ProtectedStream;

    fn deref(&self) -> &ProtectedStream {
        self.stream
            .as_ref()
            .expect("a pooled stream holds its connection until it is taken")
    }
}

impl DerefMut for PooledStream {
    fn deref_mut(&mut self) -> &mut ProtectedStream {
        self.stream
            .as_mut()
            .expect("a pooled stream holds its connection until it is taken")
    }
}

impl Drop for PooledStream {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Cluster authentication the pool runs on every new outbound connection.
struct PoolAuth {
    auth: Arc<ClusterAuth>,
    /// This transport's listener address, advertised to the accept side as
    /// the identity it should report for frames we send.
    local_identity: String,
    /// Per-frame protection suite announced in the handshake and used on
    /// every pooled connection.
    suite: FrameSuite,
}

/// Thread-safe connection pool managing TCP connections to multiple peers.
///
/// Used by [`super::tcp_transport::TcpTransport`] to maintain persistent
/// connections with automatic reconnection. When built with
/// [`ConnectionPool::with_auth`], every freshly opened connection runs the
/// connect-side cluster handshake before it is handed out, so pooled
/// connections are authenticated exactly once, at connect time, and every
/// frame on them is protected with the keys that handshake derived.
pub struct ConnectionPool {
    config: PoolConfig,
    pools: Arc<Mutex<HashMap<String, PeerPool>>>,
    auth: Option<PoolAuth>,
}

impl ConnectionPool {
    /// Create a new connection pool with the given configuration and no
    /// cluster authentication (single-node and disaggregated defaults).
    pub fn new(config: PoolConfig) -> Self {
        Self {
            config,
            pools: Arc::new(Mutex::new(HashMap::new())),
            auth: None,
        }
    }

    /// Create a pool that authenticates every new connection with the
    /// cluster secret, advertising `local_identity` (this transport's
    /// listener address) to the peer, and protects its frames with `suite`.
    pub fn with_auth(
        config: PoolConfig,
        auth: Option<Arc<ClusterAuth>>,
        local_identity: impl Into<String>,
        suite: FrameSuite,
    ) -> Self {
        let local_identity = local_identity.into();
        Self {
            config,
            pools: Arc::new(Mutex::new(HashMap::new())),
            auth: auth.map(|auth| PoolAuth {
                auth,
                local_identity,
                suite,
            }),
        }
    }

    /// Acquire a connection to the given peer address.
    ///
    /// Tries to reuse an idle connection first; if none are available, opens
    /// a new one. On connection failure, retries with exponential backoff.
    /// The returned guard gives the active slot back when dropped; pass it
    /// to [`Self::release`] to return the connection for reuse.
    pub async fn acquire(&self, peer: &str) -> Result<PooledStream> {
        // Try to reuse an idle connection.
        {
            let mut pools = self.pools.lock().await;
            if let Some(pool) = pools.get_mut(peer) {
                while let Some(stream) = pool.idle.pop() {
                    // A peer that exited leaves the idle socket in CLOSE_WAIT:
                    // `peer_addr` still succeeds and so does the first write,
                    // so only a non-consuming peek tells a live connection
                    // from a dead one (#2695). Reusing a dead one would
                    // swallow the caller's frame without an error, and the
                    // caller (the disaggregated router) would never fail
                    // over. Unread input on an idle outbound connection is
                    // never legitimate (#2712): a FIN may follow it, and the
                    // bytes would desynchronize the next read, so such a
                    // connection is dropped too.
                    match stream.probe_idle() {
                        IdleProbe::Idle => {
                            return Ok(PooledStream::checkout(stream, &pool.active));
                        }
                        IdleProbe::PendingData => tracing::debug!(
                            "Dropping idle connection to {peer}: it has unread input"
                        ),
                        IdleProbe::Closed => tracing::debug!(
                            "Dropping idle connection to {peer}: the peer closed it"
                        ),
                    }
                }
            }
        }

        // No idle connection available; open a new one with retries.
        let stream = self.connect_with_retry(peer).await?;

        let mut pools = self.pools.lock().await;
        let pool = pools.entry(peer.to_string()).or_insert_with(PeerPool::new);
        Ok(PooledStream::checkout(stream, &pool.active))
    }

    /// Return a connection to the pool for reuse.
    ///
    /// If the pool for this peer is already at capacity, the connection is
    /// dropped instead. The guard's drop gives the active slot back either
    /// way.
    pub async fn release(&self, peer: &str, stream: PooledStream) {
        let stream = stream.into_inner();
        let mut pools = self.pools.lock().await;
        if let Some(pool) = pools.get_mut(peer)
            && pool.idle.len() < self.config.max_connections_per_peer
        {
            pool.idle.push(stream);
        }
        // else: drop the stream (over capacity, or the pool was shut down)
    }

    /// Open a new TCP connection with exponential-backoff retry.
    async fn connect_with_retry(&self, peer: &str) -> Result<ProtectedStream> {
        let mut delay = self.config.reconnect_base_delay;

        for attempt in 0..=self.config.max_reconnect_attempts {
            // Drawn once per attempt so the logged delay is the slept delay.
            let retry_delay = jittered(delay);
            match tokio::time::timeout(self.config.connect_timeout, TcpStream::connect(peer)).await
            {
                Ok(Ok(mut stream)) => {
                    super::tcp_transport::enable_keepalive(&stream);
                    if self.config.tcp_nodelay {
                        let _ = stream.set_nodelay(true);
                    }
                    let stream = match &self.auth {
                        // A rejection (wrong secret, identity or suite) is
                        // terminal and not retried: it never becomes right
                        // on retry, so the backoff budget is not burned on
                        // it. The typed at-capacity verdict is transient and
                        // treated like a refused connect (#2712): the peer
                        // may free a slot within the budget, so it is
                        // retried with the same backoff and returned, type
                        // preserved in the chain, only once the budget is
                        // spent.
                        Some(pool_auth) => match client_handshake(
                            &mut stream,
                            &pool_auth.auth,
                            &pool_auth.local_identity,
                            pool_auth.suite,
                        )
                        .await
                        {
                            Ok(keys) => Some(ProtectedStream::protected(stream, keys)),
                            Err(err) => {
                                let at_capacity = err.chain().any(|cause| {
                                    cause.downcast_ref::<ServerAtCapacity>().is_some()
                                });
                                let class = if at_capacity {
                                    HandshakeWarnClass::AtCapacity
                                } else {
                                    handshake_warn_class(&err)
                                };
                                if handshake_warn_allowed(class) {
                                    tracing::warn!(
                                        "Cluster handshake with peer {peer} failed: {err}"
                                    );
                                } else {
                                    tracing::debug!(
                                        "Cluster handshake with peer {peer} failed: {err}"
                                    );
                                }
                                if !at_capacity || attempt == self.config.max_reconnect_attempts {
                                    return Err(err).with_context(|| {
                                        format!("cluster handshake with {peer} failed")
                                    });
                                }
                                tracing::debug!(
                                    "Peer {peer} is at capacity (attempt {}/{}); retrying in {retry_delay:?}",
                                    attempt + 1,
                                    self.config.max_reconnect_attempts + 1
                                );
                                None
                            }
                        },
                        None => Some(ProtectedStream::plain(stream)),
                    };
                    if let Some(stream) = stream {
                        if attempt == 0 {
                            tracing::info!("Connected to peer {peer}");
                        } else {
                            tracing::info!(
                                "Reconnected to peer {peer} after {} attempts",
                                attempt + 1
                            );
                        }
                        return Ok(stream);
                    }
                }
                Ok(Err(e)) => {
                    if attempt == self.config.max_reconnect_attempts {
                        return Err(e).context(format!(
                            "failed to connect to {peer} after {} attempts",
                            attempt + 1
                        ));
                    }
                    tracing::warn!(
                        "Connection to {peer} failed (attempt {}/{}): {e}",
                        attempt + 1,
                        self.config.max_reconnect_attempts + 1
                    );
                }
                Err(_) => {
                    if attempt == self.config.max_reconnect_attempts {
                        anyhow::bail!(
                            "connection to {peer} timed out after {} attempts",
                            attempt + 1
                        );
                    }
                    tracing::warn!(
                        "Connection to {peer} timed out (attempt {}/{})",
                        attempt + 1,
                        self.config.max_reconnect_attempts + 1
                    );
                }
            }

            tokio::time::sleep(retry_delay).await;
            delay = (delay * 2).min(self.config.reconnect_max_delay);
        }

        anyhow::bail!("exhausted reconnection attempts to {peer}")
    }

    /// Close all connections in the pool and clear state.
    pub async fn shutdown(&self) {
        let mut pools = self.pools.lock().await;
        pools.clear();
    }

    /// Return a snapshot of pool statistics.
    pub async fn stats(&self) -> PoolStats {
        let pools = self.pools.lock().await;
        let mut total_idle = 0;
        let mut total_active = 0;
        let peer_count = pools.len();
        for pool in pools.values() {
            total_idle += pool.idle.len();
            total_active += pool.active.load(Ordering::SeqCst);
        }
        PoolStats {
            peer_count,
            total_idle,
            total_active,
        }
    }
}

/// A uniform random duration in `[delay / 2, delay]`, so clients refused
/// together (a full peer, a restart) do not retry in lockstep (#2726). Falls
/// back to `delay` if the system RNG fails.
fn jittered(delay: Duration) -> Duration {
    use ring::rand::{SecureRandom, SystemRandom};

    let floor = delay / 2;
    let span = (delay - floor).as_nanos();
    let mut bytes = [0u8; 8];
    if SystemRandom::new().fill(&mut bytes).is_err() {
        return delay;
    }
    let offset = u128::from(u64::from_be_bytes(bytes)) % (span + 1);
    floor + Duration::from_nanos(u64::try_from(offset).unwrap_or(u64::MAX))
}

/// Snapshot of connection pool statistics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolStats {
    /// Number of distinct peers in the pool.
    pub peer_count: usize,
    /// Total idle connections across all peers.
    pub total_idle: usize,
    /// Total active (checked-out) connections across all peers.
    pub total_active: usize,
}

#[cfg(test)]
#[path = "connection_pool_tests.rs"]
mod tests;
