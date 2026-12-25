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
//! A node answers every peer at the address that the peer claims, so one host
//! could make it open connections to any number of ports (#4386). An idle
//! connection therefore ends after [`PoolConfig::idle_timeout`], and the idle ones
//! are limited per source and in total.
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
use std::net::SocketAddr;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tokio::time::Instant;

use super::cluster_auth::ClusterAuth;
use super::cluster_handshake::{ServerAtCapacity, client_handshake};
use super::frame_protection::FrameSuite;
use super::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed, handshake_warn_class};
use super::peer_text::loggable_peer_text;
use super::pending_handshakes::{source_key, source_share};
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
    /// How long an idle connection is kept (#4386).
    pub idle_timeout: Duration,
    /// Maximum idle connections in total. Those to one source, an IPv4 address or
    /// an IPv6 /64, get at most three quarters of it. Beyond that, the one that
    /// was idle longest is closed.
    pub max_idle_connections: usize,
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
            idle_timeout: Duration::from_secs(300),
            max_idle_connections: 256,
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
    /// Idle connections ready for reuse, each with its codec state and since
    /// when it is idle. The last one is the newest.
    idle: Vec<(ProtectedStream, Instant)>,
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

#[derive(Default)]
struct Pools {
    peers: HashMap<String, PeerPool>,
    /// Whether [`expire_idle`] runs.
    expiring: bool,
}

/// The host of `peer`, whose port is its own claim: see [`source_key`].
fn host(peer: &str) -> String {
    match peer.parse::<SocketAddr>() {
        Ok(address) => source_key(address.ip()).to_string(),
        Err(_) => peer.rsplit_once(':').map_or(peer, |(host, _)| host).into(),
    }
}

impl Pools {
    /// Close what is idle for `timeout`, and forget the peers without any
    /// connection.
    fn expire(&mut self, timeout: Duration) {
        self.peers.retain(|_, pool| {
            pool.idle.retain(|(_, since)| since.elapsed() < timeout);
            !pool.idle.is_empty() || pool.active.load(Ordering::SeqCst) > 0
        });
    }

    /// Close the connection that is idle longest, of those to `host` or of all,
    /// while there are more than `max`.
    fn limit_idle(&mut self, host_only: Option<&str>, max: usize) {
        let mut pools: Vec<_> = self.peers.iter_mut().collect();
        pools.retain(|(peer, _)| host_only.is_none_or(|only| host(peer) == only));
        let idle: usize = pools.iter().map(|(_, pool)| pool.idle.len()).sum();
        for _ in max..idle {
            let since = |pool: &PeerPool| pool.idle.first().map(|(_, since)| *since);
            let pools = pools.iter_mut().filter(|(_, pool)| !pool.idle.is_empty());
            if let Some((_, pool)) = pools.min_by_key(|(_, pool)| since(pool)) {
                pool.idle.remove(0);
            }
        }
    }
}

/// Close idle connections in time even if the pool is not used any more. Ends once
/// none is left, or with the pool.
async fn expire_idle(pools: Weak<Mutex<Pools>>, timeout: Duration) {
    loop {
        tokio::time::sleep(timeout).await;
        let Some(pools) = pools.upgrade() else {
            return;
        };
        let mut pools = pools.lock().await;
        pools.expire(timeout);
        if pools.peers.values().all(|pool| pool.idle.is_empty()) {
            pools.expiring = false;
            return;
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
    pools: Arc<Mutex<Pools>>,
    auth: Option<PoolAuth>,
}

impl ConnectionPool {
    /// Create a new connection pool with the given configuration and no
    /// cluster authentication (single-node and disaggregated defaults).
    pub fn new(config: PoolConfig) -> Self {
        Self {
            config,
            pools: Arc::default(),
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
            pools: Arc::default(),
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
            pools.expire(self.config.idle_timeout);
            if let Some(pool) = pools.peers.get_mut(peer) {
                while let Some((stream, _)) = pool.idle.pop() {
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
        let peer = peer.to_string();
        let pool = pools.peers.entry(peer).or_insert_with(PeerPool::new);
        Ok(PooledStream::checkout(stream, &pool.active))
    }

    /// Return a connection to the pool for reuse.
    ///
    /// If the pool for this peer is already at capacity, the connection is
    /// dropped instead. The guard's drop gives the active slot back either
    /// way.
    pub async fn release(&self, peer: &str, stream: PooledStream) {
        let mut pools = self.pools.lock().await;
        // Not before the lock: a peer without any connection is forgotten.
        let stream = stream.into_inner();
        let Some(pool) = pools.peers.get_mut(peer) else {
            return; // the pool was shut down
        };
        if pool.idle.len() >= self.config.max_connections_per_peer {
            return;
        }
        pool.idle.push((stream, Instant::now()));
        let (timeout, max) = (self.config.idle_timeout, self.config.max_idle_connections);
        pools.limit_idle(Some(&host(peer)), source_share(max));
        pools.limit_idle(None, max);
        pools.expire(timeout);
        if !pools.expiring {
            pools.expiring = true;
            tokio::spawn(expire_idle(Arc::downgrade(&self.pools), timeout));
        }
    }

    /// Open a new TCP connection with exponential-backoff retry.
    async fn connect_with_retry(&self, peer: &str) -> Result<ProtectedStream> {
        let mut delay = self.config.reconnect_base_delay;
        let mut warned = false;
        // A request can name the address, of any length.
        let name = loggable_peer_text(peer);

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
                                        "Cluster handshake with peer {name} failed: {err}"
                                    );
                                } else {
                                    tracing::debug!(
                                        "Cluster handshake with peer {name} failed: {err}"
                                    );
                                }
                                if !at_capacity || attempt == self.config.max_reconnect_attempts {
                                    return Err(err).with_context(|| {
                                        format!("cluster handshake with {peer} failed")
                                    });
                                }
                                tracing::debug!(
                                    "Peer {name} is at capacity (attempt {}/{}); retrying in {retry_delay:?}",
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
                            tracing::info!("Connected to peer {name}");
                        } else {
                            tracing::info!(
                                "Reconnected to peer {name} after {} attempts",
                                attempt + 1
                            );
                        }
                        return Ok(stream);
                    }
                }
                Ok(Err(e)) => {
                    warn_unreachable(&name, &mut warned, &e);
                    if attempt == self.config.max_reconnect_attempts {
                        return Err(e).context(format!(
                            "failed to connect to {peer} after {} attempts",
                            attempt + 1
                        ));
                    }
                    tracing::debug!(
                        "Connection to {name} failed (attempt {}/{}): {}",
                        attempt + 1,
                        self.config.max_reconnect_attempts + 1,
                        loggable_peer_text(&e.to_string())
                    );
                }
                Err(_) => {
                    warn_unreachable(&name, &mut warned, &"timed out");
                    if attempt == self.config.max_reconnect_attempts {
                        anyhow::bail!(
                            "connection to {peer} timed out after {} attempts",
                            attempt + 1
                        );
                    }
                    tracing::debug!(
                        "Connection to {name} timed out (attempt {}/{})",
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
        self.pools.lock().await.peers.clear();
    }

    /// Return a snapshot of pool statistics.
    pub async fn stats(&self) -> PoolStats {
        let pools = &self.pools.lock().await.peers;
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

/// Tell the operator once per connect, not per attempt, that `peer` takes no
/// connection. The first failed attempt does, because the caller may give up before
/// the last one. A peer chooses the port it is answered at, so it can cause any number
/// of these. `peer` is its [`loggable_peer_text`].
fn warn_unreachable(peer: &str, warned: &mut bool, error: &dyn std::fmt::Display) {
    if std::mem::replace(warned, true) {
        return;
    }
    let error = loggable_peer_text(&error.to_string());
    if handshake_warn_allowed(HandshakeWarnClass::Unreachable) {
        tracing::warn!("No connection to peer {peer}: {error}");
    } else {
        tracing::debug!("No connection to peer {peer}: {error}");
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
