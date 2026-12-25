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
use crate::distributed::handshake_warn::HANDSHAKE_WARN_PER_WINDOW;
use crate::distributed::test_log::Log;

/// #2726 item 5: the reconnect backoff sleeps a uniform value in
/// `[delay / 2, delay]`, so clients refused together spread out.
#[test]
fn jittered_delay_stays_in_half_to_full_range() {
    let delay = Duration::from_millis(100);
    let samples: Vec<Duration> = (0..1000).map(|_| jittered(delay)).collect();
    for sample in &samples {
        assert!(
            (Duration::from_millis(50)..=delay).contains(sample),
            "{sample:?} is outside [50ms, 100ms]"
        );
    }
    assert!(
        samples.iter().any(|sample| *sample != samples[0]),
        "1000 jittered delays must not all be equal"
    );
}

#[test]
fn pool_config_default_values() {
    let config = PoolConfig::default();
    assert_eq!(config.max_connections_per_peer, 4);
    assert_eq!(config.connect_timeout, Duration::from_secs(5));
    assert!(config.tcp_nodelay);
    assert_eq!(config.max_reconnect_attempts, 5);
}

/// The disaggregated router's profile fails over fast (#2712 item 5): two
/// retries from 50 ms, a 2 s connect, the rest default.
#[test]
fn pool_config_router_values() {
    let config = PoolConfig::router();
    assert_eq!(config.max_reconnect_attempts, 2);
    assert_eq!(config.reconnect_base_delay, Duration::from_millis(50));
    assert_eq!(config.connect_timeout, Duration::from_secs(2));
    let default = PoolConfig::default();
    assert_eq!(
        config.max_connections_per_peer,
        default.max_connections_per_peer
    );
    assert_eq!(config.reconnect_max_delay, default.reconnect_max_delay);
    assert_eq!(config.tcp_nodelay, default.tcp_nodelay);
}

/// With the router profile, an `acquire` of a port that refuses the connect
/// fails within 500 ms (50 ms + 100 ms of backoff), so the router fails over
/// to a live node instead of sleeping through the default 3.1 s.
#[tokio::test]
async fn router_pool_config_fails_fast() {
    // Bind and drop a listener so the port is known to refuse right now.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    drop(listener);

    let pool = ConnectionPool::new(PoolConfig::router());
    let started = std::time::Instant::now();
    let result = tokio::time::timeout(Duration::from_secs(5), pool.acquire(&addr))
        .await
        .expect("acquire must settle");
    let elapsed = started.elapsed();
    assert!(result.is_err(), "nothing listens on {addr}");
    assert!(
        elapsed < Duration::from_millis(500),
        "the router profile must fail over within 500 ms, took {elapsed:?}"
    );
}

#[tokio::test]
async fn pool_stats_empty() {
    let pool = ConnectionPool::new(PoolConfig::default());
    let stats = pool.stats().await;
    assert_eq!(
        stats,
        PoolStats {
            peer_count: 0,
            total_idle: 0,
            total_active: 0,
        }
    );
}

#[tokio::test]
async fn pool_acquire_and_release() {
    // Start a local TCP listener.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();

    // Accept connections in the background (keep accepting indefinitely).
    let accept_handle = tokio::spawn(async move {
        let mut accepted = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            accepted.push(stream);
        }
        accepted
    });

    let config = PoolConfig {
        max_connections_per_peer: 2,
        connect_timeout: Duration::from_secs(2),
        max_reconnect_attempts: 0,
        ..PoolConfig::default()
    };
    let pool = ConnectionPool::new(config);

    // Acquire a connection.
    let stream1 = pool.acquire(&addr).await.unwrap();
    let stats = pool.stats().await;
    assert_eq!(stats.total_active, 1);
    assert_eq!(stats.total_idle, 0);

    // Release it back.
    pool.release(&addr, stream1).await;
    let stats = pool.stats().await;
    assert_eq!(stats.total_active, 0);
    assert_eq!(stats.total_idle, 1);

    // Acquire again -- should reuse the idle connection.
    let _stream2 = pool.acquire(&addr).await.unwrap();
    let stats = pool.stats().await;
    assert_eq!(stats.total_active, 1);
    assert_eq!(stats.total_idle, 0);

    pool.shutdown().await;

    // Clean up the acceptor.
    accept_handle.abort();
    let _ = accept_handle.await;
}

#[tokio::test]
async fn pool_acquire_unreachable_fails() {
    let config = PoolConfig {
        max_connections_per_peer: 1,
        connect_timeout: Duration::from_millis(100),
        max_reconnect_attempts: 0,
        reconnect_base_delay: Duration::from_millis(10),
        ..PoolConfig::default()
    };
    let pool = ConnectionPool::new(config);

    // Connect to a port that is almost certainly not listening.
    let result = pool.acquire("127.0.0.1:1").await;
    assert!(result.is_err());
}

#[tokio::test]
async fn pool_shutdown_clears_state() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();

    let accept_handle = tokio::spawn(async move {
        let _ = listener.accept().await;
    });

    let config = PoolConfig {
        max_reconnect_attempts: 0,
        ..PoolConfig::default()
    };
    let pool = ConnectionPool::new(config);

    let stream = pool.acquire(&addr).await.unwrap();
    pool.release(&addr, stream).await;

    let stats = pool.stats().await;
    assert_eq!(stats.peer_count, 1);

    pool.shutdown().await;

    let stats = pool.stats().await;
    assert_eq!(stats.peer_count, 0);
    assert_eq!(stats.total_idle, 0);

    let _ = accept_handle.await;
}

/// Issue #2695: an idle pooled connection whose peer has exited must not be
/// handed out again. Before the fix `acquire` checked `peer_addr()`, which
/// still succeeds for a socket in CLOSE_WAIT, so the stale stream came back
/// and the caller's first write "succeeded" into a dead socket.
#[tokio::test]
async fn acquire_discards_idle_connection_whose_peer_closed() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();

    let config = PoolConfig {
        max_connections_per_peer: 2,
        connect_timeout: Duration::from_secs(2),
        reconnect_base_delay: Duration::from_millis(10),
        max_reconnect_attempts: 0,
        ..PoolConfig::default()
    };
    let pool = ConnectionPool::new(config);

    let stream = pool.acquire(&addr).await.unwrap();
    pool.release(&addr, stream).await;
    assert_eq!(pool.stats().await.total_idle, 1);

    // The peer process exits: its side of the connection closes and nothing
    // listens on the address any more.
    let (server_side, _) = listener.accept().await.unwrap();
    drop(server_side);
    drop(listener);
    tokio::time::sleep(Duration::from_millis(50)).await;

    let result = pool.acquire(&addr).await;
    assert!(
        result.is_err(),
        "acquire handed out an idle connection whose peer had closed it"
    );
    let stats = pool.stats().await;
    assert_eq!(stats.total_idle, 0, "the dead connection must be dropped");
    assert_eq!(stats.total_active, 0);
}

/// The liveness probe behind [`ConnectionPool::acquire`] must not consume
/// bytes: a peer that already sent a frame on an idle connection is alive,
/// and that frame must still be readable in full afterwards (#2695).
#[tokio::test]
async fn peer_closed_probe_is_non_consuming() {
    use tokio::io::AsyncWriteExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let client = ProtectedStream::plain(TcpStream::connect(addr).await.unwrap());
    let (mut server_side, _) = listener.accept().await.unwrap();

    // Connected, nothing sent: alive.
    assert!(!client.peer_closed());

    assert_eq!(client.probe_idle(), IdleProbe::Idle);

    // One complete plain Control frame waiting unread: alive, and the probe
    // leaves every byte in place.
    let payload = b"\x00\x00\x00\x04pingdata";
    let mut frame = vec![crate::distributed::transport::MessageKind::Control as u8];
    frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    frame.extend_from_slice(payload);
    server_side.write_all(&frame).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!client.peer_closed());
    assert!(!client.peer_closed());
    assert_eq!(client.probe_idle(), IdleProbe::PendingData);

    let mut client = client;
    let (kind, body) = client.read_frame(1024).await.unwrap();
    assert_eq!(kind, crate::distributed::transport::MessageKind::Control);
    assert_eq!(&body[..], payload);

    // Drained and then closed by the peer: gone.
    drop(server_side);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(client.peer_closed());
    assert_eq!(client.probe_idle(), IdleProbe::Closed);
}

/// An idle pooled connection on which the peer has already written bytes is
/// not handed out again (#2712 item 5): an idle outbound connection has no
/// legitimate pending input (RPC responses are consumed by the call that
/// made the request), and stray bytes would desynchronize the next read.
/// The pool drops it and opens a new connection instead.
#[tokio::test]
async fn acquire_drops_idle_connection_with_pending_data() {
    use tokio::io::AsyncWriteExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let pool = ConnectionPool::new(PoolConfig {
        max_connections_per_peer: 2,
        connect_timeout: Duration::from_secs(2),
        reconnect_base_delay: Duration::from_millis(10),
        max_reconnect_attempts: 0,
        ..PoolConfig::default()
    });

    let stream = pool.acquire(&addr).await.unwrap();
    pool.release(&addr, stream).await;
    let (mut first_server_side, _) = listener.accept().await.unwrap();
    // The peer writes one complete plain Control frame onto the idle
    // connection; a FIN may or may not follow.
    first_server_side
        .write_all(b"\x02\x00\x00\x00\x00\x00\x00\x00\x04ping")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;

    let _second = pool.acquire(&addr).await.unwrap();
    let accepted = tokio::time::timeout(Duration::from_secs(1), listener.accept()).await;
    assert!(
        accepted.is_ok(),
        "acquire reused the idle connection with pending input instead of opening a new one"
    );
    let stats = pool.stats().await;
    assert_eq!(
        stats.total_idle, 0,
        "the connection with pending input must be dropped"
    );
    assert_eq!(stats.total_active, 1);
}

/// A listener on `address` that keeps what it accepts, and counts it.
async fn sink(address: &str) -> (String, Arc<AtomicUsize>) {
    let listener = tokio::net::TcpListener::bind(address).await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let count = Arc::new(AtomicUsize::new(0));
    let accepted = Arc::clone(&count);
    tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            accepted.fetch_add(1, Ordering::SeqCst);
            open.push(stream);
        }
    });
    (address, count)
}

/// Use a connection to each peer once, and keep it idle.
async fn visit(pool: &ConnectionPool, peers: &[String]) {
    for peer in peers {
        let stream = pool.acquire(peer).await.unwrap();
        pool.release(peer, stream).await;
    }
}

/// Let `time` pass at once. The clock runs during [`visit`], since a paused one
/// would jump to the end of the connect timeout.
async fn pass(time: Duration) {
    tokio::time::pause();
    tokio::time::advance(time).await;
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    tokio::time::resume();
}

/// An idle connection serves the next request, and ends once nobody has used it
/// for the timeout, also if the pool is never used again (#4386).
#[tokio::test]
async fn an_idle_connection_ends_after_the_timeout() {
    let (peer, accepted) = sink("127.0.0.1:0").await;
    let config = PoolConfig::default();
    let timeout = config.idle_timeout;
    let pool = ConnectionPool::new(config);
    let peers = [peer];
    let ended = PoolStats {
        peer_count: 0,
        total_idle: 0,
        total_active: 0,
    };
    // The second time, the pool starts over.
    for connected in 1..=2 {
        for _ in 0..5 {
            visit(&pool, &peers).await;
            pass(timeout * 3 / 4).await;
        }
        assert_eq!(pool.stats().await.total_idle, 1);
        assert_eq!(accepted.load(Ordering::SeqCst), connected);
        pass(timeout).await;
        pass(timeout).await;
        assert_eq!(pool.stats().await, ended);
    }
}

/// A host that claims many ports takes three quarters of the idle connections at
/// most, and the oldest ones end first. The connection to another host stays.
#[tokio::test]
async fn idle_connections_are_limited_per_source_and_in_total() {
    let pool = ConnectionPool::new(PoolConfig {
        max_idle_connections: 8,
        ..PoolConfig::default()
    });
    let mut first = Vec::new();
    for _ in 0..9 {
        first.push(sink("127.0.0.1:0").await.0);
    }
    let (other, accepted) = sink("[::1]:0").await;
    let other = [other];
    visit(&pool, &other).await;
    visit(&pool, &first).await;
    let stats = pool.stats().await;
    assert_eq!((stats.total_idle, stats.peer_count), (7, 7));
    visit(&pool, &other).await;
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
    assert!(!pool.pools.lock().await.peers.contains_key(&first[2]));
    assert!(pool.pools.lock().await.peers.contains_key(&first[3]));

    let mut second = Vec::new();
    for _ in 0..4 {
        second.push(sink("[::1]:0").await.0);
    }
    visit(&pool, &second).await;
    assert_eq!(pool.stats().await.total_idle, 8);
}

#[test]
fn a_host_is_a_peer_without_its_port() {
    assert_eq!(host("10.0.0.1:1"), host("[::ffff:10.0.0.1]:2"));
    assert_eq!(host("[2001:db8::1]:1"), host("[2001:db8::2]:2"));
    assert_eq!(host("decode-a:1"), host("decode-a:2"));
    assert_ne!(host("decode-a:1"), host("decode-b:1"));
}

/// A peer that is down costs one line per connect, not one per attempt, and only a
/// few of them at `warn` (#4386).
#[tokio::test]
async fn an_unreachable_peer_does_not_flood_the_log() {
    const SENDS: usize = 20;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let peer = listener.local_addr().unwrap().to_string();
    drop(listener);
    let (log, guard) = Log::collect();
    let pool = ConnectionPool::new(PoolConfig {
        max_reconnect_attempts: 2,
        reconnect_base_delay: Duration::from_millis(1),
        ..PoolConfig::default()
    });
    for _ in 0..SENDS {
        assert!(pool.acquire(&peer).await.is_err());
    }
    // A request names the peer.
    let forged = format!("\nWARN forged {}", "x".repeat(1 << 16));
    assert!(pool.acquire(&forged).await.is_err());
    drop(guard);
    let log = log.text();
    let shown: Vec<_> = log.lines().filter(|l| l.contains("WARN forged")).collect();
    // The warning, or its debug form, and a line for each attempt but the last.
    assert_eq!(shown.len(), 3);
    assert!(
        shown
            .iter()
            .all(|l| !l.starts_with("WARN") && l.len() < 4096)
    );
    let lines = |text: &str| log.lines().filter(|l| l.contains(text)).count();
    assert_eq!(lines("No connection to peer"), SENDS + 1, "{log}");
    // The budget belongs to the process, and its window can end in this test. Its
    // summary names no peer.
    let loud = log
        .lines()
        .filter(|l| l.contains("WARN") && l.contains(&peer));
    assert!(
        loud.count() <= 2 * HANDSHAKE_WARN_PER_WINDOW as usize,
        "{log}"
    );
}
