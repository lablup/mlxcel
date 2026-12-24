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

//! What one source can take from the listener, and how it survives failing
//! accepts (#4386).

use std::io;
use std::net::SocketAddr;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

use tokio::net::TcpStream;

use super::super::*;
use super::frame_protection::LogBuf;
use crate::distributed::cluster_auth::ClusterSecret;
use crate::distributed::cluster_handshake::{ServerAtCapacity, client_handshake};
use crate::distributed::handshake_warn::HANDSHAKE_WARN_PER_WINDOW;

fn ping() -> TransportMessage {
    TransportMessage::Control {
        operation: "ping".to_string(),
        payload: Bytes::from_static(b"ping"),
    }
}

async fn received(server: &TcpTransport) -> String {
    let received = tokio::time::timeout(Duration::from_secs(20), server.recv());
    received.await.expect("nothing arrived").unwrap().0
}

/// The connections of one address end at its share. The verdict names the limit,
/// another address still connects, and a closed connection makes room again.
#[tokio::test]
async fn one_source_leaves_connections_to_another() {
    let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
    let config = |bind: &str, retries| TcpTransportConfig {
        bind_address: bind.to_string(),
        auth: Some(Arc::clone(&auth)),
        max_connections: 4,
        pool_config: PoolConfig {
            max_reconnect_attempts: retries,
            ..PoolConfig::default()
        },
        ..Default::default()
    };
    // The loopback addresses of the two families are two sources.
    let server = TcpTransport::bind(config("[::]:0", 0)).await.unwrap();
    let port = server
        .local_addr()
        .unwrap()
        .parse::<SocketAddr>()
        .unwrap()
        .port();
    let (v4, v6) = (format!("127.0.0.1:{port}"), format!("[::1]:{port}"));
    let connect = async |identity: &str| {
        let mut stream = TcpStream::connect(&v4).await.unwrap();
        client_handshake(&mut stream, &auth, identity, FrameSuite::default())
            .await
            .map(|_| stream)
    };
    let mut held = Vec::new();
    for port in 1..=3 {
        held.push(connect(&format!("127.0.0.1:{port}")).await.unwrap());
    }
    let refused = connect("127.0.0.1:4").await.unwrap_err();
    let refusal = refused.downcast_ref::<ServerAtCapacity>();
    assert_eq!(refusal.unwrap().source_limit, Some(3), "{refused:#}");
    assert!(refused.to_string().contains("3 connections"), "{refused}");

    let other = TcpTransport::bind(config("[::1]:0", 0)).await.unwrap();
    other.send(&v6, ping()).await.unwrap();
    assert_eq!(received(&server).await, other.local_addr().unwrap());

    // The pool treats this refusal like any other for lack of room: it retries.
    let same = TcpTransport::bind(config("127.0.0.1:0", 5)).await.unwrap();
    let send = same.send(&v4, ping());
    let release = async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        held.pop();
    };
    let (sent, ()) = tokio::join!(send, release);
    sent.unwrap();
    assert_eq!(received(&server).await, same.local_addr().unwrap());
    for transport in [server, other, same] {
        transport.shutdown().await.unwrap();
    }
}

/// A listener whose next accepts fail.
struct Failing {
    listener: TcpListener,
    error: io::ErrorKind,
    left: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
}

impl Accept for Failing {
    async fn accept(&self) -> io::Result<(TcpStream, SocketAddr)> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let took = |left: usize| left.checked_sub(1);
        let (set, get) = (Ordering::Relaxed, Ordering::Relaxed);
        if self.left.fetch_update(set, get, took).is_ok() {
            return Err(self.error.into());
        }
        Accept::accept(&self.listener).await
    }
}

/// An accept loop on a [`Failing`] listener.
struct Rig {
    address: String,
    calls: Arc<AtomicUsize>,
    messages: mpsc::Receiver<Inbound>,
    stop: (Arc<AtomicBool>, Arc<Notify>),
    task: tokio::task::JoinHandle<()>,
}

async fn failing(error: io::ErrorKind, errors: usize) -> Rig {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let calls = Arc::new(AtomicUsize::new(0));
    let listener = Failing {
        listener,
        error,
        left: Arc::new(AtomicUsize::new(errors)),
        calls: Arc::clone(&calls),
    };
    let (sender, messages) = mpsc::channel(8);
    let stop = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
    let task = tokio::spawn(accept_loop(
        listener,
        sender,
        Arc::new(Semaphore::new(1 << 20)),
        PeerProgress::default(),
        mpsc::channel(1).0,
        Default::default(),
        1 << 20,
        8,
        None,
        Arc::clone(&stop.0),
        Arc::clone(&stop.1),
    ));
    Rig {
        address,
        calls,
        messages,
        stop,
        task,
    }
}

/// While the process has no free descriptor, the loop tries twice a second, says
/// so a few times a minute, and serves again as soon as it can.
#[tokio::test(start_paused = true)]
async fn the_accept_loop_waits_out_errors() {
    const ERRORS: usize = 40;
    let log = LogBuf(Default::default());
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_ansi(false)
        .with_writer(log.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let start = tokio::time::Instant::now();
    let mut rig = failing(io::ErrorKind::Other, ERRORS).await;
    let client = TcpTransport::bind(TcpTransportConfig {
        bind_address: "127.0.0.1:0".to_string(),
        ..Default::default()
    })
    .await
    .unwrap();
    client.send(&rig.address, ping()).await.unwrap();
    let message = rig.messages.recv().await.expect("the loop ended");
    assert_eq!(message.message.payload_size(), ping().payload_size());
    let waited = start.elapsed().as_secs();
    assert!((20..=21).contains(&waited), "{waited} s");
    assert!(rig.calls.load(Ordering::Relaxed) <= ERRORS + 2);
    rig.task.abort();

    let log = String::from_utf8_lossy(&log.0.lock().unwrap()).into_owned();
    let lines = log.lines().filter(|l| l.contains("TCP accept error"));
    let (loud, quiet): (Vec<_>, Vec<_>) = lines.partition(|l| l.contains("ERROR"));
    assert_eq!(loud.len() + quiet.len(), ERRORS);
    // The budget belongs to the process, and its window can end in this test.
    assert!(
        loud.len() <= 2 * HANDSHAKE_WARN_PER_WINDOW as usize,
        "{log}"
    );
}

/// Anybody can abort a connection before it is accepted, so that alone holds up
/// the next one for a moment only.
#[tokio::test(start_paused = true)]
async fn an_aborted_connection_hardly_delays_the_next() {
    let start = tokio::time::Instant::now();
    let rig = failing(io::ErrorKind::ConnectionAborted, 40).await;
    while rig.calls.load(Ordering::Relaxed) <= 40 {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let waited = start.elapsed().as_millis();
    assert!((200..500).contains(&waited), "{waited} ms");
    rig.task.abort();
}

/// A shutdown in the middle of the wait ends the loop at once.
#[tokio::test(start_paused = true)]
async fn a_shutdown_ends_the_wait_after_an_accept_error() {
    let rig = failing(io::ErrorKind::Other, usize::MAX).await;
    tokio::time::sleep(Duration::from_millis(1)).await;
    assert_eq!(rig.calls.load(Ordering::Relaxed), 1);
    let start = tokio::time::Instant::now();
    rig.stop.0.store(true, Ordering::Release);
    rig.stop.1.notify_waiters();
    rig.task.await.unwrap();
    assert_eq!(start.elapsed(), Duration::ZERO);
    assert_eq!(rig.calls.load(Ordering::Relaxed), 1);
}
