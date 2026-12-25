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

//! What one source can take from the listener and from `recv` (#4429), and how the
//! listener survives failing accepts (#4386).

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

/// A source that sends without pause over many connections gets one frame in
/// before that of another source, not everything it has sent (#4429).
#[tokio::test]
async fn a_flood_of_one_source_lets_another_through() {
    const FLOODING: usize = 8;
    // Far more than the queue holds, and little enough to keep all of them.
    const FRAMES: usize = 5000;
    let bind = async |address: &str| {
        let config = TcpTransportConfig {
            bind_address: address.to_string(),
            ..Default::default()
        };
        Arc::new(TcpTransport::bind(config).await.unwrap())
    };
    // The loopback addresses of the two families are two sources.
    let server = bind("[::]:0").await;
    let port = server
        .local_addr()
        .unwrap()
        .rsplit_once(':')
        .unwrap()
        .1
        .to_owned();
    let mut flood = Vec::new();
    for _ in 0..FLOODING {
        let (client, server) = (bind("[::1]:0").await, format!("[::1]:{port}"));
        flood.push(tokio::spawn(async move {
            for _ in 0..FRAMES {
                if client.send(&server, ping()).await.is_err() {
                    break;
                }
            }
        }));
    }
    let healthy = bind("127.0.0.1:0").await;
    let kv = || TransportMessage::TensorData {
        tensor_id: "kv".to_string(),
        shape: vec![1000],
        data: Bytes::from(vec![0; 1000]),
    };
    let next = async || {
        let next = tokio::time::timeout(Duration::from_secs(20), server.recv());
        next.await.expect("nothing arrived").unwrap()
    };
    let (mut peer, mut most) = (None::<String>, 0);
    for round in 0..5 {
        // Take nothing for a while, so that the queue is as full as it gets.
        tokio::time::sleep(Duration::from_millis(200)).await;
        let address = format!("127.0.0.1:{port}");
        healthy.send(&address, kv()).await.unwrap();
        // The first round tells the address of the peer.
        let arrived = async {
            while let Some(peer) = &peer
                && !server.received_from(peer).waiting
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        let arrived = tokio::time::timeout(Duration::from_secs(20), arrived);
        arrived.await.expect("the frame did not arrive");
        let mut before = 0;
        let from = loop {
            match next().await {
                (from, TransportMessage::TensorData { .. }) => break from,
                _ => before += 1,
            }
        };
        peer = Some(from);
        if round > 0 {
            most = most.max(before);
        }
    }
    assert!(most <= 1, "{most} frames of the flood came first");
    server.shutdown().await.unwrap();
    for sender in flood {
        let ended = tokio::time::timeout(Duration::from_secs(20), sender);
        ended.await.expect("a sender never noticed").unwrap();
    }
}

/// Malformed frames end in the task of their connection, so they take neither room
/// nor time from `recv`, and the connection goes on.
#[tokio::test]
async fn malformed_frames_never_reach_the_queue() {
    use crate::distributed::tcp_frame::{encode_message_frame, finish_frame};
    use tokio::io::AsyncWriteExt;
    const MIB: usize = 1 << 20;
    let server = TcpTransport::bind(TcpTransportConfig {
        bind_address: "127.0.0.1:0".to_string(),
        max_frame_size: MIB,
        ..Default::default()
    });
    let server = server.await.unwrap();
    // More than the queue holds. The name of the operation is not UTF-8, or too long.
    let mut stream = TcpStream::connect(server.local_addr().unwrap())
        .await
        .unwrap();
    let peer = stream.local_addr().unwrap().to_string();
    let send = async {
        for n in 0..8 {
            let mut frame = vec![0xff; 9 + MIB];
            if n % 2 == 0 {
                frame[9..13].copy_from_slice(&100u32.to_be_bytes());
            }
            finish_frame(None, MessageKind::Control, &mut frame).unwrap();
            stream.write_all(&frame).await.unwrap();
        }
    };
    tokio::time::timeout(Duration::from_secs(20), send)
        .await
        .expect("a malformed frame holds its connection up");
    let arrived = async {
        while server.received_from(&peer).bytes < 8 * MIB as u64 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(20), arrived)
        .await
        .expect("the frames did not arrive");
    assert!(server.inbound.is_clear());

    let (kind, mut frame) = encode_message_frame(&ping());
    finish_frame(None, kind, &mut frame).unwrap();
    stream.write_all(&frame).await.unwrap();
    assert_eq!(received(&server).await, peer);
    assert!(!server.received_from(&peer).waiting);
    server.shutdown().await.unwrap();
}

/// Without a free file descriptor, in the process or on the host.
#[cfg(unix)]
const EXHAUSTED: [i32; 2] = [libc::EMFILE, libc::ENFILE];
#[cfg(windows)]
const EXHAUSTED: [i32; 2] = [10024, 10055];
/// The client is gone, or an argument is invalid.
#[cfg(unix)]
const ONE_CLIENT: [i32; 2] = [libc::ECONNABORTED, libc::EINVAL];
#[cfg(windows)]
const ONE_CLIENT: [i32; 2] = [10053, 10022];

/// A listener whose next accepts fail.
struct Failing {
    listener: TcpListener,
    error: i32,
    left: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
}

impl Accept for Failing {
    async fn accept(&self) -> io::Result<(TcpStream, SocketAddr)> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let took = |left: usize| left.checked_sub(1);
        let (set, get) = (Ordering::Relaxed, Ordering::Relaxed);
        if self.left.fetch_update(set, get, took).is_ok() {
            return Err(io::Error::from_raw_os_error(self.error));
        }
        Accept::accept(&self.listener).await
    }
}

/// An accept loop on a [`Failing`] listener.
struct Rig {
    address: String,
    calls: Arc<AtomicUsize>,
    inbound: Arc<InboundQueue>,
    stop: (Arc<AtomicBool>, Arc<Notify>),
    task: tokio::task::JoinHandle<()>,
}

async fn failing(error: i32, errors: usize) -> Rig {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let calls = Arc::new(AtomicUsize::new(0));
    let listener = Failing {
        listener,
        error,
        left: Arc::new(AtomicUsize::new(errors)),
        calls: Arc::clone(&calls),
    };
    let inbound = Arc::new(InboundQueue::new(1 << 20));
    let stop = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
    let task = tokio::spawn(accept_loop(
        listener,
        Arc::clone(&inbound),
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
        inbound,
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
    let rig = failing(EXHAUSTED[0], ERRORS).await;
    let client = TcpTransport::bind(TcpTransportConfig {
        bind_address: "127.0.0.1:0".to_string(),
        ..Default::default()
    })
    .await
    .unwrap();
    client.send(&rig.address, ping()).await.unwrap();
    let (_, message) = rig.inbound.recv().await.expect("the queue closed");
    assert_eq!(message.payload_size(), ping().payload_size());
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
/// the next one for a moment only. macOS can report it as `EINVAL`.
#[tokio::test(start_paused = true)]
async fn an_aborted_connection_hardly_delays_the_next() {
    for error in ONE_CLIENT {
        let start = tokio::time::Instant::now();
        let rig = failing(error, 40).await;
        while rig.calls.load(Ordering::Relaxed) <= 40 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let waited = start.elapsed().as_millis();
        assert!((200..500).contains(&waited), "{error}: {waited} ms");
        rig.task.abort();
    }
}

/// A transport raises a low limit on file descriptors, and leaves a high one.
#[cfg(unix)]
#[tokio::test]
async fn a_listener_raises_the_descriptor_limit() {
    let get = || {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: the call writes one `rlimit` to the valid pointer.
        let got = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) };
        assert_eq!(got, 0);
        limit
    };
    let set = |soft: libc::rlim_t| {
        let limit = libc::rlimit {
            rlim_cur: soft,
            ..get()
        };
        // SAFETY: the call reads one `rlimit` from the valid pointer.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) }, 0);
    };
    let before = get().rlim_cur;
    let wanted = DESCRIPTORS.min(get().rlim_max);
    let mut seen = Vec::new();
    for soft in [256, wanted + 1] {
        if soft <= get().rlim_max {
            set(soft);
            let transport = TcpTransport::bind(TcpTransportConfig {
                bind_address: "127.0.0.1:0".to_string(),
                ..Default::default()
            });
            transport.await.unwrap().shutdown().await.unwrap();
            seen.push((soft, get().rlim_cur));
        }
    }
    set(before);
    assert_eq!(seen[0], (256, wanted));
    assert!(seen[1..].iter().all(|(soft, after)| soft == after));
}

/// Refused connections do not flood the log without cluster authentication
/// either.
#[tokio::test]
async fn refusals_without_a_handshake_are_logged_at_a_limited_rate() {
    const REFUSED: usize = 30;
    let log = LogBuf(Default::default());
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_ansi(false)
        .with_writer(log.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let server = TcpTransport::bind(TcpTransportConfig {
        bind_address: "127.0.0.1:0".to_string(),
        max_connections: 1,
        ..Default::default()
    });
    let server = server.await.unwrap();
    let address = server.local_addr().unwrap();
    let mut open = Vec::new();
    for _ in 0..=REFUSED {
        open.push(TcpStream::connect(&address).await.unwrap());
    }
    let refusals = || {
        let log = String::from_utf8_lossy(&log.0.lock().unwrap()).into_owned();
        let lines = log.lines().filter(|l| l.contains("Rejecting connection"));
        lines.map(|l| l.contains("WARN")).collect::<Vec<_>>()
    };
    let all = async {
        while refusals().len() < REFUSED {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), all)
        .await
        .expect("a refusal is missing");
    let loud = refusals().into_iter().filter(|warn| *warn).count();
    assert!(loud <= 2 * HANDSHAKE_WARN_PER_WINDOW as usize, "{loud}");
    server.shutdown().await.unwrap();
}

/// The decode node can tell a payload that waits from other frames.
#[tokio::test]
async fn only_tensors_count_as_a_waiting_payload() {
    let bind = async || {
        let config = TcpTransportConfig {
            bind_address: "127.0.0.1:0".to_string(),
            ..Default::default()
        };
        TcpTransport::bind(config).await.unwrap()
    };
    let (server, client) = (bind().await, bind().await);
    let mut peer = String::new();
    let tensor = || TransportMessage::TensorData {
        tensor_id: "kv".to_string(),
        shape: vec![1000],
        data: Bytes::from(vec![0; 1000]),
    };
    for (message, payload) in [(ping(), false), (tensor(), true)] {
        let address = server.local_addr().unwrap();
        // The first one tells the address of the peer.
        client.send(&address, ping()).await.unwrap();
        peer = received(&server).await;
        client.send(&address, message).await.unwrap();
        let waits = async {
            while !server.received_from(&peer).waiting {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), waits)
            .await
            .unwrap();
        assert_eq!(server.received_from(&peer).payload > 0, payload);
        received(&server).await;
    }
    assert_eq!(server.received_from(&peer).payload, 0);
    for transport in [server, client] {
        transport.shutdown().await.unwrap();
    }
}

/// A shutdown in the middle of the wait ends the loop at once.
#[tokio::test(start_paused = true)]
async fn a_shutdown_ends_the_wait_after_an_accept_error() {
    let rig = failing(EXHAUSTED[1], usize::MAX).await;
    tokio::time::sleep(Duration::from_millis(1)).await;
    assert_eq!(rig.calls.load(Ordering::Relaxed), 1);
    let start = tokio::time::Instant::now();
    rig.stop.0.store(true, Ordering::Release);
    rig.stop.1.notify_waiters();
    rig.task.await.unwrap();
    assert_eq!(start.elapsed(), Duration::ZERO);
    assert_eq!(rig.calls.load(Ordering::Relaxed), 1);
}
