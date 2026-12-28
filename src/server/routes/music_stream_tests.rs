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

//! `"stream": true`, over the server's own transport and real sockets.

use std::sync::atomic::AtomicU64;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use super::*;
use crate::musicgen::{MusicPiece, stream_request};
use crate::server::audio_reply::REPLY_LIMITS;
use crate::server::listen::{ServeOptions, serve};
use crate::server::transport::{HttpTimeouts, ListenTarget};

/// Set to let the prompt `gated` go on after its first piece.
static GATE: AtomicBool = AtomicBool::new(false);
/// Whether `gated` has ended.
static GATED_DONE: AtomicBool = AtomicBool::new(false);
/// Bytes the prompt `endless` has handed over, and songs it ended.
static ENDLESS_BYTES: AtomicU64 = AtomicU64::new(0);
static ENDLESS_ENDED: AtomicUsize = AtomicUsize::new(0);

struct Live;

fn waiting() -> MusicProgress {
    MusicProgress {
        stage: "write",
        index: 0,
    }
}

impl MusicGenerationModel for Live {
    fn generate(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
    ) -> Result<MusicOutput, MusicError> {
        StubModel::default().generate(request, control)
    }

    fn stream(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
        sink: MusicSink<'_>,
    ) -> Result<StreamedMusic, MusicError> {
        let piece = |samples| MusicPiece {
            samples,
            sample_rate: 48_000,
            channels: 2,
        };
        match request.prompt.as_str() {
            "gated" => {
                sink(piece(&[0.5, -0.5]))?;
                while !GATE.load(Ordering::Acquire) {
                    control(waiting())?;
                    std::thread::sleep(Duration::from_millis(1));
                }
                GATED_DONE.store(true, Ordering::Release);
            }
            "endless" => {
                let samples = vec![0.25; 20_000];
                let error = loop {
                    if let Err(error) = control(waiting())
                        .map_err(MusicError::from)
                        .and_then(|()| sink(piece(&samples)))
                    {
                        break error;
                    }
                    ENDLESS_BYTES.fetch_add(40_000, Ordering::SeqCst);
                };
                ENDLESS_ENDED.fetch_add(1, Ordering::SeqCst);
                return Err(error);
            }
            _ => {}
        }
        StubModel::default().stream(request, control, sink)
    }
}

const LIVE: MusicFamily = MusicFamily {
    load: |_, _| Ok(Box::new(Live)),
    ..STUB
};

/// A listening server with the live model on its worker.
async fn server() -> String {
    static FAMILY: &[MusicFamily] = &[LIVE];
    let dir = stub_checkpoint();
    let options = MusicLoadOptions::default();
    let timeout = Duration::from_secs(60);
    let provider =
        MusicWorkerProvider::load_from(dir.path(), options, ID.into(), 2, timeout, FAMILY);
    let app = app(Arc::new(provider.expect("the stub loads")));
    let (announce, address) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let target = ListenTarget::Tcp {
            host: "127.0.0.1".to_string(),
            port: 0,
        };
        let options = ServeOptions {
            timeouts: HttpTimeouts::from_secs(3600),
            reuse_port: false,
            tls: None,
            shutdown: tokio_util::sync::CancellationToken::new(),
            drain: Duration::from_secs(1),
        };
        let _ = serve(std::slice::from_ref(&target), app, options, |address| {
            let _ = announce.send(address.to_string());
        })
        .await;
    });
    let address = address.await.expect("an address");
    let (_, address) = address.rsplit_once("://").unwrap_or(("", &address));
    address.to_string()
}

async fn ask(address: &str, body: &Value) -> TcpStream {
    let body = body.to_string();
    let mut socket = TcpStream::connect(address).await.expect("connect");
    let head = format!(
        "POST /v1/audio/music HTTP/1.1\r\nhost: t\r\nconnection: close\r\n\
         content-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    );
    socket.write_all(head.as_bytes()).await.expect("send");
    socket
}

/// Read until `end` was received, and return everything so far.
async fn read_until(socket: &mut TcpStream, end: &[u8]) -> Vec<u8> {
    let mut seen = Vec::new();
    let read = async {
        while !seen.windows(end.len()).any(|window| window == end) {
            let read = socket.read_buf(&mut seen).await.expect("read");
            assert_ne!(read, 0, "closed after {:?}", String::from_utf8_lossy(&seen));
        }
    };
    let limit = Duration::from_secs(20);
    tokio::time::timeout(limit, read).await.expect("in time");
    seen
}

async fn read_all(mut socket: TcpStream) -> Vec<u8> {
    let mut seen = Vec::new();
    let limit = Duration::from_secs(20);
    // A connection that is broken off may end with a reset.
    let _ = tokio::time::timeout(limit, socket.read_to_end(&mut seen))
        .await
        .expect("in time");
    seen
}

const LAST_CHUNK: &[u8] = b"0\r\n\r\n";

#[tokio::test]
async fn the_first_audio_arrives_while_the_model_still_works() {
    let _guard = mlx_test_guard();
    let address = server().await;
    let body = json!({"prompt": "gated", "seed": 11, "stream": true});
    let mut socket = ask(&address, &body).await;
    let first = [0x00, 0x40, 0x00, 0xc0];
    let seen = read_until(&mut socket, &first).await;
    assert!(!GATED_DONE.load(Ordering::Acquire), "the model has ended");
    let text = String::from_utf8_lossy(&seen).to_ascii_lowercase();
    assert!(text.starts_with("http/1.1 200"), "{text}");
    assert!(
        text.contains("content-type: audio/pcm;rate=48000;channels=2\r\n"),
        "{text}"
    );
    assert!(text.contains("x-mlxcel-seed: 11\r\n"), "{text}");
    assert!(text.contains("transfer-encoding: chunked\r\n"), "{text}");
    assert!(!text.contains("content-length"), "{text}");
    assert!(!text.contains("x-mlxcel-music-tokens"), "{text}");

    GATE.store(true, Ordering::Release);
    let rest = read_all(socket).await;
    assert!(GATED_DONE.load(Ordering::Acquire));
    assert!(rest.ends_with(LAST_CHUNK), "{rest:?}");
}

#[tokio::test]
async fn an_error_after_the_first_byte_breaks_the_connection_off() {
    let _guard = mlx_test_guard();
    let address = server().await;
    let sent = |prompt: &str| json!({"prompt": prompt, "stream": true});
    let seen = read_all(ask(&address, &sent("breaks")).await).await;
    assert!(seen.starts_with(b"HTTP/1.1 200"));
    // One sample per channel, the second clipped, and no end.
    let audio = [0x00, 0x00, 0x00, 0x80];
    assert!(seen.windows(4).any(|window| window == audio), "{seen:?}");
    assert!(!seen.ends_with(LAST_CHUNK), "{seen:?}");

    // The same song without the error ends, and the server goes on.
    let seen = read_all(ask(&address, &sent("a song")).await).await;
    assert!(seen.ends_with(LAST_CHUNK), "{seen:?}");
}

#[tokio::test]
async fn a_slow_client_holds_little_memory_and_one_that_leaves_frees_the_worker() {
    let _guard = mlx_test_guard();
    let address = server().await;
    let body = json!({"prompt": "endless", "stream": true});
    let mut socket = ask(&address, &body).await;
    read_until(&mut socket, b"\r\n\r\n").await;
    // It reads nothing, so the model stops once the queue and the socket
    // are full.
    let mut written = 0;
    loop {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let now = ENDLESS_BYTES.load(Ordering::SeqCst);
        if now > 0 && now == written {
            break;
        }
        written = now;
        assert!(written < 100 << 20, "nothing holds the model back");
    }
    let in_sockets = 16 << 20;
    assert!(
        written <= REPLY_LIMITS.queue_bytes as u64 + in_sockets,
        "{written}"
    );
    assert!(written >= REPLY_LIMITS.queue_bytes as u64 / 2, "{written}");
    assert_eq!(ENDLESS_ENDED.load(Ordering::SeqCst), 0);

    // It reads a little: the model goes on.
    let mut buffer = vec![0; 4 << 20];
    socket.read_exact(&mut buffer).await.expect("audio");
    until("more audio", || {
        ENDLESS_BYTES.load(Ordering::SeqCst) > written
    })
    .await;

    drop(socket);
    until("the model to stop", || {
        ENDLESS_ENDED.load(Ordering::SeqCst) == 1
    })
    .await;
    let seen = read_all(ask(&address, &json!({"prompt": "a song"})).await).await;
    assert!(seen.starts_with(b"HTTP/1.1 200"), "the next song");
}

#[tokio::test]
async fn errors_before_the_first_byte_keep_their_status() {
    let _guard = mlx_test_guard();
    for (prompt, status) in [("late", 400), ("broken", 500)] {
        let body = json!({"prompt": prompt, "stream": true});
        let (found, _, message) = error(app(stub_worker()), body).await;
        assert_eq!(found.as_u16(), status, "{message}");
    }
    let cases: [(fn() -> AudioModelError, u16); 2] = [
        (|| AudioModelError::QueueFull, 503),
        (|| AudioModelError::Timeout, 504),
    ];
    for (reply, status) in cases {
        let body = json!({"prompt": "a song", "stream": true});
        let (found, _, message) = error(app(Recorder::new(Some(reply))), body).await;
        assert_eq!(found.as_u16(), status, "{message}");
    }
    let provider = slow_worker(1, Duration::from_millis(200));
    let body = json!({"prompt": "wait", "stream": true});
    let (status, kind, _) = error(app(provider), body).await;
    assert_eq!(
        (status, kind.as_str()),
        (StatusCode::GATEWAY_TIMEOUT, "server_timeout")
    );
    let recorder = Recorder::new(None);
    let body = json!({"prompt": "a song", "stream": "yes"});
    let (status, _, message) = error(app(recorder), body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
}

#[tokio::test]
async fn a_streamed_song_has_the_samples_of_the_model() {
    let _guard = mlx_test_guard();
    let body = json!({"prompt": "a song", "seed": 4, "stream": true});
    let (status, _, streamed) = post(app(stub_worker()), body).await;
    assert_eq!(status, StatusCode::OK);
    let mut samples = Vec::new();
    stream_request(
        &mut StubModel::default(),
        &MusicRequest::new("a song", 4),
        &mut |_| Ok(()),
        &mut |piece| {
            samples.extend_from_slice(piece.samples);
            Ok(())
        },
    )
    .expect("a song");
    assert_eq!(
        streamed,
        crate::audio::encode_wav_pcm16(&samples, 1, 2)[44..]
    );
}

#[tokio::test]
async fn a_whole_song_still_has_its_length() {
    let _guard = mlx_test_guard();
    let address = server().await;
    for stream in [None, Some(false)] {
        let body = json!({"prompt": "a song", "stream": stream});
        let seen = read_all(ask(&address, &body).await).await;
        let text = String::from_utf8_lossy(&seen).to_ascii_lowercase();
        assert!(text.contains("content-length: 52\r\n"), "{text}");
        assert!(!text.contains("transfer-encoding"), "{text}");
    }
}
