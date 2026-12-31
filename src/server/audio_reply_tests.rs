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

//! The reply pipe on its own. Tests of time run on a paused clock; tests where
//! a worker waits for room use a thread and a short limit.

use std::sync::atomic::AtomicUsize;
use std::thread;

use super::*;

#[path = "audio_reply_pace_tests.rs"]
mod pace;

const FORMAT: PcmFormat = PcmFormat {
    sample_rate: 24_000,
    channels: 1,
};

/// 8 bytes wait at most, in chunks of 4. The client may stop for 10 s, and
/// must take 2 bytes a second after 20 s.
const SMALL: ReplyLimits = ReplyLimits {
    chunk_bytes: 4,
    queue_bytes: 8,
    idle: Duration::from_secs(10),
    bytes_per_second: 2,
    grace: Duration::from_secs(20),
};

fn pipe(limits: ReplyLimits, seconds: u64) -> (ReplyProducer, AudioReply) {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    AudioReply::pipe(limits, Some(deadline), Arc::default(), || false)
}

async fn next(reply: &mut AudioReply) -> Option<Result<Bytes, AudioReplyBroken>> {
    std::future::poll_fn(|cx| Pin::new(&mut *reply).poll_frame(cx))
        .await
        .map(|frame| frame.map(|frame| frame.into_data().expect("data")))
}

async fn rest(reply: &mut AudioReply) -> (Vec<u8>, bool) {
    let mut bytes = Vec::new();
    loop {
        match next(reply).await {
            Some(Ok(chunk)) => bytes.extend_from_slice(&chunk),
            Some(Err(AudioReplyBroken)) => return (bytes, false),
            None => return (bytes, true),
        }
    }
}

fn queued(shared: &Shared) -> usize {
    let state = shared.lock();
    assert_eq!(
        state.queued,
        state.chunks.iter().map(Bytes::len).sum::<usize>()
    );
    state.queued
}

fn is_cancelled(shared: &Shared) -> bool {
    shared.cancelled.load(Ordering::Acquire)
}

#[tokio::test]
async fn bytes_arrive_in_order_and_the_length_stays_unknown() {
    let (mut producer, reply) = pipe(SMALL, 60);
    let completed = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&completed);
    let mut reply = reply.on_complete(move || {
        count.fetch_add(1, Ordering::SeqCst);
    });
    let sent: Vec<u8> = (0..=255).collect();
    let bytes = sent.clone();
    let worker = thread::spawn(move || {
        producer.start(FORMAT);
        // Pieces that do not match the chunks, and an empty one.
        for piece in bytes.chunks(37) {
            producer.send(piece).expect("the client reads");
            producer.send(&[]).expect("nothing");
        }
        producer.finish();
    });
    assert_eq!(reply.started().await.expect("a start"), FORMAT);
    assert_eq!(reply.size_hint().exact(), None);
    assert_eq!(rest(&mut reply).await, (sent, true));
    worker.join().expect("join");
    assert!(reply.is_end_stream());
    assert_eq!(completed.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_full_queue_makes_the_worker_wait() {
    let (mut producer, mut reply) = pipe(SMALL, 60);
    let shared = Arc::clone(&reply.shared);
    let sent = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&sent);
    let worker = thread::spawn(move || {
        producer.start(FORMAT);
        for _ in 0..10 {
            producer.send(&[1; 4]).expect("the client reads");
            count.fetch_add(4, Ordering::SeqCst);
        }
        producer.finish();
    });
    reply.started().await.expect("a start");
    for taken in 0..10usize {
        let full = (taken * 4 + 8).min(40);
        for _ in 0..4000 {
            if sent.load(Ordering::SeqCst) == full {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        // Longer than the worker sleeps between two looks at its flags.
        tokio::time::sleep(FLAG_INTERVAL + Duration::from_millis(10)).await;
        assert_eq!(sent.load(Ordering::SeqCst), full, "after {taken} chunks");
        assert!(queued(&shared) <= SMALL.queue_bytes);
        assert_eq!(next(&mut reply).await, Some(Ok(Bytes::from(vec![1; 4]))));
    }
    assert_eq!(next(&mut reply).await, None);
    worker.join().expect("join");
}

#[tokio::test]
async fn a_chunk_larger_than_the_queue_still_passes() {
    let limits = ReplyLimits {
        chunk_bytes: 100,
        ..SMALL
    };
    let (mut producer, mut reply) = pipe(limits, 60);
    producer.start(FORMAT);
    producer.send(&[1; 50]).expect("an empty queue takes it");
    producer.finish();
    assert_eq!(rest(&mut reply).await.0.len(), 50);
}

#[tokio::test]
async fn an_error_before_the_start_is_the_callers() {
    let (producer, mut reply) = pipe(SMALL, 60);
    producer.fail(AudioModelError::QueueFull);
    let error = reply.started().await.expect_err("no start");
    assert!(matches!(error, AudioModelError::QueueFull), "{error}");

    let (producer, mut reply) = pipe(SMALL, 60);
    producer.finish();
    let error = reply.started().await.expect_err("no audio");
    assert!(matches!(error, AudioModelError::Inference(_)), "{error}");

    let (producer, mut reply) = pipe(SMALL, 60);
    drop(producer);
    let error = reply.started().await.expect_err("the worker is gone");
    assert!(error.to_string().contains("worker stopped"), "{error}");
}

/// `start` alone promises nothing, and neither does audio that is gone again.
#[tokio::test(start_paused = true)]
async fn without_audio_for_the_client_the_error_is_the_callers() {
    for bytes in [0, 8] {
        let (mut producer, mut reply) = pipe(SMALL, 5);
        producer.start(FORMAT);
        producer.send(&vec![0; bytes]).expect("room");
        tokio::time::sleep(Duration::from_millis(5_100)).await;
        producer.fail(AudioModelError::Cancelled);
        let error = reply.started().await.expect_err("too late");
        assert!(matches!(error, AudioModelError::Timeout), "{error}");

        let (mut producer, mut reply) = pipe(SMALL, 5);
        producer.start(FORMAT);
        producer.send(&vec![0; bytes]).expect("room");
        producer.fail(AudioModelError::Cancelled);
        let error = reply.started().await.expect_err("the worker exits");
        assert!(matches!(error, AudioModelError::Cancelled), "{error}");
    }
    let (mut producer, mut reply) = pipe(SMALL, 5);
    producer.start(FORMAT);
    let waiting = tokio::time::timeout(Duration::from_secs(1), reply.started());
    assert!(waiting.await.is_err(), "no audio yet");
    producer.fail(AudioModelError::Inference("broke".into()));
    let error = reply.started().await.expect_err("no audio");
    assert!(error.to_string().contains("broke"), "{error}");
}

/// The log has each broken reply that the caller does not hear of.
#[tokio::test]
async fn a_broken_reply_is_logged_unless_the_caller_gets_the_error() {
    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Log {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().expect("log").extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || writer.clone())
        .finish();
    let dispatch = tracing::Dispatch::new(subscriber);
    // With one subscriber alive, a test on another thread that logs the line
    // first would turn it off for the whole process.
    let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _guard = tracing::dispatcher::set_default(&dispatch);
    // Bytes sent, whether the caller has seen the start, whether the worker
    // exits, and whether the log says so.
    for (bytes, started, exits, logged) in [
        (0, false, false, false),
        (4, false, true, false),
        (4, false, false, true),
        (4, true, true, true),
        (4, true, false, true),
    ] {
        let (mut producer, mut reply) = pipe(SMALL, 60);
        producer.start(FORMAT);
        producer.send(&vec![0; bytes]).expect("room");
        if started {
            reply.started().await.expect("audio");
        }
        producer.fail(if exits {
            AudioModelError::Cancelled
        } else {
            AudioModelError::Inference("broke".into())
        });
        let lines = std::mem::take(&mut *log.0.lock().expect("log"));
        let lines = String::from_utf8(lines).expect("text");
        let found = lines.matches("audio reply broken off").count();
        assert_eq!(found, usize::from(logged), "{bytes} {started} {exits}");
        assert_eq!(reply.started().await.is_err(), exits || bytes == 0);
    }
}

#[tokio::test]
async fn an_error_after_the_start_follows_the_audio_that_waits() {
    for dropped in [false, true] {
        let (mut producer, reply) = pipe(SMALL, 60);
        let mut reply = reply.on_complete(|| panic!("not complete"));
        producer.start(FORMAT);
        producer.send(&[1, 2, 3, 4, 5]).expect("room");
        if dropped {
            drop(producer);
        } else {
            producer.fail(AudioModelError::Inference("broke".into()));
        }
        reply.started().await.expect("it did start");
        assert!(!reply.is_end_stream());
        assert_eq!(rest(&mut reply).await, (vec![1, 2, 3, 4, 5], false));
        assert!(!reply.is_end_stream());
    }
}

#[tokio::test]
async fn a_client_that_leaves_frees_a_waiting_worker() {
    let (mut producer, mut reply) = pipe(SMALL, 60);
    let shared = Arc::clone(&reply.shared);
    let cancelled = producer.cancelled();
    let worker = thread::spawn(move || {
        producer.start(FORMAT);
        let result = producer.send(&[0; 1000]);
        if let Err(error) = result {
            producer.fail(error);
            return true;
        }
        false
    });
    reply.started().await.expect("a start");
    next(&mut reply).await;
    assert!(!cancelled.load(Ordering::Acquire));
    drop(reply);
    assert!(cancelled.load(Ordering::Acquire));
    assert!(worker.join().expect("join"), "the worker was told");
    assert_eq!(queued(&shared), 0);
}

#[tokio::test]
async fn a_worker_that_exits_drops_what_waits() {
    let stopping = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + Duration::from_secs(60);
    let (mut producer, mut reply) =
        AudioReply::pipe(SMALL, Some(deadline), Arc::clone(&stopping), || false);
    let shared = Arc::clone(&reply.shared);
    let worker = thread::spawn(move || {
        producer.start(FORMAT);
        let error = producer.send(&[0; 1000]).expect_err("the worker exits");
        producer.fail(error);
    });
    reply.started().await.expect("a start");
    stopping.store(true, Ordering::Release);
    worker.join().expect("join");
    assert_eq!(queued(&shared), 0);
    assert_eq!(rest(&mut reply).await, (vec![], false));
}

#[tokio::test(start_paused = true)]
async fn the_deadline_covers_the_worker_and_not_the_tail() {
    // Before the start: an error with a status.
    let (producer, mut reply) = pipe(SMALL, 5);
    let began = Instant::now();
    let error = reply.started().await.expect_err("too late");
    assert!(matches!(error, AudioModelError::Timeout), "{error}");
    assert_eq!(began.elapsed().as_secs(), 5);
    assert!(is_cancelled(&reply.shared));
    drop(producer);

    // After it: a broken body, at once.
    let (mut producer, mut reply) = pipe(SMALL, 5);
    producer.start(FORMAT);
    producer.send(&[0; 8]).expect("room");
    tokio::time::sleep(Duration::from_millis(5_100)).await;
    assert!(producer.send(&[0; 4]).is_err());
    assert_eq!(rest(&mut reply).await, (vec![], false));

    // A worker that was in time leaves the client its own time.
    let (mut producer, mut reply) = pipe(SMALL, 5);
    producer.start(FORMAT);
    producer.send(&[0; 8]).expect("room");
    producer.finish();
    tokio::time::sleep(Duration::from_secs(9)).await;
    assert_eq!(rest(&mut reply).await, (vec![0; 8], true));
}

#[tokio::test(start_paused = true)]
async fn a_client_that_stops_reading_is_given_up() {
    for whole in [false, true] {
        let (producer, reply) = if whole {
            (None, AudioReply::finished_within(SMALL, &[0; 1000]))
        } else {
            let (mut producer, reply) = pipe(SMALL, 600);
            producer.start(FORMAT);
            producer.send(&[0; 8]).expect("room");
            (Some(producer), reply)
        };
        let mut reply = reply.on_complete(|| panic!("not complete"));
        tokio::time::sleep(Duration::from_secs(8)).await;
        assert!(next(&mut reply).await.expect("a chunk").is_ok());
        // Every chunk taken starts the time again.
        tokio::time::sleep(Duration::from_millis(9_900)).await;
        assert!(queued(&reply.shared) > 0, "whole: {whole}");
        assert!(!is_cancelled(&reply.shared));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(queued(&reply.shared), 0, "whole: {whole}");
        assert!(is_cancelled(&reply.shared));
        if let Some(mut producer) = producer {
            assert!(producer.send(&[0; 4]).is_err());
        }
        assert!(!reply.is_end_stream());
        assert_eq!(rest(&mut reply).await, (vec![], false));
    }
}

/// The worker is gone, but the audio it left has the same limits as any other.
#[tokio::test(start_paused = true)]
async fn the_tail_of_a_failed_worker_is_given_up_too() {
    for (pause, taken) in [(None, 0), (Some(8_000), 1)] {
        let (mut producer, mut reply) = pipe(SMALL, 600);
        producer.start(FORMAT);
        producer.send(&[0; 8]).expect("room");
        producer.fail(AudioModelError::Inference("broke".into()));
        if let Some(pause) = pause {
            tokio::time::sleep(Duration::from_millis(pause)).await;
            assert!(next(&mut reply).await.expect("a chunk").is_ok());
        }
        tokio::time::sleep(Duration::from_millis(9_900)).await;
        assert_eq!(queued(&reply.shared), 8 - 4 * taken, "still waits");
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(queued(&reply.shared), 0, "given back");
        assert_eq!(rest(&mut reply).await, (vec![], false));
    }
}

#[tokio::test(start_paused = true)]
async fn a_client_below_the_slowest_rate_is_given_up() {
    // 4 bytes every `pause` seconds; 2 bytes a second are asked for.
    for (pause, passes) in [(1_900, true), (3_000, false)] {
        let mut reply = AudioReply::finished_within(SMALL, &[0; 400]);
        let began = Instant::now();
        let mut complete = true;
        while complete && !reply.is_end_stream() {
            tokio::time::sleep(Duration::from_millis(pause)).await;
            complete = next(&mut reply).await.expect("a frame").is_ok();
        }
        assert_eq!(complete, passes, "every {pause} ms");
        // Never longer than the grace and the size at that rate.
        assert!(began.elapsed() <= Duration::from_secs(20 + 400 / 2));
    }
}

#[tokio::test(start_paused = true)]
async fn a_slow_worker_is_not_the_clients_fault() {
    let (mut producer, mut reply) = pipe(SMALL, 10_000);
    producer.start(FORMAT);
    for _ in 0..50 {
        producer.send(&[0; 4]).expect("the client reads");
        assert!(next(&mut reply).await.expect("a frame").is_ok());
        tokio::time::sleep(Duration::from_secs(60)).await;
    }
    producer.finish();
    assert_eq!(next(&mut reply).await, None);
}

#[tokio::test]
async fn a_finished_reply_has_a_length_and_gives_memory_back() {
    let bytes: Vec<u8> = (0..10).collect();
    let mut reply = AudioReply::finished_within(SMALL, &bytes);
    let mut left = 10;
    assert!(!reply.is_end_stream());
    for size in [4, 4, 2] {
        assert_eq!(reply.size_hint().exact(), Some(left));
        let chunk = next(&mut reply).await.expect("a frame").expect("a chunk");
        assert_eq!(chunk.len(), size);
        left -= size as u64;
        assert_eq!(queued(&reply.shared), left as usize);
    }
    assert!(reply.is_end_stream());
    assert_eq!(reply.size_hint().exact(), Some(0));
    assert_eq!(next(&mut reply).await, None);

    let empty = AudioReply::finished(&[]);
    assert!(empty.is_end_stream());
}

/// hyper asks `is_end_stream` after each chunk, and polls no more once it is
/// true.
#[tokio::test]
async fn a_worker_that_finishes_after_the_last_chunk_was_taken_completes() {
    let (mut producer, reply) = pipe(SMALL, 60);
    let completed = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&completed);
    let mut reply = reply.on_complete(move || {
        count.fetch_add(1, Ordering::SeqCst);
    });
    producer.start(FORMAT);
    producer.send(&[0; 4]).expect("room");
    assert!(next(&mut reply).await.expect("a chunk").is_ok());
    producer.finish();
    assert!(!reply.is_end_stream(), "one more poll is needed");
    assert_eq!(next(&mut reply).await, None);
    assert!(reply.is_end_stream());
    assert_eq!(completed.load(Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn a_finished_reply_that_was_given_up_has_no_length() {
    let mut reply = AudioReply::finished_within(SMALL, &[0; 100]);
    assert_eq!(reply.size_hint().exact(), Some(100));
    tokio::time::sleep(Duration::from_secs(11)).await;
    // Zero would make an empty reply look complete.
    assert_eq!(reply.size_hint().exact(), None);
    assert_eq!(rest(&mut reply).await, (vec![], false));
}

/// The transport loses what it still holds when the body fails.
#[tokio::test(start_paused = true)]
async fn the_error_waits_until_the_transport_has_written() {
    // The client reads on, stops, or the server exits.
    for (written, exits) in [(true, false), (false, false), (false, true)] {
        let (mut producer, reply) = pipe(SMALL, 600);
        let mut reply = reply.on_complete(|| panic!("not complete"));
        producer.start(FORMAT);
        producer.send(&[0; 4]).expect("room");
        let held = next(&mut reply).await.expect("a frame").expect("a chunk");
        tokio::time::sleep(Duration::from_secs(15)).await;
        let began = Instant::now();
        producer.fail(if exits {
            AudioModelError::Cancelled
        } else {
            AudioModelError::Inference("broke".into())
        });
        let writing = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(5)).await;
            if written {
                drop(held);
            } else {
                std::future::pending::<()>().await;
            }
        });
        assert_eq!(next(&mut reply).await, Some(Err(AudioReplyBroken)));
        // Until it is written, the idle limit, or at once.
        let waited = match (written, exits) {
            (true, _) => 5,
            (false, false) => 10,
            (false, true) => 0,
        };
        assert_eq!(began.elapsed().as_secs(), waited, "{written} {exits}");
        writing.abort();
    }
}

/// The same for a chunk that was taken after the worker had failed.
#[tokio::test(start_paused = true)]
async fn the_last_chunk_is_not_held_forever() {
    let (mut producer, mut reply) = pipe(SMALL, 600);
    producer.start(FORMAT);
    producer.send(&[0; 4]).expect("room");
    producer.fail(AudioModelError::Inference("broke".into()));
    let _held = next(&mut reply).await;
    let began = Instant::now();
    assert_eq!(next(&mut reply).await, Some(Err(AudioReplyBroken)));
    assert_eq!(began.elapsed().as_secs(), 10);
}

/// Notes whether the reply was unlocked each time it was woken.
struct LockProbe {
    shared: Arc<Shared>,
    unlocked: Mutex<Vec<bool>>,
}

impl std::task::Wake for LockProbe {
    fn wake(self: Arc<Self>) {
        let unlocked = self.shared.state.try_lock().is_ok();
        self.unlocked.lock().expect("probe").push(unlocked);
    }
}

#[tokio::test]
async fn nobody_is_woken_under_the_lock() {
    let (mut producer, mut reply) = pipe(SMALL, 60);
    let probe = Arc::new(LockProbe {
        shared: Arc::clone(&reply.shared),
        unlocked: Mutex::default(),
    });
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut reply).poll_frame(&mut cx).is_pending());
    producer.start(FORMAT);
    producer.send(&[0; 4]).expect("room");
    let chunk = Pin::new(&mut reply).poll_frame(&mut cx);
    assert!(chunk.is_ready());
    assert!(Pin::new(&mut reply).poll_frame(&mut cx).is_pending());
    producer.fail(AudioModelError::Inference("broke".into()));
    assert!(Pin::new(&mut reply).poll_frame(&mut cx).is_pending());
    drop(chunk);
    assert!(Pin::new(&mut reply).poll_frame(&mut cx).is_ready());
    assert_eq!(*probe.unlocked.lock().expect("probe"), [true; 3]);
}

/// The audio a client gets over its own HTTP/1.1 connection when the worker
/// had failed before the transport looked at the reply. It reads nothing for
/// `pause`.
async fn over_a_socket(audio: Vec<u8>, pause: Duration) -> Vec<u8> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use crate::server::listen::{ServeOptions, serve};
    use crate::server::transport::{HttpTimeouts, ListenTarget};

    let handler = move || async move {
        let (mut producer, reply) = AudioReply::pipe(REPLY_LIMITS, None, Arc::default(), || false);
        producer.start(FORMAT);
        producer.send(&audio).expect("room");
        producer.fail(AudioModelError::Inference("broke".into()));
        axum::body::Body::new(reply)
    };
    let app = axum::Router::new().route("/", axum::routing::get(handler));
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
    let address = address.rsplit("//").next().expect("a host");
    let mut socket = tokio::net::TcpStream::connect(address)
        .await
        .expect("connect");
    let request = b"GET / HTTP/1.1\r\nhost: t\r\n\r\n";
    socket.write_all(request).await.expect("send");
    tokio::time::sleep(pause).await;
    let mut seen = Vec::new();
    let read = socket.read_to_end(&mut seen);
    let _ = tokio::time::timeout(Duration::from_secs(20), read)
        .await
        .expect("the connection ends");

    let end = |bytes: &[u8], mark: &[u8]| bytes.windows(mark.len()).position(|at| at == mark);
    let mut left = &seen[end(&seen, b"\r\n\r\n").map_or(seen.len(), |at| at + 4)..];
    let mut audio = Vec::new();
    while let Some(line) = end(&left[..left.len().min(20)], b"\r\n") {
        let size = std::str::from_utf8(&left[..line]).expect("a size");
        let size = usize::from_str_radix(size, 16).expect("a size");
        assert_ne!(size, 0, "the reply looks complete");
        let chunk = &left[line + 2..];
        audio.extend_from_slice(&chunk[..size.min(chunk.len())]);
        left = &chunk[(size + 2).min(chunk.len())..];
    }
    audio
}

#[tokio::test]
async fn audio_the_transport_took_is_sent_before_the_error() {
    // The second is more than the sockets hold, so the transport waits for the
    // client with its buffer full.
    for (size, pause) in [(4, 0), (6 << 20, 300)] {
        let audio: Vec<u8> = (0..size).map(|at: usize| (at / 7) as u8).collect();
        let seen = over_a_socket(audio.clone(), Duration::from_millis(pause)).await;
        assert_eq!(seen.len(), audio.len());
        assert!(seen == audio, "other bytes");
    }
}
