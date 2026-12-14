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

//! Streamed music requests on the audio worker, with a stub engine that only
//! knows bytes.

use std::pin::Pin;

use http_body::Body;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::server::audio_reply::PcmFormat;

const FORMAT: PcmFormat = PcmFormat {
    sample_rate: 24_000,
    channels: 1,
};

/// Notes what it started and what each request ended with.
#[derive(Clone, Default)]
struct Notes {
    started: Arc<Mutex<Vec<String>>>,
    ended: Arc<Mutex<Vec<String>>>,
}

struct Engine(Notes);

impl Engine {
    fn run(
        prompt: &str,
        cancel: &MusicCancel,
        reply: &mut ReplyProducer,
    ) -> Result<(), AudioModelError> {
        match prompt {
            "early" => return Err(AudioModelError::Inference("early".to_string())),
            "silent" => return Ok(()),
            _ => reply.start(FORMAT),
        }
        reply.send(prompt.as_bytes())?;
        match prompt {
            "late" => Err(AudioModelError::Inference("late".to_string())),
            "panic" => panic!("synthetic"),
            // Until the client stops it, or the worker exits.
            "endless" => loop {
                reply.send(&[0; 100_000])?;
            },
            "wait" => {
                while !cancel.is_set() {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(AudioModelError::Cancelled)
            }
            _ => Ok(()),
        }
    }
}

impl AudioEngine for Engine {
    fn stream_music(
        &mut self,
        request: MusicRequest,
        cancel: &MusicCancel,
        reply: &mut ReplyProducer,
    ) -> Result<(), AudioModelError> {
        lock(&self.0.started).push(request.prompt.clone());
        let result = Self::run(&request.prompt, cancel, reply);
        lock(&self.0.ended).push(format!("{result:?}"));
        result
    }
}

fn worker(queue: usize, timeout: Duration) -> (AudioWorker, Notes) {
    let notes = Notes::default();
    let engine = Engine(notes.clone());
    let worker = AudioWorker::spawn("stream-test", queue, timeout, move || Ok(engine));
    (worker.expect("spawn"), notes)
}

fn stream(worker: &AudioWorker, prompt: &str) -> Result<AudioReply, AudioModelError> {
    worker.stream_music(MusicRequest::new(prompt, 1))
}

async fn next(reply: &mut AudioReply) -> Option<Result<Vec<u8>, ()>> {
    std::future::poll_fn(|cx| Pin::new(&mut *reply).poll_frame(cx))
        .await
        .map(|frame| match frame {
            Ok(frame) => Ok(frame.into_data().expect("data").to_vec()),
            Err(_) => Err(()),
        })
}

/// The start, or the error instead of it.
async fn start(worker: &AudioWorker, prompt: &str) -> Result<AudioReply, AudioModelError> {
    let mut reply = stream(worker, prompt)?;
    assert_eq!(reply.started().await?, FORMAT);
    Ok(reply)
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    for _ in 0..4000 {
        if done() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("waited too long: {what}");
}

#[tokio::test]
async fn the_worker_ends_a_reply_with_what_the_engine_returns() {
    let _guard = mlx_test_guard();
    let (worker, _) = worker(4, Duration::from_secs(30));
    for (prompt, clean) in [("song", true), ("late", false), ("panic", false)] {
        let mut reply = start(&worker, prompt).await.expect("a start");
        let bytes = next(&mut reply).await.expect("a frame").expect("a chunk");
        assert_eq!(bytes, prompt.as_bytes());
        let end = next(&mut reply).await;
        assert_eq!(end, if clean { None } else { Some(Err(())) }, "{prompt}");
    }
    for (prompt, message) in [("early", "early"), ("silent", "no audio")] {
        let Err(error) = start(&worker, prompt).await else {
            panic!("{prompt} has no start");
        };
        assert!(error.to_string().contains(message), "{prompt}: {error}");
    }
    start(&worker, "song").await.expect("the worker goes on");
}

#[tokio::test]
async fn a_client_that_leaves_frees_the_worker() {
    let _guard = mlx_test_guard();
    let (worker, notes) = worker(4, Duration::from_secs(30));
    // One model waits for room, the other is at work.
    for prompt in ["endless", "wait"] {
        let reply = start(&worker, prompt).await.expect("a start");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(lock(&notes.ended).is_empty(), "{prompt} goes on");
        drop(reply);
        until("the engine stops", || !lock(&notes.ended).is_empty()).await;
        let ended = std::mem::take(&mut *lock(&notes.ended));
        assert_eq!(ended, ["Err(Cancelled)"], "{prompt}");
        start(&worker, "song").await.expect("the next song");
        until("the song ends", || !lock(&notes.ended).is_empty()).await;
        lock(&notes.ended).clear();
    }
}

#[tokio::test]
async fn the_queue_holds_streams_like_songs() {
    let _guard = mlx_test_guard();
    let (worker, notes) = worker(1, Duration::from_secs(30));
    let running = start(&worker, "wait").await.expect("a start");
    let left = stream(&worker, "left").expect("one may wait");
    assert!(matches!(
        stream(&worker, "refused"),
        Err(AudioModelError::QueueFull)
    ));
    // The place of a client that left goes to the next one.
    drop(left);
    let mut waiting = stream(&worker, "waiting").expect("the freed place");
    drop(running);
    waiting.started().await.expect("its turn");
    assert_eq!(*lock(&notes.started), ["wait", "waiting"]);
}

#[tokio::test]
async fn the_timeout_counts_the_queue_and_the_stream() {
    let _guard = mlx_test_guard();
    let (worker, notes) = worker(2, Duration::from_millis(200));
    let mut running = start(&worker, "wait").await.expect("a start");
    let mut waiting = stream(&worker, "wait").expect("room");
    assert_eq!(next(&mut running).await, Some(Ok(b"wait".to_vec())));
    assert_eq!(next(&mut running).await, Some(Err(())), "broken off");
    // It may have begun by then, so its audio would be there in time.
    let late = waiting.started().await;
    assert!(
        matches!(late, Ok(FORMAT) | Err(AudioModelError::Timeout)),
        "{late:?}"
    );
    until("both end", || {
        let left = lock(&worker.music_slots)
            .iter()
            .filter(|slot| slot.strong_count() > 0)
            .count();
        left == 0 && lock(&notes.started).len() == lock(&notes.ended).len()
    })
    .await;
}

#[tokio::test]
async fn shutting_down_ends_a_stream() {
    let _guard = mlx_test_guard();
    for prompt in ["endless", "wait"] {
        let (worker, _) = worker(1, Duration::from_secs(30));
        let mut reply = start(&worker, prompt).await.expect("a start");
        let exit =
            tokio::task::spawn_blocking(move || worker.shutdown_and_wait(Duration::from_secs(20)));
        exit.await.expect("join").expect("the worker exits");
        // What waited is gone, so the connection can close.
        assert_eq!(next(&mut reply).await, Some(Err(())), "{prompt}");
    }
}

#[tokio::test]
async fn a_speech_engine_streams_no_music() {
    let _guard = mlx_test_guard();
    struct Speech;
    impl AudioEngine for Speech {}
    let timeout = Duration::from_secs(30);
    let worker = AudioWorker::spawn("stream-test", 1, timeout, || Ok(Speech)).expect("spawn");
    let mut reply = stream(&worker, "song").expect("queued");
    assert!(matches!(
        reply.started().await,
        Err(AudioModelError::KindNotLoaded(AudioModelKind::Music))
    ));
}

#[tokio::test]
async fn a_timeout_longer_than_the_clock_is_none() {
    let _guard = mlx_test_guard();
    let (worker, _) = worker(1, Duration::MAX);
    start(&worker, "song").await.expect("a start");
}
