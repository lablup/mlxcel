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

//! Music requests on the audio worker: cancellation, timeout, queue.

use std::sync::atomic::AtomicUsize;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::{MusicOutput, MusicRequest};

/// Counts the songs it starts. Prompt `wait` runs until it is cancelled.
struct Engine {
    started: Arc<AtomicUsize>,
}

impl AudioEngine for Engine {
    fn generate_music(
        &mut self,
        request: MusicRequest,
        cancel: &MusicCancel,
    ) -> Result<GeneratedMusic, AudioModelError> {
        self.started.fetch_add(1, Ordering::SeqCst);
        if request.prompt == "wait" {
            let started = std::time::Instant::now();
            while !cancel.is_set() {
                assert!(started.elapsed() < Duration::from_secs(20), "not cancelled");
                thread::sleep(Duration::from_millis(1));
            }
            return Err(AudioModelError::Cancelled);
        }
        Ok(GeneratedMusic {
            output: MusicOutput {
                samples: vec![0.0; 2],
                sample_rate: 48_000,
                channels: 2,
                plan: String::new(),
                score: None,
                tokens: vec![1],
                stages: Vec::new(),
                warnings: Vec::new(),
            },
            seed: request.seed,
            level: crate::audio::loudness::LoudnessGain {
                loudness: None,
                gain: 1.0,
            },
        })
    }
}

fn worker(queue: usize, timeout: Duration) -> (AudioWorker, Arc<AtomicUsize>) {
    let started = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&started);
    let worker = AudioWorker::spawn("music-test", queue, timeout, move || {
        Ok(Engine { started: count })
    })
    .expect("spawn");
    (worker, started)
}

fn flag() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

fn request(prompt: &str) -> MusicRequest {
    MusicRequest::new(prompt, 3)
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let started = std::time::Instant::now();
    while !done() {
        assert!(started.elapsed() < Duration::from_secs(20), "{what}");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn the_timeout_cancels_the_song_and_the_next_one_runs() {
    let _guard = mlx_test_guard();
    let (worker, _) = worker(2, Duration::from_millis(50));
    let cancelled = flag();
    let result = worker.generate_music(request("wait"), Arc::clone(&cancelled));
    assert!(
        matches!(result, Err(AudioModelError::Timeout)),
        "{result:?}"
    );
    assert!(cancelled.load(Ordering::SeqCst));
    // Runs only once the first one has stopped. The short timeout may hit
    // it on a loaded machine, so it is asked again.
    wait_until("the next song", || {
        worker.generate_music(request("song"), flag()).is_ok()
    });
}

#[test]
fn a_caller_can_cancel_a_running_song() {
    let _guard = mlx_test_guard();
    let (worker, started) = worker(2, Duration::from_secs(30));
    let cancelled = flag();
    thread::scope(|scope| {
        let song = scope.spawn(|| worker.generate_music(request("wait"), Arc::clone(&cancelled)));
        wait_until("the song starts", || started.load(Ordering::SeqCst) == 1);
        cancelled.store(true, Ordering::Release);
        let result = song.join().expect("join");
        assert!(matches!(result, Err(AudioModelError::Cancelled)));
    });
    let music = worker
        .generate_music(request("song"), flag())
        .expect("the next song");
    assert_eq!(music.seed, 3);
}

#[test]
fn a_full_queue_is_refused_and_a_cancelled_waiter_never_starts() {
    let _guard = mlx_test_guard();
    let (worker, started) = worker(1, Duration::from_secs(30));
    let (running, waiting) = (flag(), flag());
    thread::scope(|scope| {
        let first = scope.spawn(|| worker.generate_music(request("wait"), Arc::clone(&running)));
        wait_until("the first song starts", || {
            started.load(Ordering::SeqCst) == 1
        });
        let second = scope.spawn(|| worker.generate_music(request("song"), Arc::clone(&waiting)));
        // The queue holds one request; from then on others are refused. A
        // probe that still got in is cancelled already and never starts.
        wait_until("the queue is full", || {
            let probe = Arc::new(AtomicBool::new(true));
            let (respond, _reply) = mpsc::channel();
            let job = MusicJob {
                request: request("song"),
                cancel: MusicCancel {
                    request: probe,
                    worker: flag(),
                },
                reply: MusicReply::Whole(respond),
            };
            let command = AudioCommand::Music(Arc::new(Mutex::new(Some(job))));
            matches!(worker.dispatch(command), Err(AudioModelError::QueueFull))
        });
        waiting.store(true, Ordering::Release);
        running.store(true, Ordering::Release);
        assert!(first.join().expect("join").is_err());
        // Either refused, when a probe took its place, or cancelled.
        let result = second.join().expect("join");
        assert!(
            matches!(
                result,
                Err(AudioModelError::Cancelled | AudioModelError::QueueFull)
            ),
            "{result:?}"
        );
    });
    assert_eq!(started.load(Ordering::SeqCst), 1, "only the first started");
    wait_until("the next song", || {
        worker.generate_music(request("song"), flag()).is_ok()
    });
}

#[test]
fn a_request_takes_the_place_of_one_whose_client_left() {
    let _guard = mlx_test_guard();
    let (worker, started) = worker(2, Duration::from_secs(30));
    let (running, left, waiting) = (flag(), flag(), flag());
    let queued = |count| {
        let slots = lock(&worker.music_slots);
        slots
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|slot| lock(slot).is_some())
            .count()
            == count
    };
    thread::scope(|scope| {
        let first = scope.spawn(|| worker.generate_music(request("wait"), Arc::clone(&running)));
        wait_until("the first song starts", || {
            started.load(Ordering::SeqCst) == 1
        });
        let leaver = scope.spawn(|| worker.generate_music(request("song"), Arc::clone(&left)));
        wait_until("one waits", || queued(1));
        let waiter = scope.spawn(|| worker.generate_music(request("song"), Arc::clone(&waiting)));
        wait_until("two wait", || queued(2));
        // Both places are held by clients that are still there.
        assert!(matches!(
            worker.generate_music(request("song"), flag()),
            Err(AudioModelError::QueueFull)
        ));

        left.store(true, Ordering::Release);
        let late = scope.spawn(|| worker.generate_music(request("song"), flag()));
        // Answered while the first song still runs.
        let result = leaver.join().expect("join");
        assert!(
            matches!(result, Err(AudioModelError::Cancelled)),
            "{result:?}"
        );
        assert_eq!(started.load(Ordering::SeqCst), 1);
        assert!(matches!(
            worker.generate_music(request("song"), flag()),
            Err(AudioModelError::QueueFull)
        ));

        running.store(true, Ordering::Release);
        assert!(first.join().expect("join").is_err());
        late.join().expect("join").expect("the late song");
        waiter.join().expect("join").expect("the waiting song");
    });
    assert_eq!(started.load(Ordering::SeqCst), 3);
}

#[test]
fn a_late_request_does_not_pass_those_that_wait() {
    let _guard = mlx_test_guard();
    /// Notes the seeds of the songs it starts; the first runs until cancelled.
    struct Notes(Arc<Mutex<Vec<u64>>>);
    impl AudioEngine for Notes {
        fn generate_music(
            &mut self,
            request: MusicRequest,
            cancel: &MusicCancel,
        ) -> Result<GeneratedMusic, AudioModelError> {
            lock(&self.0).push(request.seed);
            let started = std::time::Instant::now();
            while request.seed == 0 && !cancel.is_set() {
                assert!(started.elapsed() < Duration::from_secs(20), "not cancelled");
                thread::sleep(Duration::from_millis(1));
            }
            Err(AudioModelError::Cancelled)
        }
    }

    let seeds: Arc<Mutex<Vec<u64>>> = Arc::default();
    let noted = Arc::clone(&seeds);
    let worker = AudioWorker::spawn("music-test", 4, Duration::from_secs(30), move || {
        Ok(Notes(noted))
    })
    .expect("spawn");
    let send = |seed, cancelled: &Arc<AtomicBool>| {
        let (respond, reply) = mpsc::channel();
        let job = MusicJob {
            request: MusicRequest::new("song", seed),
            cancel: MusicCancel {
                request: Arc::clone(cancelled),
                worker: flag(),
            },
            reply: MusicReply::Whole(respond),
        };
        worker.dispatch_music(job).map(|()| reply)
    };
    let (running, first_left, second_left, stays) = (flag(), flag(), flag(), flag());
    let mut replies = vec![send(0, &running).expect("starts")];
    wait_until("the first song starts", || lock(&seeds).len() == 1);
    for (seed, cancelled) in [
        (1, &first_left),
        (2, &stays),
        (3, &second_left),
        (4, &stays),
    ] {
        replies.push(send(seed, cancelled).expect("waits"));
    }
    assert!(matches!(send(9, &stays), Err(AudioModelError::QueueFull)));

    // Each one that left makes room for one request, at the end of the line.
    first_left.store(true, Ordering::Release);
    second_left.store(true, Ordering::Release);
    replies.push(send(5, &stays).expect("the room of 1"));
    replies.push(send(6, &stays).expect("the room of 3"));
    assert!(matches!(send(9, &stays), Err(AudioModelError::QueueFull)));
    assert_eq!(*lock(&seeds), [0], "the first song still runs");

    running.store(true, Ordering::Release);
    for reply in replies {
        let result = reply
            .recv_timeout(Duration::from_secs(20))
            .expect("a reply");
        assert!(matches!(result, Err(AudioModelError::Cancelled)));
        // One reply each.
        assert!(reply.recv_timeout(Duration::from_secs(20)).is_err());
    }
    assert_eq!(*lock(&seeds), [0, 2, 4, 5, 6]);
}

#[test]
fn shutting_down_cancels_a_running_song() {
    let _guard = mlx_test_guard();
    let (worker, started) = worker(1, Duration::from_secs(30));
    thread::scope(|scope| {
        let song = scope.spawn(|| worker.generate_music(request("wait"), flag()));
        wait_until("the song starts", || started.load(Ordering::SeqCst) == 1);
        worker
            .shutdown_and_wait(Duration::from_secs(20))
            .expect("the worker exits");
        assert!(song.join().expect("join").is_err());
    });
}

#[test]
fn a_speech_engine_makes_no_music() {
    let _guard = mlx_test_guard();
    struct Speech;
    impl AudioEngine for Speech {}
    let worker =
        AudioWorker::spawn("music-test", 1, Duration::from_secs(30), || Ok(Speech)).expect("spawn");
    let result = worker.generate_music(request("song"), flag());
    assert!(matches!(
        result,
        Err(AudioModelError::KindNotLoaded(AudioModelKind::Music))
    ));
}
