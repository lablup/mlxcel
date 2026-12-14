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

//! Clients that make the worker wait while other requests do, at the real
//! limits and on a paused clock. The test is the worker, the client and the
//! other requests at once, so nothing here takes real time.

use std::sync::OnceLock;

use super::*;

const STEREO: PcmFormat = PcmFormat {
    sample_rate: 48_000,
    channels: 2,
};
const PLAYBACK: usize = 192_000;
const CHUNK: usize = REPLY_LIMITS.chunk_bytes;
const QUEUE: usize = REPLY_LIMITS.queue_bytes;

/// 72 KiB/s, in songs per song. It is above the slowest rate allowed, and
/// falls 0.616 s behind each second, so 30 s after 49 s.
const SLOW: f64 = 0.384;

struct Song {
    producer: Option<ReplyProducer>,
    reply: AudioReply,
    others_wait: Arc<AtomicBool>,
    /// What the worker still has to send, and how full it keeps the queue.
    left: usize,
    level: usize,
    due: f64,
    taken: usize,
}

impl Song {
    fn new(bytes: usize, level: usize) -> Self {
        let others_wait = Arc::new(AtomicBool::new(true));
        let waits = Arc::clone(&others_wait);
        let (mut producer, reply) =
            AudioReply::pipe(REPLY_LIMITS, None, Arc::default(), move || {
                waits.load(Ordering::Acquire)
            });
        producer.start(STEREO);
        let mut song = Self {
            producer: Some(producer),
            reply,
            others_wait,
            left: bytes,
            level,
            due: 0.0,
            taken: 0,
        };
        song.fill();
        song
    }

    fn fill(&mut self) {
        let Some(producer) = &mut self.producer else {
            return;
        };
        while self.left > 0 && queued(&self.reply.shared) + CHUNK <= self.level {
            let size = self.left.min(CHUNK);
            producer.send(&vec![0; size]).expect("room");
            self.left -= size;
        }
        if self.left == 0 {
            self.finish();
        }
    }

    fn finish(&mut self) {
        self.producer.take().expect("not finished").finish();
    }

    /// Read at `speed` times playback, once every `burst` seconds and never
    /// ahead. Returns after how many seconds the client was cut off.
    async fn play(&mut self, seconds: u64, speed: f64, burst: u64) -> Option<u64> {
        for second in 1..=seconds {
            tokio::time::sleep(Duration::from_secs(1)).await;
            if is_cancelled(&self.reply.shared) {
                return Some(second);
            }
            self.due += speed * PLAYBACK as f64;
            while second % burst == 0
                && !self.reply.is_end_stream()
                && (self.taken + CHUNK) as f64 <= self.due
            {
                let chunk = next(&mut self.reply).await.expect("a frame");
                self.taken += chunk.expect("not cut off").len();
                self.fill();
            }
        }
        None
    }
}

#[tokio::test(start_paused = true)]
async fn a_client_behind_playback_is_cut_off_while_others_wait() {
    // Seconds, speed and whether others wait, one after the other, and when
    // the client is cut off.
    type Phase = (u64, f64, bool);
    let cases: [(&[Phase], Option<u64>); 7] = [
        (&[(200, SLOW, true)], Some(49)),
        // With nobody waiting the limits are the old ones.
        (&[(600, SLOW, false)], None),
        // What was slow before somebody came does not count.
        (&[(100, SLOW, false), (100, SLOW, true)], Some(149)),
        // What was run up survives a gap, and does not grow in it.
        (
            &[(30, SLOW, true), (50, SLOW, false), (100, SLOW, true)],
            Some(99),
        ),
        // 60 s read ahead are used up first, whoever waited then.
        (&[(60, 2.0, true), (300, SLOW, true)], Some(207)),
        (&[(60, 2.0, false), (300, SLOW, true)], Some(207)),
        // Unless they were used up while nobody waited.
        (
            &[(60, 2.0, true), (200, SLOW, false), (100, SLOW, true)],
            Some(309),
        ),
    ];
    for (phases, expected) in cases {
        let mut song = Song::new(usize::MAX, QUEUE);
        let (mut passed, mut cut) = (0, None);
        for &(seconds, speed, others_wait) in phases {
            song.others_wait.store(others_wait, Ordering::Release);
            cut = song.play(seconds, speed, 1).await.map(|at| passed + at);
            passed += seconds;
            if cut.is_some() {
                break;
            }
        }
        // A look may be a second late, at the start of a phase and at its end.
        let fits = match (cut, expected) {
            (Some(cut), Some(expected)) => cut.abs_diff(expected) <= 2,
            (cut, expected) => cut == expected,
        };
        assert!(fits, "{phases:?}: {cut:?} instead of {expected:?}");
        if cut.is_some() {
            assert_eq!(rest(&mut song.reply).await, (vec![], false));
            let mut producer = song.producer.take().expect("at work");
            let error = producer.send(&[0; 4]).expect_err("the worker is free");
            assert!(matches!(error, AudioModelError::Cancelled), "{error}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_client_at_playback_speed_gets_its_song_while_others_wait() {
    // The second has a slow clock, and both read what was played since the
    // last time.
    for (speed, burst) in [(1.0, 1), (0.995, 7)] {
        let bytes = 600 * PLAYBACK;
        let mut song = Song::new(bytes, QUEUE);
        assert_eq!(song.play(620, speed, burst).await, None, "{speed} {burst}");
        assert!(song.reply.is_end_stream());
        assert_eq!(song.taken, bytes);
    }
}

/// There is no worker to wait for any more.
#[tokio::test(start_paused = true)]
async fn a_complete_reply_keeps_its_limits_while_others_wait() {
    let mut song = Song::new(usize::MAX, QUEUE);
    assert_eq!(song.play(47, SLOW, 1).await, None, "29 s behind");
    // The worker ends just before a look finds the client 30 s behind, with
    // the queue as full as it was.
    tokio::time::sleep(Duration::from_millis(900)).await;
    song.finish();
    assert_eq!(song.play(8, 0.0, 1).await, None);
    assert_eq!(queued(&song.reply.shared), QUEUE);
    assert_eq!(song.play(200, SLOW, 1).await, None);
    assert!(song.reply.is_end_stream());

    // The same for a song that was complete from the start.
    song.reply = AudioReply::finished(&vec![0; 2 * QUEUE]);
    (song.due, song.taken) = (0.0, 0);
    assert_eq!(song.play(300, SLOW, 1).await, None);
    assert!(song.reply.is_end_stream());
}

#[tokio::test(start_paused = true)]
async fn a_client_that_does_not_hold_up_the_worker_is_left_alone() {
    let mut song = Song::new(usize::MAX, QUEUE / 2);
    assert_eq!(song.play(300, SLOW, 1).await, None);
    // The worker caught up and waits, but the others have left.
    song.others_wait.store(false, Ordering::Release);
    song.level = QUEUE;
    song.fill();
    assert_eq!(song.play(60, SLOW, 1).await, None);
    // Now it holds somebody up.
    song.others_wait.store(true, Ordering::Release);
    let cut = song.play(5, SLOW, 1).await;
    assert!(cut.is_some_and(|at| at <= 2), "{cut:?}");
}

/// The answer takes the locks of the queue, under which replies are locked.
#[tokio::test(start_paused = true)]
async fn the_queue_is_asked_without_the_lock_and_only_while_audio_is_made() {
    let shared: Arc<OnceLock<Arc<Shared>>> = Arc::default();
    let unlocked: Arc<Mutex<Vec<bool>>> = Arc::default();
    let (probed, seen) = (Arc::clone(&shared), Arc::clone(&unlocked));
    let (mut producer, reply) = AudioReply::pipe(REPLY_LIMITS, None, Arc::default(), move || {
        let free = probed
            .get()
            .is_some_and(|shared| shared.state.try_lock().is_ok());
        seen.lock().expect("probe").push(free);
        true
    });
    assert!(shared.set(Arc::clone(&reply.shared)).is_ok());
    let asked = || std::mem::take(&mut *unlocked.lock().expect("probe"));
    let pause = || tokio::time::sleep(Duration::from_millis(5_500));
    // It waits in the queue itself.
    pause().await;
    assert!(asked().is_empty());
    producer.start(STEREO);
    producer.send(&[0; 4]).expect("room");
    pause().await;
    let answers = asked();
    assert!((5..=6).contains(&answers.len()), "{answers:?}");
    assert!(answers.iter().all(|free| *free), "{answers:?}");
    producer.finish();
    pause().await;
    assert!(asked().is_empty());
}
