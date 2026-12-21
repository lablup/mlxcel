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

//! The idle-wake admission window (Gemma 4 sm_100 report, Step 80).

use super::{parse_admission_coalesce_us, receive_burst};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[test]
fn the_window_setting_parses_microseconds_and_zero_turns_it_off() {
    assert_eq!(
        parse_admission_coalesce_us(Some("2000")),
        Some(Duration::from_micros(2000))
    );
    assert_eq!(
        parse_admission_coalesce_us(Some(" 500 ")),
        Some(Duration::from_micros(500))
    );
    assert_eq!(parse_admission_coalesce_us(Some("0")), None);
    assert_eq!(
        parse_admission_coalesce_us(None),
        Some(Duration::from_millis(5))
    );
}

// Each delay starts at the previous arrival. An exhausted script leaves
// the channel open: silence is a timeout, not a disconnection.
fn scripted_burst(gap_ms: u64, delays_ms: &[u64]) -> (Vec<usize>, Duration) {
    let start = Instant::now();
    let clock = std::cell::Cell::new(start);
    let mut arrivals = delays_ms.iter().enumerate();
    let mut got = Vec::new();
    let stopped = super::receive_burst_with(
        Duration::from_millis(gap_ms),
        || clock.get(),
        |wait| {
            assert!(!wait.is_zero());
            if let Some((index, &delay)) = arrivals.next() {
                let delay = Duration::from_millis(delay);
                if delay <= wait {
                    clock.set(clock.get() + delay);
                    return Ok(index);
                }
            }
            clock.set(clock.get() + wait);
            Err(mpsc::RecvTimeoutError::Timeout)
        },
        |msg| {
            got.push(msg);
            false
        },
    );
    assert!(!stopped);
    (got, clock.get() - start)
}

#[test]
fn a_burst_spaced_under_the_gap_is_received_whole() {
    // The third message is well past the first gap. Each arrival renews it.
    let (got, elapsed) = scripted_burst(50, &[40, 40, 40]);
    assert_eq!(got, vec![0, 1, 2]);
    assert_eq!(elapsed, Duration::from_millis(170));
}

#[test]
fn a_silence_longer_than_the_gap_ends_the_window() {
    let (got, elapsed) = scripted_burst(5, &[6]);
    assert!(got.is_empty(), "the late message is left for the next tick");
    assert_eq!(elapsed, Duration::from_millis(5));
}

#[test]
fn the_window_is_capped_at_four_gaps_under_a_steady_stream() {
    // At 36 ms only 4 ms remain, even though every spacing is below 10 ms.
    let (got, elapsed) = scripted_burst(10, &[6; 8]);
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(elapsed, Duration::from_millis(40));

    // Hitting the deadline exactly must not start another receive.
    let (got, elapsed) = scripted_burst(10, &[8; 6]);
    assert_eq!(got, vec![0, 1, 2, 3, 4]);
    assert_eq!(elapsed, Duration::from_millis(40));
}

#[test]
fn an_open_empty_channel_times_out_without_stopping() {
    let (tx, rx) = mpsc::channel::<i32>();
    let gap = Duration::from_millis(5);
    let start = Instant::now();
    assert!(!receive_burst(&rx, gap, |_| unreachable!()));
    assert!(start.elapsed() >= gap);
    drop(tx);
}

#[test]
fn a_stop_from_the_handler_or_a_closed_channel_ends_the_window() {
    let (tx, rx) = mpsc::channel();
    tx.send(1).unwrap();
    tx.send(2).unwrap();
    let mut seen = Vec::new();
    assert!(receive_burst(&rx, Duration::from_millis(20), |m| {
        seen.push(m);
        m == 1
    }));
    assert_eq!(seen, vec![1]);
    drop(tx);
    let (tx2, rx2) = mpsc::channel::<i32>();
    drop(tx2);
    assert!(receive_burst(&rx2, Duration::from_millis(20), |_| false));
}

#[test]
fn the_expected_burst_counts_departures_close_to_the_last_one() {
    use super::{BURST_FINISH_SPAN, expected_burst};
    use std::collections::VecDeque;
    let t0 = Instant::now();
    assert_eq!(expected_burst(&VecDeque::new()), 0);
    // A lone row: nothing to wait for.
    assert_eq!(expected_burst(&VecDeque::from([t0])), 1);
    // Eight rows on one step, after an older departure.
    let old = t0;
    let wave = t0 + BURST_FINISH_SPAN * 3;
    let mut finishes = VecDeque::from([old]);
    finishes.extend(std::iter::repeat_n(wave, 8));
    assert_eq!(expected_burst(&finishes), 8);
    // Seven on one step and one a step later stay one wave.
    let mut split = VecDeque::from_iter(std::iter::repeat_n(wave, 7));
    split.push_back(wave + Duration::from_millis(9));
    assert_eq!(expected_burst(&split), 8);
}

#[test]
fn a_burst_cut_at_the_expected_count_leaves_later_messages_queued() {
    let (tx, rx) = mpsc::channel();
    for i in 0..5 {
        tx.send(i).unwrap();
    }
    let mut more = 3;
    let mut got = Vec::new();
    let ended = receive_burst(&rx, Duration::from_millis(20), |m| {
        got.push(m);
        more -= 1;
        more == 0
    });
    assert!(ended);
    assert_eq!(got, vec![0, 1, 2]);
    assert_eq!(rx.try_recv(), Ok(3));
}

#[test]
fn a_wake_long_after_the_last_departure_is_cold() {
    use super::{BURST_COLD_AFTER, expected_burst_at};
    use std::collections::VecDeque;
    let t0 = Instant::now();
    let finishes = VecDeque::from([t0, t0, t0]);
    assert_eq!(expected_burst_at(&VecDeque::new(), t0), None);
    assert_eq!(
        expected_burst_at(&finishes, t0 + Duration::from_millis(20)),
        Some(3)
    );
    assert_eq!(
        expected_burst_at(&finishes, t0 + BURST_COLD_AFTER * 2),
        None
    );
}

#[test]
fn only_a_generation_request_opens_the_window() {
    use crate::server::model_provider::ModelRequest;
    let warmup = ModelRequest::PromptCacheWarmup {
        tokens: vec![1, 2, 3],
        ctx: crate::server::config::PromptCacheRequestContext {
            model_id: "m".to_string(),
            lora_id: None,
            template_sig: "t".to_string(),
            session_key: "s".to_string(),
            mm_digest: crate::server::prompt_cache::key::MultimodalDigest::empty(),
            history_prompt: None,
            history_prefix_tokens: None,
            root_prompt: None,
            root_prefix_tokens: None,
            snapshot_lineage: Default::default(),
            model_reasoning_effort: None,
            cache_salt_seed: None,
        },
    };
    assert!(!super::opens_admission_window(&warmup));
    assert!(!super::opens_admission_window(&ModelRequest::Shutdown));
}

#[test]
fn the_finish_and_cold_cutoffs_are_inclusive() {
    use super::{BURST_COLD_AFTER, BURST_FINISH_SPAN, expected_burst_at};
    use std::collections::VecDeque;
    let first = Instant::now();
    let tick = Duration::from_nanos(1);
    let last = first + BURST_FINISH_SPAN + tick;
    let finishes = VecDeque::from([first, first + tick, last]);
    let boundary = last + BURST_COLD_AFTER;
    assert_eq!(expected_burst_at(&finishes, boundary), Some(2));
    assert_eq!(expected_burst_at(&finishes, boundary + tick), None);
    assert_eq!(
        expected_burst_at(&VecDeque::from([last]), boundary),
        Some(1)
    );
}

#[test]
fn a_cancelled_generation_still_counts_as_an_arrival_before_shutdown() {
    use super::super::scheduler_model_owned_cache_tests::options;
    use crate::server::model_provider::ModelRequest;
    use std::sync::{Arc, atomic::AtomicBool};

    let (tx, rx) = mpsc::channel();
    let (response_tx, responses) = mpsc::channel();
    tx.send(ModelRequest::Generate {
        prompt: String::new(),
        prompt_token_ids: None,
        options: options(),
        runtime: None,
        images: Vec::new(),
        audio: Vec::new(),
        videos: Vec::new(),
        media: Default::default(),
        queue_reservation: None,
        response_tx,
        cancelled: Arc::new(AtomicBool::new(true)),
    })
    .unwrap();
    tx.send(ModelRequest::Shutdown).unwrap();
    let mut arrivals = 0;
    assert!(receive_burst(&rx, Duration::from_secs(1), |req| {
        arrivals += usize::from(super::opens_admission_window(&req));
        matches!(req, ModelRequest::Shutdown)
    }));
    assert_eq!(arrivals, 1);
    assert!(matches!(
        responses.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
}
