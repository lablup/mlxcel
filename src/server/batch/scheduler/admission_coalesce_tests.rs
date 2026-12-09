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
}

#[test]
fn a_burst_spaced_under_the_gap_is_received_whole() {
    let (tx, rx) = mpsc::channel();
    let sender = std::thread::spawn(move || {
        for i in 0..3 {
            std::thread::sleep(Duration::from_millis(2));
            tx.send(i).unwrap();
        }
        // Keep the channel open past the window, so it ends by timeout.
        std::thread::sleep(Duration::from_millis(200));
    });
    let mut got = Vec::new();
    let stopped = receive_burst(&rx, Duration::from_millis(50), |m| {
        got.push(m);
        false
    });
    assert!(!stopped);
    assert_eq!(got, vec![0, 1, 2]);
    sender.join().unwrap();
}

#[test]
fn a_silence_longer_than_the_gap_ends_the_window() {
    let (tx, rx) = mpsc::channel();
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        let _ = tx.send(1);
    });
    let start = Instant::now();
    let mut got = Vec::new();
    receive_burst(&rx, Duration::from_millis(5), |m| {
        got.push(m);
        false
    });
    assert!(got.is_empty(), "the late message is left for the next tick");
    assert!(start.elapsed() < Duration::from_millis(80));
    sender.join().unwrap();
}

#[test]
fn the_window_is_capped_at_four_gaps_under_a_steady_stream() {
    let (tx, rx) = mpsc::channel();
    let sender = std::thread::spawn(move || {
        for i in 0..200 {
            if tx.send(i).is_err() {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    let start = Instant::now();
    let mut got = 0;
    receive_burst(&rx, Duration::from_millis(10), |_| {
        got += 1;
        false
    });
    let took = start.elapsed();
    assert!(
        took >= Duration::from_millis(40) && took < Duration::from_millis(120),
        "{took:?}"
    );
    assert!(got > 1);
    drop(rx);
    sender.join().unwrap();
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
