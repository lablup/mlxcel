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

//! A test-support provider waits for its worker-exit watcher on drop (#3962).
//!
//! The watcher joins the worker and then clears the MLX allocator cache. Left
//! detached, it could still be inside that clear when the test binary exited,
//! which aborted CUDA runs before #3955 gated the clear. Each case checks the
//! observer right after `drop` returns, with no wait of its own: before the
//! drop waited, the watcher had usually not finished yet.

use std::sync::mpsc;

use super::ModelProvider;

#[test]
fn dropping_a_scripted_route_test_provider_waits_for_its_watcher() {
    let (options_tx, _options_rx) = mpsc::channel();
    let (provider, handle) = ModelProvider::scripted_streaming_for_route_tests(options_tx);
    let observer = provider.worker_exit_observer();
    drop(provider);
    assert!(
        observer.observed(),
        "the watcher must have finished when drop returns"
    );
    drop(handle);
}

#[test]
fn dropping_a_recording_route_test_provider_waits_for_its_watcher() {
    let (options_tx, _options_rx) = mpsc::channel();
    let provider = ModelProvider::recording_for_route_tests(options_tx);
    let observer = provider.worker_exit_observer();
    drop(provider);
    assert!(
        observer.observed(),
        "the watcher must have finished when drop returns"
    );
}

#[test]
fn dropping_a_closed_route_test_provider_waits_for_its_watcher() {
    for provider in [
        ModelProvider::chat_unavailable_for_route_tests(),
        ModelProvider::exited_chat_worker_for_route_tests(),
        ModelProvider::loading_chat_worker_for_route_tests(),
    ] {
        let observer = provider.worker_exit_observer();
        drop(provider);
        assert!(
            observer.observed(),
            "the watcher must have finished when drop returns"
        );
    }
}
