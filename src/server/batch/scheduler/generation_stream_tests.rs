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

//! Schedulers built one after another on a thread share one MLX stream
//! (issue #4357).
//!
//! With `--sleep-idle-seconds` the model worker builds a scheduler per wake on
//! a thread that lives as long as the server, and MLX keeps every stream a
//! thread resolves until that thread exits.

use mlxcel_core::streams::DefaultStreamGuard;

#[test]
fn schedulers_rebuilt_on_one_thread_share_one_stream() {
    const REBUILDS: usize = 4;
    // Building the test scheduler installs its stream on this thread.
    let _restore = DefaultStreamGuard::capture();
    let mut indices = Vec::with_capacity(REBUILDS);
    for _ in 0..REBUILDS {
        let scheduler = super::request_memory_tests::scheduler();
        let Some(tls) = scheduler.generation_stream.as_ref() else {
            eprintln!("skipping: the default device is not a GPU");
            return;
        };
        let stream = mlxcel_core::stream_from_thread_local_stream(tls);
        indices.push(mlxcel_core::stream_index(&stream));
        // What the worker does on sleep: drop everything but the channel.
        drop(scheduler.into_request_rx());
    }
    assert!(
        indices.iter().all(|index| *index == indices[0]),
        "each rebuilt scheduler opened its own MLX stream: {indices:?}"
    );
}
