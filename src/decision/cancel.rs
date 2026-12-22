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

//! Cooperative cancellation of one running decision prediction.
//!
//! [`super::DecisionModel::predict`] takes no cancel handle, so the server's
//! decision worker installs its command's flag in a thread-local for the
//! duration of the call. A scorer whose request is many sequential forwards
//! (Nemotron Decision: one per question) polls [`cancellation_requested`]
//! between them and stops once the caller has timed out. Scorers with one
//! forward per request never poll.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    static CANCEL: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Restores the previous flag when dropped, also while unwinding.
struct Restore(Option<Arc<AtomicBool>>);

impl Drop for Restore {
    fn drop(&mut self) {
        let previous = self.0.take();
        CANCEL.with(|slot| *slot.borrow_mut() = previous);
    }
}

/// Run `f` with `flag` as this thread's cancellation flag.
///
/// Used by: `server::decision_worker::worker_loop`.
pub(crate) fn with_cancellation<R>(flag: Arc<AtomicBool>, f: impl FnOnce() -> R) -> R {
    let previous = CANCEL.with(|slot| slot.borrow_mut().replace(flag));
    let _restore = Restore(previous);
    f()
}

/// Whether the flag installed by [`with_cancellation`] on this thread is
/// set. `false` outside any `with_cancellation` call.
///
/// Used by: `nemotron_decision::NemotronDecisionModel::predict`.
pub(crate) fn cancellation_requested() -> bool {
    CANCEL.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    })
}
