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

//! The replacement preview a request has not received yet.

use std::sync::{Arc, Mutex, PoisonError, mpsc};

use super::GenerateEvent;

/// Holds at most one undelivered preview.
///
/// Every preview is the whole text so far, and the event channel is
/// unbounded: queued one by one behind a client that reads slowly, previews
/// would take memory quadratic in the length of the answer. A newer preview
/// replaces one still waiting, which is what the client would do with it.
///
/// While a preview waits, the channel holds exactly one
/// [`GenerateEvent::Preview`], so previews keep their place before `Done`.
#[derive(Clone, Default)]
pub struct PreviewSlot(Arc<Mutex<Option<String>>>);

impl PreviewSlot {
    /// Offer `text` to the receiver of `tx`. Returns `false` when it is gone.
    pub(crate) fn offer(&self, text: String, tx: &mpsc::Sender<GenerateEvent>) -> bool {
        let mut waiting = self.lock();
        if waiting.replace(text).is_some() {
            // The event that announced the replaced preview holds a clone of
            // this slot, unless the receiver was dropped with it. The receiver
            // lets go of its clone after taking the text, so this is only
            // known while the lock keeps it from doing so.
            return Arc::strong_count(&self.0) > 1;
        }
        drop(waiting);
        tx.send(GenerateEvent::Preview(self.clone())).is_ok()
    }

    /// Take the newest preview.
    pub(crate) fn take(&self) -> Option<String> {
        self.lock().take()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<String>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_waiting_preview_is_replaced_not_queued() {
        let (tx, rx) = mpsc::channel();
        let slot = PreviewSlot::default();
        for text in ["a", "ab", "abc"] {
            assert!(slot.offer(text.to_string(), &tx));
        }
        let taken = |event| match event {
            GenerateEvent::Preview(slot) => slot.take(),
            _ => panic!("unexpected event"),
        };
        assert_eq!(taken(rx.try_recv().unwrap()).as_deref(), Some("abc"));
        assert!(rx.try_recv().is_err(), "one event for three previews");

        assert!(slot.offer("abcd".to_string(), &tx));
        assert_eq!(taken(rx.try_recv().unwrap()).as_deref(), Some("abcd"));
    }

    /// A receiver that takes a preview just as the next one replaces it is
    /// still there: reporting it gone would cut the answer short.
    #[test]
    fn a_receiver_that_keeps_up_is_never_reported_gone() {
        let (tx, rx) = mpsc::channel();
        let receiver = std::thread::spawn(move || {
            let mut last = None;
            for event in rx {
                if let GenerateEvent::Preview(slot) = event {
                    last = Some(slot.take().expect("an announced preview is waiting"));
                }
            }
            last
        });
        let slot = PreviewSlot::default();
        for n in 0..300_000 {
            assert!(slot.offer(n.to_string(), &tx), "offer {n}");
        }
        drop(tx);
        assert_eq!(receiver.join().unwrap().as_deref(), Some("299999"));
    }

    #[test]
    fn a_receiver_that_is_gone_is_noticed_with_a_preview_waiting() {
        let (tx, rx) = mpsc::channel();
        let slot = PreviewSlot::default();
        assert!(slot.offer("a".to_string(), &tx));
        drop(rx);
        assert!(!slot.offer("ab".to_string(), &tx));

        let (tx, rx) = mpsc::channel();
        drop(rx);
        assert!(!PreviewSlot::default().offer("a".to_string(), &tx));
    }
}
