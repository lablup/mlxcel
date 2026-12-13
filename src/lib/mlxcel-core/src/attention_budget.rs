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

//! A score-matrix budget for the attention calls of one scope.

use std::cell::Cell;
use std::marker::PhantomData;

thread_local! {
    static SCOPED: Cell<Option<usize>> = const { Cell::new(None) };
}

/// While it lives, attention on this thread splits its queries so that a score
/// matrix stays within the given budget, in place of the backend's default. An
/// explicit `MLXCEL_ATTENTION_CHUNK_BUDGET_MB` still wins.
///
/// The budget is read when a graph is built, so hold this while building. The
/// previous value comes back on drop, a panic included.
///
/// Used by: the ACE-Music DiT's whole-song pass.
#[must_use = "the budget ends when this is dropped"]
pub struct AttentionChunkBudget {
    previous: Option<usize>,
    /// The budget belongs to this thread.
    _thread: PhantomData<*const ()>,
}

impl AttentionChunkBudget {
    pub fn mib(budget: usize) -> Self {
        Self {
            previous: SCOPED.replace(Some(budget)),
            _thread: PhantomData,
        }
    }
}

impl Drop for AttentionChunkBudget {
    fn drop(&mut self) {
        SCOPED.set(self.previous);
    }
}

/// The innermost live budget of this thread, in MiB.
pub(crate) fn scoped_mib() -> Option<usize> {
    SCOPED.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_nest_and_end_with_a_panic_too() {
        assert_eq!(scoped_mib(), None);
        let outer = AttentionChunkBudget::mib(64);
        let inner = std::panic::catch_unwind(|| {
            let _inner = AttentionChunkBudget::mib(8);
            assert_eq!(scoped_mib(), Some(8));
            std::panic::resume_unwind(Box::new(()));
        });
        assert!(inner.is_err());
        assert_eq!(scoped_mib(), Some(64));
        std::thread::spawn(|| assert_eq!(scoped_mib(), None))
            .join()
            .expect("another thread keeps its default");
        drop(outer);
        assert_eq!(scoped_mib(), None);
    }
}
