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

//! A gated adapter for fault injection (issue #3699): a test stops the
//! worker inside a store call, changes the world, and resumes it.

use super::super::super::adapter::{Capabilities, Coverage, Generation, PrefixAdapter, StoreError};
use super::super::super::codec::ChunkSpec;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(20);

/// Lets a test stop the worker inside the adapter and resume it.
#[derive(Default)]
pub(crate) struct Gate {
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    /// Calls that must block until released.
    hold: bool,
    /// A call is blocked right now.
    waiting: bool,
}

impl Gate {
    pub(crate) fn hold(&self) {
        self.state.lock().unwrap().hold = true;
    }

    pub(crate) fn release(&self) {
        self.state.lock().unwrap().hold = false;
        self.changed.notify_all();
    }

    /// Block here while the gate is held.
    fn pass(&self) {
        let mut state = self.state.lock().unwrap();
        while state.hold {
            state.waiting = true;
            self.changed.notify_all();
            state = self.changed.wait(state).unwrap();
        }
        state.waiting = false;
    }

    /// Wait until the worker is blocked at the gate.
    pub(crate) fn wait_blocked(&self) {
        let deadline = Instant::now() + WAIT;
        let mut state = self.state.lock().unwrap();
        while !state.waiting {
            let left = deadline
                .checked_duration_since(Instant::now())
                .expect("the worker never reached the gate");
            state = self.changed.wait_timeout(state, left).unwrap().0;
        }
    }
}

pub(crate) type AfterLookup<A> = Box<dyn FnMut(&mut A) + Send>;

/// A store whose fetches and writes pass a gate, with an optional mutation
/// applied right after each lookup (eviction between hit and fetch).
pub(crate) struct Gated<A> {
    pub(crate) inner: A,
    pub(crate) gate: Arc<Gate>,
    pub(crate) after_lookup: Option<AfterLookup<A>>,
}

impl<A: PrefixAdapter> PrefixAdapter for Gated<A> {
    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }
    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError> {
        let coverage = self.inner.lookup(chain, ttl);
        if let Some(hook) = self.after_lookup.as_mut() {
            hook(&mut self.inner);
        }
        coverage
    }
    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        self.gate.pass();
        self.inner.fetch(reader, chunk, shard, max_bytes)
    }
    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError> {
        self.gate.pass();
        self.inner.begin(spec, manifest, ttl)
    }
    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError> {
        self.inner.write(writer, index, bytes)
    }
    fn commit(&mut self, writer: Generation) -> Result<(), StoreError> {
        self.inner.commit(writer)
    }
    fn release(&mut self, handle: Generation) {
        self.inner.release(handle);
    }
    fn discard(&mut self, spec: &ChunkSpec) {
        self.inner.discard(spec);
    }
}

/// A store whose lookup claims more chunks than the chain it was asked about.
pub(crate) struct Overreporting<A> {
    pub(crate) inner: A,
    pub(crate) extra: usize,
}

impl<A: PrefixAdapter> PrefixAdapter for Overreporting<A> {
    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }
    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError> {
        let mut coverage = self.inner.lookup(chain, ttl)?;
        coverage.chunks += self.extra;
        Ok(coverage)
    }
    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        self.inner.fetch(reader, chunk, shard, max_bytes)
    }
    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError> {
        self.inner.begin(spec, manifest, ttl)
    }
    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError> {
        self.inner.write(writer, index, bytes)
    }
    fn commit(&mut self, writer: Generation) -> Result<(), StoreError> {
        self.inner.commit(writer)
    }
    fn release(&mut self, handle: Generation) {
        self.inner.release(handle);
    }
    fn discard(&mut self, spec: &ChunkSpec) {
        self.inner.discard(spec);
    }
}
