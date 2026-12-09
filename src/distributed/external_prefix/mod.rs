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

//! Portable, immutable full-attention prefix shards for matching logical layouts.
//!
//! These host-side operations neither allocate KV-pool blocks nor modify live
//! sequences. Adoption by a serving scheduler is a separate operation
//! (`server::batch::scheduler::external_prefix`, issue #3699), which reaches
//! a store only through [`worker::PrefixWorker`].

pub mod adapter;
pub mod codec;
pub mod config;
pub mod fs_adapter;
pub mod identity;
pub mod metrics;
pub mod worker;

use crate::server::prompt_cache::{BlockHashChain, PromptCacheKey};
use anyhow::{Result, ensure};
use codec::{ChunkSpec, Identity, Layout};

/// Derive the next complete chunk from the serving request's prompt identity
/// and its already-computed APC chain. Neither a partial tail nor any token
/// after this boundary participates in the result.
pub fn next_chunk(
    identity: Identity<'_>,
    layout: Layout,
    previous: Option<&ChunkSpec>,
    mut prompt: PromptCacheKey<'_>,
    apc: &BlockHashChain,
) -> Result<ChunkSpec> {
    ensure!(
        apc.block_size != 0 && apc.block_size == layout.block_tokens as usize,
        "incompatible APC alignment"
    );
    let start = previous.map_or(0, |p| p.start() + u64::from(p.chunk_tokens()));
    let end = usize::try_from(start + u64::from(layout.chunk_tokens))?;
    ensure!(
        layout.chunk_tokens != 0
            && end <= prompt.effective_prefix_len()
            && end <= apc.token_count
            && end.is_multiple_of(apc.block_size),
        "incomplete chunk boundary"
    );
    if let Some(parent) = previous {
        prompt.prefix_len = usize::try_from(start)?;
        let blocks = prompt.prefix_len / apc.block_size;
        let previous_tip = blocks.checked_sub(1).and_then(|i| apc.get(i));
        ensure!(
            parent.prompt_key == *prompt.digest().as_bytes()
                && previous_tip.is_some_and(|tip| parent.apc_tip == *tip.as_bytes()),
            "parent does not match the current request prefix"
        );
    }
    prompt.prefix_len = end;
    let tip = apc
        .get(end / apc.block_size - 1)
        .ok_or_else(|| anyhow::anyhow!("missing APC block"))?;
    ChunkSpec::new(
        identity,
        layout,
        previous,
        &prompt.tokens[usize::try_from(start)?..end],
        *prompt.digest().as_bytes(),
        *tip.as_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::prompt_cache::{ApcHashAlgo, MultimodalDigest};

    #[test]
    fn cannot_extend_another_requests_prefix() {
        let layout = codec::tests::layout();
        let derive = |tokens: &[i32], previous: Option<&ChunkSpec>| {
            let mm = MultimodalDigest::empty();
            let chain = BlockHashChain::compute_with_mm(tokens, 1, ApcHashAlgo::Sha256, &mm);
            let prompt = PromptCacheKey::new_full("model", None, "template", None, mm, tokens);
            next_chunk(codec::tests::identity(), layout, previous, prompt, &chain)
        };
        let parent = derive(&[1, 2], None).unwrap();
        assert!(derive(&[9, 2, 3, 4], Some(&parent)).is_err());
        assert!(derive(&[1, 2, 3, 4], Some(&parent)).is_ok());
    }

    #[test]
    fn real_prompt_and_apc_keys_share_only_the_matching_complete_prefix() {
        let layout = codec::tests::layout();
        let chunks = |tokens: &[i32]| {
            let mm = MultimodalDigest::empty();
            let chain = BlockHashChain::compute_with_mm(tokens, 1, ApcHashAlgo::Sha256, &mm);
            let prompt = PromptCacheKey::new_full("model", None, "template", None, mm, tokens);
            let derive = |prev: Option<&ChunkSpec>| {
                next_chunk(codec::tests::identity(), layout, prev, prompt, &chain)
            };
            let first = derive(None).unwrap();
            let second = derive(Some(&first)).unwrap();
            assert!(derive(Some(&second)).is_err());
            [first.key(), second.key()]
        };
        let original = chunks(&[1, 2, 3, 4, 5]);
        assert_eq!(original, chunks(&[1, 2, 3, 4, 6]));
        let divergent = chunks(&[1, 2, 3, 9, 5]);
        assert_eq!(original[0], divergent[0]);
        assert_ne!(original[1], divergent[1]);
    }
}
