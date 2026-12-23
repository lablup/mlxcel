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
#[cfg(unix)]
pub(crate) mod lmcache;
pub mod metrics;
#[cfg(unix)]
pub(crate) mod mooncake;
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

/// The first `chunks` complete chunks of `prompt`, in order from the root:
/// exactly what `chunks` successive [`next_chunk`] calls derive.
///
/// Each chunk's prompt key digests the whole prefix up to its end (the
/// prefix length is hashed before the tokens, so digests cannot be extended
/// incrementally). [`next_chunk`] also re-digests the parent's prefix to check
/// the caller passed a matching parent; here every parent is the one just
/// derived from the same prompt, so that check is skipped and each prefix is
/// digested once. The scheduler derives chains on its own thread.
pub fn chunk_chain(
    identity: Identity<'_>,
    layout: Layout,
    mut prompt: PromptCacheKey<'_>,
    apc: &BlockHashChain,
    chunks: usize,
) -> Result<Vec<ChunkSpec>> {
    let chunk = layout.chunk_tokens as usize;
    ensure!(
        apc.block_size != 0 && apc.block_size == layout.block_tokens as usize,
        "incompatible APC alignment"
    );
    let available = prompt.effective_prefix_len().min(apc.token_count);
    ensure!(
        chunk != 0
            && chunk.is_multiple_of(apc.block_size)
            && chunks
                .checked_mul(chunk)
                .is_some_and(|end| end <= available),
        "incomplete chunk boundary"
    );
    let tokens = prompt.tokens;
    let mut chain: Vec<ChunkSpec> = Vec::with_capacity(chunks);
    for index in 0..chunks {
        let (start, end) = (index * chunk, (index + 1) * chunk);
        prompt.prefix_len = end;
        let tip = apc
            .get(end / apc.block_size - 1)
            .ok_or_else(|| anyhow::anyhow!("missing APC block"))?;
        let spec = ChunkSpec::new(
            identity,
            layout,
            chain.last(),
            &tokens[start..end],
            *prompt.digest().as_bytes(),
            *tip.as_bytes(),
        )?;
        chain.push(spec);
    }
    Ok(chain)
}

/// A 0700 temporary directory for tests: `tempfile::tempdir()` applies the
/// umask, and under `umask 002` the store refuses the group-writable result.
#[cfg(test)]
pub(crate) fn private_tempdir() -> tempfile::TempDir {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder.tempdir().expect("temporary directory")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::prompt_cache::{ApcHashAlgo, MultimodalDigest};

    #[test]
    fn chunk_chain_matches_successive_next_chunk_calls() {
        let layout = codec::tests::layout();
        let tokens: Vec<i32> = (0..9).map(|t| t * 7919 - 3).collect();
        let mm = MultimodalDigest::empty();
        let apc = BlockHashChain::compute_with_mm(&tokens, 1, ApcHashAlgo::Sha256, &mm);
        let prompt = PromptCacheKey::new_full("", None, "template", None, mm, &tokens);
        let mut expected: Vec<ChunkSpec> = Vec::new();
        for _ in 0..4 {
            let spec = next_chunk(
                codec::tests::identity(),
                layout,
                expected.last(),
                prompt,
                &apc,
            )
            .unwrap();
            expected.push(spec);
        }
        let chain = chunk_chain(codec::tests::identity(), layout, prompt, &apc, 4).unwrap();
        let fields = |spec: &ChunkSpec| {
            (
                spec.key(),
                spec.parent(),
                spec.start(),
                spec.prompt_key,
                spec.apc_tip,
            )
        };
        assert_eq!(
            chain.iter().map(fields).collect::<Vec<_>>(),
            expected.iter().map(fields).collect::<Vec<_>>()
        );
        assert!(
            chunk_chain(codec::tests::identity(), layout, prompt, &apc, 0)
                .unwrap()
                .is_empty()
        );
        // The partial tail (token 8) is never a chunk.
        assert!(chunk_chain(codec::tests::identity(), layout, prompt, &apc, 5).is_err());
    }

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

    /// Issue #4106: a shard is named under the request's `cache_salt`, so a
    /// salted prefix is never restored into another salt or an unsalted
    /// request, while the unsalted names stay what they were.
    #[test]
    fn cache_salt_scopes_every_chunk_key() {
        use crate::server::prompt_cache::CacheSalt;
        let layout = codec::tests::layout();
        let tokens: Vec<i32> = (0..8).map(|t| t * 31 + 5).collect();
        let keys = |salt: Option<&str>| {
            let seed = salt
                .and_then(|s| CacheSalt::parse(s).unwrap())
                .map(|s| s.seed());
            let mm = MultimodalDigest::empty();
            let prompt = PromptCacheKey::new_full("", None, "template", None, mm, &tokens)
                .with_cache_salt_seed(seed);
            let apc = BlockHashChain::compute_with_mm_seeded(
                &tokens,
                1,
                ApcHashAlgo::Sha256,
                &mm,
                prompt.apc_seed(),
            );
            chunk_chain(codec::tests::identity(), layout, prompt, &apc, 4)
                .unwrap()
                .iter()
                .map(ChunkSpec::key)
                .collect::<Vec<_>>()
        };
        let unsalted_before = {
            let mm = MultimodalDigest::empty();
            let apc = BlockHashChain::compute_with_mm(&tokens, 1, ApcHashAlgo::Sha256, &mm);
            let prompt = PromptCacheKey::new_full("", None, "template", None, mm, &tokens);
            chunk_chain(codec::tests::identity(), layout, prompt, &apc, 4)
                .unwrap()
                .iter()
                .map(ChunkSpec::key)
                .collect::<Vec<_>>()
        };
        assert_eq!(keys(None), unsalted_before);
        assert_eq!(keys(Some("org-a")), keys(Some("org-a")));
        for (a, (b, plain)) in keys(Some("org-a"))
            .iter()
            .zip(keys(Some("org-b")).iter().zip(keys(None).iter()))
        {
            assert_ne!(a, b);
            assert_ne!(a, plain);
        }
    }
}
