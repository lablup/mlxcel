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

//! Version 1: dense full-attention FP16, one shard per global layer in ascending
//! order. Each shard covers all KV heads and contains contiguous [K/V, token,
//! head, head_dim] 16-bit float words in little endian, without pool padding.
//! The words are the pool's own element type, IEEE binary16 or bfloat16, copied
//! bit for bit; the layout fingerprint names which (`identity::runtime_layout`),
//! so the two never share a key.
//! Magic includes the version. All numeric fields below are little endian.
//! The scope hashes the identity domain (including its NUL) followed by the
//! six length-prefixed fields in declaration order. The key hashes the key
//! domain (including its NUL), scope, boundary prompt-key digest, APC tip,
//! parent key (zero at the root), u64 start token, layout, and signed i32
//! tokens in prompt order. Layout is five u32 fields in declaration order
//! followed by the raw 32-byte fingerprint. Digests are raw SHA-256 except
//! for caller-supplied prompt/APC digests, which preserve their local scheme.
//! Digests protect integrity, not authenticity: v1 requires trusted storage.

use anyhow::{Result, ensure};
use sha2::{Digest as _, Sha256};

pub type Digest = [u8; 32];
pub const MAX_LAYERS: usize = 256;
pub const MAX_CHUNKS: usize = 65536;
pub const MAX_CHUNK_BYTES: usize = 256 * 1024 * 1024;
const MAX_TOKENS: usize = 65536;

/// All fields are opaque canonical identifiers, not display names. Supply a
/// stable explicit "base" adapter identifier when no adapter is active.
#[derive(Clone, Copy)]
pub struct Identity<'a> {
    pub namespace: &'a [u8],
    pub weights_revision: &'a [u8],
    pub tokenizer_revision: &'a [u8],
    pub template_revision: &'a [u8],
    pub adapter_revision: &'a [u8],
    pub position_regime: &'a [u8],
}

/// Each identity component has a u32 byte length. No normalization or delimiter
/// substitution is performed, so arbitrary tenant identifiers remain distinct.
impl Identity<'_> {
    fn digest(&self) -> Result<Digest> {
        let mut hash = Sha256::new();
        hash.update(b"mlxcel/prefix/identity/v1\0");
        for field in [
            self.namespace,
            self.weights_revision,
            self.tokenizer_revision,
            self.template_revision,
            self.adapter_revision,
            self.position_regime,
        ] {
            ensure!(
                !field.is_empty() && field.len() <= 4096,
                "unknown or oversized identity"
            );
            hash.update((field.len() as u32).to_le_bytes());
            hash.update(field);
        }
        Ok(hash.finalize().into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub chunk_tokens: u32,
    pub block_tokens: u32,
    pub layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub fingerprint: Digest,
}

impl Layout {
    // Shape, one-layer shard ranges, encoding, packing, dtype and endian are
    // fully determined by this tuple and the v1 magic.
    fn wire(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(52);
        for n in [
            self.chunk_tokens,
            self.block_tokens,
            self.layers,
            self.kv_heads,
            self.head_dim,
        ] {
            bytes.extend(n.to_le_bytes());
        }
        bytes.extend(self.fingerprint);
        bytes
    }

    pub(super) fn shard_payload_bytes(&self) -> Result<usize> {
        ensure!(
            self.layers > 0 && self.layers as usize <= MAX_LAYERS,
            "layer limit"
        );
        ensure!(
            self.chunk_tokens > 0
                && self.chunk_tokens as usize <= MAX_TOKENS
                && self.block_tokens > 0
                && self.chunk_tokens.is_multiple_of(self.block_tokens),
            "invalid chunk alignment"
        );
        ensure!(self.kv_heads > 0 && self.head_dim > 0, "empty geometry");
        let bytes = [self.chunk_tokens, self.kv_heads, self.head_dim]
            .into_iter()
            .try_fold(4usize, |n, dim| n.checked_mul(dim as usize))
            .ok_or_else(|| anyhow::anyhow!("shard size overflow"))?;
        ensure!(
            bytes <= MAX_CHUNK_BYTES / self.layers as usize,
            "decoded size limit"
        );
        Ok(bytes)
    }
}

#[derive(Clone, Debug)]
pub struct ChunkSpec {
    key: Digest,
    scope: Digest,
    pub(super) prompt_key: Digest,
    pub(super) apc_tip: Digest,
    parent: Digest,
    start: u64,
    layout: Layout,
    payload_bytes: usize,
}

impl ChunkSpec {
    /// Use the local prompt key (computed at this prefix boundary, never the
    /// entire request) and APC block-chain tip for the same boundary. Include
    /// all effective model inputs in those digests. Only full chunks qualify.
    pub(super) fn new(
        identity: Identity<'_>,
        layout: Layout,
        previous: Option<&Self>,
        tokens: &[i32],
        prompt_key: Digest,
        apc_tip: Digest,
    ) -> Result<Self> {
        let scope = identity.digest()?;
        let payload_bytes = layout.shard_payload_bytes()?;
        ensure!(
            tokens.len() == layout.chunk_tokens as usize,
            "partial or oversized chunk"
        );
        let (parent, start) = if let Some(prev) = previous {
            ensure!(
                prev.layout == layout && prev.scope == scope,
                "incompatible parent"
            );
            (prev.key, prev.start + u64::from(layout.chunk_tokens))
        } else {
            ([0; 32], 0)
        };
        ensure!(
            start / u64::from(layout.chunk_tokens) < MAX_CHUNKS as u64,
            "chain limit"
        );
        let mut hash = Sha256::new();
        hash.update(b"mlxcel/prefix/key/v1\0");
        hash.update(scope);
        hash.update(prompt_key);
        hash.update(apc_tip);
        hash.update(parent);
        hash.update(start.to_le_bytes());
        hash.update(layout.wire());
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        Ok(Self {
            key: hash.finalize().into(),
            scope,
            prompt_key,
            apc_tip,
            parent,
            start,
            layout,
            payload_bytes,
        })
    }

    pub fn key(&self) -> Digest {
        self.key
    }
    pub fn parent(&self) -> Digest {
        self.parent
    }
    pub fn start(&self) -> u64 {
        self.start
    }
    pub fn shard_count(&self) -> usize {
        self.layout.layers as usize
    }
    pub fn chunk_tokens(&self) -> u32 {
        self.layout.chunk_tokens
    }
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }
    #[cfg(unix)]
    pub(super) fn manifest_bytes(&self) -> usize {
        self.header(b"XPM1").len() + 32 * self.shard_count()
    }
    /// Size of one encoded shard: its header plus [`Self::payload_bytes`].
    pub fn shard_object_bytes(&self) -> usize {
        shard_header(self, 0).len() + self.payload_bytes
    }

    fn header(&self, magic: &[u8; 4]) -> Vec<u8> {
        let mut header = Vec::with_capacity(128);
        header.extend(magic);
        header.extend(self.key);
        header.extend(self.parent);
        header.extend(self.start.to_le_bytes());
        header.extend(self.layout.wire());
        header
    }
}

/// Manifest = XPM1, key, parent, start, layout, one SHA-256 per layer.
pub fn encode_manifest(spec: &ChunkSpec, digests: &[Digest]) -> Result<Vec<u8>> {
    ensure!(digests.len() == spec.shard_count(), "wrong shard count");
    let mut bytes = spec.header(b"XPM1");
    for digest in digests {
        bytes.extend(digest);
    }
    Ok(bytes)
}

pub fn verify_manifest(spec: &ChunkSpec, bytes: &[u8]) -> Result<Vec<Digest>> {
    let header = spec.header(b"XPM1");
    ensure!(
        bytes.len() == header.len() + 32 * spec.shard_count() && bytes.starts_with(&header),
        "manifest identity, geometry or length mismatch"
    );
    Ok(bytes[header.len()..]
        .chunks_exact(32)
        .map(|d| d.try_into().unwrap())
        .collect())
}

/// Shard = XPS1, key, parent, start, layout, layer (u32), payload size (u32),
/// then exactly the dense bytes for that layer. Its address hashes the whole object.
pub fn encode_shard(spec: &ChunkSpec, index: usize, payload: &[u8]) -> Result<(Digest, Vec<u8>)> {
    ensure!(
        index < spec.shard_count() && payload.len() == spec.payload_bytes,
        "wrong layer or payload"
    );
    let mut bytes = shard_header(spec, index);
    bytes.extend_from_slice(payload);
    Ok((Sha256::digest(&bytes).into(), bytes))
}

fn shard_header(spec: &ChunkSpec, index: usize) -> Vec<u8> {
    let mut header = spec.header(b"XPS1");
    header.extend((index as u32).to_le_bytes());
    header.extend((spec.payload_bytes as u32).to_le_bytes());
    header
}

pub fn verify_shard(spec: &ChunkSpec, index: usize, digest: &Digest, bytes: &[u8]) -> Result<()> {
    decode_shard(spec, index, digest, bytes).map(|_| ())
}

/// Verify an object before lending its unpadded dense KV payload to the receiver.
pub fn decode_shard<'a>(
    spec: &ChunkSpec,
    index: usize,
    digest: &Digest,
    bytes: &'a [u8],
) -> Result<&'a [u8]> {
    ensure!(index < spec.shard_count(), "layer outside layout");
    let header = shard_header(spec, index);
    ensure!(
        bytes.len() == header.len() + spec.payload_bytes && bytes.starts_with(&header),
        "shard identity, geometry or length mismatch"
    );
    let actual: Digest = Sha256::digest(bytes).into();
    ensure!(actual == *digest, "shard checksum mismatch");
    Ok(&bytes[header.len()..])
}

#[cfg(test)]
#[path = "codec_tests.rs"]
pub(crate) mod tests;
