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

use super::*;

pub(crate) fn identity() -> Identity<'static> {
    Identity {
        namespace: b"private-A",
        weights_revision: b"weights:ab",
        tokenizer_revision: b"tok:v3",
        template_revision: b"tpl:42",
        adapter_revision: b"base",
        position_regime: b"rope:v2",
    }
}

pub(crate) fn layout() -> Layout {
    Layout {
        chunk_tokens: 2,
        block_tokens: 1,
        layers: 2,
        kv_heads: 1,
        head_dim: 1,
        fingerprint: [0x44; 32],
    }
}

pub(crate) fn fixture_spec(previous: Option<&ChunkSpec>) -> ChunkSpec {
    let n = previous.map_or(0, |p| (p.start() / 2 + 1) as u8);
    let tokens = if n == 0 { [0x01020304, -7] } else { [19, 258] };
    ChunkSpec::new(
        identity(),
        layout(),
        previous,
        &tokens,
        [1 + n; 32],
        [3 + n; 32],
    )
    .unwrap()
}

#[test]
fn two_complete_chunks_match_wire_vectors() {
    let first = fixture_spec(None);
    let second = fixture_spec(Some(&first));
    let manifests = [
        include_bytes!("fixtures/0-manifest.bin"),
        include_bytes!("fixtures/1-manifest.bin"),
    ];
    let layers = [
        [
            include_bytes!("fixtures/0-layer-0.bin"),
            include_bytes!("fixtures/0-layer-1.bin"),
        ],
        [
            include_bytes!("fixtures/1-layer-0.bin"),
            include_bytes!("fixtures/1-layer-1.bin"),
        ],
    ];
    for (chunk, spec) in [&first, &second].into_iter().enumerate() {
        let refs = verify_manifest(spec, manifests[chunk]).unwrap();
        assert_eq!(
            encode_manifest(spec, &refs).unwrap(),
            manifests[chunk].as_slice()
        );
        for (index, digest) in refs.iter().enumerate() {
            let words = (0..4).map(|i| 0x3c00 + (chunk * 8 + index * 4 + i) as u16);
            let payload: Vec<_> = words.flat_map(u16::to_le_bytes).collect();
            let (address, bytes) = encode_shard(spec, index, &payload).unwrap();
            assert_eq!(address, *digest);
            assert_eq!(bytes, layers[chunk][index].as_slice());
            verify_shard(spec, index, digest, &bytes).unwrap();
        }
    }
}

#[test]
fn independently_changed_inputs_miss() {
    let old = fixture_spec(None);
    let manifest = include_bytes!("fixtures/0-manifest.bin");
    let tokens = [0x01020304, -7];
    for (identity, layout, tokens, prompt, apc) in [
        (
            Identity {
                namespace: b"private-B",
                ..identity()
            },
            layout(),
            tokens,
            1,
            3,
        ),
        (
            Identity {
                weights_revision: b"weights:ac",
                ..identity()
            },
            layout(),
            tokens,
            1,
            3,
        ),
        (
            Identity {
                adapter_revision: b"adapter:ab",
                ..identity()
            },
            layout(),
            tokens,
            1,
            3,
        ),
        (
            identity(),
            Layout {
                kv_heads: 2,
                ..layout()
            },
            tokens,
            1,
            3,
        ),
        (identity(), layout(), [0x01020304, -8], 1, 3),
        (identity(), layout(), tokens, 2, 3),
        (identity(), layout(), tokens, 1, 4),
    ] {
        let changed =
            ChunkSpec::new(identity, layout, None, &tokens, [prompt; 32], [apc; 32]).unwrap();
        assert_ne!(old.key(), changed.key());
        assert!(verify_manifest(&changed, manifest).is_err());
    }
}

#[test]
fn rejects_invalid_geometry_identity_and_objects_without_pool_access() {
    for layout in [
        Layout {
            layers: 257,
            ..layout()
        },
        Layout {
            block_tokens: 3,
            ..layout()
        },
        Layout {
            kv_heads: u32::MAX,
            head_dim: u32::MAX,
            ..layout()
        },
    ] {
        assert!(ChunkSpec::new(identity(), layout, None, &[0, 0], [1; 32], [2; 32]).is_err());
    }
    assert!(ChunkSpec::new(identity(), layout(), None, &[1], [1; 32], [2; 32]).is_err());
    assert!(
        ChunkSpec::new(
            Identity {
                namespace: b"",
                ..identity()
            },
            layout(),
            None,
            &[1, 2],
            [1; 32],
            [2; 32]
        )
        .is_err()
    );
    let spec = fixture_spec(None);
    let mut manifest = include_bytes!("fixtures/0-manifest.bin").to_vec();
    let digests = verify_manifest(&spec, &manifest).unwrap();
    assert!(verify_manifest(&spec, &manifest[..manifest.len() - 1]).is_err());
    manifest.push(0);
    assert!(verify_manifest(&spec, &manifest).is_err());
    let mut bytes = include_bytes!("fixtures/0-layer-0.bin").to_vec();
    let digest = &digests[0];
    assert!(verify_shard(&spec, 1, digest, &bytes).is_err());
    assert!(verify_shard(&spec, 0, digest, &bytes[..bytes.len() - 1]).is_err());
    bytes.push(0);
    assert!(verify_shard(&spec, 0, digest, &bytes).is_err());
    bytes.pop();
    *bytes.last_mut().unwrap() ^= 1;
    assert!(verify_shard(&spec, 0, digest, &bytes).is_err());
}

/// Every single-byte corruption of a golden manifest or shard (magic, key,
/// parent, start, layout, layer index, payload size, digests or payload) is
/// rejected, as is every truncation and any trailing data.
#[test]
fn every_corrupted_or_truncated_golden_object_is_rejected() {
    let spec = fixture_spec(None);
    let manifest = include_bytes!("fixtures/0-manifest.bin");
    let digests = verify_manifest(&spec, manifest).unwrap();
    let shard = include_bytes!("fixtures/0-layer-0.bin");
    decode_shard(&spec, 0, &digests[0], shard).unwrap();
    for position in 0..manifest.len() {
        for flip in [0x01, 0x80, 0xff] {
            let mut bytes = manifest.to_vec();
            bytes[position] ^= flip;
            let accepted = verify_manifest(&spec, &bytes);
            // Digest bytes are opaque to the manifest; a corrupted reference
            // must then fail the shard check it guards.
            if let Ok(refs) = accepted {
                assert!(position >= manifest.len() - 32 * spec.shard_count());
                let layer = (position - (manifest.len() - 32 * spec.shard_count())) / 32;
                let own = include_bytes!("fixtures/0-layer-1.bin");
                let object: &[u8] = if layer == 0 { shard } else { own };
                assert!(decode_shard(&spec, layer, &refs[layer], object).is_err());
            }
        }
    }
    for position in 0..shard.len() {
        for flip in [0x01, 0x80, 0xff] {
            let mut bytes = shard.to_vec();
            bytes[position] ^= flip;
            assert!(decode_shard(&spec, 0, &digests[0], &bytes).is_err());
        }
    }
    for len in 0..manifest.len() {
        assert!(verify_manifest(&spec, &manifest[..len]).is_err());
    }
    for len in 0..shard.len() {
        assert!(decode_shard(&spec, 0, &digests[0], &shard[..len]).is_err());
    }
    let mut padded = shard.to_vec();
    padded.extend([0; 32]);
    assert!(decode_shard(&spec, 0, &digests[0], &padded).is_err());
    assert!(decode_shard(&spec, spec.shard_count(), &digests[0], shard).is_err());
    assert!(decode_shard(&spec, usize::MAX, &digests[0], shard).is_err());
}

/// Geometry limits hold at their exact boundaries and never overflow.
#[test]
fn geometry_limits_are_exact_and_overflow_safe() {
    let spec = |layout: Layout| {
        let tokens = vec![0; layout.chunk_tokens as usize];
        ChunkSpec::new(identity(), layout, None, &tokens, [1; 32], [2; 32])
    };
    let max_layers = Layout {
        layers: MAX_LAYERS as u32,
        ..layout()
    };
    assert!(spec(max_layers).is_ok());
    for bad in [
        Layout {
            layers: 0,
            ..layout()
        },
        Layout {
            chunk_tokens: 0,
            ..layout()
        },
        Layout {
            block_tokens: 0,
            ..layout()
        },
        Layout {
            kv_heads: 0,
            ..layout()
        },
        Layout {
            head_dim: 0,
            ..layout()
        },
        Layout {
            chunk_tokens: (MAX_TOKENS + 1) as u32,
            block_tokens: 1,
            ..layout()
        },
        Layout {
            head_dim: u32::MAX,
            ..layout()
        },
    ] {
        assert!(spec(bad).is_err());
    }
    // One layer may use the whole decoded budget; one more byte is refused.
    let budget = Layout {
        chunk_tokens: 1024,
        block_tokens: 1024,
        layers: 1,
        kv_heads: 1,
        head_dim: (MAX_CHUNK_BYTES / (4 * 1024)) as u32,
        ..layout()
    };
    assert_eq!(spec(budget).unwrap().payload_bytes(), MAX_CHUNK_BYTES);
    assert!(
        spec(Layout {
            layers: 2,
            ..budget
        })
        .is_err()
    );
    let oversized = [0u8; 4097];
    assert!(
        ChunkSpec::new(
            Identity {
                position_regime: &oversized,
                ..identity()
            },
            layout(),
            None,
            &[1, 2],
            [1; 32],
            [2; 32]
        )
        .is_err()
    );
}
