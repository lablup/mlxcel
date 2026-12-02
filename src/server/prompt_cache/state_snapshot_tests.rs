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

//! The generic snapshot path over synthetic layer state: byte compatibility
//! with the model-owned encoders, round trips, truncation and checkpoints.
//! The real-model round trips live in `models::gemma3_tests` and
//! `models::qwen3_5_checkpoint_tests`.

use super::*;
use crate::models::gated_delta::GatedDeltaCache;
use crate::models::gemma3::Cache;
use crate::models::qwen3_next::Qwen3NextCache;
use mlxcel_core::cache::{KVCacheMode, RecurrentState};
use mlxcel_core::layers::{KVCache, RotatingKVCache};
use mlxcel_core::{MlxArray, UniquePtr};

const WINDOW: i32 = 4;
const GEMMA3: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "gemma3",
    label: "Gemma 3",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};
const QWEN35: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "qwen3_5",
    label: "Qwen 3.5",
    encoding: LayerStateEncoding::Hybrid,
};

/// `[1, 2, n, 3]` rows whose values depend on the head, the row and the
/// column but not on `n`, so a prefix of a longer fill equals a shorter fill.
fn rows(n: i32, base: f32) -> UniquePtr<MlxArray> {
    let mut data = Vec::with_capacity((n * 2 * 3) as usize);
    for head in 0..2 {
        for row in 0..n {
            for col in 0..3 {
                data.push(base + (head * 100 + row * 3 + col) as f32);
            }
        }
    }
    mlxcel_core::from_slice_f32(&data, &[1, 2, n, 3])
}

fn windowed_kinds() -> Vec<LayerStateKind> {
    vec![
        LayerStateKind::sliding(WINDOW),
        LayerStateKind::Full,
        LayerStateKind::None,
    ]
}

fn windowed_policy() -> StatePolicy {
    StatePolicy::new(GEMMA3, windowed_kinds())
}

fn fresh_windowed() -> Vec<LayerState> {
    LayerState::for_kinds(&windowed_kinds(), None, 0)
}

/// A `prefill`-token prompt as one chunk, then `decode` single-token steps,
/// written to a sliding and a full cache. Returns the token count.
fn fill(sliding: &mut RotatingKVCache, full: &mut KVCache, prefill: i32, decode: i32) -> usize {
    let mut base = 0.0;
    let mut step = |n: i32, sliding: &mut RotatingKVCache, full: &mut KVCache| {
        let _ = sliding.update_and_fetch(rows(n, base), rows(n, base + 0.5));
        let _ = full.update_and_fetch(rows(n, base + 100.0), rows(n, base + 100.5));
        base += 1000.0;
    };
    step(prefill, sliding, full);
    for _ in 0..decode {
        step(1, sliding, full);
    }
    (prefill + decode) as usize
}

fn filled_windowed(prefill: i32, decode: i32) -> (Vec<LayerState>, usize) {
    let mut state = fresh_windowed();
    let [
        LayerState::Rotating(sliding),
        LayerState::Kv(full),
        LayerState::Empty,
    ] = state.as_mut_slice()
    else {
        panic!("windowed fixture layout");
    };
    let len = fill(sliding, full, prefill, decode);
    (state, len)
}

/// The same content written through the model-owned `gemma3::Cache` enum,
/// which AFMoE and Kolibri-1 still snapshot through.
fn model_owned_snapshot(prefill: i32, decode: i32) -> ModelStateSnapshot {
    let mut sliding = RotatingKVCache::new_with_mode(WINDOW, KVCacheMode::Fp16);
    let mut full = KVCache::new_with_mode(KVCacheMode::Fp16);
    let len = fill(&mut sliding, &mut full, prefill, decode);
    let caches = [
        Cache::Rotating(sliding),
        Cache::Standard(full),
        Cache::Standard(KVCache::new()),
    ];
    let names = KvSnapshotNames::new("Gemma 3", "standard", "rotating");
    let mut snapshot = ModelStateSnapshot::new("gemma3", len);
    for (idx, cache) in caches.iter().enumerate() {
        cache
            .snapshot_into(&mut snapshot, &format!("layer{idx}"), names)
            .expect("model-owned snapshot");
    }
    snapshot
}

/// Every tensor of `snapshot` as `(name, shape, dtype, bytes)`.
fn contents(snapshot: &ModelStateSnapshot) -> Vec<(String, Vec<i32>, i32, Vec<u8>)> {
    snapshot
        .tensor_names()
        .map(|name| {
            let tensor = snapshot.tensor(name).expect("named tensor");
            mlxcel_core::eval(tensor);
            (
                name.to_string(),
                mlxcel_core::array_shape(tensor),
                mlxcel_core::array_dtype(tensor),
                mlxcel_core::array_to_raw_bytes(tensor),
            )
        })
        .collect()
}

fn assert_same_snapshot(got: &ModelStateSnapshot, want: &ModelStateSnapshot, what: &str) {
    assert_eq!(got.family(), want.family(), "{what}: family");
    assert_eq!(got.token_len(), want.token_len(), "{what}: token length");
    let (got, want) = (contents(got), contents(want));
    let names = |c: &[(String, Vec<i32>, i32, Vec<u8>)]| -> Vec<String> {
        c.iter().map(|t| t.0.clone()).collect()
    };
    assert_eq!(names(&got), names(&want), "{what}: tensor names");
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.1, w.1, "{what}: shape of {}", g.0);
        assert_eq!(g.2, w.2, "{what}: dtype of {}", g.0);
        assert!(g.3 == w.3, "{what}: bytes of {}", g.0);
    }
}

#[test]
fn a_windowed_snapshot_is_what_the_model_owned_encoder_writes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Unwrapped (3 of 4 window rows), exactly full, and wrapped by decode
    // writes: the generic path must produce the tensors the per-family code
    // on main produced, name for name, shape for shape and byte for byte.
    for (prefill, decode) in [(3, 0), (4, 0), (3, 6), (9, 2)] {
        let (state, len) = filled_windowed(prefill, decode);
        let got = windowed_policy()
            .snapshot(&state, len)
            .expect("snapshot")
            .expect("non-empty");
        let want = model_owned_snapshot(prefill, decode);
        assert_same_snapshot(&got, &want, &format!("prefill {prefill}, decode {decode}"));
    }
}

#[test]
fn the_windowed_tensor_names_are_pinned() {
    // A stored snapshot is read back by name. This list is the contract: a
    // renamed or dropped tensor fails here before it orphans stored entries.
    let (state, len) = filled_windowed(3, 6);
    let snapshot = windowed_policy()
        .snapshot(&state, len)
        .expect("snapshot")
        .expect("non-empty");
    let names: Vec<&str> = snapshot.tensor_names().collect();
    assert_eq!(names, PINNED_WINDOWED_NAMES);
}

const PINNED_WINDOWED_NAMES: &[&str] = &[
    "layer0.rotating.keys",
    "layer0.rotating.values",
    "layer0.rotating.max_size",
    "layer0.rotating.buffer_size",
    "layer0.rotating.offset",
    "layer0.rotating.start_position",
    "layer0.rotating.idx",
    "layer0.rotating.step",
    "layer0.rotating.mode",
    "layer0.rotating.turbo_seed",
    "layer1.standard.keys",
    "layer1.standard.values",
    "layer1.standard.offset",
    "layer1.standard.mode",
];

/// The first `rows` live rows of a layer's keys and values. A cut cache keeps
/// its physical buffer, so only the live rows are comparable.
fn live_rows(layer: &LayerState, rows: i32) -> (Vec<u8>, Vec<u8>) {
    let (keys, values) = match layer {
        LayerState::Kv(cache) => (cache.keys.as_deref(), cache.values.as_deref()),
        LayerState::Rotating(cache) => (cache.keys.as_deref(), cache.values.as_deref()),
        _ => panic!("attention layer expected"),
    };
    let cut = |tensor: Option<&MlxArray>| {
        let tensor = tensor.expect("stored tensor");
        let shape = mlxcel_core::array_shape(tensor);
        let head = mlxcel_core::slice(tensor, &[0, 0, 0, 0], &[shape[0], shape[1], rows, shape[3]]);
        let head = mlxcel_core::contiguous(&head, false);
        mlxcel_core::eval(&head);
        mlxcel_core::array_to_raw_bytes(&head)
    };
    (cut(keys), cut(values))
}

#[test]
fn a_windowed_round_trip_restores_every_layer() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (prefill, decode) in [(3, 0), (3, 6), (9, 2)] {
        let policy = windowed_policy();
        let (state, len) = filled_windowed(prefill, decode);
        let snapshot = policy.snapshot(&state, len).unwrap().unwrap();
        let restored = policy
            .restore(fresh_windowed(), &snapshot)
            .expect("restore");
        for (layer, (got, want)) in restored.iter().zip(&state).enumerate() {
            assert_eq!(got.offset(), want.offset(), "layer {layer} offset");
            assert_eq!(
                got.visible_len(),
                want.visible_len(),
                "layer {layer} length"
            );
        }
        let again = policy.snapshot(&restored, len).unwrap().unwrap();
        assert_same_snapshot(&again, &snapshot, "snapshot of the restored state");
    }
}

#[test]
fn truncation_follows_the_sliding_ring() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let policy = windowed_policy();
    // Unwrapped: any shorter prefix is reachable, and the cut state is the
    // state of a prefill that stopped there.
    let (state, len) = filled_windowed(3, 0);
    let snapshot = policy.snapshot(&state, len).unwrap().unwrap();
    assert!(policy.truncatable_to(&snapshot, 2));
    assert!(policy.truncatable_to(&snapshot, 3));
    assert!(!policy.truncatable_to(&snapshot, 4), "past the snapshot");
    let cut = policy
        .restore_truncated(fresh_windowed(), &snapshot, 2)
        .expect("truncated restore");
    assert_eq!(cut[0].offset(), 2);
    assert_eq!(cut[1].offset(), 2);
    let (short, _) = filled_windowed(2, 0);
    for layer in 0..2 {
        assert_eq!(cut[layer].visible_len(), 2, "layer {layer} live rows");
        assert!(
            live_rows(&cut[layer], 2) == live_rows(&short[layer], 2),
            "layer {layer}: a cut state holds the rows of a shorter prefill"
        );
    }

    // Wrapped: logical token t no longer sits at slot t.
    let (state, len) = filled_windowed(3, 6);
    let snapshot = policy.snapshot(&state, len).unwrap().unwrap();
    assert!(!policy.truncatable_to(&snapshot, 5));
    let err = policy
        .restore_truncated(fresh_windowed(), &snapshot, 5)
        .err()
        .expect("a wrapped ring declines truncation");
    assert!(err.contains("cannot be truncated"), "{err}");
}

#[test]
fn a_mismatched_restore_is_a_named_error() {
    let policy = windowed_policy();
    let (state, len) = filled_windowed(3, 0);
    let snapshot = policy.snapshot(&state, len).unwrap().unwrap();

    let foreign = ModelStateSnapshot::new("gemma4", 4);
    let err = policy
        .restore(fresh_windowed(), &foreign)
        .err()
        .expect("family");
    assert_eq!(err, "cannot restore gemma4 snapshot into Gemma 3");
    assert!(!policy.truncatable_to(&foreign, 2));
    assert!(policy.state_checkpoint(&foreign).is_none());

    let mut short = fresh_windowed();
    short.pop();
    let err = policy.restore(short, &snapshot).err().expect("layer count");
    assert!(err.contains("2 layers of state, the model has 3"), "{err}");

    let mut swapped = fresh_windowed();
    swapped.swap(0, 1);
    let err = policy
        .restore(swapped, &snapshot)
        .err()
        .expect("layer kinds");
    assert!(
        err.contains("layer0: holds full storage, the model declares Sliding"),
        "{err}"
    );

    // An Fp16 snapshot does not land in a quantized cache.
    let quantized = LayerState::for_kinds(&windowed_kinds(), Some(&[KVCacheMode::Int8; 3]), 0);
    let err = policy
        .restore(quantized, &snapshot)
        .err()
        .expect("cache mode");
    assert!(
        err.contains("does not match configured cache mode"),
        "{err}"
    );

    // A windowed family has no encoding for a recurrent layer.
    let policy = StatePolicy::new(GEMMA3, vec![LayerStateKind::Recurrent]);
    let state = LayerState::for_kinds(&[LayerStateKind::Recurrent], None, 0);
    let err = policy.snapshot(&state, 1).err().expect("no encoding");
    assert!(err.contains("recurrent storage has no"), "{err}");
}

#[test]
fn a_ring_checkpoint_exists_once_a_ring_has_wrapped() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let policy = windowed_policy();
    let (unwrapped, len) = filled_windowed(3, 0);
    let snapshot = policy.snapshot(&unwrapped, len).unwrap().unwrap();
    assert!(
        policy.state_checkpoint(&snapshot).is_none(),
        "an unwrapped snapshot truncates on its own"
    );

    // The checkpoint at 9 tokens and a donor at 11 tokens of the same run.
    let (at_boundary, boundary_len) = filled_windowed(3, 6);
    let boundary = policy
        .snapshot(&at_boundary, boundary_len)
        .unwrap()
        .unwrap();
    let checkpoint = policy.state_checkpoint(&boundary).expect("ring checkpoint");
    assert!(
        checkpoint
            .tensor_names()
            .all(|name| name.contains(".rotating.")),
        "a ring checkpoint holds only ring tensors"
    );
    let (longer, longer_len) = filled_windowed(3, 8);
    let donor = policy.snapshot(&longer, longer_len).unwrap().unwrap();

    let rebuilt = policy
        .restore_from_checkpoint(fresh_windowed(), &checkpoint, &donor)
        .expect("checkpoint restore");
    // The ring comes from the checkpoint, tensor for tensor. The full layer
    // is the donor's, cut back: the boundary's live rows.
    let rebuilt_snapshot = policy.snapshot(&rebuilt, boundary_len).unwrap().unwrap();
    assert_same_snapshot(
        &rebuilt_snapshot.subset(|name| name.starts_with("layer0.")),
        &boundary.subset(|name| name.starts_with("layer0.")),
        "the ring of checkpoint + donor versus the boundary state",
    );
    assert_eq!(rebuilt[1].offset(), boundary_len as i32);
    assert!(
        live_rows(&rebuilt[1], boundary_len as i32)
            == live_rows(&at_boundary[1], boundary_len as i32),
        "the full layer holds the boundary's rows"
    );

    let err = policy
        .restore_from_checkpoint(fresh_windowed(), &donor, &boundary)
        .err()
        .expect("a donor shorter than the checkpoint");
    assert!(err.contains("longer than its"), "{err}");
}

fn hybrid_kinds() -> Vec<LayerStateKind> {
    vec![LayerStateKind::Recurrent, LayerStateKind::Full]
}

fn fresh_hybrid() -> Vec<LayerState> {
    vec![
        LayerState::Recurrent(RecurrentState::with_slots(&["conv_state", "state_cache"])),
        LayerState::Kv(KVCache::new()),
    ]
}

fn filled_hybrid(tokens: i32) -> Vec<LayerState> {
    let mut state = fresh_hybrid();
    let [LayerState::Recurrent(recurrent), LayerState::Kv(attention)] = state.as_mut_slice() else {
        panic!("hybrid fixture layout");
    };
    recurrent.put("conv_state", Some(rows(1, tokens as f32)));
    recurrent.put("state_cache", Some(rows(2, 7.0 + tokens as f32)));
    recurrent.offset = tokens;
    let _ = attention.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    state
}

#[test]
fn a_hybrid_snapshot_is_what_the_model_owned_encoder_writes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = 5;
    let state = filled_hybrid(tokens);
    let policy = StatePolicy::new(QWEN35, hybrid_kinds());
    let got = policy
        .snapshot(&state, tokens as usize)
        .expect("snapshot")
        .expect("a hybrid always stores its snapshot");

    let mut linear = GatedDeltaCache::new();
    linear.conv_state = Some(rows(1, tokens as f32));
    linear.state_cache = Some(rows(2, 7.0 + tokens as f32));
    linear.offset = tokens;
    let mut attention = KVCache::new();
    let _ = attention.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let caches = [
        Qwen3NextCache::Linear(linear),
        Qwen3NextCache::Attention(attention),
    ];
    let mut want = ModelStateSnapshot::new("qwen3_5", tokens as usize);
    for (idx, cache) in caches.iter().enumerate() {
        cache
            .snapshot_into(&mut want, &format!("layer{idx}"))
            .expect("model-owned snapshot");
    }
    assert_same_snapshot(&got, &want, "hybrid snapshot");
    assert_eq!(
        got.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.linear.conv_state",
            "layer0.linear.state_cache",
            "layer1.attention.mode",
            "layer1.attention.keys",
            "layer1.attention.values",
        ]
    );
}

#[test]
fn a_hybrid_restores_whole_and_from_a_checkpoint_but_never_truncates() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let policy = StatePolicy::new(QWEN35, hybrid_kinds());
    let boundary_state = filled_hybrid(3);
    let boundary = policy.snapshot(&boundary_state, 3).unwrap().unwrap();
    let donor_state = filled_hybrid(5);
    let donor = policy.snapshot(&donor_state, 5).unwrap().unwrap();

    let restored = policy.restore(fresh_hybrid(), &donor).expect("restore");
    assert_eq!(restored[0].offset(), 5);
    assert_eq!(restored[1].offset(), 5);
    assert_same_snapshot(
        &policy.snapshot(&restored, 5).unwrap().unwrap(),
        &donor,
        "hybrid round trip",
    );

    assert!(
        !policy.truncatable_to(&donor, 3),
        "recurrent state cannot be rewound"
    );
    assert!(policy.restore_truncated(fresh_hybrid(), &donor, 3).is_err());

    let checkpoint = policy.state_checkpoint(&boundary).expect("checkpoint");
    assert_eq!(
        checkpoint.tensor_names().collect::<Vec<_>>(),
        vec!["layer0.linear.conv_state", "layer0.linear.state_cache"]
    );
    let rebuilt = policy
        .restore_from_checkpoint(fresh_hybrid(), &checkpoint, &donor)
        .expect("checkpoint restore");
    assert_eq!(rebuilt[0].offset(), 3);
    assert_eq!(
        rebuilt[1].offset(),
        3,
        "the donor's rows cut back to the checkpoint"
    );
    let recurrent = rebuilt[0].as_recurrent().expect("recurrent layer");
    let conv = recurrent.get("conv_state").expect("conv state");
    let want = boundary.tensor("layer0.linear.conv_state").expect("stored");
    mlxcel_core::eval(conv);
    mlxcel_core::eval(want);
    assert!(mlxcel_core::array_to_raw_bytes(conv) == mlxcel_core::array_to_raw_bytes(want));

    // A checkpoint that lost a recurrent slot is refused, as is a foreign pair.
    let partial = checkpoint.subset(|name| name.ends_with("conv_state"));
    let err = policy
        .restore_from_checkpoint(fresh_hybrid(), &partial, &donor)
        .err()
        .expect("missing slot");
    assert!(err.contains("checkpoint has no state_cache"), "{err}");
    let foreign = ModelStateSnapshot::new("qwen3_next", 3);
    let err = policy
        .restore_from_checkpoint(fresh_hybrid(), &foreign, &donor)
        .err()
        .expect("foreign checkpoint");
    assert!(err.contains("into Qwen 3.5"), "{err}");
}

/// `donor` with its attention keys and values replaced by `keys` and `values`.
fn with_attention(
    donor: &ModelStateSnapshot,
    keys: &MlxArray,
    values: &MlxArray,
) -> ModelStateSnapshot {
    let mut forged = donor
        .subset(|name| !name.ends_with(".attention.keys") && !name.ends_with(".attention.values"));
    forged.push_tensor("layer1.attention.keys", keys);
    forged.push_tensor("layer1.attention.values", values);
    forged
}

/// Every restore validates the attention tensors it installs, the checkpoint
/// restore included: a donor whose keys and values are not one pair, or hold
/// fewer rows than the restored offset, is a named error, never a state.
#[test]
fn every_restore_refuses_attention_tensors_that_do_not_fit() {
    let policy = StatePolicy::new(QWEN35, hybrid_kinds());
    let boundary = policy.snapshot(&filled_hybrid(3), 3).unwrap().unwrap();
    let donor = policy.snapshot(&filled_hybrid(5), 5).unwrap().unwrap();
    let checkpoint = policy.state_checkpoint(&boundary).expect("checkpoint");

    // Values of another head count than the keys.
    let values = mlxcel_core::from_slice_f32(&[0.0; 5 * 3], &[1, 1, 5, 3]);
    let mismatched = with_attention(&donor, &rows(5, 1.0), &values);
    let err = policy
        .restore(fresh_hybrid(), &mismatched)
        .err()
        .expect("whole restore of a mismatched pair");
    assert!(err.contains("not one [B, H, T, D] pair"), "{err}");
    let err = policy
        .restore_from_checkpoint(fresh_hybrid(), &checkpoint, &mismatched)
        .err()
        .expect("checkpoint restore over a mismatched pair");
    assert!(
        err.contains("Qwen 3.5 layer1") && err.contains("not one [B, H, T, D] pair"),
        "{err}"
    );

    // Two rows behind a five-token donor and a three-token checkpoint.
    let short = with_attention(&donor, &rows(2, 1.0), &rows(2, 2.0));
    let err = policy
        .restore(fresh_hybrid(), &short)
        .err()
        .expect("whole restore of too few rows");
    assert!(
        err.contains("2 rows of keys cannot cover an offset of 5"),
        "{err}"
    );
    let err = policy
        .restore_from_checkpoint(fresh_hybrid(), &checkpoint, &short)
        .err()
        .expect("checkpoint restore over too few rows");
    assert!(
        err.contains("2 rows of keys cannot cover an offset of 3"),
        "{err}"
    );

    // No attention rows at all behind a five-token donor.
    let rowless = donor
        .subset(|name| !name.ends_with(".attention.keys") && !name.ends_with(".attention.values"));
    let err = policy
        .restore(fresh_hybrid(), &rowless)
        .err()
        .expect("whole restore with no attention rows");
    assert!(
        err.contains("no keys or values behind an offset of 5"),
        "{err}"
    );

    // The well-formed pair still restores.
    assert!(
        policy
            .restore_from_checkpoint(fresh_hybrid(), &checkpoint, &donor)
            .is_ok()
    );
}

#[test]
fn a_buffered_rotating_ring_refuses_snapshot_donation() {
    let policy = windowed_policy();
    let (mut state, len) = filled_windowed(4, 2);
    assert!(
        policy.snapshot(&state, len).expect("unbuffered").is_some(),
        "an unbuffered ring donates a snapshot"
    );
    let LayerState::Rotating(ring) = &mut state[0] else {
        panic!("layer 0 is a sliding ring");
    };
    ring.enable_speculative_buffer(4)
        .expect("enable speculative buffer");
    assert!(
        policy.snapshot(&state, len).expect("buffered").is_none(),
        "a buffered rotating ring must refuse snapshot donation"
    );
}

#[test]
fn chunked_snapshot_matches_llama4_encoder_and_gates_truncation_on_front_trim() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::models::llama4::Llama4Cache;
    use mlxcel_core::layers::ChunkedKVCache;

    const CHUNK: i32 = 4;
    const LLAMA4: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
        family: "llama4",
        label: "Llama 4",
        encoding: LayerStateEncoding::Chunked {
            standard: "standard",
            chunked: "chunked",
        },
    };
    let kinds = vec![
        LayerStateKind::Chunked { chunk: CHUNK },
        LayerStateKind::Full,
        LayerStateKind::None,
    ];
    let policy = StatePolicy::new(LLAMA4, kinds.clone());

    for (prefill, trim_front, expect_truncatable) in [(4, false, true), (6, true, false)] {
        let mut generic = LayerState::for_kinds(&kinds, None, 0);
        let mut legacy = [
            Llama4Cache::Chunked(ChunkedKVCache::new(CHUNK)),
            Llama4Cache::Regular(KVCache::new()),
            Llama4Cache::Regular(KVCache::new()),
        ];

        let k0 = rows(prefill, 1.0);
        let v0 = rows(prefill, 2.0);
        let k1 = rows(prefill, 100.0);
        let v1 = rows(prefill, 101.0);

        let _ = generic[0]
            .as_chunked_mut()
            .unwrap()
            .update_and_fetch(mlxcel_core::copy(&k0), mlxcel_core::copy(&v0));
        let _ = generic[1]
            .as_kv_mut()
            .unwrap()
            .update_and_fetch(mlxcel_core::copy(&k1), mlxcel_core::copy(&v1));
        if trim_front {
            generic[0].as_chunked_mut().unwrap().maybe_trim_front();
        }

        let _ = legacy[0].update_and_fetch(k0, v0);
        let _ = legacy[1].update_and_fetch(k1, v1);
        if trim_front {
            legacy[0].maybe_trim_front();
        }

        let got = policy
            .snapshot(&generic, prefill as usize)
            .expect("generic chunked snapshot")
            .expect("non-empty snapshot");
        let mut want = ModelStateSnapshot::new("llama4", prefill as usize);
        for (idx, cache) in legacy.iter().enumerate() {
            cache
                .snapshot_into(&mut want, &format!("layer{idx}"))
                .expect("legacy chunked snapshot");
        }

        assert_eq!(got.family(), want.family());
        assert_eq!(got.token_len(), want.token_len());
        let got_names: Vec<&str> = got.tensor_names().collect();
        let want_names: Vec<&str> = want.tensor_names().collect();
        assert_eq!(got_names, want_names);
        for name in got_names {
            let g = got.tensor(name).unwrap();
            let w = want.tensor(name).unwrap();
            assert_eq!(mlxcel_core::array_shape(g), mlxcel_core::array_shape(w));
            assert_eq!(mlxcel_core::array_dtype(g), mlxcel_core::array_dtype(w));
            assert!(mlxcel_core::item_bool(&mlxcel_core::array_equal(
                g, w, false
            )));
        }

        // Whole restore works on both sides of the chunk boundary.
        let restored = policy
            .restore(LayerState::for_kinds(&kinds, None, 0), &got)
            .expect("chunked restore");
        assert_eq!(restored[0].offset(), prefill);
        assert_eq!(
            restored[0].as_chunked().unwrap().start_position,
            if trim_front { prefill - CHUNK } else { 0 }
        );
        assert_eq!(restored[1].offset(), prefill);

        // Truncation is offered only while start_position == 0.
        assert_eq!(policy.truncatable_to(&got, 2), expect_truncatable);
        let trunc = policy.restore_truncated(LayerState::for_kinds(&kinds, None, 0), &got, 2);
        if expect_truncatable {
            let trunc = trunc.expect("untrimmed chunked snapshot truncates");
            assert_eq!(trunc[0].offset(), 2);
            assert_eq!(trunc[1].offset(), 2);
        } else {
            assert!(trunc.is_err(), "front-trimmed chunked snapshot must refuse");
        }

        // Chunked families do not produce or restore state checkpoints.
        assert!(policy.state_checkpoint(&got).is_none());
        let err = policy
            .restore_from_checkpoint(LayerState::for_kinds(&kinds, None, 0), &got, &got)
            .err()
            .expect("chunked checkpoint restore must error");
        assert!(err.contains("does not support state checkpoints"), "{err}");
    }
}

#[test]
fn a_bailing_moe_linear_snapshot_matches_the_model_owned_encoder() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::models::bailing_moe_linear::{
        BAILING_MOE_LINEAR_LAYER_STATE_SNAPSHOT, BailingLinearCache, LinearAttentionCache,
    };
    let tokens = 5;
    let mut rec = RecurrentState::with_slots(&["state"]);
    rec.put("state", Some(rows(1, 3.0)));
    rec.offset = tokens;
    let mut kv = KVCache::new();
    let _ = kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let state = vec![LayerState::Recurrent(rec), LayerState::Kv(kv)];

    let policy = StatePolicy::new(BAILING_MOE_LINEAR_LAYER_STATE_SNAPSHOT, hybrid_kinds());
    let got = policy
        .snapshot(&state, tokens as usize)
        .expect("snapshot")
        .expect("bailing snapshot");

    let mut linear = LinearAttentionCache::new();
    linear.state = Some(rows(1, 3.0));
    linear.offset = tokens;
    let mut attn = KVCache::new();
    let _ = attn.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let caches = [
        BailingLinearCache::Linear(linear),
        BailingLinearCache::Attention(attn),
    ];
    let mut want = ModelStateSnapshot::new("bailing_moe_linear", tokens as usize);
    for (idx, cache) in caches.iter().enumerate() {
        cache
            .snapshot_into(&mut want, &format!("layer{idx}"))
            .expect("model-owned snapshot");
    }
    assert_same_snapshot(&got, &want, "bailing_moe_linear snapshot");
    assert_eq!(
        got.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.linear.state",
            "layer1.attention.mode",
            "layer1.attention.keys",
            "layer1.attention.values",
        ]
    );
}

#[test]
fn a_qwen3_next_snapshot_matches_the_model_owned_encoder() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::models::qwen3_next::QWEN3_NEXT_LAYER_STATE_SNAPSHOT;
    let tokens = 5;
    let state = filled_hybrid(tokens);
    let policy = StatePolicy::new(QWEN3_NEXT_LAYER_STATE_SNAPSHOT, hybrid_kinds());
    let got = policy
        .snapshot(&state, tokens as usize)
        .expect("snapshot")
        .expect("qwen3_next snapshot");

    let mut linear = GatedDeltaCache::new();
    linear.conv_state = Some(rows(1, tokens as f32));
    linear.state_cache = Some(rows(2, 7.0 + tokens as f32));
    linear.offset = tokens;
    let mut attention = KVCache::new();
    let _ = attention.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let caches = [
        Qwen3NextCache::Linear(linear),
        Qwen3NextCache::Attention(attention),
    ];
    let mut want = ModelStateSnapshot::new("qwen3_next", tokens as usize);
    for (idx, cache) in caches.iter().enumerate() {
        cache
            .snapshot_into(&mut want, &format!("layer{idx}"))
            .expect("model-owned snapshot");
    }
    assert_same_snapshot(&got, &want, "qwen3_next snapshot");
    assert_eq!(
        got.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.linear.conv_state",
            "layer0.linear.state_cache",
            "layer1.attention.mode",
            "layer1.attention.keys",
            "layer1.attention.values",
        ]
    );
}

#[test]
fn kimi_linear_and_kimi_k3_snapshots_and_checkpoints_round_trip() {
    use crate::models::kimi_k3::KIMI_K3_LAYER_STATE_SNAPSHOT;
    use crate::models::kimi_linear::KIMI_LINEAR_LAYER_STATE_SNAPSHOT;

    let kl_slots = ["q_conv_state", "k_conv_state", "v_conv_state", "ssm_state"];
    let make_kl = |tokens: i32| {
        let mut rec = RecurrentState::with_slots(&kl_slots);
        for (i, slot) in kl_slots.iter().enumerate() {
            rec.put(slot, Some(rows(1, (tokens + i as i32) as f32)));
        }
        rec.offset = tokens;
        let mut kv = KVCache::new();
        let _ = kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
        vec![LayerState::Recurrent(rec), LayerState::Kv(kv)]
    };
    let kl_policy = StatePolicy::new(KIMI_LINEAR_LAYER_STATE_SNAPSHOT, hybrid_kinds());
    let kl_snap3 = kl_policy.snapshot(&make_kl(3), 3).unwrap().unwrap();
    let kl_snap5 = kl_policy.snapshot(&make_kl(5), 5).unwrap().unwrap();
    assert_eq!(
        kl_snap3.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.linear.q_conv_state",
            "layer0.linear.k_conv_state",
            "layer0.linear.v_conv_state",
            "layer0.linear.ssm_state",
            "layer1.attention.mode",
            "layer1.attention.keys",
            "layer1.attention.values",
        ]
    );
    let kl_ckpt = kl_policy
        .state_checkpoint(&kl_snap3)
        .expect("kl checkpoint");
    let kl_fresh = vec![
        LayerState::Recurrent(RecurrentState::with_slots(&kl_slots)),
        LayerState::Kv(KVCache::new()),
    ];
    let kl_rebuilt = kl_policy
        .restore_from_checkpoint(kl_fresh, &kl_ckpt, &kl_snap5)
        .expect("kl checkpoint restore");
    assert_eq!(kl_rebuilt[0].offset(), 3);
    assert_eq!(kl_rebuilt[1].offset(), 3);

    let k3_slots = ["conv", "ssm"];
    let make_k3 = |tokens: i32| {
        let mut rec = RecurrentState::with_slots(&k3_slots);
        rec.put("conv", Some(rows(1, tokens as f32)));
        rec.put("ssm", Some(rows(2, (tokens + 4) as f32)));
        rec.offset = tokens;
        let mut kv = KVCache::new();
        let _ = kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
        vec![LayerState::Recurrent(rec), LayerState::Kv(kv)]
    };
    let k3_policy = StatePolicy::new(KIMI_K3_LAYER_STATE_SNAPSHOT, hybrid_kinds());
    let k3_snap3 = k3_policy.snapshot(&make_k3(3), 3).unwrap().unwrap();
    let k3_snap5 = k3_policy.snapshot(&make_k3(5), 5).unwrap().unwrap();
    assert_eq!(
        k3_snap3.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.linear.conv",
            "layer0.linear.ssm",
            "layer1.attention.mode",
            "layer1.attention.keys",
            "layer1.attention.values",
        ]
    );
    let k3_ckpt = k3_policy
        .state_checkpoint(&k3_snap3)
        .expect("k3 checkpoint");
    let k3_fresh = vec![
        LayerState::Recurrent(RecurrentState::with_slots(&k3_slots)),
        LayerState::Kv(KVCache::new()),
    ];
    let k3_rebuilt = k3_policy
        .restore_from_checkpoint(k3_fresh, &k3_ckpt, &k3_snap5)
        .expect("k3 checkpoint restore");
    assert_eq!(k3_rebuilt[0].offset(), 3);
    assert_eq!(k3_rebuilt[1].offset(), 3);
}

#[test]
fn falcon_h1_snapshot_matches_legacy_encoder_and_pins_names() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::models::falcon_h1::{FALCON_H1_LAYER_STATE_SNAPSHOT, FalconH1LayerCache};
    use crate::models::mamba2::Mamba2Cache;

    let tokens = 4;
    let kinds = vec![LayerStateKind::FullAndRecurrent];
    let policy = StatePolicy::new(FALCON_H1_LAYER_STATE_SNAPSHOT, kinds.clone());

    let mk_conv = || mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
    let mk_ssm = || mlxcel_core::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 2, 2]);
    let mut kv = KVCache::new_with_mode(KVCacheMode::Fp16);
    let _ = kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));

    let mut rec = RecurrentState::new();
    rec.put("conv_state", Some(mk_conv()));
    rec.put("ssm_state", Some(mk_ssm()));
    rec.offset = tokens;
    let state = vec![LayerState::KvAndRecurrent { kv, recurrent: rec }];

    let got = policy
        .snapshot(&state, tokens as usize)
        .expect("snapshot")
        .expect("non-empty");

    // Legacy model-owned encoder.
    let mut legacy_kv = KVCache::new_with_mode(KVCacheMode::Fp16);
    let _ = legacy_kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let legacy = FalconH1LayerCache {
        mamba: Mamba2Cache {
            conv_state: Some(mk_conv()),
            ssm_state: Some(mk_ssm()),
        },
        attn: legacy_kv,
    };
    let mut want = ModelStateSnapshot::new("falcon_h1", tokens as usize);
    legacy.snapshot_into(&mut want, "layer0");

    assert_same_snapshot(&got, &want, "falcon_h1 encoder parity");
    assert_eq!(
        got.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.mamba.conv_state",
            "layer0.mamba.ssm_state",
            "layer0.attn.keys",
            "layer0.attn.values",
        ]
    );

    // Both generic restore and legacy restore_from consume the same snapshot.
    let fresh = vec![LayerState::KvAndRecurrent {
        kv: KVCache::new(),
        recurrent: RecurrentState::with_slots(&["conv_state", "ssm_state"]),
    }];
    let restored = policy.restore(fresh, &got).expect("generic restore");
    let again = policy
        .snapshot(&restored, tokens as usize)
        .unwrap()
        .unwrap();
    assert_same_snapshot(&again, &got, "falcon_h1 round trip");

    let mut legacy_restored = FalconH1LayerCache {
        mamba: Mamba2Cache::new(),
        attn: KVCache::new(),
    };
    legacy_restored.restore_from(&got, "layer0");
    assert_eq!(legacy_restored.attn.offset, tokens);
    assert!(legacy_restored.mamba.conv_state.is_some());
    assert!(legacy_restored.mamba.ssm_state.is_some());
}

#[test]
fn granitemoehybrid_and_plamo2_snapshots_match_legacy_encoders_and_pin_names() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::models::granitemoehybrid::GraniteMoeHybridLayerCache;
    use crate::models::mamba2::Mamba2Cache;
    use crate::models::plamo2::{PLAMO2_LAYER_STATE_SNAPSHOT, Plamo2LayerCache};

    let tokens = 4;
    let kinds = vec![LayerStateKind::Recurrent, LayerStateKind::Full];
    let mk_conv = || mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
    let mk_ssm = || mlxcel_core::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 2, 2]);

    // PLaMo 2.
    let plamo_policy = StatePolicy::new(PLAMO2_LAYER_STATE_SNAPSHOT, kinds.clone());
    let mut rec = RecurrentState::new();
    rec.put("conv_state", Some(mk_conv()));
    rec.put("ssm_state", Some(mk_ssm()));
    rec.offset = tokens;
    let mut kv = KVCache::new_with_mode(KVCacheMode::Fp16);
    let _ = kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let state = vec![LayerState::Recurrent(rec), LayerState::Kv(kv)];
    let got = plamo_policy
        .snapshot(&state, tokens as usize)
        .unwrap()
        .unwrap();

    let mut legacy_kv = KVCache::new_with_mode(KVCacheMode::Fp16);
    let _ = legacy_kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let legacy_plamo = [
        Plamo2LayerCache::Mamba(Mamba2Cache {
            conv_state: Some(mk_conv()),
            ssm_state: Some(mk_ssm()),
        }),
        Plamo2LayerCache::Attention(legacy_kv),
    ];
    let mut want_plamo = ModelStateSnapshot::new("plamo2", tokens as usize);
    for (idx, c) in legacy_plamo.iter().enumerate() {
        c.snapshot_into(&mut want_plamo, &format!("layer{idx}"));
    }
    assert_same_snapshot(&got, &want_plamo, "plamo2 encoder parity");
    assert_eq!(
        got.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.mamba.conv_state",
            "layer0.mamba.ssm_state",
            "layer1.attn.keys",
            "layer1.attn.values",
        ]
    );
    let mut plamo_restored = [
        Plamo2LayerCache::Mamba(Mamba2Cache::new()),
        Plamo2LayerCache::Attention(KVCache::new()),
    ];
    for (idx, c) in plamo_restored.iter_mut().enumerate() {
        c.restore_from(&got, &format!("layer{idx}"));
    }

    // GraniteMoeHybrid (same RecurrentHybrid encoding under family "granitemoehybrid").
    let granite_spec = LayerStateSnapshotSpec {
        family: "granitemoehybrid",
        label: "GraniteMoeHybrid",
        encoding: PLAMO2_LAYER_STATE_SNAPSHOT.encoding,
    };
    let granite_policy = StatePolicy::new(granite_spec, kinds);
    let got_granite = granite_policy
        .snapshot(&state, tokens as usize)
        .unwrap()
        .unwrap();
    let mut legacy_kv2 = KVCache::new_with_mode(KVCacheMode::Fp16);
    let _ = legacy_kv2.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let legacy_granite = [
        GraniteMoeHybridLayerCache::Mamba(Mamba2Cache {
            conv_state: Some(mk_conv()),
            ssm_state: Some(mk_ssm()),
        }),
        GraniteMoeHybridLayerCache::Attention(legacy_kv2),
    ];
    let mut want_granite = ModelStateSnapshot::new("granitemoehybrid", tokens as usize);
    for (idx, c) in legacy_granite.iter().enumerate() {
        c.snapshot_into(&mut want_granite, &format!("layer{idx}"));
    }
    assert_same_snapshot(
        &got_granite,
        &want_granite,
        "granitemoehybrid encoder parity",
    );
    let mut granite_restored = [
        GraniteMoeHybridLayerCache::Mamba(Mamba2Cache::new()),
        GraniteMoeHybridLayerCache::Attention(KVCache::new()),
    ];
    for (idx, c) in granite_restored.iter_mut().enumerate() {
        c.restore_from(&got_granite, &format!("layer{idx}"));
    }
}

#[test]
fn nemotron_h_snapshot_skips_empty_blocks_and_pins_names() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = 4;
    let spec = LayerStateSnapshotSpec {
        family: "nemotron_h",
        label: "Nemotron-H",
        encoding: LayerStateEncoding::RecurrentHybrid {
            attention: Some("attn"),
            attention_modes: false,
            rotating: None,
            recurrent: Some("mamba"),
            skip_empty_index: true,
        },
    };
    // Mamba, MLP (None), Attention, MoE (None).
    let kinds = vec![
        LayerStateKind::Recurrent,
        LayerStateKind::None,
        LayerStateKind::Full,
        LayerStateKind::None,
    ];
    let policy = StatePolicy::new(spec, kinds.clone());
    let mut rec = RecurrentState::new();
    rec.put(
        "conv_state",
        Some(mlxcel_core::from_slice_f32(&[1.0, 2.0], &[1, 2])),
    );
    rec.put(
        "ssm_state",
        Some(mlxcel_core::from_slice_f32(&[3.0, 4.0], &[1, 2])),
    );
    rec.offset = tokens;
    let mut kv = KVCache::new_with_mode(KVCacheMode::Fp16);
    let _ = kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    let state = vec![
        LayerState::Recurrent(rec),
        LayerState::Empty,
        LayerState::Kv(kv),
        LayerState::Empty,
    ];
    let got = policy.snapshot(&state, tokens as usize).unwrap().unwrap();
    // Attention is at model layer 2, but cached-block index 1 because MLP at layer 1 is skipped.
    assert_eq!(
        got.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.mamba.conv_state",
            "layer0.mamba.ssm_state",
            "layer1.attn.keys",
            "layer1.attn.values",
        ]
    );
    let fresh = vec![
        LayerState::Recurrent(RecurrentState::with_slots(&["conv_state", "ssm_state"])),
        LayerState::Empty,
        LayerState::Kv(KVCache::new()),
        LayerState::Empty,
    ];
    let restored = policy.restore(fresh, &got).expect("nemotron_h restore");
    let again = policy
        .snapshot(&restored, tokens as usize)
        .unwrap()
        .unwrap();
    assert_same_snapshot(&again, &got, "nemotron_h round trip");
}

#[test]
fn inkling_live_window_and_recurrent_snapshot_round_trips_and_pins_names() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = 6;
    let spec = LayerStateSnapshotSpec {
        family: "inkling",
        label: "Inkling",
        encoding: LayerStateEncoding::LiveWindowAndRecurrent,
    };
    let kinds = vec![LayerStateKind::FullAndRecurrent];
    let policy = StatePolicy::new(spec, kinds.clone());

    let mut kv = KVCache::new_with_mode(KVCacheMode::Fp16);
    let _ = kv.update_and_fetch(rows(tokens, 1.0), rows(tokens, 2.0));
    // Simulate Inkling's live-window front trim (start_position = 2, seq_len = 4, offset = 6).
    kv.trim_front(2);
    assert_eq!(kv.offset, 6);
    assert_eq!(kv.seq_len(), 4);

    let mut rec = RecurrentState::new();
    rec.put(
        "conv_state",
        Some(mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0], &[1, 3])),
    );
    // Transient verify-block tail must not leak into snapshots.
    rec.put_transient(
        "block_tail",
        Some(mlxcel_core::from_slice_f32(&[9.0], &[1])),
    );
    rec.offset = tokens;

    let state = vec![LayerState::KvAndRecurrent { kv, recurrent: rec }];
    let got = policy.snapshot(&state, tokens as usize).unwrap().unwrap();
    assert_eq!(
        got.tensor_names().collect::<Vec<_>>(),
        vec![
            "layer0.keys",
            "layer0.values",
            "layer0.offset",
            "layer0.conv_state",
        ]
    );

    let fresh = vec![LayerState::KvAndRecurrent {
        kv: KVCache::new(),
        recurrent: RecurrentState::with_slots(&["conv_state"]),
    }];
    let restored = policy.restore(fresh, &got).expect("inkling restore");
    let LayerState::KvAndRecurrent { kv, recurrent } = &restored[0] else {
        panic!("expected KvAndRecurrent");
    };
    assert_eq!(kv.offset, 6);
    assert_eq!(kv.seq_len(), 4);
    assert!(recurrent.get("conv_state").is_some());
    assert!(recurrent.get_transient("block_tail").is_none());

    let again = policy
        .snapshot(&restored, tokens as usize)
        .unwrap()
        .unwrap();
    assert_same_snapshot(&again, &got, "inkling round trip");
}

#[test]
fn composite_windowed_snapshot_pins_names_truncates_and_checkpoints() {
    let kinds = vec![LayerStateKind::composite([
        LayerStateKind::Full,
        LayerStateKind::sliding(WINDOW),
    ])];
    let policy = StatePolicy::new(GEMMA3, kinds.clone());

    let make_state = |tokens: i32| {
        let mut full = KVCache::new();
        let mut rotating = RotatingKVCache::new(WINDOW);
        let _ = full.update_and_fetch(rows(tokens, 1.0), rows(tokens, 100.0));
        let _ = rotating.update_and_fetch(rows(tokens, 2.0), rows(tokens, 200.0));
        vec![LayerState::Composite(vec![
            LayerState::Kv(full),
            LayerState::Rotating(rotating),
        ])]
    };

    // Unwrapped: pins exact names against the individual kv_snapshot encoders,
    // round-trips, and truncates cleanly.
    let unwrapped_state = make_state(3);
    let generic = policy
        .snapshot(&unwrapped_state, 3)
        .expect("snapshot")
        .expect("non-empty");
    let mut manual = ModelStateSnapshot::new(GEMMA3.family, 3);
    let names = KvSnapshotNames::new(GEMMA3.label, "standard", "rotating");
    let parts = unwrapped_state[0].as_composite().expect("composite");
    kv_snapshot::snapshot_standard(parts[0].as_kv().expect("kv"), &mut manual, "layer0", names)
        .expect("manual standard");
    kv_snapshot::snapshot_rotating(
        parts[1].as_rotating().expect("rotating"),
        &mut manual,
        "layer0",
        names,
    )
    .expect("manual rotating");
    assert_eq!(
        generic.tensor_names().collect::<Vec<_>>(),
        manual.tensor_names().collect::<Vec<_>>()
    );
    assert!(generic.tensor("layer0.standard.keys").is_some());
    assert!(generic.tensor("layer0.rotating.keys").is_some());

    let restored = policy
        .restore(LayerState::for_kinds(&kinds, None, 0), &generic)
        .expect("restore");
    assert_eq!(restored[0].offset(), 3);
    let rparts = restored[0].as_composite().expect("composite");
    assert_eq!(rparts[0].offset(), 3);
    assert_eq!(rparts[1].offset(), 3);

    assert!(policy.truncatable_to(&generic, 2));
    let cut = policy
        .restore_truncated(LayerState::for_kinds(&kinds, None, 0), &generic, 2)
        .expect("truncate");
    assert_eq!(cut[0].offset(), 2);
    assert_eq!(cut[0].as_composite().expect("composite")[1].offset(), 2);

    // Wrapped: cannot truncate, produces a ring checkpoint, and restores from
    // checkpoint + longer donor.
    let boundary = policy
        .snapshot(&make_state(WINDOW + 2), (WINDOW + 2) as usize)
        .expect("boundary snapshot")
        .expect("non-empty");
    assert!(!policy.truncatable_to(&boundary, 3));
    let checkpoint = policy
        .state_checkpoint(&boundary)
        .expect("wrapped composite ring checkpoint");
    let donor = policy
        .snapshot(&make_state(WINDOW + 5), (WINDOW + 5) as usize)
        .expect("donor snapshot")
        .expect("non-empty");
    let rebuilt = policy
        .restore_from_checkpoint(LayerState::for_kinds(&kinds, None, 0), &checkpoint, &donor)
        .expect("checkpoint restore");
    assert_eq!(rebuilt[0].offset(), WINDOW + 2);
    let bparts = rebuilt[0].as_composite().expect("composite");
    assert_eq!(bparts[0].offset(), WINDOW + 2);
    assert_eq!(bparts[1].offset(), WINDOW + 2);
}

#[test]
fn composite_hybrid_snapshot_pins_names_and_checkpoints() {
    let kinds = vec![LayerStateKind::composite([
        LayerStateKind::Full,
        LayerStateKind::Recurrent,
    ])];
    let policy = StatePolicy::new(QWEN35, kinds);
    let fresh = || {
        vec![LayerState::Composite(vec![
            LayerState::Kv(KVCache::new()),
            LayerState::Recurrent(RecurrentState::with_slots(&["conv_state", "state_cache"])),
        ])]
    };
    let filled = |tokens: i32| {
        let mut state = fresh();
        let parts = state[0].as_composite_mut().expect("composite");
        let _ = parts[0]
            .as_kv_mut()
            .expect("kv")
            .update_and_fetch(rows(tokens, 1.0), rows(tokens, 10.0));
        let rec = parts[1].as_recurrent_mut().expect("recurrent");
        rec.put("conv_state", Some(rows(1, tokens as f32)));
        rec.put("state_cache", Some(rows(1, tokens as f32 + 50.0)));
        rec.offset = tokens;
        state
    };

    let boundary_state = filled(3);
    let generic = policy
        .snapshot(&boundary_state, 3)
        .expect("snapshot")
        .expect("non-empty");
    let mut manual = ModelStateSnapshot::new(QWEN35.family, 3);
    let bparts = boundary_state[0].as_composite().expect("composite");
    hybrid_snapshot::snapshot_attention(bparts[0].as_kv().expect("kv"), &mut manual, "layer0")
        .expect("manual attention");
    hybrid_snapshot::snapshot_recurrent(
        bparts[1].as_recurrent().expect("recurrent"),
        &mut manual,
        "layer0",
    );
    assert_eq!(
        generic.tensor_names().collect::<Vec<_>>(),
        manual.tensor_names().collect::<Vec<_>>()
    );
    assert!(!policy.truncatable_to(&generic, 2));

    let donor = policy
        .snapshot(&filled(6), 6)
        .expect("donor")
        .expect("non-empty");
    let checkpoint = policy
        .state_checkpoint(&generic)
        .expect("hybrid composite checkpoint");
    let rebuilt = policy
        .restore_from_checkpoint(fresh(), &checkpoint, &donor)
        .expect("checkpoint restore");
    let rparts = rebuilt[0].as_composite().expect("composite");
    assert_eq!(rparts[0].offset(), 3);
    assert_eq!(rparts[1].offset(), 3);
    assert!(
        rparts[1]
            .as_recurrent()
            .expect("recurrent")
            .get("conv_state")
            .is_some()
    );
}

#[test]
fn composite_duplicate_parts_disambiguate_with_part_subprefix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let kinds = vec![LayerStateKind::composite([
        LayerStateKind::Recurrent,
        LayerStateKind::Recurrent,
    ])];
    let policy = StatePolicy::new(QWEN35, kinds);
    let fresh = || {
        vec![LayerState::Composite(vec![
            LayerState::Recurrent(RecurrentState::with_slots(&["buf_kv"])),
            LayerState::Recurrent(RecurrentState::with_slots(&["buf_kv"])),
        ])]
    };
    let mut state = fresh();
    let parts = state[0].as_composite_mut().expect("composite");
    parts[0]
        .as_recurrent_mut()
        .expect("part0")
        .put("buf_kv", Some(rows(1, 1.0)));
    parts[0].as_recurrent_mut().expect("part0").offset = 4;
    parts[1]
        .as_recurrent_mut()
        .expect("part1")
        .put("buf_kv", Some(rows(1, 9.0)));
    parts[1].as_recurrent_mut().expect("part1").offset = 4;

    let snap = policy
        .snapshot(&state, 4)
        .expect("snapshot")
        .expect("non-empty");
    assert!(snap.tensor("layer0.part0.linear.buf_kv").is_some());
    assert!(snap.tensor("layer0.part1.linear.buf_kv").is_some());

    let restored = policy.restore(fresh(), &snap).expect("restore");
    let rparts = restored[0].as_composite().expect("composite");
    let p0 = rparts[0].as_recurrent().unwrap().get("buf_kv").unwrap();
    let p1 = rparts[1].as_recurrent().unwrap().get("buf_kv").unwrap();
    mlxcel_core::eval(p0);
    mlxcel_core::eval(p1);
    assert_ne!(
        mlxcel_core::array_to_raw_bytes(p0),
        mlxcel_core::array_to_raw_bytes(p1),
        "disambiguated parts must keep distinct tensors"
    );
}
