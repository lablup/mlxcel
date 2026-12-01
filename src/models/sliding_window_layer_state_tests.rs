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

//! Scheduler-owned layer-state verification for all ten sliding-window
//! families migrated in issue #3325 (ADR 0010):
//! `kolibri1`, `muse_glimmer`, `mimo_v2_flash`, `gpt_oss`, `ministral3`,
//! `exaone4`, `mellum`, `laguna`, `step3p5`, and `limite`.
//!
//! Covers:
//! - Scheduler-owned layout and bare `KVCache`-slice sequence-id refusal.
//! - Byte-compatibility of the generic snapshot path with the previous
//!   model-owned encoders for Kolibri-1 (`standard`/`rotating`) and
//!   Muse Glimmer (`full`/`sliding`).
//! - Bit-exact 16-step decode round trips (unwrapped and wrapped rings) on
//!   tiny fixtures for every family.
//!
//! Scheduler-level paged decode, two-turn prompt-cache snapshot hits, and
//! padded-prefill pad-trim tests live in
//! `src/server/batch/scheduler_sliding_window_tests.rs`.

use mlxcel_core::cache::{LayerState, SequenceId, SequenceStateBackend};
use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
use mlxcel_core::{MlxArray, UniquePtr};

use crate::LoadedModel;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::kv_snapshot::{self, KvSnapshotNames};
use crate::models::muse_glimmer::{MuseGlimmerTextModel, MuseGlimmerTextWrapper};
use crate::models::pooled_model::Pooled;

const SEQ_BASE: u64 = 3_325_000;
const DECODE_STEPS: usize = 16;

fn bytes(array: &MlxArray) -> Vec<u8> {
    let evaluated = mlxcel_core::contiguous(array, false);
    mlxcel_core::eval(&evaluated);
    mlxcel_core::array_to_raw_bytes(&evaluated)
}

fn contents(snapshot: &ModelStateSnapshot) -> Vec<(String, Vec<i32>, i32, Vec<u8>)> {
    snapshot
        .tensor_names()
        .map(|name| {
            let tensor = snapshot.tensor(name).expect("named tensor");
            (
                name.to_string(),
                mlxcel_core::array_shape(tensor),
                mlxcel_core::array_dtype(tensor),
                bytes(tensor),
            )
        })
        .collect()
}

pub(crate) fn token_seq(len: usize, vocab: i32, offset: usize) -> Vec<i32> {
    let v = vocab.max(2);
    (0..len)
        .map(|i| (((i + offset) * 5 + 1) as i32) % v)
        .collect()
}

fn forward_pooled<M: LanguageModel>(
    model: &Pooled<M>,
    seq: SequenceId,
    tokens: &[i32],
) -> UniquePtr<MlxArray> {
    let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let logits = model.forward_with_sequence_id(&input, Some(seq), &mut [], None);
    mlxcel_core::eval(&logits);
    logits
}

fn prefill_partition<M: LanguageModel>(
    model: &Pooled<M>,
    seq: SequenceId,
    tokens: &[i32],
    partition: &[usize],
) {
    assert_eq!(partition.iter().sum::<usize>(), tokens.len());
    model.prepare_sequence_state(seq);
    let mut start = 0;
    for &piece in partition {
        let _ = forward_pooled(model, seq, &tokens[start..start + piece]);
        start += piece;
    }
}

fn decode_logits<M: LanguageModel>(
    model: &Pooled<M>,
    seq: SequenceId,
    tokens: &[i32],
) -> Vec<Vec<u8>> {
    tokens
        .iter()
        .map(|&token| bytes(&forward_pooled(model, seq, &[token])))
        .collect()
}

fn assert_bit_exact(got: &[Vec<u8>], want: &[Vec<u8>], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: step count");
    for (step, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g == w, "{what}: decode step {step} logits differ");
    }
}

fn tiny_muse_glimmer() -> MuseGlimmerTextWrapper {
    let cfg = super::muse_glimmer::tests::test_config();
    let weights = super::muse_glimmer::tests::synthetic_weights(&cfg);
    let model = MuseGlimmerTextModel::from_weights(
        &weights,
        &cfg,
        "model.language_model",
        "lm_head",
        vec![200001, 200008],
        vec![200092, 200091, 200018],
    )
    .expect("tiny muse_glimmer");
    MuseGlimmerTextWrapper::new(model)
}

fn tiny_mimo_v2_flash() -> super::MiMoV2FlashModel {
    let args = super::mimo_v2_flash::tests::tiny_args();
    let weights = super::mimo_v2_flash::tests::filled_weights(&args);
    super::MiMoV2FlashModel::from_weights(&weights, &args).expect("tiny mimo_v2_flash")
}

fn tiny_gpt_oss() -> super::GptOssWrapper {
    super::GptOssWrapper::new(
        super::gpt_oss::batching_tests::tiny_model_with_window(false, 4).expect("tiny gpt_oss"),
    )
}

pub(crate) struct FamilySpec {
    pub(crate) name: &'static str,
    pub(crate) family_tag: &'static str,
    pub(crate) vocab: i32,
    pub(crate) supports_batching: bool,
    pub(crate) supports_padded_prefill: bool,
    pub(crate) build: fn() -> LoadedModel,
}

pub(crate) fn all_families() -> Vec<FamilySpec> {
    vec![
        FamilySpec {
            name: "kolibri1",
            family_tag: "kolibri1",
            vocab: 48,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::Kolibri1(super::kolibri1::tests::model()),
        },
        FamilySpec {
            name: "muse_glimmer",
            family_tag: "muse_glimmer",
            vocab: 8,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::MuseGlimmer(tiny_muse_glimmer()),
        },
        FamilySpec {
            name: "mimo_v2_flash",
            family_tag: "mimo_v2_flash",
            vocab: 32,
            supports_batching: false,
            supports_padded_prefill: true,
            build: || LoadedModel::MiMoV2Flash(tiny_mimo_v2_flash()),
        },
        FamilySpec {
            name: "gpt_oss",
            family_tag: "gpt_oss",
            vocab: 32,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::GptOss(tiny_gpt_oss()),
        },
        FamilySpec {
            name: "ministral3",
            family_tag: "ministral3",
            vocab: 16,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::Ministral3(super::mixed_cache_batched_decode_tests::ministral()),
        },
        FamilySpec {
            name: "exaone4",
            family_tag: "exaone4",
            vocab: 16,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::ExaOne4(super::mixed_cache_batched_decode_tests::exaone()),
        },
        FamilySpec {
            name: "mellum",
            family_tag: "mellum",
            vocab: 8,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::Mellum(super::mixed_cache_batched_decode_tests::mellum()),
        },
        FamilySpec {
            name: "laguna",
            family_tag: "laguna",
            vocab: 16,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::Laguna(super::mixed_cache_batched_decode_tests::laguna()),
        },
        FamilySpec {
            name: "step3p5",
            family_tag: "step3p5",
            vocab: 16,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::Step3p5(super::mixed_cache_batched_decode_tests::step()),
        },
        FamilySpec {
            name: "limite",
            family_tag: "limite",
            vocab: 16,
            supports_batching: true,
            supports_padded_prefill: true,
            build: || LoadedModel::Limite(super::limite_tests::tiny_wrapper()),
        },
    ]
}

#[test]
fn all_ten_families_advertise_scheduler_owned_state_and_refuse_bare_seq_ids() {
    let _guard = mlx_test_guard();
    for spec in all_families() {
        let bare = (spec.build)();
        assert_eq!(
            bare.sequence_state_layout().backend,
            SequenceStateBackend::SchedulerOwned,
            "{}: must be SchedulerOwned",
            spec.name
        );
        let kinds = bare
            .layer_state_kinds()
            .unwrap_or_else(|| panic!("{}: must report layer_state_kinds", spec.name));
        assert_eq!(kinds.len(), bare.num_layers(), "{}: kind count", spec.name);
        let state = bare
            .make_layer_state()
            .unwrap_or_else(|| panic!("{}: must build layer state", spec.name));
        assert_eq!(state.len(), bare.num_layers(), "{}: state count", spec.name);
        assert!(
            bare.supports_snapshot_reuse(),
            "{}: must enable snapshot reuse",
            spec.name
        );
        assert_eq!(
            bare.layer_state_snapshot_spec().map(|s| s.family),
            Some(spec.family_tag),
            "{}: snapshot family tag",
            spec.name
        );
        assert_eq!(
            bare.supports_batching(),
            spec.supports_batching,
            "{}: supports_batching",
            spec.name
        );
        assert_eq!(
            bare.supports_padded_prefill(),
            spec.supports_padded_prefill,
            "{}: supports_padded_prefill",
            spec.name
        );

        let seq = SequenceId::from_raw(SEQ_BASE);
        let input = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
        let refused_single = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = bare.forward_with_sequence_id(&input, Some(seq), &mut [], None);
        }));
        assert!(
            refused_single.is_err(),
            "{}: bare forward_with_sequence_id(Some) must panic",
            spec.name
        );
        let batch_input = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
        let seqs = [seq, SequenceId::from_raw(SEQ_BASE + 1)];
        let refused_batch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = bare.forward_batched_with_ids(
                &batch_input,
                Some(&seqs),
                &mut [&mut [], &mut []],
                None,
            );
        }));
        assert!(
            refused_batch.is_err(),
            "{}: bare forward_batched_with_ids(Some) must panic",
            spec.name
        );
    }

    // Flint discards rotating prefill rewind slack after each layer forward,
    // so it explicitly declines padded prefill.
    let flint = super::flint_tests::wrapper();
    assert!(!flint.supports_padded_prefill());
}

#[test]
fn all_ten_families_round_trip_bit_exact_over_16_decode_steps() {
    let _guard = mlx_test_guard();
    for (idx, spec) in all_families().iter().enumerate() {
        let model = Pooled::new((spec.build)());
        for (case, partition) in [(0u64, &[3usize, 2][..]), (1, &[5, 6][..])] {
            let prompt_len: usize = partition.iter().sum();
            let prompt = token_seq(prompt_len, spec.vocab, idx * 3 + case as usize);
            let decode = token_seq(DECODE_STEPS, spec.vocab, idx * 7 + prompt_len);

            let base = SEQ_BASE + (idx as u64) * 100 + case * 10;
            let source = SequenceId::from_raw(base + 1);
            let cold = SequenceId::from_raw(base + 2);
            let restored = SequenceId::from_raw(base + 3);

            prefill_partition(&model, source, &prompt, partition);
            let snapshot = model
                .snapshot_sequence_state(source, prompt.len())
                .unwrap_or_else(|| panic!("{}: must donate snapshot", spec.name));
            assert_eq!(snapshot.family(), spec.family_tag);
            assert_eq!(snapshot.token_len(), prompt.len());

            prefill_partition(&model, cold, &prompt, partition);
            let want = decode_logits(&model, cold, &decode);

            model
                .restore_sequence_state(restored, &snapshot)
                .unwrap_or_else(|err| panic!("{}: restore failed: {err}", spec.name));
            let got = decode_logits(&model, restored, &decode);
            assert_bit_exact(
                &got,
                &want,
                &format!("{} partition {partition:?}", spec.name),
            );

            model.release_sequence_state_by_id(source);
            model.release_sequence_state_by_id(cold);
            model.release_sequence_state_by_id(restored);
        }
    }
}

#[test]
fn kolibri1_generic_snapshot_matches_model_owned_encoder_byte_for_byte() {
    let _guard = mlx_test_guard();
    let model = Pooled::new(super::kolibri1::tests::model());
    let seq = SequenceId::from_raw(SEQ_BASE + 5_001);
    let prompt = token_seq(10, 48, 0);
    prefill_partition(&model, seq, &prompt, &[4, 6]);
    for tok in token_seq(3, 48, 10) {
        let _ = forward_pooled(&model, seq, &[tok]);
    }
    let got = model
        .snapshot_sequence_state(seq, 13)
        .expect("kolibri1 generic snapshot");

    let want = model.with_layer_state(seq, |state| {
        let names = KvSnapshotNames::new("Kolibri-1", "standard", "rotating");
        let mut snap = ModelStateSnapshot::new("kolibri1", 13);
        for (idx, layer) in state.iter().enumerate() {
            let prefix = format!("layer{idx}");
            match layer {
                LayerState::Kv(c) => {
                    kv_snapshot::snapshot_standard(c, &mut snap, &prefix, names).unwrap();
                }
                LayerState::Rotating(c) => {
                    kv_snapshot::snapshot_rotating(c, &mut snap, &prefix, names).unwrap();
                }
                other => panic!("unexpected kolibri1 layer: {}", other.storage_name()),
            }
        }
        snap
    });

    assert_eq!(got.family(), want.family());
    assert_eq!(got.token_len(), want.token_len());
    let (got, want) = (contents(&got), contents(&want));
    let names_of = |v: &[(String, Vec<i32>, i32, Vec<u8>)]| -> Vec<String> {
        v.iter().map(|t| t.0.clone()).collect()
    };
    assert_eq!(names_of(&got), names_of(&want));
    assert!(
        names_of(&got)
            .iter()
            .any(|n| n.contains(".standard.") || n.contains(".rotating.")),
        "kolibri1 must keep standard/rotating names: {:?}",
        names_of(&got)
    );
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.1, w.1, "kolibri1 shape of {}", g.0);
        assert_eq!(g.2, w.2, "kolibri1 dtype of {}", g.0);
        assert!(g.3 == w.3, "kolibri1 bytes of {}", g.0);
    }
}

#[test]
fn muse_glimmer_generic_snapshot_matches_model_owned_encoder_byte_for_byte() {
    let _guard = mlx_test_guard();
    let model = Pooled::new(tiny_muse_glimmer());
    let seq = SequenceId::from_raw(SEQ_BASE + 5_002);
    let prompt = token_seq(7, 8, 1);
    prefill_partition(&model, seq, &prompt, &[3, 4]);
    for tok in token_seq(2, 8, 8) {
        let _ = forward_pooled(&model, seq, &[tok]);
    }
    let got = model
        .snapshot_sequence_state(seq, 9)
        .expect("muse_glimmer generic snapshot");

    let cfg = super::muse_glimmer::tests::test_config();
    let weights = super::muse_glimmer::tests::synthetic_weights(&cfg);
    let legacy_model = MuseGlimmerTextModel::from_weights(
        &weights,
        &cfg,
        "model.language_model",
        "lm_head",
        vec![200001, 200008],
        vec![200092, 200091, 200018],
    )
    .expect("legacy muse_glimmer");
    let mut muse_caches = legacy_model.make_muse_caches();
    let mut run_legacy = |tokens: &[i32]| {
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let logits = legacy_model.forward_with_muse_caches(&input, None, &mut muse_caches, None);
        mlxcel_core::eval(&logits);
    };
    run_legacy(&prompt[..3]);
    run_legacy(&prompt[3..]);
    for tok in token_seq(2, 8, 8) {
        run_legacy(&[tok]);
    }
    let mut want = ModelStateSnapshot::new("muse_glimmer", 9);
    for (idx, cache) in muse_caches.iter().enumerate() {
        cache
            .snapshot_into(&mut want, &format!("layer{idx}"))
            .unwrap();
    }

    assert_eq!(got.family(), want.family());
    assert_eq!(got.token_len(), want.token_len());
    let (got, want) = (contents(&got), contents(&want));
    let names_of = |v: &[(String, Vec<i32>, i32, Vec<u8>)]| -> Vec<String> {
        v.iter().map(|t| t.0.clone()).collect()
    };
    assert_eq!(names_of(&got), names_of(&want));
    assert!(
        names_of(&got).iter().any(|n| n.contains(".full.")),
        "muse_glimmer must keep .full. segment names: {:?}",
        names_of(&got)
    );
    assert!(
        names_of(&got).iter().any(|n| n.contains(".sliding.")),
        "muse_glimmer must keep .sliding. segment names: {:?}",
        names_of(&got)
    );
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.1, w.1, "muse_glimmer shape of {}", g.0);
        assert_eq!(g.2, w.2, "muse_glimmer dtype of {}", g.0);
        assert!(g.3 == w.3, "muse_glimmer bytes of {}", g.0);
    }
}
