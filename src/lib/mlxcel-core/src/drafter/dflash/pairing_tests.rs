// Copyright 2026 Lablup Inc.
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

//! A plain DFlash drafter against targets it does and does not fit (issue
//! #4061). A pairing that should have been refused would end the test process
//! in its first draft, so the refusals are asserted before anything is drafted.

use super::super::config::DFlashConfig;
use super::super::drafter::DFlashDrafter;
use super::super::model::DFlashDraftModel;
use crate::cache::KVCache;
use crate::drafter::{Drafter, DrafterError};
use crate::generate::{LanguageModel, SamplingConfig};
use crate::layers::{Embedding, Linear, UnifiedEmbedding, UnifiedLinear};
use crate::weights::{WeightMap, quantize_matrices_in_place};
use crate::{MlxArray, UniquePtr, dtype, ffi};

const WIDTH: i32 = 64;
const VOCAB: i32 = 20;
const LAYERS: usize = 4;

/// A matrix whose row `r` is `r + 1`, so that the last row scores highest on
/// the positive hidden states of these drafters.
fn rising(rows: i32, width: i32) -> UniquePtr<MlxArray> {
    let values: Vec<f32> = (0..rows * width)
        .map(|i| (i / width + 1) as f32 * 0.1)
        .collect();
    ffi::from_slice_f32(&values, &[rows, width])
}

struct Target {
    width: i32,
    layers: usize,
    /// Rows and width of the table it lends.
    table: Option<(i32, i32)>,
    /// The same for an untied head.
    head: Option<(i32, i32)>,
}

impl Default for Target {
    fn default() -> Self {
        Self {
            width: WIDTH,
            layers: LAYERS,
            table: Some((VOCAB, WIDTH)),
            head: None,
        }
    }
}

impl LanguageModel for Target {
    fn forward(
        &self,
        _: &MlxArray,
        _: &mut [KVCache],
        _: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        unreachable!("a pairing check runs no target")
    }
    fn make_caches(&self) -> Vec<KVCache> {
        vec![]
    }
    fn num_layers(&self) -> usize {
        self.layers
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        vec![]
    }
    fn embed_tokens(&self, ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        let shape = [&ffi::array_shape(ids)[..], &[self.width]].concat();
        Some(ffi::zeros(&shape, dtype::FLOAT32))
    }
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        let (rows, width) = self.table?;
        Some(UnifiedEmbedding::Regular(Embedding::new(rising(
            rows, width,
        ))))
    }
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        let (rows, width) = self.head?;
        Some(UnifiedLinear::Regular(Linear::new(
            rising(rows, width),
            None,
        )))
    }
}

/// What a drafter's file holds besides its backbone.
#[derive(Clone, Copy)]
struct Form {
    /// Rows of its own table and head.
    table: Option<i32>,
    head: Option<i32>,
    tied: bool,
    mask: i32,
    taps: [usize; 2],
    /// Pack every matrix to this many bits.
    bits: Option<i32>,
}

/// The published Qwen 3.5 form: it borrows the target's table, and is tied.
const PUBLISHED: Form = Form {
    table: None,
    head: None,
    tied: true,
    mask: VOCAB - 1,
    taps: [0, LAYERS - 1],
    bits: None,
};

fn drafter(form: Form) -> DFlashDrafter {
    let mut weights = WeightMap::new();
    let mut put = |name: &str, tensor| weights.insert(format!("{name}.weight"), tensor);
    let filled = |shape: &[i32]| ffi::full_f32(shape, 0.01, dtype::FLOAT32);
    put("fc", filled(&[WIDTH, 2 * WIDTH]));
    for name in [
        "hidden_norm",
        "norm",
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
    ] {
        put(name, filled(&[WIDTH]));
    }
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        put(
            &format!("layers.0.self_attn.{name}"),
            filled(&[WIDTH, WIDTH]),
        );
    }
    for name in ["q_norm", "k_norm"] {
        put(&format!("layers.0.self_attn.{name}"), filled(&[WIDTH / 2]));
    }
    for name in ["gate_proj", "up_proj", "down_proj"] {
        put(&format!("layers.0.mlp.{name}"), filled(&[WIDTH, WIDTH]));
    }
    if let Some(rows) = form.table {
        put("embed_tokens", rising(rows, WIDTH));
    }
    if let Some(rows) = form.head {
        put("lm_head", rising(rows, WIDTH));
    }
    if let Some(bits) = form.bits {
        quantize_matrices_in_place(&mut weights, 64, bits).expect("pack");
    }
    let config = DFlashConfig {
        hidden_size: WIDTH as usize,
        intermediate_size: WIDTH as usize,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: WIDTH as usize / 2,
        vocab_size: VOCAB as usize,
        tie_word_embeddings: form.tied,
        mask_token_id: form.mask,
        // Not the target's, which is no reason to refuse it: a config that
        // omits the field reads as 32.
        num_target_layers: Some(32),
        target_layer_ids: form.taps.to_vec(),
        ..DFlashConfig::default()
    };
    DFlashDrafter::new(DFlashDraftModel::from_weights(&weights, config).expect("drafter"))
}

/// The reason both gates give, which has to be one.
fn refusal(what: &str, form: Form, target: &Target) -> String {
    let mut drafter = drafter(form);
    let reason = |result: Result<(), DrafterError>| match result {
        Err(DrafterError::BindFailed { reason }) => reason,
        Err(other) => panic!("{what}: another error: {other}"),
        Ok(()) => panic!("{what}: the pairing is accepted"),
    };
    let compat = reason(drafter.validate_target_compat(target));
    assert_eq!(reason(drafter.bind(target)), compat, "{what}");
    assert!(!drafter.is_bound(), "{what}");
    compat
}

/// Draft with all three methods, twice, with a reset between as the server does.
fn draft(drafter: &mut DFlashDrafter, target: &Target, sampler: &SamplingConfig) -> Vec<i32> {
    let mut ids = Vec::new();
    for _ in 0..2 {
        let hidden = |batch| ffi::full_f32(&[batch, 3, 2 * WIDTH], 0.01, dtype::FLOAT32);
        drafter.reset(target).expect("bind");
        let (one, two) = (hidden(1), hidden(2));
        ids.extend(drafter.draft_block(1, Some(&one), 4, sampler).expect("one"));
        drafter.reset(target).expect("bind");
        let array = drafter
            .draft_block_array(1, Some(&one), 4, sampler)
            .expect("array");
        ffi::eval(&array);
        ids.extend(super::super::materialize_argmax_i32_vec(&array, 3));
        drafter.reset(target).expect("bind");
        let rows = drafter
            .draft_block_batched(&[1, 2], Some(&two), 4, sampler)
            .expect("batch");
        ids.extend(rows.into_iter().flatten());
    }
    assert_eq!(ids.len(), 2 * (3 + 3 + 6));
    ids
}

#[test]
fn matching_pairings_bind_and_draft() {
    let untied = Form {
        tied: false,
        ..PUBLISHED
    };
    let own = |rows| Form {
        table: Some(rows),
        ..PUBLISHED
    };
    let forms = [
        ("borrowed table, tied", PUBLISHED),
        ("borrowed table, omitted head", untied),
        (
            "borrowed table, own head",
            Form {
                head: Some(VOCAB),
                ..untied
            },
        ),
        (
            "narrower own head",
            Form {
                head: Some(VOCAB - 3),
                ..untied
            },
        ),
        ("own table of the target's rows", own(VOCAB)),
        ("own table with more rows", own(VOCAB + 5)),
        (
            "own table, omitted head",
            Form {
                tied: false,
                ..own(VOCAB)
            },
        ),
        (
            "own table and head",
            Form {
                head: Some(VOCAB),
                tied: false,
                ..own(VOCAB)
            },
        ),
        (
            "mask counted from the end",
            Form {
                mask: -VOCAB,
                ..PUBLISHED
            },
        ),
    ];
    let targets = [
        ("tied", Target::default()),
        (
            "untied",
            Target {
                head: Some((VOCAB, WIDTH)),
                ..Target::default()
            },
        ),
        // Its logits count, not the rows of its table.
        (
            "padded table",
            Target {
                table: Some((VOCAB + 7, WIDTH)),
                head: Some((VOCAB, WIDTH)),
                ..Target::default()
            },
        ),
    ];
    for (what, form) in forms {
        for bits in [None, Some(4), Some(8)] {
            for (kind, target) in &targets {
                let mut drafter = drafter(Form { bits, ..form });
                drafter
                    .validate_target_compat(target)
                    .unwrap_or_else(|error| panic!("{what}, {bits:?}, {kind}: {error}"));
                let ids = draft(&mut drafter, target, &SamplingConfig::greedy());
                assert!(ids.iter().all(|id| (0..VOCAB).contains(id)), "{ids:?}");
            }
        }
    }
}

#[test]
fn a_target_of_another_width_is_refused_with_both_sizes() {
    for width in [WIDTH / 2, WIDTH * 2] {
        let target = Target {
            width,
            table: Some((VOCAB, width)),
            ..Target::default()
        };
        for table in [None, Some(VOCAB)] {
            let reason = refusal("width", Form { table, ..PUBLISHED }, &target);
            assert!(reason.contains(&format!("{WIDTH}")), "{reason}");
            assert!(reason.contains(&format!("{width}")), "{reason}");
        }
    }
}

#[test]
fn a_tap_past_the_target_is_refused_by_name() {
    for tap in [LAYERS, usize::MAX] {
        let form = Form {
            taps: [0, tap],
            ..PUBLISHED
        };
        let reason = refusal("tap", form, &Target::default());
        assert!(reason.contains(&format!("layer index {tap} ")), "{reason}");
        assert!(reason.contains("4 layers"), "{reason}");
    }
}

/// The target may embed at one width and lend a part of another.
#[test]
fn a_borrowed_part_of_another_width_is_refused_and_an_unused_one_is_not() {
    let odd_table = Target {
        table: Some((VOCAB, WIDTH * 2)),
        ..Target::default()
    };
    let odd_head = Target {
        head: Some((VOCAB, WIDTH * 2)),
        ..Target::default()
    };
    let untied = Form {
        tied: false,
        ..PUBLISHED
    };
    let reason = refusal("table", PUBLISHED, &odd_table);
    assert!(reason.contains("embedding table"), "{reason}");
    assert!(reason.contains("128") && reason.contains("64"), "{reason}");
    let reason = refusal("head", untied, &odd_head);
    assert!(reason.contains("LM head"), "{reason}");
    assert!(reason.contains("128") && reason.contains("64"), "{reason}");

    let own_table = Form {
        table: Some(VOCAB),
        ..PUBLISHED
    };
    for (form, target) in [(own_table, odd_table), (PUBLISHED, odd_head)] {
        draft(&mut drafter(form), &target, &SamplingConfig::greedy());
    }
}

#[test]
fn an_own_table_shorter_than_the_targets_vocabulary_is_refused() {
    let short = Form {
        table: Some(VOCAB - 1),
        mask: 0,
        ..PUBLISHED
    };
    let reason = refusal("short table", short, &Target::default());
    assert!(reason.contains("19 rows"), "{reason}");
    assert!(reason.contains("vocabulary is 20"), "{reason}");

    // The target's head decides, when it has one.
    let narrow = Target {
        head: Some((VOCAB - 1, WIDTH)),
        ..Target::default()
    };
    let wide = Target {
        head: Some((VOCAB + 1, WIDTH)),
        ..Target::default()
    };
    drafter(short).bind(&narrow).expect("enough rows");
    let equal = Form {
        table: Some(VOCAB),
        ..PUBLISHED
    };
    let reason = refusal("wider head", equal, &wide);
    assert!(reason.contains("vocabulary is 21"), "{reason}");

    // Nothing to hold the rows to: the target lends neither part.
    let silent = Target {
        table: None,
        ..Target::default()
    };
    drafter(short).bind(&silent).expect("not measurable");
}

#[test]
fn a_mask_token_outside_a_borrowed_table_is_refused() {
    for mask in [VOCAB, i32::MAX, -VOCAB - 1, i32::MIN] {
        let reason = refusal("mask", Form { mask, ..PUBLISHED }, &Target::default());
        assert!(reason.contains("20 rows"), "{reason}");
        assert!(
            reason.contains(&format!("mask_token_id {mask}")),
            "{reason}"
        );
    }
}

/// The last row scores highest here, and it is padding the target lacks.
#[test]
fn padding_rows_of_a_drafter_are_never_proposed() {
    let head = Form {
        head: Some(VOCAB + 5),
        tied: false,
        ..PUBLISHED
    };
    let tied = Form {
        table: Some(VOCAB + 5),
        ..PUBLISHED
    };
    let sampled = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        ..SamplingConfig::greedy()
    };
    for form in [head, tied] {
        // With no bound the proposals are the padding row.
        let mut wide = drafter(form);
        let target = Target {
            table: Some((VOCAB + 5, WIDTH)),
            ..Target::default()
        };
        let ids = draft(&mut wide, &target, &SamplingConfig::greedy());
        assert!(ids.iter().all(|&id| id == VOCAB + 4), "{ids:?}");

        let target = Target::default();
        let ids = draft(&mut drafter(form), &target, &SamplingConfig::greedy());
        assert!(ids.iter().all(|&id| id == VOCAB - 1), "{ids:?}");
        let ids = draft(&mut drafter(form), &target, &sampled);
        assert!(ids.iter().all(|id| (0..VOCAB).contains(id)), "{ids:?}");
    }
}
