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

//! Shared assertions for the prefill cohort (#4477): a batched prefill that
//! samples one position per row projects only those positions, and gives each
//! row what the same prompt gives alone.
//!
//! The cohort runs through `mlxcel_core::engine::Engine`, as the server's
//! does, so the family's own path (pool caches, model-owned or scheduler-owned
//! state) is the one under test.

use mlxcel_core::cache::SequenceId;
use mlxcel_core::engine::{Engine, PrefillStep, SequenceSpec};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::utils::{array_to_vec_f32, create_padded_prefill_mask};
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::prefill_test_support::take_projected_rows;

/// The bound on the differences that a different matmul width makes in the
/// f32 fixtures (up to 3e-5, over Inkling 2's 10 visits).
const TOL: f32 = 2e-4;

/// How far logits that a wrong selection would return must be from the right
/// ones.
const APART: f32 = 10.0 * TOL;

/// Three rows of different lengths, the longest one not first. The ids fit
/// the smallest tiny vocabulary (8).
pub(crate) const MIXED: [&[i32]; 3] = [&[3, 1, 4, 1, 5], &[2, 7, 1, 5, 2, 6, 4], &[6, 3, 3]];

/// Three rows of one length, for a family that does not pad its cohorts.
pub(crate) const EQUAL: [&[i32]; 3] = [
    &[3, 1, 4, 1, 5, 6],
    &[2, 7, 1, 5, 2, 4],
    &[6, 3, 3, 7, 1, 2],
];

/// How a cohort runs.
pub(crate) struct Cohort<'a> {
    pub prompts: [&'a [i32]; 3],
    /// Pad positions after the longest prompt.
    pub extra_pad: usize,
    /// Pass the stacked per-row padded masks instead of none.
    pub masked: bool,
    /// Positions per row that each LM head product must take.
    pub projections: &'a [i32],
}

impl Cohort<'_> {
    /// Rows of different lengths in one padded, maskless forward, every row
    /// with pads.
    pub(crate) const PADDED: Cohort<'static> = Cohort {
        prompts: MIXED,
        extra_pad: 2,
        masked: false,
        projections: &[1],
    };
    /// Rows of one length in one forward without pads.
    pub(crate) const UNPADDED: Cohort<'static> = Cohort {
        prompts: EQUAL,
        extra_pad: 0,
        masked: false,
        projections: &[1],
    };

    fn padded_len(&self) -> usize {
        self.prompts.iter().map(|p| p.len()).max().unwrap() + self.extra_pad
    }

    fn input(&self) -> UniquePtr<MlxArray> {
        let len = self.padded_len();
        let mut flat = Vec::new();
        for prompt in self.prompts {
            flat.extend_from_slice(prompt);
            flat.extend(std::iter::repeat_n(0, len - prompt.len()));
        }
        mlxcel_core::from_slice_i32(&flat, &[3, len as i32])
    }

    fn mask(&self) -> Option<UniquePtr<MlxArray>> {
        let len = self.padded_len() as i32;
        self.masked.then(|| {
            let masks: Vec<_> = self
                .prompts
                .iter()
                .map(|p| create_padded_prefill_mask(p.len() as i32, len, 0))
                .collect();
            mlxcel_core::stack_owned(&masks, 0)
        })
    }
}

/// The logits in `x`. All must be finite: [`max_diff`] skips a NaN.
fn values(x: &MlxArray) -> Vec<f32> {
    let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&x);
    let values = array_to_vec_f32(&x);
    assert!(values.iter().all(|v| v.is_finite()), "non-finite logits");
    values
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn open<M: LanguageModel>(engine: &mut Engine<M>) -> [SequenceId; 3] {
    std::array::from_fn(|_| engine.open(SequenceSpec::default()).expect("open"))
}

/// The logits of the last of `tokens`, forwarded alone on `id`.
fn alone<M: LanguageModel>(engine: &mut Engine<M>, id: SequenceId, tokens: &[i32]) -> Vec<f32> {
    let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let outcome = engine
        .prefill(&PrefillStep {
            seq_id: id,
            input: &input,
            embeddings: None,
            mask: None,
            last_pos: tokens.len() - 1,
            trim_excess: 0,
            eval: true,
        })
        .expect("single-row forward");
    values(&outcome.logits)
}

/// Prefill `case` as one cohort sampled at `positions`, and check the shape of
/// the logits, the positions that reached the LM head, and every row against
/// the same position of a cohort that returns all of them.
fn sampled_cohort<M: LanguageModel>(
    make: &impl Fn() -> M,
    case: &Cohort<'_>,
    positions: [usize; 3],
) -> (Engine<M>, [SequenceId; 3], [Vec<f32>; 3], Vec<f32>) {
    let (input, mask) = (case.input(), case.mask());
    let len = case.padded_len();

    let mut every = Engine::with_capacity(make(), 3);
    let ids = open(&mut every);
    let full = every
        .prefill_cohort(&ids, &input, mask.as_deref(), None)
        .expect("cohort returning every position");
    assert_eq!(mlxcel_core::array_shape(&full)[..2], [3, len as i32]);
    let vocab = mlxcel_core::array_shape(&full)[2] as usize;
    let full = values(&full);

    let mut engine = Engine::with_capacity(make(), 3);
    let ids = open(&mut engine);
    take_projected_rows();
    let logits = engine
        .prefill_cohort(&ids, &input, mask.as_deref(), Some(&positions))
        .expect("cohort sampled at one position per row");
    assert_eq!(
        take_projected_rows(),
        case.projections,
        "positions per row that reached the LM head"
    );
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        [3, 1, vocab as i32],
        "one position per row"
    );
    let logits = values(&logits);
    let rows: [Vec<f32>; 3] =
        std::array::from_fn(|row| logits[row * vocab..(row + 1) * vocab].to_vec());
    for (row, (got, pos)) in rows.iter().zip(positions).enumerate() {
        let start = (row * len + pos) * vocab;
        let diff = max_diff(got, &full[start..start + vocab]);
        assert!(diff < TOL, "row {row} at position {pos}: {diff}");
    }
    (engine, ids, rows, full)
}

/// A cohort sampled at each row's last real token gives the logits, and after
/// the pad trim the decode steps, of each prompt run alone. The expected
/// logits also differ from the other rows' and from the last padded
/// position's, so a selection of the wrong row or position fails.
pub(crate) fn assert_cohort_matches_single_rows<M: LanguageModel>(
    make: impl Fn() -> M,
    case: &Cohort<'_>,
) {
    let len = case.padded_len();
    let last = case.prompts.map(|prompt| prompt.len() - 1);
    let (mut cohort, ids, rows, full) = sampled_cohort(&make, case, last);
    let vocab = rows[0].len();

    let mut single = Engine::with_capacity(make(), 3);
    let single_ids = open(&mut single);
    let expected: Vec<Vec<f32>> = (0..3)
        .map(|row| alone(&mut single, single_ids[row], case.prompts[row]))
        .collect();
    for row in 0..3 {
        let diff = max_diff(&rows[row], &expected[row]);
        assert!(diff < TOL, "row {row} against its prompt alone: {diff}");
        for other in (0..3).filter(|&other| other != row) {
            let apart = max_diff(&expected[row], &expected[other]);
            assert!(apart > APART, "rows {row} and {other}: {apart}");
        }
        if last[row] + 1 != len {
            let pad = ((row + 1) * len - 1) * vocab;
            let apart = max_diff(&expected[row], &full[pad..pad + vocab]);
            assert!(apart > APART, "row {row} and its last pad: {apart}");
        }
        let excess = len - case.prompts[row].len();
        cohort
            .trim_padding(ids[row], excess as i32)
            .expect("pad trim");
    }

    for step in 0..4 {
        let next: [i32; 3] = std::array::from_fn(|row| (step * 3 + row as i32 * 2 + 1) % 8);
        let input = mlxcel_core::from_slice_i32(&next, &[3, 1]);
        let logits = cohort
            .prefill_cohort(&ids, &input, None, None)
            .expect("batched decode step");
        let logits = values(&logits);
        for row in 0..3 {
            let expected = alone(&mut single, single_ids[row], &next[row..=row]);
            let diff = max_diff(&logits[row * vocab..(row + 1) * vocab], &expected);
            assert!(diff < TOL, "decode step {step} row {row}: {diff}");
        }
    }
}

/// Rows of one length sampled at three different positions: each row keeps its
/// own, also in a family whose own cohorts always end together and in one that
/// runs the cohort row by row.
pub(crate) fn assert_cohort_samples_each_position<M: LanguageModel>(
    make: impl Fn() -> M,
    case: &Cohort<'_>,
) {
    let positions = [case.padded_len() - 1, 1, 3];
    let (_, _, rows, full) = sampled_cohort(&make, case, positions);
    let vocab = rows[0].len();
    for row in 1..3 {
        for other in (0..case.padded_len()).filter(|&other| other != positions[row]) {
            let start = (row * case.padded_len() + other) * vocab;
            let apart = max_diff(&rows[row], &full[start..start + vocab]);
            assert!(apart > APART, "row {row} position {other}: {apart}");
        }
    }
}

/// One `#[test]` running both assertions over a family's fixture
/// (`fn() -> impl LanguageModel`) on its padded cohort.
macro_rules! cohort_last_row_case {
    ($name:ident, $fixture:expr) => {
        #[test]
        fn $name() {
            use crate::models::cohort_last_row_harness as harness;
            let _guard = crate::models::embedding_test_support::mlx_test_guard();
            harness::assert_cohort_matches_single_rows($fixture, &harness::Cohort::PADDED);
            harness::assert_cohort_matches_single_rows($fixture, &harness::Cohort::UNPADDED);
            harness::assert_cohort_samples_each_position($fixture, &harness::Cohort::UNPADDED);
        }
    };
}
pub(crate) use cohort_last_row_case;
