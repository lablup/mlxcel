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

//! Greedy parity of the Granite 4 hybrid MoE mode against mlx-lm.
//!
//! `granitemoehybrid` has two feed-forward modes. The dense one is validated
//! on `granite-4.0-h-350m`. This file pins the MoE one (`block_sparse_moe`
//! with a softmax over the top-k router logits plus the always-on
//! `shared_mlp`) on `mlx-community/granite-4.0-h-tiny-4bit` (revision
//! `02c8783d`: 40 layers, 4 of them attention, 64 experts, top-6).
//!
//! The reference ids are mlx-lm 0.32.2 (mlx 0.32.5) greedy decode on the same
//! checkpoint, from the same prompt ids: a prefill of the whole prompt, then an
//! argmax loop of single-token steps with no EOS stop. Feeding raw ids keeps
//! tokenizer differences out of the comparison. To regenerate a `*_REF_OUT`
//! table (with mlx-lm installed; `ids` is the matching `*_PROMPT` list):
//!
//! ```text
//! import mlx.core as mx
//! from mlx_lm import load
//! from mlx_lm.models.cache import make_prompt_cache
//! model, _ = load("mlx-community/granite-4.0-h-tiny-4bit", revision="02c8783d")
//! cache = make_prompt_cache(model)
//! logits = model(mx.array([ids]), cache=cache)
//! out = []
//! for _ in range(64):
//!     tok = mx.argmax(logits[0, -1]).item()
//!     out.append(tok)
//!     logits = model(mx.array([[tok]]), cache=cache)
//! print(out)
//! ```
//!
//! The gates teacher-force the reference continuation instead of comparing a
//! free-running greedy decode. This 4-bit checkpoint has near-ties a free run
//! cannot survive: at step 43 of the short prompt mlx-lm's own bf16 logits for
//! " more" and " scattered" are both 29.875, and at step 5 of the long prompt
//! the top two are 0.5 apart. Which side of such a tie a backend lands on is
//! rounding, not model behaviour, and one flip changes every later step.
//! Feeding the reference token keeps both runs on the same context, so every
//! step is compared, and a real defect (a wrong router, gate or shared-MLP
//! sum) still shows up as the reference token falling well below mlxcel's
//! maximum logit.
//!
//! Both gates skip when the checkpoint is absent and fail under
//! `MLXCEL_REQUIRE_MODELS=1`. `MLXCEL_TEST_GRANITE4_MOE_DIR` names the
//! checkpoint directory explicitly; an override that does not exist always
//! fails.

mod common;

use mlxcel::models::GraniteMoeHybridModel;
use mlxcel_core::generate::LanguageModel;
use std::path::PathBuf;

const CHECKPOINT: &str = "granite-4.0-h-tiny-4bit";

/// Largest allowed gap between mlxcel's maximum logit and the logit it gives
/// the mlx-lm token at one step. Measured on GB10 the deficit is 0 at all 128
/// steps with `MLX_ENABLE_TF32=0`; with TF32 on (the default) or with
/// `MLXCEL_FUSED_MOE=0` the only nonzero deficit is 0.125 to 0.25 at step 5 of
/// the long prompt (the near-tie above). 1.0 is a few bf16 logit ulps at this
/// magnitude (about 30) and far below the gap a wrong expert or gate opens
/// (dropping the `shared_mlp` term opens 14 to 16.5).
const MAX_REFERENCE_DEFICIT: f32 = 1.0;

/// 26 ids: the chat template around one user turn, "Explain in three sentences
/// why the sky is blue during the day and red at sunset."
const SHORT_PROMPT: &[i32] = &[
    100264, 882, 100265, 849, 21435, 304, 2380, 23719, 3249, 279, 13180, 374, 6437, 2391, 279,
    1938, 323, 2579, 520, 44084, 13, 100257, 198, 100264, 78191, 100265,
];
/// mlx-lm greedy continuation of [`SHORT_PROMPT`], 64 ids.
const SHORT_REF_OUT: &[i32] = &[
    791, 13180, 8111, 6437, 2391, 279, 1938, 1606, 315, 264, 25885, 2663, 13558, 64069, 72916, 13,
    8219, 4238, 11, 902, 5727, 682, 8146, 315, 279, 9621, 20326, 11, 84261, 449, 279, 9420, 596,
    16975, 13, 8868, 3177, 11, 3515, 24210, 93959, 11, 374, 38067, 810, 30820, 555, 279, 3805,
    35715, 1109, 1023, 8146, 11, 14718, 279, 13180, 311, 5101, 6437, 13, 2468, 44084, 11,
];
/// 494 ids: the chat template around one user turn asking for a five-bullet
/// summary of the first 2,200 bytes of `docs/architecture.md` (the Mamba2
/// layers carry their SSM state across the whole prompt before decode starts).
const LONG_PROMPT: &[i32] = &[
    100264, 882, 100265, 9370, 5730, 553, 279, 2768, 2955, 8554, 304, 4330, 17889, 3585, 382, 2,
    38943, 24131, 271, 63, 68003, 3757, 63, 374, 264, 34889, 45478, 15964, 430, 6880, 20187, 55,
    1555, 264, 356, 1044, 14497, 13, 578, 198, 898, 4441, 3585, 527, 37304, 15792, 25, 40377,
    23115, 8741, 520, 279, 6964, 11, 323, 198, 2590, 8441, 11, 1715, 18459, 11, 38952, 11, 323,
    20187, 55, 7677, 3974, 304, 198, 63257, 13761, 382, 567, 7054, 11852, 6932, 271, 74694, 1342,
    198, 3632, 6018, 11882, 250, 17424, 1925, 26721, 2611, 674, 1595, 68003, 3757, 63, 40377,
    11036, 323, 1207, 5749, 30158, 198, 11882, 250, 17424, 9736, 60648, 87, 12284, 26721, 310, 674,
    44488, 1595, 68003, 3757, 27396, 63, 8026, 198, 11882, 250, 17424, 11545, 14, 504, 674, 40377,
    1207, 5749, 25050, 198, 11882, 250, 17424, 11572, 14, 4391, 674, 15964, 69465, 323, 25936,
    31287, 198, 11882, 250, 17424, 1646, 23012, 26721, 310, 674, 1646, 60806, 323, 8441, 67520,
    48617, 198, 11882, 250, 17424, 19713, 14, 3909, 674, 23426, 30799, 27494, 25, 902, 4817, 52535,
    4741, 746, 11882, 250, 17424, 8441, 14, 3909, 674, 1646, 8441, 60275, 323, 3070, 32347, 4108,
    198, 11882, 250, 17424, 6799, 5156, 26721, 1078, 674, 63739, 1747, 7773, 323, 11688, 1747,
    6988, 198, 11882, 250, 17424, 6799, 5156, 93192, 26721, 674, 80149, 58697, 23099, 30158, 198,
    11882, 250, 17424, 4211, 14, 2611, 674, 1495, 1646, 39437, 323, 18468, 198, 11882, 250, 17424,
    80149, 58697, 14, 1733, 674, 6222, 80149, 58697, 10137, 40398, 31287, 198, 11882, 250, 17424,
    11376, 14, 2611, 674, 11376, 3289, 53598, 11, 37686, 11, 58170, 198, 11882, 250, 17424, 7855,
    14, 5291, 674, 7855, 24592, 1862, 198, 11882, 250, 17424, 3622, 14, 2611, 674, 10339, 3622, 11,
    1715, 14807, 11, 29909, 198, 11882, 250, 17424, 4332, 14, 338, 674, 30170, 14, 4505, 15302, 40,
    2242, 11, 69169, 11, 32347, 4108, 198, 11882, 250, 17424, 47058, 14, 4391, 674, 47058, 8441,
    31287, 198, 11882, 250, 17424, 326, 6347, 14, 667, 674, 6621, 5726, 13253, 8441, 198, 11882,
    250, 17424, 3127, 60648, 87, 3757, 24357, 14, 1835, 674, 20187, 55, 356, 1044, 435, 19991,
    18187, 323, 3428, 11852, 9659, 72294, 198, 11882, 242, 17424, 3127, 60648, 87, 3757, 4550, 14,
    1835, 674, 76511, 3757, 4550, 25, 20187, 55, 1977, 11, 824, 91087, 97972, 11, 75754, 64615,
    198, 14196, 19884, 567, 1595, 68003, 3757, 24357, 19884, 63, 3632, 8357, 60648, 87, 3757,
    24357, 14, 63, 25241, 279, 2167, 20187, 55, 14497, 323, 3428, 11852, 15964, 9863, 1473, 12,
    1595, 3632, 8357, 60648, 87, 3757, 24357, 13743, 8357, 26721, 63, 2001, 1595, 90173, 487,
    14024, 63, 17931, 323, 18187, 13086, 627, 12, 1595, 3632, 8357, 60648, 87, 3757, 24357, 13743,
    63194, 26721, 63, 323, 1595, 3632, 8357, 60648, 87, 3757, 24357, 13743, 63194, 14, 63, 2001,
    34651, 845, 14, 3301, 23, 17146, 324, 754, 45320, 85748, 6636, 27103, 345, 220, 281, 3359,
    6636, 6932, 11, 47881, 14, 99338, 31287, 11, 323, 6636, 7177, 13, 1595, 84210, 100257, 198,
    100264, 78191, 100265,
];
/// mlx-lm greedy continuation of [`LONG_PROMPT`], 64 ids.
const LONG_REF_OUT: &[i32] = &[
    8586, 527, 279, 1401, 3585, 505, 279, 2955, 8554, 69729, 304, 4330, 17889, 3585, 1473, 12,
    1595, 68003, 3757, 63, 374, 264, 34889, 45478, 15964, 430, 6880, 20187, 55, 1555, 264, 356,
    1044, 14497, 11, 449, 15792, 40377, 23115, 520, 279, 6964, 323, 10968, 13761, 369, 1646, 8441,
    11, 1715, 18459, 11, 38952, 11, 323, 20187, 55, 7677, 382, 12, 578, 1948, 11852, 6932,
];

fn resolve_model_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("MLXCEL_TEST_GRANITE4_MOE_DIR").filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(dir);
        assert!(
            dir.exists(),
            "MLXCEL_TEST_GRANITE4_MOE_DIR={} does not exist; unset it to use the default \
             checkpoint lookup",
            dir.display()
        );
        return Some(dir);
    }
    // Panics under MLXCEL_REQUIRE_MODELS when the checkpoint resolves nowhere.
    let dir = common::repo_model_dir(CHECKPOINT);
    if dir.exists() {
        Some(dir)
    } else {
        eprintln!("skipping Granite 4 MoE parity: {CHECKPOINT} is not present");
        None
    }
}

fn load() -> Option<GraniteMoeHybridModel> {
    let dir = resolve_model_dir()?;
    let (model, args) = GraniteMoeHybridModel::load(dir.to_str().expect("utf-8 model path"))
        .expect("load granite-4.0-h-tiny");
    // The point of this file is the MoE mode; a dense checkpoint under this
    // name would pass for the wrong reason.
    assert!(
        args.use_moe() && args.shared_intermediate_size > 0,
        "{CHECKPOINT} must be the MoE + shared-MLP variant"
    );
    Some(model)
}

/// The `[vocab]` logit row of the last position, as host floats.
fn last_row(logits: &mlxcel_core::MlxArray) -> Vec<f32> {
    let shape = mlxcel_core::array_shape(logits);
    let last = mlxcel_core::slice(logits, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
    let last = mlxcel_core::astype(&last, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&last);
    mlxcel_core::array_to_raw_bytes(&last)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Prefill `input_ids` in one forward, then step through `ref_out` one token
/// at a time, feeding the reference token (teacher forcing) so every step is
/// comparable even after a tie. Each step's deficit is how far the reference
/// token's logit sits below mlxcel's maximum: zero where mlxcel's argmax is the
/// reference token.
fn teacher_forced_deficits(
    model: &GraniteMoeHybridModel,
    input_ids: &[i32],
    ref_out: &[i32],
) -> Vec<f32> {
    let mut caches = LanguageModel::make_caches(model);
    let prompt = mlxcel_core::from_slice_i32(input_ids, &[1, input_ids.len() as i32]);
    let mut logits = LanguageModel::forward(model, &prompt, &mut caches, None);
    let mut deficits = Vec::with_capacity(ref_out.len());
    for &tok in ref_out {
        let row = last_row(&logits);
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        deficits.push(max - row[tok as usize]);
        let next = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        logits = LanguageModel::forward(model, &next, &mut caches, None);
    }
    deficits
}

fn assert_tracks_reference(model: &GraniteMoeHybridModel, input_ids: &[i32], ref_out: &[i32]) {
    let deficits = teacher_forced_deficits(model, input_ids, ref_out);
    let exact = deficits.iter().filter(|&&d| d == 0.0).count();
    let worst = deficits
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("non-empty reference");
    eprintln!(
        "granite-4.0-h-tiny, {}-id prompt: reference token is the argmax at {exact}/{} steps; \
         largest deficit {:.4} at step {}",
        input_ids.len(),
        ref_out.len(),
        worst.1,
        worst.0
    );
    assert!(
        worst.1 <= MAX_REFERENCE_DEFICIT,
        "granite-4.0-h-tiny step {} ranks the mlx-lm token {:.4} below its maximum logit \
         (allowed {MAX_REFERENCE_DEFICIT}); every step: {deficits:?}",
        worst.0,
        worst.1
    );
    assert!(
        exact * 10 >= ref_out.len() * 9,
        "granite-4.0-h-tiny agrees with mlx-lm's argmax at only {exact}/{} steps",
        ref_out.len()
    );
}

#[test]
fn granite4_moe_short_prompt_tracks_mlx_lm_greedy() {
    let Some(model) = load() else { return };
    assert_tracks_reference(&model, SHORT_PROMPT, SHORT_REF_OUT);
}

#[test]
fn granite4_moe_long_prompt_tracks_mlx_lm_greedy() {
    let Some(model) = load() else { return };
    assert!(LONG_PROMPT.len() > 300);
    assert_tracks_reference(&model, LONG_PROMPT, LONG_REF_OUT);
}
