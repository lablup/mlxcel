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

//! GLM (`glm`, `GlmForCausalLM`) against transformers on the original bf16
//! releases:
//!
//! ```text
//! zai-org/glm-edge-1.5b-chat   revision 7b201d3c  partial_rotary_factor 1.0, tied head
//! zai-org/glm-4-9b-chat-hf     revision 8599336f  no partial_rotary_factor (0.5),
//!                                                 Q/K/V biases, untied head
//! ```
//!
//! The reference ids are transformers 5.20.2 greedy decode (torch 2.11.0, CPU,
//! float32) from the same prompt ids: one prefill of the whole prompt, then an
//! argmax loop of single-token steps with no EOS stop. Feeding raw ids keeps
//! tokenizer differences out of the comparison.
//!
//! mlx-lm's `glm` module is not the reference: it rotates the whole head of
//! the 9B, whose config leaves `partial_rotary_factor` out and so means 0.5 in
//! transformers. On the long prompt below mlx-lm 0.32.2 already picks another
//! first token, where transformers' top logit leads the next by 16.5.
//!
//! The gates teacher-force the reference continuation instead of comparing a
//! free-running decode: a near-tie (top two logits within bf16 rounding) flips
//! one step and every later one with it, which says nothing about the model.
//! Feeding the reference token keeps both runs on the same context, so all 64
//! steps are compared, and a wrong rotary width, a missing bias or an extra
//! norm still shows up as the reference token falling well below mlxcel's
//! maximum logit.
//!
//! Every gate skips when its checkpoint is absent and fails under
//! `MLXCEL_REQUIRE_MODELS=1`. `MLXCEL_TEST_GLM_EDGE_1_5B_DIR` and
//! `MLXCEL_TEST_GLM4_9B_DIR` name the directories explicitly; an override that
//! does not exist always fails.

mod common;

use mlxcel::models::GlmModel;
use mlxcel_core::generate::LanguageModel;
use std::path::PathBuf;

/// Largest allowed gap between mlxcel's maximum logit and the logit it gives
/// the transformers token at one step. Measured on GB10 (CUDA): 0 at all 256
/// steps of the four cases below. The same 9B weights with
/// `partial_rotary_factor` forced to 1.0 (mlx-lm's reading) reach 6.56 on the
/// short prompt and 13.75 on the long one, where the reference token is the
/// argmax at only 2 of 64 steps.
const MAX_REFERENCE_DEFICIT: f32 = 1.0;

/// 23 ids: the glm-edge chat template around one user turn, "Explain in three
/// sentences why the sky is blue during the day and red at sunset.".
const EDGE_SHORT_PROMPT: &[i32] = &[
    59253, 10, 1891, 28195, 309, 3580, 38439, 5158, 283, 22344, 398, 12763, 3468, 283, 3105, 332,
    5706, 636, 10013, 1974, 46, 59254, 10,
];

/// transformers greedy continuation of [`EDGE_SHORT_PROMPT`] on glm-edge-1.5b-chat, 64 ids.
const EDGE_SHORT_REF_OUT: &[i32] = &[
    21896, 283, 3105, 44, 283, 22344, 14223, 12763, 2510, 283, 33867, 302, 325, 51664, 714, 283,
    15796, 1106, 26369, 398, 1945, 12037, 636, 12763, 56580, 115, 44, 1160, 599, 33867, 304, 1066,
    325, 3019, 51664, 332, 1636, 1346, 11431, 46, 4860, 10013, 1974, 44, 283, 22344, 21107, 5706,
    5145, 320, 283, 33867, 302, 325, 35097, 12763, 56580, 115, 714, 283, 6263, 21524, 325, 26577,
];

/// 557 ids: the glm-edge chat template around one user turn asking for a five-bullet
/// summary of the first 2,200 bytes of `docs/architecture.md`.
const EDGE_LONG_PROMPT: &[i32] = &[
    59253, 10, 83, 3704, 285, 1061, 283, 4059, 4576, 309, 6659, 39582, 6572, 1787, 35, 48559,
    29193, 378, 96, 1786, 120, 6712, 96, 398, 261, 518, 679, 309, 3572, 24301, 476, 11956, 40336,
    88, 2050, 261, 387, 3366, 23859, 46, 678, 10, 4107, 9426, 6572, 599, 26060, 1768, 21970, 58,
    46295, 51118, 14197, 636, 283, 13239, 44, 332, 10, 11002, 19702, 44, 3963, 22684, 44, 50258,
    44, 332, 40336, 88, 10657, 6228, 309, 10, 21980, 304, 22713, 1787, 664, 11583, 16038, 16882,
    378, 2721, 1355, 10, 8981, 1779, 7478, 47092, 2783, 45697, 6711, 1159, 1841, 1786, 120, 6712,
    96, 46295, 19687, 332, 1778, 12166, 49773, 10, 7478, 47092, 10524, 43941, 120, 27513, 45697,
    578, 1159, 3490, 44446, 1841, 1786, 120, 6712, 24321, 96, 15398, 10, 7478, 47092, 21193, 47,
    1389, 1159, 46295, 1778, 12166, 2422, 18100, 10, 7478, 47092, 21853, 47, 10287, 1159, 24301,
    47, 9927, 332, 34148, 2069, 419, 10, 7478, 47092, 3745, 49404, 45697, 578, 1159, 3745, 57309,
    332, 19702, 2997, 22180, 50685, 1103, 10, 7478, 47092, 36199, 47, 11126, 1159, 55701, 43894,
    35342, 58, 1160, 6938, 5544, 5494, 7928, 2262, 7478, 47092, 19702, 47, 11126, 1159, 3745,
    19702, 9934, 419, 332, 4590, 9636, 3855, 10, 7478, 47092, 21790, 18170, 45697, 2204, 1159,
    21229, 304, 5742, 19597, 332, 21610, 5742, 20997, 10, 7478, 47092, 21790, 18170, 45687, 10476,
    45697, 1159, 3748, 348, 403, 284, 28922, 49773, 10, 7478, 47092, 8292, 47, 6711, 1159, 2815,
    3745, 5753, 998, 332, 22375, 10, 7478, 47092, 3748, 348, 403, 284, 47, 4201, 1159, 11181, 3748,
    348, 403, 284, 17222, 14569, 11132, 2069, 419, 10, 7478, 47092, 12933, 47, 6711, 1159, 12933,
    3565, 403, 419, 44, 55390, 44, 5515, 1103, 10, 7478, 47092, 14812, 47, 15084, 1159, 14812,
    3565, 9355, 2623, 10, 7478, 47092, 6631, 47, 6711, 1159, 20067, 6631, 44, 3963, 24232, 44,
    23821, 15661, 10, 7478, 47092, 9224, 47, 383, 1159, 38018, 47, 9970, 47, 15175, 4160, 44, 1700,
    6611, 44, 9636, 3855, 10, 7478, 47092, 10112, 7271, 47, 10287, 1159, 10112, 7271, 19702, 2069,
    419, 10, 7478, 47092, 322, 4682, 47, 2146, 1159, 11942, 7102, 35838, 19702, 10, 7478, 47092,
    3853, 43941, 120, 6712, 33226, 47, 5682, 1159, 40336, 88, 387, 3366, 523, 32711, 16639, 332,
    4940, 16038, 13152, 3873, 44739, 10, 7478, 148, 11820, 3853, 43941, 120, 6712, 7728, 47, 5682,
    1159, 19941, 120, 6712, 7728, 58, 40336, 88, 2844, 44, 914, 19526, 486, 29969, 1382, 44, 292,
    5745, 482, 1682, 2043, 10, 5795, 664, 1841, 1786, 120, 6712, 33226, 14069, 96, 8981, 9601,
    43941, 120, 6712, 33226, 47, 96, 48507, 283, 3019, 40336, 88, 23859, 332, 4940, 16038, 24301,
    15299, 6126, 45, 1841, 8981, 9601, 43941, 120, 6712, 33226, 14043, 9601, 45697, 96, 2321, 1841,
    99, 7315, 837, 18753, 96, 30219, 332, 16639, 31492, 334, 45, 1841, 8981, 9601, 43941, 120,
    6712, 33226, 14043, 4320, 2100, 45697, 96, 332, 1841, 8981, 9601, 43941, 120, 6712, 33226,
    14043, 4320, 2100, 47, 96, 2321, 523, 80, 49, 54, 47, 6031, 56, 18066, 350, 2880, 35146, 831,
    86, 13907, 47226, 493, 32, 276, 6154, 13907, 16882, 44, 1839, 854, 47, 352, 2699, 2069, 419,
    44, 332, 13907, 9411, 46, 1841, 20431, 47, 2078, 486, 45697, 5170, 32, 17558, 1841, 57526,
    11906, 837, 2078, 486, 96, 332, 1841, 20431, 837, 2078, 486, 2519, 50752, 11453, 283, 1229,
    8934, 9426, 10, 32, 476, 8206, 115, 283, 41100, 557, 59254, 10,
];

/// transformers greedy continuation of [`EDGE_LONG_PROMPT`] on glm-edge-1.5b-chat, 64 ids.
const EDGE_LONG_REF_OUT: &[i32] = &[
    45, 1841, 1786, 120, 6712, 96, 398, 261, 518, 679, 309, 3572, 24301, 476, 8518, 261, 387, 3366,
    23859, 412, 40336, 88, 10657, 334, 45, 678, 1581, 9426, 6572, 325, 1841, 1786, 120, 6712, 96,
    599, 7882, 320, 424, 21970, 44, 517, 46295, 51118, 32480, 636, 283, 13239, 332, 3745, 19702,
    44, 3963, 22684, 44, 50258, 44, 332, 40336, 88, 10657, 16244, 309, 13950,
];

/// 23 ids: the GLM-4 chat template around one user turn, "Explain in three
/// sentences why the sky is blue during the day and red at sunset.".
const GLM4_9B_SHORT_PROMPT: &[i32] = &[
    151331, 151333, 151336, 198, 840, 20726, 304, 2326, 22809, 3170, 279, 12877, 374, 6303, 2337,
    279, 1899, 323, 2518, 518, 42739, 13, 151337,
];

/// transformers greedy continuation of [`GLM4_9B_SHORT_PROMPT`] on glm-4-9b-chat-hf, 64 ids.
const GLM4_9B_SHORT_REF_OUT: &[i32] = &[
    198, 785, 12877, 7951, 6303, 2337, 279, 1899, 4152, 311, 279, 71268, 315, 38810, 553, 279,
    16550, 13, 2411, 42739, 11, 279, 12877, 10572, 2518, 1576, 279, 23263, 6303, 92080, 525, 36775,
    803, 11, 9376, 279, 5021, 2518, 92080, 311, 40511, 279, 12877, 594, 1894, 13, 151336, 198, 785,
    12877, 374, 6303, 2337, 279, 1899, 1576, 315, 13247, 62524, 71268, 11, 892, 1136, 10170,
];

/// 521 ids: the GLM-4 chat template around one user turn asking for a five-bullet
/// summary of the first 2,200 bytes of `docs/architecture.md`.
const GLM4_9B_LONG_PROMPT: &[i32] = &[
    151331, 151333, 151336, 198, 9187, 5612, 551, 279, 2701, 2197, 304, 4236, 17409, 3501, 382, 2,
    37647, 23188, 271, 63, 66415, 3672, 63, 374, 264, 33627, 44120, 15580, 429, 6738, 19577, 55,
    1526, 264, 356, 1027, 14155, 13, 576, 198, 888, 4343, 3501, 525, 36021, 15418, 25, 39065,
    22257, 8572, 518, 279, 6821, 11, 323, 198, 2528, 8276, 11, 1681, 17948, 11, 37656, 11, 323,
    19577, 55, 7525, 3887, 304, 198, 61721, 13445, 382, 565, 6909, 11586, 6789, 271, 73022, 1318,
    198, 3548, 5894, 11616, 250, 16972, 1887, 25559, 2549, 671, 1565, 66415, 3672, 63, 39065,
    10797, 323, 1186, 5631, 28952, 198, 11616, 250, 16972, 9540, 59134, 87, 12009, 25559, 310, 671,
    43139, 1565, 66415, 3672, 26217, 63, 7868, 198, 11616, 250, 16972, 11288, 14, 503, 671, 39065,
    1186, 5631, 24015, 198, 11616, 250, 16972, 11315, 14, 4293, 671, 15580, 67868, 323, 24816,
    30070, 198, 11616, 250, 16972, 1614, 22165, 25559, 310, 671, 1614, 59292, 323, 8276, 65936,
    47225, 198, 11616, 250, 16972, 19127, 14, 3824, 671, 22544, 29586, 26311, 25, 892, 4712, 51097,
    4637, 741, 11616, 250, 16972, 8276, 14, 3824, 671, 1614, 8276, 58765, 323, 2997, 31116, 4019,
    198, 11616, 250, 16972, 6661, 5047, 25559, 1060, 671, 62198, 1712, 7618, 323, 11429, 1712,
    6845, 198, 11616, 250, 16972, 6661, 5047, 91319, 25559, 671, 78414, 57204, 22245, 28952, 198,
    11616, 250, 16972, 4119, 14, 2549, 671, 1467, 1614, 38131, 323, 17957, 198, 11616, 250, 16972,
    78414, 57204, 14, 1698, 671, 6094, 78414, 57204, 9929, 39086, 30070, 198, 11616, 250, 16972,
    11124, 14, 2549, 671, 11124, 3209, 52154, 11, 36400, 11, 56686, 198, 11616, 250, 16972, 7699,
    14, 5180, 671, 7699, 23602, 1824, 198, 11616, 250, 16972, 3538, 14, 2549, 671, 10125, 3538, 11,
    1681, 14458, 11, 28706, 198, 11616, 250, 16972, 4237, 14, 338, 671, 28964, 14, 4406, 14941, 40,
    2193, 11, 67574, 11, 31116, 4019, 198, 11616, 250, 16972, 45681, 14, 4293, 671, 45681, 8276,
    30070, 198, 11616, 250, 16972, 326, 6215, 14, 664, 671, 6485, 5609, 12949, 8276, 198, 11616,
    250, 16972, 3051, 59134, 87, 3672, 23395, 14, 1797, 671, 19577, 55, 356, 1027, 434, 19389,
    17691, 323, 3347, 11586, 9467, 70654, 198, 11616, 242, 16972, 3051, 59134, 87, 3672, 4450, 14,
    1797, 671, 74813, 3672, 4450, 25, 19577, 55, 1936, 11, 817, 89243, 96061, 11, 74069, 63062,
    198, 13865, 19288, 565, 1565, 66415, 3672, 23395, 19288, 63, 3548, 8193, 59134, 87, 3672,
    23395, 14, 63, 24187, 279, 2118, 19577, 55, 14155, 323, 3347, 11586, 15580, 9662, 1447, 12,
    1565, 3548, 8193, 59134, 87, 3672, 23395, 13428, 8193, 25559, 63, 1959, 1565, 88334, 486,
    13700, 63, 17449, 323, 17691, 12788, 624, 12, 1565, 3548, 8193, 59134, 87, 3672, 23395, 13428,
    61659, 25559, 63, 323, 1565, 3548, 8193, 59134, 87, 3672, 23395, 13428, 61659, 14, 63, 1959,
    33389, 99317, 14, 3221, 23, 16714, 324, 749, 43964, 83952, 6500, 25931, 345, 220, 281, 3279,
    6500, 6789, 11, 46493, 14, 97409, 30070, 11, 323, 6500, 7032, 13, 1565, 9357, 14, 56078, 25559,
    3989, 220, 9977, 1565, 82023, 8232, 486, 56078, 63, 323, 1565, 9357, 486, 56078, 14524, 291,
    7808, 279, 825, 6529, 4343, 198, 220, 429, 21841, 279, 27855, 476, 151337,
];

/// transformers greedy continuation of [`GLM4_9B_LONG_PROMPT`] on glm-4-9b-chat-hf, 64 ids.
const GLM4_9B_LONG_REF_OUT: &[i32] = &[
    198, 12, 1565, 66415, 3672, 63, 374, 264, 33627, 44120, 15580, 429, 24031, 448, 19577, 55,
    1526, 264, 356, 1027, 14155, 624, 12, 576, 584, 4343, 3501, 315, 1565, 66415, 3672, 63, 525,
    17355, 11, 448, 39065, 22257, 30741, 518, 279, 6821, 323, 1614, 13895, 7525, 5382, 304, 12229,
    13445, 624, 12, 576, 1909, 11586, 6789, 315, 1565, 66415, 3672, 63, 5646, 264, 8044,
];

fn resolve_model_dir(env: &str, checkpoint: &str) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(env).filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(dir);
        assert!(
            dir.exists(),
            "{env}={} does not exist; unset it to use the default checkpoint lookup",
            dir.display()
        );
        return Some(dir);
    }
    // Panics under MLXCEL_REQUIRE_MODELS when the checkpoint resolves nowhere.
    let dir = common::repo_model_dir(checkpoint);
    if dir.exists() {
        Some(dir)
    } else {
        eprintln!("skipping GLM parity: {checkpoint} is not present");
        None
    }
}

fn load(env: &str, checkpoint: &str, rope_dims: usize) -> Option<GlmModel> {
    let dir = resolve_model_dir(env, checkpoint)?;
    let (model, args) = GlmModel::load(&dir).unwrap_or_else(|e| panic!("load {checkpoint}: {e}"));
    // A different export under this name would pass for the wrong reason.
    assert_eq!(
        (args.rope_dims(), args.head_dim),
        (rope_dims, 128),
        "{checkpoint} has an unexpected rotary width"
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
/// at a time, feeding the reference token (teacher forcing). Each step's
/// deficit is how far the reference token's logit sits below mlxcel's maximum:
/// zero where mlxcel's argmax is the reference token or ties with it.
fn teacher_forced_deficits(model: &GlmModel, input_ids: &[i32], ref_out: &[i32]) -> Vec<f32> {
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

fn assert_tracks_reference(name: &str, model: &GlmModel, input_ids: &[i32], ref_out: &[i32]) {
    let deficits = teacher_forced_deficits(model, input_ids, ref_out);
    let exact = deficits.iter().filter(|&&d| d == 0.0).count();
    let worst = deficits
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("non-empty reference");
    eprintln!(
        "{name}, {}-id prompt: reference token is the argmax at {exact}/{} steps; largest \
         deficit {:.4} at step {}",
        input_ids.len(),
        ref_out.len(),
        worst.1,
        worst.0
    );
    assert!(
        worst.1 <= MAX_REFERENCE_DEFICIT,
        "{name} step {} ranks the transformers token {:.4} below its maximum logit (allowed \
         {MAX_REFERENCE_DEFICIT}); every step: {deficits:?}",
        worst.0,
        worst.1
    );
    assert!(
        exact * 10 >= ref_out.len() * 9,
        "{name} agrees with transformers' argmax at only {exact}/{} steps",
        ref_out.len()
    );
}

const EDGE: &str = "glm-edge-1.5b-chat";
const EDGE_ENV: &str = "MLXCEL_TEST_GLM_EDGE_1_5B_DIR";
const GLM4_9B: &str = "glm-4-9b-chat-hf";
const GLM4_9B_ENV: &str = "MLXCEL_TEST_GLM4_9B_DIR";

#[test]
fn glm_edge_1_5b_tracks_transformers_greedy() {
    // partial_rotary_factor 1.0: the whole 128-wide head rotates.
    let Some(model) = load(EDGE_ENV, EDGE, 128) else {
        return;
    };
    assert_tracks_reference(EDGE, &model, EDGE_SHORT_PROMPT, EDGE_SHORT_REF_OUT);
    assert!(EDGE_LONG_PROMPT.len() > 300);
    assert_tracks_reference(EDGE, &model, EDGE_LONG_PROMPT, EDGE_LONG_REF_OUT);
}

#[test]
fn glm4_9b_tracks_transformers_greedy() {
    // No partial_rotary_factor in the config: 64 of the 128 dims rotate.
    let Some(model) = load(GLM4_9B_ENV, GLM4_9B, 64) else {
        return;
    };
    assert_tracks_reference(GLM4_9B, &model, GLM4_9B_SHORT_PROMPT, GLM4_9B_SHORT_REF_OUT);
    assert!(GLM4_9B_LONG_PROMPT.len() > 300);
    assert_tracks_reference(GLM4_9B, &model, GLM4_9B_LONG_PROMPT, GLM4_9B_LONG_REF_OUT);
}
