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

//! Real-checkpoint parity of GraniteMoE (`granitemoe`) against mlx-lm.
//!
//! No MLX conversion of a GraniteMoE checkpoint is published, so the gates run
//! on 4-bit exports made from the original IBM releases with mlx-lm 0.32.2:
//!
//! ```text
//! mlx_lm.convert --hf-path ibm-granite/granite-3.0-1b-a400m-instruct -q \
//!     --mlx-path granite-3.0-1b-a400m-instruct-4bit      # revision ffec3c35
//! mlx_lm.convert --hf-path ibm-granite/granite-3.1-3b-a800m-instruct -q \
//!     --mlx-path granite-3.1-3b-a800m-instruct-4bit      # revision a0278068
//! ```
//!
//! The export keeps the router, `o_proj` and the expert `down_proj` at 8 bits
//! (mlx-lm's `quant_predicate` for this family), so the gates also cover a
//! mixed-width checkpoint.
//!
//! The reference ids are mlx-lm greedy decode (mlx 0.32.5) on the same
//! checkpoint from the same prompt ids: one prefill of the whole prompt, then
//! an argmax loop of single-token steps with no EOS stop. Feeding raw ids
//! keeps tokenizer differences out of the comparison.
//!
//! The gates teacher-force the reference continuation instead of comparing a
//! free-running decode: these checkpoints have near-ties (top two logits
//! within bf16 rounding) where one flip changes every later step, which says
//! nothing about the model. Feeding the reference token keeps both runs on the
//! same context, so all 64 steps are compared, and a wrong router, gate
//! normalisation or expert split still shows up as the reference token falling
//! well below mlxcel's maximum logit.
//!
//! Every gate skips when its checkpoint is absent and fails under
//! `MLXCEL_REQUIRE_MODELS=1`. `MLXCEL_TEST_GRANITEMOE_A400M_DIR` and
//! `MLXCEL_TEST_GRANITEMOE_A800M_DIR` name the directories explicitly; an
//! override that does not exist always fails.

mod common;

use mlxcel::models::GraniteMoeModel;
use mlxcel_core::generate::LanguageModel;
use std::path::PathBuf;

/// Largest allowed gap between mlxcel's maximum logit and the logit it gives
/// the mlx-lm token at one step. Measured on GB10 (CUDA) the largest deficit
/// is 0.375 (1b-a400m short prompt, step 43), 0 on the 1b-a400m long prompt,
/// 0.125 on the 3b-a800m short prompt (step 46) and 0.125 to 0.25 across runs
/// on its long prompt (step 12). 1.0 is a few bf16 logit ulps at this
/// magnitude and far below the gap a wrong router, gate normalisation or
/// expert split opens: dropping the top-k renormalisation of the gates puts
/// the reference token up to 12 and 21 logits below the maximum.
const MAX_REFERENCE_DEFICIT: f32 = 1.0;

/// 26 ids: the granite-3.0 chat template around one user turn, "Explain in three
/// sentences why the sky is blue during the day and red at sunset.".
const A400M_SHORT_PROMPT: &[i32] = &[
    49152, 496, 49153, 37394, 328, 8019, 28842, 6916, 322, 26718, 438, 10087, 5929, 322, 5808, 461,
    3346, 821, 15323, 470, 32, 0, 203, 49152, 17594, 49153,
];

/// mlx-lm greedy continuation of [`A400M_SHORT_PROMPT`] on granite-3.0-1b-a400m, 64 ids.
const A400M_SHORT_REF_OUT: &[i32] = &[
    1318, 26718, 12929, 10087, 5929, 322, 5808, 7254, 372, 312, 8409, 827, 432, 26703, 299, 3823,
    23480, 274, 1799, 26703, 299, 32, 2894, 15323, 2429, 18200, 3919, 30586, 1182, 821, 40335, 30,
    2819, 47572, 101, 884, 26703, 318, 328, 1169, 29038, 30, 6237, 322, 10087, 47572, 101, 688,
    2992, 31986, 884, 4630, 20223, 372, 32, 1348, 26703, 299, 5744, 438, 1829, 1148, 9999, 42451,
];

/// 534 ids: the granite-3.0 chat template around one user turn asking for a
/// five-bullet summary of the first 2,200 bytes of `docs/architecture.md`.
const A400M_LONG_PROMPT: &[i32] = &[
    49152, 496, 49153, 4934, 3303, 518, 322, 2412, 6735, 10173, 328, 20795, 26285, 4981, 32, 203,
    203, 21, 29321, 20783, 203, 203, 82, 696, 3077, 342, 82, 438, 312, 19281, 22410, 6091, 688,
    7399, 15749, 74, 3919, 312, 390, 1046, 20196, 32, 886, 203, 923, 3414, 4981, 884, 25561, 1247,
    39135, 44, 10070, 11708, 11183, 821, 322, 6731, 30, 461, 203, 1160, 7742, 30, 1326, 42357, 30,
    31801, 30, 461, 15749, 74, 7373, 10912, 328, 203, 26399, 7896, 32, 203, 203, 433, 9041, 31,
    2649, 6371, 203, 203, 914, 878, 203, 1617, 33, 203, 26438, 2575, 32, 3666, 7188, 588, 529, 696,
    3077, 342, 82, 10070, 5365, 461, 1361, 2501, 16388, 203, 26438, 7395, 33, 696, 106, 81, 1786,
    32, 3666, 1468, 588, 27933, 529, 696, 3077, 342, 31, 1786, 82, 5298, 203, 26438, 6350, 33,
    4696, 588, 10070, 1361, 2501, 15098, 203, 26438, 6063, 33, 6019, 588, 6091, 33, 2929, 461,
    20598, 18564, 203, 26438, 1542, 81, 4519, 32, 3666, 1468, 588, 1542, 31, 5462, 461, 7742, 31,
    6038, 26504, 203, 26438, 9161, 33, 6022, 588, 12836, 10564, 408, 404, 44, 1510, 6863, 28329,
    7386, 346, 203, 26438, 7742, 33, 6022, 588, 1542, 7742, 18668, 483, 461, 13872, 9416, 3064,
    203, 26438, 3892, 81, 1160, 32, 3666, 2850, 588, 42431, 1243, 3833, 461, 6633, 1243, 7520, 203,
    26438, 3892, 81, 1160, 81, 25241, 32, 3666, 588, 10151, 449, 431, 279, 26539, 16388, 203,
    26438, 4549, 33, 7188, 588, 1344, 1542, 17451, 461, 13879, 203, 26438, 10151, 449, 431, 279,
    33, 5688, 588, 7176, 10151, 449, 431, 279, 13012, 33, 4689, 18564, 203, 26438, 32825, 33, 7188,
    588, 32825, 931, 27123, 30, 33790, 30, 15740, 101, 203, 26438, 9025, 33, 7693, 588, 9025,
    15571, 2193, 203, 26438, 2145, 33, 7188, 588, 4808, 2145, 30, 1326, 13178, 30, 13575, 203,
    26438, 2728, 33, 423, 588, 24579, 33, 5475, 33, 1724, 1359, 30, 11337, 101, 30, 9416, 3064,
    203, 26438, 26764, 33, 6019, 588, 26764, 7742, 18564, 203, 26438, 456, 7281, 33, 6797, 588,
    4035, 12233, 10697, 7742, 203, 26438, 5034, 33, 696, 3077, 342, 31, 1262, 33, 2407, 588, 15749,
    74, 390, 1046, 506, 1818, 8628, 461, 7461, 31, 2649, 11745, 41096, 203, 41024, 3125, 5034, 33,
    696, 3077, 342, 3565, 33, 2407, 588, 14938, 3077, 342, 3565, 44, 15749, 74, 1968, 30, 1292, 31,
    7878, 16496, 101, 30, 296, 3985, 39402, 203, 914, 203, 203, 433, 529, 696, 3077, 342, 31, 1262,
    82, 203, 203, 82, 1617, 33, 1356, 33, 696, 3077, 342, 31, 1262, 15982, 42665, 322, 3872, 15749,
    74, 20196, 461, 7461, 31, 2649, 6091, 23073, 44, 203, 203, 31, 529, 1617, 33, 1356, 33, 696,
    3077, 342, 31, 1262, 33, 1617, 33, 1356, 32, 3666, 82, 12011, 529, 21937, 403, 12154, 82,
    13183, 461, 8628, 10917, 32, 203, 31, 529, 1617, 33, 1356, 33, 696, 3077, 342, 31, 1262, 33,
    1617, 33, 2613, 32, 3666, 82, 461, 529, 1617, 33, 1356, 33, 696, 3077, 342, 31, 1262, 33, 1617,
    33, 2613, 15982, 12011, 24919, 35, 40, 33, 1844, 42, 33, 25181, 713, 17114, 1224, 72, 3320,
    23760, 30, 334, 1938, 86, 3320, 6371, 30, 35562, 33, 339, 2215, 18564, 30, 461, 3320, 3312, 32,
    529, 24127, 0, 203, 49152, 17594, 49153,
];

/// mlx-lm greedy continuation of [`A400M_LONG_PROMPT`] on granite-3.0-1b-a400m, 64 ids.
const A400M_LONG_REF_OUT: &[i32] = &[
    35, 32, 529, 696, 3077, 342, 82, 438, 312, 19281, 31, 7873, 22410, 6091, 688, 7399, 15749, 74,
    3919, 312, 390, 1046, 20196, 32, 203, 36, 32, 886, 562, 3414, 4981, 884, 1654, 436, 6731, 8202,
    461, 1542, 7742, 30, 1326, 42357, 30, 31801, 30, 461, 15749, 74, 7373, 32, 203, 37, 32, 886,
    15488, 438, 44946, 1991, 2663, 31, 2649, 7896, 30, 6237,
];

/// 77 ids: the granite-3.1 chat template (with its default system turn) around
/// the same short question.
const A800M_SHORT_PROMPT: &[i32] = &[
    49152, 2946, 49153, 39558, 390, 17071, 2821, 44, 30468, 225, 36, 34, 36, 38, 32, 203, 23669,
    1182, 2821, 44, 38735, 225, 34, 37, 30, 225, 36, 34, 36, 40, 32, 203, 4282, 884, 8080, 278,
    659, 30, 18909, 810, 25697, 32, 2448, 884, 312, 17247, 19551, 47330, 32, 0, 203, 49152, 496,
    49153, 37394, 328, 8019, 28842, 6916, 322, 26718, 438, 10087, 5929, 322, 5808, 461, 3346, 821,
    15323, 470, 32, 0, 203, 49152, 17594, 49153,
];

/// mlx-lm greedy continuation of [`A800M_SHORT_PROMPT`] on granite-3.1-3b-a800m, 64 ids.
const A800M_SHORT_REF_OUT: &[i32] = &[
    1318, 26718, 12929, 10087, 5929, 322, 5808, 7254, 372, 312, 2164, 3823, 23480, 274, 1799,
    26703, 299, 30, 2154, 322, 30586, 1182, 821, 40335, 2197, 269, 5725, 4504, 31, 105, 29055,
    6147, 30, 3751, 619, 10087, 461, 354, 716, 730, 6147, 30, 1829, 2784, 1604, 9612, 2124, 3346,
    461, 28506, 32, 18305, 31986, 884, 1829, 20223, 372, 10087, 6147, 30, 1259, 322, 26718, 12929,
];

/// 585 ids: the granite-3.1 chat template around the same long summary request.
const A800M_LONG_PROMPT: &[i32] = &[
    49152, 2946, 49153, 39558, 390, 17071, 2821, 44, 30468, 225, 36, 34, 36, 38, 32, 203, 23669,
    1182, 2821, 44, 38735, 225, 34, 37, 30, 225, 36, 34, 36, 40, 32, 203, 4282, 884, 8080, 278,
    659, 30, 18909, 810, 25697, 32, 2448, 884, 312, 17247, 19551, 47330, 32, 0, 203, 49152, 496,
    49153, 4934, 3303, 518, 322, 2412, 6735, 10173, 328, 20795, 26285, 4981, 32, 203, 203, 21,
    29321, 20783, 203, 203, 82, 696, 3077, 342, 82, 438, 312, 19281, 22410, 6091, 688, 7399, 15749,
    74, 3919, 312, 390, 1046, 20196, 32, 886, 203, 923, 3414, 4981, 884, 25561, 1247, 39135, 44,
    10070, 11708, 11183, 821, 322, 6731, 30, 461, 203, 1160, 7742, 30, 1326, 42357, 30, 31801, 30,
    461, 15749, 74, 7373, 10912, 328, 203, 26399, 7896, 32, 203, 203, 433, 9041, 31, 2649, 6371,
    203, 203, 914, 878, 203, 1617, 33, 203, 26438, 2575, 32, 3666, 7188, 588, 529, 696, 3077, 342,
    82, 10070, 5365, 461, 1361, 2501, 16388, 203, 26438, 7395, 33, 696, 106, 81, 1786, 32, 3666,
    1468, 588, 27933, 529, 696, 3077, 342, 31, 1786, 82, 5298, 203, 26438, 6350, 33, 4696, 588,
    10070, 1361, 2501, 15098, 203, 26438, 6063, 33, 6019, 588, 6091, 33, 2929, 461, 20598, 18564,
    203, 26438, 1542, 81, 4519, 32, 3666, 1468, 588, 1542, 31, 5462, 461, 7742, 31, 6038, 26504,
    203, 26438, 9161, 33, 6022, 588, 12836, 10564, 408, 404, 44, 1510, 6863, 28329, 7386, 346, 203,
    26438, 7742, 33, 6022, 588, 1542, 7742, 18668, 483, 461, 13872, 9416, 3064, 203, 26438, 3892,
    81, 1160, 32, 3666, 2850, 588, 42431, 1243, 3833, 461, 6633, 1243, 7520, 203, 26438, 3892, 81,
    1160, 81, 25241, 32, 3666, 588, 10151, 449, 431, 279, 26539, 16388, 203, 26438, 4549, 33, 7188,
    588, 1344, 1542, 17451, 461, 13879, 203, 26438, 10151, 449, 431, 279, 33, 5688, 588, 7176,
    10151, 449, 431, 279, 13012, 33, 4689, 18564, 203, 26438, 32825, 33, 7188, 588, 32825, 931,
    27123, 30, 33790, 30, 15740, 101, 203, 26438, 9025, 33, 7693, 588, 9025, 15571, 2193, 203,
    26438, 2145, 33, 7188, 588, 4808, 2145, 30, 1326, 13178, 30, 13575, 203, 26438, 2728, 33, 423,
    588, 24579, 33, 5475, 33, 1724, 1359, 30, 11337, 101, 30, 9416, 3064, 203, 26438, 26764, 33,
    6019, 588, 26764, 7742, 18564, 203, 26438, 456, 7281, 33, 6797, 588, 4035, 12233, 10697, 7742,
    203, 26438, 5034, 33, 696, 3077, 342, 31, 1262, 33, 2407, 588, 15749, 74, 390, 1046, 506, 1818,
    8628, 461, 7461, 31, 2649, 11745, 41096, 203, 41024, 3125, 5034, 33, 696, 3077, 342, 3565, 33,
    2407, 588, 14938, 3077, 342, 3565, 44, 15749, 74, 1968, 30, 1292, 31, 7878, 16496, 101, 30,
    296, 3985, 39402, 203, 914, 203, 203, 433, 529, 696, 3077, 342, 31, 1262, 82, 203, 203, 82,
    1617, 33, 1356, 33, 696, 3077, 342, 31, 1262, 15982, 42665, 322, 3872, 15749, 74, 20196, 461,
    7461, 31, 2649, 6091, 23073, 44, 203, 203, 31, 529, 1617, 33, 1356, 33, 696, 3077, 342, 31,
    1262, 33, 1617, 33, 1356, 32, 3666, 82, 12011, 529, 21937, 403, 12154, 82, 13183, 461, 8628,
    10917, 32, 203, 31, 529, 1617, 33, 1356, 33, 696, 3077, 342, 31, 1262, 33, 1617, 33, 2613, 32,
    3666, 82, 461, 529, 1617, 33, 1356, 33, 696, 3077, 342, 31, 1262, 33, 1617, 33, 2613, 15982,
    12011, 24919, 35, 40, 33, 1844, 42, 33, 25181, 713, 17114, 1224, 72, 3320, 23760, 30, 334,
    1938, 86, 3320, 6371, 30, 35562, 33, 339, 2215, 18564, 30, 461, 3320, 3312, 32, 529, 24127, 0,
    203, 49152, 17594, 49153,
];

/// mlx-lm greedy continuation of [`A800M_LONG_PROMPT`] on granite-3.1-3b-a800m, 64 ids.
const A800M_LONG_REF_OUT: &[i32] = &[
    35, 32, 1115, 696, 3077, 342, 4914, 399, 19281, 22410, 6091, 688, 4527, 5052, 15749, 74, 3919,
    312, 390, 1046, 20196, 30, 623, 562, 3414, 4981, 15764, 372, 526, 39135, 30, 35167, 908, 544,
    10070, 11708, 821, 322, 6731, 461, 1542, 7742, 30, 1326, 42357, 30, 31801, 30, 461, 15749, 74,
    7373, 328, 23112, 7896, 32, 203, 203, 36, 32, 1115, 3155, 31, 2649,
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
        eprintln!("skipping GraniteMoE parity: {checkpoint} is not present");
        None
    }
}

fn load(env: &str, checkpoint: &str, experts: usize) -> Option<GraniteMoeModel> {
    let dir = resolve_model_dir(env, checkpoint)?;
    let (model, args) = GraniteMoeModel::load(dir.to_str().expect("utf-8 model path"))
        .unwrap_or_else(|e| panic!("load {checkpoint}: {e}"));
    // A different export under this name would pass for the wrong reason.
    assert_eq!(
        (args.num_local_experts, args.num_experts_per_tok),
        (experts, 8),
        "{checkpoint} has an unexpected expert layout"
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
fn teacher_forced_deficits(
    model: &GraniteMoeModel,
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

fn assert_tracks_reference(
    name: &str,
    model: &GraniteMoeModel,
    input_ids: &[i32],
    ref_out: &[i32],
) {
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
        "{name} step {} ranks the mlx-lm token {:.4} below its maximum logit (allowed \
         {MAX_REFERENCE_DEFICIT}); every step: {deficits:?}",
        worst.0,
        worst.1
    );
    assert!(
        exact * 10 >= ref_out.len() * 9,
        "{name} agrees with mlx-lm's argmax at only {exact}/{} steps",
        ref_out.len()
    );
}

const A400M: &str = "granite-3.0-1b-a400m-instruct-4bit";
const A400M_ENV: &str = "MLXCEL_TEST_GRANITEMOE_A400M_DIR";
const A800M: &str = "granite-3.1-3b-a800m-instruct-4bit";
const A800M_ENV: &str = "MLXCEL_TEST_GRANITEMOE_A800M_DIR";

#[test]
fn granitemoe_1b_a400m_tracks_mlx_lm_greedy() {
    let Some(model) = load(A400M_ENV, A400M, 32) else {
        return;
    };
    assert_tracks_reference(A400M, &model, A400M_SHORT_PROMPT, A400M_SHORT_REF_OUT);
    assert!(A400M_LONG_PROMPT.len() > 300);
    assert_tracks_reference(A400M, &model, A400M_LONG_PROMPT, A400M_LONG_REF_OUT);
}

#[test]
fn granitemoe_3b_a800m_tracks_mlx_lm_greedy() {
    let Some(model) = load(A800M_ENV, A800M, 40) else {
        return;
    };
    assert_tracks_reference(A800M, &model, A800M_SHORT_PROMPT, A800M_SHORT_REF_OUT);
    assert!(A800M_LONG_PROMPT.len() > 300);
    assert_tracks_reference(A800M, &model, A800M_LONG_PROMPT, A800M_LONG_REF_OUT);
}
