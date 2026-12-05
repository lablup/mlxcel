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

//! Unit tests for the attention selector, the diffusion samplers, `ar_weight`
//! mixing, the config threshold defaults and self-speculative decoding
//! (#3792), on the tiny model and on hand-built inputs.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::json;

use super::linear_spec::{accept_length, next_draft_window};
use super::lora::{NldDraftLora, PeftLoraConfig};
use super::sampler::{NldSampler, RevealRule, descending_order};
use super::tests::{
    TINY_MASK, host_f32, max_abs_diff, patterned, run, tiny_checkpoint_weights, tiny_config,
    tiny_model,
};
use super::{
    NemotronLabsDiffusionModel, NldAttention, NldFinishReason, NldGenerateOptions,
    NldGenerationMode, NldSpecRound, NldStepTrace, normalize_config, sanitize_weight_keys,
};

fn rule(sampler: NldSampler) -> RevealRule {
    RevealRule {
        sampler,
        threshold: 0.9,
        min_threshold: 0.45,
        scaling_factor: match sampler {
            NldSampler::ConfidenceThresholdBound => 2.0,
            _ => 1.0,
        },
        num_to_transfer: 1,
        max_transfer_per_step: None,
    }
}

fn bools(pattern: &str) -> Vec<bool> {
    pattern.chars().map(|c| c == 'T').collect()
}

fn bf16(values: &[f32]) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(values, &[values.len() as i32]),
        dtype::BFLOAT16,
    )
}

// -------------------------------------------------------------------------
// Section 0: attention selector and the read-only causal forward
// -------------------------------------------------------------------------

#[test]
fn fast_and_eager_forwards_agree_in_every_cache_mode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prefix = mlxcel_core::from_slice_i32(&[1, 7, 9, 2, 5], &[1, 5]);
    let block = mlxcel_core::from_slice_i32(&[6, TINY_MASK, TINY_MASK, 12], &[1, 4]);
    let mut per_attention = Vec::new();
    for attention in [NldAttention::Eager, NldAttention::Fast] {
        let mut caches = model.make_diffusion_caches();
        let prefill = host_f32(&model.hidden_append(&prefix, &mut caches, attention));
        assert!(caches.iter().all(|c| c.offset == 5));

        let bidirectional = host_f32(&model.hidden_readonly(&block, &caches, attention));
        let causal = host_f32(&model.hidden_readonly_causal(&block, &caches, attention));
        // Neither read-only mode moves the cache.
        assert!(caches.iter().all(|c| c.offset == 5));
        // The read-only causal forward is the appending one without the write.
        let appended = host_f32(&model.hidden_append(&block, &mut caches, attention));
        assert!(caches.iter().all(|c| c.offset == 9));
        assert!(max_abs_diff(&causal, &appended) < 1e-5, "{attention:?}");
        // The first row sees the rest of the block only bidirectionally.
        let h = 8;
        assert!(max_abs_diff(&bidirectional[..h], &causal[..h]) > 1e-3);
        per_attention.push((prefill, bidirectional, causal, appended));
    }
    let (eager, fast) = (&per_attention[0], &per_attention[1]);
    for (name, a, b) in [
        ("prefill", &eager.0, &fast.0),
        ("read-only bidirectional", &eager.1, &fast.1),
        ("read-only causal", &eager.2, &fast.2),
        ("append over a prefix", &eager.3, &fast.3),
    ] {
        assert!(max_abs_diff(a, b) < 1e-4, "{name}: {}", max_abs_diff(a, b));
    }
}

#[test]
fn a_single_position_block_is_the_same_in_every_mode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prefix = mlxcel_core::from_slice_i32(&[1, 7, 9], &[1, 3]);
    let one = mlxcel_core::from_slice_i32(&[6], &[1, 1]);
    let mut caches = model.make_diffusion_caches();
    let _ = model.hidden_append(&prefix, &mut caches, NldAttention::Fast);
    let bidirectional = host_f32(&model.hidden_readonly(&one, &caches, NldAttention::Fast));
    let causal = host_f32(&model.hidden_readonly_causal(&one, &caches, NldAttention::Fast));
    let eager = host_f32(&model.hidden_readonly_causal(&one, &caches, NldAttention::Eager));
    assert!(max_abs_diff(&bidirectional, &causal) < 1e-6);
    assert!(max_abs_diff(&causal, &eager) < 1e-4);
}

#[test]
fn only_the_native_sampler_uses_eager_attention() {
    assert_eq!(NldSampler::Native.attention(), NldAttention::Eager);
    for sampler in [
        NldSampler::Fixed,
        NldSampler::ConfidenceThresholdRef,
        NldSampler::ConfidenceThresholdBound,
        NldSampler::CumulativeError,
    ] {
        assert_eq!(sampler.attention(), NldAttention::Fast);
    }
}

// -------------------------------------------------------------------------
// Section 3: samplers
// -------------------------------------------------------------------------

#[test]
fn sampler_names_and_aliases() {
    use NldSampler::*;
    for (names, want) in [
        (
            &[
                "native",
                "hf",
                "upstream",
                "confidence_threshold",
                "threshold",
                " Native ",
            ][..],
            Native,
        ),
        (&["fixed", "FIXED"][..], Fixed),
        (
            &["confidence_threshold_ref", "threshold_ref", "ref"][..],
            ConfidenceThresholdRef,
        ),
        (
            &[
                "confidence_threshold_bound",
                "optimized",
                "threshold_bound",
                "bound",
            ][..],
            ConfidenceThresholdBound,
        ),
        (&["cumulative_error", "cumulative"][..], CumulativeError),
    ] {
        for name in names {
            assert_eq!(NldSampler::parse(name), Ok(Some(want)), "{name}");
        }
        assert_eq!(NldSampler::parse(want.name()), Ok(Some(want)));
    }
    assert_eq!(NldSampler::parse("default"), Ok(None));
    let err = NldSampler::parse("entropy-bound").unwrap_err();
    assert!(err.contains("entropy-bound"), "{err}");
    for name in NldSampler::NAMES {
        assert!(err.contains(name), "{err}");
    }
    let mut sorted = NldSampler::NAMES;
    sorted.sort_unstable();
    assert_eq!(sorted, NldSampler::NAMES);
}

#[test]
fn equal_confidences_rank_by_position() {
    assert_eq!(descending_order(&[0.5, 0.9, 0.9, 0.5]), vec![1, 2, 0, 3]);
    assert_eq!(descending_order(&[1.0, 1.0, 1.0]), vec![0, 1, 2]);
    assert!(descending_order(&[]).is_empty());
}

#[test]
fn transfer_limit_follows_the_sampler_and_the_cap() {
    let mut fixed = rule(NldSampler::Fixed);
    assert_eq!(fixed.limit(10), 1);
    fixed.num_to_transfer = 4;
    assert_eq!(fixed.limit(10), 4);
    assert_eq!(fixed.limit(3), 3);
    fixed.num_to_transfer = 0;
    assert_eq!(fixed.limit(10), 1);
    fixed.num_to_transfer = 4;
    fixed.max_transfer_per_step = Some(2);
    assert_eq!(fixed.limit(10), 2);
    let mut native = rule(NldSampler::Native);
    assert_eq!(native.limit(10), 10);
    native.max_transfer_per_step = Some(3);
    assert_eq!(native.limit(10), 3);
}

/// Descending confidences used by the host keep-mask tests.
const SORTED: [f32; 6] = [0.95, 0.92, 0.91, 0.7, 0.5, 0.3];
const LOW: [f32; 3] = [0.5, 0.4, 0.3];

#[test]
fn native_keeps_every_threshold_hit_and_ignores_the_limits() {
    let mut r = rule(NldSampler::Native);
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTTFFF"));
    r.num_to_transfer = 1;
    r.max_transfer_per_step = Some(1);
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTTFFF"));
    // Nothing clears the threshold: rank 0 alone.
    assert_eq!(r.keep_sorted_host(&LOW), bools("TFF"));
}

#[test]
fn fixed_reveals_at_most_num_to_transfer_threshold_hits() {
    let mut r = rule(NldSampler::Fixed);
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TFFFFF"));
    r.num_to_transfer = 2;
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTFFFF"));
    r.num_to_transfer = 4;
    // Rank 3 is inside the limit but below the threshold.
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTTFFF"));
    r.max_transfer_per_step = Some(2);
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTFFFF"));
    r.max_transfer_per_step = None;
    assert_eq!(r.keep_sorted_host(&LOW), bools("TFF"));
}

#[test]
fn threshold_ref_keeps_the_leading_run_over_both_thresholds() {
    let mut r = rule(NldSampler::ConfidenceThresholdRef);
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTTFFF"));
    // Threshold 0.6 passes everywhere; the positional threshold
    // `1 - 1 / (k + 2)` is 0.667 at rank 1 and 0.75 at rank 2.
    r.threshold = 0.6;
    let flat = [0.9, 0.7, 0.7, 0.7, 0.7];
    assert_eq!(r.keep_sorted_host(&flat), bools("TTFFF"));
    // A smaller factor raises it: 1 - 0.5 / (k + 2) is 0.833 at rank 1 and
    // 0.875 at rank 2.
    r.scaling_factor = 0.5;
    assert_eq!(r.keep_sorted_host(&[0.9, 0.85, 0.85, 0.85]), bools("TTFF"));
    r.scaling_factor = 1.0;
    r.max_transfer_per_step = Some(1);
    assert_eq!(r.keep_sorted_host(&flat), bools("TFFFF"));
    // Rank 0 always passes its positional threshold.
    r.max_transfer_per_step = None;
    r.threshold = 0.0;
    r.scaling_factor = -10.0;
    assert_eq!(r.keep_sorted_host(&[0.1, 0.1]), bools("TF"));
}

#[test]
fn threshold_bound_also_keeps_what_clears_the_lower_bound_and_its_rank() {
    let mut r = rule(NldSampler::ConfidenceThresholdBound);
    // Positional threshold `1 - 2 / (k + 2)`: 0.333, 0.5, 0.6, 0.667, 0.714.
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTTTFF"));
    r.min_threshold = 0.75;
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTTFFF"));
    r.min_threshold = 0.45;
    // `num_to_transfer` does not apply, and the limit only with a cap.
    r.num_to_transfer = 1;
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTTTFF"));
    r.max_transfer_per_step = Some(2);
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TTFFFF"));
    r.max_transfer_per_step = None;
    // Below the threshold everywhere: the lower bound and rank decide.
    assert_eq!(r.keep_sorted_host(&[0.6, 0.5, 0.5, 0.5]), bools("TTTF"));
    // 0.4 is under the lower bound.
    assert_eq!(r.keep_sorted_host(&LOW), bools("TFF"));
}

#[test]
fn cumulative_error_keeps_the_run_whose_joint_probability_clears_the_threshold() {
    let mut r = rule(NldSampler::CumulativeError);
    // 0.99 * 0.98 * 0.97 = 0.941 >= 0.9; times 0.5 is not.
    assert_eq!(r.keep_sorted_host(&[0.99, 0.98, 0.97, 0.5]), bools("TTTF"));
    // 0.95 * 0.92 = 0.874 < 0.9.
    assert_eq!(r.keep_sorted_host(&SORTED), bools("TFFFFF"));
    assert_eq!(r.keep_sorted_host(&LOW), bools("TFF"));
    r.max_transfer_per_step = Some(2);
    assert_eq!(r.keep_sorted_host(&[0.99, 0.98, 0.97, 0.5]), bools("TTFF"));
    // A zero confidence is clamped, not `ln(0)`.
    r.max_transfer_per_step = None;
    r.threshold = 0.0;
    assert_eq!(r.keep_sorted_host(&[1.0, 0.0]), bools("TT"));
}

#[test]
fn device_masks_match_the_host_rule_on_bf16_confidences() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Multiples of 1/64, exact in bf16 and away from every threshold but
    // the exactly representable positional ones.
    let vectors: [&[f32]; 4] = [
        &[
            1.0, 0.984_375, 0.953_125, 0.921_875, 0.75, 0.625, 0.5, 0.25, 0.125,
        ],
        &[
            0.984_375, 0.984_375, 0.968_75, 0.468_75, 0.468_75, 0.4375, 0.0,
        ],
        &[0.625, 0.5, 0.5, 0.5, 0.375],
        &[1.0, 1.0, 1.0, 1.0],
    ];
    for sampler in [
        NldSampler::Native,
        NldSampler::Fixed,
        NldSampler::ConfidenceThresholdRef,
        NldSampler::ConfidenceThresholdBound,
        NldSampler::CumulativeError,
    ] {
        for (num_to_transfer, cap) in [(1, None), (4, None), (4, Some(2))] {
            let mut r = rule(sampler);
            r.num_to_transfer = num_to_transfer;
            r.max_transfer_per_step = cap;
            for sorted in vectors {
                let device = r.combine(&r.criteria_device(&bf16(sorted)), sorted.len());
                assert_eq!(
                    device,
                    r.keep_sorted_host(sorted),
                    "{sampler:?} n={num_to_transfer} cap={cap:?} {sorted:?}"
                );
            }
        }
    }
}

#[test]
fn device_comparisons_run_in_the_confidence_dtype() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // bf16(0.9) is 0.8984375: a bf16 confidence of that value clears the
    // threshold on device, where f32 arithmetic would not.
    let r = rule(NldSampler::Native);
    let conf = [0.898_437_5f32, 0.898_437_5, 0.882_812_5];
    assert_eq!(r.keep_sorted_host(&conf), bools("TFF"));
    assert_eq!(r.criteria_device(&bf16(&conf)).threshold, bools("TTF"));
    // The same values as f32 compare against f32(0.9).
    let f32_conf = mlxcel_core::from_slice_f32(&conf, &[3]);
    assert_eq!(r.criteria_device(&f32_conf).threshold, bools("FFF"));
    // bf16 positional threshold at rank 1 with factor 1: bf16(1 - bf16(1/3)).
    let third = host_f32(&mlxcel_core::divide(&bf16(&[1.0]), &bf16(&[3.0])))[0];
    let cut = host_f32(&mlxcel_core::subtract(&bf16(&[1.0]), &bf16(&[third])))[0];
    let r = rule(NldSampler::ConfidenceThresholdRef);
    let at = r.criteria_device(&bf16(&[1.0, cut])).positional;
    assert_eq!(at, bools("TT"));
    let below = host_f32(&bf16(&[cut - 1.0 / 128.0]))[0];
    assert!(below < cut);
    let under = r.criteria_device(&bf16(&[1.0, below])).positional;
    assert_eq!(under, bools("TF"));
}

#[test]
fn select_maps_ranks_back_to_positions_with_ties_in_position_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let conf = [0.5f32, 0.953_125, 0.953_125, 0.25];
    let device = bf16(&conf);
    let native = rule(NldSampler::Native);
    assert_eq!(native.select(&device, &conf, false), bools("FTTF"));
    // `fixed` reveals one: the first of the tied pair.
    let fixed = rule(NldSampler::Fixed);
    assert_eq!(fixed.select(&device, &conf, false), bools("FTFF"));
    // The forced last step and a single position reveal everything.
    assert_eq!(fixed.select(&device, &conf, true), bools("TTTT"));
    assert_eq!(fixed.select(&bf16(&[0.1]), &[0.1], false), bools("T"));
}

fn options(sampler: NldSampler) -> NldGenerateOptions {
    NldGenerateOptions {
        max_new_tokens: 12,
        block_length: 6,
        sampler: Some(sampler),
        ..NldGenerateOptions::default()
    }
}

/// Masked counts at each denoising step of each block.
fn masked_per_step(trace: &[NldStepTrace]) -> Vec<Vec<usize>> {
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for event in trace {
        if let NldStepTrace::Scored {
            block, positions, ..
        } = event
        {
            if blocks.len() <= *block {
                blocks.resize(*block + 1, Vec::new());
            }
            blocks[*block].push(positions.len());
        }
    }
    blocks
}

#[test]
fn every_sampler_generates_on_the_tiny_model() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prompt = [1, 4, 9, 2];
    for sampler in [
        NldSampler::Native,
        NldSampler::Fixed,
        NldSampler::ConfidenceThresholdRef,
        NldSampler::ConfidenceThresholdBound,
        NldSampler::CumulativeError,
    ] {
        let (tokens, stats, trace) = run(&model, &prompt, &options(sampler));
        assert_eq!(tokens.len(), 12, "{sampler:?}");
        assert_eq!(stats.blocks, 2);
        assert_eq!(stats.mixed_ar_forwards, 0);
        assert!(tokens.iter().all(|&t| t != TINY_MASK), "{sampler:?}");
        for block in masked_per_step(&trace) {
            assert_eq!(block[0], 5);
            assert!(
                block.windows(2).all(|w| w[1] < w[0]),
                "{sampler:?} {block:?}"
            );
        }
    }
    // Threshold 1 on the tiny model's flat distributions: `fixed` reveals
    // one position per step, with and without `num_to_transfer`.
    for num_to_transfer in [1, 4] {
        let opts = NldGenerateOptions {
            threshold: Some(1.0),
            num_to_transfer,
            ..options(NldSampler::Fixed)
        };
        let (_, stats, trace) = run(&model, &prompt, &opts);
        assert_eq!(masked_per_step(&trace), vec![vec![5, 4, 3, 2, 1]; 2]);
        assert_eq!(stats.denoising_steps, 10);
    }
    // Threshold 0: `fixed` reveals `num_to_transfer` per step, capped.
    let opts = NldGenerateOptions {
        threshold: Some(0.0),
        num_to_transfer: 4,
        ..options(NldSampler::Fixed)
    };
    let (_, _, trace) = run(&model, &prompt, &opts);
    assert_eq!(masked_per_step(&trace), vec![vec![5, 1]; 2]);
    let opts = NldGenerateOptions {
        max_transfer_per_step: Some(2),
        ..opts
    };
    let (_, _, trace) = run(&model, &prompt, &opts);
    assert_eq!(masked_per_step(&trace), vec![vec![5, 3, 1]; 2]);
    // A cap of zero clamps to one; one beyond the block clamps to the block.
    let settings = model
        .resolve_diffusion_settings(&NldGenerateOptions {
            max_transfer_per_step: Some(0),
            ..options(NldSampler::Fixed)
        })
        .unwrap();
    assert_eq!(settings.rule.max_transfer_per_step, Some(1));
    let settings = model
        .resolve_diffusion_settings(&NldGenerateOptions {
            max_transfer_per_step: Some(99),
            ..options(NldSampler::Fixed)
        })
        .unwrap();
    assert_eq!(settings.rule.max_transfer_per_step, Some(6));
}

fn model_with(config_edit: impl FnOnce(&mut serde_json::Value)) -> NemotronLabsDiffusionModel {
    let mut config = tiny_config();
    config_edit(&mut config);
    let (args, nld) = normalize_config(&config).unwrap();
    let weights = sanitize_weight_keys(tiny_checkpoint_weights());
    NemotronLabsDiffusionModel::from_weights(&weights, &args, &nld).unwrap()
}

#[test]
fn settings_fall_back_to_the_checkpoint_then_the_reference_defaults() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let defaults = NldGenerateOptions::default();
    let settings = tiny_model().resolve_diffusion_settings(&defaults).unwrap();
    assert_eq!(settings.rule.sampler, NldSampler::Native);
    assert_eq!(settings.attention, NldAttention::Eager);
    assert_eq!(settings.rule.threshold, 0.9);
    assert_eq!(settings.rule.min_threshold, 0.45);
    assert_eq!(settings.rule.scaling_factor, 1.0);
    assert_eq!(settings.rule.num_to_transfer, 1);
    assert_eq!(settings.rule.max_transfer_per_step, None);
    assert_eq!(settings.steps, 32);
    assert_eq!(settings.ar_weight, 0.0);

    let model = model_with(|c| {
        c["default_diffusion_sampler"] = json!("optimized");
        c["default_diffusion_threshold"] = json!(0.8);
        c["default_diffusion_min_threshold"] = json!(0.3);
        c["default_diffusion_sampling_scaling_factor"] = json!(1.5);
        c["default_diffusion_steps"] = json!(7);
    });
    let settings = model.resolve_diffusion_settings(&defaults).unwrap();
    assert_eq!(settings.rule.sampler, NldSampler::ConfidenceThresholdBound);
    assert_eq!(settings.attention, NldAttention::Fast);
    assert_eq!(settings.rule.threshold, 0.8);
    assert_eq!(settings.rule.min_threshold, 0.3);
    assert_eq!(settings.rule.scaling_factor, 1.5);
    assert_eq!(settings.steps, 7);
    // The checkpoint's factor is the `confidence_threshold_bound` default
    // only; a request value wins everywhere.
    let other = NldGenerateOptions {
        sampler: Some(NldSampler::ConfidenceThresholdRef),
        ..defaults.clone()
    };
    assert_eq!(
        model
            .resolve_diffusion_settings(&other)
            .unwrap()
            .rule
            .scaling_factor,
        1.0
    );
    let explicit = NldGenerateOptions {
        sampling_scaling_factor: Some(3.0),
        threshold: Some(0.5),
        min_threshold: Some(0.2),
        steps: Some(0),
        ..other
    };
    let settings = model.resolve_diffusion_settings(&explicit).unwrap();
    assert_eq!(settings.rule.scaling_factor, 3.0);
    assert_eq!(settings.rule.threshold, 0.5);
    assert_eq!(settings.rule.min_threshold, 0.2);
    assert_eq!(settings.steps, 1);

    for bad in [
        NldGenerateOptions {
            min_threshold: Some(1.5),
            ..defaults.clone()
        },
        NldGenerateOptions {
            sampling_scaling_factor: Some(f32::NAN),
            ..defaults.clone()
        },
        NldGenerateOptions {
            threshold: Some(-0.1),
            ..defaults.clone()
        },
    ] {
        assert!(model.resolve_diffusion_settings(&bad).is_err());
    }
}

#[test]
fn an_invalid_default_sampler_fails_the_diffusion_run_not_the_load() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for name in ["entropy-bound", "default"] {
        let model = model_with(|c| c["default_diffusion_sampler"] = json!(name));
        let err = model
            .generate_diffusion_streaming(&[1, 2], &NldGenerateOptions::default(), |_| true)
            .unwrap_err();
        assert!(err.contains("default_diffusion_sampler"), "{err}");
        // An explicit sampler does not read the bad default.
        assert!(
            model
                .generate_diffusion_streaming(&[1, 2], &options(NldSampler::Fixed), |_| true)
                .is_ok()
        );
    }
}

// -------------------------------------------------------------------------
// Section 5: threshold defaults
// -------------------------------------------------------------------------

#[test]
fn an_absent_threshold_is_0_9_and_an_explicit_null_is_0_95() {
    let (_, absent) = normalize_config(&tiny_config()).unwrap();
    assert_eq!(absent.default_diffusion_threshold, None);
    assert_eq!(absent.diffusion_threshold(), 0.9);
    assert_eq!(absent.diffusion_min_threshold(), 0.45);
    assert_eq!(absent.default_diffusion_sampler, "native");
    assert_eq!(absent.default_diffusion_sampling_scaling_factor, None);

    let mut config = tiny_config();
    config["default_diffusion_threshold"] = json!(null);
    config["default_diffusion_min_threshold"] = json!(null);
    let (_, null) = normalize_config(&config).unwrap();
    assert_eq!(null.default_diffusion_threshold, Some(None));
    assert_eq!(null.diffusion_threshold(), 0.95);
    assert_eq!(null.diffusion_min_threshold(), 0.5);

    config["default_diffusion_threshold"] = json!(0.8);
    config["default_diffusion_min_threshold"] = json!(0.25);
    let (_, set) = normalize_config(&config).unwrap();
    assert_eq!(set.diffusion_threshold(), 0.8);
    assert_eq!(set.diffusion_min_threshold(), 0.25);
}

#[test]
fn the_engine_decodes_at_the_checkpoint_threshold_without_a_request_value() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let none = NldGenerateOptions::default();
    for (edit, want) in [
        (None, 0.9),
        (Some(json!(null)), 0.95),
        (Some(json!(0.8)), 0.8),
    ] {
        let model = model_with(|c| {
            if let Some(value) = edit {
                c["default_diffusion_threshold"] = value;
            }
        });
        let settings = model.resolve_diffusion_settings(&none).unwrap();
        assert_eq!(settings.rule.threshold, want);
    }
}

// -------------------------------------------------------------------------
// Section 4: ar_weight
// -------------------------------------------------------------------------

#[test]
fn ar_weight_outside_the_unit_interval_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    for bad in [-0.1, 1.1, f32::NAN] {
        let opts = NldGenerateOptions {
            ar_weight: bad,
            ..NldGenerateOptions::default()
        };
        let err = model
            .generate_diffusion_streaming(&[1, 2], &opts, |_| true)
            .unwrap_err();
        assert!(
            err.contains("ar_weight must be between 0.0 and 1.0"),
            "{err}"
        );
    }
    for ok in [0.0, 0.5, 1.0] {
        let opts = NldGenerateOptions {
            ar_weight: ok,
            max_new_tokens: 4,
            ..NldGenerateOptions::default()
        };
        assert!(
            model
                .generate_diffusion_streaming(&[1, 2], &opts, |_| true)
                .is_ok()
        );
    }
}

#[test]
fn ar_weight_zero_runs_no_causal_forward_and_changes_nothing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prompt = [1, 4, 9, 2];
    let base = NldGenerateOptions {
        max_new_tokens: 10,
        block_length: 4,
        ..NldGenerateOptions::default()
    };
    let (tokens, stats, trace) = run(&model, &prompt, &base);
    let zero = NldGenerateOptions {
        ar_weight: 0.0,
        ..base.clone()
    };
    let (zero_tokens, zero_stats, zero_trace) = run(&model, &prompt, &zero);
    assert_eq!(zero_trace, trace);
    assert_eq!(zero_tokens, tokens);
    assert_eq!(zero_stats.mixed_ar_forwards, 0);
    assert_eq!(zero_stats.denoising_steps, stats.denoising_steps);

    let half = NldGenerateOptions {
        ar_weight: 0.5,
        ..base
    };
    let (_, half_stats, half_trace) = run(&model, &prompt, &half);
    assert!(half_stats.denoising_steps > 0);
    assert_eq!(half_stats.mixed_ar_forwards, half_stats.denoising_steps);
    assert_ne!(half_trace, trace);
}

#[test]
fn ar_weight_mixes_the_shifted_causal_hidden_states() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prefix = mlxcel_core::from_slice_i32(&[1, 7, 9, 2, 5], &[1, 5]);
    let block = mlxcel_core::from_slice_i32(&[6, TINY_MASK, TINY_MASK, 12], &[1, 4]);
    let h = 8;
    for attention in [NldAttention::Eager, NldAttention::Fast] {
        let mut caches = model.make_diffusion_caches();
        let _ = model.hidden_append(&prefix, &mut caches, attention);
        let bidirectional = host_f32(&model.hidden_readonly(&block, &caches, attention));
        let causal = host_f32(&model.hidden_readonly_causal(&block, &caches, attention));
        let mut shifted = bidirectional[..h].to_vec();
        shifted.extend_from_slice(&causal[..3 * h]);

        // Weight 1 scores exactly the shifted causal states.
        let one = host_f32(&model.denoise_hidden(&block, &caches, attention, 1.0));
        assert_eq!(one, shifted, "{attention:?}");
        // Weight 0 is the bidirectional forward.
        let zero = host_f32(&model.denoise_hidden(&block, &caches, attention, 0.0));
        assert_eq!(zero, bidirectional);
        // In between, the weighted sum.
        let mixed = host_f32(&model.denoise_hidden(&block, &caches, attention, 0.25));
        let want: Vec<f32> = bidirectional
            .iter()
            .zip(&shifted)
            .map(|(b, s)| 0.75 * b + 0.25 * s)
            .collect();
        assert!(max_abs_diff(&mixed, &want) < 1e-5);
        assert!(caches.iter().all(|c| c.offset == 5));
    }
}

// -------------------------------------------------------------------------
// Section 2: self-speculative decoding
// -------------------------------------------------------------------------

#[test]
fn accept_length_counts_the_reproduced_draft_prefix() {
    // `ar[i]` is the head's token after `block[i]`; the draft put
    // `block[i + 1]` there.
    let block = [10, 11, 12, 13];
    // Everything reproduced: all four, including the head's own last token.
    assert_eq!(accept_length(&[11, 12, 13, 99], &block, 100), 4);
    // First mismatch at the second draft token.
    assert_eq!(accept_length(&[11, 55, 13, 99], &block, 100), 2);
    // Nothing reproduced: the head's first token alone.
    assert_eq!(accept_length(&[77, 12, 13, 99], &block, 100), 1);
    // A window of one has no draft.
    assert_eq!(accept_length(&[42], &[10], 100), 1);
    // The budget caps it.
    assert_eq!(accept_length(&[11, 12, 13, 99], &block, 3), 3);
    assert_eq!(accept_length(&[11, 12, 13, 99], &block, 1), 1);
}

#[test]
fn the_draft_window_doubles_after_a_full_accept_and_halves_after_a_poor_one() {
    let (base, max) = (8, 32);
    // Doubling, clamped at the maximum.
    assert_eq!(next_draft_window(8, 8, 8, base, max), 16);
    assert_eq!(next_draft_window(16, 16, 16, base, max), 32);
    assert_eq!(next_draft_window(32, 32, 32, base, max), 32);
    assert_eq!(next_draft_window(8, 8, 8, 8, 12), 12);
    // Halving at half or less, clamped at the base.
    assert_eq!(next_draft_window(32, 16, 32, base, max), 16);
    assert_eq!(next_draft_window(16, 1, 16, base, max), 8);
    assert_eq!(next_draft_window(8, 1, 8, base, max), 8);
    assert_eq!(next_draft_window(12, 2, 12, base, max), 8);
    // In between: unchanged.
    assert_eq!(next_draft_window(32, 17, 32, base, max), 32);
    assert_eq!(next_draft_window(16, 15, 16, base, max), 16);
    // A window cut by the budget compares against its own length: a fully
    // accepted short window still doubles, and `max(1, len / 2)` keeps a
    // one-token round from counting as poor only when it was the whole window.
    assert_eq!(next_draft_window(16, 3, 3, base, max), 32);
    assert_eq!(next_draft_window(16, 1, 1, base, max), 32);
    assert_eq!(next_draft_window(16, 1, 3, base, max), 8);
}

fn peft(r: usize, alpha: f32) -> PeftLoraConfig {
    serde_json::from_value(json!({
        "r": r, "lora_alpha": alpha, "target_modules": ["o_proj"],
        "use_rslora": false, "use_dora": false
    }))
    .unwrap()
}

fn adapter(layers: usize, a: &[f32], a_shape: [i32; 2], b: &[f32], b_shape: [i32; 2]) -> WeightMap {
    let mut weights = WeightMap::new();
    for i in 0..layers {
        let prefix = format!("base_model.model.encoder.layers.{i}.self_attn.o_proj");
        weights.insert(
            format!("{prefix}.lora_A.weight"),
            mlxcel_core::from_slice_f32(a, &a_shape),
        );
        weights.insert(
            format!("{prefix}.lora_B.weight"),
            mlxcel_core::from_slice_f32(b, &b_shape),
        );
    }
    weights
}

#[test]
fn the_lora_term_is_the_scaled_low_rank_product_in_the_activation_dtype() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // in = 4, r = 2, out = 3; PEFT stores A as [r, in] and B as [out, r].
    // Every value and product is exact in bf16 except A[0][1] = 0.1.
    let a = [1.0, 0.1, -2.0, 0.5, 0.25, 4.0, 0.0, -1.0];
    let b = [1.0, 0.5, -1.0, 2.0, 0.0, 0.25];
    let weights = adapter(1, &a, [2, 4], &b, [3, 2]);
    let lora =
        NldDraftLora::from_weights(&weights, &peft(2, 8.0), &[(dtype::BFLOAT16, 3, 4)]).unwrap();
    assert_eq!(lora.scale(), 4.0);

    let x_host = [1.0f32, 0.0, 2.0, -1.0, 0.5, 4.0, 0.0, 2.0];
    let y_host = [0.5f32, -1.0, 2.0, 1.0, 0.0, -0.25];
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&x_host, &[1, 2, 4]),
        dtype::BFLOAT16,
    );
    let y = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&y_host, &[1, 2, 3]),
        dtype::BFLOAT16,
    );
    let out = lora.apply(0, &x, &y);
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::BFLOAT16);

    // The stored A is the f32 tensor cast to bf16: 0.1 becomes bf16(0.1).
    let tenth = host_f32(&bf16(&[0.1]))[0];
    assert_ne!(tenth, 0.1);
    let mut a_cast = a;
    a_cast[1] = tenth;
    let mut want = Vec::new();
    for row in 0..2 {
        let xr = &x_host[row * 4..row * 4 + 4];
        let low: Vec<f32> = (0..2)
            .map(|r| (0..4).map(|i| xr[i] * a_cast[r * 4 + i]).sum())
            .collect();
        for o in 0..3 {
            let z: f32 = (0..2).map(|r| low[r] * b[o * 2 + r]).sum();
            want.push(y_host[row * 3 + o] + 4.0 * z);
        }
    }
    // Round the host result to bf16 the way the device does.
    let want = host_f32(&bf16(&want));
    assert_eq!(host_f32(&out), want);

    // An f32 output keeps f32, and the low-rank term still runs in x's dtype.
    let y32 = mlxcel_core::from_slice_f32(&y_host, &[1, 2, 3]);
    assert_eq!(
        mlxcel_core::array_dtype(&lora.apply(0, &x, &y32)),
        dtype::FLOAT32
    );
}

#[test]
fn adapter_refusals_name_what_is_wrong() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let a = [0.0f32; 8];
    let b = [0.0f32; 6];
    let layout = [(dtype::FLOAT32, 3, 4)];
    let good = adapter(1, &a, [2, 4], &b, [3, 2]);
    assert!(NldDraftLora::from_weights(&good, &peft(2, 8.0), &layout).is_ok());

    let err = |weights: &WeightMap, config: &PeftLoraConfig, layouts: &[(i32, i32, i32)]| {
        NldDraftLora::from_weights(weights, config, layouts)
            .err()
            .expect("refused")
    };
    // A missing key (the second layer has no tensors).
    let two = [(dtype::FLOAT32, 3, 4), (dtype::FLOAT32, 3, 4)];
    assert!(err(&good, &peft(2, 8.0), &two).contains("layers.1.self_attn.o_proj.lora_A.weight"));
    // Shapes inconsistent with r.
    assert!(err(&good, &peft(4, 8.0), &layout).contains("expected [4, 4] for r = 4"));
    let wide = [(dtype::FLOAT32, 5, 4)];
    assert!(err(&good, &peft(2, 8.0), &wide).contains("lora_B.weight has shape [3, 2]"));
    // Variants the draft forward does not implement.
    let mut config = peft(2, 8.0);
    config.use_rslora = true;
    assert!(err(&good, &config, &layout).contains("use_rslora"));
    let mut config = peft(2, 8.0);
    config.use_dora = true;
    assert!(err(&good, &config, &layout).contains("use_dora"));
    let mut config = peft(2, 8.0);
    config.target_modules = json!(["o_proj", "q_proj"]);
    assert!(err(&good, &config, &layout).contains("target_modules"));
    config.target_modules = json!("o_proj");
    assert!(NldDraftLora::from_weights(&good, &config, &layout).is_ok());
}

#[test]
fn a_missing_adapter_is_an_error_that_names_its_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let layout = [(dtype::FLOAT32, 8, 8)];
    let expected = "linear_spec_lora/adapter_model.safetensors";
    // No directory.
    let err = NldDraftLora::load(dir.path(), &layout).err().unwrap();
    assert!(
        err.contains(expected) && err.contains("directory is missing"),
        "{err}"
    );
    // A directory without the file.
    std::fs::create_dir(dir.path().join("linear_spec_lora")).unwrap();
    let err = NldDraftLora::load(dir.path(), &layout).err().unwrap();
    assert!(
        err.contains(expected) && err.contains("file is missing"),
        "{err}"
    );
    // The file without its config.
    std::fs::write(
        dir.path()
            .join("linear_spec_lora/adapter_model.safetensors"),
        b"",
    )
    .unwrap();
    let err = NldDraftLora::load(dir.path(), &layout).err().unwrap();
    assert!(
        err.contains(expected) && err.contains("adapter_config.json"),
        "{err}"
    );

    // A model that was not loaded from a directory cannot find one, and the
    // generation fails before any forward.
    let model = tiny_model();
    let err = model
        .generate_linear_speculative_streaming(&[1, 2], &NldGenerateOptions::default(), |_| true)
        .unwrap_err();
    assert!(err.contains(expected), "{err}");
}

/// The tiny model with a patterned draft LoRA (r = 2) installed.
fn tiny_model_with_lora(gain: f32) -> NemotronLabsDiffusionModel {
    let model = tiny_model();
    let a: Vec<f32> = host_f32(&patterned(&[2, 8], 5))
        .iter()
        .map(|v| v * gain)
        .collect();
    let b: Vec<f32> = host_f32(&patterned(&[8, 2], 9))
        .iter()
        .map(|v| v * gain)
        .collect();
    let weights = adapter(2, &a, [2, 8], &b, [8, 2]);
    let layouts = [(dtype::FLOAT32, 8, 8); 2];
    model.set_draft_lora(NldDraftLora::from_weights(&weights, &peft(2, 8.0), &layouts).unwrap());
    model
}

/// Greedy autoregressive tokens through the same fast causal forward, one
/// token per forward, with the top-1/top-2 logit margin of each step.
fn greedy_ar_with_margins(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    count: usize,
) -> (Vec<i32>, Vec<f32>) {
    let greedy = NldGenerateOptions::default();
    let mut caches = model.make_diffusion_caches();
    let mut input = prompt.to_vec();
    let (mut out, mut margins) = (Vec::new(), Vec::new());
    while out.len() < count {
        let ids = mlxcel_core::from_slice_i32(&input, &[1, input.len() as i32]);
        let hidden = model.hidden_append(&ids, &mut caches, NldAttention::Fast);
        let (token, margin) = super::tests::head_pick(model, &hidden, &greedy);
        out.push(token);
        margins.push(margin);
        input = vec![token];
    }
    (out, margins)
}

fn greedy_ar(model: &NemotronLabsDiffusionModel, prompt: &[i32], count: usize) -> Vec<i32> {
    greedy_ar_with_margins(model, prompt, count).0
}

#[test]
fn a_multi_token_fast_append_matches_one_token_per_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prompt = [1, 4, 9, 2];
    let (tokens, _) = greedy_ar_with_margins(&model, &prompt, 30);
    // Step logits, one token per forward.
    let mut caches = model.make_diffusion_caches();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, 4]);
    let _ = model.hidden_append(&ids, &mut caches, NldAttention::Fast);
    let mut stepwise = Vec::new();
    for &token in &tokens {
        let ids = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
        let hidden = model.hidden_append(&ids, &mut caches, NldAttention::Fast);
        stepwise.extend(host_f32(&model.project(&hidden)));
    }
    // The same tokens in windows of 8, 16 and 6 over the growing prefix, as
    // the verify forward appends them.
    let mut caches = model.make_diffusion_caches();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, 4]);
    let _ = model.hidden_append(&ids, &mut caches, NldAttention::Fast);
    let mut windowed = Vec::new();
    let mut rest = &tokens[..];
    for len in [8usize, 16, 6] {
        let (window, tail) = rest.split_at(len);
        rest = tail;
        let ids = mlxcel_core::from_slice_i32(window, &[1, len as i32]);
        let hidden = model.hidden_append(&ids, &mut caches, NldAttention::Fast);
        windowed.extend(host_f32(&model.project(&hidden)));
    }
    let diff = max_abs_diff(&stepwise, &windowed);
    assert!(
        diff < 1e-3,
        "windowed append differs from stepwise by {diff}"
    );
}

fn run_spec(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    options: &NldGenerateOptions,
) -> (Vec<i32>, super::NldGenerationStats, Vec<NldSpecRound>) {
    let mut tokens = Vec::new();
    let mut rounds = Vec::new();
    let stats = model
        .generate_linear_speculative_traced(
            prompt,
            options,
            |t| {
                tokens.push(t);
                true
            },
            |r| rounds.push(r.clone()),
        )
        .unwrap();
    (tokens, stats, rounds)
}

#[test]
fn the_draft_forward_adds_the_lora_and_nothing_else_sees_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model_with_lora(1.0);
    let lora = model.draft_lora().unwrap();
    let prefix = mlxcel_core::from_slice_i32(&[1, 7, 9], &[1, 3]);
    let block = mlxcel_core::from_slice_i32(&[6, TINY_MASK, TINY_MASK, TINY_MASK], &[1, 4]);
    let mut caches = model.make_diffusion_caches();
    let _ = model.hidden_append(&prefix, &mut caches, NldAttention::Fast);
    let plain = host_f32(&model.hidden_readonly(&block, &caches, NldAttention::Fast));
    let draft = host_f32(&model.hidden_draft(&block, &caches, lora));
    assert!(max_abs_diff(&plain, &draft) > 1e-3);
    assert!(caches.iter().all(|c| c.offset == 3));
    // The plain forwards are those of a model without the adapter.
    let bare = tiny_model();
    let mut bare_caches = bare.make_diffusion_caches();
    let _ = bare.hidden_append(&prefix, &mut bare_caches, NldAttention::Fast);
    let bare_plain = host_f32(&bare.hidden_readonly(&block, &bare_caches, NldAttention::Fast));
    assert_eq!(plain, bare_plain);
    // A zero adapter drafts exactly the plain bidirectional forward.
    let zero = tiny_model_with_lora(0.0);
    let mut zero_caches = zero.make_diffusion_caches();
    let _ = zero.hidden_append(&prefix, &mut zero_caches, NldAttention::Fast);
    let zero_draft = host_f32(&zero.hidden_draft(&block, &zero_caches, zero.draft_lora().unwrap()));
    assert_eq!(zero_draft, plain);
}

#[test]
fn trimming_a_verified_window_restores_the_accepted_offset() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prefix = mlxcel_core::from_slice_i32(&[1, 7, 9, 2, 5], &[1, 5]);
    let window = mlxcel_core::from_slice_i32(&[6, 8, 4, 12], &[1, 4]);
    let mut caches = model.make_diffusion_caches();
    let _ = model.hidden_append(&prefix, &mut caches, NldAttention::Fast);
    let offset_before = caches[0].offset;
    let _ = model.hidden_append(&window, &mut caches, NldAttention::Fast);
    assert!(caches.iter().all(|c| c.offset == offset_before + 4));
    let accepted = 2;
    for cache in caches.iter_mut() {
        assert_eq!(cache.trim(4 - accepted), 4 - accepted);
    }
    assert!(caches.iter().all(|c| c.offset == offset_before + accepted));

    // The trimmed caches continue like ones that only ever saw the
    // accepted positions.
    let mut clean = model.make_diffusion_caches();
    let _ = model.hidden_append(&prefix, &mut clean, NldAttention::Fast);
    let kept = mlxcel_core::from_slice_i32(&[6, 8], &[1, 2]);
    let _ = model.hidden_append(&kept, &mut clean, NldAttention::Fast);
    let next = mlxcel_core::from_slice_i32(&[11, 13], &[1, 2]);
    let after_trim = host_f32(&model.hidden_append(&next, &mut caches, NldAttention::Fast));
    let after_clean = host_f32(&model.hidden_append(&next, &mut clean, NldAttention::Fast));
    assert!(max_abs_diff(&after_trim, &after_clean) < 1e-5);
}

#[test]
fn greedy_self_speculative_output_is_greedy_autoregressive_output() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prompt = [1, 4, 9, 2];
    for gain in [0.0, 1.0, 3.0] {
        let model = tiny_model_with_lora(gain);
        let (want, margins) = greedy_ar_with_margins(&model, &prompt, 40);
        // The tiny model's logits are close together; a windowed forward can
        // round a near-tie the other way, so compare up to the first one.
        let stable = margins.iter().position(|&m| m < 1e-3).unwrap_or(40);
        assert!(stable >= 20, "first near-tie at {stable}: {margins:?}");
        for budget in [1usize, 2, 9, 40] {
            let opts = NldGenerateOptions {
                max_new_tokens: budget,
                ..NldGenerateOptions::default()
            };
            let (tokens, stats, rounds) = run_spec(&model, &prompt, &opts);
            let compared = budget.min(stable);
            assert_eq!(
                tokens[..compared],
                want[..compared],
                "gain {gain} budget {budget} margins {margins:?}"
            );
            assert_eq!(stats.finish_reason, NldFinishReason::Length);
            assert_eq!(stats.generated_tokens, budget);
            assert_eq!(stats.spec_rounds, rounds.len());
            assert_eq!(stats.verify_forwards, rounds.len());
            assert_eq!(stats.accepted_tokens, budget - 1);
            assert_eq!(stats.denoising_steps, 0);
            let mut total = 1;
            let mut window = 8;
            for round in &rounds {
                // The window is the adaptive one, cut to the budget.
                assert_eq!(round.window, window.min(budget - total));
                assert_eq!(round.draft_canvas.len(), round.window);
                assert_eq!(round.verify_tokens.len(), round.window);
                assert_eq!(
                    round.accepted,
                    accept_length(&round.verify_tokens, &round.draft_canvas, budget - total)
                );
                window = next_draft_window(window, round.accepted, round.window, 8, 32);
                total += round.accepted;
            }
            assert_eq!(total, budget);
            let drafted = rounds.iter().filter(|r| r.window > 1).count();
            assert_eq!(stats.draft_forwards, drafted);
        }
        // A block length below the base window caps the window.
        let opts = NldGenerateOptions {
            max_new_tokens: 20,
            block_length: 4,
            ..NldGenerateOptions::default()
        };
        let (tokens, _, rounds) = run_spec(&model, &prompt, &opts);
        assert_eq!(tokens[..20.min(stable)], want[..20.min(stable)]);
        assert!(rounds.iter().all(|r| r.window <= 4));
    }
}

#[test]
fn self_speculative_stops_at_eos_cancel_and_the_callback() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model_with_lora(1.0);
    let prompt = [1, 4, 9, 2];
    let want = greedy_ar(&model, &prompt, 12);
    let base = NldGenerateOptions {
        max_new_tokens: 12,
        ..NldGenerateOptions::default()
    };

    // EOS ends the run and is not emitted, wherever it falls.
    for stop_at in [0usize, 1, 5] {
        let eos = want[stop_at];
        let first = want.iter().position(|&t| t == eos).unwrap();
        let opts = NldGenerateOptions {
            extra_eos_token_ids: vec![eos],
            ..base.clone()
        };
        let (tokens, stats, _) = run_spec(&model, &prompt, &opts);
        assert_eq!(tokens, want[..first], "eos at {stop_at}");
        assert_eq!(stats.finish_reason, NldFinishReason::Stop);
        assert_eq!(stats.generated_tokens, first);
    }

    // A zero budget does nothing.
    let none = NldGenerateOptions {
        max_new_tokens: 0,
        ..base.clone()
    };
    let (tokens, stats, rounds) = run_spec(&model, &prompt, &none);
    assert!(tokens.is_empty() && rounds.is_empty());
    assert_eq!(stats.generated_tokens, 0);

    // The cancel flag is polled once per round.
    let cancel = Arc::new(AtomicBool::new(false));
    let opts = NldGenerateOptions {
        cancel: Some(cancel.clone()),
        ..base.clone()
    };
    let mut seen = 0;
    let mut rounds = 0;
    let stats = model
        .generate_linear_speculative_traced(
            &prompt,
            &opts,
            |_| {
                seen += 1;
                true
            },
            |_| {
                rounds += 1;
                cancel.store(true, Ordering::Relaxed);
            },
        )
        .unwrap();
    assert_eq!(rounds, 1);
    assert_eq!(stats.finish_reason, NldFinishReason::Aborted);
    assert_eq!(seen, stats.generated_tokens);
    assert!(seen < 12);

    // The callback stops it.
    let mut seen = 0;
    let stats = model
        .generate_linear_speculative_streaming(&prompt, &base, |_| {
            seen += 1;
            seen < 2
        })
        .unwrap();
    assert_eq!(stats.finish_reason, NldFinishReason::Aborted);
    assert_eq!(seen, 2);

    // Input validation matches the block engine's.
    assert!(
        model
            .generate_linear_speculative_streaming(&[], &base, |_| true)
            .is_err()
    );
    assert!(
        model
            .generate_linear_speculative_streaming(&[99], &base, |_| true)
            .is_err()
    );
    let zero_block = NldGenerateOptions {
        block_length: 0,
        ..base
    };
    assert!(
        model
            .generate_linear_speculative_streaming(&prompt, &zero_block, |_| true)
            .is_err()
    );
}

#[test]
fn linear_speculative_is_a_generation_mode() {
    assert_eq!(
        NldGenerationMode::parse("linear_speculative"),
        Ok(NldGenerationMode::LinearSpeculative)
    );
    for mode in [
        NldGenerationMode::Ar,
        NldGenerationMode::Diffusion,
        NldGenerationMode::LinearSpeculative,
    ] {
        assert_eq!(NldGenerationMode::parse(mode.name()), Ok(mode));
    }
}

#[test]
fn the_fast_prefill_is_chunked_above_its_bound_and_keeps_the_result() {
    use super::generate::prefill_chunk_len;
    use super::{FAST_PREFILL_CHUNK, PREFILL_CHUNK};
    assert_eq!(prefill_chunk_len(NldAttention::Eager), PREFILL_CHUNK);
    assert_eq!(prefill_chunk_len(NldAttention::Fast), FAST_PREFILL_CHUNK);
    // Every parity-test prompt stays a single pass.
    const { assert!(FAST_PREFILL_CHUNK >= 700) };

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let len = FAST_PREFILL_CHUNK + 52;
    let prompt: Vec<i32> = (0..len).map(|i| 4 + (i as i32 * 7) % 11).collect();

    let mut chunked_caches = model.make_diffusion_caches();
    let chunked = model.prefill(&prompt, &mut chunked_caches, NldAttention::Fast);
    assert!(chunked_caches.iter().all(|c| c.offset == len as i32));

    let mut single_caches = model.make_diffusion_caches();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, len as i32]);
    let single = model.hidden_append(&ids, &mut single_caches, NldAttention::Fast);

    let hidden = 8;
    let chunked = host_f32(&chunked);
    let single = host_f32(&single);
    let last_chunked = &chunked[chunked.len() - hidden..];
    let last_single = &single[single.len() - hidden..];
    assert!(max_abs_diff(last_chunked, last_single) < 1e-3);
}

#[test]
fn the_draft_lora_error_names_the_adapter_file() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Not loaded from a checkpoint directory.
    let model = tiny_model();
    let err = model.draft_lora().err().unwrap();
    assert!(
        err.contains("linear_spec_lora/adapter_model.safetensors"),
        "{err}"
    );

    // A checkpoint directory without the adapter; the failure is cached.
    let dir = tempfile::tempdir().unwrap();
    let mut model = tiny_model();
    model.model_dir = Some(dir.path().to_path_buf());
    let err = model.draft_lora().err().unwrap();
    assert!(err.contains("adapter_model.safetensors"), "{err}");
    assert!(err.contains("missing"), "{err}");
    assert_eq!(model.draft_lora().err().unwrap(), err);
}

#[test]
fn the_lora_config_rejects_unusable_rank_and_alpha() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let layouts = [(dtype::BFLOAT16, 3, 4)];
    let weights = WeightMap::new();
    let load = |r: usize, alpha: f32| {
        // Built directly: JSON cannot carry NaN or infinity.
        let config = PeftLoraConfig {
            r,
            lora_alpha: alpha,
            ..peft(1, 1.0)
        };
        NldDraftLora::from_weights(&weights, &config, &layouts)
    };
    assert!(load(0, 8.0).err().unwrap().contains("r must be positive"));
    assert!(load(usize::MAX, 8.0).err().unwrap().contains("32 bits"));
    for alpha in [f32::NAN, f32::INFINITY, 0.0, -2.0] {
        let err = load(2, alpha).err().unwrap();
        assert!(err.contains("lora_alpha"), "alpha {alpha}: {err}");
    }
    // A valid config passes validation and fails only on the missing tensors.
    assert!(load(2, 8.0).err().unwrap().contains("no tensor"));
}
