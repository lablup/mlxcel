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

fn plain_yarn(factor: f32, original_ctx: f32) -> YarnTableParams {
    YarnTableParams {
        factor,
        original_ctx,
        beta_fast: 32.0,
        beta_slow: 1.0,
        truncate: true,
        ext_factor: 1.0,
    }
}

/// The band edges of the OLMo 3.1 geometry (head_dim 128, theta 5e5, factor 8,
/// original context 8192): pairs below `low` keep their unscaled divisor, pairs
/// above `high` are fully interpolated, and the values match transformers 5.12
/// `_compute_yarn_parameters` (`inv_freq[0] = 1`, `inv_freq[63] =
/// 3.0689...e-7`).
#[test]
fn yarn_divisors_extrapolate_below_and_interpolate_above_the_band() {
    let dims = 128;
    let base = 500_000.0f32;
    let params = plain_yarn(8.0, 8192.0);
    let divisors = yarn_divisors(dims, base, &params);
    assert_eq!(divisors.len(), 64);
    assert_eq!(divisors[0], 1.0, "pair 0 extrapolates: base^0");
    let last = 63usize;
    let unscaled = base.powf((2 * last) as f32 / dims as f32);
    let interpolated = 8.0 * unscaled;
    assert!(
        ((divisors[last] - interpolated) / interpolated).abs() < 1e-6,
        "the last pair interpolates"
    );
    let hf_last = 3.068_925_877_869_333e-7_f64;
    assert!(((1.0 / divisors[last] as f64) - hf_last).abs() / hf_last < 1e-6);
}

/// `ext_factor = 0` interpolates every pair, a linear scale spelled as a table.
#[test]
fn yarn_zero_extrapolation_mix_is_a_linear_scale() {
    let params = YarnTableParams {
        ext_factor: 0.0,
        ..plain_yarn(4.0, 4096.0)
    };
    for (i, divisor) in yarn_divisors(64, 10_000.0, &params).into_iter().enumerate() {
        let interpolated = 4.0 * 10_000.0f32.powf((2 * i) as f32 / 64.0);
        assert!(((divisor - interpolated) / interpolated).abs() < 1e-6);
    }
}

/// transformers' attention factor: a declared value wins, both mscales give
/// their ratio, anything else is `0.1 ln(factor) + 1`.
#[test]
fn transformers_attention_factor_follows_the_hf_resolution_order() {
    assert_eq!(
        transformers_yarn_attention_factor(8.0, Some(1.2079442), None, None),
        1.2079442
    );
    assert_eq!(
        transformers_yarn_attention_factor(40.0, None, Some(0.707), Some(0.707)),
        1.0
    );
    let default = 0.1 * 8.0f32.ln() + 1.0;
    assert_eq!(
        transformers_yarn_attention_factor(8.0, None, None, None),
        default
    );
    assert_eq!(
        transformers_yarn_attention_factor(8.0, None, Some(2.0), None),
        default,
        "a lone mscale is ignored, as in transformers"
    );
    assert_eq!(
        transformers_yarn_attention_factor(1.0, None, None, None),
        1.0
    );
}

/// LongRoPE: `factor[i] * base^(2i/d)` and the default scale
/// `sqrt(1 + ln(M/L) / ln(L))` (Phi-3.5-mini: M = 131072, L = 4096 gives
/// transformers' 1.1902380714238083).
#[test]
fn longrope_divisors_and_default_scale() {
    let divisors = longrope_divisors(&[1.0, 2.0, 4.0], 6, 10_000.0);
    assert_eq!(divisors.len(), 3);
    assert_eq!(divisors[0], 1.0);
    assert_eq!(divisors[1], 2.0 * 10_000.0f64.powf(2.0 / 6.0));
    assert_eq!(divisors[2], 4.0 * 10_000.0f64.powf(4.0 / 6.0));

    assert_eq!(longrope_default_scale(131_072, 4096), 1.1902380714238083);
    assert_eq!(longrope_default_scale(4096, 4096), 1.0);
    assert_eq!(longrope_default_scale(16, 1), 1.0);
}
