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

//! Gates for the `d1_*` config parsing.

use serde_json::{Value, json};

use super::{D1Config, DEFAULT_SET_SIZE, DEFAULT_VISION_MAX_PIXELS};

fn set() -> Value {
    json!({"d1_attention": "set"})
}

#[test]
fn absent_keys_take_the_reference_defaults() {
    let config = D1Config::from_config(&set()).expect("a set checkpoint");
    assert_eq!(config.set_size, DEFAULT_SET_SIZE);
    assert_eq!(config.codes, 1);
    assert!(!config.numbers);
    assert_eq!(config.vision_max_pixels, DEFAULT_VISION_MAX_PIXELS);
    assert_eq!(config.box_edges, "median");
    assert_eq!(config.prompt, 1);
}

#[test]
fn null_keys_take_the_reference_defaults() {
    let config = D1Config::from_config(&json!({
        "d1_attention": "set",
        "d1_set_size": null,
        "d1_codes": null,
        "d1_numbers": null,
        "d1_vision_max_pixels": null,
        "d1_box_edges": null,
        "d1_prompt": null,
    }))
    .expect("null d1 keys are absent");
    assert_eq!(config.set_size, DEFAULT_SET_SIZE);
    assert_eq!(config.codes, 1);
    assert_eq!(config.box_edges, "median");
}

#[test]
fn the_published_d1_2b_keys_parse() {
    // The values `LiquidAI/d1-2B` and `LiquidAI/d1-Omni-2B` record.
    let config = D1Config::from_config(&json!({
        "d1_attention": "set",
        "d1_set_size": 16,
        "d1_codes": 2,
        "d1_numbers": true,
        "d1_vision_max_pixels": 1_638_400,
    }))
    .expect("published keys");
    assert_eq!(config.set_size, 16);
    assert_eq!(config.codes, 2);
    assert!(config.numbers);
    assert_eq!(config.vision_max_pixels, 1_638_400);
    assert_eq!(config.prompt, 1);
}

#[test]
fn causal_and_absent_attention_are_refused() {
    for config in [
        json!({"d1_attention": "causal"}),
        json!({"d1_attention": "state"}),
        json!({}),
        json!({"d1_attention": null}),
    ] {
        let error = D1Config::from_config(&config).expect_err("not a set checkpoint");
        assert!(error.contains("d1_attention"), "{error}");
        assert!(error.contains("set"), "{error}");
    }
}

#[test]
fn out_of_range_set_size_is_refused_with_the_value() {
    for value in [json!(1), json!(0), json!(129), json!(4.5), json!("4")] {
        let error = D1Config::from_config(&json!({
            "d1_attention": "set",
            "d1_set_size": value.clone()
        }))
        .expect_err("invalid set size");
        assert!(error.contains("d1_set_size"), "{error}");
        assert!(error.contains(&value.to_string()), "{error}");
    }
}

#[test]
fn codes_prompt_and_box_edges_are_validated() {
    for (key, value) in [
        ("d1_codes", json!(3)),
        ("d1_codes", json!(0)),
        ("d1_prompt", json!(3)),
        ("d1_prompt", json!(0)),
        ("d1_box_edges", json!("mode")),
    ] {
        let mut config = set();
        config[key] = value.clone();
        let error = D1Config::from_config(&config).expect_err("invalid key");
        assert!(error.contains(key), "{error} {value}");
    }
}
