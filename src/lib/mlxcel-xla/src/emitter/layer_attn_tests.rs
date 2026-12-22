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

//! The per-layer attention table (#4199): uniform families synthesize
//! identical rows from the config's globals, and Gemma 4 stores one.

use super::*;
use crate::emitter::emit_decode_batched;
use crate::weights::weight_specs;

const GEMMA4: &str = include_str!("../../assets/gemma4/config.json");
const GEMMA3: &str = r#"{"model_type":"gemma3_text","hidden_size":8,"num_attention_heads":2,
    "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"num_hidden_layers":6,
    "rms_norm_eps":1e-6,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,
    "sliding_window":4,"sliding_window_pattern":3,"query_pre_attn_scalar":4,"vocab_size":12}"#;

fn gemma4() -> Config {
    Config::from_json_str(GEMMA4).unwrap_or_else(|e| panic!("gemma4 fixture parses: {e}"))
}

/// A uniform family stores no table. Every layer gets the row the global
/// fields describe, and the cache keeps its `[n_kv, head_dim]` rows, so the
/// shared core emits the graph it emitted before the table existed.
#[test]
fn uniform_family_rows_come_from_the_globals() {
    let c = Config::llama_3_2_1b();
    assert!(c.layer_attn_table.is_none());
    let table = c.attn_table();
    assert_eq!(table.len(), c.n_layers);
    let expected = LayerAttn {
        kind: AttnKind::Full,
        window: None,
        head_dim: c.head_dim,
        n_kv: c.n_kv,
        k_eq_v: false,
        rope: Some(RopeTableId::Global),
        rotary_width: c.rotary_width(),
        kv_source: None,
    };
    for (li, row) in table.iter().enumerate() {
        assert_eq!(*row, expected, "layer {li}");
        assert_eq!(c.kv_row_dims(li), (c.n_kv, c.head_dim));
        assert_eq!(c.layer_group(li), c.group());
    }
    assert_eq!((c.cache_heads(), c.cache_dim()), (c.n_kv, c.head_dim));
    assert_eq!(c.rope_table_width(RopeTableId::Global), c.rotary_width());
    c.validate_layer_attn().expect("no table, nothing to check");
}

/// A uniform sliding family (Gemma 3) still differs per layer in kind and
/// RoPE table, and the synthesized rows say so.
#[test]
fn uniform_sliding_family_rows_follow_the_schedule() {
    let c = Config::from_json_str(GEMMA3).expect("gemma3 parses");
    assert!(c.layer_attn_table.is_none());
    for li in 0..c.n_layers {
        let row = c.layer_attn(li);
        let sliding = c.is_sliding_layer(li);
        assert_eq!(row.kind == AttnKind::Sliding, sliding, "layer {li}");
        assert_eq!(row.window, sliding.then_some(4), "layer {li}");
        let table = if sliding {
            RopeTableId::Local
        } else {
            RopeTableId::Global
        };
        assert_eq!(row.rope, Some(table), "layer {li}");
        assert_eq!((row.head_dim, row.n_kv), (c.head_dim, c.n_kv));
    }
    assert!(c.attn_table().iter().any(|r| r.kind == AttnKind::Sliding));
    assert!(c.attn_table().iter().any(|r| r.kind == AttnKind::Full));
}

/// Gemma 4 stores a table: sliding layers with 4-wide heads on the local
/// table, full layers with 8-wide K=V heads on the proportional table.
#[test]
fn gemma4_table_alternates_sliding_and_full_rows() {
    let c = gemma4();
    let sliding = LayerAttn {
        kind: AttnKind::Sliding,
        window: Some(4),
        head_dim: 4,
        n_kv: 2,
        k_eq_v: false,
        rope: Some(RopeTableId::Local),
        rotary_width: 4,
        kv_source: None,
    };
    let full = LayerAttn {
        kind: AttnKind::Full,
        window: None,
        head_dim: 8,
        n_kv: 1,
        k_eq_v: true,
        rope: Some(RopeTableId::Global),
        rotary_width: 8,
        kv_source: None,
    };
    assert_eq!(c.attn_table(), vec![sliding, full, sliding, full]);
    assert_eq!(c.layer_attn_table.as_deref(), Some(&c.attn_table()[..]));

    // One cache row holds the widest layer's flattened K (or V).
    assert_eq!((c.cache_heads(), c.cache_dim()), (1, 8));
    assert_eq!(c.kv_row_dims(0), (1, 8));
    assert_eq!(c.kv_row_dims(1), (1, 8));
    assert_eq!((c.layer_group(0), c.layer_group(1)), (1, 2));
    assert_eq!(c.rope_table_width(RopeTableId::Local), 4);
    assert_eq!(c.rope_table_width(RopeTableId::Global), 8);
    assert_eq!(c.rope_table_head_dim(RopeTableId::Global), 8);
    assert!(c.is_sliding_layer(0) && !c.is_sliding_layer(1));
    assert!(c.local_rope_layer(2) && !c.local_rope_layer(3));
    assert!(!c.supports_packed_quant());
}

/// The cache row is the widest `n_kv * head_dim`, and a narrower layer uses
/// its own prefix of it.
#[test]
fn a_narrower_layer_uses_a_prefix_of_the_cache_row() {
    let mut c = gemma4();
    let table = c.layer_attn_table.as_mut().expect("stored table");
    table[0].n_kv = 1;
    table[2].n_kv = 1;
    c.validate_layer_attn().expect("still a valid table");
    assert_eq!(c.cache_dim(), 8);
    assert_eq!(c.kv_row_dims(0), (1, 4));
    assert_eq!(c.kv_row_dims(1), (1, 8));
}

/// The loader reads no `v_proj` on a K=V layer and one layer scalar per
/// layer, in the order the graph declares them.
#[test]
fn gemma4_weight_list_follows_the_table() {
    let c = gemma4();
    let names: Vec<String> = weight_specs(&c)
        .iter()
        .map(|spec| format!("{spec:?}"))
        .collect();
    let has = |needle: &str| names.iter().any(|name| name.contains(needle));
    assert!(has("layers.0.self_attn.v_proj.weight"));
    assert!(!has("layers.1.self_attn.v_proj.weight"));
    assert!(has("layers.2.self_attn.v_proj.weight"));
    assert!(!has("layers.3.self_attn.v_proj.weight"));
    for li in 0..4 {
        assert!(has(&format!("layers.{li}.layer_scalar")), "layer {li}");
        assert!(has(&format!("layers.{li}.self_attn.k_proj.weight")));
    }
}

#[test]
fn malformed_tables_are_refused_by_layer() {
    let base = gemma4();
    let broken = |edit: &dyn Fn(&mut Vec<LayerAttn>)| {
        let mut c = base.clone();
        edit(c.layer_attn_table.as_mut().expect("stored table"));
        c.validate_layer_attn().expect_err("refused")
    };
    assert!(broken(&|t| t.truncate(3)).contains("3 rows for 4 layers"));
    assert!(broken(&|t| t[1].n_kv = 0).contains("layer 1"));
    // An oversized or overflowing head size fails closed instead of wrapping
    // the cache width.
    assert!(broken(&|t| t[2].head_dim = 1 << 62).contains("layer 2: head size"));
    assert!(broken(&|t| t[0].head_dim = MAX_LAYER_HEAD_DIM + 2).contains("out of range"));
    assert!(broken(&|t| t[0].rotary_width = 6).contains("layer 0"));
    assert!(broken(&|t| t[0].window = None).contains("layer 0"));
    assert!(broken(&|t| t[2].window = Some(8)).contains("layer 2"));
    // Two layers on one RoPE table must rotate the same width.
    assert!(broken(&|t| t[3].rotary_width = 4).contains("RoPE table"));
    // A K/V donor is an earlier layer of the same shape that owns its K/V.
    assert!(broken(&|t| t[3].kv_source = Some(2)).contains("layer 3 shares K/V"));
    assert!(broken(&|t| t[1].kv_source = Some(3)).contains("layer 1 shares K/V"));
    let mut shared = base.clone();
    shared.layer_attn_table.as_mut().expect("stored table")[3].kv_source = Some(1);
    // A valid donor still fails closed until the graphs read it (#4234).
    let err = shared
        .validate_layer_attn()
        .expect_err("K/V sharing is not emitted yet");
    assert!(err.contains("#4234"), "{err}");
}

/// The superseded uniform-B graph inlines one head shape for every layer.
#[test]
fn uniform_batched_decode_refuses_a_stored_table() {
    let err = emit_decode_batched(&gemma4(), 2, false).expect_err("refused");
    assert!(err.contains("per-layer attention shapes"), "{err}");
}
