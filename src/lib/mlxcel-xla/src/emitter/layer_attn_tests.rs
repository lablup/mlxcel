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
    // A K=V layer aliases its own key projection, which a shared layer lacks.
    assert!(broken(&|t| t[3].kv_source = Some(1)).contains("alias"));
}

/// A layer that reads an earlier layer's K/V (#4234) owns no cache slab: the
/// slab axis counts the layers that write one, and the shared layer maps to
/// its donor's slab.
#[test]
fn a_kv_shared_layer_reads_its_donors_slab() {
    let mut c = gemma4();
    {
        let table = c.layer_attn_table.as_mut().expect("stored table");
        // Layer 2 (sliding) reads layer 0; a K=V row cannot share, so the
        // full layers keep their own K/V.
        table[2].kv_source = Some(0);
    }
    c.validate_layer_attn().expect("a valid donor");
    assert_eq!(c.kv_source(2), Some(0));
    assert_eq!(c.attn_layer_count(), 3);
    assert_eq!(
        (0..4).map(|li| c.attn_layer_index(li)).collect::<Vec<_>>(),
        [Some(0), Some(1), Some(0), Some(2)]
    );
    let names: Vec<String> = weight_specs(&c)
        .iter()
        .map(|spec| spec.tensor_name().to_string())
        .collect();
    let has = |needle: &str| names.iter().any(|name| name.ends_with(needle));
    assert!(has("layers.0.self_attn.k_proj.weight"));
    assert!(!has("layers.2.self_attn.k_proj.weight"));
    assert!(!has("layers.2.self_attn.v_proj.weight"));
    assert!(!has("layers.2.self_attn.k_norm.weight"));
    assert!(has("layers.2.self_attn.q_proj.weight"));
    assert!(has("layers.3.self_attn.k_proj.weight"));
}

/// A uniform family has no shared layer and one MLP width.
#[test]
fn uniform_family_owns_every_slab_and_one_mlp_width() {
    let c = Config::llama_3_2_1b();
    assert_eq!(c.attn_layer_count(), c.n_layers);
    for li in 0..c.n_layers {
        assert_eq!(c.kv_source(li), None);
        assert_eq!(c.attn_layer_index(li), Some(li));
        assert_eq!(c.layer_inter(li), c.inter);
    }
    c.validate_layer_extras().expect("nothing to check");
}

#[test]
fn malformed_layer_extras_are_refused() {
    let mut widths = gemma4();
    widths.layer_mlp_widths = Some(vec![16, 16, 32]);
    assert!(
        widths
            .validate_layer_extras()
            .expect_err("refused")
            .contains("3 entries for 4 layers")
    );
    widths.layer_mlp_widths = Some(vec![16, 0, 32, 32]);
    assert!(
        widths
            .validate_layer_extras()
            .expect_err("refused")
            .contains("layer 1")
    );
    let mut ple = gemma4();
    ple.per_layer_input = Some(crate::emitter::ple::PerLayerInput {
        width: 1 << 30,
        vocab: 12,
    });
    assert!(
        ple.validate_layer_extras()
            .expect_err("refused")
            .contains("out of range")
    );
}

/// The superseded uniform-B graph inlines one head shape for every layer.
#[test]
fn uniform_batched_decode_refuses_a_stored_table() {
    let err = emit_decode_batched(&gemma4(), 2, false).expect_err("refused");
    assert!(err.contains("per-layer attention shapes"), "{err}");
}

/// Matching head shapes are not enough: the donor's slab holds keys rotated
/// by its RoPE table and selected under its attention kind.
#[test]
fn a_donor_of_another_kind_or_rope_table_is_refused() {
    let mut base = gemma4();
    {
        let table = base.layer_attn_table.as_mut().expect("stored table");
        let sliding = table[0];
        table.fill(sliding);
        table[2].kv_source = Some(0);
    }
    base.validate_layer_attn().expect("a matching donor");

    let mut kind = base.clone();
    let row = &mut kind.layer_attn_table.as_mut().expect("stored table")[2];
    (row.kind, row.window) = (AttnKind::Full, None);
    let err = kind.validate_layer_attn().expect_err("refused");
    assert!(err.contains("layer 2 shares K/V with layer 0"), "{err}");

    for rope in [None, Some(RopeTableId::Global)] {
        let mut c = base.clone();
        c.layer_attn_table.as_mut().expect("stored table")[2].rope = rope;
        let err = c.validate_layer_attn().expect_err("refused");
        assert!(err.contains("layer 2 shares K/V with layer 0"), "{err}");
    }
}

/// Every embeddings entry, the diagnostic one included, refuses a config with
/// per-layer input embeddings by name: it receives no token ids.
#[test]
fn embeddings_prefill_entries_refuse_per_layer_inputs() {
    use crate::emitter::{
        Precision, emit_prefill_embeddings_deepstack_diagnostics_with,
        emit_prefill_embeddings_deepstack_with, emit_prefill_embeddings_with,
    };

    let mut c = gemma4();
    c.per_layer_input = Some(crate::emitter::ple::PerLayerInput {
        width: 4,
        vocab: 12,
    });
    for err in [
        emit_prefill_embeddings_with(&c, false, Precision::F32),
        emit_prefill_embeddings_deepstack_with(&c, false, Precision::F32),
        emit_prefill_embeddings_deepstack_diagnostics_with(&c, Precision::F32),
    ] {
        let err = err.expect_err("refused");
        assert!(err.contains("per-layer input embeddings"), "{err}");
    }
}

/// Zero query heads group over any KV head count, and a rotating row needs a
/// nonzero width; a NoPE row builds no RoPE table and may keep any width
/// (issue #4244).
#[test]
fn zero_query_heads_and_zero_rotary_widths_are_refused() {
    let mut c = gemma4();
    c.n_q = 0;
    let error = c.validate_layer_attn().expect_err("no query heads");
    assert!(error.contains("num_attention_heads 0"), "{error}");

    let mut c = gemma4();
    for row in c.layer_attn_table.as_mut().expect("stored table") {
        row.rotary_width = 0;
    }
    let error = c.validate_layer_attn().expect_err("zero rotary width");
    assert!(error.contains("layer 0: RoPE rotates 0"), "{error}");

    for row in c.layer_attn_table.as_mut().expect("stored table") {
        row.rope = None;
    }
    c.validate_layer_attn().expect("NoPE rows keep any width");
    let llama4 = include_str!("../../assets/llama4-tiny/config.json");
    Config::from_json_str(llama4).expect("the Llama 4 table validates");
}
