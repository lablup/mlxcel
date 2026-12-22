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

//! Byte-exact goldens of the Gemma 3n emitter (#4234).
//!
//! The KV donor rule, the per-layer-embedding input head and the per-layer
//! gate are shared with the dense attention core. These goldens were frozen
//! from the emitter before that extraction, so any change to the op order or
//! the BF16 rounding boundaries of the four Gemma 3n graphs fails here.

use super::super::builder::Precision;
use super::super::gemma3n_decode::{emit_gemma3n_decode_ragged_with, emit_gemma3n_decode_with};
use super::tests::tiny;
use super::{emit_gemma3n_prefill_embeddings_ple_with, emit_gemma3n_prefill_with};

/// The precision the runtime compiles Gemma 3n with. The emitter ignores it
/// (its BF16 boundaries are local), and passing it explicitly keeps
/// `precision_from_env` out of the goldens.
const PRECISION: Precision = Precision::Bf16;

/// `(file name, committed golden, emitted graph)` for the four graph kinds.
fn graphs() -> [(&'static str, &'static str, String); 4] {
    let c = tiny();
    [
        (
            "prefill.mlir",
            include_str!("../../assets/gemma3n-tiny/prefill.mlir"),
            emit_gemma3n_prefill_with(&c, true, PRECISION),
        ),
        (
            "prefill_embeddings_ple.mlir",
            include_str!("../../assets/gemma3n-tiny/prefill_embeddings_ple.mlir"),
            emit_gemma3n_prefill_embeddings_ple_with(&c, true, PRECISION),
        ),
        (
            "decode.mlir",
            include_str!("../../assets/gemma3n-tiny/decode.mlir"),
            emit_gemma3n_decode_with(&c, true, PRECISION),
        ),
        (
            "decode_ragged_logits_b4.mlir",
            include_str!("../../assets/gemma3n-tiny/decode_ragged_logits_b4.mlir"),
            emit_gemma3n_decode_ragged_with(&c, 4, false, PRECISION),
        ),
    ]
}

#[test]
fn tiny_graphs_reproduce_the_frozen_goldens() {
    for (name, golden, emitted) in graphs() {
        assert!(
            emitted == golden,
            "gemma3n-tiny/{name} no longer re-emits its golden"
        );
    }
}

/// Author the goldens. A no-op unless `MLXCEL_FREEZE_GEMMA3N=1`; ordinary
/// runs never write the tree.
#[test]
fn freeze_gemma3n_goldens() {
    if std::env::var("MLXCEL_FREEZE_GEMMA3N").as_deref() != Ok("1") {
        return;
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/gemma3n-tiny");
    for (name, _, emitted) in graphs() {
        let path = root.join(name);
        std::fs::write(&path, emitted).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        eprintln!("froze {}", path.display());
    }
}
