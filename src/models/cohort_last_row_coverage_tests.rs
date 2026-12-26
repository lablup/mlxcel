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

//! Source roster for the cohort prefill projection (#4477).
//!
//! A batched prefill samples one position per row. This test lists every
//! `LanguageModel` implementation whose `supports_batched_prefill` can return
//! true, with where its rows' state lives, because that decides how the
//! positions reach it. A family that never sees them still answers correctly
//! (`Engine::prefill_cohort` selects the rows from its logits), but projects
//! every prompt position first, which no output test notices.

use std::path::Path;

use super::batched_decode_coverage_tests::{literal_false, method_body};
use super::last_row_logits_coverage_tests::language_model_impls;

/// How the positions of a cohort reach an implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StatePath {
    /// State in the pool's KV caches or in the model: the positions arrive
    /// through `forward_batched_last_rows`.
    Hook,
    /// Scheduler-owned layer state: they arrive in the request of
    /// `forward_layer_state`.
    LayerState,
    /// A wrapper that holds models of either kind and forwards both.
    Both,
    /// Forwards to a text model that answers `false`.
    Never,
}

use StatePath::{Both, Hook, LayerState, Never};

/// `Type@path`, sorted.
const EXPECTED: &[(&str, StatePath)] = &[
    ("&M@src/lib/mlxcel-core/src/language_model_ref.rs", Both),
    ("ArceeModel@src/models/arcee.rs", Hook),
    ("Gemma4VLModel@src/vision/gemma4_vl.rs", LayerState),
    ("Gemma4Wrapper@src/models/gemma4.rs", LayerState),
    ("GotOcrVlModel@src/vision/got_ocr.rs", Hook),
    ("HeliumModel@src/models/helium.rs", Hook),
    ("Idefics2Model@src/vision/idefics2.rs", Hook),
    ("Inkling2Model@src/models/inkling2/runtime.rs", Hook),
    ("Inkling2VlModel@src/vision/inkling2_vl.rs", Hook),
    ("InternVLChatVLM@src/vision/internvl.rs", Hook),
    ("Llama3Model@src/models/llama3.rs", Hook),
    ("LlmJpTextModel@src/vision/llmjp_vl_text.rs", Hook),
    ("LlmJpVlModel@src/vision/llmjp_vl.rs", Hook),
    ("LoadedModel@src/loaded_model.rs", Both),
    ("LocateAnythingVLM@src/vision/locateanything.rs", Hook),
    ("MageVlModel@src/vision/mage_vl.rs", Hook),
    ("MiniCPMV46VLModel@src/vision/minicpmv4_6_vl.rs", LayerState),
    ("Pooled<M>@src/models/pooled_model_language_model.rs", Both),
    ("Qwen35Model@src/models/qwen3_5.rs", LayerState),
    ("Qwen35VLModel@src/vision/qwen3_5_vl.rs", LayerState),
    ("Qwen3Model@src/models/qwen3.rs", Hook),
    ("Qwen4ExpVLModel@src/vision/qwen4_exp_vl.rs", Never),
    ("SmolVLMModel@src/vision/smolvlm.rs", Hook),
    ("VisionLanguageModel@src/vision/mod.rs", Both),
];

#[test]
fn every_batched_prefill_model_takes_the_cohort_last_rows() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let impls: Vec<_> = language_model_impls(
        root,
        &[
            "src/models",
            "src/vision",
            "src/distributed",
            "src/loaded_model.rs",
            "src/lib/mlxcel-core/src/language_model_ref.rs",
        ],
    )
    .into_iter()
    .filter(|(_, block)| {
        method_body(block, "supports_batched_prefill").is_some_and(|body| !literal_false(body))
    })
    .collect();
    let found: Vec<&str> = impls.iter().map(|(key, _)| key.as_str()).collect();
    let expected: Vec<&str> = EXPECTED.iter().map(|(key, _)| *key).collect();
    assert_eq!(
        found, expected,
        "a LanguageModel that can batch its prefill must be listed here with its state path"
    );
    for ((key, block), (_, path)) in impls.iter().zip(EXPECTED) {
        let hook = method_body(block, "forward_batched_last_rows");
        let layer_state = block.contains("fn forward_layer_state(");
        let wired = match path {
            Hook => hook.is_some_and(|body| body != "None"),
            LayerState => layer_state,
            Both => hook.is_some_and(|body| body != "None") && layer_state,
            Never => true,
        };
        assert!(
            wired,
            "{key} batches its prefill on the {path:?} path without the entry that carries \
             the sampled positions, so it projects every prompt position"
        );
    }
}
