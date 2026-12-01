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

//! Model-owned-state family coverage of the `last_row_logits` hook (#3070): each case builds
//! a tiny random-weight model and runs the shared harness
//! (`last_row_logits_harness`), which asserts the hook is taken and returns
//! `[1, 1, vocab]` logits equal to the full forward's row.

use crate::models::last_row_logits_harness::last_row_case;
use crate::models::pooled_model::Pooled;

last_row_case!(exaone4_last_row_logits, || {
    Pooled::new(crate::models::mixed_cache_batched_decode_tests::exaone())
});

fn pooled_granitemoehybrid()
-> crate::models::pooled_model::Pooled<crate::models::granitemoehybrid::GraniteMoeHybridModel> {
    crate::models::pooled_model::Pooled::new(crate::models::granitemoehybrid_tests::batching_model())
}

last_row_case!(
    granitemoehybrid_last_row_logits,
    pooled_granitemoehybrid,
    embeddings
);
