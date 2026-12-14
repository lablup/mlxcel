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

//! Whether a plain DFlash drafter, one without a Markov head, fits its target.
//!
//! Its config can only be held against its own file at load. What it shares
//! with the target (the width of a hidden state, the tapped layers, the token
//! ids) is compared here, before a draft makes MLX throw on a shape or read past
//! an embedding table.
//!
//! Used by: [`super::drafter::DFlashDrafter`]

use super::model::DFlashDraftModel;
use super::tensors::{matrix_width, table_width};
use crate::dtype;
use crate::ffi;
use crate::generate::LanguageModel;

/// Check that `model` can draft for `target`, and return how many logits the
/// target emits, when it tells.
///
/// The vocabularies need not be equal, because either side may be padded: only
/// ids that would be looked up outside a table are refused. `num_target_layers`
/// is not compared, since a config may omit it. A target that lacks what the
/// drafter borrows passes, and `bind` names what is missing.
///
/// # Errors
///
/// Names what does not fit and the numbers on both sides.
pub(super) fn plain_pairing(
    model: &DFlashDraftModel,
    target: &dyn LanguageModel,
) -> Result<Option<i32>, String> {
    let config = &model.config;
    let table = target.embed_tokens_module();
    let head = target.lm_head_module();

    let embedded = target.embed_tokens(&ffi::from_slice_i32(&[0], &[1, 1]));
    let width = embedded
        .and_then(|embedded| ffi::array_shape(&embedded).last().copied())
        .or_else(|| table.as_ref().map(table_width));
    let Some(width) = width else {
        return Ok(None);
    };
    let fits = |width: i32| usize::try_from(width).is_ok_and(|width| width == config.hidden_size);
    if !fits(width) {
        return Err(format!(
            "DFlash drafter is incompatible with this target: the drafter's hidden_size is {} \
             but the target's is {width}. Pair the target with the drafter published for it.",
            config.hidden_size
        ));
    }
    let layers = target.num_layers();
    if let Some(tap) = config.target_layer_ids.iter().find(|&&tap| tap >= layers) {
        return Err(format!(
            "DFlash drafter is incompatible with this target: its target_layer_ids {:?} tap \
             layer index {tap} but the target has {layers} layers. Pair the target with the \
             drafter published for it.",
            config.target_layer_ids
        ));
    }

    let borrowed = [
        (
            "embedding table",
            table.as_ref().map(table_width),
            model.needs_embed_binding(),
        ),
        (
            "LM head",
            head.as_ref().map(matrix_width),
            model.needs_lm_head_binding(),
        ),
    ];
    for (what, width, borrows) in borrowed {
        if let Some(width) = width
            && borrows
            && !fits(width)
        {
            return Err(format!(
                "DFlash drafter cannot borrow the target's {what}: it is {width} wide but the \
                 drafter's hidden_size is {}",
                config.hidden_size
            ));
        }
    }
    if model.needs_embed_binding()
        && let Some(table) = &table
    {
        model
            .check_mask_token_in(table)
            .map_err(|reason| format!("the target's {reason}"))?;
    }

    // What the target emits, not what its config or tokenizer counts: the ids
    // it commits and looks up are positions in its logits.
    let row = |width| ffi::zeros(&[1, 1, width], dtype::FLOAT32);
    let logits = match (&head, &table) {
        (Some(head), _) => head.forward(&row(matrix_width(head))),
        (None, Some(table)) => table.as_linear(&row(table_width(table))),
        (None, None) => return Ok(None),
    };
    let vocabulary = ffi::array_shape(&logits).last().copied();
    if let Some(vocabulary) = vocabulary
        && let Some(own) = model.own_table()
    {
        let rows = ffi::array_shape(own.weight())[0];
        if rows < vocabulary {
            return Err(format!(
                "DFlash drafter is incompatible with this target: its embed_tokens.weight has \
                 {rows} rows but the target's vocabulary is {vocabulary}, and a draft looks up \
                 the target's last token there"
            ));
        }
    }
    Ok(vocabulary)
}

#[cfg(test)]
#[path = "pairing_tests.rs"]
mod tests;
