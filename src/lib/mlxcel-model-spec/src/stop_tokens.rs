// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Per-family stop and chat turn-end tokens (#4190).
//!
//! Many checkpoints declare only `<eos>` or `<|endoftext|>` in their sidecars,
//! while their chat template ends a turn with another token (`<end_of_turn>`,
//! `<|im_end|>`, `<|end|>`). The MLX model structs used to know those ids in
//! their own `eos_token_ids` overrides, which the OpenXLA backend cannot reach,
//! so XLA generation ran past the turn end. The table lives here instead and
//! both paths read it:
//!
//! - The sidecar reader (`loading::read_eos_token_ids` in the root crate)
//!   resolves each family token through the checkpoint's tokenizer with
//!   [`resolve_stop_ids`]. Both the OpenXLA session and the MLX CLI and server
//!   stop sets come from it.
//! - An MLX model struct has no tokenizer when its `eos_token_ids` override
//!   runs, so it calls [`canonical_stop_ids`], which resolves each token to the
//!   id it has in the family's reference vocabulary. Those are the ids the
//!   overrides returned before the table existed.
//!
//! A token string is resolved through the tokenizer whenever one is present,
//! so a checkpoint whose vocabulary differs from the reference never inherits
//! a hard-coded id.

/// One stop token of a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StopToken {
    /// A token string, resolved through the checkpoint's tokenizer.
    /// `canonical_id` is the id the string has in the family's reference
    /// vocabulary; it is used only where no tokenizer is at hand (the MLX
    /// `eos_token_ids` overrides). `None` means the family's vocabularies
    /// disagree, so the token is applied only through a tokenizer lookup.
    Token {
        text: &'static str,
        canonical_id: Option<i32>,
    },
    /// An id the MLX override reports that no special token of the family's
    /// vocabularies backs (id 2 is `#` in the SmolLM3 and MiMo vocabularies,
    /// id 0 is `[PAD]` in ExaOne's). It is kept so the MLX override returns
    /// the same ids as before, and it is never applied through a tokenizer
    /// lookup, because nothing says the id ends a turn in that vocabulary.
    LegacyId(i32),
}

impl StopToken {
    const fn token(text: &'static str, id: i32) -> Self {
        Self::Token {
            text,
            canonical_id: Some(id),
        }
    }

    const fn lookup_only(text: &'static str) -> Self {
        Self::Token {
            text,
            canonical_id: None,
        }
    }
}

const GEMMA: &[StopToken] = &[
    StopToken::token("<eos>", 1),
    StopToken::token("<end_of_turn>", 107),
];
const GEMMA3: &[StopToken] = &[
    StopToken::token("<pad>", 0),
    StopToken::token("<eos>", 1),
    StopToken::token("<end_of_turn>", 106),
];
const QWEN_IM_END_FIRST: &[StopToken] = &[
    StopToken::token("<|im_end|>", 151645),
    StopToken::token("<|endoftext|>", 151643),
];
const QWEN_ENDOFTEXT_FIRST: &[StopToken] = &[
    StopToken::token("<|endoftext|>", 151643),
    StopToken::token("<|im_end|>", 151645),
];
const QWEN_IM_END: &[StopToken] = &[StopToken::token("<|im_end|>", 151645)];
const QWEN_ENDOFTEXT: &[StopToken] = &[StopToken::token("<|endoftext|>", 151643)];
const SENTENCEPIECE_EOS: &[StopToken] = &[StopToken::token("</s>", 2)];
const SEED_OSS: &[StopToken] = &[StopToken::token("<seed:eos>", 2)];
const LEGACY_ID_2: &[StopToken] = &[StopToken::LegacyId(2)];
const EXAONE: &[StopToken] = &[StopToken::LegacyId(0)];
const OLMO2: &[StopToken] = &[StopToken::token("<|endoftext|>", 100257)];
const OLMOE: &[StopToken] = &[StopToken::token("<|endoftext|>", 50279)];
const STARCODER2: &[StopToken] = &[StopToken::token("<|endoftext|>", 0)];
const COHERE: &[StopToken] = &[StopToken::token("<|END_OF_TURN_TOKEN|>", 255001)];
const PHI3: &[StopToken] = &[
    StopToken::token("<|endoftext|>", 32000),
    StopToken::token("<|end|>", 32007),
];
const JAMBA: &[StopToken] = &[StopToken::token("<|im_end|>", 519)];
const NEMOTRON_H: &[StopToken] = &[StopToken::token("<|im_end|>", 11)];
/// ERNIE 4.5 declares `</s>`; its chat template closes an assistant turn with
/// `<|end_of_sentence|>`, whose id the MLX override never reported.
const ERNIE4_5: &[StopToken] = &[
    StopToken::token("</s>", 2),
    StopToken::lookup_only("<|end_of_sentence|>"),
];
/// InternLM2 and InternLM3 checkpoints declare `</s>` in the converted
/// repositories, while their chat templates end a turn with `<|im_end|>`, whose
/// id differs between the two vocabularies (92542 and 128131), so it is
/// resolved through the tokenizer only (#4293).
const INTERNLM: &[StopToken] = &[
    StopToken::token("</s>", 2),
    StopToken::lookup_only("<|im_end|>"),
];
const EXAONE4: &[StopToken] = &[StopToken::token("[|endofturn|]", 361)];
const HUNYUAN_V1_DENSE: &[StopToken] = &[StopToken::token(
    "<\u{ff5c}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{ff5c}>",
    120020,
)];
/// GLM-4 ends a turn when the next role marker starts. Id 2 is the MLX
/// override's legacy `</s>`; no special token of the GLM-4 vocabulary has it.
const GLM4: &[StopToken] = &[
    StopToken::LegacyId(2),
    StopToken::token("<|endoftext|>", 151329),
    StopToken::token("<|user|>", 151336),
    StopToken::token("<|observation|>", 151338),
];
/// ChatML families whose sidecars declare only the end-of-text token. The id
/// of `<|im_end|>` differs across their checkpoints (100278 in StableLM 2,
/// 10 in Falcon-Mamba instruct), so it is resolved through the tokenizer only.
const CHATML_LOOKUP_ONLY: &[StopToken] = &[StopToken::lookup_only("<|im_end|>")];

/// The stop tokens of a `config.json` `model_type`, in the order the family's
/// MLX `eos_token_ids` override reports them. Empty for a family whose stop
/// ids come from its config alone.
///
/// Covers the families the OpenXLA emitter accepts, plus InternLM2, which runs
/// on MLX only; the MLX overrides of the other families still keep their ids
/// locally.
#[must_use]
pub fn family_stop_tokens(model_type: &str) -> &'static [StopToken] {
    match model_type {
        "gemma" | "gemma2" => GEMMA,
        "gemma3" | "gemma3_text" => GEMMA3,
        "qwen2_vl" | "qwen2_5_vl" | "qwen3_vl" | "molmo2" => QWEN_IM_END_FIRST,
        "qwen3" | "molmo" => QWEN_ENDOFTEXT_FIRST,
        "qwen3_moe" | "qwen3_next" => QWEN_IM_END,
        "qwen2_moe" => QWEN_ENDOFTEXT,
        "minicpm" | "minicpm3" | "mixtral" | "mistral" => SENTENCEPIECE_EOS,
        "internlm2" | "internlm3" => INTERNLM,
        "seed_oss" => SEED_OSS,
        "smollm3" | "mimo" => LEGACY_ID_2,
        "exaone" => EXAONE,
        "olmo2" | "olmo3" => OLMO2,
        "olmoe" | "olmo" => OLMOE,
        "starcoder2" => STARCODER2,
        "cohere" => COHERE,
        "phi3" => PHI3,
        "jamba" => JAMBA,
        "nemotron_h" => NEMOTRON_H,
        "ernie4_5" => ERNIE4_5,
        "exaone4" => EXAONE4,
        "hunyuan_v1_dense" => HUNYUAN_V1_DENSE,
        "glm4" => GLM4,
        "stablelm" | "falcon_mamba" => CHATML_LOOKUP_ONLY,
        _ => &[],
    }
}

/// The checkpoint's stop ids: `declared` first, in order, then each family
/// token of `model_type` that `lookup` resolves, without duplicates.
///
/// `lookup` maps a token string to its id in the checkpoint's tokenizer. A
/// token it does not resolve is skipped, and [`StopToken::LegacyId`] entries
/// are never applied here, so no id is taken from another vocabulary.
#[must_use]
pub fn resolve_stop_ids(
    declared: &[i32],
    model_type: &str,
    lookup: &dyn Fn(&str) -> Option<i32>,
) -> Vec<i32> {
    resolve_with(declared, model_type, |token| match *token {
        StopToken::Token { text, .. } => lookup(text),
        StopToken::LegacyId(_) => None,
    })
}

/// The family's stop ids in its reference vocabulary, for callers that have no
/// tokenizer (the MLX `eos_token_ids` overrides).
#[must_use]
pub fn canonical_stop_ids(model_type: &str) -> Vec<i32> {
    resolve_with(&[], model_type, |token| match *token {
        StopToken::Token { canonical_id, .. } => canonical_id,
        StopToken::LegacyId(id) => Some(id),
    })
}

fn resolve_with(
    declared: &[i32],
    model_type: &str,
    resolve: impl Fn(&StopToken) -> Option<i32>,
) -> Vec<i32> {
    let mut ids: Vec<i32> = Vec::with_capacity(declared.len() + 3);
    let family = family_stop_tokens(model_type).iter().filter_map(resolve);
    for id in declared.iter().copied().chain(family) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

#[cfg(test)]
#[path = "stop_tokens_tests.rs"]
mod tests;
