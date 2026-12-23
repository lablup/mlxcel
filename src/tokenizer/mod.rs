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

mod added_tokens;
pub mod fim;
pub mod pieces;
mod qwen3_5;
mod sp_added_vocab;
mod spm_proto;
mod thinking;
mod tiktoken;

use anyhow::Result;
use sentencepiece::SentencePieceProcessor;
use std::collections::HashMap;
use std::path::Path;

pub use fim::{FimToken, FimTokens, FimTriple};
pub(crate) use qwen3_5::load_qwen3_5_tokenizer;
pub use thinking::{THINK_EFFORT_VARIANTS, ThinkingMarkers, find_subseq, rfind_subseq};
pub use tiktoken::{KimiK3ControlIds, TiktokenFamily, TiktokenTokenizer, is_qwen4_model_type};

/// Unified tokenizer supporting HuggingFace (tokenizer.json), SentencePiece (tokenizer.model),
/// and Tiktoken (.tiktoken) formats
pub enum MlxcelTokenizer {
    HuggingFace(tokenizers::Tokenizer),
    SentencePiece(SentencePieceTokenizer),
    Tiktoken(TiktokenTokenizer),
}

pub struct SentencePieceTokenizer {
    processor: SentencePieceProcessor,
    /// Special added tokens by id, which `skip_special_tokens` drops on
    /// decode.
    id_to_special_token: HashMap<u32, String>,
    /// Non-special added tokens by id. Added tokens live OUTSIDE the
    /// SentencePiece vocab, so `decode_piece_ids` errors "Out of range" on
    /// them; decode must map them from this table instead. Non-special added
    /// tokens (e.g. ERNIE's `<|IMAGE_PLACEHOLDER|>`, IQuest-Coder's
    /// `<tool_call>`, marked `special: false`) are real text per HF semantics
    /// and are never skipped.
    added_token_contents: HashMap<u32, String>,
    /// Every added token, special or not, for the encode-side split (#1758).
    /// HuggingFace matches all of them on encode; `special` only governs
    /// decode-side skipping and `parse_special: false`.
    added_vocab: sp_added_vocab::SpAddedVocab,
    bos_id: Option<u32>,
    add_bos: bool,
    /// Byte-fallback token ids, resolved on first use. See
    /// [`SentencePieceTokenizer::byte_fallback_ids`].
    byte_fallback_ids: std::sync::OnceLock<HashMap<u32, u8>>,
}

impl MlxcelTokenizer {
    /// The BOS token id this tokenizer prepends when encoding with special
    /// tokens, or `None` when it prepends none (#1472).
    ///
    /// Used by the batch scheduler's context-retention arithmetic, which
    /// mirrors b10621's `if (add_bos_token) n_keep += 1` so "keep N prompt
    /// tokens" keeps N tokens of the operator's prompt and the BOS on top.
    ///
    /// The HuggingFace backend detects the prefix empirically rather than
    /// from configuration: the id, if any, that both an empty and a
    /// non-empty encoding start with is the prepended special. A
    /// post-processor that only appends (an EOS-only template) yields
    /// different first ids and correctly resolves to `None`.
    pub fn bos_token_id(&self) -> Option<u32> {
        match self {
            Self::SentencePiece(sp) => {
                if sp.add_bos {
                    sp.bos_id
                } else {
                    None
                }
            }
            Self::HuggingFace(tokenizer) => {
                let first_of = |text: &str| {
                    tokenizer
                        .encode(text, true)
                        .ok()
                        .and_then(|encoding| encoding.get_ids().first().copied())
                };
                match (first_of(""), first_of("a")) {
                    (Some(empty_first), Some(probe_first)) if empty_first == probe_first => {
                        Some(empty_first)
                    }
                    _ => None,
                }
            }
            Self::Tiktoken(_) => None,
        }
    }

    /// The spelling of the BOS token this tokenizer prepends, when it
    /// prepends one (see [`Self::bos_token_id`]).
    fn bos_token_string(&self) -> Option<String> {
        let id = self.bos_token_id()?;
        match self {
            Self::SentencePiece(sp) => sp.id_to_special_token.get(&id).cloned(),
            Self::HuggingFace(tokenizer) => tokenizer.id_to_token(id),
            Self::Tiktoken(_) => None,
        }
    }

    /// Whether a rendered prompt already starts with the BOS token, so
    /// `add_special_tokens` must be suppressed to avoid a doubled BOS
    /// (issue #1347).
    ///
    /// Every tokenize site that feeds a chat-templated prompt (server
    /// scheduler, dispatch thread, router, diffusion worker, offline
    /// `generate`) must call this rather than spell the rule out, so they keep
    /// producing identical ids (the #633 invariant). The literal `<bos>` and
    /// `<s>` prefixes are the historical rule; on top of that the tokenizer's
    /// own BOS spelling counts, which is what the Laguna template needs: it
    /// emits `〈|EOS|〉` (id 2, both BOS and EOS) first and the checkpoint's
    /// `TemplateProcessing` post-processor would prepend id 2 again.
    pub fn prompt_carries_bos(&self, prompt: &str) -> bool {
        if prompt.starts_with("<bos>") || prompt.starts_with("<s>") {
            return true;
        }
        self.bos_token_string()
            .is_some_and(|bos| !bos.is_empty() && prompt.starts_with(bos.as_str()))
    }

    /// Encode a whole prompt the way serving does: with the special tokens the
    /// tokenizer adds, unless [`Self::prompt_carries_bos`] says the text
    /// already spells the BOS out.
    ///
    /// The OpenXLA gate tooling uses it too, so that a gate prompt gets the
    /// same ids as `mlxcel generate` (issue #4248).
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        self.encode(prompt, !self.prompt_carries_bos(prompt))
    }

    /// Create an empty tokenizer that returns identity results.
    ///
    /// Used by image-only serving (`--image-model` with no `-m`), where no
    /// chat checkpoint is loaded and every chat or tokenizer route refuses
    /// before touching this value (#2825). The stub constructor below shares
    /// it so tests exercise the same value the server builds.
    pub(crate) fn empty() -> Self {
        // Build a minimal HuggingFace tokenizer with a single-character
        // alphabet so encode/decode never panic.
        use tokenizers::models::bpe::BPE;
        let model = BPE::default();
        let tokenizer = tokenizers::Tokenizer::new(model);
        Self::HuggingFace(tokenizer)
    }

    /// Create a stub tokenizer for unit tests.
    ///
    /// The stub returns empty/identity results; it exists so that types like
    /// `StreamingDecodeState` can be constructed without loading a real model.
    #[cfg(test)]
    pub(crate) fn stub() -> Self {
        Self::empty()
    }

    /// Create a minimal tokenizer with byte-fallback support for regression tests
    /// The vocabulary includes:
    ///
    /// - Tokens 0/1: `<BOS>` / `<EOS>` (special)
    /// - Token 2: `Hello` (regular ASCII)
    /// - Token 5/6/7: `<0xE5>` / `<0x8F>` / `<0xAB>` → "叫" (CJK, 3 bytes)
    /// - Token 8/9/10/11: `<0xF0>` / `<0x9F>` / `<0x98>` / `<0x80>` → "😀" (emoji, 4 bytes)
    /// - Token 12: `<0x61>` → 'a' (single-byte ASCII via byte-fallback)
    ///
    /// The decoder is set to `ByteFallback` so that sequences of `<0xXX>` tokens
    /// are assembled into bytes and decoded as UTF-8.
    #[cfg(test)]
    pub(crate) fn stub_with_byte_fallback() -> Self {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<BOS>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<EOS>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "ByteFallback"},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": true,
                "vocab": {
                    "<BOS>": 0,
                    "<EOS>": 1,
                    "Hello": 2,
                    "▁World": 3,
                    " ": 4,
                    "<0xE5>": 5,
                    "<0x8F>": 6,
                    "<0xAB>": 7,
                    "<0xF0>": 8,
                    "<0x9F>": 9,
                    "<0x98>": 10,
                    "<0x80>": 11,
                    "<0x61>": 12
                },
                "merges": []
            }
        }"#;
        let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .expect("Failed to build byte-fallback test tokenizer");
        Self::HuggingFace(tokenizer)
    }

    /// Build a tokenizer whose vocab holds every byte-fallback token
    /// `<0x00>`..`<0xFF>` (token id == byte value) plus two regular ASCII word
    /// tokens, with a `ByteFallback` decoder.
    ///
    /// This lets a test drive the incremental detokenizer with the exact byte
    /// sequence of any UTF-8 string, so streaming behavior can be checked at
    /// every token boundary against a one-shot decode of the same ids. Shared by
    /// the detokenizer regression tests and the stop-sequence tests (#1466),
    /// which need the same byte-level control over the decoded stream.
    #[cfg(test)]
    pub(crate) fn stub_all_byte_fallback() -> Self {
        let mut vocab_entries: Vec<String> = (0u16..=255)
            .map(|b| format!("\"<0x{b:02X}>\": {b}"))
            .collect();
        // Regular word tokens after the 256 byte ids, exercising the mixed
        // regular-piece + byte-fallback path.
        vocab_entries.push("\"Hello\": 256".to_string());
        vocab_entries.push("\"world\": 257".to_string());
        let vocab = vocab_entries.join(", ");
        let json = format!(
            r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {{"type": "ByteFallback"}},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": true,
                "vocab": {{{vocab}}},
                "merges": []
            }}
        }}"#
        );
        let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .expect("failed to build all-byte-fallback stub tokenizer");
        Self::HuggingFace(tokenizer)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match self {
            Self::HuggingFace(t) => {
                let encoding = t
                    .encode(text, add_special_tokens)
                    .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
                Ok(encoding.get_ids().to_vec())
            }
            Self::SentencePiece(t) => t.encode(text, add_special_tokens),
            Self::Tiktoken(t) => t.encode(text, add_special_tokens),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match self {
            Self::HuggingFace(t) => t
                .decode(ids, skip_special_tokens)
                .map_err(|e| anyhow::anyhow!("Decode failed: {}", e)),
            Self::SentencePiece(t) => t.decode(ids, skip_special_tokens),
            Self::Tiktoken(t) => t.decode(ids, skip_special_tokens),
        }
    }

    /// The underlying tiktoken tokenizer, when this instance was constructed
    /// from a `.tiktoken` vocabulary.
    ///
    /// `None` for the HuggingFace and SentencePiece backends. The Kimi K3 XTML
    /// renderer reaches `encode_text` / `control_id` through this accessor.
    pub fn tiktoken(&self) -> Option<&TiktokenTokenizer> {
        match self {
            Self::Tiktoken(t) => Some(t),
            Self::HuggingFace(_) | Self::SentencePiece(_) => None,
        }
    }

    /// The Kimi K3 XTML control ids when the loaded tokenizer is a K3 tiktoken
    /// vocabulary, `None` otherwise.
    ///
    /// This is the single gate downstream code uses to decide that the native
    /// XTML chat renderer is active. It keys off the loaded tokenizer rather
    /// than a model enum so the CLI, the server chat route and the prompt
    /// inspector all agree without a per-family branch of their own, and so a
    /// tokenizer-only checkpoint directory (no weights) still renders.
    pub fn kimi_k3_control_ids(&self) -> Option<KimiK3ControlIds> {
        self.tiktoken()?.kimi_k3_control_ids()
    }

    /// Returns the underlying HuggingFace `tokenizers::Tokenizer` when this
    /// instance was constructed from a `tokenizer.json` file.
    ///
    /// `None` for SentencePiece or Tiktoken tokenizers. Used by Axis B
    /// language steering to feed the tokenizer vocabulary into the
    /// [`mlxcel_core::lang_analyzer`] classifier.
    pub fn hf_tokenizer(&self) -> Option<&tokenizers::Tokenizer> {
        match self {
            Self::HuggingFace(t) => Some(t),
            Self::SentencePiece(_) | Self::Tiktoken(_) => None,
        }
    }

    /// Look up the raw token string for a given token ID, without applying any
    /// decoder transformations. Returns `None` if the ID is out of vocabulary.
    ///
    /// General vocab-lookup helper. Since issue #633 the streaming detokenizer
    /// no longer inspects individual pieces to detect byte-fallback tokens
    /// (`<0xXX>`): `StreamingDecodeState` holds incomplete UTF-8 by re-decoding a
    /// bounded token window, so this is off the detok hot path.
    ///
    /// Used by: model_worker_tests (byte-fallback token identification)
    pub fn token_piece(&self, id: u32) -> Option<String> {
        match self {
            Self::HuggingFace(t) => t.id_to_token(id),
            // SentencePiece byte-fallback tokens appear directly as <0xXX> in
            // the decoded output; the incremental decoder handles them via the
            // windowed re-decode path rather than per-piece inspection.
            Self::SentencePiece(_) | Self::Tiktoken(_) => None,
        }
    }

    /// Encode with `llama-server`'s two independent switches (#1442).
    ///
    /// `add_special` is the BOS/EOS post-processor, exactly as
    /// [`Self::encode`] takes it. `parse_special` is the separate question of
    /// whether a special token written out in the *input text* is recognized
    /// as that token or tokenized as ordinary characters. b10621 defaults it
    /// to `true` on `/tokenize`, which is what [`Self::encode`] already does,
    /// so only an explicit `parse_special: false` takes the second path.
    ///
    /// Upstream reference: `tokenize_mixed` in
    /// <https://github.com/ggml-org/llama.cpp/blob/c1d0e7a004015f23bc0233470b747b596f29b264/tools/server/utils.hpp>
    pub fn encode_with_special(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>> {
        if parse_special {
            return self.encode(text, add_special);
        }
        match self {
            Self::HuggingFace(t) => {
                // Encode normally first. When no added-vocabulary token came
                // out, the text held no special-token spelling and the two
                // modes agree, so the answer is already correct.
                let normal = t
                    .encode(text, add_special)
                    .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
                let added = t.get_added_vocabulary();
                if !normal
                    .get_ids()
                    .iter()
                    .any(|id| added.simple_id_to_token(*id).is_some())
                {
                    return Ok(normal.get_ids().to_vec());
                }
                // A spelling really is present, so the modes differ.
                // `set_encode_special_tokens(true)` is the crate's own name for
                // "do not split on added tokens" and needs `&mut`, so reaching
                // it from a shared `&self` costs a clone of the tokenizer. The
                // check above keeps that off every ordinary request: it is paid
                // only when the caller asked for the non-default AND wrote a
                // marker into the text.
                let mut plain = t.clone();
                plain.set_encode_special_tokens(true);
                let encoding = plain
                    .encode(text, add_special)
                    .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
                Ok(encoding.get_ids().to_vec())
            }
            Self::SentencePiece(t) => t.encode_without_special_parsing(text, add_special),
            Self::Tiktoken(t) => t.encode_without_special_parsing(text),
        }
    }

    /// The raw bytes one token stands for, as `common_token_to_piece` returns
    /// them (#1442).
    ///
    /// `None` when the id is outside the vocabulary. The bytes are not
    /// necessarily valid UTF-8: a byte-level BPE token routinely holds part of
    /// a multi-byte character, which is exactly the case `/tokenize`'s
    /// `with_pieces` array form exists for.
    pub fn token_piece_bytes(&self, id: u32) -> Option<Vec<u8>> {
        match self {
            Self::HuggingFace(t) => {
                let raw = t.id_to_token(id)?;
                // A SentencePiece-style byte-fallback entry is one raw byte and
                // never survives a decode, which turns it into U+FFFD.
                if let Some(byte) = pieces::byte_fallback_value(&raw) {
                    return Some(vec![byte]);
                }
                match t.decode(&[id], false) {
                    // The decoder ran the vocabulary entry through the model's
                    // own transformations (byte-level unmapping, Metaspace,
                    // WordPiece prefix stripping), so prefer its answer.
                    Ok(text) if !pieces::lost_bytes(&raw, &text) => Some(text.into_bytes()),
                    // It reported a replacement character the entry did not
                    // carry, meaning bytes were dropped; recover them from the
                    // byte-level alphabet instead.
                    _ => Some(pieces::byte_level_bytes(&raw)),
                }
            }
            Self::SentencePiece(t) => t.piece_bytes(id),
            Self::Tiktoken(t) => t.piece_bytes(id),
        }
    }

    /// Whether `id` names an entry of this vocabulary (#2127).
    ///
    /// This is a membership test, not a `< vocab_size()` comparison: the
    /// HuggingFace `vocab_size()` counts entries rather than the largest id
    /// plus one, and the other backends' id ranges can have holes, so an id
    /// below the bound can still be unassigned and one above it can be an
    /// added token. HuggingFace uses the same added-vocabulary-then-model
    /// lookup `decode` performs, so added and special tokens count as valid.
    pub fn contains_id(&self, id: u32) -> bool {
        match self {
            Self::HuggingFace(t) => t.id_to_token(id).is_some(),
            Self::SentencePiece(t) => t.contains_id(id),
            Self::Tiktoken(t) => t.contains_id(id),
        }
    }

    /// The number of ids this vocabulary can decode, i.e. the exclusive
    /// upper bound for iterating [`Self::token_piece_bytes`] (#1485).
    ///
    /// Used by the DRY breaker-head derivation
    /// (`crate::server::dry_breakers::decode_vocab_texts`), which scans the
    /// whole vocabulary surface once. The model's logit row may be padded
    /// wider; padded ids decode to nothing and can never be breaker heads,
    /// so the tokenizer's own bound is the right one.
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::HuggingFace(t) => t.get_vocab_size(true),
            Self::SentencePiece(t) => t.vocab_size(),
            Self::Tiktoken(t) => t.vocab_size(),
        }
    }

    /// The id a vocabulary entry holds, by its exact spelling.
    ///
    /// Used by FIM discovery ([`Self::fim_tokens`]), which asks the vocabulary
    /// about a fixed list of marker spellings.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::HuggingFace(t) => t.token_to_id(token),
            Self::SentencePiece(t) => t.token_to_id(token),
            Self::Tiktoken(t) => t.token_to_id(token),
        }
    }

    /// The fill-in-the-middle markers this vocabulary declares (#1442).
    ///
    /// Drives `POST /infill`'s capability gate: a model without the prefix,
    /// suffix and middle tokens cannot be served and is refused with the
    /// upstream diagnostic rather than prompted with markers it would emit as
    /// literal text.
    pub fn fim_tokens(&self) -> FimTokens {
        FimTokens::discover(|spelling| self.token_to_id(spelling))
    }

    /// Resolve think and tool-call markers from this tokenizer's vocab.
    ///
    /// Mirrors the upstream Python helper
    /// `mlx_lm.tokenizer_utils._infer_thinking()` (PR #1114) and the
    /// `tool_call_start_tokens` / `tool_call_end_tokens` encoding done in
    /// `TokenizerWrapper.__init__`.  Recognizes:
    ///
    /// * **Single-token think pairs** — `<think>` / `</think>` (Qwen3.x,
    ///   Exaone4, Hunyuan, GLM4, Nemotron-H, …),
    ///   `<longcat_think>` / `</longcat_think>` and the Mistral reasoning
    ///   pair `[THINK]` / `[/THINK]` (mlx-lm#1974).
    /// * **Multi-token think pair** — `<|channel>thought` (open) /
    ///   `<channel|>` (close), used by Gemma 4 and any future model that
    ///   adopts the same channel-priming convention.  The `thought`
    ///   continuation is appended to the open marker because Gemma 4's
    ///   reasoning channel is always primed with `<|channel>thought\n`;
    ///   detecting just `<|channel>` would leak the priming literal back
    ///   into the prompt downstream.
    ///
    /// `tool_call_start` / `tool_call_end` are encoded into id sequences
    /// only when the caller passes both halves through
    /// [`Self::with_tool_call_markers`].  This mirrors the upstream
    /// `TokenizerWrapper(..., tool_call_start=..., tool_call_end=...)`
    /// constructor — the wrapper itself does not auto-infer tool-call
    /// markers from the chat template; the inference is done by the
    /// model loader via `_infer_tool_parser`.  Today the streaming filter
    /// in `server::tool_calls::stream_filter` already covers tool-call
    /// markers via plain string matching on decoded text, so this method
    /// returns `None` for the tool-call halves unless the caller threaded
    /// markers through.  Once a full tool-parser registry exists the
    /// caller will call [`Self::with_tool_call_markers`] to populate them.
    ///
    /// Returns an empty [`ThinkingMarkers`] for non-thinking models so
    /// callers get a stable type they can pattern-match without `Option`
    /// peeling.  [`ThinkingMarkers::has_thinking`] is the canonical
    /// predicate for "is this a thinking model".
    ///
    /// This is the vocabulary-only form: it never sees a chat template, so it
    /// misses a checkpoint whose template writes `<think>` as text. Callers
    /// that hold the template use [`Self::infer_thinking_markers_with_template`].
    ///
    /// Used by: `server::startup::load_chat_front` (to log whether the markers
    /// came from the vocabulary or the template), and the tokenizer and
    /// K2-Horizon / Hy4 reasoning tests. It is
    /// [`Self::infer_thinking_markers_with_template`] with no template.
    ///
    /// Note: `server::thinking_budget::resolve_thinking_token_ids` currently
    /// uses bare `<|channel>` / `<channel|>` single-token IDs directly rather
    /// than consuming this method.  Migrating it to use the multi-token
    /// sequences returned here is a separate follow-up task.
    pub fn infer_thinking_markers(&self) -> ThinkingMarkers {
        self.infer_thinking_markers_with_template(None)
    }

    /// [`Self::infer_thinking_markers`] with the chat template as a last
    /// resort, mirroring mlx-lm's `_infer_thinking` after mlx-lm#1974.
    ///
    /// The vocabulary result wins whenever it names a pair. Otherwise, when
    /// `template` contains the text `<think>`, the markers are `<think>` /
    /// `</think>` with whatever id sequences the tokenizer encodes them to
    /// (several ids each when they are not added tokens). An empty encoding
    /// falls through to the empty default, as the Gemma 4 branch does.
    ///
    /// The fallback makes [`ThinkingMarkers::has_thinking`] true for a
    /// checkpoint whose template writes `<think>` without a vocabulary token,
    /// so `server::chat_front::apply_thinking_default` turns its thinking
    /// default on. That is upstream's behavior; `server::startup` logs the
    /// marker source once.
    ///
    /// Used by: `server::chat_front::apply_thinking_default` (the
    /// `enable_thinking` default), `server::startup::load_chat_front` (the
    /// startup log), `server::state::AppState` (primed-open detection and the
    /// reasoning filters of every route), `server::router_front` (the
    /// disaggregated router's chat preparation) and `commands::generate`
    /// (the CLI reasoning filter).
    pub fn infer_thinking_markers_with_template(&self, template: Option<&str>) -> ThinkingMarkers {
        let markers = self.infer_vocab_thinking_markers();
        if markers.has_thinking() {
            return markers;
        }
        if template.is_some_and(|t| t.contains("<think>")) {
            let encode = |marker: &str| self.encode(marker, false).unwrap_or_default();
            let start_tokens = encode("<think>");
            let end_tokens = encode("</think>");
            if !start_tokens.is_empty() && !end_tokens.is_empty() {
                return ThinkingMarkers {
                    think_start: Some("<think>".to_string()),
                    think_end: Some("</think>".to_string()),
                    think_start_tokens: Some(start_tokens),
                    think_end_tokens: Some(end_tokens),
                    ..ThinkingMarkers::default()
                };
            }
        }
        markers
    }

    fn infer_vocab_thinking_markers(&self) -> ThinkingMarkers {
        // Kimi K3 has no HF vocabulary to probe: its reasoning and tool-call
        // spans are XTML tags built from control tokens, so the markers are
        // synthesized from the control ids plus the encoded tag name. Giving
        // them the same `ThinkingMarkers` shape as every other family is what
        // plugs K3 into the primed-open-thinking detection, the CLI reasoning
        // filter and the thinking-budget tracker with no per-family branch.
        if let Some(markers) = self.kimi_k3_thinking_markers() {
            return markers;
        }
        // Qwen4's tiktoken vocabulary (issue #3770) holds `<think>` and
        // `</think>` as control tokens, which `control_id` resolves the way
        // `token_to_id` resolves an added token on the HF path.
        if let Some(markers) = self.qwen4_tiktoken_thinking_markers() {
            return markers;
        }
        let Some(hf) = self.hf_tokenizer() else {
            return ThinkingMarkers::default();
        };

        // Single-token modes — first hit wins (matches upstream's THINK_TOKENS
        // ordering: `<think>` before `<longcat_think>`).
        const SINGLE_TOKEN_PAIRS: &[(&str, &str)] = &[
            ("<think>", "</think>"),
            ("<|content_thinking|>", "<|end_message|>"),
            ("<longcat_think>", "</longcat_think>"),
            // IFM K2-Horizon. Its effort variants (`<ifm|think_fast>`,
            // `<ifm|think_faster>`) come from `THINK_EFFORT_VARIANTS`.
            ("<ifm|think>", "</ifm|think>"),
            // Tencent Hy4 (#2354): every structural tag carries the template's
            // `:opensource` suffix.
            ("<think:opensource>", "</think:opensource>"),
            // Mistral reasoning checkpoints (Magistral, Ministral reasoning):
            // added tokens, after `<longcat_think>` as in mlx-lm#1974.
            ("[THINK]", "[/THINK]"),
        ];
        for (start, end) in SINGLE_TOKEN_PAIRS {
            if let (Some(open_id), Some(close_id)) = (hf.token_to_id(start), hf.token_to_id(end)) {
                return ThinkingMarkers {
                    think_start: Some(start.to_string()),
                    think_end: Some(end.to_string()),
                    think_start_tokens: Some(vec![open_id]),
                    think_end_tokens: Some(vec![close_id]),
                    ..ThinkingMarkers::default()
                };
            }
        }

        // Multi-token mode (Gemma 4 / `<|channel>thought` family). Both
        // halves of the pipe-delimited channel marker must be present in
        // the vocab as added tokens; the trailing `thought` literal is
        // tokenized through the regular encoder so we get whatever subword
        // pieces the model uses.
        if hf.token_to_id("<|channel>").is_some() && hf.token_to_id("<channel|>").is_some() {
            let think_start = "<|channel>thought";
            let think_end = "<channel|>";
            let start_tokens = hf
                .encode(think_start, false)
                .ok()
                .map(|enc| enc.get_ids().to_vec())
                .unwrap_or_default();
            let end_tokens = hf
                .encode(think_end, false)
                .ok()
                .map(|enc| enc.get_ids().to_vec())
                .unwrap_or_default();
            // Defensive guard: if either side encoded to an empty sequence
            // (e.g. a tokenizer that strips the marker entirely) we cannot
            // safely treat this as a thinking model — fall through to the
            // empty default.
            if !start_tokens.is_empty() && !end_tokens.is_empty() {
                return ThinkingMarkers {
                    think_start: Some(think_start.to_string()),
                    think_end: Some(think_end.to_string()),
                    think_start_tokens: Some(start_tokens),
                    think_end_tokens: Some(end_tokens),
                    ..ThinkingMarkers::default()
                };
            }
        }

        ThinkingMarkers::default()
    }

    /// The `<think>` / `</think>` control-token pair of a Qwen4 tiktoken
    /// vocabulary, or `None` for every other tokenizer.
    fn qwen4_tiktoken_thinking_markers(&self) -> Option<ThinkingMarkers> {
        let tiktoken = self
            .tiktoken()
            .filter(|t| t.family() == TiktokenFamily::Qwen4)?;
        let open = tiktoken.control_id("<think>")?;
        let close = tiktoken.control_id("</think>")?;
        Some(ThinkingMarkers {
            think_start: Some("<think>".to_string()),
            think_end: Some("</think>".to_string()),
            think_start_tokens: Some(vec![open]),
            think_end_tokens: Some(vec![close]),
            ..ThinkingMarkers::default()
        })
    }

    /// The Kimi K3 XTML think / tool-call marker pair, or `None` for every
    /// other tokenizer.
    ///
    /// `<|open|>think<|sep|>` opens the reasoning channel and
    /// `<|close|>think<|sep|>` closes it; the tool-call block is the same shape
    /// with the `tools` tag. Both are multi-token sequences (one control id,
    /// the BPE pieces of the tag name, one control id), which the marker
    /// consumers already handle for Gemma 4's `<|channel>thought`.
    fn kimi_k3_thinking_markers(&self) -> Option<ThinkingMarkers> {
        let tiktoken = self.tiktoken()?;
        let ids = tiktoken.kimi_k3_control_ids()?;
        let tag_ids = |tag: &str, first: u32| -> Option<Vec<u32>> {
            let mut seq = vec![first];
            seq.extend(tiktoken.encode_text(tag).ok()?);
            seq.push(ids.sep);
            Some(seq)
        };
        Some(ThinkingMarkers {
            think_start: Some("<|open|>think<|sep|>".to_string()),
            think_end: Some("<|close|>think<|sep|>".to_string()),
            think_start_tokens: Some(tag_ids("think", ids.open)?),
            think_end_tokens: Some(tag_ids("think", ids.close)?),
            tool_call_start: Some("<|open|>tools<|sep|>".to_string()),
            tool_call_end: Some("<|close|>tools<|sep|>".to_string()),
            tool_call_start_tokens: Some(tag_ids("tools", ids.open)?),
            tool_call_end_tokens: Some(tag_ids("tools", ids.close)?),
        })
    }

    /// Encode an explicit tool-call start/end string pair into token-id
    /// sequences and merge them onto an existing [`ThinkingMarkers`].
    ///
    /// Mirrors upstream `TokenizerWrapper.__init__`'s
    /// `_tool_call_start_tokens = tuple(encode(tool_call_start, ...))`
    /// behavior: the caller has already resolved the tool-parser family
    /// (via the chat-template heuristic in `mlx_lm.tokenizer_utils
    /// ._infer_tool_parser`) and now needs the token sequence for the
    /// chosen markers.
    ///
    /// Returns the input markers unchanged when the tokenizer does not
    /// support `encode` for the tool-call strings (e.g. SentencePiece /
    /// Tiktoken paths) so callers can chain this on every load without a
    /// guard.
    ///
    /// **Empty `tool_call_end` handling (Mistral-like tokenizers, upstream
    /// mlx-lm PR #1151 fix):** some tokenizers (Mistral variants) report a
    /// non-empty `tool_call_start` but an empty `tool_call_end` string.
    /// Encoding an empty string can produce a non-empty token sequence on
    /// some tokenizers, but the intent is clear: there is no end marker, so
    /// the `tool → normal` state-machine transition must not be registered,
    /// and the empty sequence must not be inserted into the sequence map.
    /// When `tool_call_end` is empty the end-marker fields are left at their
    /// `None` default so downstream callers can distinguish "no end marker"
    /// from "end marker not yet resolved".
    ///
    /// Currently consumed by unit tests; future wiring point for
    /// `server::startup` after resolving a tool-call format — pass the
    /// canonical start/end strings through here so the resulting
    /// `ThinkingMarkers` can drive both the chat-template default and the
    /// stream-filter token-id matching path.
    pub fn with_tool_call_markers(
        &self,
        mut markers: ThinkingMarkers,
        tool_call_start: &str,
        tool_call_end: &str,
    ) -> ThinkingMarkers {
        let Some(hf) = self.hf_tokenizer() else {
            return markers;
        };
        let Ok(start_enc) = hf.encode(tool_call_start, false) else {
            return markers;
        };
        let start_ids = start_enc.get_ids().to_vec();
        if start_ids.is_empty() {
            // A tokenizer that drops the start marker entirely cannot be
            // matched on an id basis. Leave the markers untouched so the
            // text-based stream filter remains the single source of truth.
            return markers;
        }
        markers.tool_call_start = Some(tool_call_start.to_string());
        markers.tool_call_start_tokens = Some(start_ids);

        // Only register the end marker when `tool_call_end` is non-empty.
        // Some tokenizers (Mistral variants) provide a non-empty start
        // marker but an empty end marker. Encoding "" may still produce a
        // non-empty token sequence on certain tokenizers, so guard on the
        // source string rather than on the encoded ids (mirrors upstream
        // mlx-lm PR #1151: `transitions["tool"] = [(te, "normal")] if te
        // else []` / `if te: sequences[te] = tokenizer.tool_call_end`).
        if !tool_call_end.is_empty()
            && let Ok(end_enc) = hf.encode(tool_call_end, false)
        {
            let end_ids = end_enc.get_ids().to_vec();
            if !end_ids.is_empty() {
                markers.tool_call_end = Some(tool_call_end.to_string());
                markers.tool_call_end_tokens = Some(end_ids);
            }
        }

        markers
    }
}

impl SentencePieceTokenizer {
    /// Whether `id` is a special token, an added token, or inside the
    /// SentencePiece model's own id range (see `MlxcelTokenizer::contains_id`).
    pub fn contains_id(&self, id: u32) -> bool {
        self.id_to_special_token.contains_key(&id)
            || self.added_token_contents.contains_key(&id)
            || (id as usize) < self.processor.len()
    }

    /// The exclusive id bound this wrapper can decode: the SentencePiece
    /// vocabulary size, extended past any added-token id living outside it
    /// (#1485; see `MlxcelTokenizer::vocab_size`).
    pub fn vocab_size(&self) -> usize {
        let added_bound = self
            .added_token_contents
            .keys()
            .map(|&id| id as usize + 1)
            .max()
            .unwrap_or(0);
        self.processor.len().max(added_bound)
    }

    fn new(
        processor: SentencePieceProcessor,
        added_tokens: Vec<(u32, tokenizers::AddedToken)>,
        bos_id: Option<u32>,
        add_bos: bool,
    ) -> Self {
        let added_vocab = sp_added_vocab::SpAddedVocab::new(&added_tokens);
        let mut id_to_special_token = HashMap::new();
        let mut added_token_contents = HashMap::new();
        for (id, token) in added_tokens {
            if token.special {
                id_to_special_token.insert(id, token.content);
            } else {
                added_token_contents.insert(id, token.content);
            }
        }

        Self {
            processor,
            id_to_special_token,
            added_token_contents,
            added_vocab,
            bos_id,
            add_bos,
            byte_fallback_ids: std::sync::OnceLock::new(),
        }
    }

    /// Encode without recognizing special-token spellings written into the
    /// input text (`parse_special: false`, #1442).
    ///
    /// Non-special added tokens are still recognized, as llama.cpp does for
    /// user-defined tokens and the `tokenizers` backend does under
    /// `set_encode_special_tokens(true)` (#1758). The BOS prefix is still
    /// governed by `add_special_tokens`, which is a separate switch upstream
    /// too.
    fn encode_without_special_parsing(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>> {
        self.encode_split(text, add_special_tokens, false)
    }

    /// The id a vocabulary entry holds, by its exact spelling.
    fn token_to_id(&self, token: &str) -> Option<u32> {
        // Every added token resolves, special or not (#1758), through the
        // same table encode uses, so the two never disagree on a content the
        // checkpoint declares twice.
        if let Some(id) = self.added_vocab.id_of(token) {
            return Some(id);
        }
        // `piece_to_id` answers `Some(unk_id)` for an unknown piece on some
        // models, so an id equal to `unk_id` only counts when the caller
        // actually asked for the unknown piece.
        match self.processor.piece_to_id(token) {
            Ok(Some(id)) if id != self.processor.unk_id() => Some(id),
            _ => None,
        }
    }

    /// Map of byte-fallback token id to the byte it stands for.
    ///
    /// Built once, lazily, by asking the processor for each `<0xXX>` spelling.
    /// It exists because `decode_piece_ids` renders a lone byte-fallback token
    /// that is not valid UTF-8 as U+FFFD, which loses the byte, so
    /// `piece_bytes` must answer those ids without going through a decode.
    fn byte_fallback_ids(&self) -> &HashMap<u32, u8> {
        self.byte_fallback_ids.get_or_init(|| {
            let mut map = HashMap::new();
            for byte in 0u16..=255 {
                let byte = byte as u8;
                let spelling = format!("<0x{byte:02X}>");
                if let Ok(Some(id)) = self.processor.piece_to_id(&spelling) {
                    map.insert(id, byte);
                }
            }
            map
        })
    }

    /// Raw bytes for one token; see `MlxcelTokenizer::token_piece_bytes`.
    fn piece_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if let Some(&byte) = self.byte_fallback_ids().get(&id) {
            return Some(vec![byte]);
        }
        if let Some(special) = self.id_to_special_token.get(&id) {
            return Some(special.clone().into_bytes());
        }
        if let Some(content) = self.added_token_contents.get(&id) {
            return Some(content.clone().into_bytes());
        }
        self.processor
            .decode_piece_ids(&[id])
            .ok()
            .map(String::into_bytes)
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.encode_split(text, add_special_tokens, true)
    }

    /// Split `text` on the added tokens (all of them, or only the non-special
    /// ones when `parse_special` is off), emit each matched token as its id
    /// and encode the text between them with the SentencePiece model.
    fn encode_split(
        &self,
        text: &str,
        add_special_tokens: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>> {
        let mut result = Vec::new();
        if add_special_tokens
            && self.add_bos
            && let Some(bos) = self.bos_id
        {
            result.push(bos);
        }
        for piece in self.added_vocab.split(text, parse_special) {
            match piece {
                sp_added_vocab::Piece::Token(id) => result.push(id),
                sp_added_vocab::Piece::Text(segment) => {
                    let pieces = self
                        .processor
                        .encode(&segment)
                        .map_err(|e| anyhow::anyhow!("SentencePiece encode failed: {}", e))?;
                    result.extend(pieces.iter().map(|piece| piece.id));
                }
            }
        }
        Ok(result)
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut result = String::new();
        let mut regular_ids: Vec<u32> = Vec::new();

        for &id in ids {
            if let Some(special) = self.id_to_special_token.get(&id) {
                // Flush any accumulated regular IDs first
                if !regular_ids.is_empty() {
                    let text = self
                        .processor
                        .decode_piece_ids(&regular_ids)
                        .map_err(|e| anyhow::anyhow!("SentencePiece decode failed: {}", e))?;
                    result.push_str(&text);
                    regular_ids.clear();
                }
                if !skip_special_tokens {
                    result.push_str(special);
                }
            } else if let Some(content) = self.added_token_contents.get(&id) {
                // Non-special added token: outside the SentencePiece vocab
                // (decode_piece_ids would error "Out of range"), but real text
                // per HF semantics, so it is emitted regardless of
                // skip_special_tokens.
                if !regular_ids.is_empty() {
                    let text = self
                        .processor
                        .decode_piece_ids(&regular_ids)
                        .map_err(|e| anyhow::anyhow!("SentencePiece decode failed: {}", e))?;
                    result.push_str(&text);
                    regular_ids.clear();
                }
                result.push_str(content);
            } else if (id as usize) < self.processor.len() {
                regular_ids.push(id);
            }
            // Any other id is a padded logit row with no vocabulary entry
            // (ERNIE-4.5 has 2120). It has no text, and passing it on would
            // fail the whole decode and blank the rest of a streamed reply, so
            // it is dropped as the `tokenizers` backend does.
        }

        // Flush remaining regular IDs
        if !regular_ids.is_empty() {
            let text = self
                .processor
                .decode_piece_ids(&regular_ids)
                .map_err(|e| anyhow::anyhow!("SentencePiece decode failed: {}", e))?;
            result.push_str(&text);
        }

        Ok(result)
    }
}

/// What `tokenizer_config.json` says about a SentencePiece checkpoint.
///
/// Grouped into one value rather than returned as a tuple because the
/// SentencePiece loader needs all of it and the set has grown twice.
#[derive(Debug)]
struct SentencePieceConfig {
    /// Every added token with its flags, special or not, from
    /// `added_tokens_decoder` (or `added_tokens.json` when the decoder table
    /// is absent). See [`sp_added_vocab::read_sp_added_tokens`].
    added_tokens: Vec<(u32, tokenizers::AddedToken)>,
    /// `add_bos_token`, defaulting to false when the key is absent, except for
    /// the tokenizer classes in [`SP_CLASSES_DEFAULTING_TO_BOS`].
    add_bos: bool,
    /// `add_prefix_space`, kept as an `Option` because "absent" and
    /// "explicitly false" mean different things here: absent leaves the
    /// SentencePiece model's own `add_dummy_prefix` alone, and an explicit
    /// `false` overrides it. See [`open_sentencepiece_processor`].
    add_prefix_space: Option<bool>,
}

/// Remote-code SentencePiece tokenizer classes whose constructor defaults
/// `add_bos_token` to true, so a `tokenizer_config.json` that omits the key
/// still gets a BOS on every encode with special tokens in transformers.
///
/// `Xing4_0Tokenizer` (`tokenization_xing4_0.py`, issue #2356) prepends
/// `<_start>`; the released Xing4.0 configs do not spell the key out.
///
/// `InternLM3Tokenizer` (`tokenization_internlm3.py`, issue #4264) prepends
/// `<s>`. The published config sets the key, but a config re-saved with
/// transformers 5 can lack it.
const SP_CLASSES_DEFAULTING_TO_BOS: &[&str] = &["Xing4_0Tokenizer", "InternLM3Tokenizer"];

/// Slow-only tokenizer classes whose `tokenizer.model` is loaded even when a
/// `tokenizer.json` sits next to it.
///
/// `Ernie4_5_Tokenizer` (`tokenization_ernie4_5.py`) runs the SentencePiece
/// model directly, so `tokenizer.model` defines the checkpoint's ids. The
/// published `mlx-community/ERNIE-4.5-0.3B-PT-4bit` has no `tokenizer.json`,
/// but re-saving it can write a lossy one next to the model (issue #4246): its
/// normalizer never maps a space to `U+2581`, its `added_tokens` omit
/// `<|begin_of_sentence|>`, and it carries about half of the merges of Baidu's
/// own fast tokenizer, so repairing the first two in memory still encodes
/// "Hello" as `H` + `ello`.
///
/// `InternLM3Tokenizer` (`tokenization_internlm3.py`) has the same shape
/// (issue #4264): the published checkpoint ships only `tokenizer.model`, and
/// the re-saved `tokenizer.json` seen locally has the same normalizer defect
/// and lists only 9 of the 25 added tokens.
///
/// Add a class only after comparing its `tokenizer.json` with its slow
/// tokenizer: every listed class changes backend, and the SentencePiece
/// backend does not serve structured outputs or `--lang-bias`.
const SP_CLASSES_PREFERRING_TOKENIZER_MODEL: &[&str] =
    &["Ernie4_5_Tokenizer", "InternLM3Tokenizer"];

/// Whether `model_path` must load `tokenizer.model` in preference to
/// `tokenizer.json`; see [`SP_CLASSES_PREFERRING_TOKENIZER_MODEL`].
fn prefers_sentencepiece_model(model_path: &Path) -> bool {
    model_path.join("tokenizer.model").exists()
        && read_tokenizer_class(model_path)
            .is_some_and(|class| SP_CLASSES_PREFERRING_TOKENIZER_MODEL.contains(&class.as_str()))
}

/// Load `tokenizer.model` with the added tokens and prefix settings that
/// `tokenizer_config.json` declares.
fn load_sentencepiece_tokenizer(model_path: &Path) -> Result<MlxcelTokenizer> {
    let config = parse_special_tokens(model_path);
    let processor =
        open_sentencepiece_processor(&model_path.join("tokenizer.model"), config.add_prefix_space)?;
    let bos_id = processor.bos_id();
    Ok(MlxcelTokenizer::SentencePiece(SentencePieceTokenizer::new(
        processor,
        config.added_tokens,
        bos_id,
        config.add_bos,
    )))
}

/// Read the SentencePiece-relevant parts of `tokenizer_config.json`: the
/// added tokens, `add_bos_token` and `add_prefix_space`.
fn parse_special_tokens(model_path: &Path) -> SentencePieceConfig {
    let config_path = model_path.join("tokenizer_config.json");
    let mut add_bos = false;
    let mut add_prefix_space = None;

    let config = std::fs::read_to_string(&config_path)
        .ok()
        .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok());
    let added_tokens = sp_added_vocab::read_sp_added_tokens(config.as_ref(), model_path);

    if let Some(config) = &config {
        // Parse add_bos_token; when absent, a class whose constructor
        // defaults it to true keeps that default.
        if let Some(v) = config.get("add_bos_token").and_then(|v| v.as_bool()) {
            add_bos = v;
        } else if config
            .get("tokenizer_class")
            .and_then(|v| v.as_str())
            .is_some_and(|class| SP_CLASSES_DEFAULTING_TO_BOS.contains(&class))
        {
            add_bos = true;
        }

        // Parse add_prefix_space. Only an explicit boolean counts; a missing
        // key must stay `None` so the SentencePiece model keeps its own
        // setting.
        add_prefix_space = config.get("add_prefix_space").and_then(|v| v.as_bool());
    }

    SentencePieceConfig {
        added_tokens,
        add_bos,
        add_prefix_space,
    }
}

/// Load `tokenizer.model`, honoring an explicit `"add_prefix_space": false`.
///
/// A SentencePiece model normalizes with `add_dummy_prefix` on by default,
/// which makes `encode("def foo")` behave as if the text were `" def foo"` and
/// gives the first word the same `U+2581` word-boundary marker every later
/// word gets. Most checkpoints want that. A checkpoint that ships
/// `"add_prefix_space": false` in `tokenizer_config.json` does not, and the
/// HuggingFace fast-tokenizer conversion honors the key by omitting the
/// `Prepend` normalizer, so the fast tokenizer a reference stack builds from
/// the same `tokenizer.model` tokenizes the first word bare.
///
/// mlxcel used to ignore the key, so on such a checkpoint every prompt started
/// with a phantom space: a different first token, and after a chat template,
/// a different first token in every segment between special tokens. The
/// override is applied by rewriting the one proto field (see
/// [`spm_proto::disable_add_dummy_prefix`]) and re-loading, which leaves the
/// pieces, their scores and the merge order untouched.
///
/// A `tokenizer.model` this editor cannot parse falls back to the unmodified
/// load with one warning rather than failing the whole model, matching how
/// `llama3` handles a RoPE-scaling scheme it does not implement.
fn open_sentencepiece_processor(
    path: &Path,
    add_prefix_space: Option<bool>,
) -> Result<SentencePieceProcessor> {
    let open_unmodified = || {
        SentencePieceProcessor::open(path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.model: {}", e))
    };

    if add_prefix_space != Some(false) {
        return open_unmodified();
    }

    let raw = match std::fs::read(path) {
        Ok(raw) => raw,
        Err(e) => {
            tracing::warn!(
                "tokenizer_config.json sets add_prefix_space=false but {} could not be read \
                 ({e}); loading it without the override, so the first token of every prompt \
                 will carry a leading word-boundary marker",
                path.display()
            );
            return open_unmodified();
        }
    };

    match spm_proto::disable_add_dummy_prefix(&raw) {
        Ok(patched) => {
            // Deliberately not the same message the unmodified path raises: if
            // the rewrite ever produces something sentencepiece rejects, a
            // previously-loadable checkpoint turns into a load error, and the
            // operator needs to see that mlxcel edited the bytes.
            let processor =
                SentencePieceProcessor::from_serialized_proto(&patched).map_err(|e| {
                    anyhow::anyhow!(
                        "Failed to load tokenizer.model after clearing add_dummy_prefix                          (tokenizer_config.json sets add_prefix_space=false): {}",
                        e
                    )
                })?;
            tracing::debug!(
                "tokenizer.model loaded with add_dummy_prefix cleared, because                  tokenizer_config.json sets add_prefix_space=false"
            );
            Ok(processor)
        }
        Err(e) => {
            tracing::warn!(
                "tokenizer_config.json sets add_prefix_space=false but the SentencePiece model \
                 at {} could not be rewritten ({e}); loading it unchanged, so the first token \
                 of every prompt will carry a leading word-boundary marker",
                path.display()
            );
            open_unmodified()
        }
    }
}

/// Find a `.tiktoken` file in the model directory.
/// Tries `tiktoken.model` first, then any `*.tiktoken` file.
fn find_tiktoken_file(model_path: &Path) -> Option<std::path::PathBuf> {
    // Try tiktoken.model first (standard name used by some models)
    let tiktoken_model = model_path.join("tiktoken.model");
    if tiktoken_model.exists() {
        return Some(tiktoken_model);
    }

    // Try any *.tiktoken file
    let pattern = model_path.join("*.tiktoken");
    if let Ok(paths) = glob::glob(pattern.to_str()?) {
        return paths.flatten().next();
    }
    None
}

fn remote_tokenizer_repo_for_model_type(model_type: &str) -> Option<&'static str> {
    match model_type {
        "moondream3" => Some("moondream/starmie-v1"),
        _ => None,
    }
}

fn remote_tokenizer_repo_for_model(model_path: &Path) -> Option<&'static str> {
    let model_type = read_config_model_type(model_path)?;
    remote_tokenizer_repo_for_model_type(&model_type)
}

/// The directory name the Qwen4 release keeps its conventional Hugging Face
/// tokenizer and Jinja chat template under.
pub(crate) const TOKENIZER_COMPAT_DIR: &str = "tokenizer-compat";

/// `<model>/tokenizer-compat` when the checkpoint has no root
/// `tokenizer.json` but ships a conventional tokenizer there, as
/// `Qwen/Qwen4-35B-A3B` does (see its `README-tokenizer.md`,
/// <https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md>).
/// A root `tokenizer.json` always wins, so conversions that copied the
/// tokenizer to the root are unaffected.
///
/// Used by: [`load_tokenizer`], the chat-template loader
/// (`ChatTemplateProcessor::from_model_path`).
pub(crate) fn tokenizer_compat_dir(model_path: &Path) -> Option<std::path::PathBuf> {
    if model_path.join("tokenizer.json").exists() {
        return None;
    }
    let compat = model_path.join(TOKENIZER_COMPAT_DIR);
    compat.join("tokenizer.json").is_file().then_some(compat)
}

/// The `tokenizer.json` the loader reads for `model_path`: the root file, or
/// `tokenizer-compat/tokenizer.json` when only that one exists
/// ([`tokenizer_compat_dir`]). Callers that hash or re-read the tokenizer file
/// (the `--lang-bias` vocabulary cache key) must use this so they see the
/// bytes the loaded tokenizer came from.
///
/// Used by: `resolve_worker_token_bias`.
pub(crate) fn resolved_tokenizer_json_path(model_path: &Path) -> std::path::PathBuf {
    tokenizer_compat_dir(model_path)
        .unwrap_or_else(|| model_path.to_path_buf())
        .join("tokenizer.json")
}

pub(crate) fn read_config_model_type(model_path: &Path) -> Option<String> {
    let config_path = model_path.join("config.json");
    let content = std::fs::read_to_string(config_path).ok()?;
    let content = crate::models::sanitize_config_json(&content);
    let config = serde_json::from_str::<serde_json::Value>(&content).ok()?;
    config
        .get("model_type")
        .and_then(|value| value.as_str())
        .map(str::to_string)
}

/// Repos whose local `tokenizer.json` must be OVERRIDDEN (not merely used as
/// a fallback when absent).
///
/// The official `vikhyatk/moondream2` repository never removed its legacy
/// GPT-2/CodeGen tokenizer files, so a starmie-era snapshot (revision
/// 2025-06-21+) still ships a `tokenizer.json` that does NOT match its
/// weights; the shipped `moondream.py` loads `moondream/starmie-v1` from the
/// Hub instead. Loading the stale local file makes the numerically correct
/// forward pass consume and emit token ids from the wrong vocabulary, which
/// surfaces as pure garbage text (see `crate::moondream2_prompt`).
///
/// Returns the repo to fetch the real tokenizer from, or `None` when the
/// local `tokenizer.json` (if any) is trustworthy:
/// - the checkpoint is not a moondream2-family one, or
/// - it is a legacy-era moondream2 (GPT-2 tokenizer is correct), or
/// - the local `tokenizer.json` is already the starmie one (converted or
///   manually placed), so no fetch is needed.
fn remote_tokenizer_override_for_model(model_path: &Path) -> Option<&'static str> {
    let model_type = read_config_model_type(model_path)?;
    if !matches!(model_type.as_str(), "moondream1" | "moondream2") {
        return None;
    }
    if crate::moondream2_prompt::detect_moondream2_prompt_style(model_path)
        != crate::moondream2_prompt::Moondream2PromptStyle::StarmieTemplates
    {
        return None;
    }
    if let Ok(tokenizer_json) = std::fs::read_to_string(model_path.join("tokenizer.json"))
        && tokenizer_json.contains("<|md_reserved_0|>")
    {
        return None;
    }
    Some("moondream/starmie-v1")
}

fn download_remote_tokenizer(repo_id: &str) -> Result<tokenizers::Tokenizer> {
    // `--offline` / `LLAMA_ARG_OFFLINE` forbids every fetch, and this one is
    // reached from inside the loader rather than through the `-m` resolver, so
    // it consults the process-wide flag directly (issue #1434). Without this,
    // an air-gapped `--offline` run of a starmie-era moondream2 checkpoint
    // still tried to reach huggingface.co and failed to start.
    crate::downloader::ensure_online(&format!("the tokenizer for '{repo_id}'"))?;
    // Read through the HuggingFace cache only when another account cannot have
    // planted or changed the cached copy (issue #3570); otherwise it is
    // fetched again into a private temporary directory.
    let bytes = crate::downloader::trusted_hub_file_bytes(repo_id, "tokenizer.json")?;
    tokenizers::Tokenizer::from_bytes(bytes).map_err(|err| anyhow::anyhow!(err))
}

/// Build a JSON object for one of PLaMo's four special tokens, in the shape the
/// `tokenizers` crate expects inside the top-level `added_tokens` array.
fn plamo_added_token(id: u32, content: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "content": content,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
        "special": true,
    })
}

/// Build a HuggingFace [`tokenizers::Tokenizer`] for PLaMo's custom
/// `PlamoTokenizer` format.
///
/// PLaMo 2 checkpoints ship a `tokenizer.jsonl` Unigram vocabulary (one
/// `[token, score, type]` array per line, where the line index is the token id)
/// plus a `tokenization_plamo.py` reference, instead of a `tokenizer.json`,
/// SentencePiece `tokenizer.model`, or tiktoken vocab. The reference tokenizer
/// is a SentencePiece-style Unigram with byte fallback, run over the raw text
/// (no normalizer, no pre-tokenizer) using Viterbi (maximum-score) decoding;
/// 256 `<0xXX>` byte tokens cover any character the vocab does not.
///
/// We reconstruct that behavior with the `tokenizers` crate's Unigram model:
/// the vocab and scores load verbatim in token-id order, `byte_fallback` routes
/// uncovered characters through the `<0xXX>` tokens, and a `ByteFallback`
/// decoder reassembles those bytes (UTF-8, lossy) exactly like
/// `PlamoTokenizer.convert_tokens_to_string`. The four special tokens (unk=0,
/// bos=1, eos=2, pad=3) are also registered as added/special tokens so
/// `decode(skip_special_tokens=true)` can strip them and EOS detection matches.
///
/// Tokens a checkpoint declares past the jsonl vocabulary (PLaMo 2.1 VL's
/// `<siglip2:img>` 100000, `</siglip2:img>` 100001, `<plamo:image>` 100002 and
/// `<siglip2:dummy0..12>`, issue #1380) live only in `tokenizer_config.json`.
/// They are appended as special added tokens (see [`plamo_extra_added_tokens`])
/// so the image placeholder encodes to its own id instead of plain text.
///
/// Upstream reference:
/// https://huggingface.co/pfnet/plamo-2-1b/blob/main/tokenization_plamo.py
fn build_plamo_tokenizer(model_path: &Path) -> Result<tokenizers::Tokenizer> {
    use std::io::BufRead;

    let jsonl_path = model_path.join("tokenizer.jsonl");
    let file = std::fs::File::open(&jsonl_path)
        .map_err(|e| anyhow::anyhow!("Failed to open {:?}: {}", jsonl_path, e))?;
    let reader = std::io::BufReader::new(file);

    // The Unigram vocab in token-id order: vocab[i] = [token, score]. Each
    // jsonl line is a `[token, score, type]` array; the line index is the id.
    // Parse via serde_json so tokens containing quotes, backslashes, control
    // characters, or non-BMP code points are handled as real JSON, never
    // hand-formatted. The `type` field ("NORMAL" / "CONTROL" / "UNKNOWN" /
    // "BYTE") is informational: byte tokens stay in the vocab with their scores
    // so `byte_fallback` can resolve them, matching the Python tokenizer, which
    // keeps every entry addressable by id.
    let mut vocab: Vec<serde_json::Value> = Vec::new();
    let mut control_tokens: Vec<(u32, String)> = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line
            .map_err(|e| anyhow::anyhow!("Failed to read {:?} line {}: {}", jsonl_path, idx, e))?;
        if line.trim().is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(&line).map_err(|e| {
            anyhow::anyhow!(
                "Failed to parse {:?} line {} ({:?}): {}",
                jsonl_path,
                idx,
                line,
                e
            )
        })?;
        let entry = row.as_array().ok_or_else(|| {
            anyhow::anyhow!(
                "{:?} line {} is not a JSON array: {:?}",
                jsonl_path,
                idx,
                line
            )
        })?;
        let token = entry.first().and_then(|v| v.as_str()).ok_or_else(|| {
            anyhow::anyhow!(
                "{:?} line {} has no string token: {:?}",
                jsonl_path,
                idx,
                line
            )
        })?;
        let score = entry.get(1).and_then(|v| v.as_f64()).ok_or_else(|| {
            anyhow::anyhow!(
                "{:?} line {} has no numeric score: {:?}",
                jsonl_path,
                idx,
                line
            )
        })?;
        // `CONTROL` rows (PLaMo 3's `<|plamo:msg|>` = 19, `<|plamo:tag|>` = 16,
        // ...; PLaMo 2's reserved range) become special added tokens below.
        if entry.get(2).and_then(|v| v.as_str()) == Some("CONTROL") {
            control_tokens.push((vocab.len() as u32, token.to_string()));
        }
        vocab.push(serde_json::json!([token, score]));
    }

    if vocab.is_empty() {
        return Err(anyhow::anyhow!(
            "{:?} contained no vocab entries",
            jsonl_path
        ));
    }

    let extra_tokens = plamo_extra_added_tokens(model_path, vocab.len())?;
    let mut added_tokens = vec![
        plamo_added_token(0, "<|plamo:unk|>"),
        plamo_added_token(1, "<|plamo:bos|>"),
        plamo_added_token(2, "<|plamo:eos|>"),
        plamo_added_token(3, "<|plamo:pad|>"),
    ];
    // Every `CONTROL` row is a whole-string special token: the reference
    // scores them 0.0, so its Viterbi pass already encodes each as its single
    // id, and registering them makes `skip_special_tokens` drop them and the
    // chat stop id (`<|plamo:tag|>`) decode as a control marker. The four
    // fixed specials above are not repeated.
    added_tokens.extend(
        control_tokens
            .iter()
            .filter(|(id, _)| *id > 3)
            .map(|(id, content)| plamo_added_token(*id, content)),
    );
    added_tokens.extend(
        extra_tokens
            .iter()
            .map(|(id, content)| plamo_added_token(*id, content)),
    );
    let pre_tokenizer = plamo3_pre_tokenizer(model_path)?;

    // Raw text in, raw text out: no normalizer and no pre-tokenizer (PLaMo
    // tokens carry literal spaces, e.g. " of"/"  ", not SentencePiece `_`
    // markers), and a ByteFallback decoder mirrors `convert_tokens_to_string`.
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": null,
        "decoder": {"type": "ByteFallback"},
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": true,
            "vocab": vocab,
        },
    });

    let json_bytes = serde_json::to_vec(&tokenizer_json)
        .map_err(|e| anyhow::anyhow!("Failed to serialize PLaMo tokenizer.json: {}", e))?;

    let tokenizer = tokenizers::Tokenizer::from_bytes(json_bytes).map_err(|e| {
        anyhow::anyhow!(
            "Failed to build PLaMo tokenizer from {:?}: {}",
            jsonl_path,
            e
        )
    })?;
    // The `tokenizers` crate assigns added-token ids itself (one past the
    // vocabulary, in order); confirm it landed every declared id.
    for (id, content) in &extra_tokens {
        let assigned = tokenizer.token_to_id(content);
        if assigned != Some(*id) {
            return Err(anyhow::anyhow!(
                "PLaMo added token {content:?} declared at id {id} resolved to {assigned:?} in {:?}",
                model_path
            ));
        }
    }
    Ok(tokenizer)
}

/// Largest `break_around_*_threshold` accepted from `tokenizer_config.json`
/// (shipped checkpoints use 4 and 2).
const PLAMO3_MAX_BREAK_THRESHOLD: u64 = 256;

/// The boundary splits `Plamo3Tokenizer` inserts before its Unigram pass, as
/// a `tokenizers` pre-tokenizer, or `null` for any other PLaMo tokenizer.
///
/// `tokenization_plamo.py` (PLaMo 3) surrounds three kinds of span with a
/// private-use boundary character the Viterbi pass cannot cross, in this
/// order: every `<|plamo:...|>` string (64 characters at most), then runs of
/// one character repeated `break_around_repeated_chars_threshold` times or
/// more, then runs of at least `break_around_consecutive_spaces_threshold`
/// spaces (both from `tokenizer_config.json`; a missing threshold disables its
/// split). Two isolated `Split` steps reproduce those sequential
/// substitutions: each piece is then encoded on its own, exactly as a span
/// between two boundaries is. PLaMo 2's tokenizer has none of this, so it is
/// keyed on `tokenizer_class == "Plamo3Tokenizer"` and PLaMo 2 keeps no
/// pre-tokenizer.
///
/// A threshold above [`PLAMO3_MAX_BREAK_THRESHOLD`] is an error, not a clamp:
/// the repeated-character pattern `(.)\1{n-1,}` backtracks quadratically on
/// long runs, so an unbounded `tokenizer_config.json` value is a denial of
/// service against the tokenizer.
///
/// Used by: `build_plamo_tokenizer`.
fn plamo3_pre_tokenizer(model_path: &Path) -> Result<serde_json::Value> {
    let Some(config) = std::fs::read_to_string(model_path.join("tokenizer_config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
    else {
        return Ok(serde_json::Value::Null);
    };
    if config.get("tokenizer_class").and_then(|v| v.as_str()) != Some("Plamo3Tokenizer") {
        return Ok(serde_json::Value::Null);
    }
    let threshold = |key: &str| -> Result<Option<u64>> {
        let Some(n) = config.get(key).and_then(|v| v.as_u64()) else {
            return Ok(None);
        };
        if n > PLAMO3_MAX_BREAK_THRESHOLD {
            anyhow::bail!(
                "tokenizer_config.json {key} = {n} exceeds the maximum of {PLAMO3_MAX_BREAK_THRESHOLD}"
            );
        }
        Ok(Some(n).filter(|&n| n >= 1))
    };
    let split = |pattern: String| {
        serde_json::json!({
            "type": "Split",
            "pattern": {"Regex": pattern},
            "behavior": "Isolated",
            "invert": false,
        })
    };
    let mut steps = vec![split(r"<\|plamo:[^|\s]{0,64}\|>".to_string())];
    let mut runs = Vec::new();
    if let Some(n) = threshold("break_around_repeated_chars_threshold")? {
        runs.push(format!(r"(.)\1{{{},}}", n - 1));
    }
    if let Some(n) = threshold("break_around_consecutive_spaces_threshold")? {
        runs.push(format!(" {{{n},}}"));
    }
    if !runs.is_empty() {
        steps.push(split(runs.join("|")));
    }
    Ok(serde_json::json!({"type": "Sequence", "pretokenizers": steps}))
}

/// Added tokens a PLaMo checkpoint declares beyond its `tokenizer.jsonl`
/// vocabulary, as `(id, content)` in id order.
///
/// Read from `tokenizer_config.json`'s `added_tokens_decoder` (or the
/// `added_tokens.json` fallback, through [`read_added_tokens_sorted`]); entries
/// whose id is inside the vocabulary (the four fixed specials) are skipped.
/// When neither declares any, `additional_special_tokens` is assigned ids in
/// order from `vocab_len`, which is how `transformers` appends them. The ids
/// must continue the vocabulary without a gap: the `tokenizers` crate numbers
/// added tokens sequentially, so a gap would shift every later id.
///
/// Used by: `build_plamo_tokenizer`.
fn plamo_extra_added_tokens(model_path: &Path, vocab_len: usize) -> Result<Vec<(u32, String)>> {
    let mut extra: Vec<(u32, String)> = read_added_tokens_sorted(model_path)?
        .into_iter()
        .filter(|(id, _)| *id as usize >= vocab_len)
        .map(|(id, token)| (id, token.content))
        .collect();
    if extra.is_empty() {
        let config = std::fs::read_to_string(model_path.join("tokenizer_config.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok());
        let listed = config
            .as_ref()
            .and_then(|cfg| cfg.get("additional_special_tokens"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        for (offset, item) in listed.iter().enumerate() {
            let content = item
                .as_str()
                .or_else(|| item.get("content").and_then(|v| v.as_str()))
                .ok_or_else(|| {
                    anyhow::anyhow!("additional_special_tokens[{offset}] has no content")
                })?;
            extra.push(((vocab_len + offset) as u32, content.to_string()));
        }
    }
    for (expected, (id, content)) in (vocab_len..).zip(&extra) {
        if *id as usize != expected {
            return Err(anyhow::anyhow!(
                "PLaMo added token {content:?} has id {id}, but added ids must continue the \
                 {vocab_len}-row tokenizer.jsonl without a gap (expected {expected})"
            ));
        }
    }
    Ok(extra)
}

/// The pre-tokenization regex `Qwen2Tokenizer` splits on, copied verbatim from
/// `transformers/models/qwen2/tokenization_qwen2.py` (`PRETOKENIZE_REGEX`).
/// `Qwen2Converter` in `convert_slow_tokenizer.py` feeds exactly this string to
/// a `Split(behavior="isolated")` pre-tokenizer.
const QWEN2_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The `tokenizer_class` a slow-tokenizer directory (`vocab.json` +
/// `merges.txt`) declares in `tokenizer_config.json`, or `None` when either file
/// is missing or the config cannot be read.
fn slow_bpe_tokenizer_class(model_path: &Path) -> Option<String> {
    if !model_path.join("vocab.json").exists() || !model_path.join("merges.txt").exists() {
        return None;
    }
    read_tokenizer_class(model_path)
}

/// The `tokenizer_class` of `tokenizer_config.json`, or `None` when the file
/// or the key is missing or unreadable.
fn read_tokenizer_class(model_path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(model_path.join("tokenizer_config.json")).ok()?;
    let config = serde_json::from_str::<serde_json::Value>(&raw).ok()?;
    config
        .get("tokenizer_class")
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

/// Does this directory hold a Qwen2-family slow tokenizer (`vocab.json` +
/// `merges.txt`) rather than an exported `tokenizer.json`?
///
/// Both files plus a `tokenizer_class` naming the Qwen2 tokenizer are required.
/// The class check keeps this narrow: `vocab.json` and `merges.txt` are the
/// generic GPT-2 slow-tokenizer pair and other families that ship them (with a
/// different normalizer, pre-tokenizer regex, or prefix-space convention) must
/// not be silently tokenized with Qwen2's rules.
fn is_qwen2_slow_tokenizer_dir(model_path: &Path) -> bool {
    matches!(
        slow_bpe_tokenizer_class(model_path).as_deref(),
        Some("Qwen2Tokenizer") | Some("Qwen2TokenizerFast")
    )
}

/// Does this directory hold a GPT-2 slow tokenizer (`vocab.json` +
/// `merges.txt` with `tokenizer_class` `GPT2Tokenizer` / `GPT2TokenizerFast`)?
///
/// `Nikity/lille-130m-instruct` ships exactly this (issue #3569). Like the
/// Qwen2 check, the class must name GPT-2: the file pair alone says nothing
/// about the normalizer or the split regex, so a directory of another family
/// (or with no `tokenizer_config.json`) is left alone.
fn is_gpt2_slow_tokenizer_dir(model_path: &Path) -> bool {
    matches!(
        slow_bpe_tokenizer_class(model_path).as_deref(),
        Some("GPT2Tokenizer") | Some("GPT2TokenizerFast")
    )
}

/// Read a boolean key from `tokenizer_config.json`, `None` when the file, the
/// key, or a boolean value is absent.
fn tokenizer_config_bool(model_path: &Path, key: &str) -> Option<bool> {
    std::fs::read_to_string(model_path.join("tokenizer_config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|cfg| cfg.get(key).and_then(|v| v.as_bool()))
}

/// Read `vocab.json` + `merges.txt` and build the byte-level `BPE` model both
/// slow-tokenizer converters (`Qwen2Converter`, `GPT2Converter`) use: no unk
/// token, no subword prefix or suffix, `fuse_unk = false`, `byte_fallback =
/// false`. Returns the model and the base vocab size.
///
/// `vocab.json` is checked to be densely numbered first (see
/// [`validate_dense_vocab_ids`]); `family` only names the tokenizer in errors.
fn build_slow_byte_level_bpe(
    model_path: &Path,
    family: &str,
) -> Result<(tokenizers::models::bpe::BPE, u32)> {
    use tokenizers::models::bpe::BPE;

    let vocab_path = model_path.join("vocab.json");
    let merges_path = model_path.join("merges.txt");

    let vocab_raw = std::fs::read_to_string(&vocab_path)
        .map_err(|e| anyhow::anyhow!("Failed to read {:?}: {}", vocab_path, e))?;
    let vocab: HashMap<String, u32> = serde_json::from_str(&vocab_raw)
        .map_err(|e| anyhow::anyhow!("Failed to parse {:?}: {}", vocab_path, e))?;
    if vocab.is_empty() {
        return Err(anyhow::anyhow!("{:?} contained no entries", vocab_path));
    }
    validate_dense_vocab_ids(&vocab, &vocab_path)?;

    let merges_raw = std::fs::read_to_string(&merges_path)
        .map_err(|e| anyhow::anyhow!("Failed to read {:?}: {}", merges_path, e))?;
    let mut merges: Vec<(String, String)> = Vec::new();
    for line in merges_raw.lines() {
        // The first line is a `#version:` header in every GPT-2-style export.
        if line.is_empty() || line.starts_with("#version") {
            continue;
        }
        let Some((left, right)) = line.split_once(' ') else {
            return Err(anyhow::anyhow!(
                "{:?} line {:?} is not a `left right` merge pair",
                merges_path,
                line
            ));
        };
        merges.push((left.to_string(), right.to_string()));
    }
    if merges.is_empty() {
        return Err(anyhow::anyhow!("{:?} contained no merges", merges_path));
    }

    let base_vocab_size = vocab.len() as u32;
    // `BpeBuilder::vocab_and_merges` takes the crate's own `Vocab` alias
    // (an `AHashMap`), so re-collect rather than passing the `std` map.
    let vocab: tokenizers::models::bpe::Vocab = vocab.into_iter().collect();
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .fuse_unk(false)
        .byte_fallback(false)
        .continuing_subword_prefix(String::new())
        .end_of_word_suffix(String::new())
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to build {family} BPE model: {}", e))?;
    Ok((model, base_vocab_size))
}

/// Build a HuggingFace [`tokenizers::Tokenizer`] from a Qwen2 slow-tokenizer
/// directory (`vocab.json` + `merges.txt` + added tokens).
///
/// `nvidia/LocateAnything-3B` and its MLX conversions ship the slow-tokenizer
/// files only, so `Tokenizer::from_file` has nothing to read. Transformers
/// handles that by running `Qwen2Converter`
/// (`transformers/convert_slow_tokenizer.py`) at load time; this is the same
/// construction, component for component:
///
/// - model: byte-level `BPE` from `vocab.json` / `merges.txt`, no unk token,
///   no subword prefix or suffix, `fuse_unk = false`, `byte_fallback = false`;
/// - normalizer: `NFC`;
/// - pre-tokenizer: `Sequence[Split(PRETOKENIZE_REGEX, isolated), ByteLevel(add_prefix_space, use_regex = false)]`;
/// - decoder: `ByteLevel`;
/// - post-processor: `ByteLevel(trim_offsets = false)`.
///
/// `add_prefix_space` comes from `tokenizer_config.json` and defaults to
/// `false`, matching `getattr(self.original_tokenizer, "add_prefix_space", False)`
/// in the converter.
///
/// `vocab.json` is checked to be densely numbered (every id in `0..len` used
/// exactly once) before anything else is built, and a checkpoint that fails
/// that check is refused. `tokenizers` derives the first added-token id from
/// `BPE::get_vocab_size()`, which is `vocab.len()` no matter which ids the file
/// actually occupies, so a gap below `len` hands the first added token an id the
/// base vocab already owns: both contents then resolve to that id and the base
/// one stops decoding. The library exposes no way to steer that starting id, so
/// recomputing a base size here would not help and a sparse `vocab.json` simply
/// cannot be loaded soundly through this path.
///
/// The added tokens (`added_tokens.json`, or `added_tokens_decoder` in
/// `tokenizer_config.json` when it carries per-token flags) go through
/// [`register_slow_added_tokens`], and any of them claiming an id inside the
/// base vocab is refused.
fn build_qwen2_bpe_tokenizer(model_path: &Path) -> Result<tokenizers::Tokenizer> {
    use tokenizers::Tokenizer;

    let (model, base_vocab_size) = build_slow_byte_level_bpe(model_path, "Qwen2")?;

    let mut tokenizer = Tokenizer::new(model);
    // Set before any token is added: since tokenizers 0.23 the normalizer is
    // applied to added tokens as they are registered.
    tokenizer
        .with_normalizer(Some(tokenizers::normalizers::unicode::NFC))
        .map_err(|e| anyhow::anyhow!("Failed to set Qwen2 NFC normalizer: {}", e))?;

    let add_prefix_space = tokenizer_config_bool(model_path, "add_prefix_space").unwrap_or(false);

    let split = tokenizers::pre_tokenizers::split::Split::new(
        tokenizers::pre_tokenizers::split::SplitPattern::Regex(QWEN2_PRETOKENIZE_REGEX.to_string()),
        tokenizers::SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow::anyhow!("Failed to build Qwen2 Split pre-tokenizer: {}", e))?;
    let byte_level = tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
        add_prefix_space,
        /* trim_offsets */ true,
        /* use_regex */ false,
    );
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::sequence::Sequence::new(
        vec![split.into(), byte_level.into()],
    )));

    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer.with_post_processor(Some(
        tokenizers::processors::byte_level::ByteLevel::default().trim_offsets(false),
    ));

    register_slow_added_tokens(
        &mut tokenizer,
        model_path,
        base_vocab_size,
        InVocabAddedTokens::Refuse,
    )?;

    Ok(tokenizer)
}

/// Build a HuggingFace [`tokenizers::Tokenizer`] from a GPT-2 slow-tokenizer
/// directory (`vocab.json` + `merges.txt` + added tokens), issue #3569.
///
/// This is what transformers' `GPT2Tokenizer` builds from the same files (in
/// 5.x it constructs the `tokenizers` pipeline itself; 4.x ran
/// `GPT2Converter`), component for component:
///
/// - model: byte-level `BPE`, as [`build_slow_byte_level_bpe`] builds it;
/// - normalizer: none;
/// - pre-tokenizer and decoder: `ByteLevel(add_prefix_space, trim_offsets =
///   true, use_regex = true)`, so the GPT-2 split regex runs inside ByteLevel;
/// - post-processor: `ByteLevel(trim_offsets = false)`, or, when
///   `add_bos_token` / `add_eos_token` is true, the `TemplateProcessing`
///   transformers installs (see [`gpt2_bos_eos_template`]).
///
/// `add_prefix_space`, `add_bos_token` and `add_eos_token` come from
/// `tokenizer_config.json` and default to `false`, as `GPT2Tokenizer` does.
/// The named specials are resolved by [`gpt2_named_special_tokens`]. Lille sets `add_prefix_space: true`,
/// which is why `Hello` encodes as `ĠHello` (18435) there.
///
/// GPT-2 exports often list their specials in `vocab.json` as well as in
/// `added_tokens_decoder` (Lille's five sit at 32763..32767 in both). Such an
/// entry is accepted when `vocab.json` maps the same content to the same id
/// and refused otherwise.
fn build_gpt2_bpe_tokenizer(model_path: &Path) -> Result<tokenizers::Tokenizer> {
    use tokenizers::Tokenizer;

    let (model, base_vocab_size) = build_slow_byte_level_bpe(model_path, "GPT-2")?;
    let mut tokenizer = Tokenizer::new(model);

    let add_prefix_space = tokenizer_config_bool(model_path, "add_prefix_space").unwrap_or(false);
    let byte_level = tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
        add_prefix_space,
        /* trim_offsets */ true,
        /* use_regex */ true,
    );
    tokenizer.with_pre_tokenizer(Some(byte_level));
    tokenizer.with_decoder(Some(byte_level));

    register_slow_added_tokens(
        &mut tokenizer,
        model_path,
        base_vocab_size,
        InVocabAddedTokens::AcceptSameEntry,
    )?;
    let specials = gpt2_named_special_tokens(model_path);
    register_named_specials_in_vocab(&mut tokenizer, &specials.all, model_path)?;

    let add_bos = tokenizer_config_bool(model_path, "add_bos_token").unwrap_or(false);
    let add_eos = tokenizer_config_bool(model_path, "add_eos_token").unwrap_or(false);
    match gpt2_bos_eos_template(&tokenizer, model_path, &specials, add_bos, add_eos)? {
        Some(template) => {
            tokenizer.with_post_processor(Some(template));
        }
        None => {
            tokenizer.with_post_processor(Some(
                tokenizers::processors::byte_level::ByteLevel::default().trim_offsets(false),
            ));
        }
    }

    Ok(tokenizer)
}

/// The `TemplateProcessing` transformers' `update_post_processor` installs for
/// `add_bos_token` / `add_eos_token`: `{bos:0 }$A:0{ eos:0}` single and
/// `<single>{ bos:1} $B:1{ eos:1}` pair. `None` when neither flag applies.
///
/// As in transformers, a flag whose token is not declared (`null`) is dropped
/// with a warning. A declared token that is not in the vocabulary is refused:
/// transformers would append it under a new id the weights never saw.
fn gpt2_bos_eos_template(
    tokenizer: &tokenizers::Tokenizer,
    model_path: &Path,
    specials: &Gpt2NamedSpecials,
    add_bos: bool,
    add_eos: bool,
) -> Result<Option<tokenizers::processors::template::TemplateProcessing>> {
    let resolve =
        |enabled: bool, flag: &str, token: &Option<String>| -> Result<Option<(String, u32)>> {
            if !enabled {
                return Ok(None);
            }
            let Some(token) = token else {
                tracing::warn!(
                    model_path = %model_path.display(),
                    "{flag} is set but no matching special token is declared; ignoring {flag}"
                );
                return Ok(None);
            };
            let id = tokenizer.token_to_id(token).ok_or_else(|| {
                anyhow::anyhow!(
                    "{:?} sets {flag} but its token {:?} is not in the vocabulary",
                    model_path.join("tokenizer_config.json"),
                    token
                )
            })?;
            Ok(Some((token.clone(), id)))
        };
    let bos = resolve(add_bos, "add_bos_token", &specials.bos)?;
    let eos = resolve(add_eos, "add_eos_token", &specials.eos)?;
    if bos.is_none() && eos.is_none() {
        return Ok(None);
    }

    // The template is built from structured pieces, not from the
    // `"<token>:0 $A:0"` string form transformers uses. That string form
    // splits on spaces and `:` and reads a leading `$` as a sequence, so a
    // checkpoint whose `bos_token` is `$A` (or `$B`, `$0`, ...) would put the
    // input sequence in the template twice and silently duplicate every
    // encode, with or without special tokens, and a token holding a space or
    // a `:` would fail the load.
    let special = |token: &Option<(String, u32)>, type_id: u32| {
        token.as_ref().map(
            |(content, _)| tokenizers::processors::template::Piece::SpecialToken {
                id: content.clone(),
                type_id,
            },
        )
    };
    let sequence = |id: tokenizers::processors::template::Sequence, type_id: u32| {
        Some(tokenizers::processors::template::Piece::Sequence { id, type_id })
    };
    let template = |pieces: Vec<tokenizers::processors::template::Piece>| {
        serde_json::from_value::<tokenizers::processors::template::Template>(serde_json::to_value(
            pieces,
        )?)
    };
    let single_pieces: Vec<_> = [
        special(&bos, 0),
        sequence(tokenizers::processors::template::Sequence::A, 0),
        special(&eos, 0),
    ]
    .into_iter()
    .flatten()
    .collect();
    let pair_pieces: Vec<_> = single_pieces
        .iter()
        .cloned()
        .chain(
            [
                special(&bos, 1),
                sequence(tokenizers::processors::template::Sequence::B, 1),
                special(&eos, 1),
            ]
            .into_iter()
            .flatten(),
        )
        .collect();
    let single = template(single_pieces)
        .map_err(|e| anyhow::anyhow!("Failed to build the GPT-2 BOS/EOS template: {e}"))?;
    let pair = template(pair_pieces)
        .map_err(|e| anyhow::anyhow!("Failed to build the GPT-2 BOS/EOS template: {e}"))?;
    let mut special_tokens: Vec<(String, u32)> = bos.iter().chain(eos.iter()).cloned().collect();
    special_tokens.dedup();

    tokenizers::processors::template::TemplateProcessing::builder()
        .single(single)
        .pair(pair)
        .special_tokens(special_tokens)
        .build()
        .map(Some)
        .map_err(|e| anyhow::anyhow!("Failed to build the GPT-2 BOS/EOS post-processor: {e}"))
}

/// The named special tokens of a GPT-2 slow tokenizer, resolved the way
/// transformers' `GPT2Tokenizer` resolves them.
struct Gpt2NamedSpecials {
    /// `bos_token`, for the `add_bos_token` template.
    bos: Option<String>,
    /// `eos_token`, for the `add_eos_token` template.
    eos: Option<String>,
    /// Every named special: `bos_token`, `eos_token`, `unk_token`,
    /// `pad_token`, the extra special tokens and any model-specific ones,
    /// deduplicated in first-seen order.
    all: Vec<String>,
}

/// Resolve the named special tokens as transformers 5.x does.
///
/// `tokenizer_config.json` is the source. Only when it has no
/// `added_tokens_decoder` (the legacy layout) is `special_tokens_map.json`
/// read as well, and its values then override the config's. `bos_token`,
/// `eos_token` and `unk_token` default to `<|endoftext|>`, the
/// `GPT2Tokenizer` defaults, when no source has the key; an explicit `null`
/// means none. The extra specials are `extra_special_tokens` when it is a
/// non-empty list, otherwise the older `additional_special_tokens`; a dict
/// `extra_special_tokens` holds model-specific named tokens, whose values are
/// specials too. Each entry is a string or an `AddedToken`-style object.
fn gpt2_named_special_tokens(model_path: &Path) -> Gpt2NamedSpecials {
    let read = |name: &str| {
        std::fs::read_to_string(model_path.join(name))
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
    };
    let config = read("tokenizer_config.json");
    let legacy = config
        .as_ref()
        .is_none_or(|cfg| cfg.get("added_tokens_decoder").is_none());
    // Highest precedence first.
    let sources: Vec<serde_json::Value> = [
        if legacy {
            read("special_tokens_map.json")
        } else {
            None
        },
        config,
    ]
    .into_iter()
    .flatten()
    .collect();
    let content = |value: &serde_json::Value| -> Option<String> {
        let text = match value {
            serde_json::Value::String(s) => s.as_str(),
            serde_json::Value::Object(o) => o.get("content")?.as_str()?,
            _ => return None,
        };
        (!text.is_empty()).then(|| text.to_string())
    };
    let named = |key: &str, default: Option<&str>| -> Option<String> {
        match sources.iter().find_map(|source| source.get(key)) {
            Some(value) => content(value),
            None => default.map(str::to_string),
        }
    };

    let bos = named("bos_token", Some("<|endoftext|>"));
    let eos = named("eos_token", Some("<|endoftext|>"));
    let mut extras: Vec<String> = Vec::new();
    for source in &sources {
        let extra = source.get("extra_special_tokens");
        match extra {
            Some(serde_json::Value::Array(list)) if !list.is_empty() => {
                extras.extend(list.iter().filter_map(content));
            }
            Some(serde_json::Value::Object(map)) => {
                extras.extend(map.values().filter_map(content));
                if let Some(list) = source
                    .get("additional_special_tokens")
                    .and_then(|v| v.as_array())
                {
                    extras.extend(list.iter().filter_map(content));
                }
            }
            _ => {
                if let Some(list) = source
                    .get("additional_special_tokens")
                    .and_then(|v| v.as_array())
                {
                    extras.extend(list.iter().filter_map(content));
                }
            }
        }
    }

    let mut seen = std::collections::HashSet::new();
    let all: Vec<String> = [
        bos.clone(),
        eos.clone(),
        named("unk_token", Some("<|endoftext|>")),
        named("pad_token", None),
    ]
    .into_iter()
    .flatten()
    .chain(extras)
    .filter(|token| seen.insert(token.clone()))
    .collect();
    Gpt2NamedSpecials { bos, eos, all }
}

/// Register as special every named special token that `vocab.json` already
/// holds and the added tokens did not cover, as `GPT2Tokenizer` does. A
/// checkpoint without `added_tokens_decoder` would otherwise BPE-split
/// `<|endoftext|>` in text and keep it in `skip_special_tokens` decodes. The
/// token keeps its vocab id. A named token missing from `vocab.json` is
/// skipped with a warning rather than given an invented id.
fn register_named_specials_in_vocab(
    tokenizer: &mut tokenizers::Tokenizer,
    specials: &[String],
    model_path: &Path,
) -> Result<()> {
    let registered: std::collections::HashSet<String> = tokenizer
        .get_added_tokens_decoder()
        .into_values()
        .map(|token| token.content)
        .collect();
    let mut tokens = Vec::new();
    for content in specials {
        if registered.contains(content) {
            continue;
        }
        if tokenizers::Model::token_to_id(tokenizer.get_model(), content).is_none() {
            tracing::warn!(
                model_path = %model_path.display(),
                token = %content,
                "GPT-2 named special token is not in vocab.json; it is not registered"
            );
            continue;
        }
        tokens.push(tokenizers::AddedToken::from(content.clone(), true).normalized(false));
    }
    if !tokens.is_empty() {
        tokenizer
            .add_special_tokens(tokens)
            .map_err(|err| anyhow::anyhow!("failed to register named special tokens: {err}"))?;
    }
    Ok(())
}

/// How [`register_slow_added_tokens`] treats an added token whose id falls
/// inside the base `vocab.json`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InVocabAddedTokens {
    /// Refuse every such token (Qwen2: its added tokens always sit above the
    /// base vocab).
    Refuse,
    /// Accept it when `vocab.json` maps the same content to the same id, and
    /// refuse it otherwise. GPT-2 exports such as Lille's list their specials
    /// (32763..32767) in both `vocab.json` and `added_tokens_decoder`.
    AcceptSameEntry,
}

/// Register the checkpoint's added tokens (`added_tokens_decoder` or
/// `added_tokens.json`, see [`read_added_tokens_sorted`]) on a slow-tokenizer
/// build and verify every one landed on the id the checkpoint declares.
///
/// The added tokens are registered in ascending id order and then verified:
/// `tokenizers` assigns added-token ids sequentially from the base vocab size,
/// so an out-of-order id in the checkpoint would silently shift every later
/// token. LocateAnything's 1038 added tokens include the 1001 coordinate
/// tokens `<0>`..`<1000>` that carry its box output, so an off-by-one there
/// would corrupt every box rather than fail loudly. A token whose content is
/// already in the base vocab keeps that vocab id, which is why
/// [`InVocabAddedTokens::AcceptSameEntry`] requires the two to agree.
fn register_slow_added_tokens(
    tokenizer: &mut tokenizers::Tokenizer,
    model_path: &Path,
    base_vocab_size: u32,
    in_vocab: InVocabAddedTokens,
) -> Result<()> {
    let added = read_added_tokens_sorted(model_path)?;
    for (id, token) in &added {
        if *id >= base_vocab_size {
            continue;
        }
        let base_id = tokenizers::Model::token_to_id(tokenizer.get_model(), &token.content);
        let same_entry = base_id == Some(*id);
        if in_vocab == InVocabAddedTokens::Refuse || !same_entry {
            let detail = match (in_vocab, base_id) {
                (InVocabAddedTokens::Refuse, _) => String::new(),
                (_, Some(base_id)) => format!(", but vocab.json maps that content to {base_id}"),
                (_, None) => ", but vocab.json does not contain that content".to_string(),
            };
            return Err(anyhow::anyhow!(
                "Added token {:?} claims id {} which is inside the {} entry base vocab{}",
                token.content,
                id,
                base_vocab_size,
                detail
            ));
        }
    }

    // Register the added tokens a run at a time rather than one at a time.
    // Every `add_tokens` / `add_special_tokens` call ends in
    // `AddedVocabulary::refresh_added_tokens`, which rebuilds both
    // Aho-Corasick automatons over every token accumulated so far (and
    // `add_tokens` first clones the whole existing set), so N separate calls
    // cost N full rebuilds. Measured on the pinned `tokenizers` 0.22.2, release
    // build: 1000 entries took 162 ms one at a time against 0.5 ms batched,
    // 4000 took 2.42 s against 2.3 ms, and 16000 took 46.1 s against 10.4 ms,
    // a clean 4x per doubling. That made a checkpoint with a large
    // `added_tokens_decoder` able to wedge the loader for minutes with no error
    // and no timeout, and it cost LocateAnything's own 1038 tokens 175 ms
    // instead of 0.5 ms.
    //
    // The batches are consecutive runs of the same `special` flag, not one
    // specials group plus one normals group. Ids are handed out in the order
    // the tokens are passed, so regrouping `[A(special), B(normal),
    // C(special)]` declared as 5, 6, 7 would assign A=5, C=6, B=7 and silently
    // mis-map the vocabulary. Runs keep the sorted order intact: a uniformly
    // special checkpoint (LocateAnything, and the common case generally)
    // collapses to a single call, while a perfectly alternating one degrades to
    // the previous one-call-per-token cost without ever moving an id.
    for batch in added.chunk_by(|left, right| left.1.special == right.1.special) {
        let tokens = batch.iter().map(|(_, token)| token.clone());
        let registered = if batch[0].1.special {
            tokenizer.add_special_tokens(tokens)
        } else {
            tokenizer.add_tokens(tokens)
        };
        registered.map_err(|err| anyhow::anyhow!("failed to register added tokens: {err}"))?;
        for (id, token) in batch {
            let assigned = tokenizer.token_to_id(&token.content);
            if assigned != Some(*id) {
                return Err(anyhow::anyhow!(
                    "Added token {:?} landed at id {:?} but the checkpoint declares {}; \
                     the added-token ids in {:?} are not contiguous above the {} entry base vocab",
                    token.content,
                    assigned,
                    id,
                    model_path,
                    base_vocab_size
                ));
            }
        }
    }

    Ok(())
}

/// Reject a `vocab.json` whose ids are not exactly `0..len`.
///
/// The file is a `content -> id` map and nothing in the format forces those ids
/// to be dense, but `BPE::get_vocab_size()` reports `vocab.len()` and
/// `AddedVocabulary` starts handing out added-token ids from that number. A gap
/// below `len` therefore aliases: measured on `tokenizers` 0.22.2 with
/// `{"Ġ":0,"h":1,"Ġh":2,"i":3,"COLLIDE":5}` plus an added token declaring id 5,
/// the added token is assigned 5, the loader's contiguity check passes because
/// 5 is what the checkpoint declared, and afterwards `token_to_id` returns 5 for
/// both `COLLIDE` and the added token while `decode([5])` no longer yields
/// `COLLIDE`. The starting id cannot be overridden, so refusing the input is the
/// only sound outcome.
fn validate_dense_vocab_ids(vocab: &HashMap<String, u32>, vocab_path: &Path) -> Result<()> {
    let vocab_len = vocab.len();
    let mut owner: Vec<Option<&str>> = vec![None; vocab_len];
    // Sort so a malformed file always produces the same message, whatever order
    // the hash map happens to iterate in.
    let mut entries: Vec<(&str, u32)> = vocab
        .iter()
        .map(|(content, id)| (content.as_str(), *id))
        .collect();
    entries.sort_unstable_by(|left, right| (left.1, left.0).cmp(&(right.1, right.0)));

    let mut out_of_range: Option<(&str, u32)> = None;
    for (content, id) in entries {
        match owner.get_mut(id as usize) {
            None => {
                out_of_range.get_or_insert((content, id));
            }
            Some(slot) => {
                if let Some(previous) = slot.replace(content) {
                    return Err(anyhow::anyhow!(
                        "{:?} assigns id {} to both {:?} and {:?}; added-token ids are only \
                         unambiguous when every id below the {} entry count is used exactly once",
                        vocab_path,
                        id,
                        previous,
                        content,
                        vocab_len
                    ));
                }
            }
        }
    }

    let unused = owner.iter().position(Option::is_none);
    if unused.is_none() && out_of_range.is_none() {
        return Ok(());
    }
    let stray = out_of_range
        .map(|(content, id)| format!("{content:?} claims id {id}"))
        .unwrap_or_else(|| "no entry claims it".to_string());
    let gap = unused
        .map(|id| format!("id {id} is unused"))
        .unwrap_or_else(|| "every id below the count is used".to_string());
    Err(anyhow::anyhow!(
        "{:?} is not densely numbered: it holds {} entries so its ids must be exactly 0..{}, \
         but {} while {}. `tokenizers` starts assigning added-token ids at the entry count \
         regardless, so loading this would alias an added token onto an id the base vocab \
         already owns",
        vocab_path,
        vocab_len,
        vocab_len,
        gap,
        stray
    ))
}

/// Read the checkpoint's added tokens as `(id, AddedToken)` sorted by id.
///
/// `added_tokens_decoder` in `tokenizer_config.json` is preferred because it
/// carries the per-token `special` / `lstrip` / `rstrip` / `normalized` /
/// `single_word` flags; `added_tokens.json` is the flat `content -> id` map and
/// is used when the decoder table is absent. Every LocateAnything added token
/// is `normalized: false`, which is what keeps `<0>`..`<1000>` from being
/// rewritten by the NFC normalizer.
///
/// `special` defaults to `false` in both branches, matching HuggingFace's
/// `AddedToken` default. Defaulting it to `true` would be actively destructive:
/// `added_tokens.json` carries no flags at all, so every one of its entries
/// would be registered special, and `AddedVocabulary`'s `special_tokens_set` is
/// insert-only (see `demote_tool_parser_markers` and issue #778), so those
/// tokens would then be stripped from every `decode(.., skip_special_tokens =
/// true)` with no way to undo it. LocateAnything is unaffected either way: its
/// `added_tokens_decoder` carries an explicit `special` on all 1038 entries.
fn read_added_tokens_sorted(model_path: &Path) -> Result<Vec<(u32, tokenizers::AddedToken)>> {
    use tokenizers::AddedToken;

    let mut out: Vec<(u32, AddedToken)> = Vec::new();

    let config = std::fs::read_to_string(model_path.join("tokenizer_config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok());
    let decoder = config
        .as_ref()
        .and_then(|cfg| cfg.get("added_tokens_decoder"))
        .and_then(|v| v.as_object());

    if let Some(decoder) = decoder {
        out = added_tokens::parse_added_tokens_decoder(decoder)?;
    } else if let Ok(raw) = std::fs::read_to_string(model_path.join("added_tokens.json")) {
        let map: HashMap<String, u32> = serde_json::from_str(&raw)
            .map_err(|e| anyhow::anyhow!("Failed to parse added_tokens.json: {}", e))?;
        for (content, id) in map {
            out.push((id, AddedToken::from(content, false).normalized(false)));
        }
    }

    out.sort_by_key(|(id, _)| *id);
    Ok(out)
}

/// Repair Gemma-family `tokenizer.json` exports that dropped the
/// BOS-inserting post-processor (issue #686).
///
/// `tokenizer_class: "GemmaTokenizer"` semantics in transformers prepend
/// `<bos>` on every encode with special tokens (`add_bos_token` defaults to
/// true), and Gemma model quality collapses without it: measured on the #686
/// docs corpus, dropping BOS costs gemma-3-4b ~3.6 nats/token and
/// gemma-4-12b ~6.6 nats/token of teacher-forced NLL. Gemma 3 checkpoints
/// ship a `TemplateProcessing` post-processor that inserts `<bos>`, but
/// current Gemma 4 exports ship a passthrough post-processor, so every
/// raw-text path (CLI `generate`, `/v1/completions`, teacher-forced scoring)
/// silently ran BOS-less. Chat-template paths were unaffected because the
/// Gemma 4 template emits `{{ bos_token }}` itself.
///
/// The repair installs the exact `TemplateProcessing` Gemma 3 ships
/// (`<bos> $A` single, `<bos> $A <bos>:1 $B:1` pair) when ALL hold:
/// - `tokenizer_config.json` declares a Gemma tokenizer class, or an
///   explicit `"add_bos_token": true`;
/// - `add_bos_token` is not explicitly `false`;
/// - the configured `bos_token` resolves to a vocab id; and
/// - an encode probe shows the loaded post-processor does NOT already
///   insert that id (so correct exports such as Gemma 3 are untouched).
fn ensure_bos_post_processor(tokenizer: &mut tokenizers::Tokenizer, model_path: &Path) {
    let config_path = model_path.join("tokenizer_config.json");
    let Ok(raw) = std::fs::read_to_string(&config_path) else {
        return;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return;
    };

    let add_bos = config.get("add_bos_token").and_then(|v| v.as_bool());
    if add_bos == Some(false) {
        return;
    }
    let tokenizer_class = config
        .get("tokenizer_class")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let is_gemma_class = matches!(tokenizer_class, "GemmaTokenizer" | "GemmaTokenizerFast");
    if add_bos != Some(true) && !is_gemma_class {
        return;
    }

    // bos_token is either a plain string or an AddedToken-style object.
    let bos_token = match config.get("bos_token") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Object(o)) => o
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    };
    if bos_token.is_empty() {
        return;
    }
    let Some(bos_id) = tokenizer.token_to_id(&bos_token) else {
        return;
    };

    // Probe: a correct export already inserts BOS on encode-with-specials.
    if let Ok(probe) = tokenizer.encode("bos probe", true)
        && probe.get_ids().first() == Some(&bos_id)
    {
        return;
    }

    let template = tokenizers::processors::template::TemplateProcessing::builder()
        .try_single(format!("{bos_token} $A"))
        .and_then(|builder| builder.try_pair(format!("{bos_token} $A {bos_token}:1 $B:1")))
        .and_then(|builder| {
            builder
                .special_tokens(vec![(bos_token.clone(), bos_id)])
                .build()
                .map_err(|e| e.to_string())
        });
    match template {
        Ok(template) => {
            tokenizer.with_post_processor(Some(template));
            tracing::info!(
                model_path = %model_path.display(),
                bos_token,
                bos_id,
                "tokenizer.json lacks the Gemma BOS post-processor; installed \
                 the standard `<bos> $A` TemplateProcessing (issue #686)"
            );
        }
        Err(err) => {
            tracing::warn!(
                model_path = %model_path.display(),
                error = %err,
                "failed to install the Gemma BOS post-processor; raw-text \
                 encodes will remain BOS-less"
            );
        }
    }
}

/// DiffusionGemma tool-parser / reasoning-channel markers that must decode as
/// visible text rather than being stripped as special tokens.
///
/// `<|tool_call>` / `<tool_call|>` / `<|"|>` frame the pipe-delimited Gemma 4
/// tool-call format (`server::tool_calls::formats::try_gemma4`); `<|channel>`
/// / `<channel|>` frame the reasoning channel
/// (`server::thinking_budget::resolve_thinking_token_ids`,
/// `server::chat_template`). All five ship together in the DiffusionGemma
/// `tokenizer.json` as `special: true` added tokens (issue #778).
const DIFFUSION_GEMMA_TOOL_PARSER_MARKERS: [&str; 5] = [
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "<|channel>",
    "<channel|>",
];

/// Demote the DiffusionGemma tool-parser markers from `special: true` to
/// `special: false` inside a parsed `tokenizer.json` document, in place.
///
/// WHY this must happen before the tokenizer is deserialized, not after:
/// `tokenizers::Tokenizer::decode(ids, skip_special_tokens=true)` strips any
/// token the `AddedVocabulary` has recorded in its `special_tokens_set`. That
/// set is insert-only: once a content string is registered special, nothing
/// in the crate's public API (`add_tokens`, `add_special_tokens`, ...) ever
/// removes it, because `add_tokens` only ever *inserts* into
/// `special_tokens_set` and re-adding the same content with `special: false`
/// is a no-op for that set. `AddedVocabulary`'s `Deserialize` path rebuilds
/// the vocabulary from scratch by replaying `add_tokens` over each
/// `added_tokens` entry's own `special` field, so the only reliable point to
/// flip the flag is in the raw JSON, before that rebuild runs.
///
/// Demoted tokens remain ordinary added tokens (still `special: false`, not
/// removed), so they still encode atomically and never split across the BPE
/// encoder; they just stop being skipped by `decode(...,
/// skip_special_tokens=true)`, so `server::tool_calls::parser::parse_tool_calls`
/// can see them in generated text.
///
/// Only markers that are both present and currently special are touched, so
/// a future checkpoint that ships a subset of the five (or none) is handled
/// without error. Returns the list of marker strings that were demoted; an
/// empty result means the document was left untouched.
fn demote_tool_parser_markers(tokenizer_json: &mut serde_json::Value) -> Vec<String> {
    let mut demoted = Vec::new();
    let Some(added_tokens) = tokenizer_json
        .get_mut("added_tokens")
        .and_then(|v| v.as_array_mut())
    else {
        return demoted;
    };

    for entry in added_tokens.iter_mut() {
        let Some(obj) = entry.as_object_mut() else {
            continue;
        };
        let is_marker = obj
            .get("content")
            .and_then(|v| v.as_str())
            .is_some_and(|content| DIFFUSION_GEMMA_TOOL_PARSER_MARKERS.contains(&content));
        if !is_marker {
            continue;
        }
        if obj.get("special").and_then(|v| v.as_bool()) != Some(true) {
            continue;
        }
        obj.insert("special".to_string(), serde_json::Value::Bool(false));
        if let Some(content) = obj.get("content").and_then(|v| v.as_str()) {
            demoted.push(content.to_string());
        }
    }

    demoted
}

/// Build the HuggingFace tokenizer for a DiffusionGemma checkpoint, demoting
/// the tool-parser markers (see [`demote_tool_parser_markers`]) before the
/// `tokenizers::Tokenizer` is deserialized from the patched JSON bytes.
fn build_diffusion_gemma_tokenizer(tokenizer_json_path: &Path) -> Result<tokenizers::Tokenizer> {
    let raw = std::fs::read_to_string(tokenizer_json_path)
        .map_err(|e| anyhow::anyhow!("Failed to read {:?}: {}", tokenizer_json_path, e))?;
    let mut json: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| anyhow::anyhow!("Failed to parse {:?}: {}", tokenizer_json_path, e))?;

    let demoted = demote_tool_parser_markers(&mut json);
    if !demoted.is_empty() {
        tracing::info!(
            tokenizer_json = %tokenizer_json_path.display(),
            markers = ?demoted,
            "demoted DiffusionGemma tool-parser markers from special to non-special \
             added tokens so skip-special decode retains them (issue #778)"
        );
    }

    let bytes = serde_json::to_vec(&json)
        .map_err(|e| anyhow::anyhow!("Failed to re-serialize {:?}: {}", tokenizer_json_path, e))?;
    tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| anyhow::anyhow!(e))
}

/// `true` when `config.json`'s `model_type` identifies a DiffusionGemma
/// checkpoint (text-only exports use `diffusion_gemma_text`; matches the
/// detection table in `crate::models::detection`).
fn is_diffusion_gemma_model(model_path: &Path) -> bool {
    matches!(
        read_config_model_type(model_path).as_deref(),
        Some("diffusion_gemma") | Some("diffusion_gemma_text")
    )
}

/// Drop the padding and truncation a `tokenizer.json` may carry.
///
/// `transformers`' fast tokenizers never apply them on a plain encode: the
/// serialized values only seed defaults, and every call re-sets padding and
/// truncation from its own (off by default) arguments. The `tokenizers` crate
/// applies them on every `encode` instead. A checkpoint that serializes
/// `padding: Fixed(9000)` (Nemotron-Parse does) would otherwise turn every
/// prompt into 9000 ids, and a serialized `max_length` would silently cut
/// long prompts.
pub(crate) fn clear_serialized_padding_and_truncation(tokenizer: &mut tokenizers::Tokenizer) {
    tokenizer.with_padding(None);
    // Clearing truncation cannot fail: only a `Some` config is validated.
    let _ = tokenizer.with_truncation(None);
}

pub fn load_tokenizer(model_path: &Path) -> Result<MlxcelTokenizer> {
    // Model-specific override: some official checkpoints ship a stale
    // tokenizer.json that does not match their weights (starmie-era
    // moondream2). The real tokenizer must be resolved from the Hub (cached
    // in the HuggingFace cache after the first fetch) before the local file is considered.
    if let Some(repo_id) = remote_tokenizer_override_for_model(model_path) {
        let tokenizer = download_remote_tokenizer(repo_id).map_err(|err| {
            anyhow::anyhow!(
                "This moondream2 checkpoint pairs starmie-era weights with a stale legacy \
                 tokenizer.json; its text is only coherent with the {repo_id} tokenizer. \
                 Resolving that tokenizer failed: {err}. If this host is offline, download \
                 https://huggingface.co/{repo_id}/resolve/main/tokenizer.json and place it \
                 in {model_path:?} as tokenizer.json."
            )
        })?;
        return Ok(MlxcelTokenizer::HuggingFace(tokenizer));
    }

    // A slow-only class whose `tokenizer.json` can only be a conversion loads
    // the SentencePiece model instead (issues #4246, #4264).
    if prefers_sentencepiece_model(model_path) {
        if model_path.join("tokenizer.json").exists() {
            tracing::info!(
                model = %model_path.display(),
                "loading tokenizer.model and ignoring tokenizer.json, which is a lossy \
                 conversion for this tokenizer_class; structured outputs and --lang-bias are \
                 not available"
            );
        }
        return load_sentencepiece_tokenizer(model_path);
    }

    // Try HuggingFace tokenizer.json first
    let tokenizer_json_path = model_path.join("tokenizer.json");
    if tokenizer_json_path.exists() {
        let mut tokenizer = if is_diffusion_gemma_model(model_path) {
            build_diffusion_gemma_tokenizer(&tokenizer_json_path)?
        } else {
            tokenizers::Tokenizer::from_file(&tokenizer_json_path)
                .map_err(|e| anyhow::anyhow!(e))?
        };
        clear_serialized_padding_and_truncation(&mut tokenizer);
        // Added tokens declared only in tokenizer_config.json (Granite Vision's
        // `<image>`, issue #1683) are registered the way transformers does.
        added_tokens::reconcile_config_added_tokens(&mut tokenizer, model_path);
        ensure_bos_post_processor(&mut tokenizer, model_path);
        return Ok(MlxcelTokenizer::HuggingFace(tokenizer));
    }

    // Qwen4-35B-A3B's official repository ships no root `tokenizer.json`: its
    // reference tokenizer is remote Python code over `tiktoken.model`, which
    // mlxcel does not run. The conventional tokenizer lives in
    // `tokenizer-compat/` (issue #3767).
    if let Some(compat_dir) = tokenizer_compat_dir(model_path) {
        let mut tokenizer = tokenizers::Tokenizer::from_file(compat_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e))?;
        clear_serialized_padding_and_truncation(&mut tokenizer);
        added_tokens::reconcile_config_added_tokens(&mut tokenizer, &compat_dir);
        ensure_bos_post_processor(&mut tokenizer, &compat_dir);
        return Ok(MlxcelTokenizer::HuggingFace(tokenizer));
    }

    // Fall back to SentencePiece tokenizer.model
    if model_path.join("tokenizer.model").exists() {
        return load_sentencepiece_tokenizer(model_path);
    }

    // A Whisper MLX export ships the openai/whisper rank file
    // (`multilingual.tiktoken` / `gpt2.tiktoken`) instead of tokenizer.json.
    // Its layout is neither tiktoken family below: the generic loader fails on
    // its `=` placeholder line and would misnumber the Whisper special tokens.
    if read_config_model_type(model_path).as_deref() == Some("whisper") {
        return Ok(MlxcelTokenizer::HuggingFace(
            crate::models::whisper::rank_file_tokenizer_for_dir(model_path)?,
        ));
    }

    // Fall back to tiktoken (.tiktoken files)
    if let Some(tiktoken_path) = find_tiktoken_file(model_path) {
        let tokenizer = TiktokenTokenizer::from_file(&tiktoken_path, model_path)?;
        return Ok(MlxcelTokenizer::Tiktoken(tokenizer));
    }

    // Fall back to PLaMo's `tokenizer.jsonl` (a Unigram vocab shipped instead
    // of tokenizer.json / tokenizer.model; see build_plamo_tokenizer).
    if model_path.join("tokenizer.jsonl").exists() {
        return Ok(MlxcelTokenizer::HuggingFace(build_plamo_tokenizer(
            model_path,
        )?));
    }

    // Fall back to the GPT-2-style slow-tokenizer pair (`vocab.json` +
    // `merges.txt`) that Qwen2-family repositories ship when they never
    // exported a fast tokenizer.
    if is_qwen2_slow_tokenizer_dir(model_path) {
        return Ok(MlxcelTokenizer::HuggingFace(build_qwen2_bpe_tokenizer(
            model_path,
        )?));
    }

    if let Some(repo_id) = remote_tokenizer_repo_for_model(model_path) {
        let tokenizer = download_remote_tokenizer(repo_id).map_err(|err| {
            anyhow::anyhow!(
                "Failed to resolve fallback tokenizer {} for {:?}: {}",
                repo_id,
                model_path,
                err
            )
        })?;
        return Ok(MlxcelTokenizer::HuggingFace(tokenizer));
    }

    // GPT-2 slow-tokenizer pair (issue #3569). Tried after every other format
    // and after the model-type remote fallback, so it only claims directories
    // nothing else loads, and only when `tokenizer_class` names GPT-2.
    if is_gpt2_slow_tokenizer_dir(model_path) {
        return Ok(MlxcelTokenizer::HuggingFace(build_gpt2_bpe_tokenizer(
            model_path,
        )?));
    }

    Err(anyhow::anyhow!(
        "No tokenizer found in {:?} (tried tokenizer.json, tokenizer.model, *.tiktoken, tokenizer.jsonl, and vocab.json + merges.txt with a Qwen2Tokenizer or GPT2Tokenizer tokenizer_class)",
        model_path
    ))
}

#[cfg(test)]
mod contains_id_tests;

#[cfg(test)]
#[path = "plamo3_tokenizer_tests.rs"]
mod plamo3_tokenizer_tests;

#[cfg(test)]
mod thinking_markers_tests;

#[cfg(test)]
mod tests {
    use super::{
        MlxcelTokenizer, build_gpt2_bpe_tokenizer, build_qwen2_bpe_tokenizer,
        is_gpt2_slow_tokenizer_dir, is_qwen2_slow_tokenizer_dir, load_tokenizer,
        parse_special_tokens, read_added_tokens_sorted, remote_tokenizer_override_for_model,
        remote_tokenizer_repo_for_model, remote_tokenizer_repo_for_model_type,
    };
    use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE};

    /// A `tokenizer.json` that serializes fixed padding and a max length
    /// (Nemotron-Parse ships `padding: Fixed(9000)`) must encode like
    /// `transformers` does: neither is applied to a plain encode.
    #[test]
    fn serialized_padding_and_truncation_are_not_applied_on_load() {
        let dir = tempfile::tempdir().expect("temp dir");
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": {"direction": "Right", "max_length": 2, "strategy": "LongestFirst", "stride": 0},
            "padding": {"strategy": {"Fixed": 16}, "direction": "Right", "pad_to_multiple_of": null,
                        "pad_id": 0, "pad_type_id": 0, "pad_token": "<pad>"},
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"<pad>": 0, "a": 1, "b": 2, "c": 3}, "unk_token": "<pad>"}
        });
        std::fs::write(dir.path().join("tokenizer.json"), json.to_string()).unwrap();
        let tokenizer = load_tokenizer(dir.path()).expect("tokenizer loads");
        assert_eq!(tokenizer.encode("a b c", false).unwrap(), vec![1, 2, 3]);
    }

    /// Write a minimal Qwen2 slow-tokenizer directory: a byte-level `vocab.json`
    /// covering the ASCII letters plus a `Ġ` (space) marker, one merge, and two
    /// added tokens above the base vocab.
    fn write_qwen2_slow_tokenizer_dir(dir: &std::path::Path, tokenizer_class: &str) {
        std::fs::create_dir_all(dir).unwrap();

        // Byte-level alphabet: the tokens the ByteLevel pre-tokenizer emits for
        // " hi" are "Ġ", "h", "i" (and "Ġh" once the merge applies).
        let mut vocab = serde_json::Map::new();
        let mut next = 0u64;
        for token in ["Ġ", "h", "i", "!", "Ġh", "a", "b"] {
            vocab.insert(token.to_string(), serde_json::json!(next));
            next += 1;
        }
        let base = next as u32;
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::to_string(&serde_json::Value::Object(vocab)).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\nĠ h\n").unwrap();

        let config = serde_json::json!({
            "tokenizer_class": tokenizer_class,
            "add_prefix_space": false,
            "added_tokens_decoder": {
                base.to_string(): {
                    "content": "<|im_start|>",
                    "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": false, "special": true
                },
                (base + 1).to_string(): {
                    "content": "<0>",
                    "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": false, "special": true
                }
            }
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
    }

    /// Write a Qwen2 slow-tokenizer directory with an explicit `vocab.json` id
    /// assignment and an explicit `added_tokens_decoder`, for the cases that
    /// need to control both rather than take the well-formed defaults above.
    fn write_qwen2_dir_with_vocab(
        dir: &std::path::Path,
        vocab_pairs: &[(&str, u32)],
        added_tokens_decoder: serde_json::Value,
    ) {
        std::fs::create_dir_all(dir).unwrap();

        let mut vocab = serde_json::Map::new();
        for (content, id) in vocab_pairs {
            vocab.insert((*content).to_string(), serde_json::json!(id));
        }
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::to_string(&serde_json::Value::Object(vocab)).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\nĠ h\n").unwrap();

        let config = serde_json::json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "add_prefix_space": false,
            "added_tokens_decoder": added_tokens_decoder,
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("mlxcel-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn detects_a_qwen2_slow_tokenizer_directory() {
        let dir = temp_dir("qwen2-slow");
        write_qwen2_slow_tokenizer_dir(&dir, "Qwen2Tokenizer");
        assert!(is_qwen2_slow_tokenizer_dir(&dir));

        // A different family that happens to ship the same GPT-2 file pair must
        // not be tokenized with Qwen2's rules.
        let other = temp_dir("gpt2-slow");
        write_qwen2_slow_tokenizer_dir(&other, "GPT2Tokenizer");
        assert!(!is_qwen2_slow_tokenizer_dir(&other));

        // Missing merges.txt disqualifies the directory.
        let partial = temp_dir("qwen2-partial");
        write_qwen2_slow_tokenizer_dir(&partial, "Qwen2Tokenizer");
        std::fs::remove_file(partial.join("merges.txt")).unwrap();
        assert!(!is_qwen2_slow_tokenizer_dir(&partial));

        for path in [dir, other, partial] {
            let _ = std::fs::remove_dir_all(path);
        }
    }

    /// Issue #3569: a `GPT2Tokenizer` slow-file directory (Lille 130M ships
    /// only `vocab.json` + `merges.txt`) loads, and the Qwen2 detector still
    /// refuses it so it is not tokenized with Qwen2's NFC + split regex.
    #[test]
    fn load_tokenizer_builds_a_gpt2_slow_tokenizer() {
        let dir = temp_dir("gpt2-load");
        write_qwen2_slow_tokenizer_dir(&dir, "GPT2Tokenizer");
        assert!(is_gpt2_slow_tokenizer_dir(&dir));
        assert!(!is_qwen2_slow_tokenizer_dir(&dir));

        let tokenizer = load_tokenizer(&dir).expect("a GPT2Tokenizer directory must load");
        let hf = tokenizer.hf_tokenizer().expect("HuggingFace backend");
        assert_eq!(hf.token_to_id("<|im_start|>"), Some(7));
        assert_eq!(hf.token_to_id("<0>"), Some(8));

        // `add_prefix_space: false`: " hi" keeps its own space and merges.
        let encoded = hf.encode(" hi", false).expect("encode");
        assert_eq!(encoded.get_tokens(), &["Ġh".to_string(), "i".to_string()]);
        assert_eq!(hf.decode(encoded.get_ids(), false).unwrap(), " hi");
        // An added special is matched whole.
        assert_eq!(tokenizer.encode("<0> hi", false).unwrap(), vec![8, 4, 2]);
        // `add_bos_token` is unset, so nothing is prepended.
        assert_eq!(tokenizer.encode(" hi", true).unwrap(), vec![4, 2]);
        assert_eq!(tokenizer.bos_token_id(), None);

        // Other classes and directories without the class are not GPT-2.
        let qwen = temp_dir("gpt2-load-qwen");
        write_qwen2_slow_tokenizer_dir(&qwen, "Qwen2Tokenizer");
        assert!(!is_gpt2_slow_tokenizer_dir(&qwen));
        let bare = temp_dir("gpt2-load-bare");
        write_qwen2_slow_tokenizer_dir(&bare, "GPT2Tokenizer");
        std::fs::remove_file(bare.join("tokenizer_config.json")).unwrap();
        assert!(!is_gpt2_slow_tokenizer_dir(&bare));
        let err = load_tokenizer(&bare).err().expect("no class, no tokenizer");
        assert!(err.to_string().contains("No tokenizer found"), "{err}");

        for path in [dir, qwen, bare] {
            let _ = std::fs::remove_dir_all(path);
        }
    }

    /// Write a Whisper MLX export's tokenizer side: `config.json` and a rank
    /// file shaped like openai/whisper's (256 single bytes, two-byte tokens,
    /// and for `multilingual.tiktoken` the closing `=` placeholder rank).
    fn write_whisper_rank_file_dir(
        dir: &std::path::Path,
        n_vocab: i32,
        name: &str,
        n_ranks: usize,
    ) {
        use base64::Engine;
        let engine = base64::engine::general_purpose::STANDARD;
        let placeholder = name == "multilingual.tiktoken";
        let real = n_ranks - usize::from(placeholder);
        let singles = (0..=255u8).map(|b| vec![b]);
        let pairs = (0..=255u8).flat_map(|a| (0..=255u8).map(move |b| vec![a, b]));
        let mut out: String = singles
            .chain(pairs)
            .take(real)
            .enumerate()
            .map(|(rank, token)| format!("{} {rank}\n", engine.encode(token)))
            .collect();
        if placeholder {
            out.push_str(&format!("= {real}\n"));
        }
        std::fs::write(dir.join(name), out).unwrap();
        let config = serde_json::json!({
            "model_type": "whisper", "n_mels": 80, "n_audio_ctx": 1500, "n_audio_state": 384,
            "n_audio_head": 6, "n_audio_layer": 4, "n_vocab": n_vocab, "n_text_ctx": 448,
            "n_text_state": 384, "n_text_head": 6, "n_text_layer": 4,
            "quantization": { "group_size": 64, "bits": 4 }
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    }

    /// A Whisper MLX export (`mlx-community/whisper-*-4bit`) ships
    /// `multilingual.tiktoken` or `gpt2.tiktoken` and no `tokenizer.json`. The
    /// server's tokenizer must load it with openai/whisper's numbering instead
    /// of sending it to the HunYuan rank-file reader, which stopped the server
    /// at startup on the file's `= 50256` placeholder line.
    #[test]
    fn load_tokenizer_reads_a_whisper_rank_file() {
        let dir = temp_dir("whisper-multilingual");
        write_whisper_rank_file_dir(&dir, 51865, "multilingual.tiktoken", 50257);
        let tokenizer = load_tokenizer(&dir).expect("a Whisper rank file must load");
        let hf = tokenizer.hf_tokenizer().expect("HuggingFace backend");
        assert_eq!(hf.token_to_id("<|endoftext|>"), Some(50257));
        assert_eq!(hf.token_to_id("<|startoftranscript|>"), Some(50258));
        assert_eq!(hf.token_to_id("<|en|>"), Some(50259));
        assert_eq!(hf.token_to_id("<|notimestamps|>"), Some(50363));
        assert_eq!(hf.get_vocab_size(true), 51865);
        let ids = hf.encode(" hi", false).unwrap().get_ids().to_vec();
        assert_eq!(hf.decode(&ids, false).unwrap(), " hi");

        let en = temp_dir("whisper-english");
        write_whisper_rank_file_dir(&en, 51864, "gpt2.tiktoken", 50256);
        let tokenizer = load_tokenizer(&en).expect("an English-only rank file must load");
        let hf = tokenizer.hf_tokenizer().expect("HuggingFace backend");
        assert_eq!(hf.token_to_id("<|endoftext|>"), Some(50256));
        assert_eq!(hf.token_to_id("<|notimestamps|>"), Some(50362));

        // The rank file the vocabulary needs is missing: a Whisper error, not
        // the HunYuan reader on whatever `.tiktoken` happens to be there.
        let wrong = temp_dir("whisper-wrong-file");
        write_whisper_rank_file_dir(&wrong, 51865, "gpt2.tiktoken", 50256);
        let err = load_tokenizer(&wrong)
            .err()
            .expect("no multilingual.tiktoken");
        assert!(err.to_string().contains("multilingual.tiktoken"), "{err}");

        for path in [dir, en, wrong] {
            let _ = std::fs::remove_dir_all(path);
        }
    }

    /// `add_prefix_space` and `add_bos_token` from `tokenizer_config.json` are
    /// honored, and a special listed in both `vocab.json` and
    /// `added_tokens_decoder` under the same id (Lille's layout) is accepted
    /// and treated as special.
    #[test]
    fn gpt2_slow_tokenizer_honors_prefix_space_bos_and_in_vocab_specials() {
        let dir = temp_dir("gpt2-flags");
        write_qwen2_dir_with_vocab(
            &dir,
            &[("Ġ", 0), ("h", 1), ("i", 2), ("Ġh", 3), ("<|bos|>", 4)],
            serde_json::json!({
                "4": { "content": "<|bos|>", "special": true, "normalized": false }
            }),
        );
        let config = serde_json::json!({
            "tokenizer_class": "GPT2Tokenizer",
            "add_prefix_space": true,
            "add_bos_token": true,
            "bos_token": "<|bos|>",
            "added_tokens_decoder": {
                "4": { "content": "<|bos|>", "special": true, "normalized": false }
            }
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();

        let tokenizer = load_tokenizer(&dir).expect("build");
        // The prefix space turns "hi" into "Ġh i"; BOS leads with specials.
        assert_eq!(tokenizer.encode("hi", false).unwrap(), vec![3, 2]);
        assert_eq!(tokenizer.encode("hi", true).unwrap(), vec![4, 3, 2]);
        assert_eq!(tokenizer.bos_token_id(), Some(4));
        // The in-vocab special splits out of text and is skipped on decode.
        assert_eq!(tokenizer.encode("<|bos|>hi", false).unwrap(), vec![4, 3, 2]);
        assert_eq!(tokenizer.decode(&[4, 3, 2], true).unwrap(), " hi");

        // `add_bos_token` naming a token the vocab lacks is refused.
        let config = serde_json::json!({
            "tokenizer_class": "GPT2Tokenizer",
            "add_bos_token": true,
            "bos_token": "<|missing|>",
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
        let err = build_gpt2_bpe_tokenizer(&dir).expect_err("unknown bos must be refused");
        assert!(err.to_string().contains("<|missing|>"), "{err}");

        let _ = std::fs::remove_dir_all(dir);
    }

    /// An added token whose id is inside the base vocab is accepted only when
    /// `vocab.json` maps that content to the same id. A conflicting id would
    /// otherwise leave the declared id decoding as the base entry while the
    /// added content encodes to a different id.
    #[test]
    fn gpt2_slow_tokenizer_refuses_conflicting_in_vocab_added_tokens() {
        let vocab: &[(&str, u32)] = &[("Ġ", 0), ("h", 1), ("i", 2), ("Ġh", 3), ("<|eot|>", 4)];
        for (decoder, expected) in [
            // Content not in vocab.json at all, id owned by "i".
            (
                serde_json::json!({"2": {"content": "<|x|>", "special": true}}),
                "does not contain that content",
            ),
            // Content in vocab.json under a different id.
            (
                serde_json::json!({"1": {"content": "<|eot|>", "special": true}}),
                "maps that content to 4",
            ),
        ] {
            let dir = temp_dir("gpt2-conflict");
            write_qwen2_dir_with_vocab(&dir, vocab, decoder.clone());
            let config = serde_json::json!({
                "tokenizer_class": "GPT2Tokenizer",
                "added_tokens_decoder": decoder,
            });
            std::fs::write(
                dir.join("tokenizer_config.json"),
                serde_json::to_string(&config).unwrap(),
            )
            .unwrap();
            let err = load_tokenizer(&dir)
                .err()
                .expect("a conflicting added-token id must be refused");
            let message = format!("{err:#}");
            assert!(
                message.contains("inside the 5 entry base vocab"),
                "{message}"
            );
            assert!(message.contains(expected), "{message}");
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Without `added_tokens_decoder`, the named specials (`bos`/`eos`/`unk`
    /// default to `<|endoftext|>`, plus `pad_token` and
    /// `additional_special_tokens`) that `vocab.json` holds are registered as
    /// special at their vocab ids, as transformers' `GPT2Tokenizer` does.
    #[test]
    fn gpt2_slow_tokenizer_registers_named_specials_from_the_vocab() {
        let dir = temp_dir("gpt2-named");
        write_qwen2_dir_with_vocab(
            &dir,
            &[
                ("Ġ", 0),
                ("h", 1),
                ("i", 2),
                ("Ġh", 3),
                ("<|endoftext|>", 4),
                ("<|user|>", 5),
                ("<|pad|>", 6),
            ],
            serde_json::json!({}),
        );
        let config = serde_json::json!({
            "tokenizer_class": "GPT2Tokenizer",
            "pad_token": {"content": "<|pad|>"},
            "additional_special_tokens": ["<|user|>", "<|not-in-vocab|>"],
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();

        let tokenizer = load_tokenizer(&dir).expect("build");
        assert_eq!(
            tokenizer
                .encode("<|user|> hi<|endoftext|><|pad|>", false)
                .unwrap(),
            vec![5, 3, 2, 4, 6]
        );
        assert_eq!(tokenizer.decode(&[5, 3, 2, 4, 6], true).unwrap(), " hi");
        assert_eq!(tokenizer.vocab_size(), 7, "no id is invented");

        let _ = std::fs::remove_dir_all(dir);
    }

    /// `add_eos_token` appends EOS like transformers' `update_post_processor`,
    /// a flag whose token is `null` is dropped instead of failing the load, and
    /// in the legacy layout (no `added_tokens_decoder`) `special_tokens_map.json`
    /// overrides the config while a non-empty `extra_special_tokens` list
    /// replaces `additional_special_tokens`.
    #[test]
    fn gpt2_slow_tokenizer_honors_add_eos_and_the_legacy_special_tokens_map() {
        let dir = temp_dir("gpt2-eos");
        write_qwen2_dir_with_vocab(
            &dir,
            &[
                ("Ġ", 0),
                ("h", 1),
                ("i", 2),
                ("Ġh", 3),
                ("<|endoftext|>", 4),
                ("<|eos|>", 5),
                ("<|extra|>", 6),
                ("<|old|>", 7),
            ],
            serde_json::json!({}),
        );
        let write_config = |config: serde_json::Value| {
            std::fs::write(
                dir.join("tokenizer_config.json"),
                serde_json::to_string(&config).unwrap(),
            )
            .unwrap();
        };
        write_config(serde_json::json!({
            "tokenizer_class": "GPT2Tokenizer",
            "add_bos_token": true,
            "add_eos_token": true,
            "bos_token": null,
            "eos_token": "<|endoftext|>",
            "extra_special_tokens": ["<|extra|>"],
            "additional_special_tokens": ["<|old|>"],
        }));
        std::fs::write(
            dir.join("special_tokens_map.json"),
            r#"{"eos_token": {"content": "<|eos|>"}}"#,
        )
        .unwrap();

        let tokenizer = load_tokenizer(&dir).expect("a null bos_token must not fail the load");
        // The map's eos wins in the legacy layout; no BOS since bos is null.
        assert_eq!(tokenizer.encode(" hi", true).unwrap(), vec![3, 2, 5]);
        assert_eq!(tokenizer.encode(" hi", false).unwrap(), vec![3, 2]);
        // `<|extra|>` is special. `<|old|>` was replaced, so it is ordinary
        // text, and with no unk token its unknown bytes encode to nothing,
        // exactly as transformers 5.24.1 gives `[]` for this fixture.
        assert_eq!(tokenizer.encode("<|extra|>", false).unwrap(), vec![6]);
        assert_eq!(
            tokenizer.encode("<|old|>", false).unwrap(),
            Vec::<u32>::new()
        );

        // With an `added_tokens_decoder`, the map is not read: eos is the
        // config's `<|endoftext|>`.
        write_config(serde_json::json!({
            "tokenizer_class": "GPT2Tokenizer",
            "add_eos_token": true,
            "eos_token": "<|endoftext|>",
            "added_tokens_decoder": {
                "4": {"content": "<|endoftext|>", "special": true}
            },
        }));
        let tokenizer = load_tokenizer(&dir).expect("build");
        assert_eq!(tokenizer.encode(" hi", true).unwrap(), vec![3, 2, 4]);

        let _ = std::fs::remove_dir_all(dir);
    }

    /// A BOS/EOS token whose text looks like template syntax (`$A`, a space,
    /// a `:`) is still a single special token in the post-processor. Parsing
    /// the transformers-style template string instead made `$A` a second copy
    /// of the input sequence, duplicating every encode, and failed the load
    /// for the other two.
    #[test]
    fn gpt2_slow_tokenizer_template_treats_bos_eos_text_literally() {
        for (token, flag) in [
            ("$A", "add_bos_token"),
            ("$B", "add_eos_token"),
            ("<a b>", "add_bos_token"),
            ("<a:b>", "add_eos_token"),
        ] {
            let dir = temp_dir("gpt2-template-literal");
            write_qwen2_dir_with_vocab(
                &dir,
                &[("Ġ", 0), ("h", 1), ("i", 2), ("Ġh", 3), (token, 4)],
                serde_json::json!({}),
            );
            let token_key = if flag == "add_bos_token" {
                "bos_token"
            } else {
                "eos_token"
            };
            let config = serde_json::json!({
                "tokenizer_class": "GPT2Tokenizer",
                flag: true,
                token_key: token,
            });
            std::fs::write(
                dir.join("tokenizer_config.json"),
                serde_json::to_string(&config).unwrap(),
            )
            .unwrap();

            let tokenizer =
                load_tokenizer(&dir).unwrap_or_else(|err| panic!("{token:?} must load: {err:#}"));
            let expected = if flag == "add_bos_token" {
                vec![4, 3, 2]
            } else {
                vec![3, 2, 4]
            };
            assert_eq!(
                tokenizer.encode(" hi", true).unwrap(),
                expected,
                "{token:?}"
            );
            assert_eq!(
                tokenizer.encode(" hi", false).unwrap(),
                vec![3, 2],
                "{token:?}"
            );
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn builds_a_qwen2_tokenizer_from_vocab_and_merges() {
        let dir = temp_dir("qwen2-build");
        write_qwen2_slow_tokenizer_dir(&dir, "Qwen2Tokenizer");

        let tokenizer = build_qwen2_bpe_tokenizer(&dir).expect("build");

        // Added tokens must land on the ids the checkpoint declares, because
        // `tokenizers` assigns them sequentially from the base vocab size.
        assert_eq!(tokenizer.token_to_id("<|im_start|>"), Some(7));
        assert_eq!(tokenizer.token_to_id("<0>"), Some(8));

        // The merge `Ġ h` applies, so " hi" is ["Ġh", "i"] and not ["Ġ","h","i"].
        let encoded = tokenizer.encode(" hi", false).expect("encode");
        assert_eq!(encoded.get_tokens(), &["Ġh".to_string(), "i".to_string()]);

        // ByteLevel decoding restores the original text, including the space.
        let decoded = tokenizer.decode(encoded.get_ids(), false).expect("decode");
        assert_eq!(decoded, " hi");

        // An added token is matched whole rather than split into base pieces.
        let encoded = tokenizer.encode("<0>hi", false).expect("encode");
        assert_eq!(encoded.get_ids().first(), Some(&8));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_added_token_ids_that_do_not_continue_the_base_vocab() {
        let dir = temp_dir("qwen2-badids");
        write_qwen2_slow_tokenizer_dir(&dir, "Qwen2Tokenizer");
        // Renumber the added tokens so they leave a gap above the base vocab.
        let config = serde_json::json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "added_tokens_decoder": {
                "99": { "content": "<|im_start|>", "special": true, "normalized": false }
            }
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();

        let err = build_qwen2_bpe_tokenizer(&dir).expect_err("must refuse a shifted id");
        assert!(
            err.to_string().contains("declares 99"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn added_tokens_decoder_defaults_special_to_false() {
        // HuggingFace's `AddedToken` defaults `special=False`, so an entry that
        // omits the key must not be registered special. Defaulting the other
        // way is unrecoverable: `AddedVocabulary`'s special set is insert-only
        // (issue #778), so the token would be stripped from every
        // `skip_special_tokens` decode with no way to demote it afterwards.
        let dir = temp_dir("qwen2-special-default");
        write_qwen2_slow_tokenizer_dir(&dir, "Qwen2Tokenizer");
        let config = serde_json::json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "added_tokens_decoder": {
                "7": { "content": "<|im_start|>", "normalized": false, "special": true },
                // No `special` key at all: this is the default under test.
                "8": { "content": "<0>", "normalized": false }
            }
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();

        let parsed = read_added_tokens_sorted(&dir).expect("read added tokens");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].0, 7);
        assert!(parsed[0].1.special, "an explicit special:true must survive");
        assert_eq!(parsed[1].0, 8);
        assert!(
            !parsed[1].1.special,
            "a missing `special` key must default to non-special"
        );

        let tokenizer = build_qwen2_bpe_tokenizer(&dir).expect("build");
        let decoder = tokenizer.get_added_tokens_decoder();
        assert!(decoder.get(&7).expect("<|im_start|> entry").special);
        assert!(!decoder.get(&8).expect("<0> entry").special);

        // The consequence that matters: the real control token is stripped from
        // a skip-special decode while the content-bearing token survives.
        assert_eq!(tokenizer.decode(&[7, 8], true).expect("decode"), "<0>");
        assert_eq!(
            tokenizer.decode(&[7, 8], false).expect("decode"),
            "<|im_start|><0>"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn added_tokens_json_fallback_tokens_are_not_special() {
        // `added_tokens.json` is a flat `content -> id` map that carries no
        // flags, so nothing there justifies marking an entry special. Forcing
        // `special = true` here would silently strip every added token of a
        // Qwen2-family checkpoint that ships only this file.
        let dir = temp_dir("qwen2-added-tokens-json");
        write_qwen2_slow_tokenizer_dir(&dir, "Qwen2Tokenizer");
        // Drop `added_tokens_decoder` so the fallback branch is the one taken.
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"tokenizer_class":"Qwen2Tokenizer","add_prefix_space":false}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("added_tokens.json"),
            r#"{"<|im_start|>":7,"<0>":8}"#,
        )
        .unwrap();

        let parsed = read_added_tokens_sorted(&dir).expect("read added tokens");
        assert_eq!(parsed.len(), 2);
        assert!(parsed.iter().all(|(_, token)| !token.special));
        // `normalized(false)` still applies, which is what keeps `<0>` intact
        // through the NFC normalizer.
        assert!(parsed.iter().all(|(_, token)| !token.normalized));

        let tokenizer = build_qwen2_bpe_tokenizer(&dir).expect("build");
        let decoder = tokenizer.get_added_tokens_decoder();
        assert!(!decoder.get(&7).expect("<|im_start|> entry").special);
        assert!(!decoder.get(&8).expect("<0> entry").special);
        // Nothing was registered special, so a skip-special decode is lossless.
        assert_eq!(
            tokenizer.decode(&[7, 8], true).expect("decode"),
            "<|im_start|><0>"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_a_vocab_json_whose_ids_are_not_dense() {
        // Five entries but id 4 unused, so `COLLIDE` sits on 5.
        // `BPE::get_vocab_size()` reports the entry count regardless, so
        // `tokenizers` would assign the first added token id 5 as well: a
        // checkpoint declaring 5 passes the contiguity check while `COLLIDE`
        // and the added token end up sharing the id and `decode([5])` stops
        // returning `COLLIDE`. The starting id cannot be steered, so the only
        // sound answer is to refuse the file.
        let dir = temp_dir("qwen2-sparse-vocab");
        write_qwen2_dir_with_vocab(
            &dir,
            &[("Ġ", 0), ("h", 1), ("Ġh", 2), ("i", 3), ("COLLIDE", 5)],
            serde_json::json!({
                "5": { "content": "<x>", "special": true, "normalized": false }
            }),
        );

        let err = build_qwen2_bpe_tokenizer(&dir).expect_err("must refuse a sparse vocab.json");
        let message = err.to_string();
        assert!(
            message.contains("is not densely numbered"),
            "unexpected error: {err}"
        );
        assert!(
            message.contains("id 4 is unused"),
            "the gap must be named: {err}"
        );
        assert!(
            message.contains("\"COLLIDE\" claims id 5"),
            "the stray entry must be named: {err}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_a_vocab_json_that_assigns_one_id_twice() {
        // A duplicate leaves the same hole a gap does: four entries covering
        // only three ids means id 3 is free for an added token to alias onto.
        let dir = temp_dir("qwen2-duplicate-vocab-id");
        write_qwen2_dir_with_vocab(
            &dir,
            &[("Ġ", 0), ("h", 1), ("Ġh", 2), ("i", 2)],
            serde_json::json!({}),
        );

        let err = build_qwen2_bpe_tokenizer(&dir).expect_err("must refuse a duplicated id");
        let message = err.to_string();
        assert!(
            message.contains("assigns id 2 to both"),
            "unexpected error: {err}"
        );
        assert!(
            message.contains("\"i\"") && message.contains("Ġh"),
            "both colliding contents must be named: {err}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_dense_vocab_registers_every_added_token_at_its_declared_id() {
        // The happy path the density check must not break: a well-formed
        // checkpoint still builds, and each added token answers to exactly the
        // id its `added_tokens_decoder` declares in both directions.
        let dir = temp_dir("qwen2-dense-vocab");
        let declared = [
            (7u32, "<|im_start|>"),
            (8, "<|im_end|>"),
            (9, "<0>"),
            (10, "<1>"),
            (11, "<2>"),
            (12, "<3>"),
        ];
        let mut decoder = serde_json::Map::new();
        for (id, content) in declared {
            decoder.insert(
                id.to_string(),
                serde_json::json!({
                    "content": content, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true
                }),
            );
        }
        write_qwen2_dir_with_vocab(
            &dir,
            &[
                ("Ġ", 0),
                ("h", 1),
                ("i", 2),
                ("!", 3),
                ("Ġh", 4),
                ("a", 5),
                ("b", 6),
            ],
            serde_json::Value::Object(decoder),
        );

        let tokenizer = build_qwen2_bpe_tokenizer(&dir).expect("build");
        for (id, content) in declared {
            assert_eq!(
                tokenizer.token_to_id(content),
                Some(id),
                "{content:?} must answer to its declared id"
            );
            assert_eq!(
                tokenizer.decode(&[id], false).expect("decode"),
                content,
                "id {id} must decode back to {content:?}"
            );
        }

        // The base vocab is untouched: nothing was aliased onto its ids.
        assert_eq!(tokenizer.token_to_id("Ġh"), Some(4));
        assert_eq!(tokenizer.token_to_id("b"), Some(6));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn mixed_special_and_plain_added_tokens_land_on_their_declared_ids() {
        // Added tokens are registered a run at a time (one call per consecutive
        // block of equal `special`) instead of one call per token, because each
        // call rebuilds the added-vocabulary automatons from scratch. Ids are
        // handed out in the order tokens are passed, so regrouping them into a
        // specials batch plus a normals batch would renumber every token that
        // crosses a boundary. This sequence alternates six times, which is the
        // shape that would break under that regrouping.
        let dir = temp_dir("qwen2-mixed-added");
        let declared: [(u32, &str, bool); 9] = [
            (7, "<a>", true),
            (8, "<b>", false),
            (9, "<c>", true),
            (10, "<d>", true),
            (11, "<e>", false),
            (12, "<f>", false),
            (13, "<g>", true),
            (14, "<h>", false),
            (15, "<i>", true),
        ];
        let mut decoder = serde_json::Map::new();
        for (id, content, special) in declared {
            decoder.insert(
                id.to_string(),
                serde_json::json!({
                    "content": content, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": special
                }),
            );
        }
        write_qwen2_dir_with_vocab(
            &dir,
            &[
                ("Ġ", 0),
                ("h", 1),
                ("i", 2),
                ("!", 3),
                ("Ġh", 4),
                ("a", 5),
                ("b", 6),
            ],
            serde_json::Value::Object(decoder),
        );

        let tokenizer = build_qwen2_bpe_tokenizer(&dir).expect("build");
        let added = tokenizer.get_added_tokens_decoder();
        for (id, content, special) in declared {
            assert_eq!(
                tokenizer.token_to_id(content),
                Some(id),
                "{content:?} must keep its declared id across the run boundary"
            );
            let entry = added.get(&id).expect("added token entry");
            assert_eq!(entry.content, content, "id {id} must hold {content:?}");
            assert_eq!(
                entry.special, special,
                "{content:?} must keep its declared special flag"
            );
        }

        // The flags survive where they are observable: a skip-special decode
        // drops exactly the special half of the sequence.
        let ids: Vec<u32> = declared.iter().map(|(id, _, _)| *id).collect();
        let kept: String = declared
            .iter()
            .filter(|(_, _, special)| !special)
            .map(|(_, content, _)| *content)
            .collect();
        assert_eq!(tokenizer.decode(&ids, true).expect("decode"), kept);
        assert_eq!(
            tokenizer.decode(&ids, false).expect("decode"),
            declared.iter().map(|(_, c, _)| *c).collect::<String>()
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn remote_tokenizer_repo_for_model_type_matches_moondream3() {
        assert_eq!(
            remote_tokenizer_repo_for_model_type("moondream3"),
            Some("moondream/starmie-v1")
        );
        assert_eq!(remote_tokenizer_repo_for_model_type("llama"), None);
    }

    #[test]
    fn remote_tokenizer_repo_for_model_reads_config_json_model_type() {
        let temp_dir =
            std::env::temp_dir().join(format!("mlxcel-tokenizer-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        std::fs::write(
            temp_dir.join("config.json"),
            r#"{"model_type":"moondream3"}"#,
        )
        .unwrap();

        assert_eq!(
            remote_tokenizer_repo_for_model(&temp_dir),
            Some("moondream/starmie-v1")
        );

        let _ = std::fs::remove_dir_all(temp_dir);
    }

    // ------------------------------------------------------------------
    // Starmie-era moondream2 tokenizer override
    // ------------------------------------------------------------------

    fn override_test_dir(files: &[(&str, &str)]) -> std::path::PathBuf {
        let temp_dir = std::env::temp_dir().join(format!(
            "mlxcel-tokenizer-override-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_dir).unwrap();
        for (name, content) in files {
            std::fs::write(temp_dir.join(name), content).unwrap();
        }
        temp_dir
    }

    #[test]
    fn override_fires_for_starmie_era_moondream2_with_stale_local_tokenizer() {
        // The real 2025-06-21 snapshot shape: model_type moondream1,
        // moondream.py naming the starmie repo, and the STALE legacy GPT-2
        // tokenizer.json next to it. The stale file must be overridden.
        let dir = override_test_dir(&[
            ("config.json", r#"{"model_type":"moondream1"}"#),
            (
                "moondream.py",
                "self.tokenizer = Tokenizer.from_pretrained(\"moondream/starmie-v1\")",
            ),
            ("tokenizer.json", r#"{"model":{"vocab":{"!":0}}}"#),
        ]);
        assert_eq!(
            remote_tokenizer_override_for_model(&dir),
            Some("moondream/starmie-v1")
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn override_skipped_when_local_tokenizer_is_already_starmie() {
        let dir = override_test_dir(&[
            ("config.json", r#"{"model_type":"moondream1"}"#),
            (
                "moondream.py",
                "self.tokenizer = Tokenizer.from_pretrained(\"moondream/starmie-v1\")",
            ),
            (
                "tokenizer.json",
                r#"{"added_tokens":[{"id":1,"content":"<|md_reserved_0|>"}]}"#,
            ),
        ]);
        assert_eq!(remote_tokenizer_override_for_model(&dir), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn override_skipped_for_legacy_era_moondream2() {
        // 2025-01-09 .. 2025-04-14 snapshots: the GPT-2 tokenizer in the
        // checkpoint is the correct one, so no override.
        let dir = override_test_dir(&[
            ("config.json", r#"{"model_type":"moondream1"}"#),
            (
                "moondream.py",
                "self.tokenizer = Tokenizer.from_pretrained(\n    \"vikhyatk/moondream2\", revision=\"2025-01-09\"\n)",
            ),
            ("tokenizer.json", r#"{"model":{"vocab":{"!":0}}}"#),
        ]);
        assert_eq!(remote_tokenizer_override_for_model(&dir), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn override_skipped_for_non_moondream2_models() {
        // Even with a starmie-looking moondream.py present, other model types
        // never trigger the moondream2 override.
        let dir = override_test_dir(&[
            ("config.json", r#"{"model_type":"llama"}"#),
            (
                "moondream.py",
                "self.tokenizer = Tokenizer.from_pretrained(\"moondream/starmie-v1\")",
            ),
        ]);
        assert_eq!(remote_tokenizer_override_for_model(&dir), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    // ------------------------------------------------------------------
    // ThinkingMarkers / infer_thinking_markers
    //
    // We can't easily construct full `MlxcelTokenizer` instances backed by
    // real model files inside unit tests, so these cases build minimal HF
    // tokenizers with explicit added vocab. The shape mirrors what the
    // production loader produces for each family:
    //
    // - Qwen3 / Exaone / GLM / Hunyuan / Nemotron-H — `<think>` and
    //   `</think>` registered as added tokens.
    // - longcat — `<longcat_think>` / `</longcat_think>` added tokens.
    // - Gemma 4 — `<|channel>` / `<channel|>` added tokens; the literal
    //   `thought` continuation goes through the BPE encoder, which we seed
    //   with a vocab entry to keep the test deterministic.
    // ------------------------------------------------------------------

    fn mlxcel_with_added(tokens: &[&str]) -> MlxcelTokenizer {
        // Minimal BPE base; the underlying model never produces tokens
        // because the test only inspects added-vocab lookups.
        let mut hf = Tokenizer::new(BPE::default());
        let added: Vec<AddedToken> = tokens
            .iter()
            .map(|s| AddedToken::from(*s, /*special=*/ true))
            .collect();
        hf.add_tokens(added).expect("added tokens register");
        MlxcelTokenizer::HuggingFace(hf)
    }

    /// A Laguna-shaped tokenizer: the BOS spelling is `〈|EOS|〉` and the
    /// post-processor prepends it on every `encode(_, true)`.
    fn mlxcel_with_bos_template(bos: &str) -> MlxcelTokenizer {
        let mut hf = Tokenizer::new(BPE::default());
        hf.add_tokens([AddedToken::from("a", false)])
            .expect("added token registers");
        hf.add_special_tokens([AddedToken::from(bos, true)])
            .expect("special token registers");
        let bos_id = hf.token_to_id(bos).expect("bos registered");
        let template = tokenizers::processors::template::TemplateProcessing::builder()
            .try_single(format!("{bos} $A"))
            .unwrap()
            .special_tokens(vec![(bos.to_string(), bos_id)])
            .build()
            .unwrap();
        hf.with_post_processor(Some(template));
        MlxcelTokenizer::HuggingFace(hf)
    }

    #[test]
    fn prompt_carries_bos_recognizes_tokenizer_bos_string() {
        let bos = "〈|EOS|〉";
        let tok = mlxcel_with_bos_template(bos);
        let bos_id = tok.bos_token_id().expect("template prepends the bos");

        // The tokenizer's own spelling counts, in addition to the literal rule.
        assert!(tok.prompt_carries_bos(&format!("{bos}a")));
        assert!(tok.prompt_carries_bos("<bos>a"));
        assert!(tok.prompt_carries_bos("<s>a"));
        assert!(!tok.prompt_carries_bos("a"));
        assert!(!tok.prompt_carries_bos(&format!("a{bos}")));

        // Suppressing `add_special` on such a prompt yields exactly one bos id.
        let prompt = format!("{bos}a");
        let ids = tok
            .encode(&prompt, !tok.prompt_carries_bos(&prompt))
            .unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == bos_id).count(), 1);
        assert_eq!(ids.first(), Some(&bos_id));
        // Without the rule the post-processor would double it.
        let doubled = tok.encode(&prompt, true).unwrap();
        assert_eq!(doubled.iter().filter(|&&id| id == bos_id).count(), 2);

        // A tokenizer that prepends nothing never claims a bos prefix.
        let bare = mlxcel_with_added(&["<think>"]);
        assert!(!bare.prompt_carries_bos("<think>a"));
        assert!(bare.prompt_carries_bos("<bos>a"));
    }

    /// The Llama 3 lineage is the family this rule changes outside Laguna: the
    /// chat template opens with `{{- bos_token }}` and the checkpoint's
    /// `TemplateProcessing` post-processor prepends `<|begin_of_text|>` again,
    /// so every chat prompt used to carry two BOS ids. `apply_chat_template`
    /// upstream passes `add_special_tokens=False` for exactly this reason.
    #[test]
    fn prompt_carries_bos_collapses_the_llama3_double_bos() {
        let bos = "<|begin_of_text|>";
        let tok = mlxcel_with_bos_template(bos);
        let bos_id = tok.bos_token_id().expect("template prepends the bos");

        // A rendered chat prompt: the template already emitted the BOS text.
        let rendered = format!("{bos}a");
        let ids = tok
            .encode(&rendered, !tok.prompt_carries_bos(&rendered))
            .unwrap();
        assert_eq!(ids.first(), Some(&bos_id));
        assert_eq!(ids.iter().filter(|&&id| id == bos_id).count(), 1);

        // A raw prompt that does not carry one still gets exactly one, so the
        // rule can never subtract a BOS that was not already there.
        let raw = "a";
        let raw_ids = tok.encode(raw, !tok.prompt_carries_bos(raw)).unwrap();
        assert_eq!(raw_ids.first(), Some(&bos_id));
        assert_eq!(raw_ids.iter().filter(|&&id| id == bos_id).count(), 1);
    }

    /// `encode_prompt` is the one call every prompt site makes (issue #4248):
    /// one BOS whether or not the text spells it.
    #[test]
    fn encode_prompt_yields_one_bos_for_raw_and_rendered_prompts() {
        let bos = "<bos>";
        let tok = mlxcel_with_bos_template(bos);
        let bos_id = tok.bos_token_id().expect("template prepends the bos");
        let raw = tok.encode_prompt("a").unwrap();
        assert_eq!(raw.first(), Some(&bos_id));
        assert_eq!(tok.encode_prompt("<bos>a").unwrap(), raw);
    }

    #[test]
    fn answer_wrapper_is_enabled_only_when_the_tokenizer_defines_both_tags() {
        // GLM-4.1V-Thinking ships `<answer>` / `</answer>` as added tokens
        // (#2394); any other tokenizer leaves them ordinary text.
        let glm = mlxcel_with_added(&["<think>", "</think>", "<answer>", "</answer>"]);
        assert!(crate::server::tool_calls::answer_wrapper_enabled(&glm));
        let qwen = mlxcel_with_added(&["<think>", "</think>"]);
        assert!(!crate::server::tool_calls::answer_wrapper_enabled(&qwen));
        let open_only = mlxcel_with_added(&["<answer>"]);
        assert!(!crate::server::tool_calls::answer_wrapper_enabled(
            &open_only
        ));
    }

    #[test]
    fn infer_thinking_markers_recognizes_single_token_qwen_think_pair() {
        let tok = mlxcel_with_added(&["<think>", "</think>"]);
        let markers = tok.infer_thinking_markers();
        assert!(markers.has_thinking());
        assert_eq!(markers.think_start.as_deref(), Some("<think>"));
        assert_eq!(markers.think_end.as_deref(), Some("</think>"));
        // Single-token markers come back as length-1 sequences.
        assert_eq!(markers.think_start_tokens.as_ref().map(Vec::len), Some(1));
        assert_eq!(markers.think_end_tokens.as_ref().map(Vec::len), Some(1));
        // No tool-call markers were threaded through; halves stay None.
        assert!(!markers.has_tool_calling());
    }

    #[test]
    fn infer_thinking_markers_recognizes_inkling_pair() {
        let tok = mlxcel_with_added(&["<|content_thinking|>", "<|end_message|>"]);
        let markers = tok.infer_thinking_markers();
        assert_eq!(markers.think_start.as_deref(), Some("<|content_thinking|>"));
        assert_eq!(markers.think_end.as_deref(), Some("<|end_message|>"));
        assert_eq!(markers.think_start_tokens.as_ref().map(Vec::len), Some(1));
        assert_eq!(markers.think_end_tokens.as_ref().map(Vec::len), Some(1));
    }

    #[test]
    fn infer_thinking_markers_recognizes_longcat_pair() {
        let tok = mlxcel_with_added(&["<longcat_think>", "</longcat_think>"]);
        let markers = tok.infer_thinking_markers();
        assert!(markers.has_thinking());
        assert_eq!(markers.think_start.as_deref(), Some("<longcat_think>"));
        assert_eq!(markers.think_end.as_deref(), Some("</longcat_think>"));
        assert_eq!(markers.think_start_tokens.unwrap().len(), 1);
        assert_eq!(markers.think_end_tokens.unwrap().len(), 1);
    }

    #[test]
    fn infer_thinking_markers_prefers_qwen_pair_over_longcat() {
        // Both pairs simultaneously is hypothetical, but the precedence
        // contract must match upstream's THINK_TOKENS list order.
        let tok =
            mlxcel_with_added(&["<think>", "</think>", "<longcat_think>", "</longcat_think>"]);
        let markers = tok.infer_thinking_markers();
        assert_eq!(markers.think_start.as_deref(), Some("<think>"));
        assert_eq!(markers.think_end.as_deref(), Some("</think>"));
    }

    #[test]
    fn infer_thinking_markers_recognizes_multi_token_channel_pair() {
        // Gemma 4 / `<|channel>thought` family: the channel delimiters are
        // single tokens, but the open marker (`<|channel>thought`) is
        // multi-token because `thought` falls through to the BPE encoder.
        // We add `thought` as an added token so the encoder produces a
        // deterministic id sequence.
        let tok = mlxcel_with_added(&["<|channel>", "<channel|>", "thought"]);
        let markers = tok.infer_thinking_markers();
        assert!(markers.has_thinking());
        assert_eq!(markers.think_start.as_deref(), Some("<|channel>thought"));
        assert_eq!(markers.think_end.as_deref(), Some("<channel|>"));
        let start = markers.think_start_tokens.expect("start tokens");
        let end = markers.think_end_tokens.expect("end tokens");
        // Gemma 4's open marker spans at least 2 tokens (`<|channel>` and
        // the `thought` continuation) — explicitly assert the multi-token
        // shape so a future tokenizer change that collapses it back to a
        // single id is caught here.
        assert!(
            start.len() >= 2,
            "<|channel>thought must be a multi-token sequence; got {start:?}"
        );
        assert_eq!(end.len(), 1, "<channel|> must remain single-token");
    }

    #[test]
    fn infer_thinking_markers_returns_default_for_non_thinking_tokenizer() {
        let tok = mlxcel_with_added(&["<|user|>", "<|assistant|>"]);
        let markers = tok.infer_thinking_markers();
        assert!(!markers.has_thinking());
        assert!(markers.think_start.is_none());
        assert!(markers.think_end_tokens.is_none());
    }

    #[test]
    fn infer_thinking_markers_partial_channel_pair_does_not_resolve() {
        // Only the open marker present; the loader must not pretend the
        // pair exists.
        let tok = mlxcel_with_added(&["<|channel>"]);
        assert!(!tok.infer_thinking_markers().has_thinking());

        // And the symmetric case — only the close marker.
        let tok2 = mlxcel_with_added(&["<channel|>"]);
        assert!(!tok2.infer_thinking_markers().has_thinking());
    }

    #[test]
    fn with_tool_call_markers_threads_explicit_pair_through() {
        // Hermes-style tool-call markers (`<tool_call>` / `</tool_call>`)
        // are added tokens in the Qwen-coder family. The caller resolves
        // the tool-parser family separately and passes the canonical
        // strings through `with_tool_call_markers`.
        let tok = mlxcel_with_added(&["<think>", "</think>", "<tool_call>", "</tool_call>"]);
        let markers = tok.infer_thinking_markers();
        let merged = tok.with_tool_call_markers(markers, "<tool_call>", "</tool_call>");
        assert!(merged.has_tool_calling());
        assert_eq!(merged.tool_call_start.as_deref(), Some("<tool_call>"));
        assert_eq!(merged.tool_call_end.as_deref(), Some("</tool_call>"));
        assert_eq!(
            merged.tool_call_start_tokens.as_ref().map(Vec::len),
            Some(1)
        );
        assert_eq!(merged.tool_call_end_tokens.as_ref().map(Vec::len), Some(1));
        // Think markers must survive the merge.
        assert!(merged.has_thinking());
    }

    #[test]
    fn with_tool_call_markers_preserves_input_when_tokenizer_lacks_hf() {
        // SentencePiece path: hf_tokenizer() returns None so the helper
        // must short-circuit and return the input unchanged.
        let tok = MlxcelTokenizer::stub();
        let markers = tok.infer_thinking_markers();
        let merged = tok.with_tool_call_markers(markers.clone(), "<tool_call>", "</tool_call>");
        assert_eq!(merged, markers);
    }

    // -- empty tool_call_end (Mistral-like tokenizers) --------

    #[test]
    fn with_tool_call_markers_empty_end_skips_end_transition() {
        // Mistral-like tokenizers report a non-empty tool_call_start but an
        // empty tool_call_end. The state machine must NOT register an
        // empty-sequence tool→normal transition, and tool_call_end /
        // tool_call_end_tokens must remain None (mirrors upstream mlx-lm
        // PR #1151: `transitions["tool"] = [(te, "normal")] if te else []`
        // and `if te: sequences[te] = tokenizer.tool_call_end`).
        let tok = mlxcel_with_added(&["[TOOL_CALLS]"]);
        let markers = tok.infer_thinking_markers();

        // Pass an empty end string (the Mistral case).
        let merged = tok.with_tool_call_markers(markers, "[TOOL_CALLS]", "");

        // Start marker IS populated (we can still enter tool-call mode).
        assert!(merged.has_tool_calling());
        assert_eq!(merged.tool_call_start.as_deref(), Some("[TOOL_CALLS]"));
        assert!(
            merged
                .tool_call_start_tokens
                .as_ref()
                .is_some_and(|v| !v.is_empty())
        );

        // End marker must NOT be populated (no tool→normal transition).
        assert!(
            merged.tool_call_end.is_none(),
            "tool_call_end must be None when end string is empty; got {:?}",
            merged.tool_call_end
        );
        assert!(
            merged.tool_call_end_tokens.is_none(),
            "tool_call_end_tokens must be None when end string is empty; got {:?}",
            merged.tool_call_end_tokens
        );
    }

    #[test]
    fn with_tool_call_markers_nonempty_end_still_registers_transition() {
        // Regression guard: non-empty end markers continue to work correctly
        // after the Mistral empty-end fix. Both start and end fields must be
        // populated when both strings are non-empty (PR #1151 positive path).
        let tok = mlxcel_with_added(&["<tool_call>", "</tool_call>"]);
        let markers = tok.infer_thinking_markers();
        let merged = tok.with_tool_call_markers(markers, "<tool_call>", "</tool_call>");

        assert!(merged.has_tool_calling());
        assert_eq!(merged.tool_call_start.as_deref(), Some("<tool_call>"));
        assert_eq!(merged.tool_call_end.as_deref(), Some("</tool_call>"));
        assert!(
            merged
                .tool_call_start_tokens
                .as_ref()
                .is_some_and(|v| !v.is_empty())
        );
        assert!(
            merged
                .tool_call_end_tokens
                .as_ref()
                .is_some_and(|v| !v.is_empty())
        );
    }

    // -- find_think_* / rfind_think_* via subseq helpers ----------
    //
    // The `ThinkingMarkers::find_*` / `rfind_*` helpers are the Rust analogue
    // of upstream's `TokenizerWrapper.find_think_start` etc. These tests verify
    // the tokenizer-side wiring: encode a Gemma-4-shaped input, resolve the
    // markers, then locate them inside the encoded sequence.

    // -- Real Gemma 4 tokenizer integration (#[ignore]) -------------------
    //
    // Exercises the actual `mlx-community/gemma-4-e4b-it-8bit` tokenizer
    // shipped in `models/gemma-4-e4b-it-8bit/`. Skipped when the directory
    // is missing so the test suite stays portable; run on demand with
    // `cargo test -- --ignored` against a workspace that has the model
    // downloaded (`mlxcel download mlx-community/gemma-4-e4b-it-8bit`).

    #[test]
    #[ignore = "requires models/gemma-4-e4b-it-8bit/; run with --ignored"]
    fn gemma4_real_tokenizer_resolves_multi_token_channel_marker() {
        let model_dir = std::path::Path::new("models/gemma-4-e4b-it-8bit");
        assert!(
            model_dir.exists(),
            "this --ignored test needs the Gemma 4 model under models/"
        );
        let tok = super::load_tokenizer(model_dir).expect("load Gemma 4 tokenizer");
        let markers = tok.infer_thinking_markers();
        assert!(
            markers.has_thinking(),
            "Gemma 4 tokenizer must register a thinking marker pair"
        );
        assert_eq!(markers.think_start.as_deref(), Some("<|channel>thought"));
        assert_eq!(markers.think_end.as_deref(), Some("<channel|>"));
        let start = markers.think_start_tokens.expect("start tokens");
        let end = markers.think_end_tokens.expect("end tokens");
        assert!(
            start.len() >= 2,
            "Gemma 4's <|channel>thought open marker must be multi-token; got len={} ids={:?}",
            start.len(),
            start
        );
        assert_eq!(
            end.len(),
            1,
            "Gemma 4's <channel|> close marker must remain single-token; got ids={end:?}"
        );

        // Confirm the resolved id sequence actually matches the bytes the
        // chat template will emit for the channel priming. Encoding the
        // priming substring directly must produce the same prefix that
        // `infer_thinking_markers` resolved; otherwise the stream filter /
        // thinking-budget tracker would miss real markers.
        let hf = tok.hf_tokenizer().unwrap();
        let direct = hf
            .encode("<|channel>thought", false)
            .unwrap()
            .get_ids()
            .to_vec();
        assert_eq!(start, direct);
    }

    #[test]
    fn find_think_start_locates_multi_token_channel_marker() {
        let tok = mlxcel_with_added(&["<|channel>", "<channel|>", "thought"]);
        let markers = tok.infer_thinking_markers();
        let start_seq = markers.think_start_tokens.clone().unwrap();

        // Encode a synthetic completion: "<|channel>thought<channel|>"
        let hf = tok.hf_tokenizer().unwrap();
        let body = hf
            .encode("<|channel>thought<channel|>", false)
            .unwrap()
            .get_ids()
            .to_vec();

        // The open-marker subsequence must appear at the start (idx 0).
        assert_eq!(markers.find_think_start(&body, None, None), Some(0));
        // The close-marker subsequence must appear after the open marker.
        let close_idx = markers.find_think_end(&body, None, None).unwrap();
        assert!(close_idx >= start_seq.len());
        // rfind variant returns the same index when there is exactly one
        // occurrence.
        assert_eq!(markers.rfind_think_end(&body, None, None), Some(close_idx));
    }

    // ------------------------------------------------------------------
    // DiffusionGemma tool-parser marker demotion (issue #778)
    //
    // Premise confirmed against the real checkpoint
    // (models/diffusiongemma-26b-a4b-it-4bit/tokenizer.json): all five
    // markers ship as `special: true` added tokens (`<|tool_call>` id 48,
    // `<tool_call|>` id 49, `<|"|>` id 52, `<|channel>` id 100, `<channel|>`
    // id 101), and tokenizer_config.json's `added_tokens_decoder` is empty,
    // so this checkpoint loads through the HuggingFace `tokenizer.json` arm
    // of `load_tokenizer`, not the SentencePiece path.
    // ------------------------------------------------------------------

    use super::{
        DIFFUSION_GEMMA_TOOL_PARSER_MARKERS, demote_tool_parser_markers, is_diffusion_gemma_model,
    };

    /// Build a synthetic tokenizer.json shaped like the real DiffusionGemma
    /// checkpoint: the five tool-parser/channel markers as `special: true`
    /// added tokens, plus a handful of plain (non-special) added tokens that
    /// stand in for the literal text a Gemma4-style tool call carries between
    /// the markers. No BPE vocab/merges are needed because every byte of the
    /// test strings is covered by an added token.
    fn diffusion_gemma_style_tokenizer_json() -> String {
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<tool_call|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|\"|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|channel>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<channel|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "call:get_weather{location:", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 6, "content": "Tokyo", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 7, "content": "}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 8, "content": "thought reasoning here", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 9, "content": "The weather is sunny.", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            // `Fuse` concatenates decoded token strings with no separator.
            // Without an explicit decoder, the crate's BPE default inserts a
            // space between adjacent tokens, which would make the literal
            // string comparisons below fail for reasons unrelated to the
            // demotion behavior under test.
            "decoder": {"type": "Fuse"},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {},
                "merges": []
            }
        })
        .to_string()
    }

    /// A synthetic Gemma4-style tool-call completion built entirely from the
    /// added tokens in [`diffusion_gemma_style_tokenizer_json`]; mirrors the
    /// literal string used by `server::tool_calls::parser`'s
    /// `parse_gemma4_format` test.
    const SYNTHETIC_GEMMA4_TOOL_CALL: &str =
        "<|tool_call>call:get_weather{location:<|\"|>Tokyo<|\"|>}<tool_call|>";

    #[test]
    fn demote_tool_parser_markers_flips_special_flag_for_present_markers() {
        let mut json: serde_json::Value =
            serde_json::from_str(&diffusion_gemma_style_tokenizer_json()).unwrap();
        let demoted = demote_tool_parser_markers(&mut json);

        // All five markers were present and special, so all five come back.
        let mut demoted_sorted = demoted.clone();
        demoted_sorted.sort();
        let mut expected: Vec<String> = DIFFUSION_GEMMA_TOOL_PARSER_MARKERS
            .iter()
            .map(|s| s.to_string())
            .collect();
        expected.sort();
        assert_eq!(demoted_sorted, expected);

        // The JSON document itself must now carry special: false for each.
        let added_tokens = json["added_tokens"].as_array().unwrap();
        for entry in added_tokens {
            let content = entry["content"].as_str().unwrap();
            if DIFFUSION_GEMMA_TOOL_PARSER_MARKERS.contains(&content) {
                assert_eq!(
                    entry["special"].as_bool(),
                    Some(false),
                    "{content} must be demoted to special:false"
                );
            }
        }
    }

    #[test]
    fn demote_tool_parser_markers_is_a_noop_when_absent() {
        let mut json = serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ]
        });
        let demoted = demote_tool_parser_markers(&mut json);
        assert!(demoted.is_empty());
        // Untouched: the unrelated special token keeps its flag.
        assert_eq!(json["added_tokens"][0]["special"].as_bool(), Some(true));
    }

    #[test]
    fn demote_tool_parser_markers_skips_already_non_special_markers() {
        // A marker that ships special:false already must not be reported as
        // newly demoted (nothing changed).
        let mut json = serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<|tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
            ]
        });
        let demoted = demote_tool_parser_markers(&mut json);
        assert!(demoted.is_empty());
    }

    #[test]
    fn is_diffusion_gemma_model_matches_both_config_variants() {
        let dir = override_test_dir(&[("config.json", r#"{"model_type":"diffusion_gemma"}"#)]);
        assert!(is_diffusion_gemma_model(&dir));
        let _ = std::fs::remove_dir_all(dir);

        let dir_text =
            override_test_dir(&[("config.json", r#"{"model_type":"diffusion_gemma_text"}"#)]);
        assert!(is_diffusion_gemma_model(&dir_text));
        let _ = std::fs::remove_dir_all(dir_text);

        let dir_other = override_test_dir(&[("config.json", r#"{"model_type":"gemma3"}"#)]);
        assert!(!is_diffusion_gemma_model(&dir_other));
        let _ = std::fs::remove_dir_all(dir_other);

        // No config.json and a config.json without model_type must both resolve
        // to false without panicking, so those checkpoints keep the unchanged
        // `Tokenizer::from_file` path.
        let dir_empty = override_test_dir(&[("placeholder.txt", "x")]);
        assert!(!is_diffusion_gemma_model(&dir_empty));
        let _ = std::fs::remove_dir_all(dir_empty);

        let dir_no_type = override_test_dir(&[("config.json", r#"{"hidden_size":2048}"#)]);
        assert!(!is_diffusion_gemma_model(&dir_no_type));
        let _ = std::fs::remove_dir_all(dir_no_type);
    }

    #[test]
    fn diffusion_gemma_tokenizer_survives_skip_special_decode_round_trip() {
        // Build the tokenizer the same way `build_diffusion_gemma_tokenizer`
        // does: demote before deserializing, never mutate an already-loaded
        // Tokenizer (see the doc comment on `demote_tool_parser_markers` for
        // why post-load `add_tokens` cannot flip the special flag).
        let mut json: serde_json::Value =
            serde_json::from_str(&diffusion_gemma_style_tokenizer_json()).unwrap();
        let demoted = demote_tool_parser_markers(&mut json);
        assert_eq!(demoted.len(), 5);
        let bytes = serde_json::to_vec(&json).unwrap();
        let demoted_tokenizer = Tokenizer::from_bytes(bytes).unwrap();

        let ids = demoted_tokenizer
            .encode(SYNTHETIC_GEMMA4_TOOL_CALL, false)
            .unwrap()
            .get_ids()
            .to_vec();

        // Every marker is still a single atomic id (encode never splits it
        // across the BPE encoder): the id list length must equal the number
        // of added-token pieces the literal string decomposes into.
        assert_eq!(ids.len(), 7, "unexpected token count for {ids:?}");

        // The regression this issue fixes: with skip_special_tokens=true the
        // decoded text must retain the markers (compare to the plain decode
        // to make sure nothing else changed).
        let decoded_plain = demoted_tokenizer.decode(&ids, false).unwrap();
        let decoded_skip_special = demoted_tokenizer.decode(&ids, true).unwrap();
        assert_eq!(decoded_plain, SYNTHETIC_GEMMA4_TOOL_CALL);
        assert_eq!(
            decoded_skip_special, SYNTHETIC_GEMMA4_TOOL_CALL,
            "demoted markers must survive skip_special_tokens=true decode"
        );

        // Sanity control: build the SAME tokenizer WITHOUT demotion and
        // confirm skip_special_tokens=true strips the markers there, so the
        // test would actually fail without the fix (i.e. it is not
        // vacuously true because skip_special_tokens never strips anything
        // in this crate version).
        let undemoted_json: serde_json::Value =
            serde_json::from_str(&diffusion_gemma_style_tokenizer_json()).unwrap();
        let undemoted_tokenizer =
            Tokenizer::from_bytes(serde_json::to_vec(&undemoted_json).unwrap()).unwrap();
        let undemoted_stripped = undemoted_tokenizer.decode(&ids, true).unwrap();
        assert_ne!(
            undemoted_stripped, SYNTHETIC_GEMMA4_TOOL_CALL,
            "control: an un-demoted tokenizer must still strip the special markers"
        );
        assert!(
            !undemoted_stripped.contains("<|tool_call>"),
            "control tokenizer unexpectedly retained a marker: {undemoted_stripped:?}"
        );
    }

    #[test]
    fn diffusion_gemma_tool_call_output_parses_after_demotion() {
        // The decoded text a demoted tokenizer now produces must still parse
        // as a Gemma4-format tool call (mirrors
        // `server::tool_calls::parser::tests::parse_gemma4_format`, whose
        // literal input is reused as `SYNTHETIC_GEMMA4_TOOL_CALL`).
        use crate::server::tool_calls::{ToolCallFormat, parse_tool_calls};
        use crate::server::types::request::{FunctionDefinition, Tool};

        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "get_weather".to_string(),
                description: None,
                parameters: None,
            },
        }];

        let result = parse_tool_calls(SYNTHETIC_GEMMA4_TOOL_CALL, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Tokyo");
        assert_eq!(result.format, Some(ToolCallFormat::Gemma4));
    }

    #[test]
    fn diffusion_gemma_thinking_channel_survives_demotion() {
        // `infer_thinking_markers` resolves markers by `token_to_id` lookup,
        // never by the special flag, so demotion must not disturb it. Build
        // the demoted tokenizer exactly as `build_diffusion_gemma_tokenizer`
        // does and confirm the channel pair is still recognized.
        let mut json: serde_json::Value =
            serde_json::from_str(&diffusion_gemma_style_tokenizer_json()).unwrap();
        demote_tool_parser_markers(&mut json);
        let tokenizer = Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
        let tok = MlxcelTokenizer::HuggingFace(tokenizer);

        let markers = tok.infer_thinking_markers();
        assert!(markers.has_thinking());
        assert_eq!(markers.think_start.as_deref(), Some("<|channel>thought"));
        assert_eq!(markers.think_end.as_deref(), Some("<channel|>"));

        // Text-based extraction (the server-side reasoning/tool-call parser)
        // must also still strip the reasoning block from decoded text now
        // that the channel markers are non-special: a demoted tokenizer's
        // decode(..., skip_special_tokens=true) keeps the markers in the
        // string, and `parse_tool_calls`'s internal `strip_thinking` pass
        // removes the whole `<|channel>...<channel|>` span by literal text
        // match (it never looked at the special flag either).
        let hf = tok.hf_tokenizer().unwrap();
        let full_text = "<|channel>thought reasoning here<channel|>The weather is sunny.";
        let ids = hf.encode(full_text, false).unwrap().get_ids().to_vec();
        let decoded = hf.decode(&ids, true).unwrap();
        assert_eq!(
            decoded, full_text,
            "demoted channel markers must survive skip_special_tokens=true decode"
        );

        let result = crate::server::tool_calls::parse_tool_calls(&decoded, None);
        assert!(!result.has_tool_calls());
        assert_eq!(result.content, "The weather is sunny.");
    }

    #[test]
    fn load_tokenizer_demotes_markers_only_for_diffusion_gemma_model_type() {
        // End-to-end through the real `load_tokenizer` entry point: a
        // diffusion_gemma config.json triggers demotion, so skip-special
        // decode retains the markers.
        let dg_dir = override_test_dir(&[
            ("config.json", r#"{"model_type":"diffusion_gemma"}"#),
            ("tokenizer.json", &diffusion_gemma_style_tokenizer_json()),
        ]);
        let dg_tokenizer = super::load_tokenizer(&dg_dir).expect("load diffusion_gemma tokenizer");
        let ids = dg_tokenizer
            .encode(SYNTHETIC_GEMMA4_TOOL_CALL, false)
            .expect("encode");
        let decoded = dg_tokenizer.decode(&ids, true).expect("decode");
        assert_eq!(
            decoded, SYNTHETIC_GEMMA4_TOOL_CALL,
            "diffusion_gemma load_tokenizer must demote the markers"
        );
        let _ = std::fs::remove_dir_all(dg_dir);

        // Same tokenizer.json, but a non-diffusion_gemma model_type: the
        // markers must be left exactly as the checkpoint shipped them
        // (still special, still stripped by skip_special_tokens=true).
        let other_dir = override_test_dir(&[
            ("config.json", r#"{"model_type":"gemma3"}"#),
            ("tokenizer.json", &diffusion_gemma_style_tokenizer_json()),
        ]);
        let other_tokenizer = super::load_tokenizer(&other_dir).expect("load other tokenizer");
        let other_ids = other_tokenizer
            .encode(SYNTHETIC_GEMMA4_TOOL_CALL, false)
            .expect("encode");
        let other_decoded = other_tokenizer.decode(&other_ids, true).expect("decode");
        assert_ne!(
            other_decoded, SYNTHETIC_GEMMA4_TOOL_CALL,
            "a non-diffusion_gemma model must be unaffected by the demotion gate"
        );
        assert!(
            !other_decoded.contains("<|tool_call>"),
            "non-diffusion_gemma model unexpectedly retained a marker: {other_decoded:?}"
        );
        let _ = std::fs::remove_dir_all(other_dir);
    }

    #[test]
    fn real_diffusion_gemma_checkpoint_demotes_and_retains_markers() {
        // Exercises the production `load_tokenizer` path against the actual
        // published checkpoint's tokenizer.json (not the synthetic JSON
        // above), confirming the premise (all five markers ship
        // `special: true`) and the fix (they now survive skip-special
        // decode). Skips gracefully when the checkpoint is absent, matching
        // the PLaMo integration tests below.
        let model_dir = std::path::Path::new("models/diffusiongemma-26b-a4b-it-4bit");
        if !model_dir.exists() {
            eprintln!(
                "skipping real_diffusion_gemma_checkpoint_demotes_and_retains_markers: \
                 {model_dir:?} is absent"
            );
            return;
        }

        let tok = super::load_tokenizer(model_dir).expect("load DiffusionGemma tokenizer");
        let hf = tok
            .hf_tokenizer()
            .expect("DiffusionGemma loads via the HF tokenizer.json arm");

        for marker in DIFFUSION_GEMMA_TOOL_PARSER_MARKERS {
            let id = hf
                .token_to_id(marker)
                .unwrap_or_else(|| panic!("real checkpoint is missing marker {marker:?}"));
            let decoded = hf.decode(&[id], true).expect("decode");
            assert_eq!(
                decoded, marker,
                "marker {marker:?} (id {id}) must survive skip_special_tokens=true decode \
                 on the real checkpoint"
            );
        }
    }

    // -- Real PLaMo tokenizer integration ---------------------------------
    //
    // PLaMo 2 ships a `tokenizer.jsonl` Unigram vocab and a custom
    // `tokenization_plamo.py`, not a tokenizer.json. `build_plamo_tokenizer`
    // reconstructs the SentencePiece-style Unigram + byte-fallback behavior on
    // top of the `tokenizers` crate. These cases load the real vocab from
    // `models/plamo-2-1b/` and assert exact parity against id sequences and
    // decoded strings captured from PlamoTokenizer's own Aho-Corasick encode.
    // The tokenizer is CPU-only (no MLX/Metal), so this runs in the normal lib
    // test suite; it skips gracefully when the checkpoint is absent.

    /// `(input text, expected token ids)` pairs captured from the reference
    /// PlamoTokenizer's own Aho-Corasick encode.
    const PLAMO_REFERENCE_CASES: &[(&str, &[u32])] = &[
        (
            "The capital of France is Paris.",
            &[1097, 3849, 1079, 7148, 45119, 10188, 46],
        ),
        (
            "def foo(x):\n    return x+1",
            &[1276, 23154, 40, 120, 1189, 45059, 1094, 376, 43, 49],
        ),
        ("東京は日本の首都です。", &[47361, 64657, 58577, 47134]),
        ("Hello world", &[6721, 1462]),
        ("  spaces", &[288, 18541]),
    ];

    #[test]
    fn plamo_tokenizer_matches_reference_encodings() {
        let model_dir = std::path::Path::new("models/plamo-2-1b");
        if !model_dir.exists() {
            eprintln!(
                "skipping plamo_tokenizer_matches_reference_encodings: models/plamo-2-1b is absent"
            );
            return;
        }
        let tok = super::load_tokenizer(model_dir).expect("load PLaMo tokenizer");

        for (text, expected) in PLAMO_REFERENCE_CASES {
            let ids = tok.encode(text, false).expect("encode");
            assert_eq!(
                &ids, expected,
                "encode mismatch for {text:?}: got {ids:?}, want {expected:?}"
            );
        }
    }

    /// Write a tiny PLaMo checkpoint tokenizer: a 6-row jsonl (the four fixed
    /// specials, `a`, `b`) plus `config`, returning the temp dir.
    fn tiny_plamo_tokenizer_dir(config: serde_json::Value) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        let rows = [
            r#"["<|plamo:unk|>", 0.0, "UNKNOWN"]"#,
            r#"["<|plamo:bos|>", 0.0, "CONTROL"]"#,
            r#"["<|plamo:eos|>", 0.0, "CONTROL"]"#,
            r#"["<|plamo:pad|>", 0.0, "CONTROL"]"#,
            r#"["a", -1.0, "NORMAL"]"#,
            r#"["b", -1.0, "NORMAL"]"#,
        ];
        std::fs::write(dir.path().join("tokenizer.jsonl"), rows.join("\n")).unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
        dir
    }

    /// Issue #1380: ids declared only in `tokenizer_config.json` past the jsonl
    /// vocabulary (PLaMo 2.1 VL's `<plamo:image>` = 100002) encode as one
    /// special token and are stripped by `skip_special_tokens`.
    #[test]
    fn plamo_tokenizer_registers_config_added_tokens_past_the_jsonl_vocab() {
        let special = |content: &str| serde_json::json!({"content": content, "special": true});
        let dir = tiny_plamo_tokenizer_dir(serde_json::json!({
            "added_tokens_decoder": {
                "0": special("<|plamo:unk|>"),
                "1": special("<|plamo:bos|>"),
                "2": special("<|plamo:eos|>"),
                "3": special("<|plamo:pad|>"),
                "6": special("<siglip2:img>"),
                "7": special("<plamo:image>"),
            }
        }));
        let tok = super::load_tokenizer(dir.path()).expect("load tiny PLaMo tokenizer");
        let ids = tok.encode("a<plamo:image>b", false).expect("encode");
        assert_eq!(ids, vec![4, 7, 5]);
        assert_eq!(tok.encode("<siglip2:img>a", false).unwrap(), vec![6, 4]);
        assert_eq!(tok.decode(&ids, true).expect("decode"), "ab");
        assert_eq!(tok.decode(&ids, false).unwrap(), "a<plamo:image>b");
    }

    #[test]
    fn plamo_tokenizer_falls_back_to_additional_special_tokens() {
        let dir = tiny_plamo_tokenizer_dir(serde_json::json!({
            "additional_special_tokens": ["<siglip2:img>", "</siglip2:img>", "<plamo:image>"]
        }));
        let tok = super::load_tokenizer(dir.path()).expect("load tiny PLaMo tokenizer");
        assert_eq!(tok.encode("<plamo:image>b", false).unwrap(), vec![8, 5]);
    }

    #[test]
    fn plamo_tokenizer_rejects_an_added_id_gap() {
        let dir = tiny_plamo_tokenizer_dir(serde_json::json!({
            "added_tokens_decoder": {"9": {"content": "<plamo:image>", "special": true}}
        }));
        let err = super::load_tokenizer(dir.path())
            .err()
            .expect("gap must fail");
        assert!(err.to_string().contains("without a gap"), "{err}");
    }

    /// The real PLaMo 2.1 VL tokenizer: `<plamo:image>` must be id 100002.
    #[test]
    fn plamo2_vl_tokenizer_emits_the_image_placeholder_id() {
        for name in ["plamo-2.1-2b-vl-mlx-4bit", "plamo-2.1-2b-vl"] {
            let model_dir = std::path::Path::new("models").join(name);
            if !model_dir.join("tokenizer.jsonl").exists() {
                eprintln!("skipping {name}: checkpoint is absent");
                continue;
            }
            let tok = super::load_tokenizer(&model_dir).expect("load PLaMo 2.1 VL tokenizer");
            let ids = tok
                .encode("<siglip2:img><plamo:image></siglip2:img>", false)
                .unwrap();
            assert_eq!(ids, vec![100000, 100002, 100001], "{name}");
        }
    }

    #[test]
    fn plamo_tokenizer_round_trips_decode() {
        let model_dir = std::path::Path::new("models/plamo-2-1b");
        if !model_dir.exists() {
            eprintln!("skipping plamo_tokenizer_round_trips_decode: models/plamo-2-1b is absent");
            return;
        }
        let tok = super::load_tokenizer(model_dir).expect("load PLaMo tokenizer");

        for (text, _) in PLAMO_REFERENCE_CASES {
            let ids = tok.encode(text, false).expect("encode");
            let decoded = tok.decode(&ids, false).expect("decode");
            assert_eq!(
                &decoded, text,
                "decode round-trip mismatch for {text:?}: got {decoded:?}"
            );
        }
    }

    /// The IQuest-Coder checkpoint, absent on machines that never downloaded
    /// it. It is the only local checkpoint that ships a SentencePiece
    /// `tokenizer.model` together with an explicit `"add_prefix_space": false`.
    const IQUEST_MODEL_DIR: &str = "models/mlx/iquest-coder-v1-7b-instruct-8bit";

    #[test]
    fn add_prefix_space_is_read_only_when_it_is_written_down() {
        let dir = tempfile::tempdir().expect("temp dir");
        for (body, expected) in [
            (serde_json::json!({}), None),
            (
                serde_json::json!({ "add_prefix_space": false }),
                Some(false),
            ),
            (serde_json::json!({ "add_prefix_space": true }), Some(true)),
            // A non-boolean spelling is not an instruction; it must not be
            // read as `false` and silently change every prompt's first token.
            (serde_json::json!({ "add_prefix_space": "false" }), None),
        ] {
            std::fs::write(dir.path().join("tokenizer_config.json"), body.to_string()).unwrap();
            assert_eq!(
                parse_special_tokens(dir.path()).add_prefix_space,
                expected,
                "for {body}"
            );
        }
    }

    /// `Xing4_0Tokenizer` defaults `add_bos_token` to true in its constructor,
    /// so an absent key means a BOS (issue #2356); an explicit value wins, and
    /// a class outside `SP_CLASSES_DEFAULTING_TO_BOS` keeps the
    /// absent-means-false rule.
    #[test]
    fn xing_tokenizer_class_defaults_add_bos_on() {
        let dir = tempfile::tempdir().expect("temp dir");
        for (body, expected) in [
            (
                serde_json::json!({ "tokenizer_class": "Xing4_0Tokenizer" }),
                true,
            ),
            (
                serde_json::json!({ "tokenizer_class": "Xing4_0Tokenizer", "add_bos_token": false }),
                false,
            ),
            (
                serde_json::json!({ "tokenizer_class": "LlamaTokenizer" }),
                false,
            ),
            (serde_json::json!({}), false),
        ] {
            std::fs::write(dir.path().join("tokenizer_config.json"), body.to_string()).unwrap();
            assert_eq!(
                parse_special_tokens(dir.path()).add_bos,
                expected,
                "for {body}"
            );
        }
    }

    /// End-to-end: the loaded tokenizer must produce the ids the IQuest-Coder
    /// checkpoint's own SentencePiece model produces with no leading word
    /// boundary, and must resolve the three `eos_token_id` spellings.
    #[test]
    fn the_iquest_coder_tokenizer_encodes_without_a_leading_word_boundary() {
        let model_dir = std::path::Path::new(IQUEST_MODEL_DIR);
        if !model_dir.join("tokenizer.model").exists() {
            crate::test_support::pinned_checkpoint::skip_or_fail_pinned_checkpoint(
                "the_iquest_coder_tokenizer_encodes_without_a_leading_word_boundary",
                &format!(
                    "IQuest-Coder checkpoint not present at {}",
                    model_dir.display()
                ),
            );
            return;
        }

        let tokenizer = load_tokenizer(model_dir).expect("load IQuest-Coder tokenizer");
        assert!(matches!(tokenizer, MlxcelTokenizer::SentencePiece(_)));

        // Both prompts are the ones the checkpoint was validated against.
        assert_eq!(
            tokenizer
                .encode("The Fibonacci sequence begins with", true)
                .unwrap(),
            vec![1545, 56411, 6161, 43714, 7420, 13712, 409]
        );
        assert_eq!(
            tokenizer
                .encode(
                    "In distributed systems, consensus protocols such as Raft",
                    true
                )
                .unwrap(),
            vec![578, 3594, 4785, 66560, 29900, 32343, 1442, 382, 421, 4121]
        );

        // `tokenizer_config.json` carries no `add_bos_token`, so no BOS is
        // prepended even with `add_special_tokens` on; asserting the ids above
        // already pins that, and this states it directly.
        assert_ne!(tokenizer.encode("The", true).unwrap().first(), Some(&1));

        // The chat template's turn markers are single ids, and every segment
        // between them starts bare rather than with a phantom space.
        assert_eq!(tokenizer.token_to_id("<|im_start|>"), Some(75863));
        assert_eq!(tokenizer.token_to_id("<|im_end|>"), Some(75864));
        assert_eq!(tokenizer.token_to_id("<|endoftext|>"), Some(75869));
        let chat = tokenizer
            .encode("<|im_start|>user\nhi<|im_end|>", true)
            .unwrap();
        assert_eq!(chat.first(), Some(&75863));
        assert_eq!(chat.last(), Some(&75864));
        assert_eq!(chat[1], tokenizer.encode("user", true).unwrap()[0]);

        // The three `eos_token_id` entries generation stops on all resolve.
        assert_eq!(crate::read_eos_token_ids(model_dir), vec![2, 75864, 75869]);
    }

    /// The IQuest-Coder **Loop** checkpoint. Same `IQuestCoderTokenizer` class
    /// and the same SentencePiece-plus-`added_tokens.json` layout with no
    /// `tokenizer.json`, so it exercises the same load path as the test above;
    /// pinned separately because it is a different published checkpoint and the
    /// two could drift.
    const IQUEST_LOOP_MODEL_DIR: &str = "models/mlx/iquest-coder-v1-40b-loop-instruct-4bit";

    /// The Loop checkpoint's added tokens all round-trip, special or not.
    ///
    /// `added_tokens_decoder` marks 19 of the 27 entries `"special": true`
    /// (the chat scaffold: `<|im_start|>`, `<|im_end|>`, the FIM and repo
    /// markers, `<|endoftext|>`) and the other 8, the thinking and tool-call
    /// tags, `"special": false`. HuggingFace matches every entry on encode
    /// regardless of `special`, and so does the SentencePiece loader since
    /// #1758; before that the 8 non-special tags were decode-only and split
    /// into 3 to 5 SentencePiece pieces on encode, which a tool-calling prompt
    /// (`chat_template.jinja` emits the six tool tags literally) exposed.
    /// `special` still decides what `skip_special_tokens` drops, which this
    /// test pins too.
    #[test]
    fn the_iquest_loop_coder_tokenizer_round_trips_its_added_tokens() {
        let model_dir = std::path::Path::new(IQUEST_LOOP_MODEL_DIR);
        if !model_dir.join("tokenizer.model").exists() {
            crate::test_support::pinned_checkpoint::skip_or_fail_pinned_checkpoint(
                "the_iquest_loop_coder_tokenizer_round_trips_its_added_tokens",
                &format!(
                    "IQuest-Coder Loop checkpoint not present at {}",
                    model_dir.display()
                ),
            );
            return;
        }

        let tokenizer = load_tokenizer(model_dir).expect("load IQuest-Coder Loop tokenizer");
        assert!(
            matches!(tokenizer, MlxcelTokenizer::SentencePiece(_)),
            "the checkpoint ships no tokenizer.json, so the SentencePiece fallback is the load path"
        );

        let config: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(model_dir.join("tokenizer_config.json")).expect("tok config"),
        )
        .expect("parse tokenizer_config.json");
        let decoder = config["added_tokens_decoder"]
            .as_object()
            .expect("added_tokens_decoder");

        // `added_tokens.json` and `added_tokens_decoder` must agree, or the two
        // halves below would be split on the wrong axis.
        let added: serde_json::Map<String, serde_json::Value> = serde_json::from_str(
            &std::fs::read_to_string(model_dir.join("added_tokens.json")).expect("added_tokens"),
        )
        .expect("parse added_tokens.json");
        assert_eq!(added.len(), 27);
        for (token, id) in &added {
            let id = id.as_u64().expect("added token id");
            assert_eq!(
                decoder[&id.to_string()]["content"].as_str(),
                Some(token.as_str()),
                "added_tokens.json and added_tokens_decoder disagree about id {id}"
            );
        }

        let mut specials = 0usize;
        let mut non_specials = 0usize;
        for (id_str, entry) in decoder {
            let id: u32 = id_str.parse().expect("added token id");
            let content = entry["content"].as_str().expect("content");
            // `<unk>`, `<s>` and `</s>` are SentencePiece's own control pieces
            // and are not part of the added-token surface being checked here.
            if id < 3 {
                continue;
            }

            // Every entry decodes back to its own spelling.
            assert_eq!(
                tokenizer.decode(&[id], false).unwrap(),
                content,
                "{content} must decode back to itself"
            );

            // Every entry, special or not, resolves and encodes as one id.
            assert_eq!(
                tokenizer.token_to_id(content),
                Some(id),
                "{content} must resolve to the id the checkpoint declares"
            );
            assert_eq!(
                tokenizer.encode(content, true).unwrap(),
                vec![id],
                "{content} must encode as exactly one id, not as several pieces"
            );

            // `special` governs decode-side skipping only.
            if entry["special"].as_bool().unwrap_or(false) {
                specials += 1;
                assert_eq!(tokenizer.decode(&[id], true).unwrap(), "");
            } else {
                non_specials += 1;
                assert_eq!(
                    tokenizer.decode(&[id], true).unwrap(),
                    content,
                    "{content} is not special, so skip_special_tokens must keep it"
                );
            }
        }
        assert_eq!((specials, non_specials), (19, 8));

        // `</s>` is declared `single_word: true`, so glued to a word it is
        // text (as in transformers) and only matches as a whole word.
        assert!(!tokenizer.encode("d</s>e", false).unwrap().contains(&2));
        assert!(tokenizer.encode("x </s> y", false).unwrap().contains(&2));

        // The ChatML scaffold the chat template emits on a plain (non-tool)
        // turn, which uses only `special: true` tokens and so is exact. The
        // segment between the markers starts bare rather than with a phantom
        // space (`add_prefix_space` is false).
        let chat = tokenizer
            .encode("<|im_start|>user\nhi<|im_end|>", true)
            .unwrap();
        assert_eq!(chat.first(), Some(&75863));
        assert_eq!(chat.last(), Some(&75864));
        assert_eq!(chat[1], tokenizer.encode("user", true).unwrap()[0]);

        // `add_bos_token` is false, so no BOS is prepended even with
        // `add_special_tokens` on.
        assert_ne!(tokenizer.encode("The", true).unwrap().first(), Some(&1));

        // All three stop ids resolve, not just `eos_token`.
        assert_eq!(crate::read_eos_token_ids(model_dir), vec![2, 75864, 75869]);
    }

    /// A tool-calling prompt rendered through each IQuest checkpoint's own
    /// `chat_template.jinja` carries the six tool tags as one reserved id
    /// each (#1758), on both the plain `iquestcoder` and the Loop checkpoint.
    #[test]
    fn iquest_tool_prompts_encode_each_tool_tag_as_one_id() {
        const TOOL_TAGS: [(&str, u32); 6] = [
            ("<tools>", 75874),
            ("</tools>", 75875),
            ("<tool_call>", 75876),
            ("</tool_call>", 75877),
            ("<tool_response>", 75878),
            ("</tool_response>", 75879),
        ];
        for dir in [IQUEST_MODEL_DIR, IQUEST_LOOP_MODEL_DIR] {
            let model_dir = std::path::Path::new(dir);
            if !model_dir.join("chat_template.jinja").exists() {
                crate::test_support::pinned_checkpoint::skip_or_fail_pinned_checkpoint(
                    "iquest_tool_prompts_encode_each_tool_tag_as_one_id",
                    &format!("IQuest checkpoint not present at {}", model_dir.display()),
                );
                continue;
            }
            let tokenizer = load_tokenizer(model_dir).expect("load IQuest tokenizer");
            let template =
                crate::server::chat_template::ChatTemplateProcessor::from_model_path(model_dir)
                    .expect("read chat template")
                    .expect("IQuest ships a chat template");
            let tools: Vec<crate::server::types::Tool> =
                serde_json::from_value(serde_json::json!([{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        }
                    }
                }]))
                .expect("tool schema");
            let messages = serde_json::json!([
                {"role": "user", "content": "What is the weather in Seoul?"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Seoul"}}
                }]},
                {"role": "tool", "content": "{\"temp_c\": 18}"}
            ]);
            let prompt = template
                .apply_raw(&messages, Some(&tools))
                .expect("render tool prompt");
            let ids = tokenizer.encode(&prompt, true).unwrap();
            for (tag, id) in TOOL_TAGS {
                let spelled = prompt.matches(tag).count();
                assert!(spelled > 0, "{dir}: the template must emit {tag}");
                assert_eq!(
                    ids.iter().filter(|&&t| t == id).count(),
                    spelled,
                    "{dir}: every {tag} in the rendered prompt must be the single id {id}"
                );
            }
            // The tags are not also present as text: decoding round-trips.
            assert_eq!(tokenizer.decode(&ids, false).unwrap(), prompt);
        }
    }
}
