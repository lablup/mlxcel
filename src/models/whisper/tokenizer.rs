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

//! Whisper-style byte-level BPE tokenizer plus the special-token vocabulary
//! that drives the transcribe/translate task tokens, language tags, and
//! decode-time token suppression.
//!
//! The byte-level BPE itself is loaded from the checkpoint's `tokenizer.json`;
//! this module resolves the special token ids on top of it and precomputes the
//! suppression sets. MLX exports that ship no `tokenizer.json` carry the
//! openai/whisper rank file instead (`multilingual.tiktoken`, or `gpt2.tiktoken`
//! for the English-only models); [`tokenizer_from_tiktoken`] builds the same
//! byte-level BPE from it, with the special tokens numbered the way
//! openai/whisper's `get_encoding` numbers them.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Result, anyhow};
use base64::Engine;
use tokenizers::Tokenizer;

/// Language codes in their canonical Whisper order. The id of `<|{code}|>` is
/// looked up against the loaded tokenizer; codes absent from a given checkpoint
/// (e.g. English-only models) are simply skipped.
pub(crate) const LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// Smallest `n_vocab` of a multilingual checkpoint. The reference reads the
/// language capability off the vocabulary size (`Whisper.is_multilingual`:
/// `n_vocab >= 51865`): the English-only models have 51864 ids and the
/// multilingual ones 51865 (v1/v2) or 51866 (v3, which adds `<|yue|>`).
pub(crate) const MULTILINGUAL_MIN_N_VOCAB: i32 = 51865;

/// `n_vocab - num_languages - is_multilingual` for every Whisper checkpoint
/// (the reference `Whisper.num_languages`): the BPE ranks plus every special
/// token except the language tags.
const N_VOCAB_WITHOUT_LANGUAGES: i32 = 51765;

/// Number of `<|t.tt|>` timestamp tokens, 0.00 to 30.00 in 0.02 s steps.
const TIMESTAMP_TOKENS: usize = 1501;

/// Largest `.tiktoken` rank file read. openai/whisper's `multilingual.tiktoken`
/// and `gpt2.tiktoken` are about 0.8 MiB; anything twenty times that is not a
/// Whisper vocabulary and is refused before it is read into memory.
const MAX_TIKTOKEN_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Longest decoded token accepted from a rank file. The longest token in
/// `gpt2.tiktoken` is 128 bytes and in `multilingual.tiktoken` 33. Merge
/// recovery hashes every split of every token, so the cost is quadratic in the
/// token length; this cap keeps a hostile file from turning one long line into
/// minutes of hashing.
const MAX_TIKTOKEN_TOKEN_BYTES: usize = 256;

/// Whether a checkpoint with this `n_vocab` is multilingual, as the reference
/// decides it.
pub(crate) fn is_multilingual_vocab(n_vocab: i32) -> bool {
    n_vocab >= MULTILINGUAL_MIN_N_VOCAB
}

/// Special-token ids and suppression sets resolved against a checkpoint's BPE.
pub(crate) struct WhisperTokenizer {
    tokenizer: Tokenizer,
    /// `<|startoftranscript|>`
    pub sot: i32,
    /// `<|endoftext|>` (end of transcript)
    pub eot: i32,
    /// `<|transcribe|>`
    pub transcribe: i32,
    /// `<|translate|>` (absent on English-only checkpoints)
    pub translate: Option<i32>,
    /// `<|notimestamps|>`
    pub no_timestamps: i32,
    /// First timestamp token `<|0.00|>`; everything `>=` this is a timestamp.
    pub timestamp_begin: i32,
    /// First token produced by encoding a single space (suppressed on the first
    /// generated step). `None` if it could not be resolved.
    pub blank: Option<i32>,
    /// True for a multilingual model: its vocabulary is multilingual-sized
    /// ([`is_multilingual_vocab`]) and the tokenizer carries language tags. An
    /// English-only model's tokenizer still numbers the language tags (they
    /// sit below the timestamp tokens in every Whisper vocabulary), but the
    /// model was never trained on them, so it gets no language or task token.
    pub multilingual: bool,
    /// Resolved `(code, id)` pairs for every available language tag.
    pub language_ids: Vec<(&'static str, i32)>,
    /// Always-suppressed token ids (non-speech symbols plus the task/start
    /// tokens). The timestamp range is suppressed separately.
    pub suppress: Vec<i32>,
}

impl WhisperTokenizer {
    /// Load the byte-level BPE from `<dir>/tokenizer.json` and resolve the
    /// Whisper special tokens on top of it. A directory without
    /// `tokenizer.json` falls back to the openai/whisper rank file the MLX
    /// exports ship: `multilingual.tiktoken` for a multilingual `n_vocab`,
    /// `gpt2.tiktoken` for an English-only one.
    pub(crate) fn from_dir(model_path: &Path, n_vocab: i32) -> Result<Self> {
        let path = model_path.join("tokenizer.json");
        let tokenizer = if path.exists() {
            Tokenizer::from_file(&path)
                .map_err(|e| anyhow!("Failed to load Whisper tokenizer from {path:?}: {e}"))?
        } else {
            rank_file_tokenizer(model_path, n_vocab)?
        };
        Self::from_tokenizer(tokenizer, n_vocab)
    }

    /// Resolve the special tokens against an already-built tokenizer for a
    /// model with `n_vocab` output ids.
    pub(crate) fn from_tokenizer(tokenizer: Tokenizer, n_vocab: i32) -> Result<Self> {
        let tid = |s: &str| tokenizer.token_to_id(s).map(|v| v as i32);

        let sot = tid("<|startoftranscript|>")
            .ok_or_else(|| anyhow!("not a Whisper tokenizer: missing <|startoftranscript|>"))?;
        let eot = tid("<|endoftext|>")
            .ok_or_else(|| anyhow!("not a Whisper tokenizer: missing <|endoftext|>"))?;
        let transcribe = tid("<|transcribe|>")
            .ok_or_else(|| anyhow!("not a Whisper tokenizer: missing <|transcribe|>"))?;
        let no_timestamps = tid("<|notimestamps|>")
            .ok_or_else(|| anyhow!("not a Whisper tokenizer: missing <|notimestamps|>"))?;
        let timestamp_begin = tid("<|0.00|>")
            .ok_or_else(|| anyhow!("not a Whisper tokenizer: missing <|0.00|> timestamp token"))?;
        let translate = tid("<|translate|>");

        let language_ids: Vec<(&'static str, i32)> = LANGUAGES
            .iter()
            .filter_map(|&code| tid(&format!("<|{code}|>")).map(|id| (code, id)))
            .collect();
        let multilingual = is_multilingual_vocab(n_vocab) && !language_ids.is_empty();

        let blank = encode_first(&tokenizer, " ");
        let non_speech = non_speech_tokens(&tokenizer);
        let suppress = build_suppress_set(
            sot,
            transcribe,
            translate,
            tid("<|startofprev|>"),
            tid("<|startoflm|>"),
            tid("<|nospeech|>").or_else(|| tid("<|nocaptions|>")),
            &non_speech,
        );

        Ok(Self {
            tokenizer,
            sot,
            eot,
            transcribe,
            translate,
            no_timestamps,
            timestamp_begin,
            blank,
            multilingual,
            language_ids,
            suppress,
        })
    }

    /// Resolve the `<|{code}|>` language token id, if present.
    pub(crate) fn language_token(&self, code: &str) -> Option<i32> {
        self.language_ids
            .iter()
            .find(|(c, _)| *c == code)
            .map(|(_, id)| *id)
    }

    /// The initial decoder prompt for the given language/task. Always ends with
    /// `<|notimestamps|>` (timestamps are out of scope for this first port).
    pub(crate) fn initial_tokens(&self, language: Option<&str>, translate: bool) -> Vec<i32> {
        let mut tokens = vec![self.sot];
        if self.multilingual {
            if let Some(id) = language.and_then(|c| self.language_token(c)) {
                tokens.push(id);
            } else if let Some(id) = self.language_token("en") {
                tokens.push(id);
            }
            let task = if translate {
                self.translate.unwrap_or(self.transcribe)
            } else {
                self.transcribe
            };
            tokens.push(task);
        }
        tokens.push(self.no_timestamps);
        tokens
    }

    /// Decode generated token ids into text, dropping special and timestamp
    /// tokens (everything `>= eot`).
    pub(crate) fn decode_text(&self, ids: &[i32]) -> String {
        let text_ids: Vec<u32> = ids
            .iter()
            .filter(|&&t| t >= 0 && t < self.eot)
            .map(|&t| t as u32)
            .collect();
        self.tokenizer.decode(&text_ids, true).unwrap_or_default()
    }
}

/// The byte-level BPE of a checkpoint directory that ships the openai/whisper
/// rank file its `n_vocab` needs (`multilingual.tiktoken` or `gpt2.tiktoken`)
/// instead of a `tokenizer.json`.
///
/// Used by: [`WhisperTokenizer::from_dir`] and, through
/// `crate::models::whisper::rank_file_tokenizer_for_dir`, the server's
/// chat-front tokenizer (`crate::tokenizer::load_tokenizer`).
pub(crate) fn rank_file_tokenizer(model_path: &Path, n_vocab: i32) -> Result<Tokenizer> {
    let name = tiktoken_file_name(n_vocab);
    let tiktoken = model_path.join(name);
    if !tiktoken.exists() {
        return Err(anyhow!(
            "Whisper checkpoint {model_path:?} has no tokenizer: expected tokenizer.json or the \
             openai/whisper {name} rank file"
        ));
    }
    tokenizer_from_tiktoken(&tiktoken, n_vocab)
}

/// Rank file an MLX export ships for a model with `n_vocab` output ids.
fn tiktoken_file_name(n_vocab: i32) -> &'static str {
    if is_multilingual_vocab(n_vocab) {
        "multilingual.tiktoken"
    } else {
        "gpt2.tiktoken"
    }
}

/// The Whisper special tokens in id order, numbered from the first id after
/// the BPE ranks. Mirrors openai/whisper's `get_encoding`: end-of-text and
/// start-of-transcript, the first `num_languages` language tags, the task and
/// control tokens, then the 1501 timestamps.
fn whisper_special_tokens(num_languages: usize) -> Vec<String> {
    let mut specials = Vec::with_capacity(2 + num_languages + 6 + TIMESTAMP_TOKENS);
    specials.push("<|endoftext|>".to_string());
    specials.push("<|startoftranscript|>".to_string());
    specials.extend(
        LANGUAGES[..num_languages]
            .iter()
            .map(|code| format!("<|{code}|>")),
    );
    for token in [
        "<|translate|>",
        "<|transcribe|>",
        "<|startoflm|>",
        "<|startofprev|>",
        "<|nospeech|>",
        "<|notimestamps|>",
    ] {
        specials.push(token.to_string());
    }
    // Same `f"<|{i * 0.02:.2f}|>"` as the reference: both format the f64
    // product exactly, so the spellings agree.
    specials.extend((0..TIMESTAMP_TOKENS).map(|i| format!("<|{:.2}|>", i as f64 * 0.02)));
    specials
}

/// GPT-2's reversible byte-to-character table: printable bytes map to
/// themselves and the rest to code points from U+0100 up, which is the alphabet
/// a byte-level BPE vocabulary is spelled in.
fn byte_level_alphabet() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for byte in 0..=255u8 {
        let printable = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let code = if printable {
            u32::from(byte)
        } else {
            let code = next;
            next += 1;
            code
        };
        table[usize::from(byte)] = char::from_u32(code).expect("code point below U+0200");
    }
    table
}

/// Parse an openai/whisper `.tiktoken` rank file (`<base64 bytes> <rank>` per
/// line) into the token bytes indexed by rank.
///
/// The ranks must be exactly `0..n` with no token repeated: they are the token
/// ids, and the special tokens are numbered from `n`, so a gap or a duplicate
/// would shift every id after it.
///
/// `multilingual.tiktoken` ends with `= 50256`: a bare padding character that
/// Python's lenient `base64.b64decode` reads as the empty byte string. It holds
/// GPT-2's old `<|endoftext|>` id so that the Whisper special tokens start at
/// 50257, and the Hugging Face `tokenizer.json` of the same models spells id
/// 50256 as the empty string too. A token of nothing but `=` is therefore the
/// empty token here; strict base64 rejects it.
///
/// `max_ranks` is how many ranks the model's `n_vocab` leaves before its
/// special tokens. A rank at or above it is refused before the table grows,
/// so a corrupt or hostile line such as `YQ== 99999999999` (or a rank of
/// `usize::MAX`) cannot size an allocation or overflow `rank + 1`; the table
/// never holds more than `max_ranks` entries.
fn parse_tiktoken_ranks(path: &Path, max_ranks: usize) -> Result<Vec<Vec<u8>>> {
    use std::io::Read;
    let file = std::fs::File::open(path)
        .map_err(|e| anyhow!("Failed to read Whisper tokenizer {path:?}: {e}"))?;
    // Read one byte past the cap so an oversized file is detected without
    // trusting the metadata length (which a FIFO or a growing file lacks).
    let mut raw = Vec::new();
    file.take(MAX_TIKTOKEN_FILE_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|e| anyhow!("Failed to read Whisper tokenizer {path:?}: {e}"))?;
    if raw.len() as u64 > MAX_TIKTOKEN_FILE_BYTES {
        return Err(anyhow!(
            "Whisper tokenizer {path:?} is larger than {MAX_TIKTOKEN_FILE_BYTES} bytes; \
             an openai/whisper rank file is under 1 MiB"
        ));
    }
    let content = String::from_utf8(raw)
        .map_err(|e| anyhow!("Whisper tokenizer {path:?} is not UTF-8: {e}"))?;
    let mut by_rank: Vec<Option<Vec<u8>>> = Vec::new();
    let mut seen: HashMap<Vec<u8>, usize> = HashMap::new();
    for (line_no, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| anyhow!("{path:?} line {}: {what}", line_no + 1);
        let mut parts = line.split_whitespace();
        let (Some(token), Some(rank), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(bad("expected `<base64 token> <rank>`"));
        };
        let bytes = if token.bytes().all(|b| b == b'=') {
            Vec::new()
        } else {
            base64::engine::general_purpose::STANDARD
                .decode(token)
                .map_err(|e| bad(&format!("invalid base64 token: {e}")))?
        };
        if bytes.len() > MAX_TIKTOKEN_TOKEN_BYTES {
            return Err(bad(&format!(
                "token is {} bytes; a Whisper BPE token is at most {MAX_TIKTOKEN_TOKEN_BYTES}",
                bytes.len()
            )));
        }
        let rank: usize = rank
            .parse()
            .map_err(|e| bad(&format!("invalid rank {rank:?}: {e}")))?;
        if rank >= max_ranks {
            return Err(bad(&format!(
                "rank {rank} is out of range: n_vocab leaves room for {max_ranks} ranks \
                 (0..={}) before the special tokens",
                max_ranks.saturating_sub(1)
            )));
        }
        if rank >= by_rank.len() {
            by_rank.resize(rank + 1, None);
        }
        if by_rank[rank].is_some() {
            return Err(bad(&format!("rank {rank} appears twice")));
        }
        if let Some(previous) = seen.insert(bytes.clone(), rank) {
            return Err(bad(&format!(
                "token already has rank {previous}, cannot also have rank {rank}"
            )));
        }
        by_rank[rank] = Some(bytes);
    }
    if by_rank.is_empty() {
        return Err(anyhow!("{path:?} has no BPE ranks"));
    }
    by_rank
        .into_iter()
        .enumerate()
        .map(|(rank, bytes)| bytes.ok_or_else(|| anyhow!("{path:?} has no token for rank {rank}")))
        .collect()
}

/// Build the byte-level BPE tokenizer of an openai/whisper `.tiktoken` rank
/// file for a model with `n_vocab` output ids.
///
/// The vocabulary is the rank table spelled in the GPT-2 byte alphabet, and
/// the merges are recovered from the ranks the way Hugging Face converts a
/// tiktoken encoding (`TikTokenConverter`): every split of a token into two
/// shorter tokens is a merge, ordered by the rank of the merged token, so the
/// lowest-rank pair merges first as in tiktoken's own BPE loop. `ignore_merges`
/// takes a whole pre-tokenized piece straight from the vocabulary, as tiktoken
/// does. The pre-tokenizer is the byte-level GPT-2 split, which is the
/// `pat_str` of openai/whisper's `get_encoding`. Recovering the merges costs one
/// hash lookup per split point, `O(sum of token lengths squared)` over about
/// 50k short tokens.
///
/// The special tokens follow at `n_ranks..`, in [`whisper_special_tokens`]
/// order, with `num_languages = n_vocab - 51765 - is_multilingual` language
/// tags. The total must equal `n_vocab`; a rank file that belongs to a
/// different vocabulary is refused rather than left to shift every special id.
pub(crate) fn tokenizer_from_tiktoken(path: &Path, n_vocab: i32) -> Result<Tokenizer> {
    let multilingual = is_multilingual_vocab(n_vocab);
    let num_languages = n_vocab - N_VOCAB_WITHOUT_LANGUAGES - i32::from(multilingual);
    let num_languages = usize::try_from(num_languages)
        .ok()
        .filter(|n| (1..=LANGUAGES.len()).contains(n))
        .ok_or_else(|| {
            anyhow!(
                "Whisper n_vocab {n_vocab} implies {num_languages} language tokens; a Whisper \
                 vocabulary has 1 to {} (n_vocab {} to {})",
                LANGUAGES.len(),
                N_VOCAB_WITHOUT_LANGUAGES + 1,
                N_VOCAB_WITHOUT_LANGUAGES + LANGUAGES.len() as i32 + 1
            )
        })?;

    let specials = whisper_special_tokens(num_languages);
    // n_vocab is at least 51766 here and the specials number about 1.6k, so
    // the subtraction cannot underflow; checked anyway.
    let max_ranks = usize::try_from(n_vocab)
        .ok()
        .and_then(|n| n.checked_sub(specials.len()))
        .ok_or_else(|| {
            anyhow!(
                "Whisper n_vocab {n_vocab} has no room for its {} special tokens",
                specials.len()
            )
        })?;
    let ranks = parse_tiktoken_ranks(path, max_ranks)?;
    let total = ranks.len() + specials.len();
    if i64::try_from(total).ok() != Some(i64::from(n_vocab)) {
        return Err(anyhow!(
            "{path:?} has {} BPE ranks; with the {} Whisper special tokens that is {total} ids, \
             but config.json declares n_vocab {n_vocab}",
            ranks.len(),
            specials.len()
        ));
    }

    byte_level_bpe_from_ranks(&ranks, &specials)
        .map_err(|e| anyhow!("Failed to build the Whisper tokenizer from {path:?}: {e}"))
}

/// Assemble a byte-level BPE `Tokenizer` from a tiktoken rank table (token
/// bytes indexed by rank) plus `specials`, which take the ids after the last
/// rank in order. See [`tokenizer_from_tiktoken`] for how the merges are
/// recovered.
fn byte_level_bpe_from_ranks(ranks: &[Vec<u8>], specials: &[String]) -> Result<Tokenizer> {
    let alphabet = byte_level_alphabet();
    let spell =
        |bytes: &[u8]| -> String { bytes.iter().map(|&b| alphabet[usize::from(b)]).collect() };
    let rank_of: HashMap<&[u8], usize> = ranks
        .iter()
        .enumerate()
        .map(|(rank, bytes)| (bytes.as_slice(), rank))
        .collect();

    let mut vocab = serde_json::Map::with_capacity(ranks.len());
    // (merged rank, left rank, right rank): sorting the tuples orders the
    // merges by the merged token's rank, then by the halves' ranks, which is
    // the order `TikTokenConverter` emits.
    let mut merges: Vec<(usize, usize, usize)> = Vec::new();
    for (rank, bytes) in ranks.iter().enumerate() {
        vocab.insert(spell(bytes), serde_json::Value::from(rank));
        for split in 1..bytes.len() {
            let (left, right) = bytes.split_at(split);
            if let (Some(&l), Some(&r)) = (rank_of.get(left), rank_of.get(right)) {
                merges.push((rank, l, r));
            }
        }
    }
    merges.sort_unstable();
    let merges: Vec<serde_json::Value> = merges
        .into_iter()
        .map(|(_, l, r)| serde_json::json!([spell(&ranks[l]), spell(&ranks[r])]))
        .collect();

    let added_tokens: Vec<serde_json::Value> = specials
        .iter()
        .enumerate()
        .map(|(i, content)| {
            serde_json::json!({
                "id": ranks.len() + i,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();

    let spec = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true,
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true,
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": true,
            "vocab": vocab,
            "merges": merges,
        },
    });
    let bytes = serde_json::to_vec(&spec).map_err(|e| anyhow!("{e}"))?;
    Tokenizer::from_bytes(bytes).map_err(|e| anyhow!("{e}"))
}

/// Encode `text` and return its first token id (used for the blank/space token).
fn encode_first(tokenizer: &Tokenizer, text: &str) -> Option<i32> {
    tokenizer
        .encode(text, false)
        .ok()
        .and_then(|e| e.get_ids().first().map(|&id| id as i32))
}

/// Best-effort reconstruction of the non-speech symbol suppression set: encode
/// each punctuation/markup symbol and keep the ones that map to a single token,
/// plus the music note glyphs.
fn non_speech_tokens(tokenizer: &Tokenizer) -> Vec<i32> {
    let symbols = [
        "\"",
        "#",
        "(",
        ")",
        "*",
        "+",
        "/",
        ":",
        ";",
        "<",
        "=",
        ">",
        "@",
        "[",
        "\\",
        "]",
        "^",
        "_",
        "`",
        "{",
        "|",
        "}",
        "~",
        "「",
        "」",
        "『",
        "』",
        "<<",
        ">>",
        "<<<",
        ">>>",
        "--",
        "---",
        "-(",
        "-[",
        "('",
        "(\"",
        "((",
        "))",
        "(((",
        ")))",
        "[[",
        "]]",
        "{{",
        "}}",
        "♪♪",
        "♪♪♪",
    ];
    let miscellaneous = ["♩", "♪", "♫", "♬", "♭", "♮", "♯"];

    let mut result: BTreeSet<i32> = BTreeSet::new();
    if let Some(id) = encode_first(tokenizer, " -") {
        result.insert(id);
    }
    if let Some(id) = encode_first(tokenizer, " '") {
        result.insert(id);
    }
    for symbol in symbols.iter().chain(miscellaneous.iter()) {
        let is_misc = miscellaneous.contains(symbol);
        for candidate in [symbol.to_string(), format!(" {symbol}")] {
            if let Ok(encoding) = tokenizer.encode(candidate, false) {
                let ids = encoding.get_ids();
                if (ids.len() == 1 || is_misc) && !ids.is_empty() {
                    result.insert(ids[0] as i32);
                }
            }
        }
    }
    result.into_iter().collect()
}

/// Combine the non-speech symbols with the task/start tokens into a single
/// sorted, de-duplicated suppression list (the `"-1"` suppression policy).
fn build_suppress_set(
    sot: i32,
    transcribe: i32,
    translate: Option<i32>,
    sot_prev: Option<i32>,
    sot_lm: Option<i32>,
    no_speech: Option<i32>,
    non_speech: &[i32],
) -> Vec<i32> {
    let mut set: BTreeSet<i32> = non_speech.iter().copied().collect();
    set.insert(sot);
    set.insert(transcribe);
    for id in [translate, sot_prev, sot_lm, no_speech]
        .into_iter()
        .flatten()
    {
        set.insert(id);
    }
    set.into_iter().collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Build a synthetic tokenizer that carries the Whisper special tokens as
    /// added tokens, plus a tiny regular vocabulary, so the special-token
    /// resolution can be exercised without a real checkpoint.
    fn synthetic_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 4, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|startoftranscript|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 6, "content": "<|en|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 7, "content": "<|ko|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 8, "content": "<|transcribe|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "<|translate|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 10, "content": "<|notimestamps|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 11, "content": "<|0.00|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {"a": 0, " ": 1, "b": 2},
                "merges": []
            }
        }"#;
        Tokenizer::from_bytes(json.as_bytes()).expect("synthetic tokenizer")
    }

    #[test]
    fn language_table_is_complete_and_ordered() {
        assert_eq!(LANGUAGES.len(), 100, "Whisper ships 100 language tags");
        assert_eq!(LANGUAGES[0], "en");
        assert_eq!(LANGUAGES[5], "ko");
        assert!(LANGUAGES.contains(&"yue"));
        assert!(LANGUAGES.contains(&"ja"));
        // No duplicates.
        let unique: BTreeSet<&&str> = LANGUAGES.iter().collect();
        assert_eq!(unique.len(), LANGUAGES.len());
    }

    #[test]
    fn resolves_special_tokens() {
        // The tokenizers crate assigns added-token ids after the model vocab,
        // so resolve the expected ids from the tokenizer rather than hardcoding.
        let raw = synthetic_tokenizer();
        let want = |s: &str| raw.token_to_id(s).map(|v| v as i32);
        let sot = want("<|startoftranscript|>").unwrap();
        let eot = want("<|endoftext|>").unwrap();
        let transcribe = want("<|transcribe|>").unwrap();
        let translate = want("<|translate|>");
        let no_timestamps = want("<|notimestamps|>").unwrap();
        let timestamp_begin = want("<|0.00|>").unwrap();
        let en = want("<|en|>").unwrap();
        let ko = want("<|ko|>").unwrap();

        let tok = WhisperTokenizer::from_tokenizer(raw, MULTILINGUAL_MIN_N_VOCAB).expect("resolve");
        assert_eq!(tok.sot, sot);
        assert_eq!(tok.eot, eot);
        assert_eq!(tok.transcribe, transcribe);
        assert_eq!(tok.translate, translate);
        assert_eq!(tok.no_timestamps, no_timestamps);
        assert_eq!(tok.timestamp_begin, timestamp_begin);
        assert!(tok.multilingual);
        assert_eq!(tok.language_token("en"), Some(en));
        assert_eq!(tok.language_token("ko"), Some(ko));
        assert_eq!(tok.language_token("fr"), None);
        assert_ne!(tok.sot, tok.eot);
    }

    #[test]
    fn initial_tokens_follow_the_sot_sequence() {
        let raw = synthetic_tokenizer();
        let id = |s: &str| raw.token_to_id(s).unwrap() as i32;
        let (sot, en, ko, tr, tl, nts) = (
            id("<|startoftranscript|>"),
            id("<|en|>"),
            id("<|ko|>"),
            id("<|transcribe|>"),
            id("<|translate|>"),
            id("<|notimestamps|>"),
        );
        let tok = WhisperTokenizer::from_tokenizer(raw, MULTILINGUAL_MIN_N_VOCAB).expect("resolve");
        // transcribe, Korean hint
        assert_eq!(
            tok.initial_tokens(Some("ko"), false),
            vec![sot, ko, tr, nts]
        );
        // translate task
        assert_eq!(tok.initial_tokens(Some("ko"), true), vec![sot, ko, tl, nts]);
        // unknown hint falls back to English
        assert_eq!(
            tok.initial_tokens(Some("zz"), false),
            vec![sot, en, tr, nts]
        );
    }

    #[test]
    fn suppress_set_includes_task_and_start_tokens() {
        let raw = synthetic_tokenizer();
        let translate = raw.token_to_id("<|translate|>").unwrap() as i32;
        let tok = WhisperTokenizer::from_tokenizer(raw, MULTILINGUAL_MIN_N_VOCAB).expect("resolve");
        assert!(tok.suppress.contains(&tok.sot));
        assert!(tok.suppress.contains(&tok.transcribe));
        assert!(tok.suppress.contains(&translate));
        // sorted and de-duplicated
        let mut sorted = tok.suppress.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, tok.suppress);
    }

    #[test]
    fn build_suppress_set_is_sorted_union() {
        let out = build_suppress_set(5, 8, Some(9), Some(50), None, Some(60), &[3, 1, 3]);
        assert_eq!(out, vec![1, 3, 5, 8, 9, 50, 60]);
    }

    #[test]
    fn decode_text_drops_special_and_timestamp_tokens() {
        let tok = WhisperTokenizer::from_tokenizer(synthetic_tokenizer(), MULTILINGUAL_MIN_N_VOCAB)
            .expect("resolve");
        // Mix text tokens (ids below eot: "a"=0, "b"=2) with specials/timestamps.
        let ids = vec![
            tok.sot,
            tok.transcribe,
            tok.no_timestamps,
            0,
            2,
            tok.timestamp_begin,
        ];
        let text = tok.decode_text(&ids);
        assert!(
            !text.contains("<|"),
            "special tokens must not survive decode: {text:?}"
        );
    }

    #[test]
    fn multilingual_follows_the_model_vocab_like_the_reference() {
        // Every Whisper vocabulary numbers the language tags, the English-only
        // one included, so the tags alone cannot tell the two apart. The
        // reference reads it off `n_vocab` (`>= 51865`); one id below the
        // boundary is an English-only model and gets no language or task
        // token in its prompt.
        let id = |s: &str| synthetic_tokenizer().token_to_id(s).unwrap() as i32;
        let (sot, en, tr, nts) = (
            id("<|startoftranscript|>"),
            id("<|en|>"),
            id("<|transcribe|>"),
            id("<|notimestamps|>"),
        );
        let english =
            WhisperTokenizer::from_tokenizer(synthetic_tokenizer(), MULTILINGUAL_MIN_N_VOCAB - 1)
                .expect("resolve");
        assert!(!english.multilingual);
        assert_eq!(english.initial_tokens(Some("ko"), false), vec![sot, nts]);
        assert_eq!(english.initial_tokens(None, true), vec![sot, nts]);

        let multi =
            WhisperTokenizer::from_tokenizer(synthetic_tokenizer(), MULTILINGUAL_MIN_N_VOCAB)
                .expect("resolve");
        assert!(multi.multilingual);
        assert_eq!(multi.initial_tokens(None, false), vec![sot, en, tr, nts]);
        assert!(is_multilingual_vocab(51866));
        assert!(!is_multilingual_vocab(0));
    }

    #[test]
    fn byte_alphabet_is_gpt2s_reversible_table() {
        let table = byte_level_alphabet();
        // Printable ASCII maps to itself; space and the control bytes move up
        // past U+00FF in byte order.
        assert_eq!(table[usize::from(b'a')], 'a');
        assert_eq!(table[usize::from(b'!')], '!');
        assert_eq!(table[0], '\u{100}');
        assert_eq!(table[usize::from(b' ')], '\u{120}'); // "Ġ"
        assert_eq!(table[usize::from(b'\n')], '\u{10A}'); // "Ċ"
        assert_eq!(table[0xAD], '\u{143}');
        assert_eq!(table[0xFF], '\u{FF}');
        let unique: BTreeSet<char> = table.iter().copied().collect();
        assert_eq!(unique.len(), 256, "the table must be a bijection");
    }

    /// Rank table: every byte at its own value, then the given multi-byte
    /// tokens in order.
    fn ranks_with(extra: &[&[u8]]) -> Vec<Vec<u8>> {
        let mut ranks: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        ranks.extend(extra.iter().map(|t| t.to_vec()));
        ranks
    }

    fn ids(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
        tokenizer.encode(text, false).unwrap().get_ids().to_vec()
    }

    #[test]
    fn recovered_merges_apply_the_lowest_rank_pair_first() {
        // Ranks 256.. are the extra tokens. With "bc" (256) below "ab" (257),
        // "abc" (not in the vocabulary) merges b+c first: [a, bc]. tiktoken's
        // loop merges the adjacent pair whose concatenation ranks lowest.
        let bc_first = byte_level_bpe_from_ranks(&ranks_with(&[b"bc", b"ab"]), &[]).unwrap();
        assert_eq!(ids(&bc_first, "abc"), vec![u32::from(b'a'), 256]);
        // Swapping the two ranks flips the split: [ab, c].
        let ab_first = byte_level_bpe_from_ranks(&ranks_with(&[b"ab", b"bc"]), &[]).unwrap();
        assert_eq!(ids(&ab_first, "abc"), vec![256, u32::from(b'c')]);
        // A merged token keeps merging: "abcb" goes b+c, then a+bc, to
        // [abc, b]; and a whole pre-tokenized piece in the vocabulary is taken
        // as is.
        let three = byte_level_bpe_from_ranks(&ranks_with(&[b"bc", b"ab", b"abc"]), &[]).unwrap();
        assert_eq!(ids(&three, "abcb"), vec![258, u32::from(b'b')]);
        assert_eq!(ids(&three, "cab"), vec![u32::from(b'c'), 257]);
        assert_eq!(ids(&three, "abc"), vec![258]);
    }

    #[test]
    fn byte_level_bpe_round_trips_spaces_and_multibyte_text() {
        let ranks = ranks_with(&[b" h", b"\xc3\xa9"]);
        let specials = vec!["<|endoftext|>".to_string(), "<|x|>".to_string()];
        let tok = byte_level_bpe_from_ranks(&ranks, &specials).unwrap();
        // The GPT-2 split keeps the leading space on the word.
        assert_eq!(ids(&tok, " hé"), vec![256, 257]);
        assert_eq!(ids(&tok, " "), vec![u32::from(b' ')]);
        assert_eq!(tok.decode(&[256, 257], true).unwrap(), " hé");
        // Specials take the ids after the ranks and are skipped on decode.
        assert_eq!(tok.token_to_id("<|endoftext|>"), Some(258));
        assert_eq!(tok.token_to_id("<|x|>"), Some(259));
        assert_eq!(tok.decode(&[258, 256, 259], true).unwrap(), " h");
        // An empty table still builds (nothing to merge).
        assert!(byte_level_bpe_from_ranks(&[], &[]).is_ok());
    }

    #[test]
    fn special_token_table_matches_get_encoding() {
        let specials = whisper_special_tokens(99);
        assert_eq!(specials.len(), 2 + 99 + 6 + TIMESTAMP_TOKENS);
        assert_eq!(specials[0], "<|endoftext|>");
        assert_eq!(specials[1], "<|startoftranscript|>");
        assert_eq!(specials[2], "<|en|>");
        assert_eq!(specials[100], "<|su|>");
        assert_eq!(specials[101], "<|translate|>");
        assert_eq!(specials[106], "<|notimestamps|>");
        assert_eq!(specials[107], "<|0.00|>");
        assert_eq!(specials[108], "<|0.02|>");
        assert_eq!(specials[107 + 1500], "<|30.00|>");
        let v3 = whisper_special_tokens(100);
        assert_eq!(v3[101], "<|yue|>");
        assert_eq!(whisper_special_tokens(1)[2], "<|en|>");
        // Every timestamp prints like Python's "%.2f" of the f64 product: two
        // decimals, never the float's full expansion (0.07000000000000001).
        for (i, t) in specials[107..].iter().enumerate() {
            let value = t
                .strip_prefix("<|")
                .and_then(|t| t.strip_suffix("|>"))
                .unwrap();
            let (whole, frac) = value.split_once('.').unwrap();
            assert_eq!(frac.len(), 2, "{t}");
            assert_eq!(
                whole.parse::<usize>().unwrap() * 100 + frac.parse::<usize>().unwrap(),
                2 * i
            );
        }
        assert_eq!(specials[107 + 7], "<|0.14|>");
        assert_eq!(specials[107 + 1449], "<|28.98|>");
    }

    /// Write a `.tiktoken` file of `n_ranks` ranks shaped like openai/whisper's:
    /// the 256 single bytes, then two-byte tokens in byte order. Named
    /// `multilingual.tiktoken`, its last rank is the `=` (empty token)
    /// placeholder the real file ends with. Also used by the loader tests in
    /// `super`.
    pub(in crate::models::whisper) fn write_rank_file(
        dir: &Path,
        name: &str,
        n_ranks: usize,
    ) -> std::path::PathBuf {
        let engine = base64::engine::general_purpose::STANDARD;
        let placeholder = name == "multilingual.tiktoken";
        let real = n_ranks - usize::from(placeholder);
        let mut out = String::new();
        let mut rank = 0usize;
        for b in 0..=255u8 {
            out.push_str(&format!("{} {rank}\n", engine.encode([b])));
            rank += 1;
        }
        'pairs: for a in 0..=255u8 {
            for b in 0..=255u8 {
                if rank == real {
                    break 'pairs;
                }
                out.push_str(&format!("{} {rank}\n", engine.encode([a, b])));
                rank += 1;
            }
        }
        if placeholder {
            out.push_str(&format!("= {rank}\n"));
        }
        let path = dir.join(name);
        std::fs::write(&path, out).unwrap();
        path
    }

    #[test]
    fn tiktoken_vocab_numbers_the_specials_like_openai_whisper() {
        let dir = tempfile::tempdir().unwrap();
        // multilingual.tiktoken: 50257 ranks; v1/v2 (99 languages) and v3
        // (100) share it.
        let path = write_rank_file(dir.path(), "multilingual.tiktoken", 50257);
        let tok = tokenizer_from_tiktoken(&path, 51865).unwrap();
        assert_eq!(tok.get_vocab_size(true), 51865);
        let id = |s: &str| tok.token_to_id(s);
        assert_eq!(id("<|endoftext|>"), Some(50257));
        assert_eq!(id("<|startoftranscript|>"), Some(50258));
        assert_eq!(id("<|en|>"), Some(50259));
        assert_eq!(id("<|su|>"), Some(50357));
        assert_eq!(id("<|yue|>"), None);
        assert_eq!(id("<|translate|>"), Some(50358));
        assert_eq!(id("<|transcribe|>"), Some(50359));
        assert_eq!(id("<|nospeech|>"), Some(50362));
        assert_eq!(id("<|notimestamps|>"), Some(50363));
        assert_eq!(id("<|0.00|>"), Some(50364));
        assert_eq!(id("<|30.00|>"), Some(51864));
        // The placeholder rank sits just below the specials and decodes to "".
        assert_eq!(tok.id_to_token(50256).as_deref(), Some(""));
        assert_eq!(tok.decode(&[104, 50256, 105], false).unwrap(), "hi");

        let whisper = WhisperTokenizer::from_tokenizer(tok, 51865).unwrap();
        assert!(whisper.multilingual);
        assert_eq!(whisper.language_ids.len(), 99);
        assert_eq!(whisper.blank, Some(i32::from(b' ')));

        let v3 = tokenizer_from_tiktoken(&path, 51866).unwrap();
        assert_eq!(v3.token_to_id("<|yue|>"), Some(50358));
        assert_eq!(v3.token_to_id("<|translate|>"), Some(50359));
        assert_eq!(v3.token_to_id("<|0.00|>"), Some(50365));

        // gpt2.tiktoken: one rank fewer (no <|endoftext|> rank); English-only.
        let gpt2 = write_rank_file(dir.path(), "gpt2.tiktoken", 50256);
        let en = tokenizer_from_tiktoken(&gpt2, 51864).unwrap();
        assert_eq!(en.token_to_id("<|endoftext|>"), Some(50256));
        assert_eq!(en.token_to_id("<|notimestamps|>"), Some(50362));
        assert_eq!(en.token_to_id("<|0.00|>"), Some(50363));
        let en = WhisperTokenizer::from_tokenizer(en, 51864).unwrap();
        assert!(!en.multilingual);
        assert_eq!(
            en.initial_tokens(None, false),
            vec![en.sot, en.no_timestamps]
        );
    }

    #[test]
    fn tiktoken_vocab_refuses_a_size_mismatch_and_impossible_n_vocab() {
        let dir = tempfile::tempdir().unwrap();
        let gpt2 = write_rank_file(dir.path(), "gpt2.tiktoken", 50256);
        // The English-only rank file under a multilingual model is one id short.
        let err = tokenizer_from_tiktoken(&gpt2, 51865)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("51864 ids") && err.contains("n_vocab 51865"),
            "{err}"
        );
        // num_languages = n_vocab - 51765 - multilingual must be 1..=100.
        for n_vocab in [0, 51765, 51867, i32::MAX] {
            let err = tokenizer_from_tiktoken(&gpt2, n_vocab)
                .unwrap_err()
                .to_string();
            assert!(err.contains("language tokens"), "{n_vocab}: {err}");
        }
        // The one-language boundary is accepted when the sizes add up.
        let one = write_rank_file(dir.path(), "one.tiktoken", 50256);
        assert!(tokenizer_from_tiktoken(&one, 51766).is_ok());
    }

    #[test]
    fn tiktoken_rank_file_rejects_malformed_tables() {
        let dir = tempfile::tempdir().unwrap();
        let engine = base64::engine::general_purpose::STANDARD;
        let (a, b) = (engine.encode("a"), engine.encode("b"));
        let cases = [
            ("empty", String::new(), "no BPE ranks"),
            ("gap", format!("{a} 0\n{b} 2\n"), "no token for rank 1"),
            (
                "dup-rank",
                format!("{a} 0\n{b} 0\n"),
                "rank 0 appears twice",
            ),
            ("dup-token", format!("{a} 0\n{a} 1\n"), "already has rank 0"),
            ("base64", "@@@ 0\n".to_string(), "invalid base64"),
            ("rank", format!("{a} x\n"), "invalid rank"),
            ("columns", format!("{a} 0 extra\n"), "expected"),
            ("one-column", format!("{a}\n"), "expected"),
            ("no-token", " 0\n".to_string(), "expected"),
            ("two-empty", "= 0\n== 1\n".to_string(), "already has rank 0"),
            ("padding-inside", format!("{a}=x 0\n"), "invalid base64"),
        ];
        for (name, content, want) in cases {
            let path = dir.path().join(name);
            std::fs::write(&path, content).unwrap();
            let err = parse_tiktoken_ranks(&path, 8).unwrap_err().to_string();
            assert!(err.contains(want), "{name}: {err}");
        }
        // Blank lines are skipped, ranks may arrive out of order, and a bare
        // `=` is the empty placeholder token openai/whisper's file ends with.
        let path = dir.path().join("ok");
        std::fs::write(&path, format!("\n{b} 1\n\n{a} 0\n= 2\n")).unwrap();
        assert_eq!(
            parse_tiktoken_ranks(&path, 8).unwrap(),
            vec![b"a".to_vec(), b"b".to_vec(), Vec::new()]
        );
        // The bound itself: the last rank that fits is accepted, the next one
        // (and anything up to usize::MAX) is refused on its own line.
        assert_eq!(parse_tiktoken_ranks(&path, 3).unwrap().len(), 3);
        let err = parse_tiktoken_ranks(&path, 2).unwrap_err().to_string();
        assert!(
            err.contains("line 5") && err.contains("rank 2 is out of range"),
            "{err}"
        );
        for rank in [8, 99_999_999_999, usize::MAX] {
            std::fs::write(&path, format!("{a} 0\n{b} {rank}\n")).unwrap();
            let err = parse_tiktoken_ranks(&path, 8).unwrap_err().to_string();
            assert!(
                err.contains(&format!("rank {rank} is out of range"))
                    && err.contains("room for 8 ranks (0..=7)"),
                "{rank}: {err}"
            );
        }
        // A zero bound refuses every rank, including 0.
        let err = parse_tiktoken_ranks(&path, 0).unwrap_err().to_string();
        assert!(err.contains("rank 0 is out of range"), "{err}");
    }

    #[test]
    fn tiktoken_rank_file_bounds_file_and_token_size() {
        let dir = tempfile::tempdir().unwrap();
        let engine = base64::engine::general_purpose::STANDARD;
        let path = dir.path().join("tokens");
        // The longest token accepted is MAX_TIKTOKEN_TOKEN_BYTES; one byte
        // more is refused on its own line, before merge recovery sees it.
        let longest = engine.encode(vec![b'-'; MAX_TIKTOKEN_TOKEN_BYTES]);
        std::fs::write(&path, format!("{longest} 0\n")).unwrap();
        assert_eq!(parse_tiktoken_ranks(&path, 8).unwrap()[0].len(), 256);
        let too_long = engine.encode(vec![b'-'; MAX_TIKTOKEN_TOKEN_BYTES + 1]);
        std::fs::write(&path, format!("{longest} 0\n{too_long} 1\n")).unwrap();
        let err = parse_tiktoken_ranks(&path, 8).unwrap_err().to_string();
        assert!(
            err.contains("line 2") && err.contains("token is 257 bytes"),
            "{err}"
        );
        // A file past the size cap is refused before it is parsed, even when
        // every line would be valid.
        let big = dir.path().join("big");
        let line = format!("{} 0\n", engine.encode("a"));
        let copies = (MAX_TIKTOKEN_FILE_BYTES as usize / line.len()) + 1;
        std::fs::write(&big, line.repeat(copies)).unwrap();
        let err = parse_tiktoken_ranks(&big, 8).unwrap_err().to_string();
        assert!(err.contains("larger than"), "{err}");
        // Invalid UTF-8 is an error, not a panic.
        let bin = dir.path().join("bin");
        std::fs::write(&bin, [0xFFu8, 0xFE, b' ', b'0', b'\n']).unwrap();
        let err = parse_tiktoken_ranks(&bin, 8).unwrap_err().to_string();
        assert!(err.contains("not UTF-8"), "{err}");
    }

    /// Append `line` to a full-size synthetic `multilingual.tiktoken` and
    /// build it for n_vocab 51865 (50257 ranks + 1608 specials).
    fn build_with_extra_rank_line(line: &str) -> Result<Tokenizer> {
        let dir = tempfile::tempdir().unwrap();
        let path = write_rank_file(dir.path(), "multilingual.tiktoken", 50257);
        let mut content = std::fs::read_to_string(&path).unwrap();
        content.push_str(line);
        content.push('\n');
        std::fs::write(&path, content).unwrap();
        tokenizer_from_tiktoken(&path, 51865)
    }

    #[test]
    fn tiktoken_rank_beyond_n_vocab_is_refused_before_it_sizes_the_table() {
        // A single line with a huge rank used to resize the table to
        // rank + 1 entries (terabytes) and abort the process.
        for rank in ["99999999999", "50257"] {
            let err = build_with_extra_rank_line(&format!("YQ== {rank}"))
                .err()
                .unwrap()
                .to_string();
            assert!(
                err.contains(&format!("rank {rank} is out of range"))
                    && err.contains("room for 50257 ranks (0..=50256)"),
                "{rank}: {err}"
            );
        }
        // One past u64: not a rank at all.
        let err = build_with_extra_rank_line("YQ== 18446744073709551616")
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("invalid rank"), "{err}");
    }

    #[test]
    fn tiktoken_rank_usize_max_is_refused_without_overflow() {
        // `rank + 1` used to wrap to 0 for usize::MAX (or panic with overflow
        // checks), and the table was then indexed out of bounds.
        let err = build_with_extra_rank_line(&format!("YQ== {}", usize::MAX))
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains(&format!("rank {} is out of range", usize::MAX)),
            "{err}"
        );
    }

    #[test]
    fn from_dir_prefers_tokenizer_json_then_the_rank_file_the_vocab_needs() {
        let dir = tempfile::tempdir().unwrap();
        // Nothing to load: the error names the file this vocabulary needs.
        let err = WhisperTokenizer::from_dir(dir.path(), 51865)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("tokenizer.json") && err.contains("multilingual.tiktoken"),
            "{err}"
        );
        let err = WhisperTokenizer::from_dir(dir.path(), 51864)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("gpt2.tiktoken"), "{err}");

        write_rank_file(dir.path(), "multilingual.tiktoken", 50257);
        let tok = WhisperTokenizer::from_dir(dir.path(), 51865).unwrap();
        assert_eq!(tok.sot, 50258);

        // A tokenizer.json beside it wins, as it always did.
        synthetic_tokenizer()
            .save(dir.path().join("tokenizer.json"), false)
            .unwrap();
        let tok = WhisperTokenizer::from_dir(dir.path(), 51865).unwrap();
        assert_eq!(
            tok.sot,
            synthetic_tokenizer()
                .token_to_id("<|startoftranscript|>")
                .unwrap() as i32
        );
    }
}
