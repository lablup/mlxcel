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

//! SentencePiece added-token matching tests (#1758).

use super::*;
use crate::tokenizer::{
    MlxcelTokenizer, SP_CLASSES_PREFERRING_TOKENIZER_MODEL, SentencePieceTokenizer, load_tokenizer,
    parse_special_tokens,
};
use sentencepiece::SentencePieceProcessor;

fn text(s: &str) -> Piece {
    Piece::Text(s.to_string())
}

fn vocab(entries: &[(u32, AddedToken)]) -> SpAddedVocab {
    SpAddedVocab::new(entries)
}

fn plain(content: &str, special: bool) -> AddedToken {
    AddedToken::from(content.to_string(), special)
}

#[test]
fn special_and_non_special_tokens_both_split_out() {
    let v = vocab(&[
        (100, plain("<|im_start|>", true)),
        (101, plain("<tool_call>", false)),
        (102, plain("</tool_call>", false)),
    ]);
    assert_eq!(
        v.split("<|im_start|>call<tool_call>{}</tool_call>", true),
        vec![
            Piece::Token(100),
            text("call"),
            Piece::Token(101),
            text("{}"),
            Piece::Token(102),
        ]
    );
    assert_eq!(v.id_of("<tool_call>"), Some(101));
    assert_eq!(v.id_of("<|im_start|>"), Some(100));
    assert_eq!(v.id_of("tool_call"), None);
}

#[test]
fn text_without_any_added_token_is_one_piece() {
    let v = vocab(&[(101, plain("<tool_call>", false))]);
    assert_eq!(v.split("a < b > c", true), vec![text("a < b > c")]);
    assert_eq!(v.split("", true), Vec::<Piece>::new());
    assert_eq!(SpAddedVocab::new(&[]).split("x", true), vec![text("x")]);
}

/// Leftmost wins over longer, and at one position the longest wins.
#[test]
fn matching_is_leftmost_then_longest() {
    let v = vocab(&[
        (10, plain("<a>", false)),
        (11, plain("<a><b>", false)),
        (12, plain("a><b", false)),
    ]);
    assert_eq!(
        v.split("x<a><b>y<a>", true),
        vec![text("x"), Piece::Token(11), text("y"), Piece::Token(10)]
    );
}

/// `parse_special: false` keeps a control token written into the text as
/// text, while a non-special (user-defined) token is still recognized.
#[test]
fn parse_special_off_matches_only_non_special_tokens() {
    let v = vocab(&[
        (100, plain("<|im_start|>", true)),
        (101, plain("<tool_call>", false)),
    ]);
    assert_eq!(
        v.split("<|im_start|><tool_call>", false),
        vec![text("<|im_start|>"), Piece::Token(101)]
    );
    assert_eq!(v.lookup("<|im_start|>", false), None);
}

#[test]
fn rstrip_and_lstrip_eat_neighbouring_whitespace() {
    let v = vocab(&[
        (1, plain("<r>", false).rstrip(true)),
        (2, plain("<l>", false).lstrip(true)),
    ]);
    assert_eq!(
        v.split("a <r>  b", true),
        vec![text("a "), Piece::Token(1), text("b")]
    );
    assert_eq!(
        v.split("a  <l> b", true),
        vec![text("a"), Piece::Token(2), text(" b")]
    );
    // Fully stripped neighbours disappear rather than becoming empty pieces.
    assert_eq!(v.split("<r>   ", true), vec![Piece::Token(1)]);
}

/// A `single_word` token touching a non-space neighbour is folded into it
/// and so stops being a token, which is what keeps a common substring from
/// firing inside a longer word.
#[test]
fn single_word_tokens_only_match_as_whole_words() {
    let v = vocab(&[(7, plain("cat", false).single_word(true))]);
    assert_eq!(v.split("cat", true), vec![Piece::Token(7)]);
    assert_eq!(
        v.split("a cat sat", true),
        vec![text("a "), Piece::Token(7), text(" sat")]
    );
    assert_eq!(v.split("concat", true), vec![text("concat")]);
    assert_eq!(v.split("catalog", true), vec![text("catalog")]);
    assert_eq!(
        v.split("a catalog", true),
        vec![text("a "), text("catalog")]
    );
}

/// `rstrip` runs first, but the `single_word` fold appends the right
/// neighbour as it was before stripping, exactly as the Python loop does.
#[test]
fn a_single_word_right_fold_uses_the_unstripped_neighbour() {
    let v = vocab(&[(4, plain("<w>", false).rstrip(true).single_word(true))]);
    assert_eq!(v.split("<w>\tx", true), vec![text("<w>\tx")]);
    assert_eq!(v.split("<w> x", true), vec![Piece::Token(4), text("x")]);
}

/// A `single_word` token glued to another added token is folded into it,
/// and the merged string is no longer any token, so both become text.
#[test]
fn a_single_word_token_next_to_another_token_turns_both_into_text() {
    let v = vocab(&[
        (1, plain("<a>", false).single_word(true)),
        (2, plain("<b>", false)),
    ]);
    assert_eq!(v.split("<a><b>", true), vec![text("<a><b>")]);
    assert_eq!(
        v.split("<a> <b>", true),
        vec![Piece::Token(1), text(" "), Piece::Token(2)]
    );
}

/// A multibyte content whose first byte also starts a different character in
/// the text only matches on the character it really is.
#[test]
fn multibyte_contents_match_only_whole_characters() {
    let v = vocab(&[(9, plain("가나", false))]);
    assert_eq!(v.split("각가나", true), vec![text("각"), Piece::Token(9)]);
    assert_eq!(v.split("가각", true), vec![text("가각")]);
}

#[test]
fn a_content_declared_twice_resolves_to_the_higher_id() {
    let v = vocab(&[(5, plain("<x>", false)), (9, plain("<x>", true))]);
    assert_eq!(v.id_of("<x>"), Some(9));
    assert_eq!(v.split("<x>", true), vec![Piece::Token(9)]);
}

#[test]
fn empty_contents_are_ignored() {
    let v = vocab(&[(5, plain("", false))]);
    assert_eq!(v.split("abc", true), vec![text("abc")]);
    assert_eq!(v.id_of(""), None);
}

#[test]
fn multibyte_text_around_tokens_is_preserved() {
    let v = vocab(&[(3, plain("<t>", false))]);
    assert_eq!(
        v.split("가<t>😀", true),
        vec![text("가"), Piece::Token(3), text("😀")]
    );
}

#[test]
fn reading_keeps_flags_and_falls_back_to_added_tokens_json() {
    let dir = tempfile::tempdir().expect("temp dir");
    let config = serde_json::json!({
        "added_tokens_decoder": {
            "100": {"content": "<|im_start|>", "special": true},
            "101": {"content": "<tool_call>", "special": false, "rstrip": true},
            "bogus": {"content": "<skip>", "special": true},
            "102": {"special": false}
        }
    });
    let tokens = read_sp_added_tokens(Some(&config), dir.path());
    let summary: Vec<(u32, &str, bool, bool)> = tokens
        .iter()
        .map(|(id, t)| (*id, t.content.as_str(), t.special, t.rstrip))
        .collect();
    assert_eq!(
        summary,
        vec![
            (100, "<|im_start|>", true, false),
            (101, "<tool_call>", false, true)
        ]
    );

    // No decoder table: `added_tokens.json` entries are plain, non-special.
    std::fs::write(
        dir.path().join("added_tokens.json"),
        r#"{"<think>": 7, "</think>": 8}"#,
    )
    .unwrap();
    let tokens = read_sp_added_tokens(Some(&serde_json::json!({})), dir.path());
    let summary: Vec<(u32, &str, bool)> = tokens
        .iter()
        .map(|(id, t)| (*id, t.content.as_str(), t.special))
        .collect();
    assert_eq!(summary, vec![(7, "<think>", false), (8, "</think>", false)]);
    // The decoder wins when both are present.
    let tokens = read_sp_added_tokens(Some(&config), dir.path());
    assert_eq!(tokens.len(), 2);
}

// ---------------------------------------------------------------------------
// End to end through `SentencePieceTokenizer`, on a real (tiny) SentencePiece
// model built in memory so the test needs no checkpoint.
// ---------------------------------------------------------------------------

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn len_field(field: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(field << 3 | 2), &mut out);
    varint(payload.len() as u64, &mut out);
    out.extend_from_slice(payload);
    out
}

fn varint_field(field: u32, value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(field << 3), &mut out);
    varint(value, &mut out);
    out
}

/// A character-model `ModelProto`: `<unk>`, `<s>`, `</s>`, then one normal
/// piece per character of `chars`, with an identity normalizer and no dummy
/// prefix so ids are easy to predict (piece `n` of `chars` is id `n + 3`).
fn char_model(chars: &str) -> SentencePieceProcessor {
    let pieces: Vec<String> = chars.chars().map(String::from).collect();
    SentencePieceProcessor::from_serialized_proto(&char_model_proto(&pieces))
        .expect("char model loads")
}

/// The serialized [`char_model`], with one normal piece per entry of `pieces`.
fn char_model_proto(pieces: &[String]) -> Vec<u8> {
    let piece = |text: &str, kind: u64| {
        let mut body = len_field(1, text.as_bytes());
        body.push(2 << 3 | 5); // score, fixed32
        body.extend_from_slice(&0f32.to_le_bytes());
        body.extend(varint_field(3, kind));
        len_field(1, &body)
    };
    let mut proto = piece("<unk>", 2);
    proto.extend(piece("<s>", 3));
    proto.extend(piece("</s>", 3));
    for text in pieces {
        proto.extend(piece(text, 1));
    }
    // trainer_spec.model_type = CHAR
    proto.extend(len_field(2, &varint_field(3, 4)));
    let mut normalizer = len_field(1, b"identity");
    normalizer.extend(varint_field(3, 0)); // add_dummy_prefix
    normalizer.extend(varint_field(4, 0)); // remove_extra_whitespaces
    normalizer.extend(varint_field(5, 1)); // escape_whitespaces
    proto.extend(len_field(3, &normalizer));
    proto
}

const CHARS: &str = "<>/|_abceilmnorst{}\u{2581}";

/// Id of a character in [`CHARS`].
fn char_id(c: char) -> u32 {
    CHARS.chars().position(|x| x == c).expect("char in model") as u32 + 3
}

fn sp_tokenizer() -> MlxcelTokenizer {
    let added = vec![
        (100, plain("<|im_start|>", true)),
        (101, plain("<tool_call>", false)),
        (102, plain("</tool_call>", false)),
    ];
    MlxcelTokenizer::SentencePiece(SentencePieceTokenizer::new(
        char_model(CHARS),
        added,
        Some(1),
        false,
    ))
}

#[test]
fn non_special_added_tokens_resolve_and_encode_as_one_id() {
    let tok = sp_tokenizer();
    assert_eq!(tok.token_to_id("<|im_start|>"), Some(100));
    assert_eq!(tok.token_to_id("<tool_call>"), Some(101));
    assert_eq!(tok.token_to_id("</tool_call>"), Some(102));
    // Ordinary pieces still resolve through the model.
    assert_eq!(tok.token_to_id("a"), Some(char_id('a')));

    assert_eq!(tok.encode("<tool_call>", true).unwrap(), vec![101]);
    assert_eq!(
        tok.encode("<|im_start|>a<tool_call>{}</tool_call>", true)
            .unwrap(),
        vec![100, char_id('a'), 101, char_id('{'), char_id('}'), 102]
    );
}

#[test]
fn skip_special_tokens_still_drops_only_special_tokens() {
    let tok = sp_tokenizer();
    let ids = tok
        .encode("<|im_start|>a<tool_call>b</tool_call>", true)
        .unwrap();
    assert_eq!(
        tok.decode(&ids, false).unwrap(),
        "<|im_start|>a<tool_call>b</tool_call>"
    );
    assert_eq!(
        tok.decode(&ids, true).unwrap(),
        "a<tool_call>b</tool_call>",
        "the special token is skipped, the non-special ones are text"
    );
}

#[test]
fn parse_special_off_still_recognizes_non_special_tokens() {
    let tok = sp_tokenizer();
    let ids = tok
        .encode_with_special("<|im_start|><tool_call>", false, false)
        .unwrap();
    assert_eq!(ids.last(), Some(&101));
    assert!(
        !ids.contains(&100),
        "a control spelling stays text: {ids:?}"
    );
    assert_eq!(ids.len(), "<|im_start|>".chars().count() + 1);
}

/// The loader feeds `added_tokens_decoder` straight into the tokenizer:
/// non-special entries are no longer decode-only.
#[test]
fn the_loader_registers_non_special_entries_for_encoding() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "100": {"content": "<|im_start|>", "special": true},
                "101": {"content": "<tool_call>", "special": false}
            }
        })
        .to_string(),
    )
    .unwrap();
    let config = parse_special_tokens(dir.path());
    let tok = SentencePieceTokenizer::new(char_model(CHARS), config.added_tokens, None, false);
    assert_eq!(tok.token_to_id("<tool_call>"), Some(101));
    assert_eq!(tok.encode("<tool_call>", true).unwrap(), vec![101]);
    assert_eq!(tok.decode(&[100, 101], true).unwrap(), "<tool_call>");
}

/// A content declared twice, once special at a lower id and once not at a
/// higher one, resolves to the same (higher) id through `token_to_id` and
/// `encode`, as transformers' `_added_tokens_encoder` does.
#[test]
fn token_to_id_and_encode_agree_on_a_duplicated_content() {
    let tok = MlxcelTokenizer::SentencePiece(SentencePieceTokenizer::new(
        char_model(CHARS),
        vec![(100, plain("<x>", true)), (101, plain("<x>", false))],
        None,
        false,
    ));
    assert_eq!(tok.token_to_id("<x>"), Some(101));
    assert_eq!(tok.encode("<x>", true).unwrap(), vec![101]);
}

/// A longer special token hides a shorter non-special one only while special
/// tokens are matched.
#[test]
fn a_shorter_token_matches_when_the_longer_one_is_not_parsed() {
    let v = vocab(&[(1, plain("<a", false)), (2, plain("<a>", true))]);
    assert_eq!(v.split("<a>", true), vec![Piece::Token(2)]);
    assert_eq!(v.split("<a>", false), vec![Piece::Token(1), text(">")]);
    assert_eq!(v.split("<\u{e9}", true), vec![text("<\u{e9}")]);
}

/// A padded logit row with no vocabulary entry is dropped, so it cannot blank
/// the text around it.
#[test]
fn decoding_skips_ids_outside_the_vocabulary() {
    let tok = sp_tokenizer();
    let ids = [char_id('a'), 5000, char_id('b'), 101, u32::MAX];
    assert_eq!(tok.decode(&ids, false).unwrap(), "ab<tool_call>");
}

// ---------------------------------------------------------------------------
// ERNIE-4.5 and InternLM3: `tokenizer.model` wins over a lossy
// `tokenizer.json` (#4246, #4264).
// ---------------------------------------------------------------------------

const ERNIE_BOS: &str = "<|begin_of_sentence|>";

/// A directory laid out like a re-saved slow-only checkpoint: the SentencePiece
/// model holds `added_token` as an ordinary piece, `tokenizer_config.json`
/// declares that same id as an added token and has no `add_bos_token`, and the
/// converted `tokenizer.json` neither maps spaces to `U+2581` nor lists the
/// token. Returns the token's id.
fn resaved_sp_checkpoint(dir: &std::path::Path, tokenizer_class: &str, added_token: &str) -> u32 {
    let mut pieces: Vec<String> = CHARS.chars().map(String::from).collect();
    pieces.push(added_token.to_string());
    let added_id = pieces.len() as u32 + 2;
    std::fs::write(dir.join("tokenizer.model"), char_model_proto(&pieces)).unwrap();

    let mut vocab = serde_json::Map::new();
    for (id, piece) in ["<unk>", "<s>", "</s>"]
        .into_iter()
        .chain(pieces.iter().map(String::as_str))
        .enumerate()
    {
        vocab.insert(piece.to_string(), id.into());
    }
    let tokenizer_json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": {"type": "Prepend", "prepend": "\u{2581}"},
        "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": "<unk>",
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": true, "byte_fallback": true, "vocab": vocab, "merges": []
        }
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json.to_string()).unwrap();

    let config = serde_json::json!({
        "tokenizer_class": tokenizer_class,
        "added_tokens_decoder": {added_id.to_string(): {"content": added_token, "special": true}}
    });
    std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
    added_id
}

#[test]
fn an_ernie_checkpoint_loads_tokenizer_model_over_its_lossy_tokenizer_json() {
    let dir = tempfile::tempdir().expect("temp dir");
    let bos = resaved_sp_checkpoint(dir.path(), "Ernie4_5_Tokenizer", ERNIE_BOS);
    let tok = load_tokenizer(dir.path()).expect("load");
    assert!(matches!(tok, MlxcelTokenizer::SentencePiece(_)));

    let text = format!("{ERNIE_BOS}a b");
    let ids = tok.encode(&text, false).unwrap();
    // One id for the added token although the model's own vocabulary holds it,
    // no phantom leading space, and the inner space as a word boundary.
    assert_eq!(
        ids,
        vec![bos, char_id('a'), char_id('\u{2581}'), char_id('b')]
    );
    assert_eq!(tok.decode(&ids, false).unwrap(), text);
    assert_eq!(tok.decode(&ids, true).unwrap(), "a b");
}

/// A re-saved InternLM3 directory also lost `add_bos_token`, which its
/// tokenizer's constructor defaults to true, so the absent key means a BOS and
/// only an explicit `false` turns it off.
#[test]
fn an_internlm3_checkpoint_loads_tokenizer_model_and_keeps_its_bos() {
    let dir = tempfile::tempdir().expect("temp dir");
    let im_start = resaved_sp_checkpoint(dir.path(), "InternLM3Tokenizer", "<|im_start|>");
    let text = "<|im_start|>a b";
    let bare = vec![im_start, char_id('a'), char_id('\u{2581}'), char_id('b')];
    let with_bos = [&[1][..], &bare].concat();

    let tok = load_tokenizer(dir.path()).expect("load");
    assert!(matches!(tok, MlxcelTokenizer::SentencePiece(_)));
    assert_eq!(tok.encode(text, false).unwrap(), bare);
    assert_eq!(tok.encode(text, true).unwrap(), with_bos);
    assert_eq!(tok.decode(&bare, false).unwrap(), text);

    // The published layout, with no `tokenizer.json`, gives the same ids.
    std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
    let tok = load_tokenizer(dir.path()).expect("load");
    assert_eq!(tok.encode(text, true).unwrap(), with_bos);

    let config_path = dir.path().join("tokenizer_config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    for (add_bos, expected) in [(false, &bare), (true, &with_bos)] {
        config["add_bos_token"] = add_bos.into();
        std::fs::write(&config_path, config.to_string()).unwrap();
        let tok = load_tokenizer(dir.path()).expect("load");
        assert_eq!(&tok.encode(text, true).unwrap(), expected, "{add_bos}");
    }
}

/// The preference is limited to the listed classes and needs the SentencePiece
/// file: every other checkpoint keeps loading its `tokenizer.json`.
#[test]
fn other_classes_and_json_only_checkpoints_keep_tokenizer_json() {
    let dir = tempfile::tempdir().expect("temp dir");
    resaved_sp_checkpoint(dir.path(), "LlamaTokenizer", ERNIE_BOS);
    let tok = load_tokenizer(dir.path()).expect("load");
    assert!(matches!(tok, MlxcelTokenizer::HuggingFace(_)));

    for class in SP_CLASSES_PREFERRING_TOKENIZER_MODEL {
        let dir = tempfile::tempdir().expect("temp dir");
        resaved_sp_checkpoint(dir.path(), class, ERNIE_BOS);
        std::fs::remove_file(dir.path().join("tokenizer.model")).unwrap();
        let tok = load_tokenizer(dir.path()).expect("load");
        assert!(matches!(tok, MlxcelTokenizer::HuggingFace(_)), "{class}");
    }
}

/// The published ERNIE-4.5 checkpoints against ids from their own slow
/// `Ernie4_5_Tokenizer` (transformers 5.12.1, `add_special_tokens=False`).
/// Baidu's `ERNIE-4.5-21B-A3B-PT` fast `tokenizer.json` gives the same ids.
#[test]
fn ernie_checkpoints_encode_like_their_slow_tokenizer() {
    const CASES: [(&str, &[u32]); 5] = [
        (
            "<|begin_of_sentence|>Hello world, how are you",
            &[100273, 16276, 3135, 93938, 1299, 524, 536],
        ),
        (
            "<|begin_of_sentence|>User: What is the capital of France?\nAssistant: ",
            &[
                100273, 2969, 93963, 1912, 357, 290, 9689, 315, 10298, 94009, 23, 92267, 93963,
                93919,
            ],
        ),
        (" Hello", &[30802]),
        ("a  b\n\nc", &[93922, 269, 93939, 23, 23, 93930]),
        // The emoji has no piece and goes through four byte-fallback ids.
        (
            "\u{4e2d}\u{6587} \u{d14c}\u{c2a4}\u{d2b8} \u{1f600}",
            &[11422, 93919, 99817, 87293, 93919, 253, 172, 165, 141],
        ),
    ];
    for dir in [
        "models/ernie-4.5-0.3b-4bit",
        "models/ernie-4.5-21b-a3b-pt-4bit",
    ] {
        let model_dir = std::path::Path::new(dir);
        if !model_dir.join("tokenizer.model").exists() {
            crate::test_support::pinned_checkpoint::skip_or_fail_pinned_checkpoint(
                "ernie_checkpoints_encode_like_their_slow_tokenizer",
                &format!("ERNIE-4.5 checkpoint not present at {dir}"),
            );
            continue;
        }
        let tok = load_tokenizer(model_dir).expect("load ERNIE tokenizer");
        let space_byte = tok.token_to_id("<0x20>").expect("byte-fallback space");
        for (text, expected) in CASES {
            let ids = tok.encode(text, false).unwrap();
            assert_eq!(ids, expected, "{dir}: {text:?}");
            assert!(!ids.contains(&space_byte), "{dir}: {text:?}");
            assert_eq!(tok.decode(&ids, false).unwrap(), text, "{dir}");
        }

        // Streaming decodes a character's bytes as they arrive: an incomplete
        // sequence must come back as U+FFFD, not panic or fail.
        for held in 1..4 {
            let partial = tok.decode(&[253, 172, 165][..held], false).unwrap();
            assert!(partial.ends_with('\u{FFFD}'), "{dir}: {partial:?}");
        }
    }
}

/// The published InternLM3 checkpoint against ids from its own slow
/// `InternLM3Tokenizer` (transformers 4.57.6 and 5.12.1, `add_special_tokens`
/// on). SentencePiece run directly on `tokenizer.model` gives the same ids for
/// the text between added tokens.
#[test]
fn internlm3_encodes_like_its_slow_tokenizer() {
    const CASES: [(&str, &[u32]); 6] = [
        (
            "Hello world, how are you?",
            &[1, 4393, 4326, 27980, 1440, 599, 548, 28039],
        ),
        ("a   b    c", &[1, 27960, 260, 27979, 261, 27968]),
        ("<|im_start|>", &[1, 128132]),
        ("a <|im_start|> b", &[1, 27960, 27956, 128132, 304]),
        // The emoji has no piece and goes through four byte-fallback ids.
        (
            "Hello \u{1f600} world",
            &[1, 4393, 27956, 243, 162, 155, 131, 4326],
        ),
        (
            "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
            &[
                1, 128132, 556, 27965, 2623, 332, 272, 10011, 331, 18805, 28039, 128131, 27965,
                128132, 33314, 5000, 27965,
            ],
        ),
    ];
    let model_dir = std::path::Path::new("models/internlm3-8b-instruct-4bit");
    if !model_dir.join("tokenizer.model").exists() {
        crate::test_support::pinned_checkpoint::skip_or_fail_pinned_checkpoint(
            "internlm3_encodes_like_its_slow_tokenizer",
            &format!(
                "InternLM3 checkpoint not present at {}",
                model_dir.display()
            ),
        );
        return;
    }
    let tok = load_tokenizer(model_dir).expect("load InternLM3 tokenizer");
    for (text, expected) in CASES {
        assert_eq!(tok.encode(text, true).unwrap(), expected, "{text:?}");
        let bare = tok.encode(text, false).unwrap();
        assert_eq!(bare, expected[1..], "{text:?}");
        assert_eq!(tok.decode(&bare, false).unwrap(), text);
    }
}
