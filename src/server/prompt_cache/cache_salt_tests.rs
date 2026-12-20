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

//! Unit tests for `cache_salt` parsing, seed derivation and redaction (#4106).

use serde::Deserialize;
use serde_json::json;

use super::*;
use crate::server::prompt_cache::block_hash::{ApcHashAlgo, BlockHashChain};
use crate::server::prompt_cache::key::{MultimodalDigest, PromptCacheKey, multimodal_digest};

fn salt(value: &str) -> CacheSalt {
    CacheSalt::parse(value).unwrap().unwrap()
}

#[test]
fn empty_salt_is_absent_and_overlong_salt_is_refused() {
    assert_eq!(CacheSalt::parse(""), Ok(None));
    let max = "a".repeat(MAX_CACHE_SALT_BYTES);
    assert!(CacheSalt::parse(&max).unwrap().is_some());
    let over = "a".repeat(MAX_CACHE_SALT_BYTES + 1);
    assert_eq!(CacheSalt::parse(&over), Err(CacheSaltError::TooLong));
}

#[test]
fn json_salt_accepts_string_and_null_only() {
    assert_eq!(CacheSalt::parse_json(&json!(null)), Ok(None));
    assert_eq!(CacheSalt::parse_json(&json!("")), Ok(None));
    assert_eq!(
        CacheSalt::parse_json(&json!("org-a")),
        Ok(Some(salt("org-a")))
    );
    for bad in [
        json!(7),
        json!(true),
        json!(["org-a"]),
        json!({"v": "org-a"}),
    ] {
        assert_eq!(CacheSalt::parse_json(&bad), Err(CacheSaltError::NotAString));
    }
}

#[test]
fn seed_depends_only_on_the_salt() {
    assert_eq!(salt("org-a").seed(), salt("org-a").seed());
    assert_ne!(salt("org-a").seed(), salt("org-b").seed());
    // The seed never equals the unsalted first-block parent.
    assert_ne!(salt("org-a").seed().apc_parent(), ApcBlockHash::ZERO);
    assert_eq!(apc_chain_seed(None), ApcBlockHash::ZERO);
}

#[test]
fn debug_output_never_contains_the_salt_or_its_seed() {
    let secret = "tenant-secret-value";
    let s = salt(secret);
    let seed = s.seed();
    let printed = format!("{s:?} {seed:?} {:?}", Some(&s));
    assert!(!printed.contains(secret), "{printed}");
    assert!(
        !printed.contains(&seed.apc_parent().short_hex()),
        "{printed}"
    );
    // Error messages do not quote the value either.
    let over = "x".repeat(MAX_CACHE_SALT_BYTES + 1);
    let err = CacheSalt::parse(&over).unwrap_err().to_string();
    assert!(!err.contains("xxxx"), "{err}");
}

#[derive(Debug, Deserialize)]
struct Probe {
    #[serde(default, deserialize_with = "deserialize_optional")]
    cache_salt: Option<CacheSalt>,
}

#[test]
fn field_deserializer_maps_absent_null_and_empty_to_none() {
    for body in [
        json!({}),
        json!({"cache_salt": null}),
        json!({"cache_salt": ""}),
    ] {
        let probe: Probe = serde_json::from_value(body).unwrap();
        assert!(probe.cache_salt.is_none());
    }
    let probe: Probe = serde_json::from_value(json!({"cache_salt": "org-a"})).unwrap();
    assert_eq!(probe.cache_salt, Some(salt("org-a")));
}

#[test]
fn field_deserializer_refuses_non_string_and_overlong_without_echo() {
    assert!(serde_json::from_value::<Probe>(json!({"cache_salt": 42})).is_err());
    let over = "q".repeat(MAX_CACHE_SALT_BYTES + 1);
    let err = serde_json::from_value::<Probe>(json!({ "cache_salt": over })).unwrap_err();
    assert!(!err.to_string().contains("qqqq"), "{err}");
}

#[test]
fn resolve_prefers_the_typed_field_and_validates_nested_extra_body() {
    let typed = salt("root");
    let nested = json!({"cache_salt": "nested"});
    let nested = nested.as_object();
    assert_eq!(resolve(Some(&typed), nested), Ok(Some(salt("root"))));
    assert_eq!(resolve(None, nested), Ok(Some(salt("nested"))));
    assert_eq!(resolve(None, None), Ok(None));
    let bad = json!({"cache_salt": 1});
    assert_eq!(
        resolve(None, bad.as_object()),
        Err(CacheSaltError::NotAString)
    );
}

// ---------------------------------------------------------------------------
// Hash chain: same, different and absent salt (issue #4106 acceptance).
// ---------------------------------------------------------------------------

fn chain(tokens: &[i32], seed: Option<&CacheSaltSeed>) -> BlockHashChain {
    BlockHashChain::compute_seeded(
        tokens,
        16,
        ApcHashAlgo::Sha256,
        MultimodalDigest::empty().as_bytes(),
        apc_chain_seed(seed),
    )
}

#[test]
fn absent_salt_chain_is_byte_identical_to_the_unseeded_chain() {
    let tokens: Vec<i32> = (0..70).collect();
    for algo in [ApcHashAlgo::Sha256, ApcHashAlgo::Blake3] {
        let extra = MultimodalDigest::empty();
        let plain = BlockHashChain::compute(&tokens, 16, algo, extra.as_bytes());
        let seeded = BlockHashChain::compute_seeded(
            &tokens,
            16,
            algo,
            extra.as_bytes(),
            apc_chain_seed(None),
        );
        assert_eq!(plain.hashes, seeded.hashes);
    }
}

#[test]
fn same_salt_chains_match_and_different_salts_share_no_block() {
    let tokens: Vec<i32> = (0..70).collect();
    let a = salt("org-a").seed();
    let b = salt("org-b").seed();
    assert_eq!(
        chain(&tokens, Some(&a)).hashes,
        chain(&tokens, Some(&a)).hashes
    );

    let unsalted = chain(&tokens, None);
    let under_a = chain(&tokens, Some(&a));
    let under_b = chain(&tokens, Some(&b));
    for i in 0..unsalted.len() {
        // Block 0 included: the seed is the first block's parent.
        assert_ne!(under_a.hashes[i], under_b.hashes[i], "block {i}");
        assert_ne!(under_a.hashes[i], unsalted.hashes[i], "block {i}");
        assert_ne!(under_b.hashes[i], unsalted.hashes[i], "block {i}");
    }
    // A short prompt with only a partial block diverges too.
    let short = [1, 2, 3];
    assert_ne!(chain(&short, Some(&a)).hashes, chain(&short, None).hashes);
}

#[test]
fn multimodal_chain_carries_the_salt_seed() {
    let tokens: Vec<i32> = (0..48).collect();
    let mm = multimodal_digest(&[b"image-bytes".as_slice()], &[]);
    let a = salt("org-a").seed();
    let with_mm = |seed: Option<&CacheSaltSeed>| {
        BlockHashChain::compute_with_mm_seeded(
            &tokens,
            16,
            ApcHashAlgo::Sha256,
            &mm,
            apc_chain_seed(seed),
        )
    };
    let plain = BlockHashChain::compute_with_mm(&tokens, 16, ApcHashAlgo::Sha256, &mm);
    assert_eq!(with_mm(None).hashes, plain.hashes);
    assert_eq!(with_mm(Some(&a)).hashes, with_mm(Some(&a)).hashes);
    for (salted, unsalted) in with_mm(Some(&a)).hashes.iter().zip(&plain.hashes) {
        assert_ne!(salted, unsalted);
    }
}

#[test]
fn key_digest_is_unchanged_without_salt_and_split_by_salt() {
    let tokens: Vec<i32> = (0..32).collect();
    let key =
        || PromptCacheKey::new_full("m", None, "tpl", None, MultimodalDigest::empty(), &tokens);
    let a = salt("org-a").seed();
    let b = salt("org-b").seed();
    assert_eq!(key().digest(), key().with_cache_salt_seed(None).digest());
    assert_eq!(
        key().with_cache_salt_seed(Some(a)).digest(),
        key().with_cache_salt_seed(Some(a)).digest()
    );
    assert_ne!(key().digest(), key().with_cache_salt_seed(Some(a)).digest());
    assert_ne!(
        key().with_cache_salt_seed(Some(a)).digest(),
        key().with_cache_salt_seed(Some(b)).digest()
    );
    assert_eq!(key().apc_seed(), ApcBlockHash::ZERO);
    assert_eq!(
        key().with_cache_salt_seed(Some(a)).apc_seed(),
        a.apc_parent()
    );
}
