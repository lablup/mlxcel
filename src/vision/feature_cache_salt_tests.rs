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

//! `cache_salt` partitioning of the vision feature cache (issue #4155): the
//! same image under two salts must miss, the same salt must hit, and an
//! unsalted key must stay byte-identical so unsalted requests share as before.

use super::*;
use crate::server::prompt_cache::{CacheSalt, CacheSaltSeed};

#[derive(Clone, Debug, PartialEq)]
struct Features(u32);

impl CloneableFeatures for Features {
    fn deep_clone(&self) -> Self {
        self.clone()
    }
}

fn seed(salt: &str) -> Option<CacheSaltSeed> {
    Some(CacheSalt::parse(salt).unwrap().unwrap().seed())
}

fn image_key() -> CacheKey {
    CacheKey::from_hash(image_hash_from_bytes_with_soft_tokens(b"one image", None))
}

#[test]
fn unsalted_key_is_unchanged() {
    assert_eq!(image_key().salted(None), image_key());
    let path = CacheKey::from_path("img.png");
    assert_eq!(path.clone().salted(None), path);
}

#[test]
fn salted_key_differs_from_unsalted_and_from_other_salts() {
    let unsalted = image_key();
    let a = image_key().salted(seed("org-a"));
    let b = image_key().salted(seed("org-b"));
    assert_ne!(a, unsalted);
    assert_ne!(b, unsalted);
    assert_ne!(a, b);
    // Deterministic: the same salt always derives the same key.
    assert_eq!(a, image_key().salted(seed("org-a")));
}

#[test]
fn salted_path_key_is_partitioned_too() {
    let path = CacheKey::from_path("img.png");
    let a = path.clone().salted(seed("org-a"));
    assert_ne!(a, path);
    assert_ne!(a, path.salted(seed("org-b")));
}

#[test]
fn salted_keys_do_not_collide_across_variants() {
    // A path key and a hash key under one seed stay distinct, and a salted
    // key never equals the unsalted key of the same bytes.
    let s = seed("org-a");
    let path = CacheKey::from_path("img.png").salted(s);
    let hash = CacheKey::from_hash([7u8; 32]).salted(s);
    assert_ne!(path, hash);
    assert_ne!(CacheKey::from_hash([7u8; 32]), hash);
}

/// The acceptance test: through the real cache, the same image under two
/// salts misses, under the same salt hits, and unsalted behavior is the
/// pre-#4155 behavior.
#[test]
fn feature_cache_hits_only_within_one_salt() {
    let mut cache = VisionFeatureCache::new(8);
    cache.put(image_key().salted(seed("org-a")), &Features(1));

    // Same salt: hit.
    assert_eq!(
        cache.get(&image_key().salted(seed("org-a"))),
        Some(Features(1))
    );
    // Another salt, and no salt: miss.
    assert_eq!(cache.get(&image_key().salted(seed("org-b"))), None);
    assert_eq!(cache.get(&image_key()), None);

    // An unsalted entry is invisible to a salted request, and still hits an
    // unsalted one.
    cache.put(image_key(), &Features(2));
    assert_eq!(cache.get(&image_key()), Some(Features(2)));
    assert_eq!(
        cache.get(&image_key().salted(seed("org-a"))),
        Some(Features(1))
    );
    assert_eq!(cache.get(&image_key().salted(seed("org-b"))), None);
}
