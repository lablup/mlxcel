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

//! Per-request `cache_salt` (issue #4106).
//!
//! A caller-supplied salt partitions the prompt-prefix cache: two requests
//! reuse each other's prefix only when they carry the same salt, and an
//! unsalted request never reaches a salted entry. It closes the prefix-cache
//! timing side channel between tenants of one engine without turning the
//! cache off for everyone, and matches vLLM's `cache_salt` request field.
//!
//! The salt itself stays in the route layer. What travels to the scheduler
//! and the store is [`CacheSaltSeed`], a domain-separated SHA-256 digest of
//! the salt, which becomes
//!
//! * a bucket-identity dimension of
//!   [`super::key::PromptCacheKey`] (and so of the radix trie index, the
//!   snapshot and state-checkpoint lookups, and the whole-prefix digest the
//!   external prefix tier publishes under), and
//! * the parent hash of the first APC block, so salted block chains share no
//!   block with unsalted ones or with chains under another salt.
//!
//! The seed uses SHA-256 whatever `--apc-hash` selects, because the external
//! prefix tier always hashes its chain with SHA-256 and both sides must derive
//! the same seed from the same salt. Neither the salt nor the seed has a
//! printing `Debug`: salts are often low-entropy tenant names, so a logged
//! seed could be brute-forced back to one.

use std::fmt;

use sha2::{Digest, Sha256};

use super::block_hash::ApcBlockHash;

/// Longest accepted `cache_salt`, in UTF-8 bytes.
pub const MAX_CACHE_SALT_BYTES: usize = 256;

/// Domain tag of the salt-to-seed derivation. Distinct from every other hash
/// domain in the prompt cache, so a seed cannot equal a block hash or a
/// bucket digest computed from the same bytes.
const CACHE_SALT_SEED_DOMAIN: &[u8] = b"mlxcel:prompt-cache:cache-salt-seed:v1";

/// Why a `cache_salt` value was refused. The messages never quote the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CacheSaltError {
    /// The field held something other than a string or `null`.
    #[error("cache_salt must be a string")]
    NotAString,
    /// The salt is longer than [`MAX_CACHE_SALT_BYTES`].
    #[error("cache_salt must be at most {MAX_CACHE_SALT_BYTES} bytes")]
    TooLong,
}

/// A validated, non-empty `cache_salt`. `Debug` prints no part of it.
#[derive(Clone, PartialEq, Eq)]
pub struct CacheSalt(String);

impl CacheSalt {
    /// Validate one salt. An empty string is "no salt" (`Ok(None)`): clients
    /// built for vLLM may send `""` when no tenant scope applies.
    pub fn parse(value: &str) -> Result<Option<Self>, CacheSaltError> {
        if value.is_empty() {
            return Ok(None);
        }
        if value.len() > MAX_CACHE_SALT_BYTES {
            return Err(CacheSaltError::TooLong);
        }
        Ok(Some(Self(value.to_owned())))
    }

    /// Validate an untyped JSON value from an `extra_body` passthrough:
    /// a string is parsed, `null` is absent, anything else is refused.
    pub fn parse_json(value: &serde_json::Value) -> Result<Option<Self>, CacheSaltError> {
        match value {
            serde_json::Value::Null => Ok(None),
            serde_json::Value::String(s) => Self::parse(s),
            _ => Err(CacheSaltError::NotAString),
        }
    }

    /// The seed this salt contributes to cache identity.
    #[must_use]
    pub fn seed(&self) -> CacheSaltSeed {
        let mut hasher = Sha256::new();
        hasher.update(CACHE_SALT_SEED_DOMAIN);
        hasher.update((self.0.len() as u64).to_le_bytes());
        hasher.update(self.0.as_bytes());
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&hasher.finalize());
        CacheSaltSeed(bytes)
    }
}

impl fmt::Debug for CacheSalt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CacheSalt(<redacted>)")
    }
}

/// Deserialize an optional `cache_salt` request field.
///
/// `null`, an absent field and `""` all mean "no salt". A non-string or an
/// over-long string fails deserialization, which every endpoint already maps
/// to its malformed-request error; the error text does not quote the value.
pub fn deserialize_optional<'de, D>(deserializer: D) -> Result<Option<CacheSalt>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    use serde::de::Error as _;
    let value = serde_json::Value::deserialize(deserializer)?;
    CacheSalt::parse_json(&value).map_err(D::Error::custom)
}

/// A root `cache_salt` whose validation outcome is kept instead of failing
/// deserialization.
///
/// The native `/completion` and `/infill` routes use axum's `Json` extractor
/// directly, which answers a deserialization failure with a 422. Holding the
/// outcome lets the route refuse a malformed salt with the same non-echoing
/// 400 the other endpoints return. `Debug` prints no part of a valid salt
/// ([`CacheSalt`] redacts itself), and absent means `Ok(None)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferredCacheSalt(Result<Option<CacheSalt>, CacheSaltError>);

impl Default for DeferredCacheSalt {
    fn default() -> Self {
        Self(Ok(None))
    }
}

impl DeferredCacheSalt {
    /// The validated root salt, or why it was refused.
    pub fn get(&self) -> Result<Option<&CacheSalt>, CacheSaltError> {
        self.0.as_ref().map(Option::as_ref).map_err(|err| *err)
    }
}

/// Deserialize a [`DeferredCacheSalt`]: never fails on a malformed salt.
pub fn deserialize_deferred<'de, D>(deserializer: D) -> Result<DeferredCacheSalt, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(DeferredCacheSalt(CacheSalt::parse_json(&value)))
}

/// Resolve a request's salt from its typed root field and, failing that, a
/// nested `extra_body.cache_salt` (the shape some vLLM callers send).
///
/// The typed field is already validated; the nested value is untyped and is
/// validated here, so a malformed salt is refused in either place instead of
/// being dropped, which would put the caller in the shared, unsalted pool.
///
/// Precedence is the same on every endpoint: a non-empty root salt wins and
/// the nested value is then not read at all. A root `""` or `null` counts as
/// absent, so the nested value applies. This mirrors how the other
/// `extra_body` aliases (`prompt_cache_key`, `cache_prompt`) resolve.
pub fn resolve(
    typed: Option<&CacheSalt>,
    extra_body: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<Option<CacheSalt>, CacheSaltError> {
    if let Some(salt) = typed {
        return Ok(Some(salt.clone()));
    }
    match extra_body.and_then(|body| body.get("cache_salt")) {
        Some(value) => CacheSalt::parse_json(value),
        None => Ok(None),
    }
}

/// Carry a nested `extra_body.cache_salt` out of a route's unrecognized-field
/// capture (the flattened `extra` map of the Responses and Anthropic request
/// types) into the `extra_body` of the chat request a translator builds.
///
/// The raw value is forwarded unvalidated on purpose: the chat request's
/// [`resolve`] then applies the same root-wins precedence and the same
/// validation (and request preparation the same 400) on every endpoint, so a
/// nested salt is neither dropped nor read under a different rule. `None`
/// when there is no nested `extra_body` object or it holds no `cache_salt`.
pub fn nested_extra_body(
    extra: &serde_json::Map<String, serde_json::Value>,
) -> Option<RedactCacheSalt<serde_json::Map<String, serde_json::Value>>> {
    let value = extra
        .get("extra_body")?
        .as_object()?
        .get("cache_salt")?
        .clone();
    let mut carried = serde_json::Map::new();
    carried.insert("cache_salt".to_string(), value);
    Some(RedactCacheSalt(carried))
}

/// A raw JSON passthrough (`extra_body`, flattened `extra`) whose `Debug`
/// hides any `cache_salt` it carries (issue #4155).
///
/// The request types keep a nested `extra_body.cache_salt` as an untyped JSON
/// value so each endpoint can resolve and validate it under one rule
/// ([`resolve`]). Printing such a struct with `{:?}` would put the raw salt in
/// a log, and salts are often low-entropy tenant names. The wrapper changes
/// nothing else: it derefs to the inner value, and serializes and deserializes
/// as the inner value, so every read and the wire format are unchanged.
#[derive(Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct RedactCacheSalt<T>(pub T);

impl<T> std::ops::Deref for RedactCacheSalt<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for RedactCacheSalt<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T> From<T> for RedactCacheSalt<T> {
    fn from(inner: T) -> Self {
        Self(inner)
    }
}

impl<T: serde::Serialize> fmt::Debug for RedactCacheSalt<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match serde_json::to_value(&self.0) {
            Ok(mut value) => {
                redact_cache_salt(&mut value);
                fmt::Debug::fmt(&value, f)
            }
            Err(_) => f.write_str("<unprintable>"),
        }
    }
}

/// Replace the value of every `cache_salt` key, at any depth, with a marker.
fn redact_cache_salt(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, inner) in map.iter_mut() {
                if key == "cache_salt" {
                    *inner = serde_json::Value::String("<redacted>".to_owned());
                } else {
                    redact_cache_salt(inner);
                }
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(redact_cache_salt),
        _ => {}
    }
}

/// The 32-byte cache-identity seed derived from a [`CacheSalt`].
///
/// `Debug` prints no part of it (see the module docs).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheSaltSeed([u8; 32]);

impl CacheSaltSeed {
    /// Raw bytes, for hashing into a digest.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// The parent hash of the first APC block of a chain under this seed.
    pub fn apc_parent(&self) -> ApcBlockHash {
        ApcBlockHash::from_bytes(self.0)
    }
}

impl fmt::Debug for CacheSaltSeed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CacheSaltSeed(<redacted>)")
    }
}

/// The first-block parent hash for an optional seed: the seed's when present,
/// [`ApcBlockHash::ZERO`] (today's unsalted chain) otherwise.
#[must_use]
pub fn apc_chain_seed(seed: Option<&CacheSaltSeed>) -> ApcBlockHash {
    seed.map_or(ApcBlockHash::ZERO, CacheSaltSeed::apc_parent)
}

#[cfg(test)]
#[path = "cache_salt_tests.rs"]
mod tests;
