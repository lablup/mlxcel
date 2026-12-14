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

//! Streaming reader of `model.safetensors.index.json`.
//!
//! An index of the accepted size can hold about ten million short entries, so
//! neither tensor names nor the entries themselves are collected: each name
//! updates a few flags and each shard name joins a bounded set.

use std::collections::BTreeSet;
use std::fmt;

use serde::Deserialize;
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

use crate::models::{INKLING2_TARGET_PREFIXES, VLM_VISION_WEIGHT_PREFIXES};

use super::catalog_types::MAX_DISK_FILES;

/// What the catalog keeps of an index's `weight_map`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct WeightMap {
    /// The object has no entry at all.
    pub(super) is_empty: bool,
    /// Distinct shard names in order, at most [`MAX_DISK_FILES`]. Values that
    /// are not strings are skipped, as the loader does.
    pub(super) shards: BTreeSet<String>,
    /// There are more shard names than `shards` holds.
    pub(super) shards_overflow: bool,
    pub(super) keys: WeightKeyFacts,
}

impl WeightMap {
    fn add_shard(&mut self, name: &str) {
        if self.shards_overflow || self.shards.contains(name) {
            return;
        }
        if self.shards.len() == MAX_DISK_FILES {
            self.shards_overflow = true;
        } else {
            self.shards.insert(name.to_string());
        }
    }
}

/// Answers to the questions model detection asks about tensor names.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct WeightKeyFacts {
    pub(super) gemma4_vision: bool,
    pub(super) inkling_mtp: bool,
    pub(super) inkling_target: bool,
    pub(super) inkling_vision: bool,
    pub(super) inkling2_target: bool,
    pub(super) kimi_k3_vision: bool,
    pub(super) vlm_vision: bool,
}

impl WeightKeyFacts {
    fn add_key(&mut self, key: &str) {
        let under = |prefixes: &[&str]| prefixes.iter().any(|prefix| key.starts_with(prefix));
        self.gemma4_vision |= under(&[
            "vision_tower.",
            "embed_vision.",
            "model.vision_tower.",
            "model.embed_vision.",
        ]);
        self.inkling_mtp |= under(&["model.mtp.layers.", "mtp.layers."]);
        self.inkling_target |= key == "model.llm.embed.weight"
            || key == "model.embed_tokens.weight"
            || under(&["model.llm.layers.", "model.layers."]);
        self.inkling_vision |= under(&["model.visual."]);
        self.inkling2_target |= under(INKLING2_TARGET_PREFIXES);
        self.kimi_k3_vision |= under(&["vision_tower."]);
        self.vlm_vision |= under(VLM_VISION_WEIGHT_PREFIXES);
    }
}

/// `None` when the document is valid JSON without a `weight_map` object.
pub(super) fn parse_index(bytes: &[u8]) -> serde_json::Result<Option<WeightMap>> {
    let mut weight_map = None;
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    Node::Document(&mut weight_map).deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(weight_map)
}

/// The three levels of the document the catalog looks at. A value of another
/// type than its level expects is consumed and leaves the target unchanged.
enum Node<'a> {
    Document(&'a mut Option<WeightMap>),
    WeightMap(&'a mut Option<WeightMap>),
    Shard(&'a mut WeightMap),
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum DocumentField {
    WeightMap,
    #[serde(other)]
    Other,
}

impl<'de> DeserializeSeed<'de> for Node<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Node<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        match self {
            Self::Document(target) => {
                while let Some(field) = map.next_key::<DocumentField>()? {
                    match field {
                        DocumentField::WeightMap => {
                            // A repeated key replaces the earlier value.
                            *target = None;
                            map.next_value_seed(Node::WeightMap(target))?;
                        }
                        DocumentField::Other => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
            }
            Self::WeightMap(target) => {
                let weights = target.insert(WeightMap {
                    is_empty: true,
                    ..WeightMap::default()
                });
                while map.next_key_seed(TensorName(&mut weights.keys))?.is_some() {
                    weights.is_empty = false;
                    map.next_value_seed(Node::Shard(weights))?;
                }
            }
            Self::Shard(_) => while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {},
        }
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(())
    }

    fn visit_str<E>(self, value: &str) -> Result<(), E> {
        if let Self::Shard(weights) = self {
            weights.add_shard(value);
        }
        Ok(())
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }
}

/// A `weight_map` key, inspected in place.
struct TensorName<'a>(&'a mut WeightKeyFacts);

impl<'de> DeserializeSeed<'de> for TensorName<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for TensorName<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a tensor name")
    }

    fn visit_str<E>(self, name: &str) -> Result<(), E> {
        self.0.add_key(name);
        Ok(())
    }
}

#[cfg(test)]
#[path = "catalog_index_tests.rs"]
mod tests;
