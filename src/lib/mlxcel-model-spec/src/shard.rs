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

//! Shard file names read from an untrusted `model.safetensors.index.json`.
//!
//! The `weight_map` values of an index name the shard files, and the index
//! comes from a downloaded checkpoint. Every reader that turns those names into
//! paths (the MLX weight loader, the OpenXLA loader and its checkpoint
//! cross-check, the SAM 3D Objects header check) asks [`is_plain_shard_name`]
//! first, so they agree on which names are safe. Each caller keeps its own
//! error message.

use std::path::{Component, Path};

/// Whether `name` is a single plain file name, safe to join onto the model
/// directory.
///
/// A name is plain when it parses as exactly one [`Component::Normal`] and
/// holds no NUL byte. That rejects absolute paths, `..`, `.`, nested paths such
/// as `a/b.safetensors`, Windows drive prefixes and the empty string: each of
/// them would let a malicious index point the loader at a file outside the
/// model directory, or at the directory itself. A trailing separator (`a/`)
/// still parses as one normal component and stays inside the directory.
///
/// ```
/// use mlxcel_model_spec::shard::is_plain_shard_name;
///
/// assert!(is_plain_shard_name("model-00001-of-00002.safetensors"));
/// assert!(!is_plain_shard_name("../secret.safetensors"));
/// assert!(!is_plain_shard_name("/etc/passwd"));
/// assert!(!is_plain_shard_name("sub/model.safetensors"));
/// ```
#[must_use]
pub fn is_plain_shard_name(name: &str) -> bool {
    !name.contains('\0')
        && matches!(
            Path::new(name).components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_single_normal_component_is_plain() {
        for ok in [
            "model.safetensors",
            "model-00001-of-00002.safetensors",
            "weird name.safetensors",
        ] {
            assert!(is_plain_shard_name(ok), "{ok:?}");
        }
        for bad in [
            "",
            ".",
            "./",
            "..",
            "/",
            "/etc/passwd",
            "a/b",
            "../x",
            "x/../y",
            "subdir/model.safetensors",
            "x\0y",
        ] {
            assert!(!is_plain_shard_name(bad), "{bad:?}");
        }
    }
}
