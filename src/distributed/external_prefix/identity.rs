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

//! Where the identity and layout of a serving process come from (issue
//! #3699, ADR 0011 "Identity and format").
//!
//! Every revision is derived from immutable content, never a display name:
//!
//! * weights: SHA-256 over `config.json` and every weight file of the model
//!   directory (name, length, bytes), or the operator's explicit revision;
//! * tokenizer: SHA-256 over the tokenizer files present;
//! * template: SHA-256 over the chat-template files present (the per-request
//!   rendering inputs are bound separately through the prompt key);
//! * adapter: SHA-256 over the adapter directory, or the fixed `base`, or for
//!   any other set of fused adapters a SHA-256 over their digests and scales
//!   in load order;
//! * position regime: supplied by the caller.
//!
//! A directory with no weight or tokenizer file has an unknown identity,
//! which is an error: external reuse must not run on a guess.
//!
//! The layout fingerprint binds what the v1 tuple does not: the packing and
//! the runtime KV element type. v1 payloads are 16-bit little-endian words in
//! exactly that type, IEEE binary16 or bfloat16, copied bit for bit from the
//! pool. A process whose pool holds the other type derives a different
//! fingerprint and therefore different keys, so a mismatch is a miss.

use super::codec::{Identity, Layout};
use anyhow::{Context, Result, bail, ensure};
use mlxcel_core::autotune::precision::AdapterFiles;
use mlxcel_core::content_digest;
use sha2::{Digest as _, Sha256};
use std::path::Path;

const WEIGHT_EXTENSIONS: [&str; 3] = ["safetensors", "npz", "gguf"];
const TOKENIZER_FILES: [&str; 9] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
];
const TEMPLATE_FILES: [&str; 3] = [
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer_config.json",
];

/// MLX dtype codes of the two 16-bit float types a paged FP16 pool can hold.
pub const DTYPE_FLOAT16: i32 = 9;
pub const DTYPE_BFLOAT16: i32 = 12;

/// Owned identity of one serving process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelIdentity {
    pub namespace: Vec<u8>,
    pub weights_revision: Vec<u8>,
    pub tokenizer_revision: Vec<u8>,
    pub template_revision: Vec<u8>,
    pub adapter_revision: Vec<u8>,
    pub position_regime: Vec<u8>,
}

/// The shared digest as key bytes. Its layout is persisted in the cache keys.
fn digest_files(dir: &Path, domain: &str, names: Vec<String>) -> Result<Option<Vec<u8>>> {
    Ok(content_digest::digest_files(dir, domain, names)?.map(String::into_bytes))
}

impl ModelIdentity {
    /// Derive the identity of the model in `model_dir`.
    ///
    /// `weights_revision` is the operator's explicit immutable revision; when
    /// absent the weight files are hashed (once, at startup). `adapter_dir`
    /// is the statically loaded adapter, if any.
    pub fn from_model_dir(
        model_dir: &Path,
        namespace: &str,
        weights_revision: Option<&str>,
        adapter_dir: Option<&Path>,
        position_regime: &str,
    ) -> Result<Self> {
        ensure!(!namespace.is_empty(), "external prefix namespace is empty");
        let weights = match weights_revision {
            Some(revision) => {
                ensure!(
                    !revision.is_empty(),
                    "external prefix weights revision is empty"
                );
                format!("rev:{revision}").into_bytes()
            }
            None => {
                let mut names =
                    content_digest::files_with_extensions(model_dir, &WEIGHT_EXTENSIONS)?;
                ensure!(
                    !names.is_empty(),
                    "no weight file in {}: the weights revision is unknown",
                    model_dir.display()
                );
                names.push("config.json".to_string());
                digest_files(model_dir, "weights", names)?
                    .context("the weights revision is unknown")?
            }
        };
        let tokenizer = digest_files(
            model_dir,
            "tokenizer",
            TOKENIZER_FILES.iter().map(|s| s.to_string()).collect(),
        )?
        .with_context(|| {
            format!(
                "no tokenizer file in {}: the tokenizer revision is unknown",
                model_dir.display()
            )
        })?;
        let template = digest_files(
            model_dir,
            "template",
            TEMPLATE_FILES.iter().map(|s| s.to_string()).collect(),
        )?
        .unwrap_or_else(|| b"template:none".to_vec());
        let adapter = Self::adapter_digest(adapter_dir)?;
        Ok(Self {
            namespace: namespace.as_bytes().to_vec(),
            weights_revision: weights,
            tokenizer_revision: tokenizer,
            template_revision: template,
            adapter_revision: adapter,
            position_regime: position_regime.as_bytes().to_vec(),
        })
    }

    /// The revision of the adapters fused into the weights, in load order. No
    /// adapter, and one at scale 1.0, keep the revision they always had.
    pub fn fused_adapters_revision(adapters: &[AdapterFiles]) -> Result<Vec<u8>> {
        match adapters {
            [] => return Self::adapter_digest(None),
            [one] if one.scale == 1.0 => return Self::adapter_digest(Some(&one.path)),
            _ => {}
        }
        let mut hash = Sha256::new();
        for adapter in adapters {
            let digest = Self::adapter_digest(Some(&adapter.path))?;
            hash.update((digest.len() as u64).to_le_bytes());
            hash.update(&digest);
            hash.update(adapter.scale.to_le_bytes());
        }
        Ok(format!("fused-sha256:{}", content_digest::hex(&hash.finalize())).into_bytes())
    }

    pub(crate) fn adapter_digest(adapter_dir: Option<&Path>) -> Result<Vec<u8>> {
        Ok(match adapter_dir {
            None => b"base".to_vec(),
            Some(path) => {
                // An adapter is a directory or a single weights file.
                let (dir, names) = if path.is_dir() {
                    let mut names = Vec::new();
                    for entry in std::fs::read_dir(path)? {
                        names.push(entry?.file_name().to_string_lossy().into_owned());
                    }
                    (path, names)
                } else {
                    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
                    (
                        path.parent().unwrap_or(Path::new(".")),
                        name.into_iter().collect(),
                    )
                };
                match digest_files(dir, "adapter", names)? {
                    Some(digest) => digest,
                    None => bail!(
                        "no file in adapter {}: its revision is unknown",
                        path.display()
                    ),
                }
            }
        })
    }

    pub fn as_identity(&self) -> Identity<'_> {
        Identity {
            namespace: &self.namespace,
            weights_revision: &self.weights_revision,
            tokenizer_revision: &self.tokenizer_revision,
            template_revision: &self.template_revision,
            adapter_revision: &self.adapter_revision,
            position_regime: &self.position_regime,
        }
    }
}

/// The geometry of the local paged KV pool, as probed from the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolGeometry {
    pub layers: usize,
    pub block_tokens: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// MLX dtype code of the pool tensors.
    pub dtype: i32,
}

/// Build the v1 layout for a pool, or explain why v1 cannot represent it.
pub fn runtime_layout(geometry: PoolGeometry, chunk_tokens: usize) -> Result<Layout> {
    let element = match geometry.dtype {
        DTYPE_FLOAT16 => "ieee-binary16",
        DTYPE_BFLOAT16 => "bfloat16",
        other => bail!(
            "the KV pool holds MLX dtype {other}; the v1 external prefix codec stores 16-bit \
             float KV only (float16 or bfloat16)"
        ),
    };
    ensure!(
        geometry.block_tokens > 0
            && chunk_tokens > 0
            && chunk_tokens.is_multiple_of(geometry.block_tokens),
        "external prefix chunk size {chunk_tokens} is not a multiple of the KV block size {}",
        geometry.block_tokens
    );
    let mut hash = Sha256::new();
    hash.update(b"mlxcel/prefix/layout/v1\0");
    for field in ["paged-dense-kv", "little-endian", element] {
        hash.update((field.len() as u32).to_le_bytes());
        hash.update(field.as_bytes());
    }
    Ok(Layout {
        chunk_tokens: u32::try_from(chunk_tokens)?,
        block_tokens: u32::try_from(geometry.block_tokens)?,
        layers: u32::try_from(geometry.layers)?,
        kv_heads: u32::try_from(geometry.kv_heads)?,
        head_dim: u32::try_from(geometry.head_dim)?,
        fingerprint: hash.finalize().into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, body) in [
            ("config.json", "{\"model_type\":\"llama\"}"),
            ("model.safetensors", "weights-a"),
            ("tokenizer.json", "{}"),
            ("tokenizer_config.json", "{\"chat_template\":\"x\"}"),
        ] {
            std::fs::write(dir.path().join(name), body).unwrap();
        }
        dir
    }

    fn identity(dir: &Path) -> ModelIdentity {
        ModelIdentity::from_model_dir(dir, "ns", None, None, "static").unwrap()
    }

    #[test]
    fn revisions_follow_content_not_names() {
        let (a, b) = (model_dir(), model_dir());
        // Two directories with different names and identical content agree.
        assert_eq!(identity(a.path()), identity(b.path()));
        std::fs::write(b.path().join("model.safetensors"), "weights-b").unwrap();
        assert_ne!(
            identity(a.path()).weights_revision,
            identity(b.path()).weights_revision
        );
        std::fs::write(b.path().join("tokenizer.json"), "{\"v\":2}").unwrap();
        assert_ne!(
            identity(a.path()).tokenizer_revision,
            identity(b.path()).tokenizer_revision
        );
        let explicit =
            ModelIdentity::from_model_dir(a.path(), "ns", Some("abc123"), None, "static").unwrap();
        assert_eq!(explicit.weights_revision, b"rev:abc123");
    }

    /// These digests are persisted cache keys, so sharing the hashing code
    /// with another feature must not change a byte of them (issue #4588).
    #[test]
    fn persisted_digests_do_not_change() {
        let dir = model_dir();
        std::fs::write(
            dir.path().join("model-00002-of-00002.safetensors"),
            "weights-b",
        )
        .unwrap();
        let adapter = tempfile::tempdir().unwrap();
        std::fs::write(adapter.path().join("adapter_config.json"), "{}").unwrap();
        std::fs::write(adapter.path().join("adapters.safetensors"), "lora").unwrap();
        let got =
            ModelIdentity::from_model_dir(dir.path(), "ns", None, Some(adapter.path()), "static")
                .unwrap();
        for (digest, golden) in [
            (
                got.weights_revision,
                "sha256:00beeb93524ee535b565a0f242dbb65957b84947b34eda5a7299dc6222b64690",
            ),
            (
                got.tokenizer_revision,
                "sha256:f3e101749268351c49ccfcc6cd9291877f2b2cff7dfe6c0902d48b55e8219b0d",
            ),
            (
                got.template_revision,
                "sha256:81e54d101bd6cc8d7cdd67d5d97e767cedc2c78ad0407d1b7cf15eb3ec022520",
            ),
            (
                got.adapter_revision,
                "sha256:836aa3d7898c453bacc7a99bc651987165972881e22c2c1bd88ca8edc0f87e0d",
            ),
        ] {
            assert_eq!(String::from_utf8(digest).unwrap(), golden);
        }
    }

    /// Fused adapters change every KV value, so each set of them has its own
    /// revision, and the two that had one keep it (issue #4620).
    #[test]
    fn fused_adapters_are_named_with_their_scales_and_order() {
        let adapter = |body: &str| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("adapters.safetensors"), body).unwrap();
            dir
        };
        let (a, b, c) = (adapter("a"), adapter("b"), adapter("c"));
        let revision = |set: &[(&tempfile::TempDir, f32)]| {
            let set: Vec<AdapterFiles> = set
                .iter()
                .map(|(dir, scale)| AdapterFiles {
                    path: dir.path().to_path_buf(),
                    scale: *scale,
                })
                .collect();
            ModelIdentity::fused_adapters_revision(&set).unwrap()
        };
        assert_eq!(revision(&[]), b"base");
        assert_eq!(
            revision(&[(&a, 1.0)]),
            ModelIdentity::adapter_digest(Some(a.path())).unwrap()
        );
        let all = [
            revision(&[]),
            revision(&[(&a, 1.0)]),
            revision(&[(&a, 0.5)]),
            revision(&[(&a, 0.25)]),
            revision(&[(&a, 1.0), (&b, 1.0)]),
            revision(&[(&b, 1.0), (&a, 1.0)]),
            revision(&[(&a, 1.0), (&b, 0.5)]),
            revision(&[(&a, 1.0), (&c, 1.0)]),
        ];
        let distinct: std::collections::BTreeSet<_> = all.iter().collect();
        assert_eq!(distinct.len(), all.len());
    }

    #[test]
    fn an_unknown_identity_is_an_error() {
        let dir = model_dir();
        std::fs::remove_file(dir.path().join("model.safetensors")).unwrap();
        assert!(ModelIdentity::from_model_dir(dir.path(), "ns", None, None, "static").is_err());
        let dir = model_dir();
        std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
        std::fs::remove_file(dir.path().join("tokenizer_config.json")).unwrap();
        assert!(ModelIdentity::from_model_dir(dir.path(), "ns", None, None, "static").is_err());
        assert!(
            ModelIdentity::from_model_dir(model_dir().path(), "", None, None, "static").is_err()
        );
    }

    #[test]
    fn the_fingerprint_binds_the_element_type() {
        let geometry = PoolGeometry {
            layers: 2,
            block_tokens: 32,
            kv_heads: 2,
            head_dim: 8,
            dtype: DTYPE_FLOAT16,
        };
        let f16 = runtime_layout(geometry, 64).unwrap();
        let bf16 = runtime_layout(
            PoolGeometry {
                dtype: DTYPE_BFLOAT16,
                ..geometry
            },
            64,
        )
        .unwrap();
        assert_ne!(f16.fingerprint, bf16.fingerprint);
        assert_eq!(f16.chunk_tokens, 64);
        // float32 KV and a chunk that splits a block are not representable.
        assert!(
            runtime_layout(
                PoolGeometry {
                    dtype: 10,
                    ..geometry
                },
                64
            )
            .is_err()
        );
        assert!(runtime_layout(geometry, 48).is_err());
    }
}
