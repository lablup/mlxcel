// Copyright 2026 Lablup Inc.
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

//! SHA-256 of files, shared by everything that names a checkpoint by its
//! content: the external prefix cache (`src/distributed/external_prefix/
//! identity.rs`, issue #3699) and precision profiles
//! ([`crate::autotune::precision`], issue #4588).
//!
//! [`digest_files`] produces digests that the external prefix cache persists
//! as keys. Its byte layout must not change.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use sha2::{Digest, Sha256};

/// Lowercase hex.
///
/// Used by: this module, the external prefix adapter revision
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Feed everything `reader` holds to `hash`, returning the byte count.
pub(crate) fn hash_reader(hash: &mut Sha256, reader: &mut impl Read) -> io::Result<u64> {
    let mut buffer = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => return Ok(total),
            Ok(read) => read,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        hash.update(&buffer[..read]);
        total += read as u64;
    }
}

fn hash_named_file(hash: &mut Sha256, dir: &Path, name: &str) -> io::Result<()> {
    let path = dir.join(name);
    let mut file = File::open(&path)
        .map_err(|e| io::Error::new(e.kind(), format!("open {}: {e}", path.display())))?;
    let len = file.metadata()?.len();
    hash.update((name.len() as u64).to_le_bytes());
    hash.update(name.as_bytes());
    hash.update(len.to_le_bytes());
    hash_reader(hash, &mut file)?;
    Ok(())
}

/// `sha256:<hex>` over the name, length and bytes of every file of `names`
/// that exists in `dir`, in name order, or `None` when none does. `domain`
/// keeps digests of different kinds apart.
pub fn digest_files(
    dir: &Path,
    domain: &str,
    mut names: Vec<String>,
) -> io::Result<Option<String>> {
    names.retain(|name| dir.join(name).is_file());
    if names.is_empty() {
        return Ok(None);
    }
    names.sort();
    names.dedup();
    let mut hash = Sha256::new();
    hash.update(domain.as_bytes());
    hash.update([0]);
    for name in &names {
        hash_named_file(&mut hash, dir, name)?;
    }
    Ok(Some(format!("sha256:{}", hex(&hash.finalize()))))
}

/// Names in `dir`, not below it, whose extension is one of `extensions`.
pub fn files_with_extensions(dir: &Path, extensions: &[&str]) -> io::Result<Vec<String>> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| io::Error::new(e.kind(), format!("read {}: {e}", dir.display())))?;
    let mut names = Vec::new();
    for entry in entries {
        let name = entry?.file_name().to_string_lossy().into_owned();
        let extension = Path::new(&name).extension().and_then(|e| e.to_str());
        if extension.is_some_and(|e| extensions.contains(&e)) {
            names.push(name);
        }
    }
    Ok(names)
}
