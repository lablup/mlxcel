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

use std::fs;
use std::path::Path;

use super::super::catalog_types::{MAX_CONFIG_BYTES, MAX_INDEX_BYTES, MAX_SIDECAR_BYTES};
use super::{CatalogFiles, INDEX_FILE, IndexFile, ReadError, read_at_most, read_bounded};

fn read(dir: &Path) -> CatalogFiles {
    fs::write(dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
    CatalogFiles::read(dir)
}

#[test]
fn limits_are_the_documented_values() {
    assert_eq!(MAX_CONFIG_BYTES, 16 * 1024 * 1024);
    assert_eq!(MAX_INDEX_BYTES, 100_000_000);
    assert_eq!(MAX_SIDECAR_BYTES, 256 * 1024);
}

#[test]
fn a_file_of_exactly_the_limit_is_read_and_one_more_byte_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("file.json");
    fs::write(&path, b"12345678").unwrap();
    let Ok(file) = read_bounded(&path, 8) else {
        panic!("a file of the limit must be read");
    };
    assert_eq!(file.bytes, b"12345678");
    let Err(ReadError::TooLarge(reason)) = read_bounded(&path, 7) else {
        panic!("a file above the limit must be refused");
    };
    assert_eq!(
        reason,
        "file.json is 8 bytes, above the catalog limit of 7 bytes"
    );
}

/// The file may grow between the size check and the read.
#[test]
fn a_read_that_returns_more_than_the_limit_is_refused() {
    let content: &[u8] = b"12345678";
    assert_eq!(
        read_at_most(content, 4, 8).unwrap().as_deref(),
        Some(content)
    );
    assert!(read_at_most(content, 4, 7).unwrap().is_none());
}

#[test]
fn index_states_stay_distinct() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let index = dir.join(INDEX_FILE);
    let files = read(dir);
    assert!(matches!(files.index, IndexFile::Absent));
    assert!(files.index.weight_keys().unwrap().is_none());

    fs::create_dir(&index).unwrap();
    let files = read(dir);
    assert!(matches!(files.index, IndexFile::NotRegular(_)));
    assert_eq!(
        files.index.weight_keys().unwrap_err().to_string(),
        "model.safetensors.index.json is not a regular file"
    );
    fs::remove_dir(&index).unwrap();

    fs::write(&index, r#"{"weight_map": {"a": "b"}"#).unwrap();
    let files = read(dir);
    assert!(matches!(
        &files.index,
        IndexFile::Unusable { reason, too_large: false, state: Some(_) }
            if reason.contains("is malformed JSON")
    ));
    assert!(files.too_large_reason().is_none());

    fs::write(&index, r#"{"metadata": {}}"#).unwrap();
    assert_eq!(
        read(dir).index.weight_keys().unwrap_err().to_string(),
        "safetensors index has no weight_map"
    );
}

#[cfg(unix)]
#[test]
fn a_symlinked_index_is_not_read() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let outside = tmp.path().join("outside.json");
    fs::write(&outside, r#"{"weight_map":{"a":"b"}}"#).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join(INDEX_FILE)).unwrap();
    super::take_opened_files();
    assert!(matches!(read(dir).index, IndexFile::NotRegular(_)));
    assert_eq!(super::take_opened_files(), ["config.json"]);

    fs::remove_file(&outside).unwrap();
    assert!(matches!(read(dir).index, IndexFile::Absent));
}

/// Python writes `NaN`, which this parse refuses and the loader accepts, so
/// the shared rule still answers for the sidecar.
#[test]
fn a_config_with_nan_still_declares_its_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("config.json"),
        r#"{"x": NaN, "optiq_vision": {"sidecar": "optiq/v.safetensors"}}"#,
    )
    .unwrap();
    super::take_opened_files();
    let config = CatalogFiles::read(dir).config;
    assert!(config.value.is_none());
    assert_eq!(
        config.declared_sidecar.as_deref(),
        Some(Path::new("optiq/v.safetensors"))
    );
    assert_eq!(super::take_opened_files(), ["config.json"]);
}

/// The files a symlink or FIFO swapped in after the metadata check would be.
#[cfg(unix)]
#[test]
fn opening_never_follows_a_symlink_or_blocks_on_a_fifo() {
    use std::os::unix::ffi::OsStrExt;

    let tmp = tempfile::tempdir().unwrap();
    let target = tmp.path().join("target.json");
    fs::write(&target, b"{}").unwrap();
    let link = tmp.path().join("link.json");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(super::open_without_following(&link).is_err());

    let fifo = tmp.path().join("fifo.json");
    let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // SAFETY: `name` is a valid NUL-terminated path that outlives the call.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || sender.send(super::open_without_following(&fifo)));
    let file = receiver
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("opening a FIFO must not wait for a writer")
        .unwrap();
    assert!(!file.metadata().unwrap().is_file());
}
