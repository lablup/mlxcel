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

use super::*;
use crate::musicgen::testing::{STUB, stub_checkpoint};

#[test]
fn a_checkpoint_resolves_to_its_family_and_loads() {
    let dir = stub_checkpoint();
    let options = MusicLoadOptions::default();
    let family = resolve_family(dir.path(), &options, &[STUB]).expect("resolve");
    assert_eq!(family.name, "stub");
    (family.load)(dir.path(), &options).expect("load");
}

#[test]
fn options_and_files_are_checked_while_resolving() {
    let dir = stub_checkpoint();
    let depth = MusicLoadOptions {
        loop_depth: Some(0),
        ..Default::default()
    };
    let error = |path: &Path, options| {
        resolve_family(path, options, &[STUB])
            .err()
            .expect("an error")
            .to_string()
    };
    assert_eq!(error(dir.path(), &depth), "the stub has no depth 0");
    std::fs::remove_file(dir.path().join("weights")).expect("remove");
    let options = MusicLoadOptions::default();
    assert_eq!(error(dir.path(), &options), "missing: weights");

    let empty = tempfile::tempdir().expect("a directory");
    assert!(error(empty.path(), &options).contains("no music generation family"));
}

#[test]
fn family_names_are_unique() {
    let names: std::collections::HashSet<_> = FAMILIES.iter().map(|f| f.name).collect();
    assert_eq!(names.len(), FAMILIES.len());
}
