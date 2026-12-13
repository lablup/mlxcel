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

//! Explicit model paths are not sweep catalog entries. Exercise the CLI
//! without loading weights: the MTP block-size guard runs before model setup.

use std::path::Path;
use std::process::Command;

fn mtp_row(cwd: &Path, target: &Path, draft: &Path) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_speculative_bench"))
        .current_dir(cwd)
        .args(["--kind", "mtp", "--block-size", "1", "--target"])
        .arg(target)
        .arg("--draft")
        .arg(draft)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn absolute_target_and_relative_draft_reach_mtp() {
    let tmp = tempfile::tempdir().unwrap();
    let target = tempfile::tempdir_in(tmp.path()).unwrap();
    let draft = tempfile::tempdir_in(tmp.path()).unwrap();
    let relative = draft.path().strip_prefix(tmp.path()).unwrap();
    let row = mtp_row(tmp.path(), target.path(), relative);
    assert!(row.contains("MTP bench: block_size=1"), "{row}");
}

#[test]
fn relative_target_and_missing_absolute_draft_report_the_draft() {
    let tmp = tempfile::tempdir().unwrap();
    let target = tempfile::tempdir_in(tmp.path()).unwrap();
    let relative = target.path().strip_prefix(tmp.path()).unwrap();
    let row = mtp_row(tmp.path(), relative, &tmp.path().join("absent"));
    assert!(row.contains("drafter checkpoint missing on disk"), "{row}");
}
