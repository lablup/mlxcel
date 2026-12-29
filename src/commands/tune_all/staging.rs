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

//! A private profile for the children of one combined tuning run.
//! Only the final compare-and-replace takes the destination's writer lock.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use mlxcel_core::autotune::{
    catalog::{DeviceSignature, ModelSignature, TuningProfile},
    precision::{PrecisionEntry, decode_precision_section, store_precision_entry},
    profile_file::{ProfileFileError, check_profile_target, read_profile, update_profile},
};

pub(super) struct Stage {
    output: PathBuf,
    device: DeviceSignature,
    model: ModelSignature,
    original: Option<TuningProfile>,
    dir: tempfile::TempDir,
    trial: PathBuf,
}

impl Stage {
    pub(super) fn new(
        output: &Path,
        device: &DeviceSignature,
        model: &ModelSignature,
    ) -> Result<Self> {
        check_profile_target(output, device, model)?;
        let original = read_profile(output, device, model)?;
        let mut builder = tempfile::Builder::new();
        builder.prefix("mlxcel-tune-all-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        let dir = builder.tempdir()?;
        let trial = dir.path().join("trial.json");
        // A previous precision choice must neither enter the measurements
        // nor look like a winner when the new search writes nothing.
        update_profile(&trial, device, model, |p| {
            if let Some(old) = &original {
                *p = old.clone();
                p.precision = None;
            }
            Ok(())
        })?;
        Ok(Self {
            output: output.to_owned(),
            device: device.clone(),
            model: model.clone(),
            original,
            dir,
            trial,
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.trial
    }

    pub(super) fn had_precision(&self) -> bool {
        self.original
            .as_ref()
            .is_some_and(|p| p.precision.is_some())
    }

    fn read(&self) -> Result<TuningProfile> {
        read_profile(self.path(), &self.device, &self.model)?
            .context("missing combined tuning trial profile")
    }

    pub(super) fn has_precision(&self) -> Result<bool> {
        Ok(single_winner(&self.read()?)?.is_some())
    }

    /// The standalone tuners replace whole lists. Keep prior keys that have
    /// no new winner, and measure the resulting combination before publishing.
    pub(super) fn merge_winners(&self) -> Result<()> {
        let Some(old) = &self.original else {
            return Ok(());
        };
        self.read()?;
        update_profile(self.path(), &self.device, &self.model, |trial| {
            for (key, value) in &old.env {
                trial
                    .env
                    .entry(key.clone())
                    .or_insert_with(|| value.clone());
            }
            let replaced: std::collections::HashSet<_> = trial
                .kernel_tactics
                .iter()
                .map(|t| (t.op.clone(), t.geometry, t.rows))
                .collect();
            trial.kernel_tactics.extend(
                old.kernel_tactics
                    .iter()
                    .filter(|t| !replaced.contains(&(t.op.clone(), t.geometry, t.rows)))
                    .cloned(),
            );
            Ok(())
        })?;
        Ok(())
    }

    pub(super) fn publish(self) -> Result<()> {
        let mut trial = self.read()?;
        let winner = single_winner(&trial)?;
        if self.had_precision() {
            let entry = winner.context("refusing to restore an unmeasured precision policy")?;
            // Apply the normal identity replacement and schema/size checks
            // to the old section, retaining entries for other checkpoints.
            let merged = self.dir.path().join("merged.json");
            update_profile(&merged, &self.device, &self.model, |p| {
                *p = trial.clone();
                p.precision = self.original.as_ref().and_then(|old| old.precision.clone());
                Ok(())
            })?;
            trial = store_precision_entry(&merged, &self.device, &self.model, &entry)?;
        }
        let expected = self
            .original
            .clone()
            .unwrap_or_else(|| TuningProfile::empty_for(&self.device, &self.model));
        update_profile(&self.output, &self.device, &self.model, |current| {
            // update_profile supplies an empty profile when the file is
            // absent. Check presence too, including a concurrent deletion.
            if current != &expected
                || self.output.try_exists().ok() != Some(self.original.is_some())
            {
                return Err(ProfileFileError::Refused(
                    "the output profile changed while tuning. Rerun with the new profile".into(),
                ));
            }
            *current = trial;
            Ok(())
        })?;
        Ok(())
    }
}

fn single_winner(trial: &TuningProfile) -> Result<Option<PrecisionEntry>> {
    let Some(section) = &trial.precision else {
        return Ok(None);
    };
    let mut entries = decode_precision_section(section)?;
    ensure!(
        entries.len() == 1,
        "expected one measured precision entry from the search"
    );
    Ok(Some(entries.remove(0)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlxcel_core::autotune::kernel_tactics::{KernelOp, KernelTactic};
    use serde_json::json;

    #[test]
    fn children_share_only_the_trial_and_keep_unreplaced_keys() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("combined.json");
        let device = DeviceSignature::default();
        let model = ModelSignature::default();
        let cell = |rows, value| KernelTactic::new(KernelOp::PagedRingSplits, 64, rows, value);
        let original = update_profile(&output, &device, &model, |p| {
            p.env.insert("old".into(), "keep".into());
            p.env.insert("tuned".into(), "initial".into());
            p.kernel_tactics = vec![cell(1, 2), cell(2, 4)];
            p.extra.insert("future".into(), json!({"new": true}));
            Ok(())
        })?;
        let stage = Stage::new(&output, &device, &model)?;
        let path = stage.path().to_owned();
        update_profile(&path, &device, &model, |p| {
            p.env.clear();
            p.env.insert("tuned".into(), "winner".into());
            p.kernel_tactics = vec![cell(2, 8)];
            Ok(())
        })?;
        stage.merge_winners()?;
        let measured = stage.read()?;
        assert_eq!(measured.env["tuned"], "winner");
        assert_eq!(measured.env["old"], "keep");
        assert_eq!(measured.kernel_tactics, vec![cell(2, 8), cell(1, 2)]);
        assert_eq!(measured.extra, original.extra);
        assert_eq!(read_profile(&output, &device, &model)?, Some(original));
        stage.publish()?;
        assert!(!path.exists());
        assert_eq!(read_profile(&output, &device, &model)?, Some(measured));
        Ok(())
    }

    #[test]
    fn stale_precision_never_masquerades_as_a_new_winner() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("old.json");
        let device = DeviceSignature::default();
        let model = ModelSignature::default();
        update_profile(&output, &device, &model, |p| {
            p.precision = Some(json!({"schema": 999, "entries": []}));
            Ok(())
        })?;
        let before = std::fs::read(&output)?;
        let stage = Stage::new(&output, &device, &model)?;
        assert!(stage.had_precision());
        assert!(!stage.has_precision()?);
        assert!(stage.publish().is_err());
        assert_eq!(std::fs::read(&output)?, before);
        Ok(())
    }

    #[test]
    fn abort_and_concurrent_edits_leave_the_destination_alone() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("combined.json");
        let device = DeviceSignature::default();
        let model = ModelSignature::default();
        let start = || Stage::new(&output, &device, &model);
        let aborted = start()?;
        let temp = aborted.path().to_owned();
        drop(aborted);
        assert!(!temp.exists());
        assert!(!output.exists());

        let created = start()?;
        update_profile(&output, &device, &model, |_| Ok(()))?;
        assert!(created.publish().is_err());
        let changed = start()?;
        let other = update_profile(&output, &device, &model, |p| {
            p.name = "another writer".into();
            Ok(())
        })?;
        assert!(changed.publish().is_err());
        assert_eq!(read_profile(&output, &device, &model)?, Some(other));
        let deleted = start()?;
        std::fs::remove_file(&output)?;
        assert!(deleted.publish().is_err());
        assert!(!output.exists());
        Ok(())
    }
}
