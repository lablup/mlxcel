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

//! How far each stage drafts, as the `--draft` options spell it.

use super::SongStage;
use crate::musicgen::stage_draft::DraftRule;

/// Most tokens a round can draft: the block the published drafter was trained
/// for.
const MOST_DRAFTS: usize = 8;

/// How many tokens a round drafts in each stage, 0 for none, and how the
/// drafter is held.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftOptions {
    pub plan: usize,
    pub score: usize,
    pub music: usize,
    /// Quantize the drafter to this many bits at load; `None` keeps it as
    /// stored.
    pub bits: Option<i32>,
    /// How the plan, the score and the music pick their proposals.
    pub(super) rules: [DraftRule; 3],
}

impl Default for DraftOptions {
    /// The fastest lengths and rules measured on an M3 Ultra; see
    /// `docs/music-generation.md`.
    fn default() -> Self {
        Self {
            plan: 4,
            score: 8,
            music: 3,
            bits: None,
            rules: [DraftRule::Greedy, DraftRule::Greedy, DraftRule::Coupled],
        }
    }
}

impl DraftOptions {
    /// Read a setting: `off`, `on`, or a length for some stages, such as
    /// `plan=7,music=0`, where the others keep their default. `None` when no
    /// stage drafts.
    ///
    /// # Errors
    ///
    /// Names the part that is none of these.
    pub fn parse(setting: &str) -> Result<Option<Self>, String> {
        let invalid = |reason: String| {
            format!(
                "invalid draft setting {setting:?}: {reason}; use on, off, or lengths of 0 to \
                 {MOST_DRAFTS} such as plan=4,score=8,music=3"
            )
        };
        let mut options = Self::default();
        match setting.trim() {
            "off" => return Ok(None),
            "on" => return Ok(Some(options)),
            _ => {}
        }
        let mut named = Vec::new();
        for part in setting.split(',') {
            let (stage, length) = part
                .split_once('=')
                .ok_or_else(|| invalid(format!("{part:?} names no stage and length")))?;
            let stage = stage.trim();
            let slot = match stage {
                "plan" => &mut options.plan,
                "score" => &mut options.score,
                "music" => &mut options.music,
                _ => return Err(invalid(format!("there is no stage {stage:?}"))),
            };
            *slot = length
                .trim()
                .parse()
                .ok()
                .filter(|length| *length <= MOST_DRAFTS)
                .ok_or_else(|| invalid(format!("{part:?} has no usable length")))?;
            if named.contains(&stage) {
                return Err(invalid(format!("{stage} is given twice")));
            }
            named.push(stage);
        }
        Ok((options.longest() > 0).then_some(options))
    }

    pub(super) fn length(&self, stage: SongStage) -> usize {
        match stage {
            SongStage::Plan => self.plan,
            SongStage::Score => self.score,
            SongStage::Music => self.music,
        }
    }

    pub(super) fn rule(&self, stage: SongStage) -> DraftRule {
        self.rules[stage as usize]
    }

    pub(super) fn longest(&self) -> usize {
        self.plan.max(self.score).max(self.music)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lengths(setting: &str) -> Option<[usize; 3]> {
        DraftOptions::parse(setting)
            .expect(setting)
            .map(|options| [options.plan, options.score, options.music])
    }

    #[test]
    fn a_setting_is_a_switch_or_lengths_by_stage() {
        let DraftOptions {
            plan, score, music, ..
        } = DraftOptions::default();
        assert_eq!(lengths("on"), Some([plan, score, music]));
        assert_eq!(lengths("off"), None);
        assert_eq!(lengths("plan=1,score=2,music=8"), Some([1, 2, 8]));
        assert_eq!(lengths(" music = 3 , plan=0"), Some([0, score, 3]));
        assert_eq!(lengths("plan=0,score=0,music=0"), None);
    }

    #[test]
    fn anything_else_is_refused_with_the_part_that_is_wrong() {
        for (setting, part) in [
            ("", r#""" names no stage"#),
            ("yes", r#""yes" names no stage"#),
            ("plan=2,", r#""" names no stage"#),
            ("abc=2", r#"no stage "abc""#),
            ("plan=9", r#""plan=9" has no usable length"#),
            ("plan=-1", "no usable length"),
            ("plan=x", "no usable length"),
            ("plan=1,plan=2", "plan is given twice"),
        ] {
            let error = DraftOptions::parse(setting).expect_err(setting);
            assert!(error.contains(part), "{setting}: {error}");
            assert!(error.contains("use on, off, or lengths"), "{error}");
        }
    }
}
