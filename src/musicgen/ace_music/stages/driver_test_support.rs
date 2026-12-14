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

//! A model that writes a script, one character per token.

use std::collections::VecDeque;

use super::SongStage;
use super::driver::sampling;
use crate::musicgen::stage_decode::{Draw, StageModel, StageSampling, TextCodec};

pub(super) const FIRST_MUSIC: i32 = 0x0020_0000;
pub(super) const END: i32 = 0x0011_0000;
pub(super) const TURN_END: i32 = END + 1;

pub(super) struct Characters;

impl TextCodec for Characters {
    fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        Ok(text.chars().map(|ch| ch as i32).collect())
    }

    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        ids.iter()
            .map(|&id| char::from_u32(id as u32).ok_or_else(|| format!("{id} is no text")))
            .collect()
    }
}

/// One pass of a stage: what the model writes, or repeats without end.
#[derive(Clone)]
pub(super) enum Pass {
    Text(&'static str),
    /// Writes a text and then the end token.
    Ended(&'static str),
    Forever(&'static str),
    Codes(&'static [i32]),
    Fails,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Started {
    pub prompt: String,
    /// What the stage held when this pass started.
    pub held: String,
    pub stage: SongStage,
    pub seed: u64,
}

pub(super) struct Scripted {
    passes: VecDeque<Pass>,
    pass: Option<Pass>,
    written: usize,
    sequence: Vec<i32>,
    pub starts: Vec<Started>,
    pub context: usize,
}

impl Scripted {
    pub(super) fn new(passes: &[Pass]) -> Self {
        Self {
            passes: passes.iter().cloned().collect(),
            pass: None,
            written: 0,
            sequence: Vec::new(),
            starts: Vec::new(),
            context: 24_576,
        }
    }
}

impl StageModel for Scripted {
    type Vocabulary = SongStage;

    fn context(&self) -> usize {
        self.context
    }

    fn start<E: From<String>>(
        &mut self,
        prompt: &[i32],
        mut before_evaluation: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        before_evaluation()?;
        self.sequence = prompt.to_vec();
        self.pass = Some(self.passes.pop_front().expect("another pass"));
        self.written = 0;
        Ok(())
    }

    fn feed(&mut self, token: i32) -> Result<(), String> {
        self.sequence.push(token);
        Ok(())
    }

    fn sample(
        &mut self,
        stage: SongStage,
        rule: &StageSampling,
        history: &[i32],
        draw: Draw,
    ) -> Result<i32, String> {
        assert_eq!(*rule, sampling(stage));
        assert!(self.sequence.len() < self.context, "past the context");
        // The history is the stage's own tokens, forced ones included, and
        // never the prompt.
        assert!(self.sequence.ends_with(history));
        assert_eq!(draw.position, history.len());
        let at = self.written;
        self.written += 1;
        if at == 0 {
            let prompt = &self.sequence[..self.sequence.len() - history.len()];
            self.starts.push(Started {
                prompt: Characters.decode(prompt)?,
                held: Characters.decode(history)?,
                stage,
                seed: draw.seed,
            });
        }
        let nth = |text: &str, at| text.chars().nth(at).map(|ch| ch as i32);
        match self.pass.as_ref().expect("started") {
            Pass::Text(text) => nth(text, at).ok_or_else(|| "the script ran out".to_string()),
            Pass::Ended(text) => Ok(nth(text, at).unwrap_or(TURN_END)),
            Pass::Forever(text) => Ok(nth(text, at % text.chars().count()).expect("text")),
            Pass::Codes(codes) => Ok(codes.get(at).map_or(END, |code| FIRST_MUSIC + code)),
            Pass::Fails => Err("the device is gone".to_string()),
        }
    }
}
