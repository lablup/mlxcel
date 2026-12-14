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

use mlxcel_core::{dtype, from_slice_f32, full_f32};

use super::{Draw, Stage, StageEnd, StageModel, StageSampling, TextCodec};
use crate::models::embedding_test_support::mlx_test_guard;

const SAMPLING: StageSampling = StageSampling {
    temperature: 1.0,
    top_k: 3,
    top_p: 0.9,
    penalty: 1.0,
    window: 0,
};

/// One token per byte.
struct Bytes;

impl TextCodec for Bytes {
    fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        Ok(text.bytes().map(i32::from).collect())
    }

    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let bytes: Vec<u8> = ids.iter().map(|&id| id as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Writes `text` over and over.
struct Script {
    text: &'static [u8],
    sequence: Vec<i32>,
    sampled: usize,
    context: usize,
}

impl Script {
    fn new(text: &'static str) -> Self {
        Self {
            text: text.as_bytes(),
            sequence: Vec::new(),
            sampled: 0,
            context: 1000,
        }
    }
}

impl StageModel for Script {
    type Vocabulary = ();

    fn context(&self) -> usize {
        self.context
    }

    fn start<E: From<String>>(
        &mut self,
        prompt: &[i32],
        mut before_evaluation: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        before_evaluation()?;
        assert!(!prompt.is_empty() && prompt.len() < self.context);
        self.sequence = prompt.to_vec();
        Ok(())
    }

    fn feed(&mut self, token: i32) -> Result<(), String> {
        self.sequence.push(token);
        assert!(self.sequence.len() < self.context);
        Ok(())
    }

    fn sample(
        &mut self,
        (): (),
        _: &StageSampling,
        history: &[i32],
        draw: Draw,
    ) -> Result<i32, String> {
        assert!(self.sequence.ends_with(history), "fed what was drawn");
        assert_eq!(draw.position, history.len());
        let token = self.text[self.sampled % self.text.len()];
        self.sampled += 1;
        Ok(i32::from(token))
    }
}

fn run(model: &mut Script, start: &str, limit: usize) -> (StageEnd, String) {
    let mut ids = Bytes.encode(start).expect("ids");
    let end = Stage {
        prompt: &[1, 2, 3],
        vocabulary: (),
        sampling: SAMPLING,
        marker: Some("</x>"),
        stop_tokens: &[i32::from(b'!')],
        limit,
        seed: 0,
    }
    .decode(model, &Bytes, &mut ids, |_| Ok::<_, String>(()))
    .expect("decode");
    (end, Bytes.decode(&ids).expect("text"))
}

#[test]
fn a_stage_ends_at_its_marker_its_stop_token_or_its_limit() {
    let end = run(&mut Script::new("ab</x>cd"), "", 100);
    assert_eq!(end, (StageEnd::Marker, "ab</x>".to_string()));
    let end = run(&mut Script::new("ab!"), "", 100);
    assert_eq!(end, (StageEnd::StopToken, "ab".to_string()));
    let end = run(&mut Script::new("ab"), "", 5);
    assert_eq!(end, (StageEnd::Length, "ababa".to_string()));
}

/// The text a stage starts with counts toward its limit, can complete a marker
/// with what is sampled, and ends the stage when it holds one already.
#[test]
fn a_resumed_stage_counts_what_it_holds() {
    let end = run(&mut Script::new("x>"), "ab</", 100);
    assert_eq!(end, (StageEnd::Marker, "ab</x>".to_string()));
    let end = run(&mut Script::new("c"), "ab", 5);
    assert_eq!(end, (StageEnd::Length, "abccc".to_string()));
    for (start, limit, expected) in [
        ("a</x>b", 100, StageEnd::Marker),
        ("abcdef", 5, StageEnd::Length),
        ("abcde", 5, StageEnd::Length),
    ] {
        let mut model = Script::new("z");
        assert_eq!(run(&mut model, start, limit), (expected, start.to_string()));
        assert_eq!(model.sampled, 0);
    }
}

#[test]
fn the_context_ends_a_stage() {
    let mut model = Script::new("a");
    model.context = 7;
    let end = run(&mut model, "", 100);
    assert_eq!(end, (StageEnd::Length, "aaaa".to_string()));
    model.context = 3;
    assert_eq!(run(&mut model, "", 100), (StageEnd::Length, String::new()));
}

/// A caller is asked before the prefill and before every fed token, with the
/// tokens the stage holds, and its error ends the stage there.
#[test]
fn the_caller_is_asked_before_every_evaluation_and_can_end_the_stage() {
    let decode = |model: &mut Script, fail_at: Option<usize>| {
        let mut ids = Bytes.encode("ab").expect("ids");
        let mut asked = Vec::new();
        let result = Stage {
            prompt: &[1, 2, 3],
            vocabulary: (),
            sampling: SAMPLING,
            marker: None,
            stop_tokens: &[],
            limit: 5,
            seed: 0,
        }
        .decode(model, &Bytes, &mut ids, |held| {
            assert_eq!(Bytes.decode(held).expect("text"), "abcc"[..held.len()]);
            asked.push(held.len());
            match fail_at {
                Some(at) if at == held.len() => Err("cancelled".to_string()),
                _ => Ok(()),
            }
        });
        (result, asked, ids.len())
    };
    let (result, asked, _) = decode(&mut Script::new("c"), None);
    assert_eq!(result, Ok(StageEnd::Length));
    assert_eq!(asked, [2, 3, 4]);
    let mut model = Script::new("c");
    let (result, asked, held) = decode(&mut model, Some(3));
    assert_eq!(result, Err("cancelled".to_string()));
    assert_eq!(asked, [2, 3]);
    assert_eq!((held, model.sampled), (3, 1));
    let mut model = Script::new("c");
    let (result, asked, _) = decode(&mut model, Some(2));
    assert_eq!(result, Err("cancelled".to_string()));
    assert_eq!((asked, model.sampled), (vec![2], 0));
}

/// The same seed and position repeat a draw, and other draws in the process do
/// not change it; frequencies follow the distribution.
#[test]
fn draws_repeat_and_follow_the_distribution() {
    let _guard = mlx_test_guard();
    // 0.4, 0.3, 0.2, 0.1: top-k 3 and top-p 0.7 of 0.9 keep two tokens.
    let logits: Vec<f32> = [0.4f32, 0.3, 0.2, 0.1].iter().map(|p| p.ln()).collect();
    let logits = from_slice_f32(&logits, &[1, 4]);
    let sampling = StageSampling {
        top_p: 0.7,
        ..SAMPLING
    };
    let draws = |seed: u64| -> Vec<usize> {
        (0..400)
            .map(|position| {
                sampling
                    .draw(&logits, &[], Draw { seed, position })
                    .expect("draw")
            })
            .collect()
    };
    let first = draws(7);
    assert_eq!(first, draws(7));
    assert_ne!(first, draws(8));
    // A neighboring seed must not repeat the stream at a shifted position.
    assert_ne!(first[1..], draws(8)[..399]);
    let share = first.iter().filter(|&&index| index == 0).count() as f64 / 400.0;
    assert!(first.iter().all(|&index| index < 2));
    // 4/7 with a standard error of 0.025.
    assert!((share - 4.0 / 7.0).abs() < 0.1, "{share}");
}

#[test]
fn scores_without_a_distribution_are_an_error() {
    let _guard = mlx_test_guard();
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let logits = full_f32(&[1, 8], value, dtype::BFLOAT16);
        let draw = Draw {
            seed: 0,
            position: 0,
        };
        assert!(SAMPLING.draw(&logits, &[], draw).is_err(), "{value}");
    }
}
