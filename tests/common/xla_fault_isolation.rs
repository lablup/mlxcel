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

use std::path::Path;

use mlxcel_xla::{EngineEvent, SampleParams, XlaBatchEngine, XlaReferenceEngine};

fn submit(engine: &mut XlaBatchEngine, prompt: &[i32], budget: usize) -> u64 {
    engine
        .submit(prompt, budget, SampleParams::greedy())
        .unwrap()
}

fn assert_stream(events: &[EngineEvent], id: u64, expected: &[i32]) {
    let mut tokens = Vec::new();
    let mut finished = false;
    for event in events {
        match event {
            EngineEvent::Token { req_id, token } if *req_id == id => {
                assert!(!finished, "token after terminal event");
                tokens.push(*token);
            }
            EngineEvent::Finished { req_id, .. } if *req_id == id => {
                assert!(!finished, "duplicate terminal event");
                finished = true;
            }
            EngineEvent::Failed { req_id, error } if *req_id == id => {
                panic!("unexpected failure for {id}: {error}");
            }
            _ => {}
        }
    }
    assert!(finished);
    assert_eq!(tokens, expected);
}

fn assert_failed(events: &[EngineEvent], id: u64, had_prefill_token: bool) {
    let own: Vec<_> = events
        .iter()
        .filter(|e| match e {
            EngineEvent::Token { req_id, .. }
            | EngineEvent::Finished { req_id, .. }
            | EngineEvent::Failed { req_id, .. } => *req_id == id,
        })
        .collect();
    assert_eq!(own.len(), usize::from(had_prefill_token) + 1, "{own:?}");
    if had_prefill_token {
        assert!(matches!(own[0], EngineEvent::Token { .. }));
    }
    assert!(
        matches!(own.last(), Some(EngineEvent::Failed { error, .. }) if error.ends_with("(status 1)")),
        "{own:?}"
    );
}

pub fn check_fault_isolation(model: &Path, device: &str, capacity: usize) {
    let mut engine =
        XlaBatchEngine::load_with_context_capacity(model, 4, device, capacity).unwrap();
    // Keep both rows active regardless of the fixture's greedy EOS predictions.
    engine.set_eos_token_ids(Vec::new());
    let mut reference =
        XlaReferenceEngine::load_with_context_capacity(model, device, capacity).unwrap();
    let prompts: [&[i32]; 3] = [&[1, 2], &[7, 3, 4], &[5, 9]];
    let a = submit(&mut engine, prompts[0], 4);
    let b = submit(&mut engine, prompts[1], 4);
    let mut events = engine.pump().unwrap();
    let bad = submit(&mut engine, &[6, 8], 2);
    engine.test_engine_mut().test_set_slot_store_failure(true);
    events.extend(engine.pump().unwrap());
    engine.test_engine_mut().test_set_slot_store_failure(false);
    let replacement = submit(&mut engine, prompts[2], 2);
    events.extend(engine.pump().unwrap());
    assert!(engine.is_idle());
    assert_failed(&events, bad, false);
    for ((id, budget), prompt) in [(a, 4), (b, 4), (replacement, 2)].into_iter().zip(prompts) {
        assert_stream(
            &events,
            id,
            &reference.generate(prompt, budget, &[]).unwrap(),
        );
    }

    let a = submit(&mut engine, prompts[0], 3);
    let b = submit(&mut engine, prompts[1], 3);
    engine.test_engine_mut().test_set_decode_failure(1);
    let events = engine.pump().expect("recoverable decode error");
    assert_failed(&events, a, true);
    assert_failed(&events, b, true);
    assert!(engine.is_idle());
    engine.test_engine_mut().test_set_decode_failure(0);
    let replacement = submit(&mut engine, prompts[2], 2);
    let events = engine.pump().unwrap();
    assert_stream(
        &events,
        replacement,
        &reference.generate(prompts[2], 2, &[]).unwrap(),
    );

    submit(&mut engine, prompts[0], 2);
    engine.test_engine_mut().test_set_decode_failure(13);
    assert!(engine.pump().unwrap_err().ends_with("(status 13)"));
}
