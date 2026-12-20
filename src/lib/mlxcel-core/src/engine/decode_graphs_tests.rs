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

//! Tests for the engine's decode-graph policy (issue #3668).

use cxx::UniquePtr;

use super::*;
use crate::cuda_graph_budget::CudaGraphCommitStats;
use crate::ffi;
use crate::step_graph::StructureScope;
use crate::step_inputs::StepInputBuffers;

#[test]
fn only_an_argmax_draw_is_greedy() {
    let params = |temperature: f32, top_k: i32| FusedSampleParams {
        temperature,
        top_k,
        top_p: 1.0,
        min_p: 0.0,
        top_n_sigma: 0.0,
        p_less: false,
        typical_p: 1.0,
    };
    assert!(greedy_draw(&params(0.0, 0)));
    assert!(greedy_draw(&params(0.8, 1)));
    assert!(!greedy_draw(&params(0.8, 0)));
    assert!(!greedy_draw(&params(1.0, 40)));
}

#[test]
fn the_bucket_cap_and_the_mode_decide_what_is_accepted() {
    let off = DecodeGraphs::new(DecodeGraphMode::Off, None);
    assert!(!off.accepts(1) && !off.replaying());
    let eager = DecodeGraphs::new(DecodeGraphMode::Structure, None);
    assert!(eager.accepts(64) && !eager.replaying());
    let capped = DecodeGraphs::new(DecodeGraphMode::Replay, Some(8));
    assert!(capped.accepts(8) && !capped.accepts(16) && capped.replaying());
}

fn ready() -> Option<StepInputBuffers> {
    if !ffi::step_graph_available() {
        eprintln!("SKIPPED: decode-graph capture needs the CUDA backend");
        return None;
    }
    Some(StepInputBuffers::new(64 * 1024).expect("allocate step-input buffers"))
}

const ROWS: usize = 4;
const VOCAB: usize = 32;

/// A stand-in decode step: staged `[ROWS, VOCAB]` logits scaled by a host
/// constant, argmax per row. `peaks[r]` is the token row `r` must sample.
fn tokens_for(peaks: &[usize; ROWS], scale: f32) -> UniquePtr<MlxArray> {
    let mut logits = vec![0.0f32; ROWS * VOCAB];
    for (row, &peak) in peaks.iter().enumerate() {
        logits[row * VOCAB + peak] = 1.0;
    }
    let x = crate::step_inputs::stage_f32(&logits, &[ROWS as i32, VOCAB as i32]);
    let scaled = ffi::multiply(&x, &ffi::from_slice_f32(&[scale], &[1]));
    ffi::argmax_last_axis(&scaled)
}

fn launches() -> u64 {
    CudaGraphCommitStats::snapshot()
        .expect("CUDA graph counters")
        .graphs_launched
}

fn step(
    graphs: &mut DecodeGraphs,
    buffers: &StepInputBuffers,
    peaks: [usize; ROWS],
    scale: f32,
    notes: u64,
) -> Result<Vec<i32>, String> {
    let _inputs = buffers.begin_step().expect("begin step");
    let _scope = StructureScope::enter();
    let tokens = tokens_for(&peaks, scale);
    graphs.run(&tokens, ROWS, notes)
}

fn expect(peaks: [usize; ROWS]) -> Vec<i32> {
    peaks.iter().map(|&p| p as i32).collect()
}

fn submit_step(
    graphs: &mut DecodeGraphs,
    buffers: &StepInputBuffers,
    peaks: [usize; ROWS],
) -> Result<StepTokens, String> {
    let _inputs = buffers.begin_step().expect("begin step");
    let _scope = StructureScope::enter();
    let tokens = tokens_for(&peaks, 1.0);
    graphs.submit(&tokens, ROWS, 0)
}

#[test]
fn pipelined_adoption_failure_drains_the_launch_and_disables_graphs() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Replay, None);
    let peaks = [2, 4, 8, 16];
    for _ in 0..2 {
        assert!(matches!(
            submit_step(&mut graphs, &buffers, peaks).expect("warmup"),
            StepTokens::Host(_)
        ));
    }
    assert_eq!(graphs.stats().captures, 1);
    graphs.fail_adopt = true;
    let before = launches();
    let Err(err) = submit_step(&mut graphs, &buffers, peaks) else {
        panic!("adoption should fail after launch");
    };
    assert_eq!(err, "injected graph adopt failure");
    assert!(launches() > before);
    assert!(!graphs.replaying());
    assert!(graphs.entries.is_empty());

    let x = ffi::from_slice_i32(&[3, 4], &[2]);
    let y = ffi::add(&x, &x);
    assert_eq!(evaluate(&y).expect("unrelated evaluation"), [6, 8]);
}

#[test]
fn pipelined_reads_reuse_the_engine_token_buffer() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Replay, None);
    let peaks = [2, 4, 8, 16];
    submit_step(&mut graphs, &buffers, peaks).expect("evaluate");
    submit_step(&mut graphs, &buffers, peaks).expect("capture");
    let read = |graphs: &mut DecodeGraphs, peaks| {
        let StepTokens::Pending(pending) = submit_step(graphs, &buffers, peaks).expect("replay")
        else {
            panic!("a replay leaves the read pending");
        };
        assert_eq!(graphs.wait(&pending, ROWS).expect("read"), expect(peaks));
        graphs.take_read_tokens()
    };
    let warm = read(&mut graphs, peaks);
    let capacity = warm.capacity();
    let address = warm.as_ptr();
    graphs.recycle_read_tokens(warm);
    for i in 0..10 {
        let tokens = read(&mut graphs, [i, 4, 8, 16]);
        assert_eq!(tokens.capacity(), capacity);
        assert_eq!(tokens.as_ptr(), address);
        graphs.recycle_read_tokens(tokens);
    }
}

#[test]
fn a_step_is_evaluated_then_captured_then_replayed() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Replay, None);
    let a = [1, 5, 9, 30];
    let b = [0, 31, 7, 2];
    let c = [4, 4, 4, 4];

    assert_eq!(step(&mut graphs, &buffers, a, 2.0, 0), Ok(expect(a)));
    assert_eq!(
        graphs.stats(),
        DecodeGraphStats {
            misses: 1,
            ..Default::default()
        },
        "the first sighting of a structure is evaluated"
    );
    assert_eq!(step(&mut graphs, &buffers, b, 2.0, 0), Ok(expect(b)));
    let stats = graphs.stats();
    assert_eq!(
        (stats.captures, stats.graphs),
        (1, 1),
        "the second is captured"
    );
    assert_eq!(graphs.buckets(), [ROWS]);

    let before = launches();
    assert_eq!(step(&mut graphs, &buffers, c, 2.0, 0), Ok(expect(c)));
    assert_eq!(
        launches(),
        before + 1,
        "a replayed step is one graph launch"
    );
    assert_eq!(graphs.stats().replays, 1);
    assert_eq!(buffers.stats().unevaluated, 0);
}

#[test]
fn a_step_with_another_key_does_not_reuse_the_graph() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Replay, None);
    let a = [3, 2, 1, 0];
    for _ in 0..3 {
        assert_eq!(step(&mut graphs, &buffers, a, 2.0, 0), Ok(expect(a)));
    }
    assert_eq!(graphs.stats().replays, 1);
    // A host constant with another value: its contents are part of the
    // signature, so the captured graph (which holds 2.0) is not launched.
    // With a negative scale each row's peak is its minimum, so the argmax is
    // the first other column.
    assert_eq!(
        step(&mut graphs, &buffers, a, -2.0, 0),
        Ok(vec![0, 0, 0, 1])
    );
    // A value a kernel would take by value, folded in through the notes.
    assert_eq!(step(&mut graphs, &buffers, a, 2.0, 7), Ok(expect(a)));
    let stats = graphs.stats();
    assert_eq!((stats.replays, stats.misses), (1, 3), "{stats:?}");
}

#[test]
fn verify_mode_accepts_a_faithful_replay() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Verify, None);
    for peaks in [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [0, 0, 31, 31]] {
        assert_eq!(
            step(&mut graphs, &buffers, peaks, 1.5, 0),
            Ok(expect(peaks))
        );
    }
    let stats = graphs.stats();
    assert_eq!(
        (stats.replays, stats.verify_mismatches),
        (2, 0),
        "{stats:?}"
    );
}

#[test]
fn eager_structure_mode_never_captures() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Structure, None);
    for peaks in [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]] {
        assert_eq!(
            step(&mut graphs, &buffers, peaks, 1.5, 0),
            Ok(expect(peaks))
        );
    }
    assert_eq!(graphs.stats(), DecodeGraphStats::default());
}

#[test]
fn clearing_drops_the_graphs_and_the_next_steps_capture_again() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Replay, None);
    let a = [8, 9, 10, 11];
    for _ in 0..3 {
        assert_eq!(step(&mut graphs, &buffers, a, 2.0, 0), Ok(expect(a)));
    }
    assert!(graphs.stats().held_bytes > 0);
    graphs.clear();
    assert_eq!(graphs.stats().graphs, 0);
    for _ in 0..3 {
        assert_eq!(step(&mut graphs, &buffers, a, 2.0, 0), Ok(expect(a)));
    }
    let stats = graphs.stats();
    assert_eq!((stats.captures, stats.replays), (2, 2), "{stats:?}");
}

/// A host-built constant above the content-hash size is keyed by its device
/// address, not left out of the key. A captured graph reads that address at
/// launch, so a later step whose fresh constant lands on the recycled address
/// replays with the new contents, and one that lands elsewhere is evaluated.
/// Either way the step samples from the values it was built with.
#[test]
fn a_large_host_constant_is_read_live_or_misses() {
    const WIDE: usize = 4096;
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::ReplayAlways, None);
    for round in 0..16usize {
        let peaks: [usize; ROWS] = std::array::from_fn(|row| (round * 131 + row * 977) % WIDE);
        let mut logits = vec![0.0f32; ROWS * WIDE];
        for (row, &peak) in peaks.iter().enumerate() {
            logits[row * WIDE + peak] = 1.0;
        }
        let _inputs = buffers.begin_step().expect("begin step");
        let _scope = StructureScope::enter();
        // 64 KiB of host data per step, well above the 4096-byte limit.
        let x = ffi::from_slice_f32(&logits, &[ROWS as i32, WIDE as i32]);
        let scaled = ffi::multiply(&x, &ffi::from_slice_f32(&[2.0], &[1]));
        let tokens = ffi::argmax_last_axis(&scaled);
        assert_eq!(
            graphs.run(&tokens, ROWS, 0),
            Ok(expect(peaks)),
            "round {round} sampled from stale values ({:?})",
            graphs.stats()
        );
    }
    let stats = graphs.stats();
    eprintln!("large host constant: {stats:?}");
    assert_eq!(stats.replays + stats.captures + stats.misses, 16);
}

/// Beyond the graph cap the least recently launched graph is dropped. Its
/// key then counts as unseen: the next two sightings evaluate and recapture
/// it, and every step in between still samples correctly.
#[test]
fn the_graph_cap_evicts_the_least_recently_used_graph() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::ReplayAlways, None);
    let peaks = [2, 3, 5, 7];
    let keys = MAX_GRAPHS as u64 + 3;
    for notes in 0..keys {
        for _ in 0..2 {
            assert_eq!(
                step(&mut graphs, &buffers, peaks, 2.0, notes),
                Ok(expect(peaks))
            );
        }
    }
    let stats = graphs.stats();
    assert_eq!(stats.captures, keys);
    assert_eq!(stats.graphs, MAX_GRAPHS);
    assert_eq!(stats.evictions, 3);

    // The newest key replays; the oldest was evicted and is captured again.
    assert_eq!(
        step(&mut graphs, &buffers, peaks, 2.0, keys - 1),
        Ok(expect(peaks))
    );
    assert_eq!(graphs.stats().replays, 1);
    for _ in 0..2 {
        assert_eq!(
            step(&mut graphs, &buffers, peaks, 2.0, 0),
            Ok(expect(peaks))
        );
    }
    let stats = graphs.stats();
    assert_eq!(
        (stats.captures, stats.graphs),
        (keys + 1, MAX_GRAPHS),
        "{stats:?}"
    );
    assert_eq!(stats.evictions, 4);
}

/// A step whose sampled tokens are a strided view cannot be captured: the
/// output has no contiguous buffer to read back. A refused capture still runs
/// what it evaluated, so every step returns the tokens it sampled, never the
/// contents of a buffer no kernel wrote.
#[test]
fn a_refused_capture_never_returns_unwritten_tokens() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Replay, None);
    for round in 0..6usize {
        let peaks: [usize; ROWS] = std::array::from_fn(|row| (round * 5 + row * 7 + 1) % VOCAB);
        let _inputs = buffers.begin_step().expect("begin step");
        let _scope = StructureScope::enter();
        // Twice the rows, every other one taken: a strided `[ROWS]` view.
        let mut logits = vec![0.0f32; 2 * ROWS * VOCAB];
        for (row, &peak) in peaks.iter().enumerate() {
            logits[2 * row * VOCAB + peak] = 1.0;
        }
        let x = crate::step_inputs::stage_f32(&logits, &[2 * ROWS as i32, VOCAB as i32]);
        let scaled = ffi::multiply(&x, &ffi::from_slice_f32(&[2.0], &[1]));
        let all = ffi::argmax_last_axis(&scaled);
        let tokens = ffi::as_strided(&all, &[ROWS as i32], &[2], 0);
        assert_eq!(
            graphs.run(&tokens, ROWS, 0),
            Ok(expect(peaks)),
            "round {round} ({:?})",
            graphs.stats()
        );
    }
    let stats = graphs.stats();
    assert!(stats.capture_failures >= 1, "{stats:?}");
    assert_eq!((stats.replays, stats.captures), (0, 0), "{stats:?}");
    assert!(
        graphs
            .last_capture_error()
            .is_some_and(|err| err.contains("contiguous")),
        "{:?}",
        graphs.last_capture_error()
    );
}

/// Evictions inside one window add up to a burst; a window that ran out
/// starts the count over, so a slow trickle of evictions never suspends.
#[test]
fn a_burst_of_evictions_within_the_window_is_churn() {
    let start = Instant::now();
    let mut window = None;
    for i in 1..CHURN_EVICTIONS {
        assert!(!churn_burst(&mut window, start), "eviction {i}");
    }
    assert!(churn_burst(&mut window, start));
    assert_eq!(window, None, "the window starts over after a burst");

    let mut window = None;
    for i in 0..3 * CHURN_EVICTIONS {
        let now = start + SUSPENSION * u32::try_from(i).expect("small");
        assert!(!churn_burst(&mut window, now), "eviction {i}");
    }
}

/// A graph whose buffers alone exceed the byte cap is not kept: its step
/// still returns the sampled tokens, and its bucket is evaluated from then on.
#[test]
fn a_graph_over_the_byte_cap_is_dropped_and_its_bucket_capped() {
    let Some(buffers) = ready() else {
        return;
    };
    let mut graphs = DecodeGraphs::new(DecodeGraphMode::Replay, None).with_max_graph_bytes(1);
    let peaks = [3, 1, 4, 1];
    for _ in 0..2 {
        assert_eq!(
            step(&mut graphs, &buffers, peaks, 2.0, 0),
            Ok(expect(peaks))
        );
    }
    let stats = graphs.stats();
    assert_eq!((stats.captures, stats.graphs, stats.held_bytes), (1, 0, 0));
    assert!(!graphs.accepts(ROWS) && graphs.accepts(ROWS - 1));
    assert!(graphs.replaying(), "only the bucket is capped");
}

/// A stochastic draw over flat staged logits, its key staged by
/// [`SampleKeyScope`] exactly as `Engine::graph_step` stages it.
fn sampled_step(
    graphs: &mut DecodeGraphs,
    buffers: &StepInputBuffers,
    params: &FusedSampleParams,
) -> Result<Vec<i32>, String> {
    let _inputs = buffers.begin_step().expect("begin step");
    let _scope = StructureScope::enter();
    let logits =
        crate::step_inputs::stage_f32(&[0.0f32; ROWS * VOCAB], &[ROWS as i32, VOCAB as i32]);
    note_params(params);
    let unbiased = TokenBiasMap::default();
    let tokens = {
        let _key = SampleKeyScope::enter(params, &[]);
        batched_fused_sample_tokens(&logits, params, &[&unbiased; ROWS], &[])
    };
    graphs.run(&tokens, ROWS, 0)
}

/// A sampled step reads its key from the step-input buffer, so it is
/// captured and replayed like a greedy one, every replay draws with a fresh
/// key, and a seeded run replays exactly the tokens the eager steps draw
/// with the same seed. Covers the three samplers: the Gumbel-max kernel
/// (temperature alone), the rejection kernel (top-p) and the stock chain's
/// `categorical` (top-k alone).
#[test]
fn a_sampled_step_replays_with_a_fresh_key_each_step() {
    let Some(buffers) = ready() else {
        return;
    };
    let params = |temperature: f32, top_k: i32, top_p: f32| FusedSampleParams {
        temperature,
        top_k,
        top_p,
        min_p: 0.0,
        top_n_sigma: 0.0,
        p_less: false,
        typical_p: 1.0,
    };
    for sampler in [
        params(1.0, 0, 1.0),
        params(1.0, 0, 0.9),
        params(1.0, 16, 1.0),
    ] {
        let run = |mode: DecodeGraphMode| {
            ffi::random_seed(3650);
            let mut graphs = DecodeGraphs::new(mode, None);
            let tokens: Vec<Vec<i32>> = (0..8)
                .map(|_| sampled_step(&mut graphs, &buffers, &sampler).expect("sampled step"))
                .collect();
            (tokens, graphs.stats())
        };
        let (replayed, stats) = run(DecodeGraphMode::Replay);
        assert_eq!(
            (stats.captures, stats.replays),
            (1, 6),
            "{sampler:?}: {stats:?}"
        );
        let (eager, _) = run(DecodeGraphMode::Structure);
        assert_eq!(
            replayed, eager,
            "{sampler:?}: replay against eager at one seed"
        );
        let distinct: std::collections::HashSet<_> = replayed.iter().collect();
        assert!(
            distinct.len() >= 6,
            "{sampler:?}: the key did not change: {replayed:?}"
        );
    }
    assert_eq!(buffers.stats().unevaluated, 0);
}

/// [`sampled_step`] with per-row keyed draws (#4135): the keys and the
/// keyed-row mask are staged like the token ids.
fn keyed_step(
    graphs: &mut DecodeGraphs,
    buffers: &StepInputBuffers,
    params: &FusedSampleParams,
    keyed: &[Option<KeyedDraw>],
) -> Result<Vec<i32>, String> {
    let _inputs = buffers.begin_step().expect("begin step");
    let _scope = StructureScope::enter();
    let logits =
        crate::step_inputs::stage_f32(&[0.0f32; ROWS * VOCAB], &[ROWS as i32, VOCAB as i32]);
    note_params(params);
    let unbiased = TokenBiasMap::default();
    let tokens = {
        let _key = SampleKeyScope::enter(params, keyed);
        batched_fused_sample_tokens(&logits, params, &[&unbiased; ROWS], keyed)
    };
    graphs.run(&tokens, ROWS, 0)
}

/// A replayed keyed step draws with the keys staged for that step, not the
/// captured step's (#4135): each keyed row's token equals its standalone
/// keyed draw at that step's position, and the replay matches the eager
/// steps, with every row keyed and with keyed and unkeyed rows mixed.
#[test]
fn a_keyed_step_replays_with_each_steps_own_keys() {
    let Some(buffers) = ready() else {
        return;
    };
    let params = FusedSampleParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        top_n_sigma: 0.0,
        p_less: false,
        typical_p: 1.0,
    };
    let draws = |step: usize, mixed: bool| -> Vec<Option<KeyedDraw>> {
        (0..ROWS)
            .map(|r| {
                (!mixed || r % 2 == 0).then_some(KeyedDraw {
                    seed: 40 + r as u64,
                    position: 100 + step as u64,
                })
            })
            .collect()
    };
    for mixed in [false, true] {
        let run = |mode: DecodeGraphMode| {
            ffi::random_seed(3650);
            let mut graphs = DecodeGraphs::new(mode, None);
            let tokens: Vec<Vec<i32>> = (0..8)
                .map(|s| {
                    keyed_step(&mut graphs, &buffers, &params, &draws(s, mixed))
                        .expect("keyed step")
                })
                .collect();
            (tokens, graphs.stats())
        };
        let (replayed, stats) = run(DecodeGraphMode::Replay);
        assert_eq!(
            (stats.captures, stats.replays),
            (1, 6),
            "mixed={mixed}: {stats:?}"
        );
        let (eager, _) = run(DecodeGraphMode::Structure);
        assert_eq!(replayed, eager, "mixed={mixed}: replay against eager");
        let flat = ffi::zeros(&[1, VOCAB as i32], crate::dtype::FLOAT32);
        for (s, tokens) in replayed.iter().enumerate() {
            for (r, draw) in draws(s, mixed).iter().enumerate() {
                let Some(draw) = draw else { continue };
                let alone = crate::sampling_keyed::keyed_gumbel_tokens(
                    &flat,
                    params.temperature,
                    &crate::sampling_keyed::single_key(*draw),
                );
                ffi::eval(&alone);
                let alone = crate::engine::tokens_to_host(&alone).expect("keyed draw on host");
                assert_eq!(
                    tokens[r], alone[0],
                    "mixed={mixed} step {s} row {r}: the replay used another step's key"
                );
            }
        }
        let row0: std::collections::HashSet<_> = replayed.iter().map(|t| t[0]).collect();
        assert!(
            row0.len() >= 5,
            "mixed={mixed}: the keyed row repeats across positions: {replayed:?}"
        );
    }
    // An all-keyed step stages no key but still advances the host key
    // stream, so the unkeyed rows of later steps draw what they would on main.
    let next_word_after = |keyed: bool| {
        ffi::random_seed(3650);
        let mut graphs = DecodeGraphs::new(DecodeGraphMode::Structure, None);
        for s in 0..8 {
            if keyed {
                keyed_step(&mut graphs, &buffers, &params, &draws(s, false)).expect("keyed step");
            } else {
                sampled_step(&mut graphs, &buffers, &params).expect("sampled step");
            }
        }
        ffi::next_sample_key()
    };
    assert_eq!(next_word_after(true), next_word_after(false));
    assert_eq!(buffers.stats().unevaluated, 0);
}
