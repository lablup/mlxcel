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

//! Tests for the decode-graph gate and the capture primitive (issue #3668).

use cxx::UniquePtr;

use super::*;
use crate::cuda_graph_budget::CudaGraphCommitStats;
use crate::step_inputs::{self, StepInputBuffers};

#[test]
fn decode_graphs_are_cuda_only() {
    for backend in [
        GpuBackendKind::Metal,
        GpuBackendKind::Rocm,
        GpuBackendKind::None,
    ] {
        for env in [
            None,
            Some("1"),
            Some("on"),
            Some("always"),
            Some("verify"),
            Some("eager"),
        ] {
            assert_eq!(
                mode_from(env, backend, true, true),
                DecodeGraphMode::Off,
                "{backend:?} must never capture a decode graph (env {env:?})"
            );
        }
    }
    assert_eq!(
        mode_from(None, GpuBackendKind::Cuda, true, true),
        DecodeGraphMode::Replay
    );
}

/// Pipelined replay (issue #3669) follows the decode-graph mode, so it is
/// unreachable on Metal, ROCm and CPU whatever the environment says, and
/// `verify` never pipelines.
#[test]
fn pipelined_replay_is_cuda_only_and_has_a_kill_switch() {
    for backend in [
        GpuBackendKind::Metal,
        GpuBackendKind::Rocm,
        GpuBackendKind::None,
    ] {
        for graphs in [None, Some("1"), Some("always"), Some("verify")] {
            let mode = mode_from(graphs, backend, true, true);
            for env in [None, Some("1"), Some("on")] {
                assert!(
                    !pipeline_from(env, mode),
                    "{backend:?} must never pipeline decode graphs"
                );
            }
        }
    }
    let cuda = |graphs| mode_from(graphs, GpuBackendKind::Cuda, true, true);
    assert!(pipeline_from(None, cuda(None)));
    assert!(pipeline_from(Some("1"), cuda(Some("always"))));
    for off in ["0", "false", "OFF", " no "] {
        assert!(!pipeline_from(Some(off), cuda(None)), "{off:?}");
    }
    assert!(!pipeline_from(None, cuda(Some("verify"))));
    assert!(!pipeline_from(None, cuda(Some("eager"))));
    assert!(!pipeline_from(None, cuda(Some("0"))));
}

#[test]
fn decode_graphs_need_step_inputs_and_a_capturing_build() {
    assert_eq!(
        mode_from(None, GpuBackendKind::Cuda, false, true),
        DecodeGraphMode::Off
    );
    assert_eq!(
        mode_from(Some("1"), GpuBackendKind::Cuda, true, false),
        DecodeGraphMode::Off
    );
}

#[test]
fn the_kill_switch_and_the_diagnostic_modes_parse() {
    let cuda = |env| mode_from(env, GpuBackendKind::Cuda, true, true);
    for off in ["0", "false", "OFF", " no "] {
        assert_eq!(cuda(Some(off)), DecodeGraphMode::Off, "{off:?}");
    }
    assert_eq!(cuda(Some("eager")), DecodeGraphMode::Structure);
    assert_eq!(cuda(Some("verify")), DecodeGraphMode::Verify);
    assert_eq!(cuda(Some("always")), DecodeGraphMode::ReplayAlways);
    assert!(DecodeGraphMode::Replay.yields_to_lookahead());
    assert!(!DecodeGraphMode::ReplayAlways.yields_to_lookahead());
    assert!(!DecodeGraphMode::Verify.yields_to_lookahead());
    for on in ["1", "true", "", "anything"] {
        assert_eq!(cuda(Some(on)), DecodeGraphMode::Replay, "{on:?}");
    }
    assert!(!DecodeGraphMode::Off.stable_structure());
    assert!(DecodeGraphMode::Structure.stable_structure());
    assert!(!DecodeGraphMode::Structure.replays());
    assert!(DecodeGraphMode::Replay.replays() && DecodeGraphMode::Verify.replays());
    assert!(DecodeGraphMode::ReplayAlways.replays());
}

#[test]
fn the_bucket_cap_parses_positive_integers_only() {
    assert_eq!(max_bucket_from(None), None);
    assert_eq!(max_bucket_from(Some("")), None);
    assert_eq!(max_bucket_from(Some("0")), None);
    assert_eq!(max_bucket_from(Some("-4")), None);
    assert_eq!(max_bucket_from(Some("many")), None);
    assert_eq!(max_bucket_from(Some(" 32 ")), Some(32));
}

#[test]
fn notes_accumulate_only_inside_a_structure_scope() {
    assert!(!structure_active());
    note(7);
    let scope = StructureScope::enter();
    assert!(structure_active());
    let empty = scope.notes();
    note(7);
    let seven = scope.notes();
    assert_ne!(empty, seven);
    note(9);
    assert_ne!(scope.notes(), seven);
    {
        let inner = StructureScope::enter();
        note(7);
        assert_eq!(inner.notes(), seven, "a nested scope starts clean");
    }
    drop(scope);
    assert!(!structure_active());
}

fn host_f32(a: &MlxArray) -> Vec<f32> {
    let copy = ffi::add(a, &ffi::from_slice_f32(&[0.0], &[1]));
    ffi::eval(&copy);
    f32s(&ffi::array_to_raw_bytes(&copy))
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

const ROWS: usize = 4;
const WIDTH: usize = 8;
/// Large enough that the slab is keyed by its address like a pool slab: a
/// buffer of up to 4096 bytes that the allocator hands out as unified memory
/// is keyed by its contents, as a host constant.
const SLAB_ROWS: usize = 256;
/// More than any device's per-graph op budget (20 on sm_121, 100 at most),
/// so an eager evaluation of the step commits several graphs.
const CHAIN: usize = 120;

/// One step shaped like a decode step: staged inputs, a long kernel chain, a
/// cuBLAS matmul (a captured child graph), an in-place indexed write into a
/// persistent slab, and a read of that slab after the write. Returns the
/// `[SLAB_ROWS]` row sums of the slab.
fn build_step(
    slab: &mut UniquePtr<MlxArray>,
    weight: &MlxArray,
    values: &[f32],
    rows: &[i32; ROWS],
    damping: f32,
) -> UniquePtr<MlxArray> {
    let x = step_inputs::stage_f32(values, &[ROWS as i32, WIDTH as i32]);
    let damping = ffi::from_slice_f32(&[damping], &[1]);
    let mut h = ffi::add(&x, &x);
    for _ in 0..CHAIN {
        h = ffi::add(&ffi::multiply(&h, &damping), &x);
    }
    let y = ffi::matmul(&h, weight);
    let mut pairs = Vec::with_capacity(2 * ROWS);
    for (src, dst) in rows.iter().enumerate() {
        pairs.extend([src as i32, *dst]);
    }
    let pairs = step_inputs::stage_i32(&pairs, &[ROWS as i32, 2]);
    let old = std::mem::replace(slab, UniquePtr::null());
    *slab = ffi::inplace_scatter_rows(&old, &y, &pairs);
    ffi::sum_axis(slab, 1, false)
}

fn step_values(step: usize) -> (Vec<f32>, [i32; ROWS]) {
    let values = (0..ROWS * WIDTH)
        .map(|i| ((i * 7 + step * 13) % 23) as f32 * 0.125 - 1.0)
        .collect();
    let base = (step * 3) % (SLAB_ROWS - ROWS);
    let rows = std::array::from_fn(|i| (base + i) as i32);
    (values, rows)
}

fn zero_slab() -> UniquePtr<MlxArray> {
    let slab = ffi::zeros(&[SLAB_ROWS as i32, WIDTH as i32], crate::dtype::FLOAT32);
    ffi::eval(&slab);
    slab
}

fn weight() -> UniquePtr<MlxArray> {
    let values: Vec<f32> = (0..WIDTH * WIDTH)
        .map(|i| ((i * 5) % 11) as f32 * 0.0625 - 0.25)
        .collect();
    let w = ffi::from_slice_f32(&values, &[WIDTH as i32, WIDTH as i32]);
    ffi::eval(&w);
    w
}

fn capture_ready() -> Option<StepInputBuffers> {
    if !ffi::step_graph_available() || !ffi::inplace_scatter_rows_available() {
        eprintln!("SKIPPED: decode-graph capture needs the CUDA backend");
        return None;
    }
    Some(StepInputBuffers::new(64 * 1024).expect("allocate step-input buffers"))
}

fn launches() -> u64 {
    CudaGraphCommitStats::snapshot()
        .expect("CUDA graph counters")
        .graphs_launched
}

/// The replay check compares the captured input addresses itself, so a
/// signature collision cannot launch a graph over other buffers. The step
/// is walked over a second slab (other device address) and given the
/// captured signature, as a hash collision would.
#[test]
fn a_replay_over_other_input_addresses_is_refused_whatever_the_signature() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let weight = weight();
    let mut slab = zero_slab();
    let mut other_slab = zero_slab();
    assert_ne!(host_address(&slab), host_address(&other_slab));
    let (values, rows) = step_values(0);

    let graph = {
        let _scope = buffers.begin_step().expect("begin step");
        let out = build_step(&mut slab, &weight, &values, &rows, 0.5);
        let walk = StepWalk::of(&out).expect("walk");
        step_inputs::flush_active().expect("flush");
        let graph = StepGraph::capture(&out, walk).expect("capture");
        graph.launch().expect("launch");
        graph.read_bytes().expect("read");
        graph
    };
    let signature = graph.info().signature;

    let _scope = buffers.begin_step().expect("begin step");
    let out = build_step(&mut other_slab, &weight, &values, &rows, 0.5);
    let mut walk = StepWalk::of(&out).expect("walk");
    assert_ne!(walk.signature(), signature);
    assert_eq!(graph.matches(&walk), Err("signature".to_string()));
    walk.set_signature(signature);
    assert_eq!(
        graph.matches(&walk),
        Err("leaf address".to_string()),
        "the captured addresses are compared directly"
    );
    step_inputs::mark_active_consumed();
}

#[test]
fn a_captured_step_replays_with_new_inputs_at_stable_addresses() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let weight = weight();
    let mut slab = zero_slab();
    let mut reference_slab = zero_slab();
    let slab_address = host_address(&slab);

    // The eager step commits several graphs: it is longer than the budget.
    let (values, rows) = step_values(0);
    let before = launches();
    let expected = host_f32(&build_step(
        &mut reference_slab,
        &weight,
        &values,
        &rows,
        0.5,
    ));
    // With `MLX_USE_CUDA_GRAPHS=0` (run this module once that way too: the
    // capture then chains its nodes in encode order) the eager step launches
    // its kernels directly and no graph at all.
    let graphs_on = std::env::var("MLX_USE_CUDA_GRAPHS").map_or(true, |v| v != "0");
    if graphs_on {
        assert!(
            launches() - before > 2,
            "the eager step should be cut into several graphs"
        );
    } else {
        assert_eq!(launches(), before, "direct launches build no graph");
    }

    // Capture step 0 and run it by launching the captured graph.
    let (graph, captured_description) = {
        let _scope = buffers.begin_step().expect("begin step");
        let out = build_step(&mut slab, &weight, &values, &rows, 0.5);
        let description = StepWalk::describe(&out).expect("describe");
        let walk = StepWalk::of(&out).expect("walk");
        step_inputs::flush_active().expect("flush");
        let before = launches();
        let graph = StepGraph::capture(&out, walk).expect("capture");
        assert_eq!(launches(), before, "a capture launches nothing");
        graph.launch().expect("launch");
        assert_eq!(launches(), before + 1, "the whole step is one graph");
        assert_eq!(f32s(&graph.read_bytes().expect("read")), expected);
        (graph, description)
    };
    let info = graph.info();
    assert!(info.nodes > CHAIN, "{info:?}");
    assert!(info.held_bytes > 0, "{info:?}");

    let mut junk: Vec<UniquePtr<MlxArray>> = Vec::new();
    for step in 1..=3 {
        // Eager work between replays, in the sizes the captured step used:
        // a buffer the graph still writes must not be handed to any of it.
        let ones = ffi::from_slice_f32(&[1.0; ROWS * WIDTH], &[ROWS as i32, WIDTH as i32]);
        for _ in 0..(2 * CHAIN) {
            let a = ffi::add(&ones, &ones);
            ffi::eval(&a);
            junk.push(a);
        }
        for _ in 0..8 {
            let a = ffi::add(
                &ffi::zeros(&[SLAB_ROWS as i32], crate::dtype::FLOAT32),
                &ffi::from_slice_f32(&[2.0], &[1]),
            );
            ffi::eval(&a);
            junk.push(a);
        }

        let (values, rows) = step_values(step);
        let expected = host_f32(&build_step(
            &mut reference_slab,
            &weight,
            &values,
            &rows,
            0.5,
        ));

        let _scope = buffers.begin_step().expect("begin step");
        let out = build_step(&mut slab, &weight, &values, &rows, 0.5);
        let walk = StepWalk::of(&out).expect("walk");
        if walk.signature() != info.signature {
            let now = StepWalk::describe(&out).expect("describe");
            let differing = captured_description
                .lines()
                .zip(now.lines())
                .find(|(a, b)| a != b);
            panic!("step {step} does not have the captured step's structure: {differing:?}");
        }
        step_inputs::flush_active().expect("flush");
        let before = launches();
        graph.launch().expect("replay");
        let got = f32s(&graph.read_bytes().expect("read"));
        assert_eq!(launches(), before + 1, "a replay is one graph launch");
        graph.adopt(&walk).expect("adopt");
        step_inputs::mark_active_consumed();
        assert_eq!(got, expected, "replay {step} differs from the eager step");
        assert_eq!(graph.info().output_address, info.output_address);

        // The adopted slab handle is an evaluated array over the same buffer
        // and holds what the replay wrote.
        assert_eq!(host_address(&slab), slab_address);
        assert_eq!(host_f32(&slab), host_f32(&reference_slab));
    }
    for (i, a) in junk.iter().enumerate() {
        let got = host_f32(a);
        assert!(
            got.iter().all(|&v| v == 2.0),
            "eager array {i} was overwritten by a replay: {got:?}"
        );
    }
    assert_eq!(buffers.stats().unevaluated, 0);
}

fn host_address(a: &MlxArray) -> usize {
    ffi::step_graph_array_address(a)
}

#[test]
fn the_signature_follows_structure_and_constants_but_not_staged_values() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let weight = weight();
    let signature = |values: &[f32], rows: &[i32; ROWS], damping: f32| {
        let _scope = buffers.begin_step().expect("begin step");
        let _slots = step_inputs::stage_i32(rows, &[ROWS as i32]);
        let x = step_inputs::stage_f32(values, &[ROWS as i32, WIDTH as i32]);
        let d = ffi::from_slice_f32(&[damping], &[1]);
        let h = ffi::add(&ffi::multiply(&x, &d), &weight_row(&weight));
        (
            StepWalk::of(&h).expect("walk").signature(),
            step_inputs::active_layout_hash(),
        )
    };
    let (v0, r0) = step_values(0);
    let (v1, r1) = step_values(1);
    let base = signature(&v0, &r0, 0.5);
    assert_eq!(
        signature(&v1, &r1, 0.5),
        base,
        "staged values and slots are not part of the key"
    );
    assert_ne!(
        signature(&v0, &r0, 0.25).0,
        base.0,
        "a host constant with another value is another graph"
    );
    assert_eq!(signature(&v0, &r0, 0.25).1, base.1, "same layout");
}

fn weight_row(weight: &MlxArray) -> UniquePtr<MlxArray> {
    ffi::sum_axis(weight, 0, true)
}

#[test]
fn the_layout_hash_follows_the_staging_sequence() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let layout = |first: usize, second: usize, pinned: bool| {
        let _scope = buffers.begin_step().expect("begin step");
        if pinned {
            step_inputs::pin_active_layout();
        }
        let _a = step_inputs::stage_i32(&vec![1; first], &[first as i32]);
        let _b = step_inputs::stage_i32_tail(&vec![2; second], &[second as i32]);
        let _c = step_inputs::stage_i32(&[3; 4], &[4]);
        step_inputs::active_layout_hash()
    };
    assert_eq!(layout(4, 6, false), layout(4, 6, false));
    assert_ne!(layout(4, 6, false), layout(8, 6, false));
    assert_ne!(layout(4, 6, false), layout(4, 7, false));
    // A pinned layout places the tail request in the head region, so the
    // step is one extent and its offsets follow the call sequence.
    assert_eq!(layout(4, 6, true), layout(4, 6, true));
    assert_ne!(layout(4, 6, true), layout(4, 6, false));
}

#[test]
fn an_upload_left_to_the_capture_still_reaches_the_device() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let _scope = buffers.begin_step().expect("begin step");
    let x = step_inputs::stage_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let y = ffi::add(&x, &x);
    let walk = StepWalk::of(&y).expect("walk");
    // No flush: the upload node copies inside the capture, ahead of the
    // launch, so the captured step still reads this step's values.
    let graph = StepGraph::capture(&y, walk).expect("capture");
    graph.launch().expect("launch");
    assert_eq!(
        f32s(&graph.read_bytes().expect("read")),
        [2.0, 4.0, 6.0, 8.0]
    );
}

fn i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// One step of a token chain: the next "token" of each row is its input
/// plus one, through enough kernels to be a real graph.
fn token_step(input: &MlxArray) -> UniquePtr<MlxArray> {
    let one = ffi::from_slice_i32(&[1], &[1]);
    let zero = ffi::from_slice_i32(&[0], &[1]);
    let mut h = ffi::add(input, &one);
    for _ in 0..8 {
        h = ffi::add(&h, &zero);
    }
    h
}

fn capture_token_step(buffers: &StepInputBuffers) -> StepGraph {
    let _scope = buffers.begin_step().expect("begin step");
    let x = step_inputs::stage_i32(&[10, 20, 30, 40], &[ROWS as i32, 1]);
    let out = token_step(&x);
    let walk = StepWalk::of(&out).expect("walk");
    step_inputs::flush_active().expect("flush");
    StepGraph::capture(&out, walk).expect("capture")
}

#[test]
fn the_first_launch_after_capture_can_read_asynchronously() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let graph = capture_token_step(&buffers);
    let pending = graph.launch_async().expect("first launch after capture");
    assert_eq!(pending.wait(ROWS).expect("read"), [11, 21, 31, 41]);
}

#[test]
fn a_pending_read_outlives_its_evicted_graph() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let graph = capture_token_step(&buffers);
    let pending = graph.launch_async().expect("first launch after capture");
    drop(graph);
    assert_eq!(pending.wait(ROWS).expect("read"), [11, 21, 31, 41]);
}

#[test]
fn a_failed_event_record_invalidates_the_reused_slot() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let graph = capture_token_step(&buffers);
    let reused = graph.launch_async().expect("launch in slot 0");
    let other = graph.launch_async().expect("launch in slot 1");
    let err = graph
        .launch_with_record_failure()
        .expect_err("record fails");
    assert!(err.contains("cudaEventRecord"), "{err}");
    let err = reused.wait(ROWS).expect_err("old slot 0 read is invalid");
    assert!(err.contains("overwritten"), "{err}");
    assert_eq!(other.wait(ROWS).expect("slot 1 is valid"), [11, 21, 31, 41]);
}

#[test]
fn a_read_of_more_rows_than_the_output_is_refused() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let graph = capture_token_step(&buffers);
    let pending = graph.launch_async().expect("launch");
    for rows in [ROWS + 1, usize::MAX / 4] {
        let err = pending.wait(rows).expect_err("oversized read");
        assert!(err.contains("readback larger than the output"), "{err}");
    }
    assert_eq!(pending.wait(ROWS).expect("valid read"), [11, 21, 31, 41]);
}

#[test]
fn a_read_of_an_overflowing_row_count_is_refused() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let graph = capture_token_step(&buffers);
    let pending = graph.launch_async().expect("launch");
    assert_eq!(
        pending.wait(usize::MAX / 2).expect_err("overflowing read"),
        "readback row count overflows"
    );
}

/// Issue #3669: a pipelined replay feeds the next step its tokens on the
/// device and launches it before the previous step's tokens are read. Each
/// step reads its own tokens from its pinned copy, although the next launch
/// of the same graph has already overwritten the output buffer, and a read
/// whose slot a later launch reused is refused rather than answered with
/// the later tokens.
#[test]
fn a_pipelined_replay_feeds_the_next_step_on_the_device() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let first = [10, 20, 30, 40];
    let (graph, mut prev) = {
        let _scope = buffers.begin_step().expect("begin step");
        let x = step_inputs::stage_i32(&first, &[ROWS as i32, 1]);
        let out = token_step(&x);
        let walk = StepWalk::of(&out).expect("walk");
        step_inputs::flush_active().expect("flush");
        let graph = StepGraph::capture(&out, walk).expect("capture");
        graph.launch().expect("launch");
        assert_eq!(i32s(&graph.read_bytes().expect("read")), [11, 21, 31, 41]);
        (graph, out)
    };
    let signature = graph.info().signature;

    let mut pending = Vec::new();
    for _ in 0..3 {
        let _scope = buffers.begin_step().expect("begin step");
        let x = step_inputs::stage_i32_from_device(&prev, &[ROWS as i32, 1])
            .expect("an evaluated int32 source is staged");
        let out = token_step(&x);
        let walk = StepWalk::of(&out).expect("walk");
        assert_eq!(
            walk.signature(),
            signature,
            "a device-fed step keys like the host-staged one"
        );
        step_inputs::flush_active().expect("flush");
        graph.matches(&walk).expect("same primitives");
        pending.push(graph.launch_async().expect("launch"));
        graph.adopt(&walk).expect("adopt");
        step_inputs::mark_active_consumed();
        prev = out;
    }
    // Three launches of one graph share two slots: the first read is gone.
    assert!(pending[0].wait(ROWS).is_err(), "a reused slot is refused");
    assert_eq!(pending[1].wait(ROWS).expect("read"), [13, 23, 33, 43]);
    assert_eq!(pending[2].wait(ROWS).expect("read"), [14, 24, 34, 44]);
    assert_eq!(pending[2].wait(2).expect("read"), [14, 24], "a prefix read");
    let stats = buffers.stats();
    assert_eq!(stats.rejected, 0);
}

/// A source without a buffer, or of another item size, is not staged, so
/// the caller builds the input another way.
#[test]
fn a_device_feed_needs_an_evaluated_source_of_the_same_item_size() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let _scope = buffers.begin_step().expect("begin step");
    let lazy = ffi::add(
        &ffi::from_slice_i32(&[1, 2, 3, 4], &[4]),
        &ffi::from_slice_i32(&[1], &[1]),
    );
    assert!(step_inputs::stage_i32_from_device(&lazy, &[4, 1]).is_none());
    let wide = ffi::from_slice_f32(&[1.0; 4], &[4]);
    ffi::eval(&wide);
    let half = crate::astype(&wide, crate::dtype::FLOAT16);
    ffi::eval(&half);
    assert!(step_inputs::stage_i32_from_device(&half, &[4, 1]).is_none());
    ffi::eval(&lazy);
    assert!(step_inputs::stage_i32_from_device(&lazy, &[8, 1]).is_none());
    let staged = step_inputs::stage_i32_from_device(&lazy, &[4, 1]).expect("staged");
    let read = ffi::add(&staged, &ffi::from_slice_i32(&[0], &[1]));
    ffi::eval(&read);
    assert_eq!(i32s(&ffi::array_to_raw_bytes(&read)), [2, 3, 4, 5]);
}

/// A device-fed region keeps its device bytes when an early upload is
/// followed by a `flush` of a later generation in the same step: the flush
/// re-copies the whole head from the host staging slot, whose bytes for the
/// fed region were never written, so the feed has to be copied again after
/// it (issue #3669 review).
#[test]
fn a_flush_after_an_early_upload_keeps_a_device_fed_region() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    // Leave known, different bytes at the head of both staging slots.
    for _ in 0..2 {
        let _scope = buffers.begin_step().expect("begin step");
        let _stale = step_inputs::stage_i32(&[-7, -7, -7, -7], &[4, 1]);
        step_inputs::flush_active().expect("flush");
        step_inputs::mark_active_consumed();
    }
    let src = ffi::from_slice_i32(&[101, 102, 103, 104], &[4]);
    ffi::eval(&src);
    let _scope = buffers.begin_step().expect("begin step");
    let fed = step_inputs::stage_i32_from_device(&src, &[4, 1]).expect("staged");
    let host = step_inputs::stage_i32(&[5, 6], &[2]);
    // Something in the step evaluates early: the first generation uploads.
    let early = ffi::add(&host, &ffi::from_slice_i32(&[0], &[1]));
    ffi::eval(&early);
    assert_eq!(i32s(&ffi::array_to_raw_bytes(&early)), [5, 6]);
    // More inputs open a second generation, which the step then flushes.
    let later = step_inputs::stage_i32(&[8, 9], &[2]);
    step_inputs::flush_active().expect("flush");
    let read = ffi::add(&fed, &ffi::from_slice_i32(&[0], &[1]));
    let read_later = ffi::add(&later, &ffi::from_slice_i32(&[0], &[1]));
    ffi::eval(&read);
    ffi::eval(&read_later);
    assert_eq!(
        i32s(&ffi::array_to_raw_bytes(&read)),
        [101, 102, 103, 104],
        "the flush must not leave the staging slot's bytes in a fed region"
    );
    assert_eq!(i32s(&ffi::array_to_raw_bytes(&read_later)), [8, 9]);
    step_inputs::mark_active_consumed();
}

#[path = "step_graph_failure_tests.rs"]
mod failures;

/// A successful standalone HIP capture does not qualify the MLX bridge (#4000).
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
#[test]
fn rocm_bridge_stays_eager_even_with_replay_requested() {
    assert!(!available(), "the bridge has no validated HIP replay path");
    assert_eq!(mode(), DecodeGraphMode::Off);
    for request in ["structure", "verify", "always", "1"] {
        let selected = mode_from(Some(request), GpuBackendKind::Rocm, true, available());
        assert_eq!(selected, DecodeGraphMode::Off);
        assert!(!pipeline_from(Some("1"), selected));
    }
}

/// A step under a precision selection (issue #4593). Two steps that differ
/// only in what one projection asks for have the same shapes and addresses,
/// so the comparison of the nodes is what keeps a graph of one mode or phase
/// from answering a step of another.
#[test]
fn a_replay_never_crosses_a_precision_mode_or_phase() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    const K: usize = 128;
    let codes: Vec<i32> = (0..K * K / 8).map(|i| 0x1234_5670 ^ (i as i32)).collect();
    let w = ffi::astype(
        &ffi::from_slice_i32(&codes, &[K as i32, K as i32 / 8]),
        crate::dtype::UINT32,
    );
    let s = ffi::astype(
        &ffi::from_slice_i32(&vec![127; K * K / 32], &[K as i32, K as i32 / 32]),
        crate::dtype::UINT8,
    );
    ffi::eval(&w);
    ffi::eval(&s);
    let build = |w4a4: bool, phase: &str| {
        let values: Vec<f32> = (0..ROWS * K).map(|i| (i % 7) as f32 - 3.0).collect();
        let x = step_inputs::stage_f32(&values, &[ROWS as i32, K as i32]);
        let x = ffi::astype(&x, crate::dtype::FLOAT16);
        ffi::precision_qmm(&x, &w, &s, true, w4a4, phase).expect("a precision node")
    };
    let matches = |graph: &StepGraph, w4a4: bool, phase: &str| {
        let _scope = buffers.begin_step().expect("begin step");
        let mut walk = StepWalk::of(&build(w4a4, phase)).expect("walk");
        // As if every hash collided: only the nodes are left to tell.
        walk.set_signature(graph.info().signature);
        step_inputs::mark_active_consumed();
        graph.matches(&walk)
    };
    for captured in [false, true] {
        let graph = {
            let _scope = buffers.begin_step().expect("begin step");
            let out = build(captured, "decode");
            let walk = StepWalk::of(&out).expect("walk");
            step_inputs::flush_active().expect("flush");
            StepGraph::capture(&out, walk).expect("capture")
        };
        assert_eq!(matches(&graph, captured, "decode"), Ok(()));
        for (w4a4, phase) in [
            (!captured, "decode"),
            (captured, "prefill"),
            (!captured, "prefill"),
        ] {
            assert!(
                matches(&graph, w4a4, phase).is_err(),
                "a decode graph with w4a4={captured} answered w4a4={w4a4} in {phase}"
            );
        }
    }
}
