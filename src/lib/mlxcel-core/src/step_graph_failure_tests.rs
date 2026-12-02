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

//! Tests for how a refused or failed step capture leaves the step: run once,
//! or reported as fatal (issue #3668).

use super::*;

#[test]
fn the_fatal_capture_marker_is_recognised() {
    assert!(capture_error_is_fatal(
        "[step_graph] fatal: launching the partly captured step failed"
    ));
    assert!(!capture_error_is_fatal(
        "[step_graph] a captured output has no contiguous device buffer"
    ));
}

/// A step whose output is a strided view has no contiguous buffer to read
/// back, which is only known once the capture has evaluated it. The capture
/// is refused, but the nodes it evaluated are launched exactly once before it
/// returns, so the output and the in-place slab write hold the step's values.
#[test]
fn a_refused_capture_still_runs_the_step_once() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let weight = weight();
    let mut slab = zero_slab();
    let mut reference_slab = zero_slab();
    let strided = |sums: &MlxArray| ffi::as_strided(sums, &[(SLAB_ROWS / 2) as i32], &[2], 0);
    let (values, rows) = step_values(5);

    // Read the refused step before the reference runs: a reference evaluated
    // first could leave its values in buffers the refused step reuses.
    let (got, got_slab) = {
        let _scope = buffers.begin_step().expect("begin step");
        let out = strided(&build_step(&mut slab, &weight, &values, &rows, 0.5));
        let walk = StepWalk::of(&out).expect("walk");
        step_inputs::flush_active().expect("flush");
        let before = launches();
        let err = StepGraph::capture(&out, walk).expect_err("a strided output is refused");
        assert!(err.contains("contiguous"), "{err}");
        assert!(!capture_error_is_fatal(&err), "{err}");
        assert_eq!(launches(), before + 1, "the refused step runs exactly once");
        (host_f32(&out), host_f32(&slab))
    };
    let expected = host_f32(&strided(&build_step(
        &mut reference_slab,
        &weight,
        &values,
        &rows,
        0.5,
    )));
    assert_eq!(got, expected, "the refused step did not run");
    assert_eq!(
        got_slab,
        host_f32(&reference_slab),
        "the refused step's in-place write did not run"
    );
    assert!(got_slab.iter().any(|&v| v != 0.0), "the write wrote zeros");
}

/// A step that adds no graph node (a view of an evaluated array) fails at the
/// end of the capture; the encoder leaves capture mode cleanly, the failure
/// is not fatal, and the next capture works.
#[test]
fn a_capture_that_adds_no_node_fails_cleanly() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let x = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    ffi::eval(&x);
    let view = ffi::transpose(&x);
    let walk = StepWalk::of(&view).expect("walk");
    let err = StepGraph::capture(&view, walk).expect_err("nothing to launch");
    assert!(!capture_error_is_fatal(&err), "{err}");
    assert_eq!(host_f32(&view), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    let _scope = buffers.begin_step().expect("begin step");
    let x = step_inputs::stage_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let y = ffi::add(&x, &x);
    let walk = StepWalk::of(&y).expect("walk");
    step_inputs::flush_active().expect("flush");
    let graph = StepGraph::capture(&y, walk).expect("capture after a failed one");
    graph.launch().expect("launch");
    assert_eq!(
        f32s(&graph.read_bytes().expect("read")),
        [2.0, 4.0, 6.0, 8.0]
    );
}

/// The capture records the default GPU stream only, so a step with a node on
/// another stream is refused before anything is evaluated; the ordinary
/// evaluation afterwards computes it.
#[test]
fn a_step_with_a_node_on_another_stream_is_refused() {
    if capture_ready().is_none() {
        return;
    }
    let x = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    ffi::eval(&x);
    let on_cpu = {
        let _cpu = crate::streams::DefaultDeviceGuard::cpu();
        ffi::add(&x, &x)
    };
    let y = ffi::multiply(&on_cpu, &ffi::from_slice_f32(&[3.0], &[1]));
    let walk = StepWalk::of(&y).expect("walk");
    let before = launches();
    let err = StepGraph::capture(&y, walk).expect_err("a CPU node is refused");
    assert!(err.contains("another stream"), "{err}");
    assert!(!capture_error_is_fatal(&err), "{err}");
    assert_eq!(launches(), before, "nothing was evaluated");
    assert_eq!(host_f32(&y), [6.0, 12.0, 18.0, 24.0]);
}

/// An input keyed by its address is keyed by its layout too: a transposed
/// view of a buffer has the address, shape, dtype and size of the buffer
/// itself but reads other elements.
#[test]
fn a_leaf_view_with_other_strides_has_another_signature() {
    if capture_ready().is_none() {
        return;
    }
    const N: usize = 64;
    let values: Vec<f32> = (0..N * N).map(|i| i as f32).collect();
    // 16 KiB, above the content-hash size: keyed by address.
    let square = ffi::from_slice_f32(&values, &[N as i32, N as i32]);
    ffi::eval(&square);
    let transposed = ffi::transpose(&square);
    ffi::eval(&transposed);
    assert_eq!(host_address(&square), host_address(&transposed));
    let one = ffi::from_slice_f32(&[1.0], &[1]);
    let signature = |a: &MlxArray| StepWalk::of(&ffi::add(a, &one)).expect("walk").signature();
    assert_eq!(signature(&square), signature(&square));
    assert_ne!(signature(&square), signature(&transposed));
}

/// A primitive that throws in the middle of the captured evaluation (here a
/// staged view whose decode step has ended) leaves the kernels captured before
/// it marked evaluated. The capture launches them exactly once before it
/// reports the failure, so they hold their values.
#[test]
fn a_capture_that_fails_mid_step_runs_what_it_captured() {
    let Some(buffers) = capture_ready() else {
        return;
    };
    let stale = {
        let _scope = buffers.begin_step().expect("begin step");
        step_inputs::stage_f32(&[1.0; 4], &[4])
    };
    let chain = || {
        let base = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let half = ffi::from_slice_f32(&[0.5], &[1]);
        let mut h = ffi::add(&base, &base);
        for _ in 0..CHAIN {
            h = ffi::add(&ffi::multiply(&h, &half), &base);
        }
        h
    };
    // The next step's scope retires the staged view's epoch.
    let _next = buffers.begin_step().expect("begin step");
    let h = chain();
    let out = ffi::add(&h, &stale);
    let walk = StepWalk::of(&out).expect("walk");
    let before = launches();
    let err = StepGraph::capture(&out, walk).expect_err("a stale staged view throws");
    assert!(err.contains("decode step ended"), "{err}");
    assert!(!capture_error_is_fatal(&err), "{err}");
    assert_eq!(
        launches(),
        before + 1,
        "what the capture evaluated runs exactly once"
    );
    let got = host_f32(&h);
    assert_eq!(got, host_f32(&chain()), "the captured kernels did not run");
}
