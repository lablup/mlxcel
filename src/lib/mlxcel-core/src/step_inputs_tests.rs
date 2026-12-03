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

#[test]
fn step_inputs_are_cuda_only() {
    for backend in GpuBackendKind::ALL {
        let cuda = backend == GpuBackendKind::Cuda;
        assert_eq!(enabled_from(None, backend), cuda, "{backend:?} default");
        // The environment cannot construct the buffers off CUDA.
        for on in ["1", "true", "on", "yes", " ON "] {
            assert_eq!(enabled_from(Some(on), backend), cuda, "{backend:?} {on}");
        }
        for off in ["0", "false", "off", "no", " Off "] {
            assert!(!enabled_from(Some(off), backend), "{backend:?} {off}");
        }
    }
}

#[test]
fn step_inputs_kill_switch_ignores_noise() {
    assert!(enabled_from(Some("maybe"), GpuBackendKind::Cuda));
    assert!(enabled_from(Some(""), GpuBackendKind::Cuda));
    assert!(!enabled_from(Some("maybe"), GpuBackendKind::Metal));
}

#[test]
fn decode_padding_follows_the_step_inputs_gate() {
    for backend in GpuBackendKind::ALL {
        let inputs = enabled_from(None, backend);
        assert_eq!(padding_enabled_from(None, inputs), inputs, "{backend:?}");
        assert_eq!(
            padding_enabled_from(Some("1"), inputs),
            inputs,
            "{backend:?}"
        );
        assert!(!padding_enabled_from(Some("0"), inputs), "{backend:?}");
        assert!(!padding_enabled_from(Some(" Off "), inputs), "{backend:?}");
    }
    // Switching the buffers off switches padding off with them.
    assert!(!padding_enabled_from(
        None,
        enabled_from(Some("0"), GpuBackendKind::Cuda)
    ));
}

#[test]
fn capacity_scales_with_the_pool_and_stays_bounded() {
    assert_eq!(capacity_for(4, &[]), MIN_CAPACITY_BYTES);
    // 60 layers of 4096 blocks: 8 bytes per block for the page tables.
    let big = capacity_for(32, &[4096; 60]);
    assert!(big >= 60 * 4096 * 8, "{big}");
    assert!(big <= MAX_CAPACITY_BYTES);
    assert_eq!(
        capacity_for(usize::MAX, &[usize::MAX; 4]),
        MAX_CAPACITY_BYTES
    );
    assert!(capacity_for(8, &[512; 16]) >= capacity_for(4, &[512; 16]));
}

/// The values of a staged array, read through a computed copy. The staged
/// array itself is never read on the host: that would move the persistent
/// buffer to unified memory.
fn host_i32(a: &MlxArray) -> Vec<i32> {
    let copy = ffi::add(a, &ffi::from_slice_i32(&[0], &[1]));
    ffi::eval(&copy);
    ffi::array_to_raw_bytes(&copy)
        .chunks_exact(4)
        .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn host_f32(a: &MlxArray) -> Vec<f32> {
    let copy = ffi::add(a, &ffi::from_slice_f32(&[0.0], &[1]));
    ffi::eval(&copy);
    ffi::array_to_raw_bytes(&copy)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn buffers(capacity: usize) -> Option<StepInputBuffers> {
    if !ffi::step_inputs_available() {
        eprintln!("SKIPPED: persistent step-input buffers need the CUDA backend");
        return None;
    }
    Some(StepInputBuffers::new(capacity).expect("allocate step-input buffers"))
}

#[test]
fn staged_arrays_carry_their_values_and_shapes() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    assert!(!active());
    let before = crate::memory::unified_alloc_count();
    let _scope = buffers.begin_step().unwrap();
    assert!(active());
    let ids = stage_i32(&[7, 8, 9, 10], &[4, 1]);
    let rows = stage_i32_tail(&[40, 41, 42, 43, 44, 45], &[6]);
    let pairs = stage_i32(&[0, 5, 1, 6, 2, 7], &[3, 2]);
    let bias = stage_f32(&[0.5, -1.5, 2.25], &[1, 3]);
    assert_eq!(
        crate::memory::unified_alloc_count(),
        before,
        "staging asks the allocator for no unified buffer"
    );
    assert_eq!(ffi::array_shape(&ids), [4, 1]);
    assert_eq!(ffi::array_shape(&pairs), [3, 2]);
    assert_eq!(ffi::array_dtype(&bias), crate::dtype::FLOAT32);
    assert_eq!(host_i32(&pairs), [0, 5, 1, 6, 2, 7]);
    assert_eq!(host_i32(&rows), [40, 41, 42, 43, 44, 45]);
    assert_eq!(host_i32(&ids), [7, 8, 9, 10]);
    assert_eq!(host_f32(&bias), [0.5, -1.5, 2.25]);
    let stats = buffers.stats();
    assert_eq!(stats.steps, 1);
    assert_eq!(stats.staged_arrays, 4);
    assert_eq!(stats.uploads, 1, "one upload serves the whole step");
    assert_eq!(stats.upload_copies, 2, "one copy per used region");
    assert_eq!(stats.rejected, 0);
}

#[test]
fn outside_a_step_the_helpers_build_host_arrays() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let host = stage_i32(&[1, 2, 3], &[3]);
    ffi::eval(&host);
    assert_eq!(ffi::array_to_raw_bytes(&host).len(), 12);
    {
        let _scope = buffers.begin_step().unwrap();
        assert_eq!(host_i32(&stage_i32(&[4, 5, 6], &[3])), [4, 5, 6]);
    }
    assert!(!active(), "dropping the scope ends the step");
    let _ = stage_i32(&[1], &[1]);
    assert_eq!(buffers.stats().staged_arrays, 1);
}

#[test]
fn the_device_address_is_fixed_across_steps() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let address = buffers.device_address();
    assert_ne!(address, 0);
    for step in 0..6 {
        let _scope = buffers.begin_step().unwrap();
        let values: Vec<i32> = (0..64).map(|i| i + step).collect();
        assert_eq!(host_i32(&stage_i32(&values, &[64])), values);
        assert_eq!(buffers.device_address(), address, "step {step}");
    }
}

/// The lookahead pipeline builds step N+1 while step N is in flight: step N's
/// consumer is scheduled, then step N+1 stages different values at the same
/// offsets and is scheduled too. Both read their own values.
#[test]
fn staging_the_next_step_does_not_alter_an_in_flight_step() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let zero = ffi::from_slice_i32(&[0], &[1]);
    let mut pending: Vec<(Vec<i32>, UniquePtr<MlxArray>)> = Vec::new();
    for step in 0..8 {
        let _scope = buffers.begin_step().unwrap();
        let values: Vec<i32> = (0..4096).map(|i| i * 3 + step * 100_000).collect();
        let consumer = ffi::add(&stage_i32(&values, &[4096]), &zero);
        // Scheduled, not waited for: the copy may still be queued when the
        // next step overwrites the other staging slot.
        ffi::async_eval(&consumer);
        pending.push((values, consumer));
        if pending.len() > 2 {
            let (expected, done) = pending.remove(0);
            ffi::eval(&done);
            let got: Vec<i32> = ffi::array_to_raw_bytes(&done)
                .chunks_exact(4)
                .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(got, expected, "step {step}");
        }
    }
    for (expected, done) in pending {
        ffi::eval(&done);
        let got: Vec<i32> = ffi::array_to_raw_bytes(&done)
            .chunks_exact(4)
            .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, expected);
    }
    assert_eq!(buffers.stats().unevaluated, 0);
}

#[test]
fn an_array_evaluated_after_its_step_fails_instead_of_reading_the_next() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let stale = {
        let _scope = buffers.begin_step().unwrap();
        ffi::add(
            &stage_i32(&[1, 2, 3, 4], &[4]),
            &ffi::from_slice_i32(&[0], &[1]),
        )
    };
    let _scope = buffers.begin_step().unwrap();
    assert_eq!(host_i32(&stage_i32(&[9, 9, 9, 9], &[4])), [9, 9, 9, 9]);
    let err = crate::try_eval(&stale).expect_err("a stale step input must not be read");
    assert!(
        err.to_string().contains("after its decode step ended"),
        "{err}"
    );
    assert_eq!(buffers.stats().unevaluated, 1);
}

#[test]
fn a_step_that_overflows_the_buffer_falls_back_to_host_arrays() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let capacity = buffers.capacity_bytes();
    let _scope = buffers.begin_step().unwrap();
    let big: Vec<i32> = (0..(capacity / 4) as i32).collect();
    let first = stage_i32(&big, &[big.len() as i32]);
    // The buffer is full: this one is a host array with the same values.
    let second = stage_i32(&[5, 6, 7], &[3]);
    assert_eq!(buffers.stats().rejected, 1);
    assert_eq!(buffers.stats().staged_arrays, 1);
    assert_eq!(host_i32(&second), [5, 6, 7]);
    assert_eq!(host_i32(&first), big);
}

/// A shape whose negative dimensions multiply back to the byte count is an
/// error, not an array, and a shape with more elements than the buffer has
/// bytes is a plain rejection; neither stages anything.
#[test]
fn staging_rejects_negative_and_oversized_shapes() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let _scope = buffers.begin_step().unwrap();
    let values = [1, 2, 3, 4];
    assert!(ffi::step_inputs_stage_i32(&buffers.inner, &values, &[-1, -4], false, 0).is_err());
    let huge = i32::MAX;
    let oversized = ffi::step_inputs_stage_i32(&buffers.inner, &values, &[huge, huge], false, 0)
        .expect("an oversized shape is a rejection");
    assert!(oversized.is_null());
    let stats = buffers.stats();
    assert_eq!(stats.staged_arrays, 0);
    assert_eq!(stats.rejected, 1);
}

/// Part of a step evaluated before the rest of it is staged: the arrays
/// staged afterwards ride a second upload and both halves read their values.
#[test]
fn arrays_staged_after_an_early_evaluation_get_their_own_upload() {
    let Some(buffers) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let _scope = buffers.begin_step().unwrap();
    let early = stage_i32(&[1, 2, 3], &[3]);
    assert_eq!(host_i32(&early), [1, 2, 3]);
    let late = stage_i32(&[4, 5, 6, 7], &[4]);
    let late_tail = stage_i32_tail(&[8, 9], &[2]);
    assert_eq!(host_i32(&late), [4, 5, 6, 7]);
    assert_eq!(host_i32(&late_tail), [8, 9]);
    assert_eq!(host_i32(&early), [1, 2, 3]);
    assert_eq!(buffers.stats().uploads, 2);
}

/// Scopes dropped out of nesting order restore buffers that are still alive:
/// the scope owns what it restores, so staging after the outer buffers'
/// owner is gone reads live buffers instead of a dangling pointer.
#[test]
fn scopes_dropped_out_of_order_restore_live_buffers() {
    let Some(outer) = buffers(MIN_CAPACITY_BYTES) else {
        return;
    };
    let inner = buffers(MIN_CAPACITY_BYTES).expect("second buffers");
    let outer_scope = outer.begin_step().unwrap();
    let inner_scope = inner.begin_step().unwrap();
    drop(outer_scope);
    drop(outer);
    drop(inner_scope);
    // The inner scope restored the outer step's buffers, kept alive by it.
    assert!(active());
    assert_eq!(host_i32(&stage_i32(&[3, 1, 4], &[3])), [3, 1, 4]);
    ACTIVE.with(|active| *active.borrow_mut() = None);
    assert!(!active());
}
