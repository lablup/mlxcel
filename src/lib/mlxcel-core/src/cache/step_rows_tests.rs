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

//! [`StepRows`] growth, contents and the in-place write proof (issue #3880).

use super::step_rows::{OwnWriteMarker, StepRows, step_extent};
use crate::ffi;

/// `[1, n, 1]` rows holding `values`.
fn rows(values: &[f32]) -> cxx::UniquePtr<ffi::MlxArray> {
    ffi::from_slice_f32(values, &[1, values.len() as i32, 1])
}

fn read(arr: &ffi::MlxArray) -> Vec<f32> {
    let arr = ffi::contiguous(arr, false);
    ffi::eval(&arr);
    crate::utils::array_to_vec_f32(&arr)
}

#[test]
fn step_extent_rounds_up_to_whole_steps() {
    assert_eq!(step_extent(1, 4), 4);
    assert_eq!(step_extent(4, 4), 4);
    assert_eq!(step_extent(5, 4), 8);
    assert_eq!(step_extent(0, 4), 4);
    assert_eq!(step_extent(3, 0), 3);
}

#[test]
fn appends_grow_in_steps_and_keep_every_row() {
    let mut buf = StepRows::new(1, 4);
    let valid = buf.append(&rows(&[1.0, 2.0, 3.0]), 0);
    assert_eq!(read(&valid), vec![1.0, 2.0, 3.0]);
    assert_eq!(buf.capacity(), 4);
    let valid = buf.append(&rows(&[4.0]), 3);
    assert_eq!(read(&valid), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(buf.capacity(), 4, "the fourth row fits the first step");
    let valid = buf.append(&rows(&[5.0]), 4);
    assert_eq!(read(&valid), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(buf.capacity(), 8, "the fifth row grows one step");
    let valid = buf.append(&rows(&[6.0, 7.0, 8.0, 9.0, 10.0]), 5);
    assert_eq!(buf.capacity(), 13, "a 5-row piece grows two steps");
    assert_eq!(read(&valid).len(), 10);
    assert_eq!(read(&buf.valid(2).expect("rows")), vec![1.0, 2.0]);
}

#[test]
fn marker_tracks_own_writes_replacement_and_rollback() {
    let mut buf = StepRows::new(1, 8);
    buf.append(&rows(&[1.0, 2.0]), 0);
    let proves = |b: &StepRows, prev| {
        b.marker
            .as_ref()
            .zip(b.buffer.as_deref())
            .is_some_and(|(m, a)| m.proves_private(a, prev))
    };
    assert!(proves(&buf, 2), "own write");
    assert!(!proves(&buf, 1), "a rolled-back length is not proven");

    // A buffer installed from outside (a restore) is not provably private.
    let (buffer, marker) = buf.into_parts();
    let restored = ffi::copy(buffer.as_ref().expect("buffer"));
    let mut buf = StepRows::from_parts(Some(restored), marker, 1, 8);
    assert!(!proves(&buf, 2), "replaced buffer");
    buf.append(&rows(&[3.0]), 2);
    assert!(proves(&buf, 3), "the copying write re-owns");

    let other = rows(&[0.0]);
    let marker = OwnWriteMarker::new(&other, 1);
    assert!(!marker.proves_private(buf.buffer.as_deref().unwrap(), 1));
}

/// A snapshot sharing the buffer keeps its valid rows while the owner keeps
/// writing in place, and a state restored from the snapshot writes into its
/// own copy (#1959 cache poisoning, for model-owned slots).
#[test]
fn inplace_appends_never_change_rows_a_shared_snapshot_holds() {
    if !ffi::default_device_is_gpu() {
        return;
    }
    let mut a = StepRows::new(1, 16);
    a.append(&rows(&[1.0, 2.0]), 0);
    ffi::eval(&a.append(&rows(&[3.0]), 2));
    let snap = ffi::array_handle_clone(a.buffer.as_ref().unwrap());
    ffi::eval(&snap);
    let before = read(&snap)[..3].to_vec();
    assert_eq!(before, vec![1.0, 2.0, 3.0]);

    for t in 4..8 {
        ffi::eval(&a.append(&rows(&[t as f32]), t - 1));
    }
    assert_eq!(read(&snap)[..3], before[..], "snapshot rows unchanged");

    let mut b = StepRows::from_parts(Some(ffi::array_handle_clone(&snap)), None, 1, 16);
    let bv = b.append(&rows(&[-1.0]), 3);
    assert_eq!(read(&bv), vec![1.0, 2.0, 3.0, -1.0]);
    assert_eq!(read(&snap)[..3], before[..], "restore did not write it");
    let av = a.append(&rows(&[8.0]), 7);
    assert_eq!(
        read(&av),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "the owner never sees the restored rows"
    );
}

#[test]
fn replacing_a_recurrent_slot_drops_its_marker() {
    let mut rec = super::RecurrentState::with_slots(&["latent"]);
    let first = rows(&[1.0]);
    let marker = OwnWriteMarker::new(&first, 1);
    rec.put("latent", Some(first));
    rec.put_marker("latent", Some(marker));
    // A restore installs a different tensor: the old proof (and the old
    // buffer it holds) must go with it.
    rec.put("latent", Some(rows(&[2.0])));
    assert!(rec.take_marker("latent").is_none());
}
