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
fn op_names_round_trip_and_ids_match_the_cpp_enum() {
    for (i, op) in KernelOp::ALL.into_iter().enumerate() {
        assert_eq!(KernelOp::from_name(op.name()), Some(op));
        assert_eq!(op.id(), i as i32);
    }
    assert_eq!(KernelOp::from_name("LD_PRELOAD"), None);
}

#[test]
fn validation_refuses_unknown_ops_bad_values_and_odd_buckets() {
    let g = geometry(32, 256);
    assert!(
        KernelTactic::new(KernelOp::HeadNormRopeHpb, g, 64, 2)
            .validate()
            .is_ok()
    );
    assert!(
        KernelTactic::new(KernelOp::HeadNormRopeHpb, g, 64, 3)
            .validate()
            .is_err()
    );
    assert!(
        KernelTactic::new(KernelOp::PagedRingSplits, g, 8, 256)
            .validate()
            .is_ok()
    );
    assert!(
        KernelTactic::new(KernelOp::PagedRingSplits, g, 8, 257)
            .validate()
            .is_err()
    );
    assert!(
        KernelTactic::new(KernelOp::PagedRingGroup, g, 8, 0)
            .validate()
            .is_err()
    );
    assert!(
        KernelTactic::new(KernelOp::GemmaNormLane, 5376, 48, 1)
            .validate()
            .is_err()
    );
    assert!(
        KernelTactic::new(KernelOp::GemmaNormLane, 5376, MAX_TACTIC_ROWS * 2, 1)
            .validate()
            .is_err()
    );
    let unknown = KernelTactic {
        op: "paged_ring_everything".into(),
        geometry: g,
        rows: 1,
        value: 1,
    };
    assert!(unknown.validate().is_err());
}

/// The C++ table rounds a launch's rows up to the bucket the entry was set
/// at, keeps geometries apart, gives -1 where nothing is set, and refuses a
/// geometry once an op's eight slots are taken.
#[test]
fn the_launcher_table_buckets_rows_up_and_keeps_geometries_apart() {
    clear_tactics();
    let a = geometry(2, 256);
    let b = geometry(8, 512);
    assert!(set_tactic(KernelOp::PagedRingSplits, a, 64, 3));
    assert!(set_tactic(KernelOp::PagedRingSplits, b, 64, 5));
    assert_eq!(get_tactic(KernelOp::PagedRingSplits, a, 33), 3);
    assert_eq!(get_tactic(KernelOp::PagedRingSplits, a, 64), 3);
    assert_eq!(get_tactic(KernelOp::PagedRingSplits, a, 32), -1);
    assert_eq!(get_tactic(KernelOp::PagedRingSplits, a, 65), -1);
    assert_eq!(get_tactic(KernelOp::PagedRingSplits, b, 40), 5);
    assert_eq!(get_tactic(KernelOp::PagedRingGroup, a, 64), -1);
    // -1 clears a bucket back to the launcher's rule.
    assert!(set_tactic(KernelOp::PagedRingSplits, a, 64, -1));
    assert_eq!(get_tactic(KernelOp::PagedRingSplits, a, 64), -1);
    for heads in 0..6 {
        assert!(set_tactic(
            KernelOp::PagedRingSplits,
            geometry(heads + 20, 256),
            1,
            1
        ));
    }
    assert!(!set_tactic(
        KernelOp::PagedRingSplits,
        geometry(40, 256),
        1,
        1
    ));
    // A full op leaves the others free.
    assert!(set_tactic(
        KernelOp::PagedRingNarrow,
        geometry(40, 256),
        1,
        1
    ));
    clear_tactics();
    assert_eq!(get_tactic(KernelOp::PagedRingSplits, b, 64), -1);
    assert_eq!(
        get_tactic(KernelOp::PagedRingNarrow, geometry(40, 256), 1),
        -1
    );
}

#[test]
fn applying_entries_sets_the_valid_ones_and_reports_the_rest() {
    clear_tactics();
    let g = geometry(32, 256);
    let entries = vec![
        KernelTactic::new(KernelOp::HeadNormRopeHpb, g, 8, 2),
        KernelTactic::new(KernelOp::HeadNormRopeHpb, g, 8, 5),
        KernelTactic {
            op: "LD_PRELOAD".into(),
            geometry: 0,
            rows: 1,
            value: 1,
        },
    ];
    let (set, refused) = apply_kernel_tactics(&entries);
    assert_eq!(set, 1);
    assert_eq!(refused.len(), 2);
    assert_eq!(get_tactic(KernelOp::HeadNormRopeHpb, g, 5), 2);
    clear_tactics();
}

/// A table entry reaches the FP8 ring launcher's plan (`paged_ring_plan` is
/// the function the launcher itself calls), only for its own bucket and
/// geometry, and a value the launcher cannot take is ignored.
#[test]
fn ring_entries_change_the_launch_plan_the_launcher_takes() {
    clear_tactics();
    let plan = |n_rep: i32, rows: i32| {
        let mut out = [0i32; 5];
        assert!(ffi::paged_ring_plan(n_rep, 32, 256, rows, &mut out));
        out
    };
    let rule = plan(2, 1);
    assert_eq!(rule[0], 2, "the rule takes the whole GQA group of 2");
    let g = geometry(2, 256);
    assert!(set_tactic(KernelOp::PagedRingGroup, g, 1, 1));
    assert!(set_tactic(KernelOp::PagedRingSplits, g, 1, 3));
    assert!(set_tactic(KernelOp::PagedRingNarrow, g, 1, 1 - rule[2]));
    let tuned = plan(2, 1);
    assert_eq!(tuned[0], 1);
    assert_eq!(tuned[1], 3);
    assert_eq!(tuned[2], 1 - rule[2]);
    // Another bucket and another GQA group keep the rule.
    let (other_bucket, other_group) = (plan(2, 2), plan(4, 1));
    clear_tactics();
    assert_eq!(other_bucket, plan(2, 2));
    assert_eq!(other_group, plan(4, 1));
    // A head group that does not divide the GQA group is ignored.
    clear_tactics();
    assert!(set_tactic(KernelOp::PagedRingGroup, g, 1, 8));
    assert_eq!(plan(2, 1)[0], 2);
    clear_tactics();
}

#[test]
fn affine_layout_entries_validate_and_key_by_the_weight_shape() {
    assert_eq!(affine_qmv_geometry(2560, 9728), Some((160 << 10) | 76));
    assert_eq!(affine_qmv_geometry(151_936, 2560), Some((9496 << 10) | 20));
    assert_eq!(
        affine_qmv_geometry(2560, 100),
        None,
        "K not a multiple of 128"
    );
    assert_eq!(
        affine_qmv_geometry(2568, 2560),
        None,
        "N not a multiple of 16"
    );
    assert_eq!(
        affine_qmv_geometry(16, 128 << 10),
        None,
        "K / 128 does not fit"
    );
    let g = affine_qmv_geometry(2560, 9728).unwrap();
    for v in AFFINE_QMV_LAYOUTS {
        assert!(
            KernelTactic::new(KernelOp::AffineQmvLayout, g, 1, v)
                .validate()
                .is_ok()
        );
    }
    for v in [0, 1, 16, 85, 163, 322] {
        assert!(
            KernelTactic::new(KernelOp::AffineQmvLayout, g, 1, v)
                .validate()
                .is_err()
        );
    }
}
