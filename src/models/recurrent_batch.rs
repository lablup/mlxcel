// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Stack recurrent state along the sequence-row axis without changing its recurrence.
//! Used by: Mamba1/2, Jamba, LFM2, RecurrentGemma, RWKV7, Z1T, Nemotron-H,
//! GraniteMoeHybrid, Falcon-H1, PLaMo2, Qwen3-Next, Qwen 3.5, Kimi Linear,
//! Kimi K3, Bailing MoE Linear, and NemoChonk (`mistral5`).

use super::gated_delta::{GATED_DELTA_SLOTS, GatedDeltaCache};
use super::mamba2::Mamba2Cache;
use mlxcel_core::cache::RecurrentState;
use mlxcel_core::{MlxArray, UniquePtr};

pub(crate) enum StackedRows {
    AllNone,
    Stacked(UniquePtr<MlxArray>),
    Mixed,
}

impl StackedRows {
    /// Call only after preflighting the entire batch for mixed initialization.
    pub(crate) fn into_option(self) -> Option<UniquePtr<MlxArray>> {
        match self {
            Self::AllNone => None,
            Self::Stacked(state) => Some(state),
            Self::Mixed => panic!("mixed recurrent state requires per-row forwarding"),
        }
    }
}

pub(crate) fn optional_rows_uniform(rows: &[Option<&MlxArray>]) -> bool {
    let count = rows.iter().filter(|row| row.is_some()).count();
    count == 0 || count == rows.len()
}

pub(crate) fn stack_rows(rows: &[&MlxArray]) -> UniquePtr<MlxArray> {
    assert!(!rows.is_empty(), "cannot stack an empty recurrent batch");
    for row in rows {
        assert_eq!(
            mlxcel_core::array_shape(row).first(),
            Some(&1),
            "recurrent state must have one row"
        );
    }
    mlxcel_core::concatenate_many(rows, 0)
}

pub(crate) fn stack_optional_rows(rows: &[Option<&MlxArray>]) -> StackedRows {
    if !optional_rows_uniform(rows) {
        StackedRows::Mixed
    } else if rows.iter().all(Option::is_none) {
        StackedRows::AllNone
    } else {
        StackedRows::Stacked(stack_rows(
            &rows.iter().flatten().copied().collect::<Vec<_>>(),
        ))
    }
}

pub(crate) fn split_rows(stacked: &MlxArray, batch: usize) -> Vec<UniquePtr<MlxArray>> {
    assert!(batch > 0, "cannot split an empty recurrent batch");
    assert_eq!(
        mlxcel_core::array_shape(stacked).first().copied(),
        Some(batch as i32),
        "recurrent batch size mismatch"
    );
    (0..batch)
        .map(|row| {
            let slice = mlxcel_core::utils::slice_axis(stacked, 0, row as i32, row as i32 + 1);
            // Copy materializes each row, so a sequence cannot pin the other rows' buffer.
            mlxcel_core::copy(&slice)
        })
        .collect()
}

pub(crate) fn stack_mamba2(rows: &[&Mamba2Cache]) -> Option<Mamba2Cache> {
    let conv: Vec<_> = rows
        .iter()
        .map(|row| row.conv_state.as_ref().and_then(|s| s.as_ref()))
        .collect();
    let ssm: Vec<_> = rows
        .iter()
        .map(|row| row.ssm_state.as_ref().and_then(|s| s.as_ref()))
        .collect();
    if !optional_rows_uniform(&conv) || !optional_rows_uniform(&ssm) {
        return None;
    }
    Some(Mamba2Cache {
        conv_state: stack_optional_rows(&conv).into_option(),
        ssm_state: stack_optional_rows(&ssm).into_option(),
    })
}

pub(crate) fn split_mamba2(state: &Mamba2Cache, batch: usize) -> Vec<Mamba2Cache> {
    let split = |state: &Option<UniquePtr<MlxArray>>| match state {
        Some(state) => split_rows(state, batch)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>(),
        None => (0..batch).map(|_| None).collect(),
    };
    split(&state.conv_state)
        .into_iter()
        .zip(split(&state.ssm_state))
        .map(|(conv_state, ssm_state)| Mamba2Cache {
            conv_state,
            ssm_state,
        })
        .collect()
}

pub(crate) fn recurrent_slots_uniform(rows: &[&RecurrentState], slots: &[&str]) -> bool {
    slots.iter().all(|slot| {
        optional_rows_uniform(&rows.iter().map(|row| row.get(slot)).collect::<Vec<_>>())
    })
}

pub(crate) fn stack_gated_delta_from_recurrent(
    rows: &[&RecurrentState],
) -> Option<GatedDeltaCache> {
    if !recurrent_slots_uniform(rows, &GATED_DELTA_SLOTS) {
        return None;
    }
    Some(GatedDeltaCache {
        conv_state: stack_optional_rows(
            &rows
                .iter()
                .map(|row| row.get(GATED_DELTA_SLOTS[0]))
                .collect::<Vec<_>>(),
        )
        .into_option(),
        state_cache: stack_optional_rows(
            &rows
                .iter()
                .map(|row| row.get(GATED_DELTA_SLOTS[1]))
                .collect::<Vec<_>>(),
        )
        .into_option(),
        offset: 0,
    })
}

pub(crate) fn split_gated_delta_into_recurrent(
    state: &GatedDeltaCache,
    rows: &mut [&mut RecurrentState],
) {
    let batch = rows.len();
    let split = |tensor: &Option<UniquePtr<MlxArray>>| match tensor {
        Some(tensor) => split_rows(tensor, batch)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>(),
        None => (0..batch).map(|_| None).collect(),
    };
    let convs = split(&state.conv_state);
    let states = split(&state.state_cache);
    for ((row, conv), ssm) in rows.iter_mut().zip(convs).zip(states) {
        row.put(GATED_DELTA_SLOTS[0], conv);
        row.put(GATED_DELTA_SLOTS[1], ssm);
        row.offset += 1;
    }
}

#[cfg(test)]
#[path = "recurrent_batch_tests.rs"]
mod tests;
