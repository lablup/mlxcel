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

//! Tests for the mid-size prefill projection match of the ROCm tuning spec
//! (issue #3763).

use super::*;

/// The prefill projection body, from its definition up to the next sequence.
fn prefill_projection_body() -> &'static str {
    ROCM_BIGK_VECMAT_TUNING
        .split("transform.named_sequence @match_prefill_projection")
        .nth(1)
        .expect("the prefill projection matcher")
        .split("transform.named_sequence")
        .next()
        .expect("the matcher body")
}

/// issue #3763: the batched prefill projections (activation `[M, K]` by the
/// checkpoint-layout weight `[N, K]`) get the 256-thread `128 x 64` tile, which
/// needs no scratch, in place of the compiler default that spills inside the
/// main loop under IREE 3.14. The matcher must stay wired from the
/// entrypoint, must keep the transposed-B maps (the single-sequence `InOut`
/// prefill uses `[K, N]` weights and was not measured), must stay inside the
/// measured M range (128 to 512, multiples of 128; from M = 768 the default
/// is already spill-free) and must keep the divisibility predicates that make
/// the tile divide the problem.
#[test]
fn tuning_spec_matches_the_mid_size_prefill_projections() {
    let entrypoint = ROCM_BIGK_VECMAT_TUNING
        .split("@__kernel_config")
        .nth(1)
        .expect("the tuning-spec entrypoint");
    assert!(
        entrypoint.contains("@match_prefill_projection -> @apply_op_config"),
        "the prefill projection matcher must run from the tuning-spec entrypoint"
    );
    let body = prefill_projection_body();
    assert!(
        body.contains(
            "indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>]"
        ),
        "the matcher targets the transposed-B (checkpoint layout) projection only"
    );
    assert!(
        body.contains("lhs_type = f16, rhs_type = f16, output_type = f32"),
        "the matcher targets f16 operands with an f32 accumulator"
    );
    assert!(
        body.contains("transform.iree.match.dims_equal %batch_dims, []"),
        "the matcher keeps batched contractions (attention) out"
    );
    assert!(
        body.contains("transform.iree.match.dim_bounds %lhs[0], umin = 128, umax = 512"),
        "the matcher stays in the measured M range"
    );
    for predicate in [
        "transform.iree.match.dim_is_multiple_of %lhs[0], 128",
        "transform.iree.match.dim_is_multiple_of %rhs[0], 64",
        "transform.iree.match.dim_is_multiple_of %rhs[1], 128",
    ] {
        assert!(body.contains(predicate), "missing `{predicate}`");
    }
    assert!(
        body.contains("reduction = [0, 0, 8], subgroup = [2, 2, 0], workgroup = [128, 64, 0]")
            && body.contains("workgroup_size = [256, 1, 1]"),
        "the matcher sets the spill-free tile measured in #3763"
    );
    assert!(
        body.contains("mma_kind = #iree_gpu.mma_layout<WMMAR3_F32_16x16x16_F16>"),
        "the matcher keeps the default WMMA intrinsic, so results stay bit-identical"
    );
}

/// issue #3763: compile the batched prefill graph the `hip` ragged engine
/// emits (llama-3.2-1b, checkpoint `OutIn` layout, f16, capacity 256) with the
/// spec and read the selected configs back out of the executable dump. Every
/// `matmul_256x<N>x<K>` projection must carry the spec's tile, so a matcher
/// that still parses but no longer matches (the silent failure mode of a
/// tuning spec) fails here instead of only in a throughput run.
///
/// Ignored by default because it needs the version-matched ROCm-capable
/// `iree-compile`: `MLXCEL_XLA_IREE_COMPILE=<iree-compile> cargo test -p
/// mlxcel-xla --lib tuning::prefill_tests::the_spec_reaches -- --ignored`.
#[test]
#[ignore = "requires MLXCEL_XLA_IREE_COMPILE pointing at an iree-compile with the ROCm target"]
fn the_spec_reaches_the_batched_prefill_projections() {
    use crate::emitter::{Config, Precision, emit_prefill_with, target_flags_with_rocm_target};
    use std::process::Command;

    let compiler = std::env::var("MLXCEL_XLA_IREE_COMPILE").expect("set MLXCEL_XLA_IREE_COMPILE");
    let dir =
        std::env::temp_dir().join(format!("mlxcel-rocm-tuning-prefill-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    let spec = rocm_tuning_spec_flag_in(&dir).expect("write the spec");

    let config = Config::llama_3_2_1b();
    let graph = emit_prefill_with(&config, false, Precision::F16);
    let input = dir.join("prefill.mlir");
    std::fs::write(&input, &graph).expect("write the prefill graph");
    let dumped = dir.join("configurations");
    std::fs::create_dir_all(&dumped).expect("create the dump directory");

    let rocm_target =
        std::env::var("MLXCEL_XLA_ROCM_TARGET").unwrap_or_else(|_| "gfx1151".to_string());
    let mut cmd = Command::new(&compiler);
    cmd.arg("--iree-input-type=stablehlo");
    for flag in target_flags_with_rocm_target("hip", Some(&rocm_target)).expect("hip target flags")
    {
        cmd.arg(flag);
    }
    let out = cmd
        .arg(spec)
        .arg(format!(
            "--iree-hal-dump-executable-configurations-to={}",
            dumped.display()
        ))
        .arg(&input)
        .arg("-o")
        .arg(dir.join("prefill.vmfb"))
        .output()
        .expect("run iree-compile");
    assert!(
        out.status.success(),
        "iree-compile failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let tuned = "subgroup = [2, 2, 0], workgroup = [128, 64, 0]";
    let mut projections = 0usize;
    for entry in std::fs::read_dir(&dumped).expect("read the dump directory") {
        let text = std::fs::read_to_string(entry.expect("dump entry").path())
            .expect("read a dumped configuration");
        let export = text
            .split("hal.executable.export public @")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .expect("an export name");
        if !export.contains("_matmul_256x") {
            continue;
        }
        let start = text
            .find("lowering_config = #iree_gpu.lowering_config")
            .expect("a lowering config on the projection dispatch");
        let rest = &text[start..];
        let lowering = &rest[..rest.find("}>").expect("a closed lowering config") + 2];
        assert!(
            lowering.contains(tuned),
            "{export} did not pick up the prefill projection tile: {lowering}"
        );
        projections += 1;
    }
    // q, k, v, o, gate, up and down: the dispatch count depends on how the
    // compiler dedups identical shapes, so only require that some were seen.
    assert!(
        projections > 0,
        "the prefill graph carried no matmul_256x projection to observe"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
