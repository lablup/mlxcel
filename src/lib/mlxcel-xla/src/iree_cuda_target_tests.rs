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

//! CUDA targets for prefill and encoder compiles (issues #4365 and #4441).

use super::super::{Config, RuntimeConfig, compile_one_to, member_compile_flags, target_flags};
use super::*;
use crate::iree_compile_check::cuda_compiler_or_skip;

const GB10: Option<(u32, u32)> = Some((12, 1));

fn llama(context_capacity: usize) -> RuntimeConfig {
    RuntimeConfig::Dense(Box::new(
        Config::llama_3_2_1b()
            .with_context_capacity(context_capacity)
            .unwrap(),
    ))
}

/// The prefill and decode targets a bundle compiles with.
fn targets(device: &str, embeds_ptx: bool, capability: Option<(u32, u32)>) -> [Option<String>; 2] {
    let scratch = tempfile::tempdir().unwrap();
    let (prefill, decode) =
        member_compile_flags(device, &llama(16), embeds_ptx, 4, scratch.path(), || {
            capability
        })
        .unwrap();
    [prefill, decode].map(|flags| {
        let mut named = flags.iter().filter_map(|flag| flag.strip_prefix(FLAG));
        let target = named.next().map(str::to_string);
        assert_eq!(named.next(), None, "one target at most: {flags:?}");
        target
    })
}

#[test]
fn the_cuda_prefill_is_compiled_for_the_gpu_that_runs_it() {
    let sm = |target: &str| Some(target.to_string());
    assert_eq!(targets("cuda", false, GB10), [sm("sm_121"), None]);
    // An embedded `compute_80` kernel keeps the whole bundle on its target.
    assert_eq!(targets("cuda", true, GB10), [sm("sm_80"), sm("sm_80")]);
    assert_eq!(targets("cuda", false, None), [None, None]);
    assert_eq!(targets("local-task", false, GB10), [None, None]);
}

#[test]
fn encoders_skip_cuda_probes_for_f32_explicit_targets_and_other_devices() {
    let no_probe = || -> Option<(u32, u32)> { panic!("unexpected CUDA capability query") };
    let flags = target_flags("cuda").unwrap();
    assert_eq!(
        encoder_flags("cuda", flags.clone(), Precision::F32, no_probe),
        flags
    );
    let mut pinned = flags;
    pinned.push("--iree-cuda-target=sm_80".to_string());
    assert_eq!(
        encoder_flags("cuda", pinned.clone(), Precision::F16, no_probe),
        pinned
    );
    for device in ["local-task", "local-sync", "hip", "metal"] {
        let flags = crate::emitter::target_flags_with_rocm_target(device, Some("gfx1151")).unwrap();
        assert_eq!(
            encoder_flags(device, flags.clone(), Precision::F16, no_probe),
            flags,
            "{device}"
        );
    }
}

#[test]
fn an_unlisted_gpu_takes_the_newest_older_target() {
    for (device, target) in [
        ((12, 1), Some((12, 1))),
        ((13, 0), Some((12, 1))),
        ((10, 3), Some((8, 9))),
        ((9, 0), Some((8, 9))),
        ((8, 7), Some((8, 6))),
        ((8, 0), Some((8, 0))),
        ((7, 2), Some((7, 0))),
        ((5, 2), None),
    ] {
        assert_eq!(target_for(device), target, "{device:?}");
    }
}

/// The compiled prefill uses the tensor cores. With IREE's default target the
/// same graph holds no `mma.sync` at all, which was the whole of #4365.
#[test]
fn the_cuda_prefill_uses_tensor_cores() {
    let Some(compiler) = cuda_compiler_or_skip("the tensor-core prefill compile") else {
        return;
    };
    let context_capacity = 64;
    let cfg = llama(context_capacity);
    let RuntimeConfig::Dense(config) = &cfg else {
        unreachable!("llama is dense")
    };
    let mlir = crate::emitter::emit_prefill_with(config, false, crate::emitter::Precision::F16);
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let tensor_core_ops = |capability| {
        let (flags, _) = member_compile_flags("cuda", &cfg, false, 1, dir, || capability).unwrap();
        let vmfb = dir.join("prefill.vmfb");
        compile_one_to(
            &compiler,
            &mlir,
            &flags,
            dir,
            "prefill",
            context_capacity,
            &vmfb,
        )
        .unwrap_or_else(|error| {
            panic!("{flags:?}: {}", error.chars().take(600).collect::<String>())
        });
        let ptx = std::fs::read(&vmfb).unwrap();
        ptx.windows(9).filter(|w| w == b"mma.sync.").count()
    };
    assert_eq!(tensor_core_ops(None), 0, "IREE's default target is sm_60");
    assert!(tensor_core_ops(GB10) > 0);
}
