#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Require every MLXCEL_* name in src/**/*.rs to be documented or allowlisted.

Rationale
---------
``docs/environment-variables.md`` is the reference page for the ``MLXCEL_*``
surface, and it is maintained by hand. Every new ``std::env::var("MLXCEL_...")``
call site is a chance for the page to drift, and before this check the drift
was found only when someone happened to look. Issue #1104 fixed six omissions
by hand; when this check was added (issue #1140), 110 names read under ``src``
were still missing from the page. This check stops the drift from coming back.

The rule
--------
Every ``MLXCEL_*`` name that appears as a complete string literal
(``"MLXCEL_FOO"``) in a ``*.rs`` file under ``src/`` must either

* appear somewhere on ``docs/environment-variables.md``, in a table row or in
  prose (a table-only parser would fail as the page's layout changes), or
* have an entry in ``ALLOWLIST`` below, with a one-line reason.

It fails in both directions of a break: a new call site with no row, and a
deleted row for a name that is still read. It also keeps the allowlist honest:
an entry for a name that ``src`` no longer contains fails, and so does an entry
for a name that the page documents, since the two records would contradict each
other.

Why there is an allowlist
-------------------------
``check_kernel_dtype_keys.py`` explains why it has no allowlist. This check
makes the opposite choice, for a reason worth recording in the same way.
Test-only, fixture-authoring and build-internal names are a real category here:
checkpoint paths for opt-in real-model tests, probe parameters, golden-freeze
switches, the handshake a test passes to the child process it re-executes, and
names the build script sets through ``cargo:rustc-env`` or ``bridge.define``.
None of these should be published as operator documentation. Excluding them by
path, or by ``#[cfg(test)]``, would hide them without recording that anyone
looked: ``MLXCEL_FREEZE_GOLDENS`` is read from ``#[cfg(test)]`` code in
``src/lib/mlxcel-xla/src/validation.rs``, a file whose name says nothing about
tests, and several ``*_tests.rs`` modules are also compiled into diagnostic
builds by a cargo feature. So the scan covers every ``*.rs`` file under
``src/``, and the allowlist holds the exceptions. Each entry is a decision that
a name is internal. Adding to it is a one-line change that a reviewer can see.

Limits
------
* Only complete string literals are seen. A name built at run time
  (``format!("MLXCEL_{x}")``, ``concat!``) is out of scope. When this check was
  written no such call site existed, but nothing enforces that.
* A literal counts whether or not the code reads it: a name in a comment
  written as a quoted string, or a value a test exports to a child process,
  counts too. That errs toward documenting too much, not too little.
* Only ``src/**/*.rs`` is scanned, as issue #1140 specifies. Names read only by
  the C++ and CUDA sources, by ``tests/``, by benches or by scripts are not
  checked. The page documents many of them anyway.
* There is no check from the page back to ``src``, which issue #1140 left
  optional. Most names on the page that ``src/**/*.rs`` does not contain are
  read by the C++ bridge, the CUDA overlays or ``tests/``, and the page also
  lists names it records as removed. A reverse check would have to know about
  all of those.

Usage
-----
    scripts/ci/check_env_var_docs.py [--root DIR]

``--root`` points the check at another tree. ``tests/test_check_env_var_docs.py``
uses it on synthetic trees. The script exits non-zero and names every offending
variable, with up to three files that contain it.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

DOC_PAGE = "docs/environment-variables.md"
SRC_DIR = "src"

# A whole string literal holding one name. The leading quote also matches the
# `"` of a raw string (`r"MLXCEL_X"`).
SRC_NAME_RE = re.compile(r'"(MLXCEL_[A-Z0-9_]+)"')
# A name anywhere on the page: in a code span, in a `NAME=value` example, or in
# prose. A name must end in a letter or digit, so a wildcard such as
# `MLXCEL_PROFILE_*` is read as `MLXCEL_PROFILE` and documents nothing that
# `src` reads.
DOC_NAME_RE = re.compile(r"(?<![A-Za-z0-9_])MLXCEL_[A-Z0-9_]*[A-Z0-9](?![A-Za-z0-9_])")

MAX_LOCATIONS = 3

_TEST_CHILD = (
    "test-only: handshake from a test to the child process it re-executes"
)
_RUSTC_ENV = (
    "build-internal: set by the mlxcel-core build script through "
    "cargo:rustc-env and read with env!/option_env!; never read from the "
    "operator's environment"
)
_BRIDGE_DEFINE = (
    "build-internal: a C++ preprocessor macro the mlxcel-core build script "
    "defines for the bridge (bridge.define), not an environment variable"
)

# Names under src that are deliberately left off docs/environment-variables.md.
# Grouped by reason. Every name must still be in src and must not be on the
# page; see the module docstring.
_ALLOWLIST_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (_BRIDGE_DEFINE, (
        "MLXCEL_BRIDGE_CUDA_BACKEND",
        "MLXCEL_BRIDGE_GPU_BACKEND",
        "MLXCEL_BRIDGE_METAL_BACKEND",
        "MLXCEL_BRIDGE_ROCM_BACKEND",
    )),
    ("build-internal: a C preprocessor macro the mlxcel-xla build script "
     "defines for the IREE shim (build.define) when the crate's test-support "
     "feature is on, not an environment variable", (
        "MLXCEL_XLA_TEST_SUPPORT",
    )),
    (_RUSTC_ENV, (
        "MLXCEL_CUDA_ARCHITECTURES",
        "MLXCEL_KERNEL_SOURCES_SHA256",
        "MLXCEL_MLX_COMMIT",
        "MLXCEL_ROCM_ARCHITECTURES",
    )),
    ("build-internal: set by the root build script (build_support/"
     "webui_bundle.rs) through cargo:rustc-env to the WebUI asset tree it "
     "selected and read with env!; MLXCEL_REQUIRE_WEBUI_BUNDLE is the "
     "documented input (#3683)", (
        "MLXCEL_WEBUI_ASSETS_DIR",
        "MLXCEL_WEBUI_REAL_BUNDLE",
    )),
    ("build-internal: a CMake option the mlxcel-core build script sets from "
     "the Cargo profile (config.define), which compiles the PTX disk cache's "
     "test-only hook into jit_module.cpp; not an environment variable", (
        "MLXCEL_PTX_CACHE_TEST_HOOKS",
    )),
    ("build-internal: set by the mlxcel-xla build script through "
     "cargo:rustc-env from the build-time IREE_DIST, which is the documented "
     "override", (
        "MLXCEL_XLA_IREE_DIST",
    )),
    ("build-internal: set by the mlxcel-xla build script through "
     "cargo:rustc-env to the SHA-256 of the linked IREE runtime archive, "
     "read with option_env! into the auxiliary artifact identity", (
        "MLXCEL_XLA_IREE_RUNTIME_SHA256",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/validation.rs rewrite the committed StableHLO goldens", (
        "MLXCEL_FREEZE_GOLDENS",
        "MLXCEL_FREEZE_MAMBA1",
        "MLXCEL_FREEZE_MOE",
        "MLXCEL_FREEZE_MOE_FAMILIES",
        "MLXCEL_FREEZE_DENSE_FAMILIES",
        "MLXCEL_FREEZE_MLA_FAMILIES",
        "MLXCEL_FREEZE_HYBRID_FAMILIES",
        "MLXCEL_FREEZE_GEMMA3N",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/emitter/nemotron_h_tests.rs rewrite the committed "
     "Nemotron-H StableHLO goldens", (
        "MLXCEL_FREEZE_NEMOTRON_H",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/emitter/falcon_h1_tests.rs rewrite the committed "
     "Falcon-H1 StableHLO goldens", (
        "MLXCEL_FREEZE_FALCON_H1",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/emitter/jamba_tests.rs rewrite the committed "
     "Jamba StableHLO goldens", (
        "MLXCEL_FREEZE_JAMBA",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/emitter/rwkv7_tests.rs rewrite the committed "
     "RWKV7 StableHLO goldens", (
        "MLXCEL_FREEZE_RWKV7",
    )),
    ("test-only: dump directory for the ignored Muse Glimmer 1.5 vision parity "
     "test in src/loading/vlm_muse_glimmer_15_parity_tests.rs", (
        "MLXCEL_GLIMMER15_DUMP_DIR",
    )),
    ("test-only: checkpoint path for the ignored Muse Glimmer batched DFlash "
     "real-checkpoint test in src/models/muse_glimmer_batched_speculative_tests.rs", (
        "MLXCEL_GLIMMER_CHECKPOINT",
    )),
    ("test-only: prefill lengths and rows x width shapes of the ignored Muse "
     "Glimmer verify-step profile in src/models/muse_glimmer_verify_profile_tests.rs", (
        "MLXCEL_PROFILE_PREFILLS",
        "MLXCEL_PROFILE_SHAPES",
    )),
    ("test-only: stores the global layers in Q4 for the ignored Muse Glimmer "
     "wide-verify survey in src/models/muse_glimmer_verify_rows_tests.rs", (
        "MLXCEL_GLIMMER_Q4_KV",
    )),
    ("test-only: original checkpoint path for the ignored Falcon-H1 "
     "shape-validation test in mlxcel-xla/src/emitter/falcon_h1_tests.rs", (
        "MLXCEL_FALCON_H1_MODEL",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/emitter/plamo2_tests.rs rewrite the committed "
     "PLaMo 2 StableHLO goldens", (
        "MLXCEL_FREEZE_PLAMO2",
    )),
    ("test-only: original checkpoint path for the ignored PLaMo 2 "
     "shape-validation test in mlxcel-xla/src/emitter/plamo2_tests.rs", (
        "MLXCEL_PLAMO2_MODEL",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/emitter/recurrent_gemma_tests.rs rewrite the committed "
     "RecurrentGemma StableHLO goldens", (
        "MLXCEL_FREEZE_RECURRENT_GEMMA",
    )),
    ("test-only: original checkpoint path for the ignored RecurrentGemma "
     "shape-validation test in mlxcel-xla/src/emitter/recurrent_gemma_tests.rs", (
        "MLXCEL_RECURRENTGEMMA_MODEL",
    )),
    ("fixture-authoring: makes a #[cfg(test)] test in "
     "mlxcel-xla/src/emitter/kimi_linear_tests.rs rewrite the committed "
     "Kimi-Linear StableHLO goldens", (
        "MLXCEL_FREEZE_KIMI_LINEAR",
    )),
    ("fixture-authoring: input or output of the opt-in #[ignore] StableHLO "
     "graph-dump tests in mlxcel-xla/src/emitter/mod.rs", (
        "MLXCEL_DUMP_CONFIG",
        "MLXCEL_DUMP_DIR",
        "MLXCEL_DUMP_OUT",
        "MLXCEL_DUMP_PACKED_EXPERTS",
        "MLXCEL_DELTA_GATE",
        "MLXCEL_DELTA_MODE",
        "MLXCEL_DELTA_T",
        "MLXCEL_MOE_DISPATCH",
        "MLXCEL_MOE_N",
        "MLXCEL_SSM_MODE",
        "MLXCEL_SSM_T",
    )),
    ("internal diagnostic: layer window of the xla-diagnostics #[ignore] "
     "Gemma3n all-layer trace test", (
        "MLXCEL_XLA_GEMMA3N_TRACE_LAYER_START",
    )),
    ("internal diagnostic: iree-run-module path for the diagnostics-feature "
     "CUDA Gemma3n QMV probes and their #[ignore] tests", (
        "MLXCEL_XLA_IREE_RUN_MODULE",
    )),
    ("test-only: compile target of an #[ignore] Gemma3n IREE compile test in "
     "mlxcel-xla/src/emitter/gemma3n_emit.rs", (
        "MLXCEL_XLA_IREE_TEST_TARGET",
    )),
    ("test-only: checkpoint directory for the #[ignore] tensor-shape sweep in "
     "mlxcel-xla/src/iree_checkpoint_tests.rs", (
        "MLXCEL_XLA_SHAPE_SWEEP_DIR",
    )),
    ("internal diagnostic: expected prompt ids of the reference-parity "
     "harness, read only by xla-diagnostics server builds", (
        "MLXCEL_XLA_REFERENCE_EXPECT_UNEXPANDED_IDS",
    )),
    (_TEST_CHILD, (
        "MLXCEL_CLI_ADAPTIVE_PREFILL_TEST_CHILD",
        "MLXCEL_CLI_PREFILL_CHUNK_TEST_CHILD",
        "MLXCEL_DENSE_FP4_W4A16_CHILD",
        "MLXCEL_EMBEDDING_SNAPSHOT_TEST_CHILD",
        "MLXCEL_INT8_QMM_DEFAULT_TEST_CHILD",
        "MLXCEL_MXFP4_W4A4_TEST_CHILD",
        "MLXCEL_PREFILL_CHUNK_TEST_CHILD",
        "MLXCEL_REASONING_EFFORT_PROBE_LOG_TEST_CHILD",
        "MLXCEL_RESTART_TEST_DIR",
        "MLXCEL_RESTART_TEST_PHASE",
    )),
    ("test-only: exported by router_webui_playwright_harness_tests.rs to the "
     "browser-test child it launches", (
        "MLXCEL_WEBUI_ROUTER_ARTIFACTS",
        "MLXCEL_WEBUI_ROUTER_CONTROL_DIR",
        "MLXCEL_WEBUI_ROUTER_KEY_FILE",
        "MLXCEL_WEBUI_ROUTER_MODELS_DIR",
        "MLXCEL_WEBUI_ROUTER_URL",
    )),
    ("test-only: shape of the ignored Metal SDPA chunk peak-memory probe in "
     "layers_metal_chunk_tests.rs (#3033)", (
        "MLXCEL_SDPA_PROBE_DIM",
        "MLXCEL_SDPA_PROBE_HEADS",
        "MLXCEL_SDPA_PROBE_KV_HEADS",
        "MLXCEL_SDPA_PROBE_LEN",
    )),
    ("test-only: checkpoint and prompt length of the ignored Qwen 3.5 prefill "
     "stage peak-memory probe in qwen3_5_prefill_memory_tests.rs (#3045)", (
        "MLXCEL_PREFILL_PROBE_LEN",
        "MLXCEL_PREFILL_PROBE_MODEL",
    )),
    ("test-only: sample count of a statistical sampler test", (
        "MLXCEL_SPEC_DIST_SAMPLES",
        "MLXCEL_TEST_GUMBEL_SAMPLES",
        "MLXCEL_TEST_REJECTION_SAMPLES",
    )),
    ("test-only: seed count of the stream vs final parity fuzz test in "
     "stream_parity_fuzz_tests.rs (#4084)", (
        "MLXCEL_FUZZ_SEEDS",
    )),
    ("test-only: fixture input and probe parameters of the #[ignore] Greedy "
     "margin probes in vlm_gemma3_margin_tests.rs and vlm_phi4mm_margin_tests.rs "
     "(#3391)", (
        "MLXCEL_GREEDY_MARGIN_PROMPT",
        "MLXCEL_GREEDY_MARGIN_STEPS",
        "MLXCEL_PHI4MM_FIXTURE",
        "MLXCEL_PHI4MM_IMAGE",
    )),
    ("test-only: parameter of the Laguna DFlash developer probe in "
     "laguna_dflash_tests.rs", (
        "MLXCEL_LAGUNA_PROBE_BLOCK",
        "MLXCEL_LAGUNA_PROBE_CAPTURE",
        "MLXCEL_LAGUNA_PROBE_DRAFTER",
        "MLXCEL_LAGUNA_PROBE_MODE",
        "MLXCEL_LAGUNA_PROBE_PROMPT",
        "MLXCEL_LAGUNA_PROBE_REFERENCE",
        "MLXCEL_LAGUNA_PROBE_TARGET",
    )),
    ("test-only: parameter of the Qwen 3.5 DFlash and RoPE-attribution "
     "developer probes in qwen3_5_*_tests.rs", (
        "MLXCEL_Q35_PROBE_ACCEPTS",
        "MLXCEL_Q35_PROBE_BLOCK",
        "MLXCEL_Q35_PROBE_BLOCK_ARGMAX",
        "MLXCEL_Q35_PROBE_CAPTURE",
        "MLXCEL_Q35_PROBE_DRAFTER",
        "MLXCEL_Q35_PROBE_KEEP",
        "MLXCEL_Q35_PROBE_PROMPT",
        "MLXCEL_Q35_PROBE_REFERENCE",
        "MLXCEL_Q35_PROBE_ROUNDS",
        "MLXCEL_Q35_PROBE_ROWS",
        "MLXCEL_Q35_PROBE_STEPS",
        "MLXCEL_Q35_PROBE_TARGET",
        "MLXCEL_Q35_PROBE_WIDTHS",
        "MLXCEL_Q35_PROBE_WRONG",
        "MLXCEL_Q35_ROW_ROPE",
    )),
    ("test-only: parameter of the GLM-4.7-Flash MTP real-checkpoint gate in "
     "glm4_moe_lite_mtp_target_tests.rs", (
        "MLXCEL_TEST_GLM_MTP_BLOCK",
        "MLXCEL_TEST_GLM_MTP_GAP",
        "MLXCEL_TEST_GLM_MTP_PROMPT",
        "MLXCEL_TEST_GLM_MTP_STEPS",
        "MLXCEL_TEST_GLM_MTP_TARGET",
    )),
    ("test-only: checkpoint directory of the on-request identity timing in "
     "mlxcel-core autotune/precision_profile_tests.rs", (
        "MLXCEL_TEST_PRECISION_MODEL",
    )),
    ("test-only: base-checkpoint directory of the Qwen 3.5 bundled-MTP "
     "real-checkpoint gate in drafter/qwen3_5_mtp/tests.rs", (
        "MLXCEL_TEST_QWEN35_MTP_BASE",
    )),
    ("test-only: target directory of the Qwen 3.5 MTP-versus-classic prefill "
     "byte comparison in models/qwen3_5_mtp_prefill_tests.rs", (
        "MLXCEL_TEST_QWEN35_MTP_TARGET",
    )),
    ("test-only: checkpoint directory of the FLUX.2 real-checkpoint parity "
     "tests in imagegen/flux2/parity_tests.rs", (
        "MLXCEL_TEST_FLUX2_DIR",
    )),
    ("test-only: package and upstream-oracle directories of the FLUX.3 "
     "real-checkpoint parity tests in imagegen/flux3/parity_tests.rs, "
     "documented in docs/image-generation.md", (
        "MLXCEL_TEST_FLUX3_DIR",
        "MLXCEL_FLUX3_ORACLE_DIR",
    )),
    ("test-only: checkpoint directory and upstream step-0 tensor file of the "
     "Bonsai real-checkpoint parity tests in imagegen/bonsai/parity_tests.rs", (
        "MLXCEL_TEST_BONSAI_DIR",
        "MLXCEL_TEST_BONSAI_STEP0",
    )),
    ("test-only: checkpoint directory and flash_loop.py reference logits of "
     "the ignored real-checkpoint tests in ace_music_loop_real_tests.rs", (
        "MLXCEL_ACE_MUSIC_LM_DIR",
        "MLXCEL_ACE_MUSIC_LM_REFERENCE",
        "MLXCEL_ACE_MUSIC_STAGES_REFERENCE",
    )),
    ("test-only: checkpoint directory of the ignored tests in "
     "src/musicgen/ace_music/real_tests.rs", (
        "MLXCEL_ACE_MUSIC_DIR",
    )),
    ("test-only: drafter directory of the ignored real-checkpoint tests in "
     "src/musicgen/ace_music/stages/drafted_real_tests.rs", (
        "MLXCEL_ACE_MUSIC_DRAFTER_DIR",
    )),
    ("test-only: reference run for the ignored parity test in "
     "src/musicgen/ace_music/streaming_real_tests.rs", (
        "MLXCEL_ACE_MUSIC_STREAM_REF",
    )),
    ("test-only: parameter of the embedding-LoRA real-checkpoint test in "
     "adapter_embedding_tests.rs", (
        "MLXCEL_TEST_EMBED_LORA_ADAPTER",
        "MLXCEL_TEST_EMBED_LORA_DUMP",
        "MLXCEL_TEST_EMBED_LORA_MODEL",
        "MLXCEL_TEST_EMBED_LORA_PATHS",
        "MLXCEL_TEST_EMBED_LORA_PROMPT",
        "MLXCEL_TEST_EMBED_LORA_TOLERANCE",
    )),
    ("test-only: checkpoint directory, mlx-whisper reference files and "
     "openai/whisper tokenizer.json of the Whisper real-checkpoint parity "
     "tests in models/whisper/real_tests.rs", (
        "MLXCEL_TEST_WHISPER_DIR",
        "MLXCEL_TEST_WHISPER_HF_TOKENIZER",
        "MLXCEL_TEST_WHISPER_REFERENCE",
        "MLXCEL_TEST_WHISPER_TOKENIZER_REFERENCE",
    )),
    ("test-only: input of the Qwen3-VL vision stage-dump test in "
     "qwen3_vl_stage_dump_tests.rs", (
        "MLXCEL_QWEN3_VL_STAGE_DUMP_DIR",
        "MLXCEL_QWEN3_VL_STAGE_DUMP_IMAGE",
        "MLXCEL_QWEN3_VL_STAGE_DUMP_MODEL",
    )),
    ("test-only: checkpoint path of the ignored Qwen4 ModelOpt NVFP4 "
     "released-pack test in qwen4_exp_modelopt_tests.rs", (
        "MLXCEL_QWEN4_NVFP4_MODEL",
    )),
    ("test-only: checkpoint, verify widths and repeats of the ignored Qwen4 "
     "verify-forward cost split in qwen4_exp_verify_profile_tests.rs", (
        "MLXCEL_QWEN4_PROFILE_MODEL",
        "MLXCEL_QWEN4_PROFILE_REPS",
        "MLXCEL_QWEN4_PROFILE_WIDTHS",
    )),
    ("test-only: checkpoint inputs of the opt-in SAM 3 BF16 parity and affine "
     "4-bit loader tests in real_tests.rs", (
        "MLXCEL_SAM3_4BIT_MODEL",
        "MLXCEL_SAM3_MODEL",
    )),
    ("test-only: checkpoints and oracle directories of the opt-in Z-Image "
     "parity tests (z_image/mod_tests.rs, prompt_tests.rs), documented in "
     "docs/image-generation.md, and the child-process output path of the "
     "chunked-attention test helper in imagegen/testing.rs", (
        "MLXCEL_IMAGEGEN_CHUNK_CHILD_OUT",
        "MLXCEL_Z_IMAGE_BASE",
        "MLXCEL_Z_IMAGE_ORACLE_DIR",
        "MLXCEL_Z_IMAGE_OUT",
        "MLXCEL_Z_IMAGE_TURBO",
    )),
    ("test-only: checkpoints and oracle directory of the opt-in ERNIE-Image "
     "parity tests (ernie_image/parity_tests.rs, text_encoder_tests.rs), "
     "documented in docs/image-generation.md", (
        "MLXCEL_ERNIE_IMAGE_BASE",
        "MLXCEL_ERNIE_IMAGE_ORACLE_DIR",
        "MLXCEL_ERNIE_IMAGE_OUT",
        "MLXCEL_ERNIE_IMAGE_TURBO",
    )),
    ("test-only: oracle directory of the opt-in Mage-Flow parity tests "
     "(mage_flow/conditioner_tests.rs, mod_tests.rs), documented in "
     "docs/image-generation.md", (
        "MLXCEL_MAGE_FLOW_ORACLE_DIR",
    )),
    ("test-only: oracle and output directories of the opt-in Qwen-Image "
     "parity tests (qwen_image/parity_tests.rs, text_encoder_tests.rs), "
     "documented in docs/image-generation.md", (
        "MLXCEL_QWEN_IMAGE_ORACLE_DIR",
        "MLXCEL_QWEN_IMAGE_OUT",
    )),
    ("test-only: oracle and output directories of the opt-in Ideogram 4 "
     "parity test (ideogram4/parity_tests.rs), documented in "
     "docs/image-generation.md", (
        "MLXCEL_IDEOGRAM4_ORACLE_DIR",
        "MLXCEL_IDEOGRAM4_OUT",
    )),
    ("test-only: oracle and output directories of the opt-in Ming-Image "
     "parity tests (ming_image/parity_tests.rs), documented in "
     "docs/image-generation.md", (
        "MLXCEL_MING_IMAGE_ORACLE_DIR",
        "MLXCEL_MING_IMAGE_OUT",
    )),
    ("test-only: oracle directory, checkpoint paths and output directory of "
     "the opt-in LLaDA-Image parity test (llada_image/parity_tests.rs), "
     "documented in docs/image-generation.md", (
        "MLXCEL_LLADA_IMAGE_ORACLE_DIR",
        "MLXCEL_LLADA_IMAGE_TURBO",
        "MLXCEL_LLADA_IMAGE_BASE",
        "MLXCEL_LLADA_IMAGE_OUT",
    )),
    ("fixture-authoring: pinned checkpoint, image, device or heartbeat of the "
     "Gemma3 and Molmo IREE reference gates (#869, #870), compiled for tests "
     "and xla-reference-diagnostics builds", (
        "MLXCEL_GEMMA3_FIXTURE",
        "MLXCEL_GEMMA3_IMAGE",
        "MLXCEL_GEMMA3_REVISION",
        "MLXCEL_MOLMO_FIXTURE",
        "MLXCEL_MOLMO_HEARTBEAT_SECS",
        "MLXCEL_MOLMO_IMAGE",
        "MLXCEL_MOLMO_IREE_DEVICE",
        "MLXCEL_MOLMO_REVISION",
    )),
    ("test-only: checkpoint, image and fresh output paths for the ignored "
     "SAM 3D Objects stage diagnostic in pipeline_diagnostics.rs", (
        "MLXCEL_SAM3D_OBJECTS_DIAGNOSTIC_DIR",
        "MLXCEL_SAM3D_OBJECTS_INPUT_DIR",
        "MLXCEL_SAM3D_OBJECTS_MODEL",
    )),
    ("test-only: output directory for the logits and block traces the "
     "opt-in Nemotron-Labs-Diffusion real-model test in "
     "models/nemotron_labs_diffusion/tests.rs writes", (
        "MLXCEL_NLD_DUMP_DIR",
    )),
    ("test-only: the float32 checkpoint copy and the float32 mlx-vlm "
     "reference (scripts/nld_oracle_trace.py --dtype f32) of the opt-in "
     "Nemotron-Labs-Diffusion end-to-end cross-check in "
     "models/nemotron_labs_diffusion/tests_real_followups.rs", (
        "MLXCEL_NLD_F32_MODEL",
        "MLXCEL_NLD_F32_REFERENCE",
    )),
    ("test-only: marks the child test process that run_pinned in "
     "server/batch/scheduler_step_inputs_tests.rs starts under the pinned "
     "paged-read plan; set by the test itself, never by an operator", (
        "MLXCEL_STEP_INPUTS_PINNED_CHILD",
    )),
    ("test-only: checkpoint, image or device input of an opt-in real-model "
     "test in a *_tests.rs or tests.rs module", (
        "MLXCEL_BUDGET_TEST_MODEL",
        "MLXCEL_FLOOR_MODEL",
        "MLXCEL_GEMMA3_MODEL",
        "MLXCEL_LLAMA3_MODEL",
        "MLXCEL_NLD_MODEL",
        "MLXCEL_QWEN3_MODEL",
        "MLXCEL_DECODE_GRAPHS_MODEL",
        "MLXCEL_DECODE_GRAPHS_FP8",
        "MLXCEL_STEP_INPUTS_MODEL",
        "MLXCEL_STEP_INPUTS_FP8",
        "MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER",
        "MLXCEL_TEST_GRANITE_VISION_DIR",
        "MLXCEL_TEST_INDIC_LAYOUT_DIR",
        "MLXCEL_TEST_JAGLE_VL_DIR",
        "MLXCEL_TEST_LLMJP_4VL_9B_DIR",
        "MLXCEL_TEST_MOLMO_IMAGE",
        "MLXCEL_TEST_MOLMO_IREE_DEVICE",
        "MLXCEL_TEST_MOLMO_MODEL",
        "MLXCEL_TEST_OLMOE_DIR",
        "MLXCEL_TEST_QWEN25VL_MLX_DIR",
        "MLXCEL_TEST_QWEN25VL_RAW_DIR",
        "MLXCEL_TEST_QWEN35_MTP_DRAFTER",
    )),
)


def build_allowlist(
    groups: tuple[tuple[str, tuple[str, ...]], ...],
) -> dict[str, str]:
    allowlist: dict[str, str] = {}
    for reason, names in groups:
        for name in names:
            if name in allowlist:
                raise ValueError(f"{name} is allowlisted twice")
            allowlist[name] = reason
    return allowlist


ALLOWLIST = build_allowlist(_ALLOWLIST_GROUPS)


def repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def rust_files(src: pathlib.Path) -> list[pathlib.Path]:
    found = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames.sort()
        found.extend(
            pathlib.Path(dirpath) / name
            for name in sorted(filenames)
            if name.endswith(".rs")
        )
    return found


def src_names(root: pathlib.Path) -> tuple[dict[str, list[str]], int]:
    """Each name found under src, with its `path:line` locations."""
    names: dict[str, list[str]] = {}
    files = rust_files(root / SRC_DIR)
    for path in files:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in SRC_NAME_RE.finditer(line):
                names.setdefault(match.group(1), []).append(f"{rel}:{lineno}")
    return names, len(files)


def doc_names(text: str) -> set[str]:
    return set(DOC_NAME_RE.findall(text))


def check(
    root: pathlib.Path, allowlist: dict[str, str]
) -> tuple[list[str], list[str], str]:
    """Return (undocumented failures, allowlist failures, counts line)."""
    read, scanned = src_names(root)
    documented = doc_names((root / DOC_PAGE).read_text(errors="replace"))

    undocumented = []
    for name in sorted(set(read) - documented - set(allowlist)):
        locations = read[name]
        shown = ", ".join(locations[:MAX_LOCATIONS])
        more = len(locations) - MAX_LOCATIONS
        if more > 0:
            shown += f" (+{more} more)"
        undocumented.append(f"{name}: in {shown}")

    stale = []
    if not read:
        stale.append(
            f"no MLXCEL_* string literal found in {scanned} *.rs files under "
            f"{SRC_DIR}/, so the check would pass over nothing"
        )
    for name in sorted(allowlist):
        if name not in read:
            stale.append(
                f"{name}: allowlisted but no longer in {SRC_DIR}/. Remove the "
                "ALLOWLIST entry."
            )
        elif name in documented:
            stale.append(
                f"{name}: allowlisted and also on {DOC_PAGE}. Keep one: drop "
                "the ALLOWLIST entry if the name is operator-facing, or the "
                "page's mention if it is internal."
            )

    counts = (
        f"{len(read)} MLXCEL_* names in {scanned} *.rs files under {SRC_DIR}/, "
        f"{len(set(read) & documented)} documented on "
        f"{DOC_PAGE}, {len(allowlist)} allowlisted"
    )
    return undocumented, stale, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=repo_root(),
        help="tree to check (default: this repository)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    for required in (root / SRC_DIR, root / DOC_PAGE):
        if not required.exists():
            print(f"env-var-docs: FAIL\n  {required} does not exist")
            return 1

    undocumented, stale, counts = check(root, ALLOWLIST)
    if undocumented or stale:
        print("env-var-docs: FAIL")
        print(f"  {counts}.")
        if undocumented:
            print()
            print(f"Read in {SRC_DIR}/ but not on {DOC_PAGE}:")
            for failure in undocumented:
                print(f"  {failure}")
            print()
            print(
                "For each name, either:\n"
                f"  1. document it on {DOC_PAGE}, in the section that fits\n"
                "     (values, default, effect, which component reads it), or\n"
                "  2. if it is test-only, fixture-authoring, build-internal or an\n"
                "     internal diagnostic that operators should never set, add it\n"
                "     to ALLOWLIST in scripts/ci/check_env_var_docs.py with a\n"
                "     one-line reason. See issue #1140."
            )
        if stale:
            print()
            print("ALLOWLIST is out of date:")
            for failure in stale:
                print(f"  {failure}")
        return 1

    print(f"env-var-docs: OK, {counts}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
