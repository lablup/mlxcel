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
"""Reference traces of Nemotron-Labs-Diffusion's samplers, `ar_weight` mixing
and self-speculative decoding, computed by mlx-vlm (#3792).

Writes `src/models/nemotron_labs_diffusion/testdata/mlx_vlm_reference_followups.json`,
the fixture the ignored `real_model_followups_*` tests replay. It reuses the
four prompts and `prompt_ids` of `mlx_vlm_reference.json` (PR #3759) and calls
`model.language_model.generate_blocks` directly with the arguments
`mlx_vlm.generate` passes, because mlx-vlm's CLI exposes neither the NLD
samplers, `ar_weight`, nor the self-speculative mode.

Runs per prompt: `fixed` (`num_to_transfer` 1 and 4), `confidence_threshold_ref`,
`confidence_threshold_bound`, `cumulative_error`, `native` with `ar_weight=0.5`,
and `linear_speculative`. Before any of them the script re-runs the default
`native` sampler and requires the tokens recorded in `mlx_vlm_reference.json`,
so an environment that differs from the one PR #3759 used fails instead of
producing a fixture that proves nothing (bf16 only; `--dtype f32` has no
recorded tokens). That environment has `MLX_ENABLE_TF32=0`, which the script
sets: MLX's CUDA backend otherwise rounds the f32 eager-attention matmul to
TF32, and the default run then leaves the recorded tokens.

The diffusion runs come first and the LoRA is loaded only for the last run:
`load_linear_spec_lora` wraps every `o_proj`, which also turns off the
reference's small-row matmul path for it and so changes bf16 rounding.

Fixture schema:

    {source, checkpoint, dtype, kwargs, cases: [{prompt, prompt_ids, runs: [
        {kind: "sampler" | "ar_weight" | "linear_spec", params, tokens,
         first_token, first_margin, trace, stats}]}]}

A diffusion `trace` holds the `diff_trace` events of `mlx_vlm_reference.json`
(`denoise`: the canvas fed to a denoising forward, with the token and
confidence of each masked position in position order, and `near_ties`, the
`[row, margin]` pairs whose top-1/top-2 logit margin is at most 0.5; `commit`:
the finished canvas committed to the cache, with the head's `next` token and,
at a near-tie, its `next_margin`) plus `block_end`, the finished canvas of the
last block, which is not committed. A linear-spec `trace` has one event per
round: `{window, draft_canvas, draft_near_ties, verify_tokens,
verify_near_ties, accepted}`; `draft_canvas` is the block the verify forward
reads (the opening token followed by the draft).

Usage:
    nld_oracle_trace.py MODEL_DIR [--reference FIXTURE] [--out FIXTURE]
        [--dtype bf16|f32] [--gen-length 96]

`--dtype f32` casts the model to float32 before the LoRA is loaded, for the
end-to-end cross-check against mlxcel on a float32 copy of the checkpoint.

Needs `mlx` and `mlx-vlm` 0.8.1 (`mlx_vlm.models.nemotron_labs_diffusion`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TESTDATA = REPO / "src/models/nemotron_labs_diffusion/testdata"

# What `mlx_vlm.generate` passes for this family (generate/diffusion.py), with
# the published checkpoint's config defaults.
BASE_KWARGS = {
    "temperature": 0.0,
    "block_length": 32,
    "steps": 32,
    "threshold": 0.9,
    "min_threshold": 0.45,
    "eos_early_stop": True,
    "top_p": None,
    "top_k": None,
}

RUNS = [
    ("sampler", {"sampler": "fixed", "num_to_transfer": 1}),
    ("sampler", {"sampler": "fixed", "num_to_transfer": 4}),
    ("sampler", {"sampler": "confidence_threshold_ref"}),
    ("sampler", {"sampler": "confidence_threshold_bound"}),
    ("sampler", {"sampler": "cumulative_error"}),
    ("ar_weight", {"sampler": "native", "ar_weight": 0.5}),
    ("linear_spec", {"generation_mode": "linear_speculative"}),
]


class OracleError(RuntimeError):
    """A precondition of the trace does not hold."""


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class Recorder:
    """Records every encoder forward and head sample of one generation.

    The encoder's `__call__` and the language model's `_sample_from_hidden`
    are patched on their classes (Python ignores an instance `__call__`).
    Each sample is paired with the forward that produced its hidden states.
    """

    def __init__(self, language, mx):
        self.language = language
        self.mx = mx
        self.calls: list[dict] = []
        self.block_ends: list[list[int]] = []
        self.active = False

    def install(self, module) -> None:
        recorder = self
        encoder_cls = type(self.language.model)
        language_cls = type(self.language)
        encoder_call = encoder_cls.__call__
        sample = language_cls._sample_from_hidden
        first_index = module._first_token_index

        def traced_call(self, inputs, *args, **kwargs):
            if recorder.active:
                recorder.calls.append(
                    {
                        "ids": inputs[0].tolist(),
                        "append": bool(kwargs.get("use_cache", True)),
                        "causal": bool(kwargs.get("use_causal_mask", False)),
                        "samples": [],
                    }
                )
            return encoder_call(self, inputs, *args, **kwargs)

        def traced_sample(self, hidden_states, *args, **kwargs):
            out = sample(self, hidden_states, *args, **kwargs)
            if recorder.active:
                recorder.record_sample(hidden_states, out)
            return out

        def traced_first_index(tokens, token_ids):
            if recorder.active:
                recorder.block_ends.append(tokens.tolist())
            return first_index(tokens, token_ids)

        encoder_cls.__call__ = traced_call
        language_cls._sample_from_hidden = traced_sample
        module._first_token_index = traced_first_index

    def record_sample(self, hidden_states, out) -> None:
        mx = self.mx
        tokens, probs = out if isinstance(out, tuple) else (out, None)
        logits = self.language._project_hidden(hidden_states).astype(mx.float32)
        top2 = mx.sort(logits, axis=-1)[..., -2:]
        margins = top2[..., 1] - top2[..., 0]
        mx.eval(tokens, margins)
        self.calls[-1]["samples"].append(
            {
                "tokens": tokens[0].tolist(),
                "confidence": (
                    None
                    if probs is None
                    else [round(float(v), 6) for v in probs[0].astype(mx.float32).tolist()]
                ),
                "near_ties": near_ties(margins[0].tolist()),
            }
        )

    def start(self) -> None:
        self.calls = []
        self.block_ends = []
        self.active = True

    def stop(self) -> None:
        self.active = False


# Margins above this are not recorded: the tests allow a different token only
# at a top-1/top-2 logit margin of at most 0.25.
NEAR_TIE = 0.5


def near_ties(margins: list[float]) -> list[list]:
    """`[row, margin]` for every row whose top-1/top-2 logit margin is small."""
    return [[i, round(float(m), 4)] for i, m in enumerate(margins) if m <= NEAR_TIE]


def head(call: dict) -> tuple[int, float | None]:
    """The token the head sampled after an appending forward, and its margin
    when that is a near-tie."""
    sample = call["samples"][-1]
    last = len(sample["tokens"]) - 1
    margin = next((m for i, m in sample["near_ties"] if i == last), None)
    return sample["tokens"][-1], margin


def diffusion_trace(
    calls: list[dict], block_ends: list[list[int]]
) -> tuple[list[dict], int, float | None]:
    if not calls or not calls[0]["append"]:
        raise OracleError("the first forward of a diffusion run is not the prefill")
    first_token, first_margin = head(calls[0])
    events: list[dict] = []
    block = 0
    for call in calls[1:]:
        if call["append"]:
            token, margin = head(call)
            if call["ids"] != block_ends[block]:
                raise OracleError("a committed canvas is not the finished block")
            events.append(
                {
                    "kind": "commit",
                    "block": block,
                    "canvas": call["ids"],
                    "next": token,
                    "next_margin": margin,
                }
            )
            block += 1
        elif call["causal"]:
            # The `ar_weight` causal forward over the same canvas; its hidden
            # states are mixed into the bidirectional ones before sampling.
            if events[-1]["kind"] != "denoise" or events[-1]["canvas"] != call["ids"]:
                raise OracleError("a causal read-only forward does not follow its denoise step")
            events[-1]["mixed"] = True
            # The sample is recorded against the latest forward.
            events[-1]["_sample_from"] = call
        else:
            events.append({"kind": "denoise", "block": block, "canvas": call["ids"], "_call": call})
    if len(block_ends) != block + 1:
        raise OracleError(f"{len(block_ends)} finished blocks recorded, expected {block + 1}")
    events.append({"kind": "block_end", "block": block, "canvas": block_ends[block]})
    for event in events:
        if event["kind"] != "denoise":
            continue
        call = event.pop("_sample_from", None) or event["_call"]
        event.pop("_call")
        if len(call["samples"]) != 1:
            raise OracleError("a denoising step did not sample exactly once")
        event.update(call["samples"][0])
    return events, first_token, first_margin


def linear_spec_trace(calls: list[dict], mask_id: int) -> tuple[list[dict], int, float | None]:
    first_token, first_margin = head(calls[0])
    rounds: list[dict] = []
    index = 1
    while index < len(calls):
        draft = None
        if not calls[index]["append"]:
            draft = calls[index]
            index += 1
        verify = calls[index]
        index += 1
        if not verify["append"] or not verify["causal"]:
            raise OracleError("a linear-spec round does not end in a causal appending forward")
        canvas = verify["ids"]
        ar = verify["samples"][0]["tokens"]
        accepted = 1
        for i in range(len(canvas) - 1):
            if ar[i] != canvas[i + 1]:
                break
            accepted += 1
        event = {
            "window": len(canvas),
            "draft_canvas": canvas,
            "draft_near_ties": None if draft is None else draft["samples"][0]["near_ties"],
            "verify_tokens": ar,
            "verify_near_ties": verify["samples"][0]["near_ties"],
            "accepted": accepted,
        }
        if draft is not None and draft["ids"][1:] != [mask_id] * (len(canvas) - 1):
            raise OracleError("a draft canvas is not the opening token followed by masks")
        rounds.append(event)
    return rounds, first_token, first_margin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--reference", type=Path, default=TESTDATA / "mlx_vlm_reference.json")
    parser.add_argument("--out", type=Path, default=TESTDATA / "mlx_vlm_reference_followups.json")
    parser.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    parser.add_argument("--gen-length", type=int, default=96)
    args = parser.parse_args()

    # MLX's CUDA backend rounds f32 matmuls to TF32 unless told otherwise, and
    # the `native` sampler's eager attention is an f32 matmul. PR #3759's
    # fixture was recorded with TF32 off; with it on, the default run splits
    # from that fixture after 58, 8 and 10 tokens on prompts 2 to 4.
    if os.environ.setdefault("MLX_ENABLE_TF32", "0") != "0":
        log("error: MLX_ENABLE_TF32 must be 0 (or unset) for the reference trace")
        return 1

    import mlx.core as mx
    import mlx_vlm
    from mlx_vlm.models.nemotron_labs_diffusion import language as nld_language
    from mlx_vlm.utils import load_model

    reference = json.loads(args.reference.read_text())
    started = time.perf_counter()
    # The model only: the processor would ask to run the checkpoint's custom code.
    model = load_model(args.model_dir)
    if args.dtype == "f32":
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())
    language = model.language_model
    mask_id = int(language.config.mask_token_id)
    elapsed = time.perf_counter() - started
    log(f"loaded {args.model_dir} with mlx-vlm {mlx_vlm.__version__} in {elapsed:.0f}s")

    recorder = Recorder(language, mx)
    recorder.install(nld_language)

    def generate(prompt_ids: list[int], extra: dict) -> tuple[list[int], dict]:
        stats: dict = {}
        recorder.start()
        try:
            out = language.generate(
                mx.array([prompt_ids]),
                gen_length=args.gen_length,
                stats=stats,
                **BASE_KWARGS,
                **extra,
            )
            mx.eval(out)
        finally:
            recorder.stop()
        scalars = {k: v for k, v in stats.items() if isinstance(v, (int, float, str))}
        return out[0].tolist(), scalars

    try:
        cases = [
            {"prompt": c["prompt"], "prompt_ids": c["prompt_ids"], "runs": []}
            for c in reference["cases"]
        ]
        for kind, params in RUNS:
            if kind == "linear_spec":
                if not language.load_linear_spec_lora(args.model_dir / "linear_spec_lora"):
                    raise OracleError("load_linear_spec_lora returned False (adapter missing)")
            for index, case in enumerate(cases):
                if kind != "linear_spec" and not case["runs"] and args.dtype == "bf16":
                    tokens, _ = generate(case["prompt_ids"], {})
                    recorded = reference["cases"][index]
                    same_budget = args.gen_length == recorded["diff_max_tokens"]
                    if same_budget and tokens != recorded["diff_tokens"]:
                        raise OracleError(
                            f"prompt {index}: the default native run does not reproduce "
                            f"{args.reference.name} (this is not the PR #3759 oracle environment)"
                        )
                tokens, stats = generate(case["prompt_ids"], params)
                if kind == "linear_spec":
                    trace, first_token, first_margin = linear_spec_trace(recorder.calls, mask_id)
                else:
                    trace, first_token, first_margin = diffusion_trace(
                        recorder.calls, recorder.block_ends
                    )
                case["runs"].append(
                    {
                        "kind": kind,
                        "params": params,
                        "tokens": tokens,
                        "first_token": first_token,
                        "first_margin": first_margin,
                        "trace": trace,
                        "stats": stats,
                    }
                )
                steps = sum(1 for e in trace if e.get("kind") == "denoise") or len(trace)
                log(f"prompt {index} {kind} {params}: {len(tokens)} tokens, {steps} steps/rounds")
    except OracleError as err:
        log(f"error: {err}")
        return 1

    prefix = "" if args.dtype == "bf16" else "float32 cast of "
    fixture = {
        "source": (
            f"mlx-vlm {mlx_vlm.__version__} models/nemotron_labs_diffusion generate_blocks, "
            f"MLX {mx.__version__}, device {mx.default_device()}, MLX_ENABLE_TF32=0; "
            "scripts/nld_oracle_trace.py"
        ),
        "checkpoint": prefix + reference["checkpoint"],
        "dtype": args.dtype,
        "kwargs": {**BASE_KWARGS, "gen_length": args.gen_length},
        "cases": cases,
    }
    args.out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    log(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
