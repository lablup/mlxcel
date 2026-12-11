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
"""Teacher-forced logit trace of a GLM-5 Next checkpoint, computed by mlx-vlm.

The reference arm for `examples/logit_trace.rs` on GLM-5 Next (GLM-5.3-Flash,
#2403), which mlx-vlm implements (`mlx_vlm/models/glm5_next`) and mlx-lm does
not. It runs the chunk plan `scripts/mlx_lm_logit_trace.py` runs and writes the
same TSV, so `scripts/compare_logit_traces.py` reads the pair unmodified.

`--no-gate-lower-bound` is the negative arm: every KDA layer drops its
`gate_lower_bound` clamp (the safe gate), which upstream applies. A comparison
that cannot tell this arm from the real model has not measured the KDA layers.

Usage:
    glm5_next_oracle_trace.py MODEL_DIR TEXT_FILE [CHUNK_TOKENS=256] [MAX_CHUNKS=4]
        [TOPK=8] [PREFILL=0] [--no-gate-lower-bound] [--no-prefix-sharing] > reference.tsv

Needs `mlx`, `mlx-vlm` (any build with `mlx_vlm.models.glm5_next`, for example
the vendored `references/mlx-vlm` on `PYTHONPATH`), `tokenizers` and `numpy`.
Do not run it beside an mlxcel process on the same checkpoint: the 4-bit
conversion is 204 GB.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from laguna_oracle_trace import (  # noqa: E402
    OracleError,
    load_tokenizer,
    plan_chunks,
    plan_forwards,
    usize_arg,
)
from mlx_lm_logit_trace import trace  # noqa: E402


def fused_quantization_view(model_dir: Path, scratch: Path) -> Path:
    """Return a directory mlx-vlm can load the published conversion from.

    mlx-vlm's sanitize fuses `gate_proj` and `up_proj` into `gate_up_proj`,
    but the published `quantization` block lists the two halves only (6 bits
    for the shared experts, 4 for the dense MLP), so the fused module falls
    back to the default 4 bits and `load_weights` rejects the 6-bit tensor.
    When that is the case, mirror each `gate_proj` entry onto `gate_up_proj`
    in a symlinked copy of the directory. The weights are untouched.
    """
    import json

    config = json.loads((model_dir / "config.json").read_text())
    added = {}
    for block in ("quantization", "quantization_config"):
        quant = config.get(block)
        if not isinstance(quant, dict):
            continue
        for key, value in list(quant.items()):
            if key.endswith(".gate_proj") and isinstance(value, dict):
                fused = key[: -len("gate_proj")] + "gate_up_proj"
                if fused not in quant:
                    quant[fused] = value
                    added[fused] = value
    if not added:
        return model_dir
    scratch.mkdir(parents=True, exist_ok=True)
    for entry in model_dir.iterdir():
        target = scratch / entry.name
        if entry.name != "config.json" and not target.exists():
            target.symlink_to(entry.resolve())
    (scratch / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"mirrored {len(added)} gate_proj quantization entries onto gate_up_proj in {scratch}",
        file=sys.stderr,
        flush=True,
    )
    return scratch


def drop_gate_lower_bound(language) -> int:
    """Clear `lower_bound` on every KDA layer; return how many were cleared."""
    cleared = 0
    for layer in language.model.layers:
        attn = layer.self_attn
        if getattr(attn, "lower_bound", None) is not None:
            attn.lower_bound = None
            cleared += 1
    return cleared


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("model_dir")
    ap.add_argument("text_file")
    ap.add_argument("chunk_tokens", nargs="?")
    ap.add_argument("max_chunks", nargs="?")
    ap.add_argument("topk", nargs="?")
    ap.add_argument("prefill", nargs="?")
    ap.add_argument(
        "--no-gate-lower-bound",
        action="store_true",
        help="negative arm that removes the KDA safe-gate lower bound",
    )
    ap.add_argument(
        "--no-prefix-sharing",
        action="store_true",
        help="one forward per chunk, to check how closely a shared forward agrees with it",
    )
    args = ap.parse_args(argv)

    chunk_tokens = usize_arg(args.chunk_tokens, 256)
    max_chunks = usize_arg(args.max_chunks, 4)
    topk = usize_arg(args.topk, 8)
    prefill = usize_arg(args.prefill, 0)

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    try:
        import mlx.core as mx
        import mlx_vlm
        import tokenizers
        from mlx_vlm.utils import load_model
    except ModuleNotFoundError as err:
        log(f"error: {err.name} is not installed here; run this with a Python that has mlx-vlm")
        return 1

    try:
        if chunk_tokens == 0 or topk == 0:
            raise OracleError("CHUNK_TOKENS and TOPK must be positive")
        model_dir = Path(args.model_dir)
        text = Path(args.text_file).read_bytes().decode("utf-8")
        tokenizer = load_tokenizer(model_dir)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        bos_prefix = tokenizer.encode("", add_special_tokens=True).ids[:1]
        chunks = plan_chunks(ids, bos_prefix, chunk_tokens, max_chunks, prefill)
        groups = plan_forwards(chunks, share_prefixes=not args.no_prefix_sharing)

        started = time.perf_counter()
        import tempfile

        view = fused_quantization_view(
            model_dir, Path(tempfile.mkdtemp(prefix="glm5_next_oracle_")) / model_dir.name
        )
        model = load_model(view)
        language = model.language_model
        cleared = drop_gate_lower_bound(language) if args.no_gate_lower_bound else 0
        if args.no_gate_lower_bound and cleared == 0:
            raise OracleError("--no-gate-lower-bound found no KDA layer with a lower bound")
        log(
            f"loaded {model_dir} with mlx-vlm {mlx_vlm.__version__} in "
            f"{time.perf_counter() - started:.0f}s; no_gate_lower_bound="
            f"{args.no_gate_lower_bound} ({cleared} layers cleared)"
        )
        results = trace(lambda inputs: language(inputs).logits, groups, topk, log)
        for chunk in chunks:
            if not all(math.isfinite(v) for v in results[chunk.index][0]):
                raise OracleError(f"chunk {chunk.index} produced a non-finite NLL")
    except OracleError as err:
        log(f"error: {err}")
        return 1

    out = sys.stdout
    out.write(f"# model\t{args.model_dir}\n")
    arm = "mlx-vlm-no-gate-lower-bound" if args.no_gate_lower_bound else "mlx-vlm"
    out.write(
        f"# oracle\t{arm}\t{mlx_vlm.__version__}\tmlx\t{mx.__version__}"
        f"\ttokenizers\t{tokenizers.__version__}\n"
    )
    out.write(f"# device\t{mx.default_device()}\n")
    out.write(f"# corpus\t{args.text_file}\ttokens\t{len(ids)}\n")
    out.write(
        f"# chunks\t{len(chunks)}\tchunk_tokens\t{chunk_tokens}\ttopk\t{topk}\tprefill\t{prefill}\n"
    )
    sharing = str(not args.no_prefix_sharing).lower()
    out.write(f"# forwards\t{len(groups)}\tprefix_sharing\t{sharing}\n")
    out.write("# columns\tchunk\tpos\ttarget\tnll\ttop_ids\ttop_logits\n")
    bos_anchor = ",".join(str(t) for t in bos_prefix) or "none"
    out.write(f"# bos_anchor\t{bos_anchor}\tchunks\t{'all' if bos_prefix else 'none'}\n")
    for chunk in chunks:
        nll, top_ids, top_logits = results[chunk.index]
        for j, target in enumerate(chunk.targets):
            ids_s = ",".join(str(i) for i in top_ids[j])
            lg_s = ",".join(f"{v:.6f}" for v in top_logits[j])
            out.write(f"{chunk.index}\t{j}\t{target}\t{nll[j]:.6f}\t{ids_s}\t{lg_s}\n")
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
