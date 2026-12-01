#!/usr/bin/env python3
"""FP32 oracle for the gated delta-rule probe (epic #564, issue #3352).

Writes seeded inputs for `examples/xla_ssm_probe.rs --kernel delta`, or checks
the probe's outputs against the Transformers reference in fp32:

* scalar gate (Qwen3-Next / Qwen3.5 GatedDeltaNet): the prompt form uses
  `torch_chunk_gated_delta_rule` and is cross-checked against
  `torch_recurrent_gated_delta_rule`; a decode step uses the recurrent form.
* per-channel gate (Kimi-Linear KDA): Transformers has no per-channel chunk
  reference, so this file's naive fp32 recurrence (the same recurrence
  `torch_recurrent_gated_delta_rule` implements, with `g [.., Hv, Dk]`) is the
  reference for both forms.

The probe consumes one row per step: `q/k [rows,Hv,Dk]`, `v [rows,Hv,Dv]`,
`g [rows,Hv]` or `[rows,Hv,Dk]`, `beta [rows,Hv]`, and the state
(`[Hv,Dk,Dv]` for a prefill, `[rows,Hv,Dk,Dv]` for a decode batch). The
references run on `[B,T,Hv,*]`, so decode is `B=rows, T=1` and prefill is
`B=1, T=rows`; this file squeezes that axis back out for comparison.

Usage:
    python delta_oracle.py --emit-inputs DIR --gate scalar --mode prefill \
        --capacity 256 --real-len 100 --dims tiny --seed 7
    python delta_oracle.py --check RESULT_DIR [--inputs DIR]
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

TOLERANCE = 5e-5
DIMS = {
    # Hk, Hv, Dk, Dv, conv_kernel
    "tiny": (2, 4, 8, 8, 4),
    "kda": (4, 4, 16, 16, 4),
    # Kimi-Linear's published 48B-A3B KDA geometry (num_heads 32, head_dim 128),
    # for the per-channel transient measurement in `delta_lowering_measure.py`.
    "kimi_prod": (32, 32, 128, 128, 4),
}


def l2norm(x, eps=1e-6):
    inv = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)
    return x * inv


def prepare(q, k, dk, use_l2norm):
    if use_l2norm:
        q = l2norm(q)
        k = l2norm(k)
    return q * (1.0 / math.sqrt(dk)), k


def naive_recurrent(q, k, v, g, beta, s0, dk, use_l2norm):
    """The reference recurrence, `g` either `[B,T,Hv]` or `[B,T,Hv,Dk]`."""
    q, k = prepare(q, k, dk, use_l2norm)
    b, t, hv, _ = q.shape
    dv = v.shape[-1]
    state = s0.clone().float()
    out = torch.zeros(b, t, hv, dv, dtype=torch.float32)
    per_channel = g.dim() == 4
    for i in range(t):
        decay = torch.exp(g[:, i])
        if per_channel:
            state = state * decay.unsqueeze(-1)
        else:
            state = state * decay.unsqueeze(-1).unsqueeze(-1)
        kv = (state * k[:, i].unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, i] - kv) * beta[:, i].unsqueeze(-1)
        state = state + k[:, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, i] = (state * q[:, i].unsqueeze(-1)).sum(dim=-2)
    return out, state


def hf_chunked(q, k, v, g, beta, s0, chunk, use_l2norm):
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        torch_chunk_gated_delta_rule,
    )

    out, state = torch_chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        chunk_size=chunk,
        initial_state=s0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_l2norm,
    )
    return out, state


def hf_recurrent(q, k, v, g, beta, s0, use_l2norm):
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        torch_recurrent_gated_delta_rule,
    )

    out, state = torch_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial_state=s0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_l2norm,
    )
    return out, state


def squeeze_step(x, mode):
    """`[B,T,..] -> [rows,..]`: decode is `B=rows,T=1`, prefill `B=1,T=rows`."""
    return x[:, 0] if mode == "decode" else x[0]


def references(meta, q, k, v, g, beta, s0):
    """Every reference the probe must match, `{name: (o, s)}` in probe shapes."""
    gate = meta["gate"]
    mode = meta["mode"]
    dk = meta["head_k_dim"]
    use_l2norm = meta["use_qk_l2norm"]
    if mode == "prefill" and gate == "scalar":
        refs = {
            "hf-chunked": hf_chunked(q, k, v, g, beta, s0, meta["chunk"], use_l2norm),
            "hf-recurrent": hf_recurrent(q, k, v, g, beta, s0, use_l2norm),
        }
    elif mode == "decode" and gate == "scalar":
        refs = {"hf-recurrent": hf_recurrent(q, k, v, g, beta, s0, use_l2norm)}
    else:
        # Per-channel gate: both forms use the naive recurrence.
        refs = {"naive-recurrent": naive_recurrent(q, k, v, g, beta, s0, dk, use_l2norm)}
    return {
        name: (
            squeeze_step(out, mode),
            state if mode == "decode" else state[0],
        )
        for name, (out, state) in refs.items()
    }


def to_reference(meta, q, k, v, g, beta, s0):
    """Probe-shape tensors -> the `[B,T,Hv,..]` reference layout."""
    if meta["mode"] == "decode":
        return [x.unsqueeze(1) for x in (q, k, v, g, beta)] + [s0]
    return [x.unsqueeze(0) for x in (q, k, v, g, beta, s0)]


def emit(args):
    hk, hv, dk, dv, conv_kernel = DIMS[args.dims]
    torch.manual_seed(args.seed)
    decode = args.mode == "decode"
    rows = args.batch if decode else args.capacity
    real_len = 1 if decode else args.real_len
    if real_len > rows:
        raise SystemExit(f"real_len={real_len} exceeds capacity={rows}")

    # Reference layout [B,T,Hv,*]: a decode step is B=rows, T=1.
    b, t = (rows, 1) if decode else (1, rows)
    q = torch.randn(b, t, hv, dk)
    k = torch.randn(b, t, hv, dk)
    v = torch.randn(b, t, hv, dv)
    beta = torch.sigmoid(torch.randn(b, t, hv))
    s0 = torch.randn(b, hv, dk, dv) * 0.1
    if args.gate == "scalar":
        g = -torch.rand(b, t, hv) * 0.5
    else:
        g = -torch.rand(b, t, hv, dk) * 0.2

    # Padded rows are inert: g = 0 (no decay), beta = 0 (no update), and zero
    # activations. The emitter applies the same mask from real_len.
    if not decode and real_len < rows:
        q[:, real_len:] = 0
        k[:, real_len:] = 0
        v[:, real_len:] = 0
        beta[:, real_len:] = 0
        g[:, real_len:] = 0

    meta = {
        "kernel": "delta",
        "gate": args.gate,
        "n_k_heads": hk,
        "n_v_heads": hv,
        "head_k_dim": dk,
        "head_v_dim": dv,
        "use_qk_l2norm": not args.no_l2norm,
        "chunk": args.chunk,
        "rows": rows,
        "real_len": real_len,
        "mode": args.mode,
        "seed": args.seed,
        "conv_kernel": conv_kernel,
        "dims": args.dims,
    }
    os.makedirs(args.emit_inputs, exist_ok=True)
    tensors = {
        "q": squeeze_step(q, args.mode),
        "k": squeeze_step(k, args.mode),
        "v": squeeze_step(v, args.mode),
        "g": squeeze_step(g, args.mode),
        "beta": squeeze_step(beta, args.mode),
        # The state has no time axis: decode keeps its batch axis, prefill is
        # single-sequence.
        "s0": s0 if decode else s0[0],
    }
    for name, value in tensors.items():
        np.save(os.path.join(args.emit_inputs, f"{name}.npy"), value.numpy().astype(np.float32))
    for name, (out, state) in references(meta, q, k, v, g, beta, s0).items():
        np.save(
            os.path.join(args.emit_inputs, f"reference_{name}_o.npy"),
            out.numpy().astype(np.float32),
        )
        np.save(
            os.path.join(args.emit_inputs, f"reference_{name}_s.npy"),
            state.numpy().astype(np.float32),
        )
    with open(os.path.join(args.emit_inputs, "meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    print(f"delta oracle: wrote {args.emit_inputs} ({args.gate}, {args.mode}, rows={rows})")


def load_probe_inputs(inputs):
    names = ["q", "k", "v", "g", "beta", "s0"]
    return [
        torch.from_numpy(np.load(os.path.join(inputs, f"{name}.npy"))).float()
        for name in names
    ]


def check(args):
    inputs = args.inputs or os.path.join(args.check, "inputs")
    with open(os.path.join(inputs, "meta.json")) as handle:
        meta = json.load(handle)
    probe = load_probe_inputs(inputs)
    refs = references(meta, *to_reference(meta, *probe))
    actual_o = np.load(os.path.join(args.check, "o.npy")).astype(np.float32)
    actual_s = np.load(os.path.join(args.check, "s.npy")).astype(np.float32)
    report = {
        "gate": meta["gate"],
        "mode": meta["mode"],
        "rows": meta["rows"],
        "real_len": meta["real_len"],
        "tolerance": args.tolerance,
        "references": {},
    }
    worst = 0.0
    for name, (want_o, want_s) in refs.items():
        want_o = want_o.numpy().astype(np.float32)
        want_s = want_s.numpy().astype(np.float32)
        o_err = float(np.max(np.abs(actual_o - want_o))) if actual_o.size else 0.0
        s_err = float(np.max(np.abs(actual_s - want_s))) if actual_s.size else 0.0
        report["references"][name] = {"o_max_abs": o_err, "s_max_abs": s_err}
        worst = max(worst, o_err, s_err)
    report["worst_max_abs"] = worst
    report["pass"] = worst <= args.tolerance
    text = json.dumps(report, indent=2)
    if args.json:
        with open(args.json, "w") as handle:
            handle.write(text)
    print(text)
    return 0 if report["pass"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-inputs", metavar="DIR")
    parser.add_argument("--check", metavar="DIR")
    parser.add_argument("--inputs", metavar="DIR")
    parser.add_argument("--json", metavar="FILE")
    parser.add_argument("--gate", choices=["scalar", "per_channel"], default="scalar")
    parser.add_argument("--mode", choices=["decode", "prefill"], default="prefill")
    parser.add_argument("--dims", choices=sorted(DIMS), default="tiny")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--real-len", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-l2norm", action="store_true")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float32)
    if args.emit_inputs:
        emit(args)
        return 0
    if args.check:
        return check(args)
    parser.error("one of --emit-inputs or --check is required")


if __name__ == "__main__":
    sys.exit(main())
