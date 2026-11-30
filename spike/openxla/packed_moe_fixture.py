"""Generate a tiny MLX 4-bit MoE fixture for the packed expert bank (issue #3585).

The packed expert path only runs on an MLX affine-quantized MoE checkpoint, and
the existing tiny MoE fixtures are f32 with a hidden size (16) no 4-bit group can
divide. This script widens the seeded Jamba or Nemotron-H MoE fixture to
``hidden_size = 64`` and expert widths that are multiples of 64, quantizes every
routed and shared expert projection to MLX affine 4-bit (group 64, f16 scales and
biases), and writes the two layouts the existing fixtures use:

* ``mlx/`` holds the packed ``U32`` expert tensors with their ``.scales`` /
  ``.biases`` and a ``quantization`` block in ``config.json``; every other tensor
  stays f32. This is what mlxcel loads.
* ``hf/`` holds the same model with each expert weight replaced by its exact
  dequantization ``q * scale + bias`` (f32), so the eager HF fp32 oracle runs the
  very weights the packed graph reconstructs in-graph.

``hf-f32-oracle.json`` is that oracle's greedy continuation in the
``oracle_continuation.py`` format, consumed unchanged by ``xla_oracle_check``,
``xla_batch_bench`` and ``scripts/xla/validate_arch.sh --oracle``.

    $PY spike/openxla/packed_moe_fixture.py --family jamba --out /tmp/jamba-moe-q4
    $PY spike/openxla/packed_moe_fixture.py --family nemotron_h --out /tmp/nemotron-h-moe-q4

Jamba covers the softmax router with SwiGLU experts (gate / up / down); Nemotron-H
covers the grouped sigmoid router with relu2 experts and a shared expert.
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

BITS = 4
GROUP = 64
SEED = 3585
HIDDEN = 64

FAMILIES = {
    "jamba": {
        "module": "jamba_moe_fixture",
        "widen": {"hidden_size": HIDDEN, "intermediate_size": 64, "mamba_dt_rank": 4},
    },
    "nemotron_h": {
        "module": "nemotron_h_moe_fixture",
        "widen": {
            "hidden_size": HIDDEN,
            "intermediate_size": 64,
            "moe_intermediate_size": 64,
            "moe_shared_expert_intermediate_size": 128,
        },
    },
}


def quantize_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MLX affine 4-bit along the last axis.

    Returns ``(packed U32 [..., in/8], scales f16, biases f16, dequant f32)``
    where ``dequant = q * f32(scale) + f32(bias)`` exactly as mlxcel's host and
    in-graph dequant compute it.
    """
    w = weight.detach().float()
    *lead, cols = w.shape
    if cols % GROUP:
        raise ValueError(f"in-dim {cols} is not a multiple of the group size {GROUP}")
    groups = w.reshape(*lead, cols // GROUP, GROUP)
    lo = groups.amin(dim=-1)
    hi = groups.amax(dim=-1)
    scale = ((hi - lo) / (2**BITS - 1)).clamp_min(1e-8).to(torch.float16)
    bias = lo.to(torch.float16)
    q = torch.round((groups - bias.float()[..., None]) / scale.float()[..., None])
    q = q.clamp(0, 2**BITS - 1).to(torch.int64)
    dequant = (q.float() * scale.float()[..., None] + bias.float()[..., None]).reshape(w.shape)
    lanes = 32 // BITS
    q = q.reshape(*lead, cols // lanes, lanes)
    shifts = torch.arange(lanes, dtype=torch.int64) * BITS
    words = (q << shifts).sum(dim=-1)
    packed = words.to(torch.uint32)
    return packed, scale, bias, dequant


def dequantize(packed: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The reference unpack mlxcel mirrors (`weights::dequantize_affine`)."""
    lanes = 32 // BITS
    words = packed.to(torch.int64)
    shifts = torch.arange(lanes, dtype=torch.int64) * BITS
    q = (words[..., None] >> shifts) & (2**BITS - 1)
    q = q.reshape(*packed.shape[:-1], packed.shape[-1] * lanes).float()
    s = scale.float().repeat_interleave(GROUP, dim=-1)
    b = bias.float().repeat_interleave(GROUP, dim=-1)
    return q * s + b


def is_expert(name: str) -> bool:
    return ".switch_mlp." in name or ".shared_experts." in name


def mlx_tensors(family: str, mod, model) -> dict[str, torch.Tensor]:
    if family == "jamba":
        return mod.mlx_state_dict(model)
    out = {}
    for name, tensor in model.state_dict().items():
        target = mod.mlx_name(name)
        if target is not None:
            out[target] = tensor.detach().cpu().float().contiguous().clone()
    return out


def write_back(family: str, mod, model, dequant: dict[str, torch.Tensor]) -> None:
    """Copy the dequantized expert weights into the HF model's parameters."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        if family == "jamba":
            for name, parameter in params.items():
                if name.endswith(".feed_forward.experts.gate_up_proj"):
                    stem = name.removesuffix(".experts.gate_up_proj")
                    gate = dequant[f"{stem}.switch_mlp.gate_proj.weight"]
                    up = dequant[f"{stem}.switch_mlp.up_proj.weight"]
                    parameter.copy_(torch.cat([gate, up], dim=1))
                elif name.endswith(".feed_forward.experts.down_proj"):
                    stem = name.removesuffix(".experts.down_proj")
                    parameter.copy_(dequant[f"{stem}.switch_mlp.down_proj.weight"])
        else:
            for name, parameter in params.items():
                target = mod.mlx_name(name)
                if target in dequant:
                    parameter.copy_(dequant[target])


def generate(family: str, out: Path, max_new: int) -> None:
    """Build the fixture, trying successive seeds until the greedy reference never
    emits the reserved EOS id (both base fixtures refuse a reference that does)."""
    for seed in range(SEED, SEED + 32):
        try:
            build(family, out, max_new, seed)
            return
        except EosInReference as error:
            print(f"seed {seed}: {error}; trying the next seed")
    raise SystemExit("no seed in range produced an EOS-free reference")


class EosInReference(Exception):
    """The greedy reference emitted the reserved EOS id."""


def build(family: str, out: Path, max_new: int, seed: int) -> None:
    spec = FAMILIES[family]
    mod = importlib.import_module(spec["module"])
    mod.SEED = seed
    base = mod.build_config()
    fields = base.to_dict()
    fields.update(spec["widen"])
    config = type(base).from_dict(fields)
    if family == "jamba":
        config._attn_implementation = "eager"
    model_cls = mod.JambaForCausalLM if family == "jamba" else mod.NemotronHForCausalLM
    torch.manual_seed(0)
    model = model_cls(config).float().eval()
    mod.randomize_model(model)
    tokenizer = mod.build_tokenizer()

    tensors = mlx_tensors(family, mod, model)
    experts = sorted(name for name in tensors if is_expert(name))
    if not experts:
        raise AssertionError("the fixture has no expert tensors to quantize")
    packed_tensors: dict[str, torch.Tensor] = {}
    dequant: dict[str, torch.Tensor] = {}
    for name in experts:
        packed, scale, bias, deq = quantize_rows(tensors[name])
        stem = name.removesuffix(".weight")
        packed_tensors[name] = packed
        packed_tensors[f"{stem}.scales"] = scale
        packed_tensors[f"{stem}.biases"] = bias
        dequant[name] = deq
    write_back(family, mod, model, dequant)

    # The HF model must now carry exactly the packed weights' dequantization.
    after = mlx_tensors(family, mod, model)
    for name in experts:
        stem = name.removesuffix(".weight")
        reference = dequantize(
            packed_tensors[name], packed_tensors[f"{stem}.scales"], packed_tensors[f"{stem}.biases"]
        )
        if not torch.equal(after[name], reference):
            raise AssertionError(f"{name}: HF weight is not the exact dequantization")

    hf_dir, mlx_dir = out / "hf", out / "mlx"
    hf_dir.mkdir(parents=True, exist_ok=True)
    mlx_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_dir, safe_serialization=True)
    tokenizer.save_pretrained(hf_dir)
    mlx = {name: tensor for name, tensor in after.items() if name not in packed_tensors}
    mlx.update(packed_tensors)
    save_file({k: v.contiguous() for k, v in mlx.items()}, mlx_dir / "model.safetensors")
    config.save_pretrained(mlx_dir)
    tokenizer.save_pretrained(mlx_dir)
    cfg_path = mlx_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["quantization"] = {"group_size": GROUP, "bits": BITS}
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    try:
        oracle = mod.greedy_oracle(model, tokenizer, mod.PROMPT, max_new)
    except AssertionError as error:
        if "31" in str(error):
            raise EosInReference(str(error)) from error
        raise
    oracle.setdefault("prompt_text", mod.PROMPT)
    oracle["oracle"] = (
        f"{oracle.get('oracle', 'transformers eager CPU')}, expert weights are the exact "
        "dequantization of the packed MLX 4-bit tensors in mlx/"
    )
    (out / "hf-f32-oracle.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "family": family,
        "seed": seed,
        "base_fixture": spec["module"],
        "widened": spec["widen"],
        "quantization": {"bits": BITS, "group_size": GROUP, "scales": "float16"},
        "quantized_tensors": experts,
        "torch": torch.__version__,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {family} packed fixture to {out}")
    print(f"quantized {len(experts)} expert tensors")
    print(f"prompt ids:       {oracle['prompt_ids']}")
    print(f"continuation ids: {oracle['ref_token_ids']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=sorted(FAMILIES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new", type=int, default=12)
    args = parser.parse_args()
    if args.max_new < 1:
        parser.error("--max-new must be positive")
    generate(args.family, args.out, args.max_new)


if __name__ == "__main__":
    main()
