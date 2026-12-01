#!/usr/bin/env python3
"""HF fp32 greedy oracle for the tiny synthetic Qwen3-Next checkpoint (issue #3353).

Companion to ``qwen3_next_fixture.py``: loads the generated checkpoint under
transformers' ``Qwen3NextForCausalLM`` in fp32 and records the pure
next-token-argmax trajectory (no EOS stop) for the fixed prompt ids, so the
OpenXLA engine can diff against it. Tokenization is by id, so the fixture needs
no tokenizer files.

Usage:
    python3 spike/openxla/qwen3_next_oracle.py --model <fixture-dir> --out <json>
"""

from __future__ import annotations

import argparse
import json

import torch

DEFAULT_PROMPT_IDS = [3, 17, 5, 29, 11, 8, 21, 4, 4, 19, 2, 9]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=16)
    args = ap.parse_args()

    from transformers import Qwen3NextForCausalLM

    model = Qwen3NextForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    ids = torch.tensor([DEFAULT_PROMPT_IDS], dtype=torch.long)
    ref: list[int] = []
    with torch.no_grad():
        for _ in range(args.max_new):
            logits = model(ids).logits[:, -1, :]
            nxt = int(torch.argmax(logits, dim=-1).item())
            ref.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    payload = {"prompt_ids": DEFAULT_PROMPT_IDS, "ref_token_ids": ref}
    with open(args.out, "w") as f:
        json.dump(payload, f)
    print(f"prompt_ids: {DEFAULT_PROMPT_IDS}")
    print(f"ref_token_ids: {ref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
