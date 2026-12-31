#!/usr/bin/env python3
"""Judge a generated stream against an HF fp32 oracle with the near-tie rule
(issues #3343 and #4248).

A reduced-precision run (f16 on IREE-Metal, for example) may leave the oracle's
greedy trajectory where two logits are almost equal. Only the FIRST divergence
counts, because every later token is conditioned on a different prefix.

The rule is the one of ``src/lib/mlxcel-xla/src/divergence.rs``. A divergence is
a near-tie only when both sides have the same two best tokens, those are the two
that were picked, and both top-1 minus top-2 margins are below
``--near-tie-margin`` (default 0.05), with a final logit cap undone. It is "not
judged" when a side recorded no usable logits, and otherwise it needs analysis:
the oracle is a reference, so a mismatch does not say which side is wrong.

The stream's logits come from an ``xla_traj_dump`` JSON given as ``--ids-json``.
Plain ids and text carry none, so they can show an exact stream but not a
near-tie. Pass the dump the oracle's ``prompt_text`` as ``--prompt``, because
mlxcel and transformers can render one chat template differently.

The oracle JSON must come from ``oracle_continuation.py``. The stream is
given as token ids (``--ids 1,2,3`` or ``--ids-json FILE [--ids-key KEY]``, an
array or an object whose ``ref_token_ids`` is read by default) or
as generated text (``--text`` / ``--text-file``, which needs ``--model`` for the
tokenizer and is matched against the decoded oracle prefix token by token).
Text cannot show token boundaries, so a text divergence that falls inside a
word (the stream may have emitted one longer token where the oracle emitted
two) is reported as ambiguous with exit 2; pass the ids instead.
``--mlxcel-cli`` says the text is the captured stdout of ``mlxcel generate``:
the banner lines, the echoed prompt and the trailing statistics are dropped.

Usage:
    spike/openxla/.venv/bin/python spike/openxla/oracle_continuation.py \\
        --model models/hf/mamba2-130m --out oracle.json
    spike/openxla/.venv/bin/python spike/openxla/near_tie_check.py \\
        --oracle oracle.json --ids-json xla_traj.json

Exit status: 0 token-exact, 3 diverged at a near-tie, 1 the divergence needs
analysis or was not judged, 2 usage error, an empty stream, or an ambiguous text divergence.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

EXIT_EXACT = 0
EXIT_MISMATCH = 1
EXIT_USAGE = 2
EXIT_NEAR_TIE = 3

DEFAULT_NEAR_TIE_MARGIN = 0.05
# Mantissa bits of the logits: the stream may be f16, the oracle is fp32.
STREAM_MANTISSA_BITS = 10
ORACLE_MANTISSA_BITS = 23


def first_divergence_ids(got: list[int], ref: list[int]) -> int | None:
    """Index of the first position where ``got`` leaves ``ref``, else ``None``.

    Only the common prefix is compared: a stream that stopped early (EOS or a
    shorter budget) is exact over what it produced.
    """
    for index, (a, b) in enumerate(zip(got, ref)):
        if a != b:
            return index
    return None


def strip_mlxcel_cli(stdout: str, prompt: str) -> str:
    """The generated text inside captured ``mlxcel generate`` stdout.

    The CLI prints banner lines, echoes the prompt, may print an
    ``OpenXLA context capacity`` notice on the prompt's line, then streams the
    continuation and ends with a ``[Generated N tokens ...]`` line.
    """
    at = stdout.find(prompt)
    if at < 0:
        raise ValueError("the prompt is not echoed in the captured CLI output")
    rest = stdout[at + len(prompt) :]
    if rest.startswith("OpenXLA context capacity"):
        rest = rest.split("\n", 1)[1] if "\n" in rest else ""
    end = rest.rfind("\n[Generated ")
    return rest if end < 0 else rest[:end]


def first_divergence_text(text: str, ref: list[int], decode) -> tuple[int | None, int]:
    """First oracle token whose decoded prefix ``text`` does not follow.

    Returns ``(index, compared)``: ``index`` is ``None`` when ``text`` follows
    the oracle for all ``compared`` tokens it covers.

    Leading whitespace is ignored on both sides and trailing whitespace only on
    ``text`` (a capture may add or drop a final newline). The oracle prefix
    keeps its trailing whitespace, so a whitespace token such as a newline
    still counts as a position that can diverge.
    """
    text = text.strip()
    for count in range(1, len(ref) + 1):
        prefix = decode(ref[:count]).lstrip()
        if text.startswith(prefix):
            continue
        if prefix.startswith(text):
            # The stream ended inside this token: nothing left to compare.
            return None, count - 1
        index = count - 1
        if index > 0:
            # If the matched oracle prefix ends mid-word and the stream goes on
            # with more word characters, the stream token may have extended
            # the previous oracle token (oracle "the" + " cat", stream
            # "there"), so the real divergence can be earlier than `index`.
            before = decode(ref[:index]).lstrip()
            after = text[len(before) : len(before) + 1]
            if before and not before[-1].isspace() and after and not after.isspace():
                raise AmbiguousDivergence(index)
        return index, index
    return None, len(ref)


class AmbiguousDivergence(Exception):
    """A text divergence whose token position text alone cannot fix."""


def _uncap(logit: float, cap: float | None) -> float:
    """Undo ``cap * tanh(x / cap)``; infinite at the cap itself."""
    if not cap:
        return logit
    ratio = logit / cap
    return cap * math.atanh(ratio) if abs(ratio) < 1 else math.copysign(math.inf, ratio)


def _resolves(logit: float, cap: float | None, bits: int, margin: float) -> bool:
    """Whether one rounding step at ``logit`` stays below ``margin`` once the
    cap is undone. Near the cap, distinct logits round to the same value."""
    if not cap:
        return True
    room = 1 - (logit / cap) ** 2
    step = 2.0 ** (math.floor(math.log2(max(abs(logit), 1e-30))) - bits)
    return room > 0 and step / room < margin


def _candidates(side: dict | None, index: int) -> list[tuple[int, float]] | None:
    """The best ``(id, logit)`` pairs recorded for step ``index``, best first,
    or ``None`` when there are no usable ones."""
    try:
        ids, logits = side["ref_top5_ids"][index], side["ref_top5_logits"][index]
        if len(ids) != len(logits) or len(ids) < 2:
            return None
        pairs = [(int(i), float(v)) for i, v in zip(ids, logits)]
    except (TypeError, KeyError, IndexError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for _, v in pairs):
        return None
    if any(a[1] < b[1] for a, b in zip(pairs, pairs[1:])):
        return None
    return pairs


def judge(
    oracle: dict, stream: dict | None, got: int | None, index: int | None, margin: float
) -> tuple[int, str]:
    """Exit status and a one-line verdict for a first divergence at ``index``,
    where the stream has token ``got`` and ``stream`` holds its logits."""
    if index is None:
        return EXIT_EXACT, "TOKEN-EXACT"
    expected = oracle["ref_token_ids"][index]
    where = f"first divergence at token {index}: oracle id {expected}, stream id {got}"
    theirs, ours = _candidates(oracle, index), _candidates(stream, index)
    if theirs is None or ours is None:
        missing = "oracle" if theirs is None else "stream"
        return EXIT_MISMATCH, f"NOT JUDGED ({where}; the {missing} recorded no usable logits)"

    cap = oracle.get("final_logit_softcap") or (stream or {}).get("final_logit_softcap")

    def side_margin(side: list[tuple[int, float]]) -> float:
        return _uncap(side[0][1], cap) - _uncap(side[1][1], cap)

    ours_margin, oracle_margin = side_margin(ours), side_margin(theirs)
    pairs = [{i for i, _ in side[:2]} for side in (ours, theirs)]
    same = pairs[0] == pairs[1]
    resolved = all(
        _resolves(value, cap, bits, margin)
        for side, bits in ((ours, STREAM_MANTISSA_BITS), (theirs, ORACLE_MANTISSA_BITS))
        for _, value in side[:2]
    )
    near = (
        same
        and pairs[0] == {got, expected}
        and resolved
        and ours_margin < margin
        and oracle_margin < margin
    )
    detail = (
        f"{where}; margins: stream {ours_margin:.6f}, oracle {oracle_margin:.6f}, near-tie "
        f"below {margin}; top candidates: stream {ours}, oracle {theirs}; "
        f"same top 2: {'yes' if same else 'no'}"
        + ("" if resolved else "; too close to the final logit cap to show a tie")
    )
    if near:
        return EXIT_NEAR_TIE, f"NEAR-TIE ({detail})"
    return EXIT_MISMATCH, f"NEEDS ANALYSIS ({detail})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--oracle", required=True, help="oracle JSON of oracle_continuation.py")
    ap.add_argument("--ids", help="comma-separated generated token ids")
    ap.add_argument("--ids-json", help="JSON file holding the generated ids")
    ap.add_argument("--ids-key", default=None, help="key of the id array in --ids-json")
    ap.add_argument("--text", help="generated text (needs --model)")
    ap.add_argument(
        "--text-file", help="file holding the generated text (needs --model)"
    )
    ap.add_argument(
        "--mlxcel-cli",
        action="store_true",
        help="the text is captured `mlxcel generate` stdout; keep only the continuation",
    )
    ap.add_argument("--model", help="checkpoint directory, for the tokenizer")
    ap.add_argument(
        "--near-tie-margin", "--tolerance", type=float, default=DEFAULT_NEAR_TIE_MARGIN
    )
    ap.add_argument("--label", default="stream")
    args = ap.parse_args()

    with open(args.oracle) as f:
        oracle = json.load(f)
    ref = [int(t) for t in oracle["ref_token_ids"]]
    got: list[int] = []
    stream = None

    if args.ids is not None or args.ids_json is not None:
        if args.ids is not None:
            got = [int(t) for t in args.ids.replace(" ", "").split(",") if t]
        else:
            with open(args.ids_json) as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                stream = loaded
                if stream.get("prompt_ids", oracle.get("prompt_ids")) != oracle.get("prompt_ids"):
                    print(
                        f"[near-tie] {args.label}: the stream and the oracle have different "
                        "prompts; give both the same --prompt",
                        file=sys.stderr,
                    )
                    return EXIT_USAGE
                loaded = loaded[args.ids_key or "ref_token_ids"]
            got = [int(t) for t in loaded]
        index = first_divergence_ids(got, ref)
        compared = min(len(got), len(ref))
    elif args.text is not None or args.text_file is not None:
        if not args.model:
            ap.error("--text / --text-file need --model for the tokenizer")
        text = args.text
        if text is None:
            with open(args.text_file) as f:
                text = f.read()
        if args.mlxcel_cli:
            try:
                text = strip_mlxcel_cli(text, oracle["prompt_text"])
            except ValueError as error:
                print(f"[near-tie] {args.label}: {error}", file=sys.stderr)
                return EXIT_USAGE
        if not os.path.isdir(args.model):
            print(
                f"[near-tie] {args.label}: --model must be a local checkpoint directory",
                file=sys.stderr,
            )
            return EXIT_USAGE
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        try:
            index, compared = first_divergence_text(text, ref, tok.decode)
        except AmbiguousDivergence as error:
            print(
                f"[near-tie] {args.label}: AMBIGUOUS (the text leaves the oracle inside a "
                f"word near token {error.args[0]}; give the stream as --ids)",
                file=sys.stderr,
            )
            return EXIT_USAGE
    else:
        ap.error("give the stream as --ids, --ids-json, --text or --text-file")

    if compared == 0 and index is None:
        print(f"[near-tie] {args.label}: no tokens to compare (empty stream)", file=sys.stderr)
        return EXIT_USAGE

    token = got[index] if index is not None and got else None
    status, verdict = judge(oracle, stream, token, index, args.near_tie_margin)
    print(f"[near-tie] {args.label}: {verdict} ({compared} tokens compared)")
    return status


if __name__ == "__main__":
    sys.exit(main())
