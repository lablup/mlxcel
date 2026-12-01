#!/usr/bin/env python3
"""Summarize the executable-source dumps of an IREE scatter audit (issue #3357).

`spike/openxla/iree_dump_wrapper.sh` dumps each production compile's executable
sources into `<dump root>/<module>/`. This script counts, per module, how many
dispatch modules contain the `iree_linalg_ext.scatter` op. Zero is the gate.

Usage:
    python3 spike/openxla/scatter_summary.py <dump root> [--json <out.json>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OP = "iree_linalg_ext.scatter"


def summarize(root: Path) -> dict:
    modules = {}
    for module_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(module_dir.rglob("*.mlir"))
        hits = [
            str(f.relative_to(root))
            for f in files
            if OP in f.read_text(encoding="utf-8", errors="replace")
        ]
        modules[module_dir.name] = {
            "dump_files": len(files),
            "scatter_files": len(hits),
            "scatter_paths": hits,
        }
    total_files = sum(m["dump_files"] for m in modules.values())
    total_hits = sum(m["scatter_files"] for m in modules.values())
    return {
        "op": OP,
        "modules": modules,
        "total_dump_files": total_files,
        "total_scatter_files": total_hits,
        "pass": total_hits == 0 and total_files > 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    if not args.root.is_dir():
        print(f"error: dump root not found: {args.root}", file=sys.stderr)
        return 2

    report = summarize(args.root)
    print(f"scatter audit of {args.root}: {report['total_dump_files']} dispatch files")
    for name, m in report["modules"].items():
        print(f"  {name}: {m['dump_files']} files, {m['scatter_files']} with {OP}")
        for path in m["scatter_paths"]:
            print(f"    {path}")
    print("RESULT:", "PASS (no scatter)" if report["pass"] else "FAIL")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
