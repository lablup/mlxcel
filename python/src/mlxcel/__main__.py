"""``python -m mlxcel``: provision the engine binary without loading a model.

The only subcommand today is ``install``, which downloads, verifies, and caches
the pinned ``mlxcel`` release for the current platform. It is the CI and
air-gapped pre-provisioning path; a plain ``pip install mlxcel`` does not fetch
anything, and managed mode provisions lazily on first use instead.

    python -m mlxcel install                 # pinned release
    python -m mlxcel install --version 0.8.1 # explicit release
    python -m mlxcel install --force         # re-download over the cache

An explicit ``install`` is a deliberate request for a binary, so it is not
suppressed by ``MLXCEL_NO_DOWNLOAD`` -- that variable only governs the automatic
provisioning managed mode would otherwise do on its own.
"""

from __future__ import annotations

import argparse
import logging
import sys

from ._provision import download_binary
from .errors import MlxcelError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mlxcel",
        description="Provision the mlxcel engine binary used by managed mode.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    install = sub.add_parser(
        "install",
        help="download, verify, and cache the engine binary for this platform",
    )
    install.add_argument(
        "--version",
        default=None,
        help="release to fetch (default: MLXCEL_RELEASE, then the client's pin)",
    )
    install.add_argument(
        "--force",
        action="store_true",
        help="re-download even when the version is already cached",
    )
    install.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="log the provisioning steps at INFO (cache hits and retries stay at DEBUG)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; return a process exit code instead of raising."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
    )

    if args.command == "install":
        try:
            path = download_binary(args.version, force=args.force)
        except MlxcelError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(path)
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 2  # unreachable: argparse exits


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    sys.exit(main())
