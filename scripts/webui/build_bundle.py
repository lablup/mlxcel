#!/usr/bin/env python3
"""Build and verify the mlxcel WebUI asset bundle.

The bundle is generated into src/webui/assets/ (gitignored) and embedded by
`cargo build`; without it the build embeds the committed placeholder in
src/webui/placeholder/ (issue #3683).

The output directory is only ever replaced by a rename of a fully validated
sibling staging directory (`.assets-stage-*`, gitignored). `build.rs` treats a
directory holding index.html, the manifest and the license notice as complete,
so a failed or interrupted run must never leave a partial tree at that path.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEBUI = ROOT / "webui"
ASSETS = ROOT / "src" / "webui" / "assets"
PLACEHOLDER = ROOT / "src" / "webui" / "placeholder"
STAGE_PREFIX = ".assets-stage-"
OLD_PREFIX = ".assets-old-"
MANIFEST_NAME = "mlxcel-webui-manifest.json"
MAX_INITIAL_JS_GZIP = 384 * 1024
MAX_TOTAL_JS_GZIP = 700 * 1024
MAX_EMBEDDED_BYTES = 5 * 1024 * 1024
LICENSE_PATH = "third-party-licenses.txt"
REQUIRED_NODE_VERSION = "v26.15.1"
REQUIRED_PNPM_VERSION = "12.31.0"
SOURCE_FILES = [
    ROOT / "scripts" / "webui" / "build_bundle.py",
    WEBUI / "package.json",
    WEBUI / "pnpm-lock.yaml",
    WEBUI / "pnpm-workspace.yaml",
    WEBUI / ".node-version",
    WEBUI / "tsconfig.json",
    WEBUI / "vite.config.ts",
    WEBUI / "vitest.config.ts",
    WEBUI / "index.html",
    ROOT / "docs" / "webui" / "api.yaml",
    ROOT / "docs" / "webui" / "generated" / "ui-api.d.ts",
]
SOURCE_DIRS = [WEBUI / "src", WEBUI / "public"]


def run(command: list[str], *, cwd: Path = ROOT, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=merged_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    return completed.stdout


def iter_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_sources() -> str:
    digest = hashlib.sha256()
    paths: list[Path] = []
    paths.extend(path for path in SOURCE_FILES if path.exists())
    for directory in SOURCE_DIRS:
        paths.extend(iter_files(directory))
    for path in sorted(paths, key=lambda item: item.relative_to(ROOT).as_posix()):
        rel = path.relative_to(ROOT).as_posix().encode()
        data = path.read_bytes()
        digest.update(rel + b"\0" + hashlib.sha256(data).digest() + b"\0")
    return digest.hexdigest()


def gzip_len(data: bytes) -> int:
    return len(gzip.compress(data, compresslevel=9, mtime=0))


def require_toolchain() -> tuple[str, str]:
    node_version = run(["node", "--version"], cwd=WEBUI).strip()
    pnpm_version = run(["pnpm", "--version"], cwd=WEBUI).strip()
    if node_version != REQUIRED_NODE_VERSION:
        raise SystemExit(f"WebUI build requires node {REQUIRED_NODE_VERSION}, got {node_version}")
    if pnpm_version != REQUIRED_PNPM_VERSION:
        raise SystemExit(f"WebUI build requires pnpm {REQUIRED_PNPM_VERSION}, got {pnpm_version}")
    return node_version, pnpm_version


def package_versions() -> dict[str, str]:
    package = json.loads((WEBUI / "package.json").read_text())
    versions: dict[str, str] = {}
    for section in ("dependencies", "devDependencies"):
        for name, version in package.get(section, {}).items():
            versions[name] = version
    return dict(sorted(versions.items()))


def initial_javascript_paths(out_dir: Path) -> set[str]:
    html = (out_dir / "index.html").read_text()
    paths = set()
    for match in re.finditer(r"(?:src|href)=[\"']\./([^\"']+\.js)[\"']", html):
        paths.add(match.group(1))
    if not paths:
        raise SystemExit("index.html does not reference an initial JavaScript module")
    return paths


def manifest_for(out_dir: Path, manifest_bytes: int = 0) -> dict[str, object]:
    node_version, pnpm_version = require_toolchain()
    files = []
    embedded_bytes = manifest_bytes
    initial_js_gzip = 0
    total_js_gzip = 0
    initial_js_paths = initial_javascript_paths(out_dir)
    for path in iter_files(out_dir):
        if path.name == MANIFEST_NAME:
            continue
        rel = path.relative_to(out_dir).as_posix()
        data = path.read_bytes()
        size = len(data)
        gz_size = gzip_len(data)
        embedded_bytes += size
        if rel.endswith(".js"):
            total_js_gzip += gz_size
            if rel in initial_js_paths:
                initial_js_gzip += gz_size
        files.append(
            {
                "path": rel,
                "sha256": sha256_bytes(data),
                "bytes": size,
                "gzip_bytes": gz_size,
            }
        )
    files.sort(key=lambda item: item["path"])
    manifest: dict[str, object] = {
        "schema_version": 1,
        "package_manager": f"pnpm@{REQUIRED_PNPM_VERSION}",
        "node_version": node_version,
        "pnpm_version": pnpm_version,
        "source_digest_sha256": digest_sources(),
        "packages": package_versions(),
        "budgets": {
            "initial_js_gzip_bytes": initial_js_gzip,
            "initial_js_gzip_limit_bytes": MAX_INITIAL_JS_GZIP,
            "total_js_gzip_bytes": total_js_gzip,
            "total_js_gzip_limit_bytes": MAX_TOTAL_JS_GZIP,
            "embedded_asset_bytes": embedded_bytes,
            "embedded_asset_limit_bytes": MAX_EMBEDDED_BYTES,
        },
        "files": files,
    }
    return manifest


def write_manifest(out_dir: Path) -> None:
    manifest_bytes = 0
    previous_text = ""
    for _ in range(8):
        manifest = manifest_for(out_dir, manifest_bytes=manifest_bytes)
        budgets = manifest["budgets"]
        assert isinstance(budgets, dict)
        if budgets["initial_js_gzip_bytes"] > MAX_INITIAL_JS_GZIP:
            raise SystemExit("initial JavaScript gzip budget exceeded")
        if budgets["total_js_gzip_bytes"] > MAX_TOTAL_JS_GZIP:
            raise SystemExit("total JavaScript gzip budget exceeded")
        if budgets["embedded_asset_bytes"] > MAX_EMBEDDED_BYTES:
            raise SystemExit("embedded WebUI asset budget exceeded")
        text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        if text == previous_text:
            (out_dir / MANIFEST_NAME).write_text(text)
            return
        previous_text = text
        manifest_bytes = len(text.encode())
    raise SystemExit("WebUI manifest did not reach a deterministic size fixed point")


def build(out_dir: Path) -> None:
    require_toolchain()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    run(["pnpm", "--dir", str(WEBUI), "run", "build"], env={"MLXCEL_WEBUI_OUT_DIR": str(out_dir)})
    write_manifest(out_dir)
    assert_bundle(out_dir)


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in iter_files(root):
        rel = path.relative_to(root).as_posix().encode()
        digest.update(rel + b"\0" + hashlib.sha256(path.read_bytes()).digest() + b"\0")
    return digest.hexdigest()


def assert_bundle(root: Path) -> None:
    if not root.exists() or not any(root.iterdir()):
        raise SystemExit(f"WebUI asset directory is missing or empty: {root}")
    for required in ("index.html", MANIFEST_NAME, LICENSE_PATH):
        if not (root / required).is_file():
            raise SystemExit(f"required WebUI asset is missing: {required}")
    js_files = sorted(root.glob("assets/*.js"))
    if not js_files:
        raise SystemExit("WebUI bundle contains no JavaScript asset")
    assert_index_html(root)
    assert_license_notice(root)
    assert_manifest_matches_files(root)
    assert_no_active_external_or_debug_artifacts(root)


def assert_index_html(root: Path) -> None:
    html = (root / "index.html").read_text()
    if "http://" in html or "https://" in html or "//" in html:
        raise SystemExit("index.html must not reference external origins")
    if 'id="root"' not in html or 'type="module"' not in html or './assets/' not in html:
        raise SystemExit("index.html must contain the WebUI root and relative module assets")
    # The served CSP is script-src 'self', so every script is an external file.
    for match in re.finditer(r"<script\b([^>]*)>(.*?)</script>", html, re.S):
        if 'src="' not in match.group(1) or match.group(2).strip():
            raise SystemExit("index.html must not carry an inline script; the WebUI CSP blocks it")
    # Issue #1903: the theme is applied before first paint by a classic,
    # render-blocking script that runs ahead of the app module.
    bootstraps = re.findall(r'<script\b[^>]*\bsrc="\./theme-bootstrap\.js"[^>]*>', html)
    bootstrap = re.search(r'<script\b[^>]*\bsrc="\./theme-bootstrap\.js"[^>]*>', html)
    if bootstrap is None or len(bootstraps) != 1 or re.search(r'\btype=|\basync\b|\bdefer\b|\bnomodule\b', bootstrap.group(0)):
        raise SystemExit("index.html must load ./theme-bootstrap.js as a classic, blocking script")
    app_module = re.search(r'<script\b[^>]*\bsrc="\./assets/[^"]+\.js"[^>]*>', html)
    if app_module is None or bootstrap.start() > app_module.start():
        raise SystemExit("index.html must run ./theme-bootstrap.js before the app module")
    for token in html.replace('>', '>\n').splitlines():
        for attr in ('src="./', 'href="./'):
            if attr in token:
                rel = token.split(attr, 1)[1].split('"', 1)[0]
                if not (root / rel).is_file():
                    raise SystemExit(f"index.html references missing asset: {rel}")


def assert_license_notice(root: Path) -> None:
    notice = (root / LICENSE_PATH).read_text()
    for required in ("react 19.3.1", "react-dom 19.3.1", "scheduler 0.28.0", "MIT License", "Copyright (c) Meta Platforms, Inc. and affiliates.", "UBUNTU FONT LICENCE Version 1.0", "Canonical Ltd.", "SIL OPEN FONT LICENSE Version 1.1", "Kil Hyung-jin"):
        if required not in notice:
            raise SystemExit(f"WebUI license notice is missing: {required}")


def assert_manifest_matches_files(root: Path) -> None:
    manifest = json.loads((root / MANIFEST_NAME).read_text())
    manifest_files = {item["path"]: item for item in manifest.get("files", [])}
    actual = {path.relative_to(root).as_posix(): path for path in iter_files(root) if path.name != MANIFEST_NAME}
    if set(manifest_files) != set(actual):
        missing = sorted(set(manifest_files) ^ set(actual))
        raise SystemExit(f"manifest file set does not match generated assets: {missing}")
    for rel, path in actual.items():
        data = path.read_bytes()
        entry = manifest_files[rel]
        if entry.get("sha256") != sha256_bytes(data) or entry.get("bytes") != len(data) or entry.get("gzip_bytes") != gzip_len(data):
            raise SystemExit(f"manifest digest/size is stale for generated asset: {rel}")
    if manifest.get("source_digest_sha256") != digest_sources():
        raise SystemExit("manifest source digest is stale; rebuild the WebUI bundle")
    budgets = manifest.get("budgets", {})
    embedded_bytes = sum(path.stat().st_size for path in actual.values()) + (root / MANIFEST_NAME).stat().st_size
    if budgets.get("embedded_asset_bytes") != embedded_bytes:
        raise SystemExit("manifest embedded asset budget is stale")


def assert_no_active_external_or_debug_artifacts(root: Path) -> None:
    repo_marker = ROOT.as_posix()
    active_external_markers = (
        "fetch(\"http://",
        "fetch('http://",
        "import(\"http://",
        "import('http://",
        "importScripts(\"http://",
        "importScripts('http://",
        "new Worker(\"http://",
        "new Worker('http://",
        "EventSource(\"http://",
        "EventSource('http://",
        "WebSocket(\"ws://",
        "WebSocket('ws://",
        "url(http://",
        "url(https://",
    )
    for path in iter_files(root):
        text = path.read_text(errors="ignore")
        if "sourceMappingURL" in text:
            raise SystemExit(f"source map reference leaked into WebUI asset: {path.relative_to(root).as_posix()}")
        if repo_marker in text or "node_modules" in text:
            raise SystemExit(f"local build path leaked into WebUI asset: {path.relative_to(root).as_posix()}")
        lowered = text.lower()
        for marker in active_external_markers:
            if marker.lower() in lowered:
                raise SystemExit(f"active external-origin reference in WebUI asset: {path.relative_to(root).as_posix()}")


def compare_trees(left: Path, right: Path, label: str) -> None:
    left_files = {path.relative_to(left).as_posix(): path for path in iter_files(left)}
    right_files = {path.relative_to(right).as_posix(): path for path in iter_files(right)}
    if set(left_files) != set(right_files):
        missing = sorted(set(left_files) ^ set(right_files))
        raise SystemExit(f"{label} differs in file set: {missing}")
    changed = [rel for rel in sorted(left_files) if left_files[rel].read_bytes() != right_files[rel].read_bytes()]
    if changed:
        raise SystemExit(f"{label} differs in generated bytes: {changed}")


def placeholder_manifest(manifest_bytes: int = 0) -> dict[str, object]:
    """Manifest for the committed placeholder tree, in the bundle's schema.

    It records no source digest or package set: the placeholder does not change
    when the frontend does, so it never goes stale with it. As in the real
    bundle, `embedded_asset_bytes` includes the manifest's own size.
    """
    files = []
    embedded_bytes = manifest_bytes
    for path in iter_files(PLACEHOLDER):
        if path.name == MANIFEST_NAME:
            continue
        data = path.read_bytes()
        embedded_bytes += len(data)
        files.append(
            {
                "path": path.relative_to(PLACEHOLDER).as_posix(),
                "sha256": sha256_bytes(data),
                "bytes": len(data),
                "gzip_bytes": gzip_len(data),
            }
        )
    return {
        "schema_version": 1,
        "placeholder": True,
        "package_manager": f"pnpm@{REQUIRED_PNPM_VERSION}",
        "node_version": None,
        "pnpm_version": None,
        "source_digest_sha256": None,
        "packages": {},
        "budgets": {
            "initial_js_gzip_bytes": 0,
            "initial_js_gzip_limit_bytes": MAX_INITIAL_JS_GZIP,
            "total_js_gzip_bytes": 0,
            "total_js_gzip_limit_bytes": MAX_TOTAL_JS_GZIP,
            "embedded_asset_bytes": embedded_bytes,
            "embedded_asset_limit_bytes": MAX_EMBEDDED_BYTES,
        },
        "files": files,
    }


def placeholder_manifest_text() -> str:
    previous_text = ""
    manifest_bytes = 0
    for _ in range(8):
        text = json.dumps(placeholder_manifest(manifest_bytes), indent=2, sort_keys=True) + "\n"
        if text == previous_text:
            return text
        previous_text = text
        manifest_bytes = len(text.encode())
    raise SystemExit("WebUI placeholder manifest did not reach a deterministic size fixed point")


def write_placeholder_manifest() -> None:
    (PLACEHOLDER / MANIFEST_NAME).write_text(placeholder_manifest_text())
    print(f"WebUI placeholder manifest written: {PLACEHOLDER / MANIFEST_NAME}")


def assert_placeholder() -> None:
    for required in ("index.html", MANIFEST_NAME, LICENSE_PATH):
        if not (PLACEHOLDER / required).is_file():
            raise SystemExit(f"required WebUI placeholder file is missing: {required}")
    if (PLACEHOLDER / MANIFEST_NAME).read_text() != placeholder_manifest_text():
        raise SystemExit("WebUI placeholder manifest is stale; run build_bundle.py --write-placeholder-manifest")


def sweep_leftovers(out_dir: Path) -> None:
    """Remove staging/backup directories an earlier killed run left beside `out_dir`."""
    parent = out_dir.parent
    if not parent.is_dir():
        return
    for prefix in (STAGE_PREFIX, OLD_PREFIX):
        for stale in parent.glob(f"{prefix}*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)


def new_stage(out_dir: Path) -> Path:
    """Create an empty staging directory next to `out_dir` (same filesystem, so rename is atomic)."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=out_dir.parent))


def publish(stage: Path, out_dir: Path) -> None:
    """Move a validated `stage` into place at `out_dir` with renames only.

    An existing `out_dir` is renamed aside first and deleted after the new tree
    is in place; if the second rename fails the old tree is put back. Between the
    two renames `out_dir` does not exist, which `build.rs` reads as "not built"
    (placeholder), never as a complete bundle.
    """
    assert_bundle(stage)
    backup: Path | None = None
    if out_dir.exists():
        backup = Path(tempfile.mkdtemp(prefix=OLD_PREFIX, dir=out_dir.parent))
        backup.rmdir()
        out_dir.rename(backup)
    try:
        stage.rename(out_dir)
    except BaseException:
        if backup is not None and not out_dir.exists():
            backup.rename(out_dir)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


def install(source: Path, out_dir: Path) -> None:
    """Copy `source` into a sibling staging directory, validate it, then publish it."""
    stage = new_stage(out_dir)
    try:
        shutil.rmtree(stage)
        shutil.copytree(source, stage)
        publish(stage, out_dir)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def build_and_install(out_dir: Path) -> None:
    """Build into a staging directory beside `out_dir`, then publish it."""
    sweep_leftovers(out_dir)
    stage = new_stage(out_dir)
    try:
        build(stage)
        publish(stage, out_dir)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def verify(out_dir: Path) -> None:
    """Build twice from clean, require identical bytes, then install the result.

    Each build already validates the manifest, budgets, license notice and the
    no-external-origin rules. The verified tree is copied to `out_dir` (the
    directory Cargo embeds by default), so CI can embed exactly what it checked.
    """
    assert_placeholder()
    sweep_leftovers(out_dir)
    with tempfile.TemporaryDirectory(prefix="mlxcel-webui-bundle-") as first_raw, tempfile.TemporaryDirectory(prefix="mlxcel-webui-bundle-") as second_raw:
        first = Path(first_raw) / "assets"
        second = Path(second_raw) / "assets"
        build(first)
        build(second)
        compare_trees(first, second, "two clean WebUI builds")
        install(first, out_dir)
        print(f"WebUI bundle verified: digest={tree_digest(out_dir)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ASSETS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="build twice, require identical bytes, install into --out-dir")
    mode.add_argument("--check", action="store_true", help="validate an existing bundle in --out-dir (current sources, manifest, budgets) without Node")
    mode.add_argument("--write-placeholder-manifest", action="store_true", help="regenerate src/webui/placeholder's manifest")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if args.verify:
        verify(out_dir)
    elif args.check:
        assert_bundle(out_dir)
        print(f"WebUI bundle is current: {out_dir}")
    elif args.write_placeholder_manifest:
        write_placeholder_manifest()
    else:
        build_and_install(out_dir)


if __name__ == "__main__":
    main()
