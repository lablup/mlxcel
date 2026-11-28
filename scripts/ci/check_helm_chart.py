#!/usr/bin/env python3
# Copyright 2026 Lablup Inc.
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
"""Render charts/mlxcel across its value sets and check the chart contract.

For the default values and every ``ci/*-values.yaml`` file this runs
``helm template``, validates the output with ``kubeconform -strict`` (the
ServiceMonitor schema comes from the CRDs catalog), and asserts the properties
the chart promises: a Recreate Deployment, the three probes on ``/health``,
the grace period above the drain timeout, no root and no added capabilities in
any container, and a read-only root filesystem. It also checks that invalid
value combinations fail to render with a readable message.

Needs ``helm``, ``kubeconform`` and PyYAML. Usage::

    python3 scripts/ci/check_helm_chart.py [--chart charts/mlxcel] [--no-kubeconform]
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

import yaml

CRD_SCHEMA = (
    "https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/"
    "{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json"
)


class CheckError(Exception):
    pass


def helm_template(chart: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["helm", "template", "t", chart, *args],
        capture_output=True,
        text=True,
        check=False,
    )


def render(chart: str, args: list[str]) -> tuple[str, list[dict]]:
    proc = helm_template(chart, args)
    if proc.returncode != 0:
        raise CheckError(f"helm template {' '.join(args)} failed:\n{proc.stderr}")
    docs = [d for d in yaml.safe_load_all(proc.stdout) if d]
    return proc.stdout, docs


def kubeconform(manifest: str, label: str) -> None:
    proc = subprocess.run(
        [
            "kubeconform",
            "-strict",
            "-summary",
            "-schema-location",
            "default",
            "-schema-location",
            CRD_SCHEMA,
            "-",
        ],
        input=manifest,
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"  kubeconform: {proc.stdout.strip()}")
    if proc.returncode != 0:
        raise CheckError(f"kubeconform rejected {label}:\n{proc.stdout}{proc.stderr}")


def containers(pod_spec: dict) -> list[dict]:
    return list(pod_spec.get("initContainers") or []) + list(
        pod_spec.get("containers") or []
    )


def check_security(label: str, pod_spec: dict) -> None:
    pod_sc = pod_spec.get("securityContext") or {}
    if pod_sc.get("runAsUser") in (None, 0) or pod_sc.get("runAsNonRoot") is not True:
        raise CheckError(
            f"{label}: pod securityContext must set a non-zero runAsUser and runAsNonRoot"
        )
    for c in containers(pod_spec):
        sc = c.get("securityContext") or {}
        name = c.get("name")
        if sc.get("runAsUser") == 0 or sc.get("privileged"):
            raise CheckError(f"{label}: container {name} runs as root or privileged")
        caps = sc.get("capabilities") or {}
        if caps.get("add"):
            raise CheckError(
                f"{label}: container {name} adds capabilities {caps['add']}"
            )
        if caps.get("drop") != ["ALL"]:
            raise CheckError(f"{label}: container {name} must drop ALL capabilities")
        if sc.get("allowPrivilegeEscalation") is not False:
            raise CheckError(f"{label}: container {name} allows privilege escalation")
        if sc.get("readOnlyRootFilesystem") is not True:
            raise CheckError(
                f"{label}: container {name} has a writable root filesystem"
            )
        if (sc.get("seccompProfile") or {}).get("type") != "RuntimeDefault":
            raise CheckError(
                f"{label}: container {name} lacks the RuntimeDefault seccomp profile"
            )


def check_deployment(label: str, docs: list[dict], expect_grace: int | None) -> None:
    deploys = [d for d in docs if d.get("kind") == "Deployment"]
    if len(deploys) != 1:
        raise CheckError(f"{label}: expected one Deployment, got {len(deploys)}")
    spec = deploys[0]["spec"]
    if spec.get("strategy", {}).get("type") != "Recreate":
        raise CheckError(f"{label}: Deployment strategy must be Recreate")
    pod = spec["template"]["spec"]
    server = next(c for c in pod["containers"] if c["name"] == "server")
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        path = ((server.get(probe) or {}).get("httpGet") or {}).get("path")
        if path != "/health":
            raise CheckError(
                f"{label}: {probe} must be an httpGet on /health, got {path!r}"
            )
    env = {e["name"]: e.get("value") for e in server.get("env", [])}
    drain = int(env.get("MLXCEL_SHUTDOWN_TIMEOUT", "30"))
    grace = pod.get("terminationGracePeriodSeconds")
    if grace is None or grace <= drain:
        raise CheckError(
            f"{label}: terminationGracePeriodSeconds {grace} must exceed the drain {drain}"
        )
    if expect_grace is not None and grace != expect_grace:
        raise CheckError(
            f"{label}: terminationGracePeriodSeconds {grace}, expected {expect_grace}"
        )
    for key, want in {
        "LLAMA_ARG_HOST": "0.0.0.0",
        "MLXCEL_CACHE_DIR": "/cache/mlxcel",
        "MLXCEL_CACHE_TRUSTED_ROOT": "/cache",
        "HF_HUB_CACHE": "/models/.huggingface/hub",
    }.items():
        if env.get(key) != want:
            raise CheckError(
                f"{label}: server env {key}={env.get(key)!r}, expected {want!r}"
            )
    check_security(label, pod)


# (label, extra helm args, substring the failure message must contain)
FAILURE_CASES = [
    ("router with model.name", ["--set", "router.enabled=true"], "model.name"),
    ("no mode", ["--set", "model.name="], "model.name"),
    (
        "root uid",
        ["--set", "podSecurityContext.runAsUser=0", "--skip-schema-validation"],
        "runAsUser",
    ),
    (
        "root group",
        ["--set", "podSecurityContext.fsGroup=0", "--skip-schema-validation"],
        "fsGroup",
    ),
    (
        "runAsNonRoot false",
        ["--set", "podSecurityContext.runAsNonRoot=false", "--skip-schema-validation"],
        "runAsNonRoot",
    ),
    (
        "bad model name",
        ["--set", "model.name=../etc", "--skip-schema-validation"],
        "owner/name",
    ),
    (
        "grace not above drain",
        ["--set", "server.terminationGracePeriodSeconds=30"],
        "terminationGracePeriodSeconds",
    ),
    (
        "serviceMonitor without metrics",
        ["--set", "metrics.serviceMonitor.enabled=true"],
        "metrics.enabled",
    ),
    (
        "extraEnv repeats a chart variable",
        [
            "--set",
            "extraEnv[0].name=LLAMA_ARG_PORT",
            "--set-string",
            "extraEnv[0].value=9090",
        ],
        "LLAMA_ARG_PORT",
    ),
    (
        "router with an HF token and no API key",
        [
            "--set",
            "router.enabled=true",
            "--set",
            "model.name=",
            "--set",
            "model.hfToken.existingSecret=hf-token",
        ],
        "apiKey.existingSecret",
    ),
    (
        "revision with pvc",
        ["--set", "model.source=pvc", "--set", "model.revision=main"],
        "model.revision",
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chart", default="charts/mlxcel")
    parser.add_argument("--no-kubeconform", action="store_true")
    opts = parser.parse_args()

    value_sets: list[tuple[str, list[str], int | None]] = [("default", [], 45)]
    for path in sorted(glob.glob(os.path.join(opts.chart, "ci", "*-values.yaml"))):
        value_sets.append((os.path.basename(path), ["-f", path], None))

    failures = 0
    for label, args, grace in value_sets:
        print(f"render {label}")
        try:
            manifest, docs = render(opts.chart, args)
            check_deployment(label, docs, grace)
            if label == "metrics-with-key-values.yaml":
                sm = [d for d in docs if d.get("kind") == "ServiceMonitor"]
                if (
                    len(sm) != 1
                    or "bearerTokenSecret" not in sm[0]["spec"]["endpoints"][0]
                ):
                    raise CheckError(
                        f"{label}: expected a ServiceMonitor with bearerTokenSecret"
                    )
            if not opts.no_kubeconform:
                kubeconform(manifest, label)
        except CheckError as err:
            print(f"FAIL {err}", file=sys.stderr)
            failures += 1

    # Null probes are allowed by the schema and must still render.
    try:
        render(
            opts.chart, ["--set", "startupProbe=null", "--set", "livenessProbe=null"]
        )
        print("render with null probes: ok")
    except CheckError as err:
        print(f"FAIL {err}", file=sys.stderr)
        failures += 1

    # A ServiceMonitor without an API key renders without a bearer token.
    try:
        _, docs = render(
            opts.chart,
            [
                "--set",
                "metrics.enabled=true",
                "--set",
                "metrics.serviceMonitor.enabled=true",
            ],
        )
        sm = next(d for d in docs if d.get("kind") == "ServiceMonitor")
        if "bearerTokenSecret" in sm["spec"]["endpoints"][0]:
            raise CheckError(
                "ServiceMonitor without apiKey must not carry bearerTokenSecret"
            )
        print("render serviceMonitor without apiKey: no bearer token")
    except CheckError as err:
        print(f"FAIL {err}", file=sys.stderr)
        failures += 1

    for label, args, needle in FAILURE_CASES:
        proc = helm_template(opts.chart, args)
        if proc.returncode == 0 or needle not in proc.stderr:
            print(
                f"FAIL {label}: expected a render failure mentioning {needle!r}\n{proc.stderr}",
                file=sys.stderr,
            )
            failures += 1
        else:
            print(f"reject {label}: ok")

    if failures:
        print(f"{failures} chart check(s) failed", file=sys.stderr)
        return 1
    print("all chart checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
