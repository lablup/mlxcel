#!/usr/bin/env bash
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
#
# Install charts/mlxcel into a namespace that enforces the restricted Pod
# Security Standard on the current cluster (a kind cluster in CI) and assert
# that the API server admits both the Deployment and its Pod.
#
# Pod Security admission rejects Pods, not Deployments: a violating chart still
# installs and the ReplicaSet only records FailedCreate. So this waits for the
# Pod object itself and fails on any FailedCreate event or policy warning. The
# pod is not expected to run (no GPU, and the image may not be pullable).
#
# Usage: scripts/ci/check_helm_chart_kind.sh [chart-dir]

set -euo pipefail

chart="${1:-charts/mlxcel}"
ns="mlxcel-psa-$$"
work="$(mktemp -d "${TMPDIR:-/tmp}/helm-chart-kind.XXXXXX")"
trap 'kubectl delete namespace "$ns" --wait=false >/dev/null 2>&1 || true; rm -rf "$work"' EXIT

kubectl create namespace "$ns"
kubectl label namespace "$ns" \
  pod-security.kubernetes.io/enforce=restricted \
  pod-security.kubernetes.io/warn=restricted

failures=0

# Control: the namespace must reject a pod with no security context, or a
# passing run below proves nothing.
if kubectl run psa-control -n "$ns" --image=registry.k8s.io/pause:3.10 --restart=Never >"$work/control" 2>&1; then
  echo "FAIL control: the namespace admitted an unrestricted pod" >&2
  exit 1
fi
grep -q 'violates PodSecurity' "$work/control" || { cat "$work/control"; exit 1; }
echo "control: unrestricted pod rejected"

# release name, then helm value arguments
check_release() {
  local release="$1"
  shift
  echo "== $release: $*"
  if ! helm install "$release" "$chart" -n "$ns" -f "$chart/ci/kind-values.yaml" "$@" >"$work/$release.out" 2>&1; then
    cat "$work/$release.out"
    echo "FAIL $release: helm install failed" >&2
    failures=$((failures + 1))
    return
  fi
  if grep -qi 'violate' "$work/$release.out"; then
    cat "$work/$release.out"
    echo "FAIL $release: Pod Security warning on install" >&2
    failures=$((failures + 1))
  fi

  # The same manifest through a server-side dry run, for the workload warning.
  helm get manifest "$release" -n "$ns" | kubectl apply -n "$ns" --dry-run=server -f - >/dev/null 2>"$work/$release.dry"
  if grep -qi 'violate' "$work/$release.dry"; then
    cat "$work/$release.dry"
    echo "FAIL $release: Pod Security warning on dry run" >&2
    failures=$((failures + 1))
  fi

  local selector="app.kubernetes.io/instance=$release"
  local pod=""
  for _ in $(seq 1 30); do
    pod="$(kubectl get pod -n "$ns" -l "$selector" -o name 2>/dev/null | head -n1)"
    [ -n "$pod" ] && break
    if kubectl get events -n "$ns" --field-selector reason=FailedCreate -o name 2>/dev/null | grep -q .; then
      break
    fi
    sleep 2
  done
  if kubectl get events -n "$ns" --field-selector reason=FailedCreate -o custom-columns=MSG:.message --no-headers 2>/dev/null | grep "$release" ; then
    echo "FAIL $release: the ReplicaSet could not create its Pod" >&2
    failures=$((failures + 1))
  elif [ -z "$pod" ]; then
    echo "FAIL $release: no Pod was created within 60 s" >&2
    failures=$((failures + 1))
  else
    echo "admitted: $pod"
  fi
  kubectl get deploy,pod -n "$ns" -l "$selector"
}

check_release default
check_release hf -f "$chart/ci/hf-values.yaml"
check_release pvc --set model.source=pvc --set cache.persistence.size=1Gi
check_release router -f "$chart/ci/router-values.yaml"

if [ "$failures" -ne 0 ]; then
  echo "$failures kind check(s) failed" >&2
  exit 1
fi
echo "all releases admitted under restricted Pod Security"
