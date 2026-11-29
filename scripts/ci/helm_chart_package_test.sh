#!/usr/bin/env bash
# Coverage for scripts/ci/helm_chart_package.sh (issue #3487). Needs helm.
#
# The published chart's default image is v<appVersion>-cuda13. If the packaged
# version, appVersion and that image tag disagree, `helm install` of a release
# chart pulls an image that was never pushed, and nothing fails until a user
# tries it. Each case packages the real chart for one release situation and
# asserts the packaged metadata and the rendered image, and the negative cases
# prove the check rejects a package that disagrees.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
under_test="$script_dir/helm_chart_package.sh"
chart="$repo_root/charts/mlxcel"
HELM=${HELM:-helm}
command -v "$HELM" >/dev/null || { echo "error: '$HELM' not found" >&2; exit 1; }

work="$(mktemp -d "${TMPDIR:-/tmp}/helm-chart-package-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

failures=0
n=0

run_pkg() {
    # run_pkg <out dir> VAR=value ...; prints the script's combined output.
    local out=$1
    shift
    env -i PATH="$PATH" HOME="$work/home" HELM="$HELM" OUT_DIR="$out" \
        CHART_DIR="${CHART:-$chart}" "$@" bash "$under_test" 2>&1
}

# expect <name> <tag> <want version> <want image> -- VAR=value ...
expect() {
    local name=$1 tag=$2 want_version=$3 want_image=$4
    shift 5
    n=$((n + 1))
    local out="$work/out$n" got
    if ! got=$(run_pkg "$out" RELEASE_TAG="$tag" "$@"); then
        echo "FAIL $name: script exited non-zero: $got"
        failures=$((failures + 1))
        return
    fi
    local file="$out/mlxcel-$want_version.tgz"
    local meta image_lines
    meta=$("$HELM" show chart "$file" 2>&1) || {
        echo "FAIL $name: no package at $file: $got"
        failures=$((failures + 1))
        return
    }
    image_lines=$("$HELM" template t "$file" | sed -n 's/^[[:space:]]*image:[[:space:]]*//p' | tr -d '"' | sort -u)
    local problems=()
    grep -qx "version: $want_version" <<< "$meta" || problems+=("version")
    grep -qxE "appVersion: \"?$want_version\"?" <<< "$meta" || problems+=("appVersion")
    [[ $image_lines == "$want_image" ]] || problems+=("image ($image_lines)")
    grep -qx "chart_version=$want_version" <<< "$got" || problems+=("chart_version output")
    grep -qx "chart_file=$file" <<< "$got" || problems+=("chart_file output")
    grep -qx "image=$want_image" <<< "$got" || problems+=("image output")
    if ((${#problems[@]})); then
        echo "FAIL $name: ${problems[*]}"
        echo "  output: ${got//$'\n'/$'\n'          }"
        failures=$((failures + 1))
        return
    fi
    echo "ok   $name"
}

# expect_reject <name> <stderr substring> -- VAR=value ...
expect_reject() {
    local name=$1 want=$2
    shift 3
    n=$((n + 1))
    local out="$work/out$n" got
    if got=$(run_pkg "$out" "$@"); then
        echo "FAIL $name: script accepted the input: $got"
        failures=$((failures + 1))
        return
    fi
    if [[ $got != *"$want"* ]]; then
        echo "FAIL $name: wrong error"
        echo "  want substring: $want"
        echo "  got: $got"
        failures=$((failures + 1))
        return
    fi
    if compgen -G "$out/*.tgz" >/dev/null; then
        echo "FAIL $name: a package was left behind in $out"
        failures=$((failures + 1))
        return
    fi
    echo "ok   $name"
}

img=ghcr.io/lablup/mlxcel
committed_before=$(cksum < "$chart/Chart.yaml")

expect "release, stable" v1.2.3 1.2.3 "$img:v1.2.3-cuda13" -- EVENT_NAME=release
expect "release, prerelease" v0.9.0-rc.1 0.9.0-rc.1 "$img:v0.9.0-rc.1-cuda13" -- EVENT_NAME=release
expect "release, beta with dotted suffix" v0.10.0-beta.12 0.10.0-beta.12 "$img:v0.10.0-beta.12-cuda13" -- EVENT_NAME=release
expect "dispatch, test tag" v0.0.0-chart.1 0.0.0-chart.1 "$img:v0.0.0-chart.1-cuda13" -- EVENT_NAME=workflow_dispatch
expect "dispatch, stable tag" v2.0.0 2.0.0 "$img:v2.0.0-cuda13" -- EVENT_NAME=workflow_dispatch

# The tree's Chart.yaml version is reported, never used for the package.
n=$((n + 1))
got=$(run_pkg "$work/out$n" RELEASE_TAG=v3.1.4)
committed=$(sed -n 's/^version:[[:space:]]*//p' "$chart/Chart.yaml" | tr -d '"')
if grep -qx "committed_version=$committed" <<< "$got" && grep -qx "chart_version=3.1.4" <<< "$got"; then
    echo "ok   committed version reported, tag version packaged"
else
    echo "FAIL committed version: $got"
    failures=$((failures + 1))
fi

expect_reject "tag without v" "is not vX.Y.Z" -- RELEASE_TAG=1.2.3
expect_reject "tag without patch" "is not vX.Y.Z" -- RELEASE_TAG=v1.2
expect_reject "tag with trailing space" "is not vX.Y.Z" -- "RELEASE_TAG=v1.2.3 "
expect_reject "tag with shell metacharacters" "is not vX.Y.Z" -- 'RELEASE_TAG=v1.2.3;id'
expect_reject "tag with leading zero" "is not vX.Y.Z" -- RELEASE_TAG=v01.2.3
expect_reject "empty tag" "RELEASE_TAG is required" -- RELEASE_TAG=
expect_reject "tree without the chart" "no Chart.yaml" -- RELEASE_TAG=v1.2.3 CHART_DIR="$work/none"

# Negative: a chart whose default image tag no longer follows appVersion must
# be rejected after packaging, and the package removed.
cp -R "$chart" "$work/pinned"
sed -i.bak 's/^  tag: ""$/  tag: "latest-cuda13"/' "$work/pinned/values.yaml"
grep -q '^  tag: "latest-cuda13"$' "$work/pinned/values.yaml" || { echo "error: could not pin the image tag in the copy" >&2; exit 1; }
CHART="$work/pinned" expect_reject "default image tag not derived from appVersion" "want '$img:v1.2.3-cuda13'" -- RELEASE_TAG=v1.2.3

# Negative: a renamed chart would be pushed somewhere the attestation does not cover.
cp -R "$chart" "$work/renamed"
sed -i.bak 's/^name: mlxcel$/name: other/' "$work/renamed/Chart.yaml"
CHART="$work/renamed" expect_reject "chart renamed" "chart name is 'other'" -- RELEASE_TAG=v1.2.3

# Negative: an image repository that differs from the one publish-images pushes.
expect_reject "image repository mismatch" "want 'ghcr.io/example/other:v1.2.3-cuda13'" -- RELEASE_TAG=v1.2.3 IMAGE=ghcr.io/example/other

if [[ $(cksum < "$chart/Chart.yaml") != "$committed_before" ]]; then
    echo "FAIL packaging modified charts/mlxcel/Chart.yaml"
    failures=$((failures + 1))
fi

if ((failures)); then
    echo "$failures case(s) failed"
    exit 1
fi
echo "all cases passed"
