#!/usr/bin/env bash
# Copyright 2025-2026 Lablup Inc.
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

# Package charts/mlxcel for one release and prove the package points at that
# release's image (issue #3487).
#
# Used by the publish-chart job in .github/workflows/release.yml; tested by
# scripts/ci/helm_chart_package_test.sh. Inputs come from the environment so the
# workflow never interpolates the free-text release_tag input into a script:
#
#   RELEASE_TAG   the release tag, vX.Y.Z or vX.Y.Z-<suffix>
#   OUT_DIR       directory the .tgz is written to (created if missing)
#   CHART_DIR     chart source, default charts/mlxcel
#   IMAGE         image repository, default ghcr.io/lablup/mlxcel
#   EVENT_NAME    github.event_name, default release (passed on to
#                 docker_image_tags.sh; it does not change the versioned tag)
#   HELM          helm binary, default helm
#   CHART_NAME    required chart name, default mlxcel (the job pushes and
#                 attests ghcr.io/lablup/charts/mlxcel)
#
# The chart's version and appVersion are set from the tag at package time
# (leading v stripped), whatever Chart.yaml in the tree says, so the published
# chart's default image tag, v<appVersion>-cuda13, is always the image that the
# publish-images job pushed for the same tag. The package is then checked, not
# the source tree: helm show chart must report the version for both fields,
# and every image: line of a default helm template render must equal the
# runtime_tags output of docker_image_tags.sh for the same tag.
#
# Output, in GITHUB_OUTPUT format on stdout:
#
#   chart_version      X.Y.Z[-suffix]
#   chart_file         path of the packaged .tgz
#   image              the image reference the default render uses
#   committed_version  version in the tree's Chart.yaml (informational)

set -euo pipefail

die() {
    echo "error: $*" >&2
    exit 1
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${RELEASE_TAG:?RELEASE_TAG is required}"
: "${OUT_DIR:?OUT_DIR is required}"
CHART_DIR=${CHART_DIR:-charts/mlxcel}
IMAGE=${IMAGE:-ghcr.io/lablup/mlxcel}
EVENT_NAME=${EVENT_NAME:-release}
HELM=${HELM:-helm}

# Same tag rule as docker_image_tags.sh, so a tag that has an image has a chart.
tag_re='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z][0-9A-Za-z.-]*)?$'
[[ $RELEASE_TAG =~ $tag_re ]] || die "release tag '$RELEASE_TAG' is not vX.Y.Z or vX.Y.Z-<suffix>"
[[ -f $CHART_DIR/Chart.yaml ]] || die "no Chart.yaml in '$CHART_DIR'"

version=${RELEASE_TAG#v}

top_level() {
    # Value of a top-level key in Chart.yaml syntax, quotes stripped.
    awk -v k="$1" 'index($0, k ":") == 1 { sub(/^[^:]*:[ \t]*/, ""); gsub(/["'\'' \t\r]/, ""); print; exit }'
}

committed_version=$(top_level version < "$CHART_DIR/Chart.yaml")
chart_name=$(top_level name < "$CHART_DIR/Chart.yaml")
[[ $chart_name == "${CHART_NAME:-mlxcel}" ]] || die "chart name is '$chart_name', want '${CHART_NAME:-mlxcel}' (the push and attestation target)"

expected_image=$(env IMAGE="$IMAGE" RELEASE_TAG="$RELEASE_TAG" EVENT_NAME="$EVENT_NAME" \
    PUBLISHED_TAGS_FILE=/dev/null bash "$script_dir/docker_image_tags.sh" \
    | sed -n 's/^runtime_tags=//p')
[[ -n $expected_image ]] || die "docker_image_tags.sh printed no runtime_tags"

mkdir -p "$OUT_DIR"
chart_file="$OUT_DIR/$chart_name-$version.tgz"
[[ ! -e $chart_file ]] || die "'$chart_file' already exists"

"$HELM" package "$CHART_DIR" --version "$version" --app-version "$version" \
    --destination "$OUT_DIR" >&2
[[ -f $chart_file ]] || die "helm package did not write '$chart_file'"

fail() {
    # A package that disagrees with its tag must not survive to a push.
    rm -f "$chart_file"
    die "$*"
}

meta=$("$HELM" show chart "$chart_file")
got_version=$(top_level version <<< "$meta")
got_app=$(top_level appVersion <<< "$meta")
[[ $got_version == "$version" ]] || fail "packaged version is '$got_version', want '$version'"
[[ $got_app == "$version" ]] || fail "packaged appVersion is '$got_app', want '$version'"

rendered=$("$HELM" template probe "$chart_file") || fail "helm template of the package failed"
images=$(sed -n 's/^[[:space:]]*image:[[:space:]]*//p' <<< "$rendered" | tr -d '"'\''' | sort -u)
[[ -n $images ]] || fail "the default render has no image: line"
if [[ $images != "$expected_image" ]]; then
    fail "the default render uses '${images//$'\n'/, }', want '$expected_image'"
fi

echo "chart_version=$version"
echo "chart_file=$chart_file"
echo "image=$expected_image"
echo "committed_version=$committed_version"
