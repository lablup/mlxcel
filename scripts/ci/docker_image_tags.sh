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

# Compute the CUDA container image tags for one release (issue #3485).
#
# Used by the publish-images job in .github/workflows/release.yml; tested by
# scripts/ci/docker_image_tags_test.sh. Inputs come from the environment so the
# workflow never interpolates the free-text release_tag input into a script:
#
#   IMAGE                 image name, e.g. ghcr.io/lablup/mlxcel
#   RELEASE_TAG           the release tag, vX.Y.Z or vX.Y.Z-<suffix>
#   EVENT_NAME            github.event_name (release or workflow_dispatch)
#   PROMOTE_RESULT        needs.promote-release.result (success, skipped, ...)
#   RELEASE_PRERELEASE    github.event.release.prerelease (true, false or empty)
#   PUBLISHED_TAGS_FILE   file with the tag of every non-draft release, one
#                         per line (the current tag may or may not be listed)
#
# Output, in GITHUB_OUTPUT format on stdout:
#
#   runtime_tags          <image>:<tag>-cuda13
#   debug_tags            <image>:<tag>-cuda13-debug
#   runtime_alias_tags    moving tags for runtime, comma separated, may be empty
#   debug_alias_tags      the same for debug
#
# Versioned tags are pushed for every published tag. The moving tags
# (vX.Y-cuda13 and latest-cuda13, plus -debug) are added only when all hold:
#   - the event is a real release (a workflow_dispatch never moves them);
#   - the tag is a stable vX.Y.Z (any hyphen suffix is a prerelease, not just
#     alpha, beta and rc, so v0.0.0-docker.1 never moves latest);
#   - the release is a full release: promote-release succeeded, or it was
#     published as a full release to begin with. The prerelease flag of the
#     event alone cannot decide this, because releases are published as
#     prereleases and promoted after the build jobs pass;
#   - the tag is the highest stable release (for latest) or the highest stable
#     release of its X.Y (for vX.Y). A patch release of an older minor, or a
#     re-run of an older tag, therefore leaves latest where it is.

set -euo pipefail

die() {
    echo "error: $*" >&2
    exit 1
}

: "${IMAGE:?IMAGE is required}"
: "${RELEASE_TAG:?RELEASE_TAG is required}"
: "${EVENT_NAME:?EVENT_NAME is required}"
PROMOTE_RESULT=${PROMOTE_RESULT:-}
RELEASE_PRERELEASE=${RELEASE_PRERELEASE:-}
PUBLISHED_TAGS_FILE=${PUBLISHED_TAGS_FILE:-/dev/null}

stable_re='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'
# A Docker tag allows [A-Za-z0-9_.-] up to 128 characters; the longest suffix
# added here is "-cuda13-debug" (13), so the release tag may use 115.
tag_re='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z][0-9A-Za-z.-]*)?$'

[[ $RELEASE_TAG =~ $tag_re ]] || die "release tag '$RELEASE_TAG' is not vX.Y.Z or vX.Y.Z-<suffix>"
(( ${#RELEASE_TAG} <= 115 )) || die "release tag '$RELEASE_TAG' is longer than 115 characters"
[[ $IMAGE =~ ^[a-z0-9]+([._/-][a-z0-9]+)*(:[0-9]+)?(/[a-z0-9]+([._-][a-z0-9]+)*)*$ ]] \
    || die "image name '$IMAGE' is not a valid lowercase image reference"
[[ -r $PUBLISHED_TAGS_FILE ]] || die "cannot read PUBLISHED_TAGS_FILE '$PUBLISHED_TAGS_FILE'"

# Highest stable tag among the published ones plus this one, optionally
# restricted to tags starting with a prefix such as "v0.9.".
highest_stable() {
    local prefix=$1
    { cat "$PUBLISHED_TAGS_FILE"; echo; echo "$RELEASE_TAG"; } \
        | tr -d '\r' \
        | grep -E "$stable_re" \
        | awk -v p="$prefix" 'index($0, p) == 1' \
        | sed 's/^v//' \
        | sort -t. -k1,1n -k2,2n -k3,3n \
        | tail -n 1 \
        | sed 's/^/v/'
}

runtime_alias=()
debug_alias=()

full_release=false
if [[ $PROMOTE_RESULT == success || $RELEASE_PRERELEASE == false ]]; then
    full_release=true
fi

if [[ $EVENT_NAME == release && $RELEASE_TAG =~ $stable_re && $full_release == true ]]; then
    minor=${RELEASE_TAG%.*}
    if [[ $(highest_stable "$minor.") == "$RELEASE_TAG" ]]; then
        runtime_alias+=("$IMAGE:$minor-cuda13")
        debug_alias+=("$IMAGE:$minor-cuda13-debug")
    fi
    if [[ $(highest_stable "v") == "$RELEASE_TAG" ]]; then
        runtime_alias+=("$IMAGE:latest-cuda13")
        debug_alias+=("$IMAGE:latest-cuda13-debug")
    fi
fi

join() {
    local IFS=,
    echo "$*"
}

echo "runtime_tags=$IMAGE:$RELEASE_TAG-cuda13"
echo "debug_tags=$IMAGE:$RELEASE_TAG-cuda13-debug"
echo "runtime_alias_tags=$(join "${runtime_alias[@]+"${runtime_alias[@]}"}")"
echo "debug_alias_tags=$(join "${debug_alias[@]+"${debug_alias[@]}"}")"
