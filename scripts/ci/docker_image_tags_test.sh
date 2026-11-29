#!/usr/bin/env bash
# Deterministic coverage for scripts/ci/docker_image_tags.sh (issue #3485).
#
# The moving tags (latest-cuda13, vX.Y-cuda13 and their -debug twins) are the
# part that can go wrong silently: a prerelease or a backport that moves
# latest-cuda13 ships the wrong image to everyone who pulls the default tag,
# and nothing fails. Each case runs the script with the inputs of one release
# situation and asserts the exact output.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
under_test="$script_dir/docker_image_tags.sh"

work="$(mktemp -d "${TMPDIR:-/tmp}/docker-image-tags-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

failures=0
img=ghcr.io/lablup/mlxcel

# The published releases as of v0.9.0-beta.3 plus an older v0.7.2 for the
# backport case. Betas were promoted to full releases, so
# the list carries them even though they must never move a stable tag.
cat > "$work/published" <<'TAGS'
v0.9.0-beta.3
v0.9.0-beta.2
v0.9.0-beta.1
v0.8.1
v0.8.0
v0.7.2
TAGS

# expect <name> <expected output> -- VAR=value ...
expect() {
    local name=$1 want=$2
    shift 3
    local got
    if ! got=$(env -i PATH="$PATH" IMAGE="$img" PUBLISHED_TAGS_FILE="$work/published" "$@" bash "$under_test" 2>&1); then
        echo "FAIL $name: script exited non-zero: $got"
        failures=$((failures + 1))
        return
    fi
    if [[ $got != "$want" ]]; then
        echo "FAIL $name"
        echo "  want: ${want//$'\n'/$'\n'        }"
        echo "  got:  ${got//$'\n'/$'\n'        }"
        failures=$((failures + 1))
        return
    fi
    echo "ok   $name"
}

# expect_reject <name> <stderr substring> -- VAR=value ...
expect_reject() {
    local name=$1 want=$2
    shift 3
    local got
    if got=$(env -i PATH="$PATH" IMAGE="$img" PUBLISHED_TAGS_FILE="$work/published" "$@" bash "$under_test" 2>&1); then
        echo "FAIL $name: script accepted the input: $got"
        failures=$((failures + 1))
        return
    fi
    if [[ $got != *"$want"* ]]; then
        echo "FAIL $name: wrong message: $got"
        failures=$((failures + 1))
        return
    fi
    echo "ok   $name"
}

versioned_only() {
    printf 'runtime_tags=%s:%s-cuda13\ndebug_tags=%s:%s-cuda13-debug\nruntime_alias_tags=\ndebug_alias_tags=' \
        "$img" "$1" "$img" "$1"
}

# A new stable release, published as a prerelease and promoted: everything moves.
expect "stable release promoted" "runtime_tags=$img:v0.9.0-cuda13
debug_tags=$img:v0.9.0-cuda13-debug
runtime_alias_tags=$img:v0.9-cuda13,$img:latest-cuda13
debug_alias_tags=$img:v0.9-cuda13-debug,$img:latest-cuda13-debug" -- \
    RELEASE_TAG=v0.9.0 EVENT_NAME=release PROMOTE_RESULT=success RELEASE_PRERELEASE=true

# Published directly as a full release: promote-release is skipped, still moves.
expect "stable release published as full release" "runtime_tags=$img:v0.9.0-cuda13
debug_tags=$img:v0.9.0-cuda13-debug
runtime_alias_tags=$img:v0.9-cuda13,$img:latest-cuda13
debug_alias_tags=$img:v0.9-cuda13-debug,$img:latest-cuda13-debug" -- \
    RELEASE_TAG=v0.9.0 EVENT_NAME=release PROMOTE_RESULT=skipped RELEASE_PRERELEASE=false

# The macOS build failed, so promote-release was skipped and the release stays
# a prerelease: versioned tags only.
expect "stable release not promoted" "$(versioned_only v0.9.0)" -- \
    RELEASE_TAG=v0.9.0 EVENT_NAME=release PROMOTE_RESULT=skipped RELEASE_PRERELEASE=true
expect "stable release promote failed" "$(versioned_only v0.9.0)" -- \
    RELEASE_TAG=v0.9.0 EVENT_NAME=release PROMOTE_RESULT=failure RELEASE_PRERELEASE=true

# Prereleases never move a stable tag, promoted or not, whatever the suffix.
expect "beta release promoted" "$(versioned_only v0.9.0-beta.4)" -- \
    RELEASE_TAG=v0.9.0-beta.4 EVENT_NAME=release PROMOTE_RESULT=success RELEASE_PRERELEASE=true
expect "rc release" "$(versioned_only v1.0.0-rc.1)" -- \
    RELEASE_TAG=v1.0.0-rc.1 EVENT_NAME=release PROMOTE_RESULT=skipped RELEASE_PRERELEASE=false
expect "other suffix release" "$(versioned_only v0.0.0-docker.1)" -- \
    RELEASE_TAG=v0.0.0-docker.1 EVENT_NAME=release PROMOTE_RESULT=success RELEASE_PRERELEASE=true

# workflow_dispatch never moves latest, even for the newest stable tag.
expect "dispatch of a test prerelease" "$(versioned_only v0.0.0-docker.1)" -- \
    RELEASE_TAG=v0.0.0-docker.1 EVENT_NAME=workflow_dispatch
expect "dispatch of the newest stable tag" "$(versioned_only v0.8.1)" -- \
    RELEASE_TAG=v0.8.1 EVENT_NAME=workflow_dispatch

# Re-running the release event of the current latest moves the tags onto the
# rebuilt image again (same tag, accepted by the issue).
expect "re-run of the current latest" "runtime_tags=$img:v0.8.1-cuda13
debug_tags=$img:v0.8.1-cuda13-debug
runtime_alias_tags=$img:v0.8-cuda13,$img:latest-cuda13
debug_alias_tags=$img:v0.8-cuda13-debug,$img:latest-cuda13-debug" -- \
    RELEASE_TAG=v0.8.1 EVENT_NAME=release PROMOTE_RESULT=skipped RELEASE_PRERELEASE=false

# Re-running an older patch of the same minor moves nothing.
expect "re-run of an older patch" "$(versioned_only v0.8.0)" -- \
    RELEASE_TAG=v0.8.0 EVENT_NAME=release PROMOTE_RESULT=skipped RELEASE_PRERELEASE=false

# A backport patch to an older minor moves its minor tag but not latest.
expect "backport patch of an older minor" "runtime_tags=$img:v0.7.3-cuda13
debug_tags=$img:v0.7.3-cuda13-debug
runtime_alias_tags=$img:v0.7-cuda13
debug_alias_tags=$img:v0.7-cuda13-debug" -- \
    RELEASE_TAG=v0.7.3 EVENT_NAME=release PROMOTE_RESULT=success RELEASE_PRERELEASE=true

# Numeric, not lexical, ordering: v0.10.0 is newer than v0.9.x.
printf 'v0.9.9\nv0.10.0\n' >> "$work/published"
expect "numeric ordering keeps v0.10.0 as latest" "runtime_tags=$img:v0.9.10-cuda13
debug_tags=$img:v0.9.10-cuda13-debug
runtime_alias_tags=$img:v0.9-cuda13
debug_alias_tags=$img:v0.9-cuda13-debug" -- \
    RELEASE_TAG=v0.9.10 EVENT_NAME=release PROMOTE_RESULT=success RELEASE_PRERELEASE=true

# Malformed tags are rejected before they reach a docker reference.
expect_reject "tag without v" "is not vX.Y.Z" -- RELEASE_TAG=0.9.0 EVENT_NAME=release
expect_reject "tag with shell metacharacters" "is not vX.Y.Z" -- RELEASE_TAG='v0.9.0;id' EVENT_NAME=release
expect_reject "tag with a slash" "is not vX.Y.Z" -- RELEASE_TAG='v0.9.0/x' EVENT_NAME=release
expect_reject "two-part version" "is not vX.Y.Z" -- RELEASE_TAG=v0.9 EVENT_NAME=release
expect_reject "leading zero" "is not vX.Y.Z" -- RELEASE_TAG=v0.09.0 EVENT_NAME=release
expect_reject "empty tag" "RELEASE_TAG is required" -- RELEASE_TAG= EVENT_NAME=release
expect_reject "uppercase image" "not a valid lowercase image reference" -- IMAGE=ghcr.io/Lablup/mlxcel RELEASE_TAG=v0.9.0 EVENT_NAME=release

if (( failures > 0 )); then
    echo "$failures case(s) failed"
    exit 1
fi
echo "all cases passed"
