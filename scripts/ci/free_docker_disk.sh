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

# Make room for docker/Dockerfile.cuda builds on a GitHub-hosted Ubuntu runner
# (issue #3485). Run before docker/setup-buildx-action creates its builder.
#
# A dry run on spark1 measured the buildx builder at 28.9 GB after the
# two-platform runtime build and 47.5 GB after the two-platform debug build
# (the cudnn-devel image of each arch). To make room, this removes the
# preinstalled SDKs no image build uses and, when the runner has a larger
# scratch disk at /mnt, moves Docker's data root there. Nothing on the runner
# is needed afterwards, so nothing is restored.

set -euo pipefail

# It deletes system directories with sudo and prunes every Docker object, which
# is only acceptable on a throwaway hosted runner, never on a self-hosted one.
if [ "${RUNNER_ENVIRONMENT:-}" != github-hosted ]; then
    echo "error: free_docker_disk.sh runs only on GitHub-hosted runners (RUNNER_ENVIRONMENT=${RUNNER_ENVIRONMENT:-unset})" >&2
    exit 1
fi

df -h / /mnt 2>/dev/null || df -h /

sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /usr/local/.ghcup \
    /opt/hostedtoolcache/CodeQL /usr/local/share/boost
docker system prune -af >/dev/null

avail_kb() { df --output=avail -k "$1" | tail -n 1 | tr -d ' '; }

if [ -d /mnt ] && [ "$(avail_kb /mnt)" -gt "$(avail_kb /)" ]; then
    echo "Moving the Docker data root to /mnt/docker"
    sudo systemctl stop docker.socket docker.service
    sudo mkdir -p /mnt/docker /etc/docker
    conf=/etc/docker/daemon.json
    if [ -s "$conf" ]; then
        sudo jq '. + {"data-root": "/mnt/docker"}' "$conf" | sudo tee "$conf.new" >/dev/null
    else
        echo '{"data-root": "/mnt/docker"}' | sudo tee "$conf.new" >/dev/null
    fi
    sudo mv "$conf.new" "$conf"
    sudo systemctl start docker.service
    [ "$(docker info --format '{{.DockerRootDir}}')" = /mnt/docker ] \
        || { echo "error: Docker did not move its data root to /mnt/docker" >&2; exit 1; }
fi

df -h / /mnt 2>/dev/null || df -h /
