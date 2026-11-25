#!/bin/sh
# Build the published image director-study:<commit> from the local director-tf (./build.sh).
# Usage: ./build_study.sh [tag]   (default tag: the short commit, "-dirty-<UTC time>" if the
#                                  code has uncommitted changes)
# Stages a build context with the code the image carries, so nothing else of the checkout
# (runs, .venv, .git) reaches the image.
set -e
cd "$(dirname "$0")/.."
BASE=${BASE:-localhost/director-tf}
COMMIT=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain -- original-repo study checks containers/Containerfile.study)" ] || COMMIT="$COMMIT-dirty-$(date -u +%Y%m%d%H%M%S)"
TAG=${1:-$COMMIT}
CONTEXT=$(mktemp -d)
trap 'rm -rf "$CONTEXT"' EXIT
cp -r original-repo/embodied "$CONTEXT/embodied"
cp -r study "$CONTEXT/study"
mkdir -p "$CONTEXT/checks" && cp checks/*.py checks/*.sh checks/README.md "$CONTEXT/checks/"
find "$CONTEXT" -name __pycache__ -prune -exec rm -rf {} +
echo "Building director-study:$TAG from $BASE (code at $COMMIT)"
podman build -f containers/Containerfile.study -t "director-study:$TAG" \
  --build-arg BASE="$BASE" --build-arg COMMIT="$COMMIT" --build-arg BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CONTEXT"
podman tag "director-study:$TAG" director-study:latest
podman run --rm "director-study:$TAG" sh -c 'cat /work/VERSION; python3 -c "import director, wrapper, embodied; print(\"imports ok\")"; rclone version | head -1; which train.sh eval_a.sh eval_b.sh export.sh'
