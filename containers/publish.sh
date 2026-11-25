#!/bin/sh
# Push the published image to Docker Hub as a public image.
# Usage: ./publish.sh [tag]    (default: the commit recorded in director-study:latest)
# Needs `podman login docker.io` first; the logged-in user is the namespace.
# The pushed name is docker.io/<user>/director-study:<tag>.
set -e
DOCKERHUB_USER=$(podman login --get-login docker.io) || { echo "not logged in: podman login docker.io"; exit 1; }
TAG=${1:-$(podman run --rm director-study:latest sed -n 's/^commit=//p' /work/VERSION)}
REMOTE=docker.io/$DOCKERHUB_USER/director-study
DIGEST_FILE=$(mktemp)
podman push --digestfile "$DIGEST_FILE" "director-study:$TAG" "$REMOTE:$TAG"
podman push "director-study:$TAG" "$REMOTE:latest"
echo "pushed $REMOTE:$TAG digest $(cat "$DIGEST_FILE")"
rm -f "$DIGEST_FILE"
