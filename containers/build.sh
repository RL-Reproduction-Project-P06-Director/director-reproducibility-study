#!/bin/sh
# Build the environment image localhost/director-tf. Needs network: the TF base
# image by digest, PyPI by hash, the Lab sources and bazelisk from GitHub.
# The Lab build (Bazel) takes most of the time.
set -e
cd "$(dirname "$0")"
podman build -f Containerfile -t director-tf .
