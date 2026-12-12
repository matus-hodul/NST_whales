#!/usr/bin/env bash
# Run a Python script of this workspace in the verified TF container (pinned digest), no network.
# Always called through lab_exec.sh (with --gpu when GPU is passed). Usage: tools/crun.sh [--gpu] script.py [args...]
# Mounts: workspace rw at its host path; TASK-003 workspace and the VGG16 weight folder read-only.
# Repository edit: the lab paths and the lab user/group id are now environment variables (below); the path
# configuration file (NST_WHALES_PATHS) is mounted read-only and passed into the container. Nothing else changed.
set -u
IMG=nvcr.io/nvidia/tensorflow@sha256:c83b37d26f19ab00d8a13cf974edd079c3d099918ec3110c304a989d6e2f75d5
WS=${NSTW_WORKDIR:?set NSTW_WORKDIR to the working directory of this step (absolute path)}
T3=${NSTW_TEST_TILES_WORKDIR:?set NSTW_TEST_TILES_WORKDIR to the test-tile working directory (absolute path)}
WT=${NSTW_VGG16_WEIGHTS_DIR:?set NSTW_VGG16_WEIGHTS_DIR to the folder holding the VGG16 notop weight file}
CFG=${NST_WHALES_PATHS:?set NST_WHALES_PATHS to your copy of config/paths.example.json}
DUSER=${NSTW_DOCKER_USER:-$(id -u):$(id -g)}
GPU=()
if [ "${1:-}" = "--gpu" ]; then GPU=(--gpus all); shift; fi
exec docker run --rm "${GPU[@]}" --network none --user "$DUSER" --shm-size 2g \
  -e HOME=/tmp -e TF_CPP_MIN_LOG_LEVEL=1 -e PYTHONHASHSEED=0 -e TF_ENABLE_ONEDNN_OPTS=0 -e NST_WHALES_PATHS="$CFG" \
  -v "$WS:$WS" -v "$T3:$T3:ro" -v "$WT:$WT:ro" -v "$CFG:$CFG:ro" -w "$WS" "$IMG" python "$@"
