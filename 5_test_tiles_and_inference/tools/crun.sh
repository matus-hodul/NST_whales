#!/usr/bin/env bash
# TASK-006 copy of TASK-004 tools/crun.sh (ref_t004/tools/crun.sh). Changes: rw mount = this workspace; TASK-004 added
# read-only (models loaded by path). Same pinned image digest, --network none, same user and environment.
# Always called through lab_exec.sh (with --gpu when GPU is passed). Usage: tools/crun.sh [--gpu] script.py [args...]
# Repository edit: the lab paths and the lab user/group id are now environment variables (below); the path
# configuration file (NST_WHALES_PATHS) is mounted read-only and passed into the container. Nothing else changed.
set -u
IMG=nvcr.io/nvidia/tensorflow@sha256:c83b37d26f19ab00d8a13cf974edd079c3d099918ec3110c304a989d6e2f75d5
WS=${NSTW_WORKDIR:?set NSTW_WORKDIR to the working directory of this step (absolute path)}
T4=${NSTW_TRAINING_WORKDIR:?set NSTW_TRAINING_WORKDIR to the detector-training working directory (holds models/)}
T3=${NSTW_TEST_TILES_WORKDIR:?set NSTW_TEST_TILES_WORKDIR to the test-tile working directory (holds cache/pre224_*.npy)}
WT=${NSTW_VGG16_WEIGHTS_DIR:?set NSTW_VGG16_WEIGHTS_DIR to the folder holding the VGG16 notop weight file}
CFG=${NST_WHALES_PATHS:?set NST_WHALES_PATHS to your copy of config/paths.example.json}
DUSER=${NSTW_DOCKER_USER:-$(id -u):$(id -g)}
GPU=()
if [ "${1:-}" = "--gpu" ]; then GPU=(--gpus all); shift; fi
exec docker run --rm "${GPU[@]}" --network none --user "$DUSER" --shm-size 2g \
  -e HOME=/tmp -e TF_CPP_MIN_LOG_LEVEL=1 -e PYTHONHASHSEED=0 -e TF_ENABLE_ONEDNN_OPTS=0 -e NST_WHALES_PATHS="$CFG" \
  -v "$WS:$WS" -v "$T4:$T4:ro" -v "$T3:$T3:ro" -v "$WT:$WT:ro" -v "$CFG:$CFG:ro" -w "$WS" "$IMG" python "$@"
