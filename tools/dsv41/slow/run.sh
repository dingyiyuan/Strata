#!/bin/bash
# usage: run.sh [rounds] [extra engine args...]
set +u
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
set -u
export GPU_LOCK_OWNER=lead ONEAPI_DEVICE_SELECTOR=level_zero:0 DS4_RING_DEP=host SYCL_PROGRAM_COMPILE_OPTIONS=-O3 \
  DS4_AHEAD=0 DS4_ATTN_SLAB=2048 DS4_YOCO_KEEP=160 DS4_EXP_2PHASE=1 DS4_EXP_2PHASE_MINROWS=96 DS4_IX_SLAB_MB=256 \
  DS4_PROF=1 DS4_RING_TLOG=1 DS4_LANE_TLOG=1 R3_TIMEOUT=60
ROUNDS="${1:-5}"; shift || true
export DS4_LANE_BP="${LANE_BP:-1}"
export R3_NQ="${R3_NQ:-10}"
cd /data/strata-new
tools/overnight/gpu_lock.sh take lead
for i in $(seq 1 "$ROUNDS"); do /usr/bin/python3 tools/dsv41/slow/repro.py 1.0 "${TAGP:-r}$i" --profile-readonly "$@"; done
tools/overnight/gpu_lock.sh release lead
systemctl --user start dsv41
echo SLOW_DONE
