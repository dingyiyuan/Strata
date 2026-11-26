#!/bin/bash
# 用法: tools/dsv41/start_dsv41.sh <config> <outlog>
# 注意: 停引擎只能走 tools/dsv41/safe_stop.sh (SIGINT), 绝不要 kill (引擎忽略 SIGTERM)
CFG=${1:?config}
OUT=${2:?outlog}
cd "$(dirname "$0")/../.." 2>/dev/null || cd /data/strata-new
export GPU_LOCK_OWNER=lead
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
exec /usr/bin/python3 -m serve.server --engine strata --config "$CFG" \
  --host 0.0.0.0 --port 8160 \
  --api-key sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz \
  --lazy --idle-unload 3600 > "$OUT" 2>&1
