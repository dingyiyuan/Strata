#!/bin/bash
# [lead r18] Stop the dsv41 engine WITHOUT wedging the Arc GPU.
#
# WHY THIS EXISTS (2026-11-17 incident): `kill <pid>` sends SIGTERM, but the engine IGNORES SIGTERM
# (the systemd unit says `KillSignal=SIGINT` for exactly this reason). A kill that "does nothing" gets
# followed by a SIGKILL while a GPU job is in flight, which leaves a dangling dma_fence; the next GPU
# job then times out, the driver resets four times and declares the device wedged.
# Recovery from that is a machine reboot. Do not repeat it.
#
# The only safe paths are: systemd stop (SIGINT + the wrapper's shutdown), or SIGINT + wait.
set -u

if systemctl --user is-active --quiet dsv41.service 2>/dev/null; then
    echo "stopping dsv41.service (SIGINT via systemd) ..."
    systemctl --user stop dsv41.service
    echo "stopped."
    exit 0
fi

PIDS=$(pgrep -f 'strata-dsv41 --serve' || true)
if [ -z "$PIDS" ]; then
    echo "no engine running."
    exit 0
fi

for P in $PIDS; do
    echo "SIGINT -> $P (the engine handles SIGINT; it ignores SIGTERM)"
    kill -INT "$P" 2>/dev/null
done

# Wait for a clean exit. NEVER escalate to SIGKILL: that is what wedges the GPU.
for _ in $(seq 1 90); do
    alive=""
    for P in $PIDS; do kill -0 "$P" 2>/dev/null && alive="$alive $P"; done
    [ -z "$alive" ] && { echo "stopped cleanly."; exit 0; }
    sleep 2
done

echo "STILL RUNNING after 180s:$alive"
echo "Do NOT kill -9. A GPU job may be in flight; a hard kill can wedge the Arc (needs a reboot)."
echo "Options: wait longer, or reboot the machine."
exit 1
