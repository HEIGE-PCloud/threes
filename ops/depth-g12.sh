#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
echo "Waiting for the complete teacher and student comparison"
while :; do
    test ! -f results/STOP || exit 0
    status=$(supervisorctl status threes-transfer-g12 || true)
    case "$status" in
        *RUNNING*|*STARTING*) sleep 10 ;;
        *EXITED*) break ;;
        *) echo "Unexpected transfer service state: $status" >&2; exit 1 ;;
    esac
done
# Verify the manifest and matched evaluations before selecting the teacher.
exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_depth
