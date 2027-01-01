#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
echo "Waiting for matched teacher labels"
while :; do
    test ! -f results/STOP || exit 0
    status=$(supervisorctl status threes-teachers-g12 || true)
    case "$status" in
        *RUNNING*|*STARTING*) sleep 10 ;;
        *EXITED*) break ;;
        *) echo "Teacher service unavailable: $status" >&2; exit 1 ;;
    esac
done
# The Python worker requires an intact, finished label manifest and stopped V8.
exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_transfer
