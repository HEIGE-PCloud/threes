#!/bin/bash
# No CUDA context until the existing five-student study releases the device.
set -euo pipefail
cd "$(dirname "$0")/.."
python=../threes-lab/.venv/bin/python
mkdir -p results
while true; do
    test ! -e results/STOP || exit 0
    test -e ../swipe-line-v8/run/STOP
    state=$(supervisorctl status threes-distill-g12 || true)
    case "$state" in
        *RUNNING*|*STARTING*|*STOPPING*) echo "Waiting for distillation"; sleep 15 ;;
        *EXITED*) break ;;
        *) echo "Unexpected distillation status $state"; exit 1 ;;
    esac
done
"$python" -B -c '
import json
from pathlib import Path
root=Path("../swipe-distill-g12/results")
if json.loads((root/"live.json").read_text())["phase"] != "Complete":
    raise RuntimeError("previous study stopped early")
'
exec "$python" -Bu -m scripts.jax_zero.line_boost_trial
