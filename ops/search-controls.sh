#!/bin/bash
# Run in a dedicated benchmark directory alongside the two original runs.
set -euo pipefail
cd "$(dirname "$0")/.."
python=../threes-lab/.venv/bin/python
revision=$(cat benchmark.revision)
generation=${1:?checkpoint generation required}
seed=${2:-812800000}
games=${3:-2048}
test -e ../swipe-line-v8/run/STOP
until "$python" -c '
import json, sys
from pathlib import Path
root = Path("../swipe-line-v8/run")
live = json.loads((root / "live.json").read_text())
sys.exit(live["phase"] != "Stopped" or live["generation"] != int(sys.argv[1]))
' "$generation"; do
    echo "Waiting for the saved V8 checkpoint"
    sleep 10
done
for simulations in 0 256; do
    for version in 8 7; do
        echo "V$version G$generation $simulations simulations"
        "$python" -Bu -m scripts.jax_zero.line_benchmark \
            "../swipe-line-v$version/run" "$generation" \
            "results/v$version-g$generation-s$simulations" \
            --seed "$seed" --games "$games" --simulations "$simulations" \
            --revision "$revision"
    done
done
