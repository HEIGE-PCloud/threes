#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python=../threes-lab/.venv/bin/python
revision=$(cat study.revision)
mkdir -p results
if ! grep -qs '"Complete"' results/live.json; then
    "$python" -Bu -m scripts.jax_zero.line_noise
fi
for sims in 512 1024; do
    test ! -e results/STOP || exit 0
    "$python" -B -c 'from scripts.jax_zero.line_noise import guard; guard()'
    dir="results/v8-g12-s$sims"
    if ! test -f "$dir/report.json"; then
        echo "Starting $sims simulations per move"
        "$python" -Bu -m scripts.jax_zero.line_benchmark ../swipe-line-v8/run 12 "$dir" \
            --seed 812800000 --games 2048 --simulations "$sims" --revision "$revision"
    fi
    "$python" -B -c 'from pathlib import Path; import sys; from scripts.jax_zero.line_noise import control; control(Path(sys.argv[1]), int(sys.argv[2]))' "$dir" "$sims"
done
echo "Paired gameplay complete"
