#!/bin/bash
# Separate code checkout. The controls finish before any second process uses CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
python=../threes-lab/.venv/bin/python
revision=$(cat benchmark.revision)
results=../swipe-search-g12/results
while supervisorctl status threes-search-controls | grep -qE 'RUNNING|STARTING'; do
    echo "Waiting for the frozen controls"
    sleep 20
done
test -e ../swipe-line-v8/run/STOP
for control in v8-g12-s0 v7-g12-s0 v8-g12-s256 v7-g12-s256; do
    test -s "$results/$control/report.json"
done
report() {
    "$python" -Bu -m scripts.jax_zero.root_report "$results"
}
report
for method in scaled halving stratified; do
    if [[ -e STOP ]]; then exit 0; fi
    echo "V8 G12 $method"
    "$python" -Bu -m scripts.jax_zero.line_benchmark ../swipe-line-v8/run 12 \
        "$results/v8-g12-s256-$method" --revision "$revision" --seed 812800000 \
        --games 2048 --simulations 256 --method "$method"
    report
done
