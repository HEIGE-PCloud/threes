#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_MEM_FRACTION=.65
export JAX_COMPILATION_CACHE_DIR=$PWD/cache
export OPENBLAS_NUM_THREADS=1
(cd ../scale-399; sha256sum --quiet -c data.sha256)
exec ../.venv/bin/python -Bu -m scripts.jax_zero.v1 run ../scale-399/data \
 ../scale-399/budget-384/results/refresh/1703/48000/transformer-268k-state-432000.npz --commit "$(cat trainer.revision)"
