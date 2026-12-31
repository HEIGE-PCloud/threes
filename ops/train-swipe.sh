#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_train run \
  ../threes-lab/bootstrap/transformer-g0049-g0068 --commit "$(cat trainer.revision)"
