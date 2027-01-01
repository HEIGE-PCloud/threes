#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_online run \
  ../swipe-line-v1/run --v7 --commit "$(cat trainer.revision)"
