# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Export reference predictions on a Mac for testing on another device."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zero

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("generation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = zero.load(args.generation / "model.npz")
    rows = np.array(zero.read(args.generation / "validation.bin", True)[::120])
    x = rows[:, :26]
    prediction = zero.prediction(model.weights, zero.mx.array(x), False)
    loss = zero.loss(model.weights, zero.mx.array(rows), False)
    np.savez(
        args.output,
        x=x,
        prediction=np.asarray(prediction),
        rows=rows,
        loss=np.asarray(loss),
    )
