#!/usr/bin/env python3
"""Recompute a dataset's sensor curves with the fine solver.

    python make_ground_truth.py raw.pt with_reference_curves.pt

The solver computes pressures in float64 and records the curves at float32 precision.
Every task keeps its fields; ground_truth_dynamics becomes the fine pressure at the sensors,
[n_sensors, n_steps] (or [n_steps] for one sensor, as in the input file). The tasks are
written in the order of the input file.
"""
import os
import sys

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpu_isa  # noqa: E402  pinned instruction set (cpu_isa.py); before numpy / torch
cpu_isa.pin()

import torch

from reproducibility import configure_torch

configure_torch()
from data import sensors
from preprocess import fine_rollout, static_data


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_ground_truth.py SOURCE TARGET")
    source, target = sys.argv[1:]
    if os.path.abspath(source) == os.path.abspath(target):
        raise SystemExit("write to a new file")
    tasks = torch.load(source, weights_only=False)
    out = []
    for i, task in enumerate(tasks):
        curves = fine_rollout(task, static_data(task), sensors(task)).double()
        if len(sensors(task)) == 1 and torch.as_tensor(task.get("ground_truth_dynamics", [])).dim() <= 1:
            curves = curves[0]
        out.append(dict(task, ground_truth_dynamics=curves))
        print("task %d done" % i, flush=True)
    torch.save(out, target)
    print("saved %s (%d tasks)" % (target, len(out)))


if __name__ == "__main__":
    main()
