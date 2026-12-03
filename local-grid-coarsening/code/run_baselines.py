#!/usr/bin/env python3
"""Evaluate a baseline without learning on the fields of the dataset; the report has the format of
evaluate.py (same metrics, same split), so the tables treat baselines and models alike.

    python run_baselines.py --baseline kmeans --output results/kmeans.json           # B1
    python run_baselines.py --baseline kmeans --average arithmetic --output ...      # B1, other mean
    python run_baselines.py --baseline metis --output results/metis.json             # B2
    python run_baselines.py --baseline flow --output results/flow.json               # B3 (k-means cells)
    python run_baselines.py --baseline per_field --ids split --output results/opt.json   # B5 (slow)

B4 (global learnable coarsener) is trained: train.py --coarsener global, then evaluate.py.
B1-B3 use the classical coarse model (full storage, no edge head); B5 the coarse-property rules of the
method (best preset) without the learned parts. See code/baselines/.
"""
import os
import sys

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpu_isa  # noqa: E402  pinned instruction set (cpu_isa.py); before numpy / torch
cpu_isa.pin()

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import config as C
from reproducibility import configure_torch, environment, environment_mismatch

configure_torch()
from baselines.partition import AVERAGES
from baselines.per_field_opt import LR, STEPS, default_settings, optimise_field
from data import dataset_path, load_split, load_tasks, parse_shuffle_seed
from evaluate import field_ids, group_metrics, predict
from model import CoarseModel, settings_from
from preprocess import fine_well_rates, static_for

BASELINES = ("kmeans", "metis", "flow", "per_field")


def classical_settings(baseline, average, clusters):
    partition = "metis" if baseline == "metis" else "kmeans"
    return settings_from("baseline", coarsener="partition", partition=partition, average=average,
                         k_rule="flow" if baseline == "flow" else "soft", storage="full", edge_head=False,
                         clusters=clusters)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", choices=BASELINES, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--average", choices=AVERAGES, default="geometric", help="mean of K over a part (kmeans, metis)")
    p.add_argument("--clusters", type=int, default=C.CLUSTERS)
    p.add_argument("--ids", default="all", help="all, split (train + val + test) or a comma-separated list")
    p.add_argument("--split", help="JSON split file (default 0-59/60-79/80-99)")
    p.add_argument("--shuffle-seed", default=str(C.SHUFFLE_SEED))
    p.add_argument("--steps", type=int, default=STEPS, help="per_field: optimisation steps")
    p.add_argument("--lr", type=float, default=LR, help="per_field: Adam step size")
    a = p.parse_args()
    mismatch = environment_mismatch()
    seed = parse_shuffle_seed(a.shuffle_seed)
    tasks = load_tasks(shuffle_seed=seed)
    split = load_split(a.split, len(tasks))
    if a.baseline == "per_field":
        settings = default_settings(a.clusters)
        extra = dict(steps=a.steps, lr=a.lr)
    else:
        settings = classical_settings(a.baseline, a.average, a.clusters)
        model = CoarseModel(settings)
        model.eval()
        extra = {}
    report = dict(baseline=a.baseline, settings=settings, options=extra, environment=environment(),
                  version_mismatch=mismatch, dataset=os.path.basename(dataset_path()), shuffle_seed=seed, split=split)
    rows, runs = {}, {}
    for i in field_ids(a.ids, len(tasks), split):
        task = tasks[i]
        if a.baseline == "per_field":
            static = static_for(task, settings)
            rates = fine_well_rates(task, static) if settings["well_target"] else None
            model, info = optimise_field(task, static, settings, rates, a.steps, a.lr)
            runs[i] = {k: v for k, v in info.items() if k != "history"} | dict(history=info["history"][::10])
        rows[i] = predict(model, task)
        print("field %d  rel %.8f" % (i, rows[i]["rel"]) + ("  (%.0f s)" % runs[i]["seconds"] if i in runs else ""),
              flush=True)
    metrics = group_metrics({i: r["rel"] for i, r in rows.items()}, split)
    metrics["abs_rms"] = {g: float(np.mean([rows[i]["abs_rms"] for i in split[g]]))
                          for g in ("train", "val", "test") if split[g] and all(i in rows for i in split[g])}
    report.update(metrics=metrics, fields=rows, optimisation=runs)
    print(json.dumps({k: v for k, v in metrics.items() if k != "worst_heldout"}), flush=True)
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
