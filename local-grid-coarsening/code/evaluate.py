#!/usr/bin/env python3
"""Evaluate a checkpoint, or predict a new field.

    python evaluate.py --checkpoint runs/best_s0/best.pt --output results/best_s0.json
    python evaluate.py --checkpoint ... --output ... --ids 62,78        # selected fields
    python evaluate.py --checkpoint ... --output ... --k-rule soft      # diagnostic override
    python evaluate.py --checkpoint ... --output ... --task new.pt      # a new task file

Reports per field the relative L2 error of the sensor curves (mean over sensors) and the RMS of
gt - pred; per group of the split (by default the one stored in the checkpoint) the mean and
median error, and the ten worst held-out (val + test) fields.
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
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import config as C
from reproducibility import configure_torch, device, environment, environment_mismatch, task_digest

configure_torch()
from data import dataset_path, load_split, load_tasks, parse_shuffle_seed, sensor_curves
from model import load_model
from preprocess import static_for


def group_metrics(errors, split):
    """Mean and median per group of the split, and the ten worst held-out fields."""
    out = {}
    for name in ("train", "val", "test"):
        e = [errors[i] for i in split[name] if i in errors]
        if e and len(e) == len(split[name]):
            out[name] = float(np.mean(e))
            out[name + "_median"] = float(np.median(e))
    held = sorted(((errors[i], i) for i in split["val"] + split["test"] if i in errors), reverse=True)
    out["worst_heldout"] = [[i, e] for e, i in held[:10]]
    return out


def report_line(mean_error, split, report_fields=()):
    """One log line: mean error on val and test (and on the train fields), plus single fields."""
    parts = ["%s %.4f" % (g, mean_error(split[g])) for g in ("val", "test") if split[g]]
    parts += ["field %d %.4f" % (i, mean_error([i])) for i in report_fields]
    return "  ".join(parts)


@torch.no_grad()
def predict(model, task):
    """Sensor curves of one task; rel = mean over sensors of the RMS error / largest reference RMS."""
    pred = model.simulate(task, static_for(task, model.settings)).cpu().numpy()
    gt = sensor_curves(task).numpy()
    scale = max(np.sqrt(np.mean(g ** 2)) for g in gt) + 1e-8  # as in CoarseModel.errors
    rel = [float(np.sqrt(np.mean((g - q) ** 2) + 1e-8) / scale) for g, q in zip(gt, pred)]
    rms = [float(np.sqrt(np.mean((g - q) ** 2))) for g, q in zip(gt, pred)]
    one = len(gt) == 1  # one sensor: flat curves
    return dict(rel=float(np.mean(rel)) if not one else rel[0], abs_rms=float(np.mean(rms)) if not one else rms[0],
                gt=gt[0].tolist() if one else gt.tolist(), pred=pred[0].tolist() if one else pred.tolist())


def field_ids(spec, n, split):
    if spec == "all":
        return list(range(n))
    if spec == "split":
        return sorted(set(split["train"] + split["val"] + split["test"]))
    return [int(q) for q in spec.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ids", default="all", help="all, split (train + val + test) or a comma-separated list")
    p.add_argument("--split", help="JSON split file (default: the split stored in the checkpoint)")
    p.add_argument("--shuffle-seed", help="dataset shuffle seed or none (default: as in the checkpoint)")
    p.add_argument("--report-fields", default="", help="comma-separated fields printed separately")
    p.add_argument("--task", help="a .pt task file; without ground truth only the curves are written")
    p.add_argument("--k-rule", choices=["voronoi", "soft"], help="diagnostic override of the checkpoint setting")
    p.add_argument("--storage", choices=["rock", "full"], help="diagnostic override of the checkpoint setting")
    p.add_argument("--clusters", type=int, help="override of the number of free coarse cells")
    p.add_argument("--kmeans-seed", type=int, help="override of the k-means seed (models with --anchors kmeans)")
    a = p.parse_args()
    mismatch = environment_mismatch()
    overrides = {k: v for k, v in dict(k_rule=a.k_rule, storage=a.storage, clusters=a.clusters,
                                       kmeans_seed=a.kmeans_seed).items() if v is not None}
    model, extra = load_model(a.checkpoint, device(), **overrides)
    stored = extra.get("data", {})
    trained_on = stored.get("dataset")  # None if the checkpoint does not record it
    if trained_on and not a.task and trained_on != os.path.basename(dataset_path()):
        print("WARNING: the model was trained on %s, evaluated on %s (choose the dataset with run.py --dataset)"
              % (trained_on, os.path.basename(dataset_path())), flush=True)
    report = dict(checkpoint=str(a.checkpoint), trained_on_dataset=trained_on,
                  checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
                  settings=model.settings, overrides=overrides,
                  environment=environment(), version_mismatch=mismatch)
    if a.task:
        task = torch.load(a.task, map_location="cpu", weights_only=False)
        has_gt = "ground_truth_dynamics" in task
        if not has_gt:
            n_sensors = len(np.atleast_1d(np.asarray(task["sinks"])).reshape(-1))
            task = dict(task, ground_truth_dynamics=np.zeros((n_sensors, int(task["n_steps"])), dtype=np.float32))
        row = predict(model, task)
        if not has_gt:
            row = dict(pred=row["pred"])
        report.update(task_sha256=task_digest(task), field=row)
    else:
        seed = parse_shuffle_seed(a.shuffle_seed) if a.shuffle_seed else stored.get("shuffle_seed", C.SHUFFLE_SEED)
        tasks = load_tasks(shuffle_seed=seed)
        split = load_split(a.split, len(tasks)) if a.split or "split" not in stored else stored["split"]
        rows = {}
        for i in field_ids(a.ids, len(tasks), split):
            rows[i] = predict(model, tasks[i])
            print("field %d  rel %.8f" % (i, rows[i]["rel"]), flush=True)
        metrics = group_metrics({i: r["rel"] for i, r in rows.items()}, split)
        metrics["abs_rms"] = {g: float(np.mean([rows[i]["abs_rms"] for i in split[g]]))
                              for g in ("train", "val", "test") if split[g] and all(i in rows for i in split[g])}
        for i in (int(q) for q in a.report_fields.split(",") if q):
            if i in rows:
                metrics["field_%d" % i] = rows[i]["rel"]
        report.update(dataset=os.path.basename(dataset_path()), shuffle_seed=seed, split=split, metrics=metrics,
                      fields=rows)
        print(json.dumps({k: v for k, v in metrics.items() if k != "worst_heldout"}), flush=True)
        worst = ", ".join("%d %.4f" % (i, e) for i, e in metrics["worst_heldout"])
        print("worst held-out fields: " + worst, flush=True)
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
