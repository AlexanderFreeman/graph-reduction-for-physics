#!/usr/bin/env python3
"""Train the coarsener and the edge head on the train fields; the epoch is chosen on val.

    python train.py --out runs/best_s0 --seed 0                  # recommended model
    python train.py --out runs/base_s0 --seed 0 --preset baseline
    python train.py --out runs/x --k-rule soft --storage rock --well-target off
    python train.py --out runs/x --split my_split.json --shuffle-seed none   # own split

The split file is JSON {"train": [...], "val": [...], "test": [...]} with field indices of the
dataset after shuffling (default seed config.SHUFFLE_SEED; "none" keeps the file order).

Writes best.pt (lowest val error), last.pt and history.json to --out.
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
import copy
import json
import random
import time

import numpy as np
import torch

import config as C
from reproducibility import configure_torch, device, environment_mismatch

configure_torch()
from data import dataset_path, load_split, load_tasks, parse_shuffle_seed, set_seeds
from edge_head import EdgeHead
from evaluate import report_line
from model import CoarseModel, settings_from
from preprocess import fine_well_rates, static_for


def train(out, seed, settings, epochs, patience, lr_coarsener, lr_head, minibatch, clip,
          split_file=None, shuffle_seed=C.SHUFFLE_SEED, report_fields=(), log=print, gradient="adjoint"):
    os.makedirs(out, exist_ok=True)
    set_seeds(seed)
    model = CoarseModel(settings, seed=seed)
    set_seeds(seed)
    model.edge_head = EdgeHead()  # initialised from the same seed as the coarsener
    model.to(device())
    model.set_gradient(gradient)
    tasks = load_tasks(shuffle_seed=shuffle_seed)
    split = load_split(split_file, len(tasks))
    data = dict(split=split, shuffle_seed=shuffle_seed, dataset=os.path.basename(dataset_path()))
    log("settings %s, seed %d, fields train/val/test %d/%d/%d"
        % (json.dumps(settings, sort_keys=True), seed, len(split["train"]), len(split["val"]), len(split["test"])))
    t0 = time.time()
    used = sorted(set(split["train"] + split["val"] + split["test"] + list(report_fields)))
    static = {i: static_for(tasks[i], settings) for i in used}
    rates = {i: fine_well_rates(tasks[i], static[i]) for i in split["train"]} if settings["well_target"] else {}
    val_rates = {i: fine_well_rates(tasks[i], static[i]) for i in split["val"]}  # for the log only
    log("preprocessing done in %.0f s" % (time.time() - t0))

    opt = torch.optim.Adam([{"params": model.coarsener.parameters(), "lr": lr_coarsener},
                            {"params": model.edge_head.parameters(), "lr": lr_head}])

    def mean_error(ids):
        model.eval()
        with torch.no_grad():
            return float(np.mean([float(model.loss(tasks[i], static[i])) for i in ids]))

    def val_errors():
        """Mean sensor error (selects the epoch) and mean source-response error on the val fields."""
        model.eval()
        with torch.no_grad():
            e = [model.errors(tasks[i], static[i], val_rates[i]) for i in split["val"]]
        q = [float(q) for _, q in e if q is not None]  # only tasks with a defined source-response error
        return float(np.mean([float(s) for s, _ in e])), float(np.mean(q)) if q else float("nan")

    log("init   " + report_line(mean_error, split, report_fields))
    best_val, best_epoch, best_state, history = float("inf"), -1, None, []

    def stop(reason):
        """Abort on a non-finite error and save the best weights if available."""
        if best_state is None:
            raise RuntimeError("%s; no epoch was completed, nothing saved" % reason)
        model.load_state_dict(best_state)
        model.save(os.path.join(out, "best.pt"), epoch=best_epoch + 1, seed=seed, data=data)
        raise RuntimeError("%s; best.pt holds epoch %d" % (reason, best_epoch + 1))

    order_rng = random.Random(seed)
    for epoch in range(epochs):
        t_epoch = time.time()
        model.train()
        order = list(split["train"])
        order_rng.shuffle(order)
        train_sum = 0.0
        for start in range(0, len(order), minibatch):
            group = order[start:start + minibatch]
            opt.zero_grad()
            for i in group:
                loss = model.loss(tasks[i], static[i], rates.get(i))
                if not torch.isfinite(loss):  # stop before accumulating gradients for this field
                    stop("non-finite training error on field %d at epoch %d" % (i, epoch + 1))
                (loss / len(group)).backward()
                train_sum += float(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        val, val_well = val_errors()
        if not np.isfinite(val):
            stop("non-finite val error at epoch %d" % (epoch + 1))
        if val < best_val:
            best_val, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
        history.append(dict(epoch=epoch + 1, train=train_sum / len(order), val=val,
                            val_well=val_well if np.isfinite(val_well) else None))
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        log("epoch %3d/%d  train %.4f  val %.4f  val well rate %.4f  best %.4f@%d  %.0f s"
            % (epoch + 1, epochs, train_sum / len(order), val, val_well, best_val, best_epoch + 1,
               time.time() - t_epoch))
        if epoch - best_epoch > patience:
            log("early stop")
            break

    model.save(os.path.join(out, "last.pt"), epoch=len(history), seed=seed, data=data)
    model.load_state_dict(best_state)
    model.save(os.path.join(out, "best.pt"), epoch=best_epoch + 1, seed=seed, data=data)
    log("best (epoch %d) " % (best_epoch + 1) + report_line(mean_error, split, report_fields))
    return os.path.join(out, "best.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preset", choices=sorted(C.PRESETS), default="best")
    p.add_argument("--k-rule", choices=["voronoi", "soft"])
    p.add_argument("--storage", choices=["rock", "full"])
    p.add_argument("--well-target", choices=["on", "off"])
    p.add_argument("--well-weight", type=float)
    ab = p.add_argument_group("ablations (switch off a part of the model)")
    ab.add_argument("--edge-head", choices=["on", "off"], help="off: no face transmissibility multipliers")
    ab.add_argument("--hierarchy", choices=["on", "off"], help="off: no global context from the automatic hierarchy")
    ab.add_argument("--context", choices=C.CONTEXTS,
                    help="global context: automatic hierarchy (default) or a proxy graph (proxy.py)")
    ab.add_argument("--proxy-sizes", type=lambda value: [int(size) for size in value.split(",")],
                    help="number of nodes at each proxy level, e.g. 300,30,2 (default: one level of --clusters nodes)")
    ab.add_argument("--proxy-anchors", choices=["grid", "kmeans"],
                    help="seed placement for proxy levels (defaults to the value of --anchors)")
    ab.add_argument("--proxy-gnn-layers", type=int,
                    help="message-passing layers in proxy mode (default: max of 2 and the number of proxy levels)")
    ab.add_argument("--coarsener", choices=["local", "global"],
                    help="local coarsener (default) or adapted global baseline (baselines/global_coarsener.py). "
                         "For partition-based baselines, use run_baselines.py.")
    ab.add_argument("--anchors", choices=["grid", "kmeans"], help="anchor placement (default grid)")
    ab.add_argument("--halos", choices=["khop", "hydraulic"], help="halo of an anchor (default khop, see halo.py)")
    ab.add_argument("--kmeans-seed", type=int, help="k-means seed with --anchors kmeans (default %d)" % C.KMEANS_SEED)
    x = p.add_argument_group("experimental options (not part of the presets)")
    x.add_argument("--clip-radius", choices=C.CLIP_RADII, help="limit on |P - anchor|: global (default) or local")
    x.add_argument("--prior-sigma", choices=C.PRIOR_SIGMAS,
                   help="sigma of the distance prior: 0.5 x median of all pairwise anchor distances (pairwise, default) "
                        "or of the nearest-anchor distances (nearest: a strong prior)")
    x.add_argument("--features", choices=C.FEATURES, help="input features: standard (default) or clean")
    p.add_argument("--clusters", type=int, help="number of free coarse cells (default %d)" % C.CLUSTERS)
    p.add_argument("--barrier-logk", type=float, help="barrier threshold of rock storage (default %g)" % C.BARRIER_LOGK)
    p.add_argument("--gradient", choices=["adjoint", "autograd"], default="adjoint",
                   help="adjoint (default) uses an adjoint solve and may truncate soft Voronoi weights on large meshes. "
                        "autograd differentiates through dense LU and dense soft membership.")
    p.add_argument("--split", help="JSON file with train/val/test field indices (default: 0-59/60-79/80-99)")
    p.add_argument("--shuffle-seed", default=str(C.SHUFFLE_SEED), help="dataset shuffle seed, or none")
    p.add_argument("--report-fields", default="", help="comma-separated fields reported separately")
    for name, value in C.TRAIN.items():
        p.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    a = p.parse_args()
    on_off = lambda v: None if v is None else v == "on"
    well = on_off(a.well_target)
    try:
        settings = settings_from(a.preset, k_rule=a.k_rule, storage=a.storage, well_target=well,
                                 well_weight=a.well_weight, clip_radius=a.clip_radius, clusters=a.clusters,
                                 barrier_logk=a.barrier_logk, features=a.features,
                                 edge_head=on_off(a.edge_head), hierarchy=on_off(a.hierarchy),
                                 anchors=a.anchors, kmeans_seed=a.kmeans_seed, halos=a.halos,
                                 prior_sigma=a.prior_sigma, context=a.context, coarsener=a.coarsener,
                                 proxy_sizes=a.proxy_sizes, proxy_anchors=a.proxy_anchors,
                                 proxy_gnn_layers=a.proxy_gnn_layers)
    except ValueError as exc:
        p.error(str(exc))
    environment_mismatch()
    train(a.out, a.seed, settings, a.epochs, a.patience, a.lr_coarsener, a.lr_head, a.minibatch, a.clip,
          split_file=a.split, shuffle_seed=parse_shuffle_seed(a.shuffle_seed),
          report_fields=[int(q) for q in a.report_fields.split(",") if q], log=lambda s: print(s, flush=True),
          gradient=a.gradient)


if __name__ == "__main__":
    main()
