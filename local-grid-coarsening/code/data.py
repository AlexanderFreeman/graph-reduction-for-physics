"""Dataset loading, train/val/test split and helpers for task dictionaries.

A dataset is a torch file with a list of tasks. A task is a dict with
  field        [N, 3] array: cell centre x, y and permeability K (2D, convex domain)
  sources      {cell: bottom-hole pressure}: controlled sources in the Darcy model, including none
  sinks        [cell, ...]: pressure sensors (observation only), at least one
  boundary     [M, 2] convex polygon of the domain
  dt, n_steps  time step and number of steps
  ground_truth_dynamics  [n_sensors, n_steps] (or [n_steps] for one sensor): fine-grid
               pressure at the sensors; needed for training and error reports only
  initial_pressure       optional: scalar or [N] fine-cell pressure at t = 0 (default 0)
"""
import json
import os
import random

import numpy as np
import torch

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
# Reference sensor curves computed by make_ground_truth.py.
DEFAULT_DATASET = os.path.join(HERE, "dataset_brugge_100_f64GT.pt")

_tasks = {}


def dataset_path(path=None):
    env_path = os.environ.get("COARSEN_DATASET") or os.environ.get("BRUGGE_DATASET")
    return os.path.abspath(path or env_path or DEFAULT_DATASET)


def load_tasks(path=None, shuffle_seed=C.SHUFFLE_SEED):
    """All tasks of the dataset file, shuffled with `shuffle_seed` (None: file order)."""
    path = dataset_path(path)
    key = (os.path.abspath(path), shuffle_seed)
    if key not in _tasks:
        tasks = torch.load(path, weights_only=False)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(tasks)
        _tasks[key] = tasks
    return _tasks[key]


def parse_shuffle_seed(text):
    return None if text in (None, "none") else int(text)


def load_split(path, n_tasks):
    """{"train": [...], "val": [...], "test": [...]} from a JSON file, or the default split."""
    split = C.DEFAULT_SPLIT if path is None else json.loads(open(path).read())
    split = {name: [int(i) for i in split.get(name, [])] for name in ("train", "val", "test")}
    used = split["train"] + split["val"] + split["test"]
    if not split["train"] or not split["val"]:
        raise ValueError("the split needs non-empty train and val lists")
    if len(set(used)) != len(used):
        raise ValueError("a field appears twice in the split")
    if any(i < 0 or i >= n_tasks for i in used):
        raise ValueError("split refers to fields outside the dataset (%d fields)" % n_tasks)
    return split


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def wells(task):
    """Controlled sources as [(cell, bottom-hole pressure), ...] in task["sources"] order."""
    return [(int(cell), float(bhp)) for cell, bhp in task["sources"].items()]


def sensors(task):
    return [int(c) for c in np.atleast_1d(np.asarray(task["sinks"])).reshape(-1)]


def check_task(task):
    """Sources and sensors must be distinct cells of the field (the coarse mesh keeps one row per cell).
    At least one sensor is needed. Without sources, the dynamics comes from initial_pressure."""
    n = len(task["field"])
    w, s = [c for c, _ in wells(task)], sensors(task)
    if not s:
        raise ValueError("a task needs at least one sensor")
    cells = w + s
    if len(set(cells)) != len(cells):
        raise ValueError("a cell is used twice as a well and/or sensor: wells %s, sensors %s" % (w, s))
    if any(c < 0 or c >= n for c in cells):
        raise ValueError("well or sensor cell outside the field (%d cells): wells %s, sensors %s" % (n, w, s))


def sensor_curves(task):
    """Fine pressure at the sensors, [n_sensors, n_steps]."""
    n, m = int(task["n_steps"]), len(sensors(task))
    gt = torch.as_tensor(task["ground_truth_dynamics"], dtype=torch.float32)
    if gt.dim() == 1 and m == 1:
        gt = gt.unsqueeze(0)
    if gt.dim() != 2 or gt.shape[0] != m or gt.shape[1] < n:
        raise ValueError("ground_truth_dynamics has shape %s, expected (%d, >= %d): one row per sensor"
                         % (tuple(gt.shape), m, n))
    return gt[:, :n]


def initial_pressure(task):
    """Fine-cell pressure at t = 0, [N] float64."""
    p0 = task.get("initial_pressure", 0.0)
    return np.broadcast_to(np.asarray(p0, dtype=np.float64), (len(task["field"]),)).copy()
