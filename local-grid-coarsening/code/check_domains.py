"""Verify training and evaluation on two synthetic domains.

Small synthetic datasets (12 tasks each, ground truth from the fine solver): a hexagon with random fine
cells, and a 2 x 1 rectangle with a 64 x 32 lattice. One epoch of training and an evaluation must run and
give finite errors below 0.5.
"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ALLOW_VERSION_MISMATCH", "1")
os.environ["COARSEN_CACHE_DIR"] = ""
import numpy as np
import torch

from data import sensors
from preprocess import fine_rollout, static_data

rng = np.random.default_rng(0)


def logk_field(xy):
    z = np.zeros(len(xy))
    for _ in range(12):
        c, r = rng.random(2) * xy.max(0), 0.05 + 0.2 * rng.random()
        z += rng.normal(0, 1.5) * np.exp(-((xy - c) ** 2).sum(1) / r ** 2)
    return np.clip(z, -6, 1)


def cell(xy, p):
    return int(np.argmin(((xy - p) ** 2).sum(1)))


def task(xy, boundary, src, snk):
    t = dict(field=np.c_[xy, 10 ** logk_field(xy)], boundary=boundary, dt=0.02, n_steps=40,
             sources={cell(xy, src): 100.0}, sinks=[cell(xy, snk)])
    t["ground_truth_dynamics"] = fine_rollout(t, static_data(t), sensors(t)).numpy()
    return t


hexagon = np.array([[.5 + .5 * np.cos(a), .5 + .5 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 7)[:-1]])
lattice = np.stack(np.meshgrid((np.arange(64) + .5) / 32, (np.arange(32) + .5) / 32, indexing="ij"), -1).reshape(-1, 2)
sets = {}
for name in ("hexagon", "rectangle"):
    tasks = []
    for _ in range(12):
        if name == "hexagon":
            pts = rng.random((4000, 2))
            inside = np.all([(pts - a) @ np.array([-(b - a)[1], (b - a)[0]]) > 1e-3 for a, b in zip(hexagon, np.roll(hexagon, -1, 0))], 0)
            tasks.append(task(pts[inside][:1200], hexagon.tolist(), (0.2, 0.5), (0.8, 0.5)))
        else:
            tasks.append(task(lattice, [[0, 0], [2, 0], [2, 1], [0, 1]], (0.2, 0.5), (1.8, 0.5)))
    sets[name] = tasks
ok = True
with tempfile.TemporaryDirectory() as tmp:
    split = os.path.join(tmp, "split.json")
    json.dump({"train": list(range(8)), "val": [8, 9], "test": [10, 11]}, open(split, "w"))
    for name, tasks in sets.items():
        data = os.path.join(tmp, name + ".pt")
        torch.save(tasks, data)
        env = dict(os.environ, COARSEN_DATASET=data, PYTHONHASHSEED="0", ALLOW_VERSION_MISMATCH="1", COARSEN_CACHE_DIR="")
        subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--out", os.path.join(tmp, name), "--epochs", "1", "--clusters", "120",
                        "--split", split, "--shuffle-seed", "none"], env=env, capture_output=True, check=True)
        out = os.path.join(tmp, name + ".json")
        subprocess.run([sys.executable, os.path.join(HERE, "evaluate.py"), "--checkpoint", os.path.join(tmp, name, "best.pt"),
                        "--output", out], env=env, capture_output=True, check=True)
        m = json.load(open(out))["metrics"]
        good = all(np.isfinite(m[g]) and m[g] < 0.5 for g in ("train", "val", "test"))
        ok &= good
        print("%-10s train %.4f  val %.4f  test %.4f  %s" % (name, m["train"], m["val"], m["test"], "ok" if good else "BAD"))
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
