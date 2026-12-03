#!/usr/bin/env python3
"""Run training, evaluation, reproducibility checks, or baselines.

    python run.py train --out runs/best_s0 --seed 0 [--preset baseline] [--k-rule soft] ...
    python run.py eval --checkpoint runs/best_s0/best.pt --output results/best_s0.json
    python run.py verify --checkpoint runs/best_s0/best.pt
    python run.py baseline --baseline kmeans --output results/kmeans.json   # baselines (code/baselines/)

Options before the command: --device cpu|cuda, --cache-dir DIR (per-field preprocessing,
default ./cache, "" to disable), --dataset FILE, --allow-version-mismatch.
Everything after the command is passed to code/train.py, code/evaluate.py or code/run_baselines.py.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
import cpu_isa  # noqa: E402
THREAD_VARS = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]


def environment(a, hash_seed=0):
    env = os.environ.copy()
    env.update({v: "1" for v in THREAD_VARS})
    cpu_isa.pin(env)
    env.update(PYTHONHASHSEED=str(hash_seed), COARSEN_DEVICE=a.device, CUBLAS_WORKSPACE_CONFIG=":4096:8",
               COARSEN_DATASET=str(Path(a.dataset).resolve()),
               COARSEN_CACHE_DIR=str(Path(a.cache_dir).resolve()) if a.cache_dir else "",
               ALLOW_VERSION_MISMATCH="1" if a.allow_version_mismatch else "0")
    return env


def run(script, args, env):
    return subprocess.call([sys.executable, "-u", str(ROOT / "code" / script)] + list(args), env=env)


def verify(a, rest):
    """Compare three evaluations across hash seeds, field orders and cold/warm cache states."""
    p = argparse.ArgumentParser(prog="run.py verify")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ids", default="0,1,2,3,4,5")
    v = p.parse_args(rest)
    ids = v.ids.split(",")
    with tempfile.TemporaryDirectory() as tmp:
        a.cache_dir = str(Path(tmp) / "cache")
        outputs = []
        for n, order in enumerate([ids, ids[::-1], ids]):
            out = Path(tmp) / ("run%d.json" % n)
            if run("evaluate.py", ["--checkpoint", v.checkpoint, "--ids", ",".join(order), "--output", str(out)],
                   environment(a, hash_seed=71 * n + 1)):
                return 1
            outputs.append(json.loads(out.read_text())["fields"])
    same = all(outputs[0][i]["pred"] == o[i]["pred"] for o in outputs[1:] for i in outputs[0])
    print("PASS: identical curves in 3 runs" if same else "FAIL: curves differ between runs")
    return 0 if same else 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "eval", "verify", "baseline"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--cache-dir", default=str(ROOT / "cache"))
    p.add_argument("--dataset", default=str(ROOT / "code" / "dataset_brugge_100_f64GT.pt"))
    p.add_argument("--allow-version-mismatch", action="store_true")
    a, rest = p.parse_known_args()
    if a.command == "verify":
        return verify(a, rest)
    script = {"train": "train.py", "eval": "evaluate.py", "baseline": "run_baselines.py"}[a.command]
    return run(script, rest, environment(a))


if __name__ == "__main__":
    raise SystemExit(main())
