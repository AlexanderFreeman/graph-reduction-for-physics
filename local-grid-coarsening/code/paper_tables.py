#!/usr/bin/env python3
"""Summarise model and baseline evaluations from evaluate.py and run_baselines.py.

    python code/paper_tables.py --eval runs/eval --baselines runs/baselines --reference rw
    python code/paper_tables.py --eval OUT/eval --baselines OUT/baselines --reference rw --json table.json

--eval: reports <model>_s<seed>.json of trained models (one row per model, mean +- sample std over seeds);
--baselines: reports <name>.json of baselines without learning (one row each).
Columns (all from the split stored in the reports, so any dataset and split works):
  train, val, test   mean relative sensor error over the fields of the group
  hard               mean over the `--hard-count` held-out (val + test) fields with the largest error of the
                     baseline `--hard-from` (default kmeans_geometric: k-means + geometric mean, B1). The set is
                     the same for all rows and does not depend on the compared models
  worst10            mean of the ten worst held-out fields of the row itself
  abs_test           absolute RMS error on the test fields
  better, p          on how many held-out fields the row is better than `--reference` (errors averaged over
                     seeds) and the Wilcoxon signed-rank p-value
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from scipy.stats import wilcoxon


def load(path):
    rep = json.load(open(path))
    if "split" not in rep:
        raise SystemExit("%s has no split. Regenerate the evaluation report." % path)
    fields = {int(i): f for i, f in rep["fields"].items()}
    return dict(split=rep["split"], rel={i: f["rel"] for i, f in fields.items()},
                abs={i: f["abs_rms"] for i, f in fields.items()})


def collect(eval_dir, baseline_dir):
    rows = {}
    for p in sorted(glob.glob(os.path.join(eval_dir or "", "*.json"))):
        m = re.fullmatch(r"(.+)_s(\d+)", os.path.basename(p)[:-5])
        if m:
            rows.setdefault(m.group(1), []).append(load(p))
    for p in sorted(glob.glob(os.path.join(baseline_dir or "", "*.json"))):
        rows["baseline " + os.path.basename(p)[:-5]] = [load(p)]
    return rows


def metrics(rep, hard):
    sp, e = rep["split"], rep["rel"]
    held = sp["val"] + sp["test"]
    out = {g: float(np.mean([e[i] for i in sp[g]])) for g in ("train", "val", "test") if sp[g] and all(i in e for i in sp[g])}
    if hard:
        out["hard"] = float(np.mean([e[i] for i in hard]))
    out["worst10"] = float(np.mean(sorted((e[i] for i in held), reverse=True)[:10]))
    out["abs_test"] = float(np.mean([rep["abs"][i] for i in sp["test"]]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", help="folder with <model>_s<seed>.json")
    p.add_argument("--baselines", help="folder with baseline reports")
    p.add_argument("--reference", required=True, help="model name of the method (prefix of <model>_s<seed>.json)")
    p.add_argument("--hard-from", default="kmeans_geometric", help="baseline that defines the hard held-out fields")
    p.add_argument("--hard-count", type=int, default=10)
    p.add_argument("--json", help="also write the table to this file")
    a = p.parse_args()
    rows = collect(a.eval, a.baselines)
    if a.reference not in rows:
        raise SystemExit("no reports of the reference model %r in %s" % (a.reference, a.eval))
    split = rows[a.reference][0]["split"]
    other = sorted({name for name, reps in rows.items() for r in reps if r["split"] != split})
    if other:
        raise SystemExit("reports with another split than %s: %s" % (a.reference, ", ".join(other)))
    held = split["val"] + split["test"]
    hard = None
    if "baseline " + a.hard_from in rows:
        e = rows["baseline " + a.hard_from][0]["rel"]
        hard = sorted(held, key=lambda i: -e[i])[:a.hard_count]
    ref = {i: np.mean([r["rel"][i] for r in rows[a.reference]]) for i in held}
    table = {}
    for name, reps in rows.items():
        ms = [metrics(r, hard) for r in reps]
        row = {k: (float(np.mean([m[k] for m in ms])), float(np.std([m[k] for m in ms], ddof=1)) if len(ms) > 1 else 0.0)
               for k in ms[0]}
        row["n"] = len(reps)
        if name != a.reference:
            mine = {i: np.mean([r["rel"][i] for r in reps]) for i in held}
            row["better"] = int(sum(mine[i] < ref[i] for i in held))
            row["p"] = float(wilcoxon([mine[i] for i in held], [ref[i] for i in held]).pvalue)
        table[name] = row
    cols = [c for c in ("train", "val", "test", "hard", "worst10", "abs_test") if c in table[a.reference]]
    print("hard fields (%d held-out fields with the largest error of %s): %s"
          % (a.hard_count, a.hard_from, hard if hard else "baseline not found, column omitted"))
    print("%-28s %3s " % ("", "n") + " ".join("%15s" % c for c in cols) + "   better / %d, p" % len(held))
    order = [a.reference] + sorted(k for k in table if k != a.reference and not k.startswith("baseline")) + \
            sorted(k for k in table if k.startswith("baseline"))
    for name in order:
        r = table[name]
        cells = " ".join(("%8.4f+-%.4f" % r[c]) if r["n"] > 1 else ("%15.4f" % r[c][0]) for c in cols)
        tail = "" if name == a.reference else "   %d, %.1e" % (r["better"], r["p"])
        print("%-28s %3d %s%s" % (name, r["n"], cells, tail))
    if a.json:
        json.dump(dict(hard_fields=hard, hard_from=a.hard_from, reference=a.reference, rows=table), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
