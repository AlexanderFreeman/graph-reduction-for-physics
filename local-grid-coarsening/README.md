# Learned grid coarsening

Use `run.py` to train and evaluate the model. `requirements.lock.txt` pins
the dependencies for Python 3.12.14 on Linux x86-64. If you use different
dependency versions, pass `--allow-version-mismatch` before `train` or `eval`.

The ZIP does not include the Brugge data. For the example below, place the
square-domain dataset at `code/dataset_brugge_100_f64GT.pt`. To use a different
dataset, pass `--dataset /path/to/data.pt` before `train` or `eval`. See
`code/data.py` for the task format.

```bash
export PYTHONHASHSEED=0
python -B run.py --cache-dir results/cache train \
    --out results/square_s0 --seed 0 --hierarchy off
python -B run.py --cache-dir results/cache eval \
    --checkpoint results/square_s0/best.pt --ids all --output results/square_s0/evaluation.json
```

For a quick check, add `--epochs 1` to the training command. To use the
hexagonal Brugge domain, pass the path to `brugge_hex.pt` with `--dataset`.
To train with a proxy graph, use `--context proxy`, set the level sizes with
`--proxy-sizes`, and set the GNN depth with `--proxy-gnn-layers`.
