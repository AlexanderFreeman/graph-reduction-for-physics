"""Deterministic execution, environment check and the on-disk cache of per-field preprocessing.

The reference CPU setup uses one thread and the package versions in environment-reference.json.
Evaluation reports record the processor because numerical kernels can depend on its instruction
set. Pass --allow-version-mismatch to run the standard CLI with different dependency versions.
"""
import functools
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

import cpu_isa

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["torch", "numpy", "scipy", "scikit-learn", "torch-geometric", "torch-scatter", "trimesh", "pymetis"]


def device():
    name = os.environ.get("COARSEN_DEVICE", "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


def configure_torch():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise RuntimeError("start a fresh process (run.py does this)")
    torch.use_deterministic_algorithms(device().type == "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@functools.lru_cache(None)
@functools.lru_cache(None)
def cpu():
    """The processor: float32 results can differ between processors (vectorised kernels are chosen by
    the instruction set), so it is recorded with every result. Not used in environment_mismatch()."""
    info = {"machine": platform.machine(), "model": platform.processor(),
            "torch_capability": torch.backends.cpu.get_cpu_capability(), "mkl": torch.backends.mkl.is_available(),
            "pinning": {key: os.environ.get(key) for key in cpu_isa.PINNED}}
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        info["model"] = next(l.split(":", 1)[1].strip() for l in lines if l.startswith("model name"))
        flags = next(l.split(":", 1)[1].split() for l in lines if l.startswith("flags"))
        info["avx2"], info["avx512f"] = "avx2" in flags, "avx512f" in flags
    except (OSError, StopIteration):
        try:
            import subprocess
            info["model"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                           text=True, timeout=5).stdout.strip() or info["model"]
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def environment():
    return {"python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
            "device": device().type, "cpu": cpu()}


def environment_mismatch():
    """Differences from environment-reference.json; raises unless ALLOW_VERSION_MISMATCH=1."""
    ref = json.loads((ROOT / "environment-reference.json").read_text())
    if device().type == "cuda":
        ref["packages"].update({"torch": "2.8.0+cu126", "torch-scatter": "2.1.2+pt28cu126"})
    actual = environment()
    diff = {k: (v, actual["packages"].get(k)) for k, v in ref["packages"].items() if actual["packages"].get(k) != v}
    if actual["python"] != ref["python"]:
        diff["python"] = (ref["python"], actual["python"])
    if diff and os.environ.get("ALLOW_VERSION_MISMATCH") != "1":
        raise RuntimeError("environment differs from environment-reference.json: %s. Install the locked "
                           "environment or pass --allow-version-mismatch (results are then not verified)." % diff)
    return diff


def _plain(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return {"dtype": str(x.dtype), "shape": list(x.shape),
                "sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()}
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def digest(x):
    return hashlib.sha256(json.dumps(_plain(x), sort_keys=True, allow_nan=False).encode()).hexdigest()


def task_digest(task):
    keys = {k: task[k] for k in ["field", "boundary", "sinks", "dt", "n_steps"]}
    keys["sources"] = list(task["sources"].items())
    if "initial_pressure" in task:
        keys["initial_pressure"] = task["initial_pressure"]
    return digest(keys)


@functools.lru_cache(None)
def code_digest():
    folder = Path(__file__).resolve().parent
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.py"))})


def cached(name, metadata, compute):
    """compute() once per (name, metadata, code version) when COARSEN_CACHE_DIR is set."""
    folder = os.environ.get("COARSEN_CACHE_DIR")
    if not folder:
        return compute()
    meta = dict(metadata, code=code_digest(), environment=environment())
    path = Path(folder) / ("%s_%s.pt" % (name, digest(meta)))
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["metadata"] != meta:
            raise RuntimeError("cache entry does not match its key: %s" % path)
        return saved["value"]
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".%d.tmp" % os.getpid())
    torch.save({"metadata": meta, "value": value}, tmp)
    os.replace(tmp, path)
    return value
