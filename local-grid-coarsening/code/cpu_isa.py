"""Pin numerical library settings on x86-64.

The numerical libraries choose vectorised kernels by the instruction set (AVX2, AVX-512) and the vendor,
and kernels of different width add in a different order. These settings limit instruction-set differences.
MKL_CBWR=COMPATIBLE (MKL), ATEN_CPU_CAPABILITY=avx2 (PyTorch kernels), ONEDNN_MAX_CPU_ISA=AVX2 (oneDNN),
OPENBLAS_CORETYPE=Haswell (OpenBLAS of numpy / scipy). The variables must be set before numpy and torch
are imported. run.py sets them for child processes. train.py, evaluate.py and make_ground_truth.py
set them before importing numerical libraries. Existing values are kept; COARSEN_CPU_PINNING=0 switches it off.
reproducibility.cpu() records the processor and the values with every result.
Numerical results can still differ between processors.
"""
import os
import platform

PINNED = {"MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "avx2", "ONEDNN_MAX_CPU_ISA": "AVX2",
          "OPENBLAS_CORETYPE": "Haswell"}


def applies(machine=None):
    return ((machine or platform.machine()).lower() in ("x86_64", "amd64")
            and os.environ.get("COARSEN_CPU_PINNING", "1") != "0")


def pin(env=None, machine=None):
    """Add the pinned values to env (default os.environ) on x86-64; returns env."""
    env = os.environ if env is None else env
    if applies(machine):
        for key, value in PINNED.items():
            env.setdefault(key, value)
    return env
