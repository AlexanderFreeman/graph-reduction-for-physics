"""Permeability of the free coarse cells (setting `k_rule`); fixed cells keep their own K.

soft    : log10 K_j = membership- and volume-weighted mean of log10 K_i (the coarsener output).
voronoi : log10 K_j = volume-weighted mean of log10 K_i over the fine cells in the coarse Voronoi cell
          of P_j (a cell without fine centres keeps the soft value). Straight-through gradient through
          the soft membership softmax_j(-|x_i - P_j|^2 / tau), tau = TAU_FRAC x fine spacing x median
          nearest-coarse-point distance; it is computed only when a gradient is needed. Above
          spatial.DENSE_LIMIT entries each fine cell uses only its nearest coarse points, as many as
          needed for the dropped weights to be below exp(-SOFT_CUTOFF) of the largest.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

import spatial
from spatial import nearest_site

K_RULES = ("soft", "voronoi")
TAU_FRAC = 0.4
SOFT_NEIGHBOURS = 16   # first number of nearest coarse points per fine cell (doubled when needed)
SOFT_CUTOFF = 50.0     # dropped weights < exp(-SOFT_CUTOFF) x the largest weight of the fine cell


def apply_k_rule(coarse, n_free, task, fine_volumes, fine_spacing, rule, fast=True):
    if rule not in K_RULES:
        raise ValueError("k_rule must be 'soft' or 'voronoi'")
    if rule == "soft":
        return coarse
    with torch.no_grad():
        P = coarse[:, :2].detach().double().cpu()
        f = torch.as_tensor(task["field"], dtype=torch.float64)
        logK = torch.log10(f[:, 2].clamp_min(1e-12))
        V = fine_volumes.detach().double().cpu().reshape(-1)
        owner = nearest_site(f[:, :2], P)
        n = P.shape[0]
        num = torch.bincount(owner, weights=V * logK, minlength=n)
        den = torch.bincount(owner, weights=V, minlength=n)
        use = (den > 0) & (torch.arange(n) < n_free)
        K_hard = torch.where(use, torch.pow(10.0, num / den.clamp_min(1e-30)), coarse[:, 2].detach().double().cpu())
    Pg = coarse[:, :2].double()
    logK_st = torch.log10(K_hard.to(Pg.device))
    if torch.is_grad_enabled() and Pg.requires_grad:
        fast = fast and f.shape[0] * P.shape[0] > spatial.DENSE_LIMIT
        logK_soft = (_soft_fast if fast else _soft_dense)(Pg, P, f[:, :2], logK, V, fine_spacing)
        logK_st = logK_st + (logK_soft - logK_soft.detach()) * use.to(Pg.device)
    return torch.cat([coarse[:, :2], torch.pow(10.0, logK_st).to(coarse.dtype).view(-1, 1), coarse[:, 3:]], dim=-1)


def _soft_dense(Pg, P, fxy, logK, V, fine_spacing):
    """Soft Voronoi mean of log10 K over all fine cells and all coarse points (dense N x n)."""
    with torch.no_grad():
        dc = torch.cdist(P, P)
        dc.fill_diagonal_(float("inf"))
        tau = TAU_FRAC * fine_spacing * float(dc.min(1).values.median())
    w = torch.softmax(-torch.cdist(fxy.to(Pg.device), Pg) ** 2 / tau, dim=1) * V.to(Pg.device)[:, None]
    return (w * logK.to(Pg.device)[:, None]).sum(0) / w.sum(0).clamp_min(1e-30)


def _soft_fast(Pg, P, fxy, logK, V, fine_spacing):
    """The same with the nearest coarse points of every fine cell only (KD-tree)."""
    n = P.shape[0]
    tree = cKDTree(P.numpy())
    near = torch.from_numpy(tree.query(P.numpy(), k=2)[0][:, 1])
    tau = TAU_FRAC * fine_spacing * float(near.median())
    q = fxy.numpy()
    m = min(n, SOFT_NEIGHBOURS)
    while True:
        dist, idx = tree.query(q, k=m)
        dist, idx = dist.reshape(len(q), -1), idx.reshape(len(q), -1)
        if m == n or bool(np.all((dist[:, -1] ** 2 - dist[:, 0] ** 2) / tau > SOFT_CUTOFF)):
            break
        m = min(n, 2 * m)
    idx = torch.from_numpy(np.ascontiguousarray(idx)).to(Pg.device)
    fxy = fxy.to(Pg.device)
    d2 = ((fxy[:, None, :] - Pg[idx]) ** 2).sum(-1)
    w = torch.softmax(-d2 / tau, dim=1) * V.to(Pg.device)[:, None]
    flat = idx.reshape(-1)
    num = Pg.new_zeros(n).index_add(0, flat, (w * logK.to(Pg.device)[:, None]).reshape(-1))
    den = Pg.new_zeros(n).index_add(0, flat, w.reshape(-1))
    return num / den.clamp_min(1e-30)
