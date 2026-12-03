"""B3 (k_rule='flow'): flow-based upscaling of the K of every free coarse cell (Deutsch, Zanon and Nguyen 2002).

The fine cells of a coarse cell are those in its Voronoi cell. For each axis, p = 1 and p = 0 are imposed
on the outer faces of the cells at the two ends of the patch (half-cell transmissibility 2 K_i), with no
flow elsewhere; K_axis = Q / Q1, Q1 being the flux with K = 1 (the shape factor of the patch). The coarse
K is sqrt(K_x K_y); an axis without extent or without a face path from inlet to outlet is skipped; with
no axis left, or a single fine cell, the volume geometric mean is used. Coarse cells without fine centres
and the fixed cells keep their K. No gradient.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
import torch
from torch_geometric.utils import to_undirected

from physics import centre_distance
from spatial import nearest_site
from voronoi import voronoi_mesh

K_RULE = "flow"
_shape = {}


def _fine_graph(task, static):
    """Undirected fine edges with T and the unit-K coefficient e / h."""
    key = static["key"]
    if key not in _shape:
        xy = static["field"][:, :2].detach().cpu()
        ei, _, e, _ = voronoi_mesh(xy, task["boundary"])
        if not torch.equal(ei, static["edge_index"].cpu()):
            raise RuntimeError("fine mesh differs from the preprocessed one")
        h = centre_distance(xy, ei)
        ei_u, (T, s) = to_undirected(static["edge_index"].cpu(), [static["T"].cpu().view(-1).double(), (e / h).double()],
                                     num_nodes=xy.size(0), reduce="mean")
        _shape[key] = (ei_u.numpy(), T.numpy(), s.numpy())
    return _shape[key]


def _flux(n, a, b, t, inlet, outlet, k_cell):
    """Flux from an inlet reservoir (p = 1) to an outlet reservoir (p = 0); the inlet / outlet cells are joined
    to them by 2 k_cell (half-cell transmissibility), all n cells are unknowns."""
    tb_in, tb_out = 2.0 * k_cell[inlet], 2.0 * k_cell[outlet]
    A = sp.coo_matrix((np.r_[-t, -t], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    A = A - sp.diags(np.asarray(A.sum(axis=1)).ravel())
    A = A + sp.diags(np.bincount(inlet, weights=tb_in, minlength=n) + np.bincount(outlet, weights=tb_out, minlength=n))
    rhs = np.bincount(inlet, weights=tb_in, minlength=n)
    p = spla.spsolve(A.tocsc(), rhs) if n > 1 else rhs / A.toarray()[0]
    return float(np.sum(tb_in * (1.0 - p[inlet])))


def upscaled_k(xy, K, V, a, b, T, S, spacing):
    """Flow-based K of one patch of fine cells (local indices, edges a-b with T and unit-K S)."""
    n = len(K)
    geometric = 10.0 ** (np.sum(V * np.log10(K)) / np.sum(V))
    if n < 2:
        return geometric
    k_axis = []
    face = S > 0
    comp = connected_components(sp.coo_matrix((np.ones(int(face.sum())), (a[face], b[face])), shape=(n, n)),
                                directed=False)[1]
    for d in (0, 1):
        c = xy[:, d]
        inlet, outlet = np.where(c <= c.min() + 0.5 * spacing)[0], np.where(c >= c.max() - 0.5 * spacing)[0]
        if c.max() - c.min() < 0.5 * spacing or np.intersect1d(inlet, outlet).size:
            continue
        if not np.isin(comp[inlet], comp[outlet]).any():   # cells joined only at corners: no path, skip the axis
            continue
        q1 = _flux(n, a, b, S, inlet, outlet, np.ones(n))
        if q1 > 0:
            k_axis.append(max(_flux(n, a, b, T, inlet, outlet, K), 0.0) / q1)
    if not k_axis:
        return geometric
    return float(np.sqrt(np.prod(k_axis))) if len(k_axis) == 2 else k_axis[0]


def apply_flow_rule(coarse, n_free, task, static):
    """coarse [n, 3] (x, y, K) with the K of the free coarse cells replaced by flow-based upscaling."""
    ei, T, S = _fine_graph(task, static)
    f = torch.as_tensor(task["field"], dtype=torch.float64)
    P = coarse[:, :2].detach().double().cpu()
    owner = nearest_site(f[:, :2], P).numpy()
    xy, K = f[:, :2].numpy(), np.clip(f[:, 2].numpy(), 1e-12, None)
    V = static["volumes"].detach().cpu().double().numpy().reshape(-1)
    same = owner[ei[0]] == owner[ei[1]]
    edge_owner = owner[ei[0]]
    K_new = coarse[:, 2].detach().double().cpu().numpy().copy()
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(len(K_new) + 1))
    for j in range(int(n_free)):
        cells = order[bounds[j]:bounds[j + 1]]
        if cells.size == 0:
            continue
        local = -np.ones(len(K), dtype=np.int64)
        local[cells] = np.arange(cells.size)
        m = same & (edge_owner == j)
        K_new[j] = upscaled_k(xy[cells], K[cells], V[cells], local[ei[0][m]], local[ei[1][m]], T[m], S[m],
                              float(static["fine_spacing"]))
    out = coarse.clone()
    out[:, 2] = torch.as_tensor(np.clip(K_new, 1e-12, None), dtype=coarse.dtype, device=coarse.device)
    return out
