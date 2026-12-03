"""Per-field data that does not depend on the network: fine mesh, anchors, hierarchy and the
fine responses for the optional source-response target. Computed once per field (and number of clusters)."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.utils import to_undirected

import config as C
from anchors import place_anchors
from data import check_task, initial_pressure, wells
from hierarchy import build_heavy_edge_hierarchy, hierarchy_to
from physics import centre_distance, transmissibility
from reproducibility import cached, digest, task_digest
from solver import SparseSolver, roll_out
from voronoi import voronoi_mesh

_static = {}


def fine_spacing(xy):
    """Median distance from a fine cell centre to its nearest neighbour."""
    d, _ = cKDTree(xy).query(xy, k=2)
    return float(np.median(d[:, 1]))


def _build(task, clusters, anchors, kmeans_seed):
    field = torch.tensor(task["field"], dtype=torch.float)
    edge_index, volumes, face_length, boundary_cells = voronoi_mesh(field[:, :2], task["boundary"])
    T = transmissibility(field[:, 2], face_length, centre_distance(field[:, :2], edge_index), edge_index)
    anchor_cells = place_anchors(task, field[:, :2], to_undirected(edge_index, T)[0], clusters, anchors, kmeans_seed)
    # The hierarchy orders the edges by weight; equal weights must stay equal, so it is built from the
    # transmissibilities of the float64 geometry (float32 round-off would decide between equal faces).
    f64 = torch.tensor(task["field"], dtype=torch.float64)
    ei64, vol64, e64, _ = voronoi_mesh(f64[:, :2], task["boundary"])
    T64 = transmissibility(f64[:, 2], e64, centre_distance(f64[:, :2], ei64), ei64)
    return dict(field=field, edge_index=edge_index, T=T, volumes=volumes, boundary_cells=boundary_cells,
                anchors=anchor_cells, hierarchy=build_heavy_edge_hierarchy(field.size(0), ei64, T64, vol64),
                fine_spacing=fine_spacing(np.asarray(task["field"], dtype=np.float64)[:, :2]))


def static_data(task, clusters=C.CLUSTERS, anchors="grid", kmeans_seed=C.KMEANS_SEED):
    """Fine mesh (edge_index, T, volumes, boundary_cells), anchors, hierarchy and fine spacing of
    one field. static["key"] identifies the field and settings (used by in-memory caches)."""
    check_task(task)
    settings = dict(task=task_digest(task), clusters=int(clusters),
                    dense=[C.dense_extra(clusters), C.DENSE_STD_MIN, C.DENSE_NEAREST, C.DENSE_STRIDE])
    if anchors != "grid":
        settings.update(anchors=anchors, kmeans_seed=int(kmeans_seed))
    # Include the transmissibility rule in the preprocessing cache key.
    settings.update(transmissibility="exact")
    key = digest(settings)
    if key not in _static:
        _static[key] = dict(cached("static", settings, lambda: _build(task, clusters, anchors, kmeans_seed)),
                            key=key)
    return _static[key]


def static_for(task, settings):
    """static_data with the clusters / anchor settings of a model."""
    return static_data(task, settings["clusters"], settings.get("anchors", "grid"),
                       settings.get("kmeans_seed", C.KMEANS_SEED))


def to_device(static, device):
    if device.type == "cpu":
        return static
    return {k: (hierarchy_to(v, device) if k == "hierarchy" else v.to(device) if torch.is_tensor(v) else v)
            for k, v in static.items()}


def fine_rollout(task, static, cells):
    """Pressure history [len(cells), n_steps] of the fine model: the same two-point scheme on the fine
    mesh with precomputed T, implicit Euler in float64 with a sparse LU (the
    history is stored in float32)."""
    T = static["T"].reshape(-1).double()
    V = static["volumes"].reshape(-1).double()
    n = V.numel()
    w = torch.zeros((n, 1), dtype=torch.float64)
    p_bhp = torch.zeros_like(w)
    for cell, bhp in wells(task):
        w[cell], p_bhp[cell] = 1.0, bhp
    p0 = torch.as_tensor(initial_pressure(task)).view(-1, 1)
    with torch.no_grad():
        return roll_out(SparseSolver(), int(task["n_steps"]), V, torch.ones(n, dtype=torch.float64),
                        T, torch.ones_like(T), static["edge_index"], w, p_bhp, float(task["dt"]), keep=cells, p0=p0)


def fine_well_rates(task, static):
    """q_w(t) = p_bhp,w - p_w(t) for every well of the fine model, [n_wells, n_steps]."""
    if not wells(task):
        return torch.zeros((0, int(task["n_steps"])), dtype=torch.float32)

    def compute():
        p = fine_rollout(task, static, [cell for cell, _ in wells(task)])
        bhp = np.array([[b] for _, b in wells(task)])
        return torch.as_tensor(bhp - p.double().numpy(), dtype=torch.float32)
    return cached("well_rates", dict(task=task_digest(task), transmissibility="exact"), compute)
