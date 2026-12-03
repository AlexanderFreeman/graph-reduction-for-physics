"""Fixed cells and anchors of the coarse mesh.

Fixed cells: the sources, the sensors and their neighbours. They stay fine cells in the coarse
mesh. Anchors: one fine cell per free coarse cell, the seed around which the
coarsener builds that cell.
"""
import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

from config import DENSE_NEAREST, DENSE_STD_MIN, DENSE_STRIDE, KMEANS_LOGK_WEIGHT, dense_extra
from spatial import TIE_TOLERANCE


def fixed_cells(num_cells, edge_index, sources, sinks):
    """(fixed, free) cell ids. fixed = [neighbours..., sensors..., sources...] (sensors in the order
    of `sinks`, sources in the order of `sources`): the coarse mesh keeps this order, so the source
    cells are its last rows and the sensor cells are the rows before them."""
    src = torch.as_tensor(list(sources), dtype=torch.long, device=edge_index.device)
    snk = torch.as_tensor(list(sinks), dtype=torch.long, device=edge_index.device)
    wells = torch.cat([src, snk])
    neighbours = [torch.cat([edge_index[1][edge_index[0] == w], edge_index[0][edge_index[1] == w]]) for w in wells]
    neighbours = torch.unique(torch.cat(neighbours))
    neighbours = neighbours[~torch.isin(neighbours, wells)]
    fixed = torch.cat([neighbours, snk, src])
    is_fixed = torch.zeros(num_cells, dtype=torch.bool, device=edge_index.device)
    is_fixed[fixed] = True
    return fixed, torch.where(~is_fixed)[0]


def snap_to_cells(xy, candidates, centres):
    """For each centre in order, the nearest candidate cell not taken yet. Cells equidistant to within
    spatial.TIE_TOLERANCE (relative, on the squared distance) count as tied and the lowest cell id wins,
    so that the rounding of the coordinates cannot decide (a grid point midway between two cells).

    The m nearest candidates come from a KD-tree; the choice is accepted only if the tie window lies
    inside the m (otherwise m is doubled), so the result equals that of a full sort."""
    ids = candidates.detach().cpu().numpy()
    pts = xy.detach().cpu().double().numpy()[ids]
    tree = cKDTree(pts)
    n = len(pts)
    floor = 1e-24 * float(np.ptp(pts, axis=0).max()) ** 2
    chosen, used = [], set()
    for centre in np.asarray(centres, dtype=np.float64):
        m = min(n, 8)
        while True:
            dist, near = tree.query(centre, k=m)
            near = np.atleast_1d(near)
            d2 = ((pts[near] - centre) ** 2).sum(axis=1)
            free = np.array([int(q) not in used for q in near])
            pick = None
            if free.any():
                window = d2[free].min() * (1 + TIE_TOLERANCE) + floor
                tied = near[free & (d2 <= window)]
                pick = int(tied[np.argmin(ids[tied])])
            if m == n or (pick is not None and window < float(np.max(dist)) ** 2 * (1 - 1e-9)):
                break
            m = min(n, 2 * m)
        used.add(pick)
        chosen.append(pick)
    return candidates[torch.tensor(chosen, dtype=torch.long, device=candidates.device)]


def grid_centres(xy, count):
    """`count` points of a regular grid over the bounding box of xy (row-major, evenly thinned)."""
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    aspect = max((x1 - x0) / max(y1 - y0, 1e-9), 1e-9)
    nx = max(1, int(round(math.sqrt(count * aspect))))
    ny = int(math.ceil(count / nx))
    pts = np.stack(np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)), axis=-1).reshape(-1, 2)
    if pts.shape[0] > count:
        pts = pts[np.linspace(0, pts.shape[0] - 1, count).round().astype(int)]
    return pts.astype(np.float64)


def kmeans_centres(xy, logK, count, seed):
    """`count` k-means centres (x, y part) of the points (x, y, KMEANS_LOGK_WEIGHT * z-scored log10 K)."""
    z = (logK - logK.mean()) / (logK.std() + 1e-8)
    km = KMeans(n_clusters=count, n_init=1, random_state=seed, algorithm="lloyd", max_iter=300, tol=1e-4)
    km.fit(np.column_stack([xy, KMEANS_LOGK_WEIGHT * z]))
    return km.cluster_centers_[:, :2].astype(np.float64)


def nearest_cells(xy, cell, count=None):
    """Cells ordered by distance to `cell` (ties broken by cell id); the first `count` if given."""
    d2 = ((xy - xy[int(cell)]) ** 2).sum(axis=1)
    order = np.lexsort((np.arange(xy.shape[0]), np.round(d2, 12)))
    return order if count is None else order[:min(int(count), xy.shape[0])]


def needs_densification(xy, logK, well):
    return float(logK[nearest_cells(xy, well, DENSE_NEAREST)].std()) > DENSE_STD_MIN


def cells_around(xy, well, eligible, taken, count):
    """`count` cells spread around the source or sensor cell `well`. Take every DENSE_STRIDE-th
    eligible unoccupied cell in order of increasing distance (the 1st, (DENSE_STRIDE + 1)-th, ...)."""
    cells, passed = [], 0
    for i in nearest_cells(xy, well):
        i = int(i)
        if i not in eligible or i in taken:
            continue
        if passed % DENSE_STRIDE == 0:
            cells.append(i)
            if len(cells) == count:
                return cells
        passed += 1
    raise ValueError("not enough free cells near well/sensor %d for densification" % well)


def place_anchors(task, cell_xy, edge_index, clusters, method="grid", kmeans_seed=0):
    """Anchor cells [clusters]: a grid (or, as an ablation, k-means centres), with dense_extra(clusters) points
    moved next to each source or sensor whose surroundings are heterogeneous (std of log10 K over the
    nearest DENSE_NEAREST cells).

    task["field"] gives the exact coordinates and K for these tests; cell_xy (float32, as used
    by the model) for snapping centres to cells.
    """
    f = np.asarray(task["field"], dtype=np.float64)
    xy, logK = f[:, :2], np.log10(np.clip(f[:, 2], 1e-12, None))
    _, free = fixed_cells(len(f), edge_index, task["sources"], task["sinks"])
    candidates = [int(c) for c in task["sources"]] + [int(c) for c in np.ravel(task["sinks"])]
    wells = [w for w in candidates if needs_densification(xy, logK, w)]
    free_xy = cell_xy.detach().cpu().double().numpy()[free.cpu().numpy()]
    extra_per_well = dense_extra(clusters)
    count = clusters - extra_per_well * len(wells)
    if count < clusters / 2:
        raise ValueError("densification near %d wells/sensors would take %d of %d anchors; use more clusters"
                         % (len(wells), clusters - count, clusters))
    if method == "kmeans":
        centres = kmeans_centres(free_xy, logK[free.cpu().numpy()], count, kmeans_seed)
    else:
        centres = grid_centres(free_xy, count)
    anchors = snap_to_cells(cell_xy, free, centres).tolist()
    eligible = set(free.tolist())
    for w in wells:
        anchors += cells_around(xy, w, eligible, set(anchors), extra_per_well)
    anchors = torch.tensor(anchors, dtype=torch.long, device=free.device)
    assert anchors.numel() == clusters and torch.unique(anchors).numel() == clusters
    return anchors
