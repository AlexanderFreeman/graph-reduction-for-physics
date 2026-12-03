"""Auxiliary context graph with one or more levels of proxy nodes.

The first proxy level groups free fine cells by their shortest hydraulic path to a seed:
  - Region j = the free fine cells whose 1/T path distance is smallest to anchor j (multi-source
    Dijkstra on the fine graph, cost 1 / (T_ij + PROXY_EPS); fixed cells are not part of it).
    A free cell not reached goes to its nearest anchor.
  - Proxy node j: point = volume centroid of the region, log10 K = volume mean of log10 K.
  - The first level uses Voronoi faces when at least three coarse anchors are reused. In other
    cases, proxy edges aggregate fine-grid connections between regions.
  - Each free fine cell is joined to its proxy node by an edge of weight 1.
Each requested level has an explicit size. Smaller levels group the previous regions
using new grid or k-means seeds. A larger level repartitions the fine cells and links
regions across the two levels wherever their fine-cell memberships overlap.
The halo GCN runs on the combined graph, with the fine cells first and the proxy levels in order.
Only fine cells within `hops` FINE-graph hops of the anchor may be assigned to it.
"""
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import dijkstra
from torch_geometric.utils import to_undirected

from anchors import grid_centres, kmeans_centres, snap_to_cells
from physics import centre_distance, transmissibility
from spatial import nearest_with_ties
from voronoi import voronoi_mesh

PROXY_EPS = 1e-12
VERTICAL_WEIGHT = 1.0


def proxy_regions(edge_index, T, anchors, fixed, xy):
    """Region label (anchor position 0..k-1) of every fine cell, -1 for the fixed cells."""
    n = xy.size(0)
    ei = edge_index.detach().cpu().numpy()
    t = T.detach().cpu().double().numpy().reshape(-1)
    free = np.ones(n, dtype=bool)
    free[fixed.cpu().numpy()] = False
    use = free[ei[0]] & free[ei[1]]
    graph = sp.csr_matrix((1.0 / (t[use] + PROXY_EPS), (ei[0][use], ei[1][use])), shape=(n, n))
    a = anchors.cpu().numpy()
    _, _, source = dijkstra(graph, directed=False, indices=a, min_only=True, return_predecessors=True)
    position = {int(c): j for j, c in enumerate(a)}
    label = np.array([position.get(int(s), -1) for s in source])
    label[~free] = -1
    orphans = np.where(free & (label < 0))[0]
    if orphans.size:
        xy_cpu = xy.detach().cpu()
        label[orphans] = nearest_with_ties(xy_cpu[orphans], xy_cpu[anchors.cpu()]).numpy()
    return torch.as_tensor(label, dtype=torch.long)


def proxy_seeds(xy, logK, candidates, count, method, seed):
    positions = xy[candidates].detach().double().cpu().numpy()
    if count == 1:
        centres = positions.mean(axis=0, keepdims=True)
    elif method == "grid":
        centres = grid_centres(positions, count)
    else:
        values = logK[candidates].detach().double().cpu().numpy()
        centres = kmeans_centres(positions, values, count, seed)
    return snap_to_cells(xy, candidates, centres)


def region_stats(xy, logK, volumes, labels, count):
    mass = volumes.new_zeros(count).index_add_(0, labels, volumes)
    points = xy.new_zeros((count, 2)).index_add_(0, labels, volumes[:, None] * xy)
    permeability = logK.new_zeros(count).index_add_(0, labels, volumes * logK)
    return mass, points / mass[:, None], permeability / mass


def region_edges(edge_index, weight, labels, count):
    src, dst = edge_index
    a, b = labels[src], labels[dst]
    keep = (src < dst) & (a >= 0) & (b >= 0) & (a != b)
    a, b = a[keep], b[keep]
    # Count each child edge once before making the parent graph bidirectional.
    pairs = torch.stack([torch.minimum(a, b), torch.maximum(a, b)])
    return to_undirected(pairs, weight.view(-1)[keep], num_nodes=count, reduce="sum")


@torch.no_grad()
def build_proxy(edge_index, T, volumes, xy, logK, anchors, fixed, boundary, sizes=None,
                method="grid", seed=40, reuse_anchors=True):
    """Build the combined graph from an undirected fine graph (edge_index, T)."""
    n, k = xy.size(0), anchors.numel()
    sizes = tuple(sizes) if sizes is not None else (k,)
    if not sizes or any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("proxy sizes must be positive integers")
    free = torch.ones(n, dtype=torch.bool, device=xy.device)
    free[fixed] = False
    cells = torch.where(free)[0]
    if max(sizes) > cells.numel():
        raise ValueError(f"requested {max(sizes)} proxy nodes, but the field has {cells.numel()} free cells")
    v = volumes.view(-1).to(xy.dtype)[cells]
    count = sizes[0]
    reuse_anchors = reuse_anchors and count == k
    seeds = anchors if reuse_anchors else proxy_seeds(xy, logK, cells, count, method, seed)
    label = proxy_regions(edge_index, T, seeds, fixed, xy).to(xy.device)
    mass, P, logK_p = region_stats(xy[cells], logK[cells], v, label[cells], count)
    if reuse_anchors and count >= 3:
        ei_p, _, face_p, _ = voronoi_mesh(P, boundary)
        T_p = transmissibility(torch.pow(10.0, logK_p), face_p, centre_distance(P, ei_p), ei_p)
        ei_p = torch.cat([ei_p, ei_p.flip(0)], 1).to(edge_index.device)
        T_p = torch.cat([T_p.view(-1), T_p.view(-1)]).to(T.dtype)
    else:
        ei_p, T_p = region_edges(edge_index, T, label, count)

    vert = torch.stack([cells, label[cells] + n])
    points, log_permeabilities = [P], [logK_p]
    edges = [edge_index, ei_p + n, torch.cat([vert, vert.flip(0)], 1)]
    weights = [T.view(-1), T_p, T.new_full((2 * cells.numel(),), VERTICAL_WEIGHT)]
    labels = label
    child_start = n
    for previous, count in zip(sizes, sizes[1:]):
        parent_start = child_start + previous
        if count <= previous:
            children = torch.arange(previous, device=xy.device)
            if count == 1:
                parent = torch.zeros_like(children)
            elif count == previous:
                parent = children
            else:
                seeds = proxy_seeds(P, logK_p, children, count, method, seed)
                parent = proxy_regions(ei_p, T_p, seeds, fixed[:0], P).to(xy.device)
            next_labels = torch.full_like(labels, -1)
            next_labels[cells] = parent[labels[cells]]
            links = torch.stack([children, parent])
            if count < previous:
                mass, P, logK_p = region_stats(P, logK_p, mass, parent, count)
                ei_p, T_p = region_edges(ei_p, T_p, parent, count)
        else:
            seeds = proxy_seeds(xy, logK, cells, count, method, seed)
            next_labels = proxy_regions(edge_index, T, seeds, fixed, xy).to(xy.device)
            links = torch.stack([labels[cells], next_labels[cells]]).unique(dim=1)
            mass, P, logK_p = region_stats(xy[cells], logK[cells], v, next_labels[cells], count)
            ei_p, T_p = region_edges(edge_index, T, next_labels, count)
        vert = links + links.new_tensor([[child_start], [parent_start]])
        edges.extend([ei_p + parent_start, torch.cat([vert, vert.flip(0)], 1)])
        weights.extend([T_p, T.new_full((2 * links.size(1),), VERTICAL_WEIGHT)])
        points.append(P)
        log_permeabilities.append(logK_p)
        child_start, labels = parent_start, next_labels

    return dict(label=label, xy=torch.cat(points), logK=torch.cat(log_permeabilities),
                edge_index=torch.cat(edges, 1), weight=torch.cat(weights), level_sizes=sizes,
                n_fine_edges=edge_index.size(1))
