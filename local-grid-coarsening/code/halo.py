"""Anchor halos: the cells around each anchor that may be assigned to it.

mode='khop' (default): the cells within `hops` graph hops of the anchor (see Halos.hops).
mode='hydraulic' (ablation): the same number of cells per anchor, taken in order of hydraulic
distance from the anchor: Dijkstra on the fine graph with edge cost 1 + log10(T_max / T_ij), so a
step costs at least 1 and crossing a face with T = 10^-m T_max costs 1 + m; edges with T = 0 are
not used. Such a halo is connected by construction.

The GNN runs on every halo separately (one disconnected batch). A halo depends only on the
fine graph and the anchors, so its indices are computed once per task and reused.
"""
import math

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import dijkstra
from config import HALO_COVER
from spatial import ball_edges, k_hop_balls, nearest_neighbour_distance

HALO_MODES = ("khop", "hydraulic")


def hydraulic_halos(edge_index, T, anchors, sizes, num_cells):
    """For each anchor, its `size` hydraulically nearest cells (ties: lower cell id), sorted by id."""
    ei = edge_index.detach().cpu().numpy()
    t = T.detach().cpu().double().numpy().reshape(-1)
    face = t > 0
    cost = 1.0 + np.log10(t[face].max() / t[face])
    graph = sp.csr_matrix((cost, (ei[0][face], ei[1][face])), shape=(num_cells, num_cells))
    dist = dijkstra(graph, directed=False, indices=anchors.cpu().numpy())
    ids = np.arange(num_cells)
    out = []
    for d, size in zip(dist, sizes):
        order = np.lexsort((ids, d))
        out.append(torch.as_tensor(np.sort(order[:size]), dtype=torch.long, device=edge_index.device))
    return out


class Halos:
    def __init__(self, min_hops, mode="khop"):
        self.min_hops = min_hops
        self.mode = mode
        self._cache = {}

    def hops(self, anchor_xy, fine_spacing):
        """max(min_hops, ceil(HALO_COVER * median distance to the nearest anchor in fine cells)): the halos
        cover the field also with few, widely spaced anchors."""
        spacing = float(nearest_neighbour_distance(anchor_xy).median()) / fine_spacing
        return max(self.min_hops, math.ceil(HALO_COVER * spacing))

    def build(self, key, edge_index, edge_weight, anchors, num_cells, T=None, hops=None):
        """Returns (members per anchor, batched edge_index, batched edge weights, row of each
        anchor in the batch, cell id of every batch row, anchor cell of every batch row)."""
        hops = self.min_hops if hops is None else hops
        key = (key, self.mode, hops, tuple(anchors.tolist()))
        if key not in self._cache:
            dev = edge_index.device
            nodes, sizes = k_hop_balls(edge_index, anchors.cpu().numpy(), hops, num_cells)
            if self.mode == "hydraulic":
                members = hydraulic_halos(edge_index, T, anchors, sizes.tolist(), num_cells)
                nodes = torch.cat([m.cpu() for m in members])
            edges, edge_ids = ball_edges(edge_index, nodes, sizes, num_cells)
            a = anchors.cpu().numpy().astype(np.int64)
            block = np.repeat(np.arange(len(a), dtype=np.int64), sizes)
            keys = block * num_cells + nodes.numpy()
            anchor_rows = torch.from_numpy(np.searchsorted(keys, np.arange(len(a)) * num_cells + a)).to(dev)
            rows = nodes.to(dev)
            members = list(torch.split(rows, sizes.tolist()))
            row_anchor = torch.from_numpy(a[block]).to(dev)
            self._cache[key] = (members, edges.to(dev), edge_weight[edge_ids.to(edge_weight.device)],
                                anchor_rows, rows, row_anchor)
        return self._cache[key]
