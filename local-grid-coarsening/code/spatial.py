"""Neighbour searches that replace dense distance matrices and per-anchor graph searches.

These routines use less time or memory than the dense or per-anchor operations listed below.

  nearest_site   torch.cdist(query, sites).argmin(1) (see there) O(Q log S) instead of O(Q S)
  k_hop_balls    k_hop_subgraph(a, hops, ...)[0] for all seeds  one sparse BFS instead of one per seed
  ball_edges     subgraph(ball, edge_index, ...) for all balls  one pass over the edges of the balls
  nearest_neighbour_distance  cdist(x, x) with inf diagonal, min(1)  O(k log k) time, O(k) memory
  pairwise_min                pdist(x).min()                         O(k log k) time, O(k) memory
  pairwise_median             pdist(x).median()                      O(k^2) time, O(k) memory instead of O(k^2)
"""
import numpy as np
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree

NEAREST_CANDIDATES = 8
TIE_TOLERANCE = 1e-3    # nearest_with_ties: relative tolerance on squared distances
# Up to this many entries (query points x sites) the dense computation is used (faster there);
# larger problems use the KD-tree.
DENSE_LIMIT = 1 << 22
# pairwise_median: distances computed per block; largest number collected in the last pass; histogram bins.
PAIR_BLOCK = 1 << 18
MEDIAN_COLLECT = 1 << 20
MEDIAN_BINS = 4096


def nearest_site(query, sites):
    """Index of the nearest site for every query point. query [Q, 2], sites [S, 2]: float64 CPU tensors.

    Q x S <= DENSE_LIMIT: torch.cdist(query, sites).argmin(1). Larger: KD-tree candidates, exact
    squared distances among them, ties to the lower site index. The two can differ only where two
    sites are equidistant to within the rounding of cdist (about 1e-16 of |x|^2)."""
    if query.size(0) * sites.size(0) <= DENSE_LIMIT:
        return torch.cdist(query, sites).argmin(1)
    q, s = query.numpy(), sites.numpy()
    m = min(NEAREST_CANDIDATES, len(s))
    _, idx = cKDTree(s).query(q, k=m)
    idx = idx.reshape(len(q), -1)
    d2 = ((q[:, None, :] - s[idx]) ** 2).sum(-1)
    best = np.lexsort((idx, d2), axis=1)[:, 0]
    return torch.from_numpy(np.ascontiguousarray(idx[np.arange(len(q)), best])).long()


def nearest_with_ties(query, sites):
    """Nearest site of every query point, with sites equidistant to within TIE_TOLERANCE (relative, on the
    squared distance) resolved to the lowest site index, so that rounding of the coordinates cannot decide.
    For few query points (dense [Q, S] distances)."""
    d2 = ((query.double()[:, None, :] - sites.double()[None, :, :]) ** 2).sum(-1)
    near = d2 <= d2.min(dim=1, keepdim=True).values * (1 + TIE_TOLERANCE)
    return near.to(torch.int8).argmax(dim=1)


def k_hop_balls(edge_index, seeds, hops, num_nodes):
    """Nodes within `hops` hops of every seed, as torch_geometric.utils.k_hop_subgraph(seed, hops,
    edge_index)[0] (a hop goes from an edge's target to its source). Returns (nodes, sizes): the sorted
    node ids of ball 0, then of ball 1, ... (int64, CPU), and the size of each ball."""
    ei = edge_index.detach().cpu().numpy()
    seeds = np.asarray(seeds, dtype=np.int64).reshape(-1)
    step = sp.csr_matrix((np.ones(ei.shape[1], dtype=np.int32), (ei[1], ei[0])), shape=(num_nodes, num_nodes))
    reach = sp.csr_matrix((np.ones(len(seeds), dtype=np.int32), (np.arange(len(seeds)), seeds)),
                          shape=(len(seeds), num_nodes))
    for _ in range(int(hops)):
        reach = reach + reach @ step
        reach.data[:] = 1
    reach.sort_indices()
    return torch.from_numpy(reach.indices.astype(np.int64)), np.diff(reach.indptr)


def ball_edges(edge_index, nodes, sizes, num_nodes):
    """The edges of edge_index with both ends in the same ball, for all balls at once: equal to
    torch.cat([subgraph(ball_j, edge_index, relabel_nodes=True)[0] + offset_j for j]) with the balls
    given as (nodes, sizes) of k_hop_balls (each ball sorted). Returns (edges [2, M] as positions in
    `nodes`, the id of each edge in edge_index), both int64 CPU; ball by ball, edges in edge_index order."""
    ei = edge_index.detach().cpu().numpy()
    src, dst = ei[0], ei[1]
    nodes = nodes.numpy() if torch.is_tensor(nodes) else np.asarray(nodes)
    sizes = np.asarray(sizes, dtype=np.int64)
    ball = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)       # ball of every position
    keys = ball * num_nodes + nodes                                       # increasing: balls in order, nodes sorted
    by_source = np.argsort(src, kind="stable")                            # edge ids grouped by source, in order
    start = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=num_nodes), out=start[1:])
    degree = start[nodes + 1] - start[nodes]
    position = np.repeat(np.arange(len(nodes), dtype=np.int64), degree)   # position of the edge's source
    first = np.repeat(start[nodes], degree)
    rank = np.arange(len(position), dtype=np.int64) - np.repeat(np.cumsum(degree) - degree, degree)
    edge = by_source[first + rank]
    target_key = ball[position] * num_nodes + dst[edge]
    target = np.searchsorted(keys, target_key)
    inside = target < len(keys)
    inside[inside] = keys[target[inside]] == target_key[inside]
    position, target, edge, which = position[inside], target[inside], edge[inside], ball[position[inside]]
    order = np.lexsort((edge, which))
    edges = np.stack([position[order], target[order]])
    return torch.from_numpy(np.ascontiguousarray(edges)), torch.from_numpy(np.ascontiguousarray(edge[order]))


def nearest_neighbour_distance(points):
    """Distance from every point to its nearest other point (0 for a duplicated point), as
    torch.cdist(points, points).fill_diagonal_(inf).min(1).values; same dtype and device as points.
    k^2 <= DENSE_LIMIT: exactly that. Larger: KD-tree on a float64 CPU copy, so the values are the
    exact distances (cdist of the dense path differs from them by its rounding)."""
    k = points.size(0)
    if k * k <= DENSE_LIMIT:
        return torch.cdist(points, points).fill_diagonal_(float("inf")).min(dim=1).values
    x = points.detach().double().cpu().numpy()
    d, _ = cKDTree(x).query(x, k=2)     # [:, 0] is the point itself (or a duplicate at distance 0)
    return torch.from_numpy(np.ascontiguousarray(d[:, 1])).to(dtype=points.dtype, device=points.device)


def pairwise_min(points):
    """torch.pdist(points).min() as a 0-dim tensor: exactly that for k^2 <= DENSE_LIMIT, otherwise
    the smallest nearest_neighbour_distance (the exact distance)."""
    k = points.size(0)
    if k * k <= DENSE_LIMIT:
        return torch.pdist(points).min()
    return nearest_neighbour_distance(points).min()


def _pair_blocks(points):
    """The distances of all pairs i < j, as torch.pdist computes them (differences, not the
    matrix-product form), in blocks of at most about PAIR_BLOCK values."""
    k = points.size(0)
    rows = max(1, PAIR_BLOCK // k)
    col = torch.arange(k, device=points.device)
    for s in range(0, k, rows):
        e = min(k, s + rows)
        d = torch.cdist(points[s:e], points, compute_mode="donot_use_mm_for_euclid_dist")
        yield d[col[None, :] > torch.arange(s, e, device=points.device)[:, None]]


def pairwise_median(points):
    """torch.pdist(points).median() (the lower of the two middle values), as a 0-dim tensor.
    k^2 <= DENSE_LIMIT: exactly that. Larger: the same distances block by block, the median found by
    narrowing histograms (each pass O(k^2) time, O(k) memory) until the bin holding it has at most
    MEDIAN_COLLECT values, which are then collected and sorted. Equal to the dense result up to the
    rounding in which pdist and cdist may differ."""
    k = points.size(0)
    if k * k <= DENSE_LIMIT:
        return torch.pdist(points).median()
    with torch.no_grad():
        rank = (k * (k - 1) // 2 - 1) // 2
        lo = torch.zeros((), dtype=points.dtype, device=points.device)
        hi = (points.max(0).values - points.min(0).values).norm()       # bounds every distance
        filters, count = [], None                                      # (lo, width, bin) of each narrowing
        while True:
            if count is not None and (count <= MEDIAN_COLLECT or lo == hi):
                if lo == hi:
                    return lo.clone()
                values = torch.cat([v[_inside(v, filters)] for v in _pair_blocks(points)])
                return values.sort().values[rank]
            width = (hi - lo) / MEDIAN_BINS
            counts = torch.zeros(MEDIAN_BINS, dtype=torch.long, device=points.device)
            low = torch.full((MEDIAN_BINS,), float("inf"), dtype=points.dtype, device=points.device)
            high = torch.full((MEDIAN_BINS,), -float("inf"), dtype=points.dtype, device=points.device)
            for v in _pair_blocks(points):
                v = v[_inside(v, filters)]
                b = _bin(v, lo, width)
                counts += torch.bincount(b, minlength=MEDIAN_BINS)
                low.scatter_reduce_(0, b, v, "amin")
                high.scatter_reduce_(0, b, v, "amax")
            below = torch.cumsum(counts, 0) - counts
            j = int(torch.searchsorted(torch.cumsum(counts, 0), torch.tensor(rank + 1, device=points.device)))
            filters.append((lo, width, j))
            rank -= int(below[j])
            count, lo, hi = int(counts[j]), low[j], high[j]


def _bin(v, lo, width):
    if float(width) == 0.0:
        return torch.zeros_like(v, dtype=torch.long)
    return ((v - lo) / width).floor().long().clamp_(0, MEDIAN_BINS - 1)


def _inside(v, filters):
    keep = torch.ones_like(v, dtype=torch.bool)
    for lo, width, j in filters:
        keep &= _bin(v, lo, width) == j
    return keep
