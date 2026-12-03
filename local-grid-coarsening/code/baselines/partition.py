"""B1, B2 (coarsener='partition'): a partition of the free cells without learning, then averaging.

partition='kmeans': k-means of the free cell centres (KMEANS_SEED, one initialisation).
partition='metis': METIS k-way partition with integer edge weights max(1, round(R T / max T)), R = 1e6 or
less so that the weights sum below 2^31 (METIS uses 32-bit integers); faces with T = 0 are not edges; seed 0. Coarse point = volume-weighted centroid of the part; K = volume-weighted
geometric, arithmetic or harmonic mean (`average`). The coarse grid is the Voronoi tessellation of these
points and the fixed cells. No parameters and no cell embeddings, so the edge head must be off. Empty
parts are dropped.
"""
import numpy as np
import torch
from sklearn.cluster import KMeans
from torch_geometric.utils import to_undirected

import config as C
from anchors import fixed_cells

PARTITIONS = ("kmeans", "metis")
AVERAGES = ("geometric", "arithmetic", "harmonic")
METIS_WEIGHT_RANGE = 1e6


def kmeans_labels(xy, count, seed):
    km = KMeans(n_clusters=count, n_init=1, random_state=seed, algorithm="lloyd", max_iter=300, tol=1e-4)
    return km.fit_predict(xy)


def metis_labels(edge_index, T, free, count):
    """Partition the free-cell graph with METIS, given one direction per fine edge."""
    import pymetis
    n = int(free.size)
    local = -np.ones(int(max(edge_index.max(), free.max())) + 1, dtype=np.int64)
    local[free] = np.arange(n)
    a, b = local[edge_index[0]], local[edge_index[1]]
    use = (a >= 0) & (b >= 0) & (T > 0)
    a, b, t = a[use], b[use], T[use]
    weight_range = min(METIS_WEIGHT_RANGE, (2 ** 31 - 1) // (2 * len(t)))   # the sum of all weights fits in 32 bits
    w = np.maximum(1, np.rint(weight_range * t / t.max())).astype(np.int64)
    src, dst, ww = np.r_[a, b], np.r_[b, a], np.r_[w, w]
    order = np.lexsort((dst, src))
    src, dst, ww = src[order], dst[order], ww[order]
    xadj = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=xadj[1:])
    options = pymetis.Options()
    options.seed = 0
    _, parts = pymetis.part_graph(count, xadj=xadj.tolist(), adjncy=dst.tolist(), eweights=ww.tolist(), options=options)
    return np.asarray(parts, dtype=np.int64)


def averaged_logk(K, v, labels, count, average):
    den = np.bincount(labels, weights=v, minlength=count)
    if average == "geometric":
        return np.bincount(labels, weights=v * np.log10(K), minlength=count) / den
    if average == "arithmetic":
        return np.log10(np.bincount(labels, weights=v * K, minlength=count) / den)
    if average == "harmonic":
        return np.log10(den / np.bincount(labels, weights=v / K, minlength=count))
    raise ValueError("average must be one of %s" % (AVERAGES,))


class PartitionCoarsener(torch.nn.Module):
    def __init__(self, clusters, partition="kmeans", average="geometric", kmeans_seed=C.KMEANS_SEED):
        super().__init__()
        if partition not in PARTITIONS or average not in AVERAGES:
            raise ValueError("partition must be in %s, average in %s" % (PARTITIONS, AVERAGES))
        self.clusters, self.partition, self.average, self.kmeans_seed = int(clusters), partition, average, kmeans_seed
        self._labels = {}

    def labels(self, static, free):
        """Part of every free cell (computed once per field)."""
        key = static["key"]
        if key not in self._labels:
            field = static["field"].detach().cpu().double().numpy()
            f = free.cpu().numpy()
            if self.partition == "kmeans":
                lab = kmeans_labels(field[f, :2], self.clusters, self.kmeans_seed)
            else:
                ei = static["edge_index"].cpu().numpy()
                T = static["T"].cpu().view(-1).double().numpy()
                lab = metis_labels(ei, T, f, self.clusters)
            used = np.unique(lab)                       # drop empty parts
            self._labels[key] = np.searchsorted(used, lab)
        return self._labels[key]

    def forward(self, static, sources, sinks, boundary=None):
        """Same outputs as LearnedCoarsener.forward: coarse [n, 3] (x, y, K; free cells first, then the
        fixed cells), embeddings z [n, EMBED_DIM] (zero) and the number of free coarse cells."""
        field = static["field"]
        n, dev = field.size(0), field.device
        edge_index = to_undirected(static["edge_index"], num_nodes=n)
        fixed, free = fixed_cells(n, edge_index, sources, sinks)
        lab = self.labels(static, free)
        k = int(lab.max()) + 1
        f = field.detach().cpu().double().numpy()
        free_np = free.cpu().numpy()
        v = static["volumes"].detach().cpu().double().numpy().reshape(-1)[free_np]
        xy, K = f[free_np, :2], np.clip(f[free_np, 2], 1e-12, None)
        den = np.bincount(lab, weights=v, minlength=k)
        P = np.stack([np.bincount(lab, weights=v * xy[:, d], minlength=k) / den for d in (0, 1)], 1)
        logK = averaged_logk(K, v, lab, k, self.average)
        free_rows = torch.tensor(np.c_[P, 10.0 ** logK], dtype=field.dtype, device=dev)
        fixed_rows = torch.cat([field[fixed, :2], field[fixed, 2:3].clamp_min(1e-12)], dim=-1)
        coarse = torch.cat([free_rows, fixed_rows], dim=0)
        return coarse, coarse.new_zeros((coarse.size(0), C.EMBED_DIM)), k
