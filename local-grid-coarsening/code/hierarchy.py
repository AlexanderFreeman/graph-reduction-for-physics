"""Automatic hierarchy of the fine graph by greedy heavy-edge matching.

Level 0 is the fine graph with edge weights T_ij. Each next level pairs every node with the
neighbour joined by its heaviest still-free edge (edges taken in decreasing log10 T, ties by
node ids); nodes left unmatched join the parent of their heaviest matched neighbour. Parent
edge weights are sums of the child edge weights, parent volumes sums of child volumes. The
hierarchy is repeated until one node is left (about log2 N levels) and depends only on the
fine mesh and K, so it is built once per field.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import math

import torch


Edge = Tuple[int, int, float]


def _canonical_edges(edge_index: torch.Tensor,
                     edge_weight: torch.Tensor) -> List[Edge]:
    ei = edge_index.detach().cpu().to(torch.long)
    ew = edge_weight.detach().cpu().reshape(-1).to(torch.float64)
    pairs: Dict[Tuple[int, int], float] = {}
    for p in range(ei.size(1)):
        a = int(ei[0, p]); b = int(ei[1, p])
        if a == b:
            continue
        u, v = (a, b) if a < b else (b, a)
        w = float(ew[p])
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("Hierarchy edge weights must be finite and non-negative")
        old = pairs.get((u, v))
        if old is None or w > old:
            pairs[(u, v)] = w
    return [(u, v, pairs[(u, v)]) for u, v in sorted(pairs)]


def _quantised_log_weight(w: float) -> int:
    return int(round(math.log10(max(float(w), 1e-30)) * 1e8))


def _greedy_heavy_edge_parent(num_nodes: int,
                              edges: List[Edge]) -> Tuple[torch.Tensor, int]:
    parent = torch.full((num_nodes,), -1, dtype=torch.long)
    used = torch.zeros(num_nodes, dtype=torch.bool)
    ordered = sorted(
        edges,
        key=lambda e: (-_quantised_log_weight(e[2]), int(e[0]), int(e[1])),
    )
    next_parent = 0
    for u, v, _ in ordered:
        if not bool(used[u]) and not bool(used[v]):
            parent[u] = next_parent
            parent[v] = next_parent
            used[u] = True
            used[v] = True
            next_parent += 1

    unmatched = torch.where(~used)[0].tolist()
    if next_parent == 0 and len(unmatched) > 1:
        for q in range(0, len(unmatched), 2):
            for node in unmatched[q:q + 2]:
                parent[node] = next_parent
            next_parent += 1
    else:
        neighbours: Dict[int, List[Tuple[int, int]]] = {
            int(node): [] for node in unmatched}
        for u, v, w in edges:
            qw = _quantised_log_weight(w)
            if u in neighbours and bool(used[v]):
                neighbours[u].append((qw, v))
            if v in neighbours and bool(used[u]):
                neighbours[v].append((qw, u))
        for node in unmatched:
            candidates = neighbours[node]
            if candidates:
                _, other = min(candidates, key=lambda z: (-z[0], z[1]))
                parent[node] = parent[other]
            else:
                parent[node] = next_parent
                next_parent += 1

    if bool((parent < 0).any()):
        raise RuntimeError("Heavy-edge matching left unassigned nodes")
    if num_nodes > 1 and next_parent >= num_nodes:
        raise RuntimeError("Automatic hierarchy failed to shrink a level")
    return parent, next_parent


def _coarsen_edges(parent: torch.Tensor, edges: List[Edge]) -> List[Edge]:
    coarse: Dict[Tuple[int, int], float] = {}
    for u, v, w in edges:
        a = int(parent[u]); b = int(parent[v])
        if a == b:
            continue
        x, y = (a, b) if a < b else (b, a)
        coarse[(x, y)] = coarse.get((x, y), 0.0) + float(w)
    return [(u, v, coarse[(u, v)]) for u, v in sorted(coarse)]


def _directed_tensors(edges: List[Edge]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not edges:
        return (torch.empty((2, 0), dtype=torch.long),
                torch.empty((0,), dtype=torch.float32))
    src, dst, weight = [], [], []
    for u, v, w in edges:
        src.extend((u, v)); dst.extend((v, u)); weight.extend((w, w))
    return (torch.tensor([src, dst], dtype=torch.long),
            torch.tensor(weight, dtype=torch.float32))


def build_heavy_edge_hierarchy(num_nodes: int,
                               edge_index: torch.Tensor,
                               edge_weight: torch.Tensor,
                               volumes: torch.Tensor,
                               max_levels: int | None = None) -> Dict[str, object]:
    n = int(num_nodes)
    if n < 1:
        raise ValueError("Hierarchy needs at least one node")
    v0 = volumes.detach().cpu().reshape(-1).to(torch.float32)
    if v0.numel() != n:
        raise ValueError("volumes must have one entry per fine node")
    if not bool(torch.isfinite(v0).all()) or bool((v0 <= 0).any()):
        raise ValueError("Hierarchy volumes must be finite and positive")

    edges = _canonical_edges(edge_index, edge_weight)
    ei0, ew0 = _directed_tensors(edges)
    parents: List[torch.Tensor] = []
    edge_indices: List[torch.Tensor] = [ei0]
    edge_weights: List[torch.Tensor] = [ew0]
    level_volumes: List[torch.Tensor] = [v0]
    sizes = [n]

    while n > 1 and (max_levels is None or len(parents) < max_levels):
        parent, n_next = _greedy_heavy_edge_parent(n, edges)
        v_next = torch.zeros(n_next, dtype=torch.float32)
        v_next.scatter_add_(0, parent, level_volumes[-1])
        edges = _coarsen_edges(parent, edges)
        ei_next, ew_next = _directed_tensors(edges)
        parents.append(parent)
        edge_indices.append(ei_next)
        edge_weights.append(ew_next)
        level_volumes.append(v_next)
        sizes.append(n_next)
        n = n_next

    return {
        "sizes": sizes,
        "parents": parents,
        "edge_indices": edge_indices,
        "edge_weights": edge_weights,
        "volumes": level_volumes,
    }


def hierarchy_to(hierarchy: Dict[str, object], device: torch.device):
    return {key: ([x.to(device) for x in value] if key != "sizes" else list(value))
            for key, value in hierarchy.items()}
