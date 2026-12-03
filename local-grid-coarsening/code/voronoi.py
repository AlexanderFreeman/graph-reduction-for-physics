"""Voronoi geometry of a point set clipped to a convex domain.

Cell areas and face lengths are differentiable with respect to the points, which is how the
coarse mesh geometry passes gradients back to the learned coarse points.
"""
import numpy as np
import torch
from scipy.spatial import Delaunay
from trimesh import Trimesh


def delaunay_edges(points):
    """Unique Delaunay edges [E, 2] in a deterministic order.

    A full tensor grid is split into triangles explicitly (Qhull is ambiguous on co-circular
    points); any other point set goes to Qhull.
    """
    p = np.ascontiguousarray(points, dtype=np.float64)
    if len(np.unique(p, axis=0)) != len(p):
        raise ValueError("duplicate Voronoi sites")
    xs, ix = np.unique(p[:, 0], return_inverse=True)
    ys, iy = np.unique(p[:, 1], return_inverse=True)
    if len(xs) >= 2 and len(ys) >= 2 and len(xs) * len(ys) == len(p):
        grid = np.empty((len(xs), len(ys)), dtype=np.int64)
        grid[ix, iy] = np.arange(len(p))
        a, b = grid[:-1, :-1].ravel(), grid[1:, :-1].ravel()
        c, d = grid[1:, 1:].ravel(), grid[:-1, 1:].ravel()
        faces = np.r_[np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    else:
        faces = Delaunay(p, qhull_options="Qbb Qc Qz Q12").simplices
    faces = np.sort(faces, axis=1)
    faces = faces[np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))]
    edges = Trimesh(p, faces, process=False).edges_unique
    return torch.from_numpy(np.ascontiguousarray(edges, dtype=np.int64).copy())


def _domain(boundary, device):
    """Counter-clockwise polygon b, outward normals and offsets: inside means b @ n <= rhs."""
    b = torch.as_tensor(boundary, dtype=torch.float64, device=device)
    if torch.equal(b[0], b[-1]):
        b = b[:-1]
    signed_area = (b[:, 0] * torch.roll(b[:, 1], -1) - b[:, 1] * torch.roll(b[:, 0], -1)).sum()
    if float(signed_area) < 0:
        b = torch.flip(b, [0])
    edge = torch.roll(b, -1, 0) - b
    normal = torch.stack([edge[:, 1], -edge[:, 0]], 1)
    rhs = (normal * b).sum(1)
    if bool(((b @ normal.T - rhs) > 1e-10).any()):
        raise ValueError("only convex domains are supported")
    return b, normal, rhs


def _cut(poly, count, normal, rhs, active):
    """Clip every polygon (padded to equal length) by its half-plane normal . x <= rhs."""
    n, k, _ = poly.shape
    ix = torch.arange(k, device=poly.device)[None, :].expand(n, -1)
    valid = ix < count[:, None]
    prev_ix = torch.where(ix == 0, (count - 1).clamp_min(0)[:, None], ix - 1).clamp_min(0)
    prev = poly.gather(1, prev_ix[:, :, None].expand(-1, -1, 2))
    dc = (poly * normal[:, None, :]).sum(2) - rhs[:, None]
    dp = (prev * normal[:, None, :]).sum(2) - rhs[:, None]
    inside_cur = (dc <= 0) | ~active[:, None]
    inside_prev = (dp <= 0) | ~active[:, None]
    crossing = valid & (inside_cur != inside_prev)
    den = dp - dc
    t = torch.where(crossing, dp / torch.where(crossing, den, torch.ones_like(den)), torch.zeros_like(dp))
    intersection = prev + t[:, :, None] * (poly - prev)
    values = torch.stack([intersection, poly], 2).reshape(n, 2 * k, 2)
    keep = torch.stack([crossing, valid & inside_cur], 2).reshape(n, 2 * k)
    order_key = (~keep).long() * (2 * k) + torch.arange(2 * k, device=poly.device)[None, :]
    order = torch.argsort(order_key, dim=1)[:, :k + 1]
    return values.gather(1, order[:, :, None].expand(-1, -1, 2)), keep.sum(1)


def voronoi_mesh(points, boundary):
    """Clipped Voronoi mesh of `points` [N, 2].

    Returns edge_index [2, E] (one direction per Delaunay edge), cell areas [N], face lengths [E]
    and the list of cells touching the domain boundary. Each cell is the domain polygon cut by
    the bisector half-planes of its Delaunay neighbours.
    """
    pairs = delaunay_edges(points.detach().double().cpu().numpy()).to(points.device)
    xy = points.to(torch.float64)
    b, b_normal, b_rhs = _domain(boundary, xy.device)
    n = len(xy)
    neighbours = [[] for _ in range(n)]
    for i, j in pairs.tolist():
        neighbours[i].append(j)
        neighbours[j].append(i)
    degree = max(map(len, neighbours))
    ind = np.array([sorted(v) + [i] * (degree - len(v)) for i, v in enumerate(neighbours)], dtype=np.int64)
    ind = torch.from_numpy(ind).to(xy.device)
    active = ind != torch.arange(n, device=xy.device)[:, None]
    normal = xy[ind] - xy[:, None, :]
    rhs = (normal * (xy[ind] + xy[:, None, :]) * .5).sum(2)

    # Cell polygons and areas (shoelace formula).
    poly = b[None, :, :].expand(n, -1, -1)
    count = torch.full((n,), len(b), device=xy.device, dtype=torch.long)
    for j in range(degree):
        poly, count = _cut(poly, count, normal[:, j], rhs[:, j], active[:, j])
    ix = torch.arange(poly.shape[1], device=xy.device)[None, :].expand(n, -1)
    valid = ix < count[:, None]
    nxt = torch.where(ix + 1 < count[:, None], ix + 1, torch.zeros_like(ix))
    q = poly.gather(1, nxt[:, :, None].expand(-1, -1, 2))
    areas = .5 * torch.where(valid, poly[:, :, 0] * q[:, :, 1] - poly[:, :, 1] * q[:, :, 0], 0.).sum(1).abs()
    if bool((count < 3).any()) or bool((areas <= 0).any()):
        raise ValueError("empty Voronoi cell; check the domain and the points")

    # Face length: the part of the bisector line of (i, j) allowed by all other half-planes of i
    # and by the domain, written as an interval [lo, hi] of the line parameter.
    i, j = pairs.T
    d = xy[j] - xy[i]
    tangent = torch.stack([-d[:, 1], d[:, 0]], 1) / torch.linalg.vector_norm(d, dim=1)[:, None]
    mid = (xy[i] + xy[j]) * .5
    A = torch.cat([normal[i], b_normal[None, :, :].expand(len(i), -1, -1)], 1)
    B = torch.cat([rhs[i], b_rhs[None, :].expand(len(i), -1)], 1)
    slope = (A * tangent[:, None, :]).sum(2)
    bound = B - (A * mid[:, None, :]).sum(2)
    enabled = torch.cat([active[i] & (ind[i] != j[:, None]),
                         torch.ones((len(i), len(b)), dtype=torch.bool, device=xy.device)], 1)
    parallel = slope.abs() <= 1e-14 * torch.linalg.vector_norm(A, dim=2).clamp_min(1.)
    cut = bound / torch.where(parallel, torch.ones_like(slope), slope)
    lo = torch.where(enabled & ~parallel & (slope < 0), cut, -torch.inf).max(1).values
    hi = torch.where(enabled & ~parallel & (slope > 0), cut, torch.inf).min(1).values
    impossible = (enabled & parallel & (bound < -1e-12)).any(1)
    length = torch.where(impossible, torch.zeros_like(lo), (hi - lo).clamp_min(0))

    domain_area = .5 * (b[:, 0] * torch.roll(b[:, 1], -1) - b[:, 1] * torch.roll(b[:, 0], -1)).sum().abs()
    if not torch.allclose(areas.sum(), domain_area, rtol=1e-9, atol=1e-11):
        raise ValueError("Voronoi cells do not cover the domain")
    on_boundary = [c for c in range(n) if bool(((poly[c, :int(count[c])] @ b_normal.T - b_rhs).abs() <= 1e-10).any())]
    return pairs.T.contiguous(), areas.to(points.dtype), length.to(points.dtype), on_boundary
