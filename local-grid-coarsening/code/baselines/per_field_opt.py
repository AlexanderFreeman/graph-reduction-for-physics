"""B5: the coarse points optimised for every field against its own fine curves (Shumilin et al., ICML 2024),
inside the coarse model of this code: an upper reference, since it needs the field's fine solution.

The free points start at the k-means centroids of B1 and are parametrised as lo + (hi - lo) sigmoid(u) in
the bounding box of the domain. The rest is the method without its learned parts (Voronoi K rule, storage,
no edge head, same solver and loss). Adam for `steps` steps; the points of the lowest loss are kept. If
points collide (invalid Voronoi mesh), the run restarts from the best points with half the step size, at
most 10 times.
"""
import time

import numpy as np
import torch

import config as C
from baselines.partition import PartitionCoarsener
from model import CoarseModel, settings_from

STEPS = 300
LR = 8e-3   # step of u; near the middle of the box a point moves about LR (hi - lo) / 4 per step


class PointsCoarsener(torch.nn.Module):
    """Free coarse points as parameters; the fixed cells as in the other coarseners."""

    def __init__(self, init_coarse, n_free, lo, hi):
        super().__init__()
        self.lo, self.hi = lo, hi
        s = ((init_coarse[:n_free, :2].detach() - lo) / (hi - lo)).clamp(1e-6, 1 - 1e-6)
        self.points = torch.nn.Parameter(torch.log(s / (1 - s)))     # u, with P = lo + (hi - lo) sigmoid(u)
        self.register_buffer("rest", init_coarse.detach().clone())
        self.n_free = int(n_free)

    def forward(self, static, sources, sinks, boundary=None):
        P = self.lo + (self.hi - self.lo) * torch.sigmoid(self.points)
        coarse = torch.cat([torch.cat([P, self.rest[:self.n_free, 2:3]], -1), self.rest[self.n_free:]], 0)
        return coarse, coarse.new_zeros((coarse.size(0), C.EMBED_DIM)), self.n_free


def optimise_field(task, static, settings, rates=None, steps=STEPS, lr=LR, log=None):
    """(model with the best points, dict with the loss history and the time)."""
    init = PartitionCoarsener(settings["clusters"], "kmeans", "geometric", settings.get("kmeans_seed", C.KMEANS_SEED))
    with torch.no_grad():
        coarse0, _, k = init(static, task["sources"], [int(c) for c in np.atleast_1d(task["sinks"])], task["boundary"])
    b = torch.as_tensor(np.asarray(task["boundary"], dtype=np.float64), dtype=coarse0.dtype)
    model = CoarseModel(settings)
    model.coarsener = PointsCoarsener(coarse0, k, b.min(0).values, b.max(0).values)
    opt = torch.optim.Adam([model.coarsener.points], lr=lr)
    history, best, best_points, t0, retries = [], float("inf"), None, time.time(), 0
    model.train()
    for step in range(steps + 1):
        opt.zero_grad()
        try:
            loss = model.loss(task, static, rates)
        except ValueError:  # invalid Voronoi mesh (points collided): back to the best points, half the step
            if best_points is None:
                raise
            if retries >= 10:
                break
            retries += 1
            with torch.no_grad():
                model.coarsener.points.copy_(best_points)
            lr *= 0.5
            opt = torch.optim.Adam([model.coarsener.points], lr=lr)
            continue
        value = float(loss)
        history.append(value)
        if np.isfinite(value) and value < best:
            best, best_points = value, model.coarsener.points.detach().clone()
        if step == steps or not np.isfinite(value):
            break
        loss.backward()
        opt.step()
        if log and step % 50 == 0:
            log("  step %d loss %.5f (best %.5f)" % (step, value, best))
    with torch.no_grad():
        model.coarsener.points.copy_(best_points)
    model.eval()
    return model, dict(loss_init=history[0], loss_best=best, steps=len(history) - 1, seconds=time.time() - t0,
                       retries=retries, history=history)


def default_settings(clusters=C.CLUSTERS):
    """The method's coarse-property rules (best preset) without the learned parts."""
    return settings_from("best", edge_head=False, clusters=clusters)
