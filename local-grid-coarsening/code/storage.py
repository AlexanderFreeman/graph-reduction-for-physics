"""Storage volume of the coarse cells (setting `storage`).

full : V_j = area of the coarse Voronoi cell.
rock : treat fine cells below barrier_logk (default config.BARRIER_LOGK, in log10 K) as slowly
       filling over the simulated interval. Reduce coarse storage by their volume fraction.
       V_j <- V_j * max(1 - barrier volume fraction of cell j, FLOOR).
Fine cells belong to the nearest coarse point. The fraction carries no gradient.
"""
import torch

from spatial import nearest_site

FLOOR = 0.02
STORAGE_MODES = ("full", "rock")


def storage_volume(areas, points, task, fine_volumes, mode, barrier_logk):
    if mode not in STORAGE_MODES:
        raise ValueError("storage must be 'full' or 'rock'")
    if mode == "full":
        return areas
    with torch.no_grad():
        f = torch.as_tensor(task["field"], dtype=torch.float64)
        barrier = (torch.log10(f[:, 2].clamp_min(1e-12)) < barrier_logk).double()
        P = points.detach().double().cpu()
        owner = nearest_site(f[:, :2], P)
        v = fine_volumes.detach().double().cpu().reshape(-1)
        v_barrier = torch.bincount(owner, weights=v * barrier, minlength=P.shape[0])
        v_total = torch.bincount(owner, weights=v, minlength=P.shape[0])
        frac = torch.where(v_total > 0, v_barrier / v_total.clamp_min(1e-30), torch.zeros_like(v_total))
        scale = (1.0 - frac).clamp_min(FLOOR).to(areas.dtype).to(areas.device)
    return areas * scale.reshape(areas.shape)
