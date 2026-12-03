"""Adapted global baseline (coarsener='global'), based on the coarsener of Ryabov et al.
The published implementation is archived at zenodo.org/records/18222626.

GAT_LAYERS GATConv layers on the whole fine graph (inputs: x, y, log10 K, source control value, sensor and boundary
indicators), one linear layer with CLUSTERS scores per cell and a softmax over all clusters; coarse point,
log10 K and embedding are the M_ij V_i-weighted means. Everything after it is shared with the local model.

This implementation uses log10 K and log10 T - min + 1 to handle the wide range of K and T.
It uses a volume-weighted geometric mean for K, matches the edge head with EMBED_DIM, and takes
the fixed cells from anchors.fixed_cells. The reference model uses raw K and T, a hidden size of 3,
and one-cell clusters for sources and sensors. Coincident coarse points are moved apart by
DUPLICATE_SHIFT x the fine spacing. The counter self.moved records these shifts.
"""
import math

import torch
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_undirected
from torch_scatter import scatter_sum

import config as C
from anchors import fixed_cells

LOGK_FLOOR = 1e-12
GAT_LAYERS = 3          # as in the published experiments (num_layers=3)
DUPLICATE_SHIFT = 1e-3


class GlobalCoarsener(torch.nn.Module):
    def __init__(self, clusters, seed=0):
        super().__init__()
        hidden = C.EMBED_DIM
        self.clusters = int(clusters)
        self.convs = torch.nn.ModuleList([GATConv(6 if i == 0 else hidden, hidden, edge_dim=1)
                                          for i in range(GAT_LAYERS)])
        self.scores = torch.nn.Linear(hidden, self.clusters)
        self.moved = 0
        self.reset_parameters(seed)

    def reset_parameters(self, seed):
        """Use the published notebook's Xavier gains (1 for GAT layers, 2 for scores) and N(0, 0.01) biases."""
        g = torch.Generator().manual_seed(int(seed))
        for module, gain in [(conv, 1.0) for conv in self.convs] + [(self.scores, 2.0)]:
            for name, param in module.named_parameters():
                if "bias" in name:
                    with torch.no_grad():
                        param.copy_(torch.randn(param.shape, generator=g) * 0.01)
                else:
                    torch.nn.init.xavier_uniform_(param, gain=gain, generator=g)

    def cell_input(self, field, sources, sinks, boundary_cells):
        n, dev = field.size(0), field.device
        well = torch.full((n, 1), 1e-8, device=dev)
        for cell, bhp in sources.items():
            well[int(cell)] = float(bhp)
        sensor = torch.full((n, 1), 1e-8, device=dev)
        sensor[torch.tensor(sinks, dtype=torch.long, device=dev)] = 1.0
        boundary = torch.full((n, 1), 1e-8, device=dev)
        boundary[torch.as_tensor(boundary_cells, dtype=torch.long, device=dev)] = 1.0
        logK = torch.log10(torch.clamp(field[:, 2:3], min=LOGK_FLOOR))
        return torch.cat([field[:, :2], logK, well, sensor, boundary], dim=-1)

    def forward(self, static, sources, sinks, boundary=None):
        """Same outputs as LearnedCoarsener.forward: coarse [n, 3] (x, y, K; free cells first, then the
        fixed cells), embeddings z [n, EMBED_DIM] (zero for fixed cells), number of free cells."""
        field = static["field"]
        n, k = field.size(0), self.clusters
        edge_index, edge_weight = to_undirected(static["edge_index"], static["T"], num_nodes=n, reduce="mean")
        log_w = torch.log10(torch.clamp(edge_weight, min=1e-12))
        w = torch.where(edge_weight > 0, log_w - log_w.min() + 1.0, torch.zeros_like(log_w)).view(-1, 1)
        x = self.cell_input(field, sources, sinks, static["boundary_cells"])
        h = x
        for conv in self.convs:
            h = torch.nn.functional.elu(conv(h, edge_index, edge_attr=w))
        fixed, free = fixed_cells(n, edge_index, sources, sinks)
        M = torch.softmax(self.scores(h[free]) / C.TEMPERATURE, dim=-1)          # [free, k]
        wv = M * static["volumes"].view(-1, 1).to(M.dtype)[free]
        mass = wv.sum(0).clamp_min(1e-12).unsqueeze(-1)                          # [k, 1]
        xy, logK = field[:, :2], x[:, 2]
        P = wv.T @ xy[free] / mass
        logK_c = (wv.T @ logK[free].unsqueeze(-1) / mass).squeeze(-1)
        z = wv.T @ h[free] / mass
        P = P + self._separate(P.detach(), xy[fixed], xy.mean(0).detach(), static["fine_spacing"])
        coarse = torch.cat([torch.cat([P, logK_c.unsqueeze(-1)], dim=-1),
                            torch.cat([xy[fixed], logK[fixed].unsqueeze(-1)], dim=-1)], dim=0)
        coarse = torch.cat([coarse[:, :2], torch.pow(10.0, coarse[:, 2:3])], dim=-1)
        z_all = z.new_zeros((coarse.size(0), z.size(1)))
        z_all[:k] = z
        return coarse, z_all, k

    def _separate(self, P, fixed_xy, centre, spacing):
        """Offset (no gradient) that moves a coarse point equal to an earlier coarse point or to a
        fixed-cell centre by DUPLICATE_SHIFT x spacing towards the centre of the field (turned by
        +-15 degrees per further attempt), so that it stays inside the domain."""
        offset = torch.zeros_like(P)
        seen = {tuple(q) for q in fixed_xy.cpu().tolist()}
        c = centre.cpu().tolist()
        moved = 0
        for j, p in enumerate(P.cpu().tolist()):
            q, step = tuple(p), 0
            while q in seen:
                step += 1
                dx, dy = c[0] - p[0], c[1] - p[1]
                norm = max((dx * dx + dy * dy) ** 0.5, 1e-12)
                turn = math.radians(15.0 * ((step + 1) // 2) * (1 if step % 2 else -1))
                ux = (dx * math.cos(turn) - dy * math.sin(turn)) / norm
                uy = (dx * math.sin(turn) + dy * math.cos(turn)) / norm
                d = DUPLICATE_SHIFT * spacing * ((step + 1) // 2)
                q = (p[0] + d * ux, p[1] + d * uy)
            if step:
                offset[j] = torch.tensor([q[0] - p[0], q[1] - p[1]], dtype=P.dtype)
                moved += 1
            seen.add(q)
        self.moved = moved
        return offset.to(P.device)
