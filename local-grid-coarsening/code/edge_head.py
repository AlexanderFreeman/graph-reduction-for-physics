"""Edge head: a learned multiplier of every coarse face transmissibility.

    T_ij <- T_ij * 10^{d_ij},  d_ij = clamp(MLP(z_i + z_j, |z_i - z_j|, logK_i + logK_j,
                                           |logK_i - logK_j|, e_ij, h_ij, e_ij / h_ij), +-EDGE_CLAMP)

The last layer starts at zero, so training starts from the plain two-point transmissibility.
"""
import torch
import torch.nn as nn

import config as C


class EdgeHead(nn.Module):
    def __init__(self, z_dim=C.EMBED_DIM, hidden=C.EDGE_HIDDEN, clamp=C.EDGE_CLAMP):
        super().__init__()
        self.clamp = float(clamp)
        self.mlp = nn.Sequential(
            nn.Linear(2 * z_dim + 5, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z, logK, edge_index, face_length, distance):
        """log10 multiplier d_ij for every edge."""
        a, b = edge_index
        z_a, z_b = z[a], z[b]
        lk_a, lk_b = logK[a].unsqueeze(-1), logK[b].unsqueeze(-1)
        e, h = face_length.unsqueeze(-1), distance.unsqueeze(-1)
        feat = torch.cat([z_a + z_b, torch.abs(z_a - z_b), lk_a + lk_b, torch.abs(lk_a - lk_b),
                          e, h, e / (h + 1e-8)], dim=-1)
        return torch.clamp(self.mlp(feat).squeeze(-1), -self.clamp, self.clamp)
