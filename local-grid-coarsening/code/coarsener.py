"""Learned coarsener: fine Voronoi cells -> CLUSTERS coarse cells + the fixed cells.

  1. Cell features: log10 K, source control value (bottom-hole pressure in Darcy flow), sensor and
     boundary indicators, and exp(-distance / L) to the nearest source and sensor, with
     L = WELL_DIST_SCALE x median pairwise distance. The source-distance feature is 0 without sources.
     See cell_features for the standard and clean feature sets.
  2. Global context: features pooled up the heavy-edge hierarchy and broadcast back down (hierarchy.py);
     context='proxy' adds one or more levels of proxy nodes to the fine graph (proxy.py).
  3. Local GNN: NUM_LAYERS GCN layers on the halo of every anchor (halo.py), edge weight
     log10 T - min log10 T + 1 on faces, 0 on corner-only fine-grid neighbours.
  4. Soft assignment of every free cell i in the halo of anchor j:
     s_ij = MLP(h_i, h_j, x_i - x_j, logK_i - logK_j) - PRIOR_STRENGTH |x_i - x_j|^2 / (2 sigma^2),
     M_ij = softmax_j(s_ij / TEMPERATURE) over the anchors whose halo contains i.
  5. Coarse cell j: point, log10 K and embedding are M_ij V_i-weighted means; the point is softly
     clipped to a disc around its anchor.
The fixed cells (sources, sensors and their neighbours) follow the free cells unchanged.
"""
import torch
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected
from torch_scatter import scatter_softmax, scatter_sum

import config as C
from anchors import fixed_cells
from halo import Halos
from proxy import build_proxy
from spatial import k_hop_balls, nearest_neighbour_distance, nearest_with_ties, pairwise_median, pairwise_min

LOGK_FLOOR = 1e-12


def median_pairwise_distance(xy, sample_size=512):
    """Median distance between up to `sample_size` evenly spaced points of xy."""
    n = int(xy.size(0))
    m = min(n, sample_size)
    idx = torch.arange(n, device=xy.device) if m == n else torch.linspace(0, n - 1, m, device=xy.device).long()
    d = torch.cdist(xy[idx], xy[idx])
    return float(d[d > 0].median())


class LearnedCoarsener(torch.nn.Module):
    # Parameter names match those of the saved checkpoints.

    def __init__(self, seed=0, clip_radius="global", features="standard", use_hierarchy=True, halo_mode="khop",
                 prior_sigma="pairwise", context="hierarchy", anchor_method="grid", kmeans_seed=C.KMEANS_SEED,
                 proxy_sizes=None, proxy_anchors=None, proxy_gnn_layers=None):
        super().__init__()
        self.context = context
        self.proxy_sizes = tuple(proxy_sizes) if proxy_sizes is not None else None
        self.proxy_method = proxy_anchors or anchor_method
        self.reuse_proxy_anchors = self.proxy_method == anchor_method
        self.kmeans_seed = kmeans_seed
        num_layers = C.NUM_LAYERS
        if context == "proxy":
            if features != "standard" or halo_mode != "khop":
                raise ValueError("context='proxy' requires features='standard' and halos='khop'")
            use_hierarchy = False
            self._proxy, self._l0_pairs = {}, {}
            num_layers = proxy_gnn_layers or max(num_layers, len(self.proxy_sizes or ()))
        self.prior_sigma = prior_sigma  # "nearest" (experimental): sigma from the nearest-anchor spacing
        self.clip_radius = clip_radius
        self.features = features
        self.use_hierarchy = use_hierarchy  # False (ablation): the global context is zero
        hidden = C.EMBED_DIM
        # Six cell features and two offsets to the anchor for the halo GNN.
        self.input_dim = 8
        self.hierarchy_input = torch.nn.Linear(self.input_dim - 2, hidden)
        self.hierarchy_up = GCNConv(hidden, hidden)
        self.hierarchy_down = torch.nn.Linear(2 * hidden, hidden)
        self.hierarchy_up_norm = torch.nn.LayerNorm(hidden)
        self.hierarchy_down_norm = torch.nn.LayerNorm(hidden)
        self.convs = torch.nn.ModuleList(
            [GCNConv(self.input_dim + (context == "proxy") + hidden if i == 0 else hidden, hidden)
             for i in range(num_layers)])
        self.assign_w = torch.nn.Linear(2 * hidden + 3, C.ATTN_HIDDEN)
        self.assign_v = torch.nn.Linear(C.ATTN_HIDDEN, 1, bias=False)
        self.halos = Halos(C.NUM_LAYERS + C.HALO_EXTRA, halo_mode)
        self._anchor_geometry = {}
        self.reset_parameters(seed)

    def reset_parameters(self, seed):
        g = torch.Generator().manual_seed(int(seed))
        layers = [self.hierarchy_input, self.hierarchy_up, self.hierarchy_down, *self.convs, self.assign_w]
        for layer in layers:
            for name, param in layer.named_parameters():
                if "weight" in name:
                    torch.nn.init.xavier_uniform_(param, generator=g)
                else:
                    torch.nn.init.zeros_(param)
        for norm in (self.hierarchy_up_norm, self.hierarchy_down_norm):
            torch.nn.init.ones_(norm.weight)
            torch.nn.init.zeros_(norm.bias)
        torch.nn.init.zeros_(self.assign_v.weight)  # all scores start equal: assignment = distance prior

    def cell_features(self, field, sources, sinks, boundary_cells):
        """Six inputs per fine cell, starting with log10 K. Positions enter as offsets to anchors."""
        if self.features == "clean":
            return self.clean_features(field, sources, sinks, boundary_cells)
        n, dev = field.size(0), field.device
        xy = field[:, :2]
        src = torch.tensor(list(sources.keys()), dtype=torch.long, device=dev)
        snk = torch.tensor(sinks, dtype=torch.long, device=dev)
        source_mask = torch.full((n, 1), 1e-8, device=dev)
        for cell, bhp in sources.items():
            source_mask[int(cell)] = float(bhp)  # the raw bottom-hole pressure, not normalised
        sink_mask = torch.full((n, 1), 1e-8, device=dev)
        sink_mask[snk] = 1.0
        boundary_mask = torch.full((n, 1), 1e-8, device=dev)
        boundary_mask[torch.as_tensor(boundary_cells, dtype=torch.long, device=dev)] = 1.0
        L = max(median_pairwise_distance(xy) * C.WELL_DIST_SCALE, 1e-6)
        if src.numel():
            dist_src = torch.exp(-torch.cdist(xy[None], xy[None, src]).min(dim=-1).values / L)[0].unsqueeze(-1)
        else:  # no source: as an infinitely distant one, exp(-inf) = 0
            dist_src = torch.zeros((n, 1), device=dev)
        dist_snk = torch.exp(-torch.cdist(xy[None], xy[None, snk]).min(dim=-1).values / L)[0].unsqueeze(-1)
        logK = torch.log10(torch.clamp(field[:, 2:3], min=LOGK_FLOOR))
        return torch.cat([logK, source_mask, sink_mask, boundary_mask, dist_src, dist_snk], dim=-1)

    def clean_features(self, field, sources, sinks, boundary_cells):
        n, dev = field.size(0), field.device
        xy = field[:, :2]
        src = torch.tensor(list(sources.keys()), dtype=torch.long, device=dev)
        snk = torch.tensor(sinks, dtype=torch.long, device=dev)
        bhp_scale = max((abs(float(b)) for b in sources.values()), default=0.0) or 1.0
        well = torch.zeros((n, 1), device=dev)
        for cell, bhp in sources.items():
            well[int(cell)] = float(bhp) / bhp_scale
        sensor = torch.zeros((n, 1), device=dev)
        sensor[snk] = 1.0
        boundary = torch.zeros((n, 1), device=dev)
        boundary[torch.as_tensor(boundary_cells, dtype=torch.long, device=dev)] = 1.0
        diagonal = float(torch.norm(xy.max(0).values - xy.min(0).values))
        if src.numel():
            d_well = torch.cdist(xy, xy[src]).min(dim=-1).values.unsqueeze(-1) / diagonal
        else:  # no source: the largest distance in the domain
            d_well = torch.ones((n, 1), device=dev)
        d_sensor = torch.cdist(xy, xy[snk]).min(dim=-1).values.unsqueeze(-1) / diagonal
        logK = torch.log10(torch.clamp(field[:, 2:3], min=LOGK_FLOOR))
        return torch.cat([logK, well, sensor, boundary, d_well, d_sensor], dim=-1)

    def hierarchy_context(self, x, hierarchy):
        """Bottom-up pooling (volume means + one GCN step per level), then top-down broadcast."""
        h = torch.nn.functional.elu(self.hierarchy_input(x))
        bottom_up = [h]
        for level, parent in enumerate(hierarchy["parents"]):
            v = hierarchy["volumes"][level].to(h.dtype)
            n_parent = int(hierarchy["sizes"][level + 1])
            pooled = (scatter_sum(h * v.unsqueeze(-1), parent, dim=0, dim_size=n_parent)
                      / scatter_sum(v, parent, dim=0, dim_size=n_parent).clamp_min(1e-12).unsqueeze(-1))
            ew = hierarchy["edge_weights"][level + 1].to(h.dtype)
            positive = ew > 0
            ew_gnn = torch.zeros_like(ew)
            if bool(positive.any()):
                log_w = torch.log10(ew[positive])
                ew_gnn[positive] = log_w - log_w.min() + 1.0
            message = self.hierarchy_up(pooled, hierarchy["edge_indices"][level + 1], edge_weight=ew_gnn)
            h = self.hierarchy_up_norm(pooled + torch.nn.functional.elu(message))
            bottom_up.append(h)
        context = bottom_up[-1]
        for level in range(len(hierarchy["parents"]) - 1, -1, -1):
            base = bottom_up[level]
            update = torch.nn.functional.elu(
                self.hierarchy_down(torch.cat([base, context[hierarchy["parents"][level]]], dim=-1)))
            context = self.hierarchy_down_norm(base + update)
        return context

    def anchor_geometry(self, static, xy, anchors):
        """Halo radius in hops, prior width sigma and clip radius r_max: they depend on the anchors only,
        so they are computed once per field and reused (pairwise_median: O(k^2) time, O(k) memory)."""
        key = static["key"]
        if key not in self._anchor_geometry:
            hops = self.halos.hops(xy[anchors].double(), static["fine_spacing"])
            anchor_xy = xy[anchors]
            with torch.no_grad():
                if self.prior_sigma == "nearest":
                    spacing = float(nearest_neighbour_distance(anchor_xy).median())
                else:
                    spacing = float(pairwise_median(anchor_xy))
                sigma = max(C.PRIOR_SIGMA_FRAC * spacing, 1e-6)
                if self.clip_radius == "local":
                    r_max = (C.CLIP_FRAC * nearest_neighbour_distance(anchor_xy)).clamp_min(1e-6).unsqueeze(-1)
                else:
                    r_max = (C.CLIP_FRAC * pairwise_min(anchor_xy)).clamp_min(1e-6)
            self._anchor_geometry[key] = (hops, sigma, r_max)
        return self._anchor_geometry[key]

    def proxy_features(self, P, logK_p, xy, sources, sinks):
        """Proxy node inputs with indicators of 1e-8 and distances from the region centroid."""
        src = torch.tensor(list(sources.keys()), dtype=torch.long, device=xy.device)
        snk = torch.tensor(sinks, dtype=torch.long, device=xy.device)
        L = max(median_pairwise_distance(xy) * C.WELL_DIST_SCALE, 1e-6)
        if src.numel():
            dist_src = torch.exp(-torch.cdist(P, xy[src]).min(dim=-1).values / L).unsqueeze(-1)
        else:  # no source, as in cell_features
            dist_src = torch.zeros((P.size(0), 1), device=xy.device)
        dist_snk = torch.exp(-torch.cdist(P, xy[snk]).min(dim=-1).values / L).unsqueeze(-1)
        tiny = torch.full((P.size(0), 3), 1e-8, device=xy.device)
        return torch.cat([logK_p.unsqueeze(-1), tiny, dist_src, dist_snk], dim=-1)

    def forward(self, static, sources, sinks, boundary=None):
        """Coarse mesh of one task.

        Returns coarse [n, 3] (x, y, K; free cells first, then the fixed cells), the cell
        embeddings z [n, EMBED_DIM] (zero for fixed cells) and the number of free cells.
        """
        field, anchors = static["field"], static["anchors"]
        n = field.size(0)
        k = anchors.numel()
        edge_index, edge_weight = to_undirected(static["edge_index"], static["T"], num_nodes=n, reduce="mean")
        x = self.cell_features(field, sources, sinks, static["boundary_cells"])
        xy, logK = field[:, :2], x[:, 0]
        if self.use_hierarchy:
            context = self.hierarchy_context(x, static["hierarchy"])
        else:
            context = x.new_zeros((n, self.hierarchy_down.out_features))
        fixed, _ = fixed_cells(n, edge_index, sources, sinks)

        # Local GNN on all anchor halos at once.
        if self.features == "clean":
            face = edge_weight > 0
            log_w = torch.log10(edge_weight.clamp_min(1e-30))
            gnn_w = torch.where(face, log_w - log_w[face].min() + 1.0, torch.zeros_like(log_w))
        else:
            log_w = torch.log10(torch.clamp(edge_weight, min=1e-12))
            gnn_w = log_w - log_w.min() + 1.0
            gnn_w = torch.where(edge_weight > 0, gnn_w, torch.zeros_like(gnn_w))
        hops, sigma, r_max = self.anchor_geometry(static, xy, anchors)
        num_nodes = n
        if self.context == "proxy":
            key = (static["key"], self.proxy_sizes)
            if key not in self._proxy:
                self._proxy[key] = build_proxy(edge_index, edge_weight, static["volumes"], xy, logK, anchors,
                                               fixed, boundary, sizes=self.proxy_sizes, method=self.proxy_method,
                                               seed=self.kmeans_seed, reuse_anchors=self.reuse_proxy_anchors)
            px = self._proxy[key]
            num_proxy = px["xy"].size(0)
            num_nodes += num_proxy
            flat_log = torch.log10(torch.clamp(px["weight"], min=1e-12))
            flat_w = flat_log - flat_log.min() + 1.0
            fine_edge = torch.arange(flat_w.numel(), device=flat_w.device) < px["n_fine_edges"]
            flat_w = torch.where(fine_edge & (px["weight"] <= 0), torch.zeros_like(flat_w), flat_w)
            # Use a halo on the proxy graph for message passing. Assignment uses fine-grid hops.
            members, halo_ei, halo_ew, anchor_rows, rows, row_anchor = self.halos.build(
                key, px["edge_index"], flat_w, anchors, num_nodes, hops=max(hops, len(self.convs)))
            x_all = torch.cat([torch.cat([x, x.new_zeros((n, 1))], -1),
                               torch.cat([self.proxy_features(px["xy"], px["logK"], xy, sources, sinks),
                                          x.new_ones((num_proxy, 1))], -1)])
            xy_all = torch.cat([xy, px["xy"].to(xy.dtype)])
            context = x_all.new_zeros((num_nodes, self.hierarchy_down.out_features))
            H = torch.cat([x_all[rows], xy_all[rows] - xy[row_anchor], context[rows]], dim=-1)
        else:
            members, halo_ei, halo_ew, anchor_rows, rows, row_anchor = self.halos.build(
                (static["key"], self.features), edge_index, gnn_w, anchors, n, T=edge_weight, hops=hops)
            H = torch.cat([x[rows], xy[rows] - xy[row_anchor], context[rows]], dim=-1)
        for conv in self.convs:
            H = torch.nn.functional.elu(conv(H, halo_ei, edge_weight=halo_ew.view(-1)))

        # Candidate pairs (fine cell i, anchor j): every free cell of every halo; a free cell
        # outside all halos goes to its nearest anchor.
        pair_i = rows
        pair_j = torch.cat([torch.full_like(m, j) for j, m in enumerate(members)])
        pair_row = torch.arange(rows.numel(), device=field.device)
        is_free = torch.ones(num_nodes, dtype=torch.bool, device=field.device)
        is_free[fixed] = False
        if self.context == "proxy":
            # proxy rows are never assigned; a fine cell only to anchors within `hops` fine-graph hops
            is_free[n:] = False
            key = (static["key"], hops)
            if key not in self._l0_pairs:
                nodes, sizes = k_hop_balls(edge_index, anchors.cpu().numpy(), hops, n)
                ball = torch.repeat_interleave(torch.arange(len(sizes)), torch.from_numpy(sizes))
                self._l0_pairs[key] = (nodes + ball * n).to(field.device)
            local = torch.zeros(pair_i.numel(), dtype=torch.bool, device=field.device)
            fine_row = pair_i < n
            local[fine_row] = torch.isin(pair_j[fine_row] * n + pair_i[fine_row], self._l0_pairs[key])
            keep = is_free[pair_i] & local
        else:
            keep = is_free[pair_i]
        pair_i, pair_j, pair_row = pair_i[keep], pair_j[keep], pair_row[keep]
        covered = torch.zeros(n, dtype=torch.bool, device=field.device)
        covered[pair_i] = True
        orphans = torch.where(~covered & is_free[:n])[0]
        if orphans.numel() > 0:
            nearest = nearest_with_ties(xy[orphans], xy[anchors]).to(orphans.device)
            pair_i = torch.cat([pair_i, orphans])
            pair_j = torch.cat([pair_j, nearest])
            pair_row = torch.cat([pair_row, anchor_rows[nearest]])

        # Soft assignment.
        tokens = H[pair_row]
        offset = xy[pair_i] - xy[anchors[pair_j]]
        dlogK = (logK[pair_i] - logK[anchors[pair_j]]).unsqueeze(-1)
        q = torch.cat([tokens, H[anchor_rows][pair_j], offset, dlogK], dim=-1)
        score = self.assign_v(torch.nn.functional.leaky_relu(self.assign_w(q), 0.2)).squeeze(-1)
        score = score - C.PRIOR_STRENGTH * (0.5 * (offset * offset).sum(dim=-1) / (sigma ** 2 + 1e-12))
        M = scatter_softmax(score / C.TEMPERATURE, pair_i)

        # Coarse cells: volume- and membership-weighted means.
        w = M * static["volumes"].view(-1).to(x.dtype)[pair_i]
        mass = scatter_sum(w, pair_j, dim=0, dim_size=k).clamp_min(1e-12)
        z = scatter_sum(w.unsqueeze(-1) * tokens, pair_j, dim=0, dim_size=k) / mass.unsqueeze(-1)
        P = scatter_sum(w.unsqueeze(-1) * xy[pair_i], pair_j, dim=0, dim_size=k) / mass.unsqueeze(-1)
        anchor_xy = xy[anchors]
        delta = P - anchor_xy
        dist = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        P = anchor_xy + delta * (r_max * torch.tanh(dist / r_max) / dist)  # |P - anchor| < r_max
        logK_c = scatter_sum(w * logK[pair_i], pair_j, dim=0, dim_size=k) / mass

        coarse = torch.cat([torch.cat([P, logK_c.unsqueeze(-1)], dim=-1),
                            torch.cat([xy[fixed], logK[fixed].unsqueeze(-1)], dim=-1)], dim=0)
        coarse = torch.cat([coarse[:, :2], torch.pow(10.0, coarse[:, 2:3])], dim=-1)
        z_all = z.new_zeros((coarse.size(0), z.size(1)))
        z_all[:k] = z
        return coarse, z_all, k
