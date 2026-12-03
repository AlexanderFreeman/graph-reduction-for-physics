"""The full coarse model of one field: coarsener -> K rule -> coarse Voronoi geometry ->
storage -> edge head -> implicit time stepping. Also the training loss and checkpoints."""
import torch

import config as C
from coarsener import LearnedCoarsener
from baselines.flow_upscaling import K_RULE as FLOW_K_RULE, apply_flow_rule
from baselines.global_coarsener import GlobalCoarsener
from baselines.partition import AVERAGES, PARTITIONS, PartitionCoarsener
from data import initial_pressure, sensor_curves, sensors, wells
from edge_head import EdgeHead
from k_rule import K_RULES, apply_k_rule
from physics import centre_distance
from preprocess import to_device
from reproducibility import environment
from solver import ImplicitSolver, roll_out
from spatial import nearest_site
from storage import STORAGE_MODES, storage_volume
from voronoi import voronoi_mesh


def settings_from(preset="best", **overrides):
    """Method settings: a preset with optional overrides (None = keep the preset value)."""
    s = dict(C.PRESETS[preset], well_weight=C.WELL_WEIGHT, clip_radius="global", clusters=C.CLUSTERS,
             barrier_logk=C.BARRIER_LOGK, features="standard", edge_head=True, hierarchy=True,
             anchors="grid", kmeans_seed=C.KMEANS_SEED, halos="khop",
             prior_sigma="pairwise", context="hierarchy", coarsener="local", partition="kmeans", average="geometric")
    s.update({k: v for k, v in overrides.items() if v is not None})
    if (s["k_rule"] not in K_RULES + (FLOW_K_RULE,) or s["storage"] not in STORAGE_MODES or s["clip_radius"] not in C.CLIP_RADII
            or s["features"] not in C.FEATURES or s["prior_sigma"] not in C.PRIOR_SIGMAS
            or s["context"] not in C.CONTEXTS or s["coarsener"] not in C.COARSENERS
            or s["partition"] not in PARTITIONS or s["average"] not in AVERAGES):
        raise ValueError("unknown k_rule, storage, clip_radius, features, prior_sigma, context, "
                         "coarsener, partition or average: %s" % s)
    if s["coarsener"] == "partition" and s["edge_head"]:
        raise ValueError("coarsener='partition' has no cell embeddings: use edge_head=False")
    if {"proxy_sizes", "proxy_anchors", "proxy_gnn_layers"} & s.keys():
        if s["context"] != "proxy" or s["coarsener"] != "local":
            raise ValueError("proxy settings require --context proxy and the local coarsener")
    if "proxy_sizes" in s:
        sizes = s["proxy_sizes"]
        if (not isinstance(sizes, (tuple, list)) or not sizes
                or any(type(size) is not int or size < 1 for size in sizes)):
            raise ValueError("--proxy-sizes must be a comma-separated list of positive integers")
        s["proxy_sizes"] = list(sizes)
    if "proxy_anchors" in s and s["proxy_anchors"] not in ("grid", "kmeans"):
        raise ValueError("--proxy-anchors must be grid or kmeans")
    if "proxy_gnn_layers" in s and (type(s["proxy_gnn_layers"]) is not int or s["proxy_gnn_layers"] < 1):
        raise ValueError("--proxy-gnn-layers must be a positive integer")
    return s


def coarse_initial_pressure(task, points, fine_volumes):
    """Volume mean of the fine initial pressure over each coarse Voronoi cell (no gradient);
    None when the task has no initial_pressure (the solver then starts from 0)."""
    if "initial_pressure" not in task:
        return None
    with torch.no_grad():
        f = torch.as_tensor(task["field"], dtype=torch.float64)
        p0 = torch.as_tensor(initial_pressure(task))
        v = fine_volumes.detach().double().cpu().reshape(-1)
        P = points.detach().double().cpu()
        owner = nearest_site(f[:, :2], P)
        num = torch.bincount(owner, weights=v * p0, minlength=P.shape[0])
        den = torch.bincount(owner, weights=v, minlength=P.shape[0])
        nearest = p0[nearest_site(P, f[:, :2])]
        p0_c = torch.where(den > 0, num / den.clamp_min(1e-30), nearest)
    return p0_c.to(points).view(-1, 1)


class CoarseModel(torch.nn.Module):
    def __init__(self, settings, seed=0):
        super().__init__()
        self.settings = dict(settings)
        if self.settings.get("coarsener", "local") == "global":
            self.coarsener = GlobalCoarsener(self.settings["clusters"], seed=seed)
        elif self.settings.get("coarsener") == "partition":
            self.coarsener = PartitionCoarsener(self.settings["clusters"], self.settings["partition"],
                                                self.settings["average"], self.settings.get("kmeans_seed", C.KMEANS_SEED))
        else:
            self.coarsener = LearnedCoarsener(seed=seed, clip_radius=self.settings.get("clip_radius", "global"),
                                              features=self.settings["features"],
                                              use_hierarchy=self.settings.get("hierarchy", True),
                                              halo_mode=self.settings.get("halos", "khop"),
                                              prior_sigma=self.settings["prior_sigma"],
                                              context=self.settings.get("context", "hierarchy"),
                                              anchor_method=self.settings["anchors"],
                                              kmeans_seed=self.settings["kmeans_seed"],
                                              proxy_sizes=self.settings.get("proxy_sizes"),
                                              proxy_anchors=self.settings.get("proxy_anchors"),
                                              proxy_gnn_layers=self.settings.get("proxy_gnn_layers"))
        self.edge_head = EdgeHead()
        self.solver = ImplicitSolver(torch.float32)
        self.fast_gradient = True
        self._on_device = {}

    def set_gradient(self, mode):
        """Use an adjoint solve or differentiate through the dense LU factors.

        The adjoint mode may truncate soft Voronoi weights on large meshes. Both modes
        use the same forward permeability rule.
        """
        if mode not in ("adjoint", "autograd"):
            raise ValueError("gradient must be 'adjoint' or 'autograd'")
        self.fast_gradient = self.solver.adjoint = mode == "adjoint"

    def simulate(self, task, static, with_wells=False):
        """Coarse pressure history [rows, n_steps] with sensor rows followed by optional source rows."""
        device = next(self.parameters()).device
        if static["key"] not in self._on_device:
            self._on_device[static["key"]] = to_device(static, device)
        static = self._on_device[static["key"]]
        well_list, sensor_list = wells(task), sensors(task)
        coarse, z, n_free = self.coarsener(static, task["sources"], sensor_list, boundary=task["boundary"])
        if self.settings["k_rule"] == FLOW_K_RULE:
            coarse = apply_flow_rule(coarse, n_free, task, static)
        else:
            coarse = apply_k_rule(coarse, n_free, task, static["volumes"], static["fine_spacing"], self.settings["k_rule"],
                                 fast=self.fast_gradient)
        points, K = coarse[:, :2], coarse[:, 2]
        edge_index, areas, face_length, _ = voronoi_mesh(points, task["boundary"])
        volumes = storage_volume(areas, points, task, static["volumes"], self.settings["storage"],
                                 self.settings.get("barrier_logk", C.BARRIER_LOGK))
        distance = centre_distance(points, edge_index)
        if self.settings.get("edge_head", True):
            log_mult = self.edge_head(z, torch.log10(K.clamp_min(1e-12)), edge_index, face_length, distance)
            face_length = face_length * torch.pow(10.0, log_mult)
        # Row order of the coarse mesh (anchors.fixed_cells): ..., sensors, sources.
        n, n_wells, n_sensors = coarse.size(0), len(well_list), len(sensor_list)
        well_rows = list(range(n - n_wells, n))
        sensor_rows = list(range(n - n_wells - n_sensors, n - n_wells))
        w = points.new_zeros((n, 1))
        p_bhp = torch.zeros_like(w)
        for row, (_, bhp) in zip(well_rows, well_list):
            w[row], p_bhp[row] = 1.0, bhp
        keep = sensor_rows + well_rows if with_wells else sensor_rows
        p0 = coarse_initial_pressure(task, points, static["volumes"])
        return roll_out(self.solver, int(task["n_steps"]), volumes, K, face_length, distance,
                        edge_index, w, p_bhp, task["dt"], keep, p0=p0)

    def errors(self, task, static, fine_rates=None):
        """(sensor error, source-response error). Sensor error: mean over sensors of the RMS error, divided by
        the largest RMS of the reference curves.
        Source-response error: the same metric over the controlled sources, using the well rate
        q = p_bhp - p_well in Darcy flow. Returns None for this term without fine_rates or sources."""
        if not wells(task):
            fine_rates = None  # no controlled sources, no responses
        history = self.simulate(task, static, with_wells=fine_rates is not None)
        n, n_sensors = int(task["n_steps"]), len(sensors(task))
        gt = sensor_curves(task).to(history.device)
        scale = torch.sqrt(torch.mean(gt ** 2, dim=1)).max() + 1e-8
        sensor = torch.mean(torch.sqrt(torch.mean((gt - history[:n_sensors]) ** 2, dim=1) + 1e-8) / scale)
        if fine_rates is None:
            return sensor, None
        q = [bhp - history[n_sensors + j][:n] for j, (_, bhp) in enumerate(wells(task))]
        q_fine = [torch.as_tensor(fine_rates[j], dtype=q[j].dtype, device=q[j].device)[:n] for j in range(len(q))]
        scale_q = torch.stack([torch.sqrt(torch.mean(f ** 2)) for f in q_fine]).max() + 1e-8
        # clamp: the square root of an exactly zero residual would have an undefined gradient
        terms = [torch.sqrt(torch.clamp(torch.mean((a - f) ** 2), min=1e-30)) / scale_q for a, f in zip(q, q_fine)]
        return sensor, torch.stack(terms).mean()

    def loss(self, task, static, fine_rates=None):
        """Sensor error plus well_weight times the source-response error when well_target is enabled
        and reference responses are available."""
        use_well = self.settings["well_target"] and fine_rates is not None and len(wells(task)) > 0
        sensor, well = self.errors(task, static, fine_rates if use_well else None)
        return sensor + float(self.settings["well_weight"]) * well if use_well else sensor

    def save(self, path, **extra):
        torch.save(dict(coarsener=self.coarsener.state_dict(), edge_head=self.edge_head.state_dict(),
                        settings=self.settings, environment=environment(), **extra), path)


def load_model(path, device=torch.device("cpu"), **overrides):
    """Load a checkpoint; overrides (k_rule, storage, clusters) change the evaluation, not the weights.
    Returns the model and the checkpoint's extra entries (e.g. the data split it was trained on)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not {"settings", "coarsener", "edge_head"} <= blob.keys():
        raise ValueError("unsupported checkpoint format")
    settings = dict(blob["settings"])
    if settings.pop("proxy_levels", 1) != 1:
        raise ValueError("this checkpoint uses automatic proxy levels; use the package that trained it")
    # Older checkpoints may store the transmissibility and corner-edge defaults explicitly.
    if (settings.pop("transmissibility", "exact") != "exact" or settings.pop("corner_edges", False)
            or settings.get("features", "standard") not in C.FEATURES):
        raise ValueError("checkpoint uses an unsupported transmissibility, corner-edge or feature mode")
    settings.update({k: v for k, v in overrides.items() if v is not None})
    model = CoarseModel(settings_from(**settings)).to(device)
    model.coarsener.load_state_dict(blob["coarsener"])
    model.edge_head.load_state_dict(blob["edge_head"])
    model.eval()
    return model, {k: v for k, v in blob.items() if k in ("epoch", "seed", "data")}
