# Data. DEFAULT_SPLIT refers to the field order of data.DEFAULT_DATASET after shuffling with SHUFFLE_SEED;
# any other split is given as a JSON file (train.py / evaluate.py --split).
SHUFFLE_SEED = 17
DEFAULT_SPLIT = {"train": list(range(60)), "val": list(range(60, 80)), "test": list(range(80, 100))}

# Coarse mesh: CLUSTERS free cells + the sources, sensors and their neighbours (kept fine).
CLUSTERS = 300

# Anchors: a regular grid of CLUSTERS points snapped to fine cells. If the log10 K of the
# DENSE_NEAREST cells around a source or sensor has std > DENSE_STD_MIN, round(DENSE_FRACTION * CLUSTERS)
# anchors are moved from the grid to its surroundings (every DENSE_STRIDE-th eligible cell,
# in order of increasing distance). At least half of the anchors must stay on the grid.
DENSE_FRACTION = 0.1
DENSE_STD_MIN = 1.0
DENSE_NEAREST = 40
DENSE_STRIDE = 6
# Ablation: anchors from k-means on (x, y, KMEANS_LOGK_WEIGHT * standardised log10 K) instead of the grid.
KMEANS_LOGK_WEIGHT = 0.2
KMEANS_SEED = 40



def dense_extra(clusters):
    """Number of anchors moved near a source or sensor when densification is triggered there."""
    return int(round(DENSE_FRACTION * clusters))


# Coarsener network.
EMBED_DIM = 16          # size of the cell embedding z
ATTN_HIDDEN = 16
NUM_LAYERS = 2          # GCN layers inside an anchor halo
HALO_EXTRA = 1          # halo radius = max(NUM_LAYERS + HALO_EXTRA, ceil(HALO_COVER * anchor spacing)) hops
HALO_COVER = 0.75       # anchor spacing = median distance to the nearest anchor, in fine cells
TEMPERATURE = 0.4       # softmax temperature of the soft assignment
PRIOR_STRENGTH = 5.0    # Gaussian distance prior on the assignment score
PRIOR_SIGMA_FRAC = 0.5  # prior sigma = PRIOR_SIGMA_FRAC * median pairwise anchor distance
CLIP_FRAC = 0.45        # coarse point stays within CLIP_FRAC * anchor distance of its anchor, where the
                        # distance is the minimum over all anchor pairs (clip_radius='global') or the
                        # distance to the anchor's nearest neighbour (clip_radius='local')
WELL_DIST_SCALE = 8.0   # source and sensor distance features exp(-d / (WELL_DIST_SCALE * median pairwise distance))

# Barrier: fine cells with log10 K below this value (in the units of the dataset's K) do not
# store fluid under storage='rock'.
BARRIER_LOGK = -3.0

# Edge head (multiplier of coarse face transmissibility).
EDGE_HIDDEN = 32
EDGE_CLAMP = 3.0        # bound on |log10 multiplier|

# Training.
TRAIN = dict(epochs=400, patience=120, lr_coarsener=3e-3, lr_head=1e-3, minibatch=10, clip=1.0)

# Training presets set permeability, storage and the source-response loss.
PRESETS = {
    "best": dict(k_rule="voronoi", storage="rock", well_target=True),
    "baseline": dict(k_rule="soft", storage="full", well_target=False),
}
WELL_WEIGHT = 1.0

# The first value in each tuple is the default.
CLIP_RADII = ("global", "local")
FEATURES = ("standard", "clean")
COARSENERS = ("local", "global", "partition")  # local, adapted global and fixed partitions
CONTEXTS = ("hierarchy", "proxy")  # global context from the heavy-edge hierarchy or proxy graph
PRIOR_SIGMAS = ("pairwise", "nearest")  # sigma from the median of all / of nearest-neighbour anchor distances
