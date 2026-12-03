"""Baselines that share the package's coarse model, solver and metrics.

  global_coarsener.py  B4: adapted global coarsener based on Ryabov et al., coarsener='global'
  partition.py         B1, B2: k-means or METIS partition of the free cells + classical averaging of K,
                       coarsener='partition' (no learning)
  flow_upscaling.py    B3: flow-based upscaling of K on the coarse cells (local Dirichlet solves),
                       k_rule='flow' (no learning)
  per_field_opt.py     B5: the coarse points optimised separately for every field against its fine
                       curves (Shumilin et al.): an upper reference that uses the field's fine solution
Run them with run_baselines.py (or run.py baseline ...).
"""
