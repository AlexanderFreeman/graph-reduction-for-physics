# Computational Graph Reduction for Physics Simulations

Research software and reproducibility materials for accelerating physics simulations with physics-informed machine learning and computational graph reduction.

## Repository layout

```text
studies/
  local-grid-coarsening/
    README.md
    code/
    experiments/
    regression/
	
.....
```

Each study has its own README with the problem setup and code for reproducing its results. 

## Auxiliary software

### Differentiable Voronoi tessellation

`differentiable-voronoi` is a PyTorch package for constructing
2D Voronoi tessellations and differentiating their geometric quantities with
respect to the input point coordinates.

```bash
python -m pip install differentiable-voronoi
```

[Source code](https://github.com/SergeiShumilin/differentiable-voronoi) ·
[PyPI](https://pypi.org/project/differentiable-voronoi/) ·

## Funding

The study was supported by the Russian Science Foundation Grant No. 24-41-02035.
