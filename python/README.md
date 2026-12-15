# spatialNNMF

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/ragnhildlaursen/NNMF/test.yaml?branch=master
[badge-docs]: https://app.readthedocs.org/projects/spatialnnmf/badge/

Neighbourhood non-negative matrix factorization (NNMF) for spatial transcriptomics, for the
[scverse][] ecosystem. A Python/[AnnData][] port of the R package [NNMF][r-nnmf].

NNMF finds soft spatial domains together with their gene programs. It runs the multiplicative
updates of Poisson/KL NMF and adds Gaussian smoothing over spatial neighbours to each update,
so nearby cells or spots get similar factor weights. Every cell keeps its own expression profile,
and the method scales to millions of observations.

- `spatialnnmf.tl.nnmf`: fit (neighbourhood) NMF. Results go to `obsm["X_nnmf"]`, `varm["nnmf_signatures"]` and `uns["nnmf"]`.
- `spatialnnmf.tl.estimate_lengthscale`: choose the kernel lengthscale.
- `spatialnnmf.tl.top_features`: list the most characteristic genes per factor.
- `spatialnnmf.pp.group_on_dist`: split observations into spatially compact batches.
- `spatialnnmf.pl.spatial_factors`: plot factor weights in space.

The numerical core is C++ (Eigen + OpenMP). It runs directly on the sparse count matrix in one
fused pass over the non-zeros per update, and never forms the dense `n_obs × n_vars` reconstruction.

## Getting started

```python
import spatialnnmf

# adata: raw counts in .X, coordinates in .obsm["spatial"]
spatialnnmf.tl.nnmf(adata, n_factors=10)  # batch_key="sample" for several slices
spatialnnmf.tl.top_features(adata)
spatialnnmf.pl.spatial_factors(adata, proportions=True)
```

Please refer to the [documentation][], in particular the [API documentation][]. The
[quickstart][] has a table that maps each R function to its Python equivalent.

## Installation

A C++17 compiler is needed until wheels are on PyPI:

```bash
pip install "git+https://github.com/ragnhildlaursen/NNMF.git#subdirectory=python"
```

For more details, see the [installation][] section in the docs.

## Differences from the R package

The update equations, defaults and error are the same as in the R package. The tests check the
C++ core against a line-by-line NumPy transcription of the original Armadillo code. Some
things differ:

- The smoothing kernel is sparse and built with a KD-tree. Single batches no longer need to stay under 50,000 observations.
- Restarts are seeded (`random_state`), and every batched or unbatched fit runs `n_init` restarts the same way.
  In R, `nmfspatialbatch` ran one extra restart and `nmfspatialbatch2` skipped the warm start.
- With batches, the default lengthscale and `avg_nn` are averaged over all batches, not taken from the first batch only.
- `estimate_lengthscale` uses all batches. Its `dist` and `max_pct` options are not ported.
- `nn_adj` is not ported. Use `squidpy.gr.nhood_enrichment` instead.

## Agent skill

[`skills/spatialnnmf/SKILL.md`](https://github.com/SamueleSoraggi/NNMF/blob/master/python/skills/spatialnnmf/SKILL.md) is an agent skill (Claude Code /
Agent Skills format) that teaches an assistant how to run spatialNNMF on spatial AnnData / SpatialData
objects and how to interpret the results.

## Release notes

See the [changelog][].

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> Laursen R, Chen H, Demaray J, Pelka K, Engelhardt BE. Neighborhood nonnegative matrix
> factorization identifies patterns and spatially-variable genes in large-scale spatial
> transcriptomics data. *Genome Biology* (2026). doi:[10.1186/s13059-025-03846-6](https://doi.org/10.1186/s13059-025-03846-6)

[scverse]: https://scverse.org
[anndata]: https://anndata.readthedocs.io
[r-nnmf]: https://github.com/ragnhildlaursen/NNMF
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/ragnhildlaursen/NNMF/issues
[tests]: https://github.com/ragnhildlaursen/NNMF/actions/workflows/test.yaml
[documentation]: https://spatialnnmf.readthedocs.io
[installation]: https://spatialnnmf.readthedocs.io/page/installation.html
[quickstart]: https://spatialnnmf.readthedocs.io/page/quickstart.html
[changelog]: https://spatialnnmf.readthedocs.io/page/changelog.html
[api documentation]: https://spatialnnmf.readthedocs.io/page/api.html
