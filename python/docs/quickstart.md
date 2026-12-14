# Quickstart

spatialNNMF works on {class}`~anndata.AnnData` objects with raw counts in `X` (or a layer) and spatial
coordinates in `obsm["spatial"]`, the layout used by [squidpy][] and [spatialdata][] tables.

```python
import scanpy as sc
import spatialnnmf

adata = sc.read_h5ad("my_spatial.h5ad")  # raw counts in .X, coordinates in .obsm["spatial"]
sc.pp.filter_genes(adata, min_counts=1)
sc.pp.filter_cells(adata, min_counts=1)

# optional: pick a lengthscale instead of the default (mean distance to the 14th neighbour)
ls = spatialnnmf.tl.estimate_lengthscale(adata)["test_error"].idxmin()

spatialnnmf.tl.nnmf(adata, n_factors=10, lengthscale=ls)  # add batch_key="sample" for several slices

adata.obsm["X_nnmf"]  # factor weights, observations × factors
adata.varm["nnmf_signatures"]  # gene programs, genes × factors (columns sum to 1)
spatialnnmf.tl.top_features(adata, n_top=10)  # characteristic genes per factor
spatialnnmf.pl.spatial_factors(adata, proportions=True)
```

## Coming from the R package

  | R ([NNMF][r-nnmf])                                              | Python                                                                      |
  | --------------------------------------------------------------- | --------------------------------------------------------------------------- |
  | `nnmf(data, noSignatures, location, ...)`                       | `spatialnnmf.tl.nnmf(adata, n_factors, spatial_key="spatial", ...)`         |
  | `location = NULL` (plain NMF)                                   | `spatial_key=None`                                                          |
  | `batch = slice_id`                                              | `batch_key="slice"` (a column of `adata.obs`)                               |
  | `maxiter`, `tolerance`, `initial`, `smallIter`                  | `max_iter`, `tol`, `n_init`, `init_iter`                                    |
  | `res$weights`, `res$signatures`                                 | `adata.obsm["X_nnmf"]`, `adata.varm["nnmf_signatures"].T`                   |
  | `res$error`, `res$errorvalues`, `res$avg_nn`, `res$lengthscale` | `adata.uns["nnmf"]["error" / "error_trace" / "avg_nn" / "lengthscale"]`     |
  | `groupondist(location, size)`                                   | `spatialnnmf.pp.group_on_dist(adata, size=...)` → `adata.obs["nnmf_batch"]` |
  | `topfeatures(signatures, genes, ntop)`                          | `spatialnnmf.tl.top_features(adata, n_top=...)`                             |
  | `estimate_lengthscale(data, location, max_avg_nn)`              | `spatialnnmf.tl.estimate_lengthscale(adata, max_avg_nn=...)`                |

The R package’s 50,000-observation limit per batch is gone: the smoothing kernel is built
sparsely with a KD-tree, and the C++ core works directly on sparse counts.

The {doc}`tutorial <notebooks/example>` goes into more detail and the {doc}`API reference <api>` lists every function.

[squidpy]: https://squidpy.readthedocs.io
[spatialdata]: https://spatialdata.scverse.org
[r-nnmf]: https://github.com/ragnhildlaursen/NNMF
