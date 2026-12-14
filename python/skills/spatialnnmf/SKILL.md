---
name: spatialnnmf
description: Run neighbourhood NMF (the `spatialNNMF` Python package, `import spatialnnmf`; R package spatialNNMF, formerly NNMF) on spatial transcriptomics AnnData/SpatialData to find soft spatial domains and their gene programs. Use for spatial NMF, spatial domains/niches, gene programs, or porting R NNMF code to Python.
---

# Neighbourhood NMF on spatial transcriptomics (`spatialNNMF`)

`spatialNNMF` factorizes a count matrix `X ≈ W H` with KL/Poisson NMF. Each multiplicative update also
smooths a cell’s factor proportions over its spatial neighbours (Gaussian kernel), so the
factors become **soft spatial domains** (`W`, per cell) with **gene programs** (`H`, per gene).
`spatial_key=None` gives ordinary KL-NMF. Paper: Laursen et al., Genome Biology (2026),
doi:10.1186/s13059-025-03846-6.

## Input checklist

1. **Raw, non-negative counts** in `adata.X` or a layer (`layer="counts"`). Never pass log-normalized or scaled data; the function raises if values are negative.
   Scanpy pipelines often overwrite `.X`, so look for `adata.layers["counts"]` or `adata.raw`.
2. **Coordinates** in `adata.obsm["spatial"]` (squidpy/spatialdata convention). Otherwise pass `spatial_key=`.
   For a `SpatialData` object, use its table: `adata = sdata.tables["table"]`.
3. **No all-zero genes or cells.** Run `sc.pp.filter_genes(adata, min_counts=1)` and `sc.pp.filter_cells(adata, min_counts=1)` first.
4. **Gene subset.** Whole-transcriptome data (Visium, Stereo-seq): fit on about 2,000–5,000 HVGs,
   e.g. `sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000, layer="counts")`, then `adata[:, adata.var.highly_variable].copy()`.
   Targeted panels (Xenium, MERFISH, CosMx): use all genes.
5. **Several slices/samples** in one object: set `batch_key="<obs column>"`, so smoothing never crosses slices.
   Coordinates of different slices may overlap, and without it they would be treated as neighbours.

## Core workflow

```python
import spatialnnmf
import scanpy as sc

# optional, recommended: data-driven lengthscale (coordinate units)
tab = spatialnnmf.tl.estimate_lengthscale(adata, layer="counts", batch_key="sample", max_avg_nn=30)
ls = tab["test_error"].idxmin()

spatialnnmf.tl.nnmf(
    adata,
    n_factors=10,
    layer="counts",
    batch_key="sample",  # omit for a single slice
    lengthscale=ls,  # omit -> mean distance to 14th neighbour
    not_sc=False,  # True for multi-cell spots (Visium)
    random_state=0,
)

W = adata.obsm["X_nnmf"]  # n_obs x n_factors weights
H = adata.varm["nnmf_signatures"]  # n_vars x n_factors, columns sum to 1
info = adata.uns["nnmf"]  # error, error_trace, n_iter, lengthscale, avg_nn, params

spatialnnmf.tl.top_features(adata, n_top=15)  # DataFrame: column per factor, genes by specificity
spatialnnmf.pl.spatial_factors(adata, proportions=True)  # matplotlib Figure
```

## Choosing parameters

- **`n_factors`.** No built-in selector. Fit a few values (e.g. 5, 8, 10, 15) with the same seed. Compare `adata.uns[key]["error"]` (look for an elbow) and whether `top_features` gives interpretable, non-redundant programs. Use `key_added=f"nnmf_k{k}"` to keep the runs side by side.
- **`lengthscale`.** Use `estimate_lengthscale`; the default is a reasonable start. Check `uns["nnmf"]["avg_nn"]`, the average number of neighbours in the kernel. About 10–50 is typical. Below about 3 the result is barely spatial; in the hundreds it over-smooths.
  The lengthscale is in coordinate units (pixels vs µm), so never reuse a value across technologies without checking.
- **`kernel_cutoff`** (default 0.1). Sets the kernel radius, `lengthscale * sqrt(-ln cutoff)`. Rarely needs changing.
- **`not_sc=True`.** Use for spot data with several cells per spot (Visium). It applies a final unsmoothed weight update, as in the R package.
- **Reproducibility.** Results depend on `random_state` and `n_init` (default 3). For final results, try 2–3 seeds and check that the factors match: correlate the `varm` signatures.
- **Convergence.** A warning is logged if `max_iter` (default 1000) is reached. Raise it, or check `uns["nnmf"]["error_trace"]`.

## Interpreting results

- `obsm["X_nnmf"]` holds absolute weights; they scale with library size when `normalize=False`. Use row-normalized proportions (`W / W.sum(1, keepdims=True)`) as soft domain membership. To assign hard domains: `adata.obs["nnmf_domain"] = pd.Categorical(W.argmax(1) + 1)`.
- The weights can feed scanpy: `sc.pp.neighbors(adata, use_rep="X_nnmf")` → `sc.tl.leiden`, or `sc.tl.umap`.
- For scanpy/squidpy plotting by name, copy them to obs:
  `for i in range(W.shape[1]): adata.obs[f"nnmf_{i+1}"] = W[:, i]`, then `sc.pl.spatial(adata, color=[...])` or `sq.pl.spatial_scatter(...)`.
- Gene programs: `top_features` ranks genes that are high in one signature relative to the others. Raw `H` loadings favour broadly expressed genes. Run enrichment (e.g. `gseapy`) on `top_features` lists.

## Translating R NNMF code

  | R                                                                  | Python                                                                  |
  | ------------------------------------------------------------------ | ----------------------------------------------------------------------- |
  | `nnmf(data, noSignatures=k, location=loc, batch=b, lengthscale=l)` | `spatialnnmf.tl.nnmf(adata, n_factors=k, batch_key="b", lengthscale=l)` |
  | `location = NULL`                                                  | `spatial_key=None`                                                      |
  | `maxiter / tolerance / initial / smallIter / error_freq`           | `max_iter / tol / n_init / init_iter / error_freq`                      |
  | `res$weights`, `res$signatures`                                    | `adata.obsm["X_nnmf"]`, `adata.varm["nnmf_signatures"].T`               |
  | `groupondist(location, size=s)`                                    | `spatialnnmf.pp.group_on_dist(adata, size=s)` → `obs["nnmf_batch"]`     |
  | `topfeatures(res$signatures, genes, ntop)`                         | `spatialnnmf.tl.top_features(adata, n_top=ntop)`                        |
  | `estimate_lengthscale(data, location, max_avg_nn)`                 | `spatialnnmf.tl.estimate_lengthscale(adata, max_avg_nn=...)`            |

R data is observations × features, the same orientation as AnnData. Batching for memory
(`groupondist` for more than 20k cells) is **not needed** in Python because the kernel is sparse.
Only use `group_on_dist` to reproduce R analyses.

## Performance and resources

- The C++ core works on the sparse matrix: cost per iteration scales with non-zeros × `n_factors`. Typical imaging data (~10% non-zero) runs several times faster than dense BLAS NMF.
- Threads: OpenMP on Linux/Windows; control with `OMP_NUM_THREADS` (set it before importing on HPC/SLURM, matching `--cpus-per-task`). `spatialnnmf._core.n_threads()` reports the thread count.
- Memory: about 12 bytes per non-zero for a CSR copy of the counts, plus `n_obs × n_factors` doubles. `estimate_lengthscale` makes a **dense** `n_obs × n_vars` copy, so on large data run it on a subset: one slice, or `adata[rng.choice(n, 50_000, replace=False)]` after the gene subset. A random subsample thins neighbours, so prefer a contiguous region or a whole slice.

## Common errors

- `genes have only zeros` / `observations have only zeros`: filter as in checklist item 3. This happens often after subsetting to a region.
- `must be finite and non-negative`: you passed log or scaled data. Use the counts layer.
- `adata.obsm['spatial'] not found`: set `spatial_key`, or use `spatial_key=None` deliberately for non-spatial NMF.
- `lengthscale must be positive`: many duplicated coordinates (e.g. all zeros). Check `obsm["spatial"]`.
