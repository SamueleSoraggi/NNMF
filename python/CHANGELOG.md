# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [1.0]

First release, matching version 1.0 of the R package.

### Added

- Python/AnnData port of the R package [NNMF](https://github.com/ragnhildlaursen/NNMF):
  `tl.nnmf`, `tl.estimate_lengthscale`, `tl.top_features`, `pp.group_on_dist`, `pl.spatial_factors`.
- C++ (Eigen + OpenMP) core that works on sparse counts; sparse KD-tree smoothing kernel.
