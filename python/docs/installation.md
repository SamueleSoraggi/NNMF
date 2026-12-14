# Installation

spatialNNMF needs Python {{ requires_python }}.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

<!--
## PyPI

Install the latest release from [PyPI][]:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add spatialNNMF
```

::::

::::{tab-item} Pip
:sync: pip

```bash
pip install spatialNNMF
```

::::
:::::

[pypi]: https://pypi.org/project/spatialNNMF
-->

## Development version

Install the latest development version from GitHub:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add "git+https://github.com/ragnhildlaursen/NNMF.git#subdirectory=python"
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install "git+https://github.com/ragnhildlaursen/NNMF.git#subdirectory=python"
```
::::
:::::

Building from source compiles a small C++ extension, which needs a C++17 compiler (gcc, clang or MSVC).
The build dependencies (scikit-build-core, nanobind, Eigen headers via `cmeel-eigen`) are fetched automatically.
On Linux and Windows the core uses all cores via OpenMP; set `OMP_NUM_THREADS` to limit it.
With Apple clang it is single-threaded unless you build with an OpenMP-enabled compiler (e.g. `brew install libomp llvm`).

To work on spatialNNMF itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
