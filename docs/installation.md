# Installation

PIANO is the Python package `piano-integration` on PyPI. It needs Python 3.11 or newer. A CUDA GPU is optional.

## With uv (recommended)

First install [uv](https://docs.astral.sh/uv/) if you don't have it. Then create an environment and install PIANO:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh  # Installs uv

uv venv --python 3.11
source .venv/bin/activate
uv pip install piano-integration
```

Optional extras add packages that some uses need. For example, `uv pip install "piano-integration[rapids]"` adds the
`rapids` extra. Keep the quotes, which some shells such as zsh need.

| Extra | Adds | For |
|---|---|---|
| `rapids` | rapids-singlecell | GPU neighbors and UMAP in `python -m piano` |
| `scvi-tools` | scvi-tools, JAX, scib-metrics | comparing with scvi-tools, and `--scib_benchmarking`; JAX for CUDA 12 |
| `torch` | torchvision, torchaudio | a full PyTorch install |
| `misc` | faiss-cpu, jupyterlab, pytest, seaborn and other tools | notebooks, the tests and the UMAP helpers' KNN |
| `loom` | loompy | reading .loom files |
| `all` | all of the above | |

Two extras need more than the others:

- `rapids` needs Linux and an NVIDIA GPU with CUDA 12.
- `scvi-tools` installs JAX's CUDA 12 build, which needs Linux. Without a GPU, JAX runs on the CPU.

`all` includes both. On other machines, pick the other extras you need instead.

If uv cannot resolve the packages, add `--index-strategy unsafe-best-match`. For example:
`uv pip install "piano-integration[rapids]" --index-strategy unsafe-best-match`.

## With conda

First install Miniconda if you don't have it. On Linux, you can install it as below:

```bash
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
```

Then open a new terminal, create an environment, and install PIANO:

```bash
conda create -n piano python=3.11 -y
conda activate piano
pip install "piano-integration[rapids]"
```

The same extras as with uv are available.

## From source

To install from a clone of the repository, run one of these:

```bash
uv pip install .            # Or ".[rapids]", or any extra above
uv pip install -r requirements_lite.txt --index-strategy unsafe-best-match    # Minimal installation
uv pip install -r requirements_rapids.txt --index-strategy unsafe-best-match  # Including rapids
uv pip install -r requirements.txt --index-strategy unsafe-best-match         # All optional libraries
```

## C++ compiler for CPU training

On the CPU, training can compile the training step with torch.compile, which needs a C++ compiler. It is compiled with
`compile_model=True`, and also with the default, None, except in exact mode. If there is no compiler, creating a model
on a machine without a GPU raises a `RuntimeError`, and so does every training run that compiles on the CPU,
including one after `load()`.

| System | Compiler |
|---|---|
| Linux | `g++` (usually installed already; on a cluster, e.g. `module load gcc`) |
| macOS | `clang++`, from the Xcode Command Line Tools (`xcode-select --install`) |
| Windows | MSVC (`cl`, from Visual Studio's C++ build tools) |

torch uses the compiler named in `$CXX` if that is set, and otherwise the one above for your system. To train without
compiling, pass `compile_model=False`, or `--compile_model False` on the command line.

## Triton on ARM

torch.compile on a GPU needs Triton. On ARM machines, you may have to build Triton from source:

```bash
git clone https://github.com/triton-lang/triton.git
cd triton
uv pip install -r python/requirements.txt
uv pip install -e .
```
