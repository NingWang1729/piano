# Installation

PIANO is the Python package `piano-integration` on PyPI. It needs Python 3.11 or newer. A CUDA GPU is optional.

## With uv (recommended)

First install [uv](https://docs.astral.sh/uv/) if you don't have it. Then create an environment and install PIANO:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh  # Installs uv

uv venv --python 3.11
source .venv/bin/activate
uv pip install "piano-integration[anntile]"
```

We recommend `[anntile]` for training on compressed stores or a mix of AnnData and AnnTile.
For AnnData alone, use `uv pip install piano-integration`. Installing the extra leaves existing
AnnData inputs unchanged. On Linux it also installs NVIDIA nvCOMP, even for CPU training.

| Extra | Adds | For |
|---|---|---|
| `anntile` | AnnTile 0.1.1 or newer with its PyTorch loader | training and inference on tiled or mixed inputs |
| `embedding` | piu-mosso | FAISS neighbors and UMAP in `python -m piano` |
| `scvi-tools` | scvi-tools, JAX, scib-metrics | comparing with scvi-tools, and `--scib_benchmarking`; JAX for CUDA 12 |
| `torch` | torchvision, torchaudio | a full PyTorch install |
| `misc` | faiss-cpu, jupyterlab, pytest, seaborn and other tools | notebooks, the tests and the UMAP helpers' KNN |
| `loom` | loompy | reading .loom files |
| `all` | all listed extras | |

The `scvi-tools` and `all` extras include JAX's CUDA 12 build for Linux.

## CLI neighbors and UMAP

Install `uv pip install "piano-integration[anntile,embedding]"` for tiled inputs and faster plots.
Use `[embedding]` alone for AnnData. This replaces the former `[rapids]` extra.

- `--embedding_backend auto` uses piu_mosso when installed. Otherwise it uses Scanpy neighbors and
  PIANO's CPU UMAP, which handles large connected components.
- `--embedding_backend scanpy` forces that CPU path even when piu_mosso is installed.
- `--embedding_backend piu_mosso` requires the embedding extra.

When PyTorch sees a CUDA GPU, the CLI uses GPU UMAP if CuPy is available. Neighbors normally run
on CPU. They run on GPU only with GPU-enabled FAISS. The CPU and GPU FAISS distributions install
the same Python module, so keep only one in an environment. See the
[piu_mosso installation guide](https://github.com/NingWang1729/piu_mosso/tree/v0.3.0#gpu-umap)
for GPU options. Installing CUDA toolkits alongside PyTorch can change the resolved PyTorch version.
Neither `[embedding]` nor `[all]` requests piu_mosso's CUDA extras.

Changing backends can change the plotted coordinates. The choice does not set the training device
or change `piano.pp.neighbors` and `piano.tl.umap` in Python.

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
pip install "piano-integration[anntile]"
```

The same extras as with uv are available.

## From source

To install from a clone of the repository, run one of these:

```bash
uv pip install .            # Or ".[embedding]", or any extra above
uv pip install -r requirements_lite.txt --index-strategy unsafe-best-match    # Minimal installation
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
