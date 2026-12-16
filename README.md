PIANO: Probabilistic Inference Autoencoder Networks for multi-Omics  
Copyright (C) 2025 Ning Wang  

This program is free software: you can redistribute it and/or modify  
it under the terms of the GNU General Public License as published by  
the Free Software Foundation, either version 3 of the License, or  
(at your option) any later version.  

This program is distributed in the hope that it will be useful,  
but WITHOUT ANY WARRANTY; without even the implied warranty of  
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the  
GNU General Public License for more details.  

You should have received a copy of the GNU General Public License  
along with this program.  If not, see <https://www.gnu.org/licenses/>.  

# README
This repository contains the source code for PIANO: Probabilistic Inference Autoencoder Networks for multi-Omics.  
The current version of the pre-print can be found on [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.08.06.743394v1).  

See [CHANGELOG.md](CHANGELOG.md) for what changed in each version.

## Installation:
Create an uv environment as follows (strongly recommended):
```
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh
echo 'cache-dir = "/path/to/cache/directory/uv_cache"' >>~/.config/uv/uv.toml

# Create uv environment
uv venv --python 3.11.14
source .venv/bin/activate
uv pip install piano-integration[rapids]

# If not using rapids single cell, use the following:
uv pip install piano-integration

If you have issues with installation, you can add the following flag: ` --index-strategy unsafe-best-match`, e.g.
`uv pip install piano-integration[rapids] --index-strategy unsafe-best-match`
`uv pip install piano-integration --index-strategy unsafe-best-match`
`uv pip install piano-integration[all] --index-strategy unsafe-best-match`

# Alternative installation methods:
`uv pip install .[rapids]`  # Using rapids
`uv pip install .`  # Not using rapids
`uv pip install -r requirements_rapids.txt --index-strategy unsafe-best-match`  # Including rapids
`uv pip install -r requirements_lite.txt --index-strategy unsafe-best-match`  # Minimal installation
`uv pip install -r requirements.txt --index-strategy unsafe-best-match`  # Containing all optional libraries
```

Or, create a conda environment as follows (much slower than uv):
```
# Install miniconda if not already installed
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh

# Create conda environment in a new terminal
conda create -n piano python=3.11.14 -y
conda activate piano
pip install piano-integration[rapids]

# Similar options are available as those listed above for uv
```

### C++ compiler for CPU training:
With `compile_model=True` (or the default None, except in exact scVI mode), training on the CPU compiles the training
step with torch.compile, which needs a C++ compiler; without one, creating a model raises a `RuntimeError`.
- Linux: `g++` (usually installed already; on a cluster, e.g. `module load gcc`).
- macOS: the Xcode Command Line Tools (`xcode-select --install`), which provide `clang++`.
- Windows: MSVC (`cl`, from Visual Studio's C++ build tools).

Or pass `compile_model=False` (`--compile_model False` on the command line) to train without compiling.

### Triton (torch.compile) compilation for ARM architectures:
```
# Instructions for compiling triton from scratch
git clone https://github.com/triton-lang/triton.git
cd triton
uv pip install -r python/requirements.txt # Using uv installed for ARM
uv pip install -e .
```

## Quick start:
PIANO's model classes, `piano.model.PIANO` (PIANO's own model) and `piano.model.SCVI` (scvi-tools' SCVI model, trained by PIANO), follow the API of scvi-tools' `scvi.model`. They take an AnnData of raw counts (in `adata.X` or a layer) and train on all of its genes, so select genes first:
```python
import piano

piano.settings.seed = 0
piano.highly_variable_genes(adata, n_top_genes=4096, layer='counts', batch_key='batch', subset=True)
model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch'])
model.train()
adata.obsm['X_PIANO'] = model.get_latent_representation()
adata.layers['corrected'] = model.get_counterfactual()  # Batch-corrected expected counts
```
Coming from scvi-tools or scanpy? See "Moving from scvi-tools and scanpy" below. The command line (`python -m piano`) trains the same classes. Coming from piano 0.2's `Composer`, which 0.3.0 removes? The CHANGELOG's Removed entry for the Composer maps its arguments, defaults and methods to the model classes.

### Model classes (piano.model):
`piano.model` holds the model classes, with the API of scvi-tools' `scvi.model`; `piano.models` holds the PyTorch modules they train. [Using PIANO's model classes](https://github.com/NingWang1729/piano/blob/master/docs/usage.md) describes preparing the data, covariates, memory modes, devices, training, inference, saving and loading, and checkpoints.

## Moving from scvi-tools and scanpy:
A scvi-tools script moves to PIANO with three changes: `import scvi` becomes `import piano`, `scvi.settings.seed = 0` becomes `piano.settings.seed = 0`, and `setup_anndata`'s arguments move into the model's constructor. The examples below leave out their imports.

This scvi-tools script:
```python
# scvi-tools
scvi.settings.seed = 0
scvi.model.SCVI.setup_anndata(adata, layer='counts', batch_key='batch')
model = scvi.model.SCVI(adata, n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```
trains PIANO's own model by changing the class, with the batch passed as a categorical covariate (and the name of the latent representation):
```python
# piano.model.PIANO
piano.settings.seed = 0
model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch'],
                          n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_PIANO'] = model.get_latent_representation()
```
or scvi-tools' own SCVI model, trained by PIANO:
```python
# piano.model.SCVI
piano.settings.seed = 0
model = piano.model.SCVI(adata, layer='counts', batch_key='batch',
                         n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```

[Moving from scvi-tools and scanpy](https://github.com/NingWang1729/piano/blob/master/docs/scvi_tools_migration.md) explains these examples, exact mode, what the classes take and how they differ from scvi-tools and scanpy. Both classes' defaults, next to scvi-tools', and the scvi-tools names they take as aliases are in [Settings and defaults](https://github.com/NingWang1729/piano/blob/master/docs/usage.md#settings-and-defaults).

## Command line:
```bash
python -m piano --adata_train_list adata.h5ad --adata_valid adata.h5ad --outdir results --categorical_covariate_keys batch donor --umap_labels batch donor
```
`python -m piano` runs the whole pipeline (gene selection, training and plots, and optionally the latents and benchmarking), with every setting as a flag. To customize the pipeline, copy and edit the example script [run_piano_integration.py](https://github.com/NingWang1729/piano/blob/master/run_piano_integration.py), which uses `import piano`. [Command line](https://github.com/NingWang1729/piano/blob/master/docs/command_line.md) describes the flags, the modes and the output.

## Other public classes:
- `piano.AnnDataset` (and `SparseGPUAnnDataset`, `SparseCPUAnnDataset`, `BackedAnnDataset`): a PyTorch Dataset of an AnnData's counts, with its covariates encoded (categorical ones one-hot, continuous ones as values) and concatenated to the counts.
- `piano.Etude` (and `EtudeMuTheta`, `EtudeSCVI`, `ExactEtudeSCVI`): the PyTorch modules the model classes train. `Etude` is PIANO's variational autoencoder: the encoder reads the counts and the covariates, which the decoder reconstructs, and a generalized linear model of weights for each gene keeps the covariates' effects (batch effects, continuous or categorical keys) out of the latent space.

## Contact:
nw8333 at princeton dot edu
