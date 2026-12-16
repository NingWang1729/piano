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
There are two ways to run PIANO from the command line.

`python -m piano` is the full command line: every setting is a flag (`--help` lists them), and the results go into a run folder:
```
python -m piano \
  --version 0.0_piano_integration \
  --adata_train_list /path/to/adata.h5ad \
  --outdir ../results \
  --categorical_covariate_keys your covariates here \
  --umap_labels your umap labels here
```
`python -m piano` takes its highly variable gene batches and its benchmarking batch (`--scib_benchmarking`) from `--batch_key`, a convenience that in PIANO mode also becomes the model's first categorical covariate.

`run_piano_integration.py`, in the repository, is a short example script to copy and edit. It takes only `--adata_train_list`, `--outdir`, `--categorical_covariate_keys`, `--batch_key`, `--hvg_batch_key`, `--mode`, `--max_epochs` and `--umap_labels`; every other setting is a keyword argument in the script. In PIANO mode every categorical covariate, the batch included, is listed in `--categorical_covariate_keys` and treated alike; `--batch_key` is scVI's batch, for `--mode scvi` only. The script selects highly variable genes before training, ranked within the batches of `--hvg_batch_key` (by default across all cells); the model does not select genes. The UMAPs are colored by the batch and the covariates unless `--umap_labels` is given. It reads .h5ad files and writes the model (`model/`), its checkpoints (`checkpoints/`), the latents of all cells (`latents.h5ad`) and UMAP plots (`figures/`) directly into `--outdir`:
```
python run_piano_integration.py --adata_train_list a.h5ad b.h5ad --outdir results --categorical_covariate_keys batch donor --hvg_batch_key batch
python run_piano_integration.py --mode scvi --adata_train_list a.h5ad --outdir results --batch_key batch --categorical_covariate_keys donor --hvg_batch_key batch
```

The rest of this section describes `python -m piano`. It trains through the model classes: `piano.model.PIANO` with `--mode piano` (the default) and `piano.model.SCVI` with `--mode scvi`, passing each flag to the class's constructor or `train()` keyword of the same name (`--lr`, `--weight_decay`, `--max_kld_weight`, `--min_kld_weight` and `--n_annealing_epochs` go to `plan_kwargs`). scvi-tools' names are accepted as alias flags (`--n_latent`, `--gene_likelihood`, `--max_kl_weight`, `--min_kl_weight`, `--n_epochs_kl_warmup`, `--early_stopping_patience`, `--early_stopping_min_delta`), passed on as the classes' aliases; giving both flags of one setting is a usage error, before any data are read. Settings not given take `python -m piano`'s own mode defaults (`--help` lists both modes; `--distribution` takes the class's, 'nb' in PIANO mode and 'zinb' in scVI mode); in scVI mode these differ from `piano.model.SCVI`'s: one inverse dispersion per gene and batch, minibatches of 512 cells and TF32 matrix products (FP32 with `--exact True`). In PIANO mode the batch is one of `--categorical_covariate_keys`; `--batch_key`, a convenience, becomes the first categorical covariate (also listing it in `--categorical_covariate_keys` is fine); PIANO-only flags (the adversary, `--parameterization`, `--stratify_column`, `--samples_per_class`) given away from their defaults in scVI mode are a usage error (`--parameterization` is compared in any case, and `--adversarial False`, which asks for no adversary, is allowed). Each epoch prints one line of losses, as the model classes' `train()` does, and piano's notes (the device and settings line, compilation, early stopping, the best epoch and saved files) print too; `--show_minibatch_progress True` adds a progress bar over each epoch's minibatches. Without a GPU, a GPU `--memory_mode` (the default 'GPU', or 'SparseGPU') falls back to its CPU counterpart, with one warning naming the `--memory_mode` to pass. The run folder, `<outdir>/piano/piano_v<version>/`, holds the trained model in `model/` (load it with the mode's class, e.g. `piano.model.PIANO.load(path, adata=adata)`), the checkpoints in `checkpoints/`, and the latents, plots and benchmarking results.
Genes are selected with `--n_top_genes` and `--geneset_path` (the model classes train on all genes they are given): by default, 4096 highly variable genes are selected (with `--batch_key` as batches), or the whole gene set when `--geneset_path` is given; with `--geneset_path`, `--n_top_genes N` selects N highly variable genes ranked within the gene set, and `--n_top_genes -1` uses all genes of the first training file (or the whole gene set); every training file must have the selected genes.
`--mode scvi` trains `piano.model.SCVI` (see [About `piano.model.SCVI`](https://github.com/NingWang1729/piano/blob/master/docs/scvi_tools_migration.md#about-pianomodelscvi)), with the batch column given by `--batch_key` (then not listed in `--categorical_covariate_keys`), or all cells as one batch without `--batch_key`; `--scib_benchmarking` needs `--batch_key` in both modes; `--mode scvi --exact True` trains in exact scVI mode. `--plot_counterfactual` is not available in scVI mode. `python -m piano` passes `--deterministic False` by default, so for exact runs on a GPU set `CUBLAS_WORKSPACE_CONFIG` as in the scvi-tools run you compare with (or pass `--deterministic True`). `--mode scvi --n_layers 1 --n_hidden 128 --latent_size 10 --batch_size 128 --distribution zinb --n_top_genes -1` matches scvi-tools' defaults (its ZINB likelihood, on the genes it is given) except the dispersion: `python -m piano` keeps one inverse dispersion per gene and batch (scvi-tools' `dispersion='gene-batch'`), where scvi-tools defaults to one per gene (`dispersion='gene'`). Add `--exact True` (with one training file) for results bit-identical to scvi-tools run with `dispersion='gene-batch'`.
Gene selection: `python -m piano` selects genes as a pipeline step before training, in both modes: by default 4096 highly variable genes (Seurat v3 on the raw counts of all training files, with `--batch_key` as batches). The model classes instead train on all genes they are given, in both modes, as scvi-tools does. Pass `--n_top_genes -1` to keep every gene, e.g. when the genes are already selected, for a targeted panel, or to reproduce scvi-tools; pass `--geneset_path` for a curated gene list, optionally with `--n_top_genes N` to select N highly variable genes within it.

## Other public classes:
- `piano.AnnDataset` (and `SparseGPUAnnDataset`, `SparseCPUAnnDataset`, `BackedAnnDataset`): a PyTorch Dataset of an AnnData's counts, with its covariates encoded (categorical ones one-hot, continuous ones as values) and concatenated to the counts.
- `piano.Etude` (and `EtudeMuTheta`, `EtudeSCVI`, `ExactEtudeSCVI`): the PyTorch modules the model classes train. `Etude` is PIANO's variational autoencoder: the encoder reads the counts and the covariates, which the decoder reconstructs, and a generalized linear model of weights for each gene keeps the covariates' effects (batch effects, continuous or categorical keys) out of the latent space.

## Contact:
nw8333 at princeton dot edu
