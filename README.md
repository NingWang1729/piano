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
`piano.model` holds the user-facing model classes, with the API of scvi-tools' `scvi.model`; `piano.models` holds the PyTorch modules they train (`Etude`, `EtudeSCVI`, `ExactEtudeSCVI`). `piano.model.SCVI` trains scvi-tools' SCVI model, with `setup_anndata`'s arguments in the constructor and nothing written into the AnnData:
```python
piano.settings.seed = 0
model = piano.model.SCVI(adata, layer='counts', batch_key='batch', categorical_covariate_keys=['donor'])
model.train(max_epochs=100, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```
Its defaults are scvi-tools' (ZINB likelihood, one inverse dispersion per gene, minibatches of 128 cells, FP32 matmuls, its number of epochs, no early stopping) except the network: 3 hidden layers of 256 units and 32 latent dimensions. For larger datasets such as whole-brain integrations, `n_layers=4, n_hidden=512` is recommended. scvi-tools' own model is `n_layers=1, n_hidden=128, n_latent=10`; add `exact=True` for results bit-identical to scvi-tools (see [exact mode](https://github.com/NingWang1729/piano/blob/master/docs/scvi_tools_migration.md#exact-mode)). The model is built when it is created, from `piano.settings.seed` (read at each construction; `random_seed=` wins), so `get_latent_representation()` works before training too. It writes no files unless `train(checkpoint_dir=...)` is given. `train(train_size=...)` takes scvi-tools' training fraction: None (scvi-tools' default split, 90% of the cells for training, the default) or a number in (0, 1], split as scvi-tools splits it. The docstrings of `SCVI` and `SCVI.train` list the supported arguments; the scvi-tools arguments listed there that PIANO does not support yet raise `NotImplementedError`, as do unknown `train()` keywords, and unknown constructor or `get_latent_representation()` keywords raise a `TypeError` (see "Moving from scvi-tools and scanpy" below).

`piano.model.PIANO` trains PIANO's own model with the same calls, so a script for `piano.model.SCVI` that uses the keys both classes share runs by changing the class name; scVI-only arguments (`labels_key`, `size_factor_key`, `use_observed_lib_size`, `latent_distribution`, `exact`, `dispersion`, and in `train()` a `train_size` other than None and `early_stopping_monitor='elbo_validation'`) are not accepted. Its defaults are PIANO's (an adversary on the categorical covariates, NB likelihood, the same 3 x 256 network with 32 latent dimensions, TF32 matmuls; `train()` with minibatches of 512 cells, 50 epochs and PIANO's learning rate and KL schedule); `n_layers=4, n_hidden=512` is again recommended for larger datasets. It treats every categorical covariate alike, the batch included, so the batch goes in `categorical_covariate_keys`; `batch_key`, accepted for scripts written for scVI, becomes its first categorical covariate. Its own constructor options are `decoder_dropout_rate`, `adversarial`, `parameterization`, `sparse_continuous_covariate_keys`, `stratify_column` and `samples_per_class`. The KL and adversary weights are training settings, set in `train(plan_kwargs=...)`: `min_kld_weight`, `max_kld_weight` and `n_annealing_epochs` (or scvi-tools' `min_kl_weight`, `max_kl_weight` and `n_epochs_kl_warmup`), and the adversary's `min_adv_weight`, `max_adv_weight` and `n_adv_annealing_epochs`. `history` is None, and `get_counterfactual()` gives batch-corrected or counterfactual expected counts (`get_normalized_expression` raises, pointing to it).

On both classes, `train(accelerator='cpu')` trains on the CPU even on a machine with a GPU. The training data is then held in CPU memory: `memory_mode=None` picks 'CPU', an explicit 'CPU' or 'SparseCPU' is kept, and an explicit 'GPU' or 'SparseGPU' raises a `ValueError` that names the fix (pass `memory_mode='CPU'` or `None` to the constructor). A model built with 'GPU' or 'SparseGPU' and loaded on the CPU (`load(..., accelerator='cpu')`, or on a machine without a GPU) switches to 'CPU' or 'SparseCPU', with a warning. A later save keeps the CPU memory mode. To train in GPU memory again, build a new model (it starts from new weights).

`model.save(dir_path)` and `piano.model.SCVI.load(dir_path, adata=adata)` save and load a model as in scvi-tools (`prefix`, `overwrite`, `save_anndata`), with its weights, history and training split; `train()` on a loaded model trains it for more epochs, starting from the saved weights, and a model trained on a GPU loads without one. Unlike scvi-tools, which only warns about genes in another order and does not reorder them, load raises a `ValueError` naming the difference unless the AnnData has the model's genes in the same order, and also for a missing layer or covariate column; it writes nothing into the AnnData. Saving where a save already is without `overwrite=True` saves to a new folder beside it (`<dir_path>_<date>_<time>`, named in a warning; `save` returns the folder) instead of raising (scvi-tools raises); `overwrite=True` replaces only an earlier save's files, and files that are not an earlier save's are never changed or removed. A loaded model cannot learn new categorical labels: `train()` raises a `ValueError` for them. Folders saved by scvi-tools cannot be loaded yet. The model's state is read with `torch.load(weights_only=True)`, which reads only plain values and tensors; still, only load folders you trust.

#### Training data:
The model classes train on all genes of the AnnDatas they are given, so select genes first, e.g. with `piano.highly_variable_genes(adatas, n_top_genes=4096, batch_key='batch', subset=True)`, which computes scanpy's "seurat_v3" and "seurat_v3_paper" flavors and also takes a list of AnnDatas, in memory or backed, selecting genes jointly without concatenating them (see run_piano_integration.py). For a curated gene list (a text file with one gene name per line), subset every AnnData to `genes = piano.read_gene_set_genes(adata.var_names, path)` with `adata = adata[:, genes].copy()`, or rank highly variable genes within it with `piano.highly_variable_genes(..., genes=genes)`. Several training AnnDatas must have the same genes in the same order (else a `ValueError`), and creating a model warns if a training AnnData has a boolean `var['highly_variable']` column with False values, a mask that was not applied.

In memory, a training AnnData (not a view) shares its counts with the model instead of copying them, since counts can be very large: do not change `adata.X` (or the `layer` trained on) in place while using the model. Views are copied. If the raw counts are in a layer, e.g. `adata.layers['counts']` with normalized data in X, pass `layer='counts'`: training and query AnnDatas then use that layer as their counts. In backed mode (`memory_mode='backed'`, AnnDatas read with `anndata.read_h5ad(path, backed='r')`) the counts are read from disk, a layer raises a `ValueError`, and a view of a backed AnnData that keeps every cell in order, such as `adata[:, adata.var['highly_variable']]`, is read with only its genes, for training and for queries; a view that drops, reorders or renames cells raises a `ValueError`: write such a subset to a new file, e.g. `adata = adata[cells].copy(filename='subset.h5ad')`.

`get_latent_representation()` without an AnnData returns the cells of all training AnnDatas, in the order they were given; with a query AnnData, exactly its own cells. A query must hold all of the model's genes (`model.var_names`), else a `ValueError`. PIANO's `get_counterfactual()` gives batch-corrected expected counts by default (`covariates='marginal'`), a probabilistic reconstruction with `covariates=None`, and counterfactual counts for a dict of covariate values (e.g. `{'species': 'Human', 'age': 1.5}`): categorical values are one-hot encoded and continuous ones z-scored with the training data, and covariates not given are averaged over their categories (categorical) or set to 0 (continuous).

#### Choosing PIANO's settings:
The most important integration settings are the weights that set the strength of the integration. The adversary's weight (`min_adv_weight` and `max_adv_weight`, both 0.5 by default: a constant weight) sets the strength of batch correction: a stronger adversary mixes batches more but can cost label-transfer accuracy in the largest cell types, and warming it up from 0 makes little difference. On small, balanced atlases a weight of 1 can do better, so raise it if your batches stay apart. When `min_adv_weight` is below `max_adv_weight`, the weight warms up over `n_adv_annealing_epochs` (200 by default). The KL weight rises linearly from `min_kl_weight` to `max_kl_weight` (1.0, as in scVI) over `n_epochs_kl_warmup` epochs (400, as in scVI, whatever `max_epochs` is), all in `train(plan_kwargs=...)`, and is then held, so training for fewer than 400 epochs ends below it (0.25 after 100 epochs, 0.125 after the default 50); `plan_kwargs={'max_kl_weight': 0.5, 'n_epochs_kl_warmup': 200}` gives piano 0.2's schedule. With the default posterior-mean latents, the KL weight changes the integration little up to 0.5, while a weight of 1 mixes batches markedly less. With latents drawn from the posterior, a higher KL weight gives much more batch correction but is more likely to over-correct, so a lower weight can still help for smaller, noisier datasets or datasets with few genes (e.g. spatial transcriptomic atlases); these cases were not benchmarked. Alternatively, use stronger weights and integrate hierarchically, subsetting the data at each level to keep biological conservation.

Training uses minibatches of `batch_size` cells (512 by default). Compared with smaller batches, 512 gives about the same integration and trains several times faster per epoch; much larger batches at the default learning rate can lose batch correction. PIANO drops the last incomplete minibatch of each epoch, so fewer cells than `batch_size` raise a `ValueError`: pass a smaller `batch_size`.

The optimizer is AdamW with learning rate 2e-4 (`plan_kwargs={'lr': ...}`), torch's eps 1e-8 and no weight decay. Compared with torch's default 1e-3, 2e-4 mapped cell types across modalities slightly better on a large atlas, while 1e-3 mixed batches more on a small, balanced one: try `lr=1e-3` if your batches stay apart. The choice of optimizer (Adam or AdamW) and weight decay made little difference. Training runs 50 epochs by default, without early stopping. On a large atlas 20-50 epochs mapped cell types best, while on a small, balanced atlas the default mixed batches least of the lengths tried: train longer (e.g. `max_epochs=200`) or use `lr=1e-3` when batches need more mixing.

`dropout_rate` (0.1) is the dropout of the encoder layers only, and `decoder_dropout_rate` that of the decoder layers (0, no dropout); the adversary has no dropout. More decoder dropout mixes batches less; it can raise label-transfer accuracy in the largest cell types, but not the average over cell types. On small, balanced atlases `decoder_dropout_rate=0.1` can do slightly better.

Training and inference use TF32 matmuls by default in `piano.model.PIANO` (`matmul_precision='high'`; 'highest' gives full FP32). TF32 needs an Ampere or newer GPU and gives the same results as FP32 on the CPU. It can train noticeably faster on GPUs when there are many genes, and changes the integration scores less than training with another seed does. The precision is set only while a method runs the model, and the caller's own setting (`torch.set_float32_matmul_precision`) is restored afterwards; since torch's setting is process-wide, other threads of the process see it during a call.

#### Checkpoints:
With `train(checkpoint_dir=...)`, training writes its weights to that folder (without it, no files at all). `model_checkpoint.pt` holds the final weights: in `piano.model.PIANO` its best epoch by the monitored training loss, in `piano.model.SCVI` the last epoch. `model_last.pt` always holds the last epoch trained (the epoch early stopping stopped at, if it did), which for PIANO can differ from the final weights. With `checkpoint_epochs=[50, 100]` (command line: `--checkpoint_epochs 50 100`), the weights after exactly 50 and 100 trained epochs are saved to `model_epochs=50.pt` and `model_epochs=100.pt` (values from 1 to `max_epochs`), and the best epoch's to `model_best.pt`, with its number of epochs in `model.best_epoch`: for PIANO the final weights' epoch, for SCVI the epoch with the lowest validation ELBO, which is then scored every epoch (without changing training). The checkpoints do not change training, and `model_epochs=N.pt` gives the model of an N-epoch run with the same settings and seed, KL warm-up included, so checkpoints before the end of the KL warm-up are taken while the KL weight still rises. A listed epoch that training does not reach (early stopping stopped before it) is not saved, with a warning. For SCVI, if the validation ELBO is not finite in any epoch, `model_best.pt` is not saved (with a warning) and `best_epoch` stays None. The files hold the weights only. To train a finished run for more epochs, load one of them into a model built with the same settings and genes, and train into a new folder, since the file names are fixed and epochs are counted from 1 again:
```python
model = piano.model.PIANO(adata, ...)  # The same settings and genes as the first run
model.load_weights('./results/checkpoints/model_last.pt')  # Or model_epochs=200.pt
model.train(max_epochs=50, checkpoint_dir='./results_more_epochs/')  # 50 more epochs, from the loaded weights
```
This fine-tunes: the KL warm-up and the optimizer start again. Resuming training exactly where it stopped (optimizer, epoch count, random state) is not supported yet.

#### SCVI's training:
How `piano.model.SCVI` trains, its early stopping and its exact mode (`exact=True`, bit-identical to scvi-tools 1.4.2) are described in [Moving from scvi-tools and scanpy](https://github.com/NingWang1729/piano/blob/master/docs/scvi_tools_migration.md).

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
