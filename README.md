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
step with torch.compile, which needs a C++ compiler; without one, the Composer raises a `RuntimeError` when it is created.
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
model = piano.model.PIANO(adata, layer='counts', batch_key='batch')
model.train()
adata.obsm['X_PIANO'] = model.get_latent_representation()
adata.layers['corrected'] = model.get_counterfactual()  # Batch-corrected expected counts
```
Coming from scvi-tools or scanpy? See "Moving from scvi-tools and scanpy" below. The command line (`python -m piano`) trains the same classes, and the `Composer`, the low-level API both are built on, is described under "Advanced: the Composer (low-level API)".

### Model classes (piano.model):
`piano.model` holds the user-facing model classes, with the API of scvi-tools' `scvi.model`; `piano.models` holds the PyTorch modules they train (`Etude`, `EtudeSCVI`, `ExactEtudeSCVI`). `piano.model.SCVI` trains scvi-tools' SCVI model, with `setup_anndata`'s arguments in the constructor and nothing written into the AnnData:
```python
piano.settings.seed = 0
model = piano.model.SCVI(adata, layer='counts', batch_key='batch', categorical_covariate_keys=['donor'])
model.train(max_epochs=100, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```
Its defaults are scvi-tools' (ZINB likelihood, one inverse dispersion per gene, minibatches of 128 cells, FP32 matmuls, its number of epochs, no early stopping) except the network: 3 hidden layers of 256 units and 32 latent dimensions. For larger datasets such as whole-brain integrations, `n_layers=4, n_hidden=512` is recommended. scvi-tools' own model is `n_layers=1, n_hidden=128, n_latent=10`; add `exact=True` for results bit-identical to scvi-tools (see "Exact scVI mode" below). The model is built when it is created, from `piano.settings.seed` (read at each construction; `random_seed=` wins), so `get_latent_representation()` works before training too. It writes no files unless `train(checkpoint_dir=...)` is given. `train(train_size=...)` takes scvi-tools' training fraction: None (scvi-tools' default split, 90% of the cells for training, the default) or a number in (0, 1], split as scvi-tools splits it. The docstrings of `SCVI` and `SCVI.train` list the supported arguments; the scvi-tools arguments listed there that PIANO does not support yet raise `NotImplementedError`, as do unknown `train()` keywords, and unknown constructor or `get_latent_representation()` keywords raise a `TypeError` (see "Moving from scvi-tools and scanpy" below).

`piano.model.PIANO` trains PIANO's own model with the same calls, so a script for `piano.model.SCVI` that uses the keys both classes share runs by changing the class name; scVI-only arguments (`labels_key`, `size_factor_key`, `use_observed_lib_size`, `latent_distribution`, `exact`, `dispersion`, and in `train()` a `train_size` other than None and `early_stopping_monitor='elbo_validation'`) are not accepted. Its defaults are PIANO's (an adversary on the categorical covariates, NB likelihood, the same 3 x 256 network with 32 latent dimensions, TF32 matmuls; `train()` with minibatches of 512 cells, 50 epochs and PIANO's learning rate and KL schedule); `n_layers=4, n_hidden=512` is again recommended for larger datasets. `batch_key` is its first categorical covariate. Its own constructor options keep the Composer's names (`decoder_dropout_rate`, `adversarial`, `parameterization`, `sparse_continuous_covariate_keys`, `stratify_column`, `samples_per_class`). The KL and adversary weights are training settings, set in `train(plan_kwargs=...)`: `min_kld_weight`, `max_kld_weight` and `n_annealing_epochs` (or scvi-tools' `min_kl_weight`, `max_kl_weight` and `n_epochs_kl_warmup`), and the adversary's `min_adv_weight`, `max_adv_weight` and `n_adv_annealing_epochs`. `history` is None, and `get_counterfactual()` gives batch-corrected or counterfactual expected counts (`get_normalized_expression` raises, pointing to it).

On both classes, `train(accelerator='cpu')` trains on the CPU even on a machine with a GPU. The training data is then held in CPU memory: `memory_mode=None` picks 'CPU', an explicit 'CPU' or 'SparseCPU' is kept, and an explicit 'GPU' or 'SparseGPU' raises a `ValueError` that names the fix (pass `memory_mode='CPU'` or `None` to the constructor). A model built with 'GPU' or 'SparseGPU' and loaded on the CPU (`load(..., accelerator='cpu')`, or on a machine without a GPU) switches to 'CPU' or 'SparseCPU', with a warning. A later save keeps the CPU memory mode. To train in GPU memory again, build a new model (it starts from new weights).

`model.save(dir_path)` and `piano.model.SCVI.load(dir_path, adata=adata)` save and load a model as in scvi-tools (`prefix`, `overwrite`, `save_anndata`), with its weights, history and training split; `train()` on a loaded model trains it for more epochs, starting from the saved weights, and a model trained on a GPU loads without one. Unlike scvi-tools, which only warns about genes in another order and does not reorder them, load raises a `ValueError` naming the difference unless the AnnData has the model's genes in the same order, and also for a missing layer or covariate column; it writes nothing into the AnnData. Saving where a save already is without `overwrite=True` saves to a new folder beside it (`<dir_path>_<date>_<time>`, named in a warning; `save` returns the folder) instead of raising (scvi-tools raises); `overwrite=True` replaces only an earlier save's files, and files that are not an earlier save's are never changed or removed. A loaded model cannot learn new categorical labels: `train()` raises a `ValueError` for them. Folders saved by scvi-tools cannot be loaded yet. The model's state is read with `torch.load(weights_only=True)`, which reads only plain values and tensors; still, only load folders you trust. `Composer.save`/`Composer.load` keep working as before for files saved by this version of piano.

## Moving from scvi-tools and scanpy:
<!-- scvi-tools-migration:start -->
A scvi-tools script moves to PIANO with three changes: `import scvi` becomes `import piano`, `scvi.settings.seed = 0` becomes `piano.settings.seed = 0`, and `setup_anndata`'s arguments (`layer`, `batch_key`, `categorical_covariate_keys`, `continuous_covariate_keys`) move into the model's constructor, since PIANO has no `setup_anndata`. The examples below leave out their imports.

This scvi-tools script:
```python
# scvi-tools
scvi.settings.seed = 0
scvi.model.SCVI.setup_anndata(adata, layer='counts', batch_key='batch')
model = scvi.model.SCVI(adata, n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```
trains PIANO's own model by changing the class (and the name of the latent representation):
```python
# piano.model.PIANO
piano.settings.seed = 0
model = piano.model.PIANO(adata, layer='counts', batch_key='batch',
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

### What `exact` does:
`piano.model.SCVI` trains in one of two ways. With `exact=True`, training is bit-identical to scvi-tools 1.4.2 and faster than scvi-tools: the same initial weights, training and validation cells, per-epoch `history`, early-stopping epoch and latent representation, to the last bit, given the same torch version, hardware (the CPU, or the same GPU model with the same CUDA libraries and `CUBLAS_WORKSPACE_CONFIG`), number of CPU threads and settings. It trains uncompiled with FP32 matrix products, needs one AnnData, a label for every cell in `batch_key` and `categorical_covariate_keys`, and counts below 65536, and holds for the first `train()` of a model (see "Exact scVI mode" below for the details). The default `exact=False` gives equivalent results, not identical numbers, and is substantially faster: it compiles the training step with torch.compile and, on a GPU, keeps the training data on the GPU.

### Parameters and defaults:
Both classes default to a network of 3 hidden layers of 256 units, a 3 x 256 network (`n_layers=3, n_hidden=256`), with 32 latent dimensions (`n_latent=32`); scvi-tools' default is `n_layers=1, n_hidden=128, n_latent=10`. For large datasets, such as whole-brain data, a 4 x 512 network (`n_layers=4, n_hidden=512`) is recommended, as in the examples above.

`piano.model.SCVI`'s other defaults are scvi-tools': the ZINB likelihood, one inverse dispersion per gene (`dispersion='gene'`), encoder dropout 0.1, minibatches of 128 cells (`batch_size=128`), Adam with lr 1e-3 and weight_decay 1e-6, scvi-tools' number of epochs (400 up to 20,000 cells, then fewer in proportion), a KL weight that rises to 1.0 over 400 epochs, 90% of the cells for training and 10% for validation (`train_size=None`), FP32 matrix products and no early stopping. With `early_stopping=True` it stops on the validation ELBO with patience 45 (`patience=45`, scvi-tools' `early_stopping_patience`) and min_delta 0 (`min_delta=0.0`, scvi-tools' `early_stopping_min_delta`), the same as scvi-tools, and keeps the last epoch's weights.

`piano.model.PIANO` keeps PIANO's defaults: an adversary on the categorical covariates (`batch_key` first) with a constant weight 0.5 (`plan_kwargs={'min_adv_weight': 0.5, 'max_adv_weight': 0.5}`), the NB likelihood, TF32 matrix products on Ampere and newer GPUs, and in `train()` batch_size 512 and max_epochs 50, AdamW with lr 2e-4 and no weight decay, and no early stopping. Its KL weight rises to 1.0 over 400 epochs, as in scvi-tools (`plan_kwargs={'max_kld_weight': 1.0, 'n_annealing_epochs': 400}`, or scvi-tools' `max_kl_weight` and `n_epochs_kl_warmup`), so it rises to 0.125 by the end of the default 50 epochs. When `min_adv_weight` is below `max_adv_weight`, the adversary weight warms up over its own 200 epochs (`plan_kwargs={'n_adv_annealing_epochs': 200}`), whatever the KL schedule.

The classes take each setting by piano's name, the one the settings view and saves show (`latent_size`, `distribution`, `max_kld_weight`, `min_kld_weight`, `n_annealing_epochs`, `patience`, `min_delta`), and scvi-tools' name as an alias (`n_latent`, `gene_likelihood`, `max_kl_weight`, `min_kl_weight`, `n_epochs_kl_warmup`, `early_stopping_patience`, `early_stopping_min_delta`); both names for one setting raise a `TypeError`.

What the classes take, by scvi-tools argument or method ("raises" means a `NotImplementedError` naming what to use, unless stated otherwise; an unknown constructor or `get_latent_representation()` keyword is a `TypeError`, and an unknown `train()` keyword raises):

| scvi-tools | `piano.model.SCVI` | `piano.model.PIANO` |
|---|---|---|
| `setup_anndata(layer, batch_key, categorical_covariate_keys, continuous_covariate_keys)` | constructor keywords | constructor keywords; `batch_key` is the first categorical covariate |
| `labels_key` | accepted, no effect (warns) | not accepted |
| `size_factor_key` | only None (raises) | not accepted |
| `n_hidden`, `n_latent`, `n_layers`, `dropout_rate` | yes; `latent_size` is piano's name of `n_latent`, which stays an alias | the same |
| `dispersion` | 'gene' (default) or 'gene-batch'; 'gene-label' and 'gene-cell' raise | `ValueError` (use `piano.model.SCVI`) |
| `gene_likelihood` (piano's name: `distribution`) | 'zinb' (default) or 'nb'; 'poisson' and 'normal' raise | 'nb' (default) or 'zinb' |
| `use_observed_lib_size`, `latent_distribution` | only True and 'normal' ('ln' raises) | not accepted |
| PIANO's own keywords | `exact`, `copy_adata`, `batchnorm_eps`, `batchnorm_momentum`, `epsilon` (scvi-tools' 1e-3, 0.01, 1e-4 by default), `memory_mode`, `num_workers`, `compile_model`, `matmul_precision`, `deterministic`, `random_seed` | the same but `exact` (`batchnorm_eps`, `batchnorm_momentum`, `epsilon`: 1e-5, 0.1, 1e-5 by default), plus `decoder_dropout_rate`, `adversarial`, `parameterization`, `sparse_continuous_covariate_keys`, `stratify_column`, `samples_per_class` |
| `train(max_epochs, batch_size, early_stopping)` | yes | yes (PIANO's defaults) |
| `train(accelerator, devices)` | 'auto', 'gpu', 'cuda' or 'cpu'; one device: 'auto', 1 or `[i]` (several raise) | the same |
| `train(plan_kwargs=...)` | `lr`, `weight_decay`, `max_kld_weight`, `min_kld_weight`, `n_annealing_epochs`, or the aliases `max_kl_weight`, `min_kl_weight`, `n_epochs_kl_warmup`; other keys raise | the same, plus the adversary's `min_adv_weight`, `max_adv_weight`, `n_adv_annealing_epochs` |
| `train(early_stopping_patience, early_stopping_min_delta, early_stopping_monitor, enable_progress_bar)` | yes, with `train(patience, min_delta)` as piano's names of the first two; the monitor only 'elbo_validation' | yes; the monitor one of PIANO's training losses (see below) |
| `train(train_size)` | None (scvi-tools' default split) or a number in (0, 1], as scvi-tools; other values raise a `ValueError` (see below) | only None (no validation cells) |
| `train(validation_size, shuffle_set_split, load_sparse_tensor, datasplitter_kwargs, plan_config, datamodule, trainer_config)` | only their defaults (others raise), and `datasplitter_kwargs={}`; other trainer keywords raise | the same |
| PIANO's own `train()` keywords | `checkpoint_dir`, `checkpoint_epochs` (files only when given), `show_minibatch_progress`, `shuffle` (True; `exact=True` needs it), `drop_last` (default False) | the same; `drop_last` default True |
| `get_latent_representation(adata, indices, give_mean, mc_samples, batch_size)` | yes; `mc_samples` averages that many posterior draws with `give_mean=False` (0, the default, lets `give_mean` decide; scvi-tools' `mc_samples` is for its log-normal latent and ignored for the normal one, but here `give_mean=True` with `mc_samples` raises a `ValueError`); `return_dist` only False, `dataloader` only None | the same |
| `history`, `is_trained`, `adata`, `device`, `train_indices`, `validation_indices` | yes | yes; `history`, `train_indices` and `validation_indices` are None |
| `var_names` (the model's genes, in order) | yes | yes |
| `module` (the torch network, live) | yes | yes |
| `best_epoch` (PIANO extension) | the epoch of `model_best.pt` (None without `checkpoint_epochs`) | the epoch of the final weights |
| `settings` (PIANO extension: the model's settings, read-only, by their field names, as saves store them) | yes | yes; batch as the first categorical covariate key |
| `get_latent_representation(memory_mode=...)`, `get_counterfactual(memory_mode=...)` (PIANO extension: where this call reads its cells from; None, the default, is the model's memory mode; GPU modes fall back to CPU ones without a GPU, with a warning) | yes (latents) | yes |
| `load_weights(path)` (PIANO extension: a weights file of training's `checkpoint_dir`, or `torch.save(model.module.state_dict(), path)`) | yes | yes |
| `save`, `load` | yes (see below); folders saved by scvi-tools raise | the same |
| `get_normalized_expression` | not yet | raises, pointing to `get_counterfactual` |
| `get_counterfactual` (PIANO's own) | no | batch-corrected or counterfactual expected counts |
| other methods (e.g. `differential_expression`, `get_elbo`, `to_device`) | not available | not available |

To get scvi-tools' own results, pass scvi-tools' network and keep its other defaults: `piano.model.SCVI(adata, ..., n_layers=1, n_hidden=128, n_latent=10, exact=True)` with the same `piano.settings.seed` and `train()` arguments as the scvi-tools run gives bit-identical results, and without `exact=True` equivalent ones.

### Behavioral differences:
- Nothing is written into the AnnData: there is no `setup_anndata`, and the constructor, `train()` and `load()` add no fields to it. `model.adata` is the AnnData as given. A list of AnnDatas with the same genes in the same order also works (not with `exact=True`).
- Gene selection: the model classes, like scvi-tools, train on all genes they are given. `piano.highly_variable_genes` replaces `scanpy.pp.highly_variable_genes` on raw counts for the 'seurat_v3' and 'seurat_v3_paper' flavors (others raise): it takes scanpy's arguments for them (`n_top_genes`, `layer`, `batch_key`, `span`, `subset`, `inplace`, `check_values`), writes the same columns and `uns['hvg']`, and also takes several AnnDatas, or backed ones. The Composer's own gene selection arguments (`n_top_genes`, `geneset_path`, `hvg_batch_key`, `flavor`) were removed: passing any raises a `ValueError`; call `piano.highly_variable_genes` before creating the model.
- Seeding: `piano.settings.seed` (default 0) is read each time a model is created, and `random_seed=` overrides it. Unlike `scvi.settings.seed`, setting it seeds nothing at once, and creating or training a model leaves the global random generators of Python, numpy and torch as they were, and those of CUDA once CUDA is in use. Before CUDA has started, torch keeps the model's CUDA seed waiting and applies it when CUDA starts. A model's training randomness is fixed when it is created, so changing the seed afterwards does not change it. A second `train()` trains the model for more epochs, starting from the current weights, with a fresh optimizer and the KL warm-up started again, and extends `history`, as in scvi-tools, but starts again from the model's random state, so it is not bit-identical to scvi-tools' second call, even with `exact=True`.
- Notes: `train()` prints only its epoch lines, and the inference methods print nothing. The command-line scripts also print piano's notes, such as the device and settings line, compilation, early stopping, the best epoch and saved files.
- Category encoding: by default, the categories of `batch_key` and `categorical_covariate_keys` are numbered in the order of their labels sorted as text, counting only labels that cells have; with `exact=True` they are numbered as scvi-tools does, in pandas' category order. Cells with the value 'Unknown' (this exact string, case-sensitive) or a missing value have no label: their covariate is all zeros (scvi-tools treats 'Unknown' as a category), with a warning for missing values; `exact=True` needs a label for every cell. Cells of a category not seen in training are encoded the same way in `get_latent_representation`, with a warning.
- Early stopping in `piano.model.PIANO`: with the same `train()` call, PIANO's early stopping watches a training loss (it holds no cells out for validation), `early_stopping_monitor`: 'unweighted_loss_train' by default (the unweighted sum of the reconstruction, KL and adversary losses, the epoch line's Ref), or 'train_loss' (Total, the loss trained on), 'reconstruction_loss_train' (Nll), 'kl_local_train' (Kld) or 'weighted_elbo_train' (Elbo, KL-weighted, without the adversary); the names follow scvi-tools' history keys where the quantity is the same, but scvi-tools' own early stopping takes only validation metrics. It stops after patience 5 (`patience=5`) epochs whose loss falls by less than min_delta 1.0 (`min_delta=1.0`) since the last improvement. Pass `patience` and `min_delta` (or scvi-tools' `early_stopping_patience` and `early_stopping_min_delta`) to change them; min_delta is in the monitored loss's units, so set it for the loss chosen. PIANO also drops the last incomplete minibatch of each epoch, so data with fewer cells than `batch_size` raise a `ValueError` unless `train(drop_last=False)`.
- Training split: `piano.model.SCVI.train(train_size=...)` takes None (scvi-tools' default split) or a number in (0, 1], and keeps as many cells for training as scvi-tools does. `piano.model.SCVI` is stricter: 0, booleans and strings raise a `ValueError` (scvi-tools reads 0 and False as None, True as 1.0 and '0.8' as 0.8); an explicit fraction whose split leaves a last training minibatch of 1 cell also raises one, before training starts (scvi-tools fails in its first training step). `train_size=1.0` leaves no validation cells, so with `early_stopping=True` or `checkpoint_epochs` it raises a `ValueError`. `validation_size` takes only None: the cells not used for training validate. `piano.model.PIANO` has no split: it trains on all cells, so its `train_size` takes only None.
- Final weights: `piano.model.PIANO` ends every `train()` on the weights of its epoch with the lowest value of the monitored training loss (`early_stopping_monitor`), with or without early stopping, which can be an earlier epoch than the last; `piano.model.SCVI`, like scvi-tools, keeps the last epoch's weights.
- Before training, `get_latent_representation()` works from the initial weights (scvi-tools refuses an untrained model). `give_mean=False` returns one draw from each cell's posterior, from torch's global generator.
- Devices: the model stays on the CPU until `train()`. `accelerator='auto'` without a GPU uses the CPU with a warning, and `accelerator='gpu'` without one raises a `ValueError`. An integer `devices` is a number of devices, as in scvi-tools: only 1 is supported; pick a GPU with `devices=[i]`. A device chosen in `train()` with `accelerator` or `devices` sticks: later `train()` calls that leave both at 'auto' train with the same accelerator and devices (scvi-tools uses the default device on every call). Without a choice, each call trains on the default device. A call that raises keeps the earlier choice. A save keeps no choice, but a device chosen with `load()`'s `accelerator` or `device` sticks in the same way.
- Files and output: no files are written unless `train(checkpoint_dir=...)` is given. Training prints one line per epoch to stdout instead of scvi-tools' progress bar: `Epoch n/N:` (counted from 1 in each `train()` call; fewer lines than N mean early stopping), the epoch's losses (`piano.model.SCVI`: the training loss, its reconstruction and KL parts, and the validation ELBO on epochs that score it, i.e. with early stopping or `checkpoint_epochs`; `piano.model.PIANO`: its total, ELBO, reconstruction, KL, adversary and unweighted losses), the KL (and adversary) weight and the epoch's time in seconds. `train(show_minibatch_progress=True)` adds a progress bar over each epoch's minibatches, on stderr, and `enable_progress_bar=False` turns off all training output.
- In memory, PIANO stores integer counts as 16-bit integers: counts above 65535 are clipped, with a warning.
- Saving and loading: `load` needs the model's genes in the same order (scvi-tools only warns), saving over an earlier save without `overwrite=True` writes a new folder beside it (scvi-tools raises), and folders saved by scvi-tools cannot be loaded yet; the full rules are under "Model classes (piano.model)" above.
- Errors: scvi-tools options PIANO does not have yet raise a `NotImplementedError` naming what to use, as do unknown `train()` keywords; unknown constructor or `get_latent_representation()` keywords raise a `TypeError`.
<!-- scvi-tools-migration:end -->

## Command line:
`python -m piano` and the example script run_piano_integration.py take the same flags (`--help` lists them):
```
python -m piano \
  --version 0.0_piano_integration \
  --adata_train_list /path/to/adata.h5ad \
  --outdir ../results \
  --categorical_covariate_keys your covariates here \
  --batch_key your_primary_hvg_batch_key_here \
  --umap_labels your umap labels here
```
You can add additional command line arguments using argparse or modifying directly in the script to customize the parameters used for training.
The scripts train through the model classes: `piano.model.PIANO` with `--mode piano` (the default) and `piano.model.SCVI` with `--mode scvi`, passing each flag to the class's constructor or `train()` keyword of the same name (`--lr`, `--weight_decay`, `--max_kld_weight`, `--min_kld_weight` and `--n_annealing_epochs` go to `plan_kwargs`). scvi-tools' names are accepted as alias flags (`--n_latent`, `--gene_likelihood`, `--max_kl_weight`, `--min_kl_weight`, `--n_epochs_kl_warmup`, `--early_stopping_patience`, `--early_stopping_min_delta`), passed on as the classes' aliases; giving both flags of one setting is a usage error, before any data are read. Settings not given take the scripts' own mode defaults, the Composer's (`--help` lists both modes; `--distribution` takes the class's, 'nb' in PIANO mode and 'zinb' in scVI mode); in scVI mode these differ from `piano.model.SCVI`'s: one inverse dispersion per gene and batch, minibatches of 512 cells and TF32 matrix products (FP32 with `--exact True`). In PIANO mode `--batch_key` is the model's first categorical covariate, as in `piano.model.PIANO` (also listing it in `--categorical_covariate_keys` is fine); PIANO-only flags (the adversary, `--parameterization`, `--stratify_column`, `--samples_per_class`) given away from their defaults in scVI mode are a usage error (`--parameterization` is compared in any case, and `--adversarial False`, which asks for no adversary, is allowed). Each epoch prints one line of losses, as the model classes' `train()` does, and piano's notes (the device and settings line, compilation, early stopping, the best epoch and saved files) print too; `--show_minibatch_progress True` adds a progress bar over each epoch's minibatches. Without a GPU, a GPU `--memory_mode` (the default 'GPU', or 'SparseGPU') falls back to its CPU counterpart, with one warning naming the `--memory_mode` to pass. The run folder, `<outdir>/piano/piano_v<version>/`, holds the trained model in `model/` (load it with the mode's class, e.g. `piano.model.PIANO.load(path, adata=adata)`), the Composer in `pianist.pkl` (for `Composer.load`; its `outdir` is the run's `checkpoints/` folder, so training it further writes to `checkpoints/checkpoints/`), the checkpoints in `checkpoints/`, and the latents, plots and benchmarking results.
Genes are selected by the scripts with `--n_top_genes` and `--geneset_path` (the model classes and the Composer train on all genes they are given): by default, 4096 highly variable genes are selected (with `--batch_key` as batches), or the whole gene set when `--geneset_path` is given; with `--geneset_path`, `--n_top_genes N` selects N highly variable genes ranked within the gene set, and `--n_top_genes -1` uses all genes of the first training file (or the whole gene set); every training file must have the selected genes.
`--mode scvi` trains in scVI mode (see "scVI mode" below), with the batch column given by `--batch_key` (then not listed in `--categorical_covariate_keys`), or all cells as one batch without `--batch_key`; `--scib_benchmarking` needs `--batch_key` in both modes; `--mode scvi --exact True` trains in exact scVI mode. `--plot_counterfactual` is not available in scVI mode. The scripts pass `--deterministic False` by default, so for exact runs on a GPU set `CUBLAS_WORKSPACE_CONFIG` as in the scvi-tools run you compare with (or pass `--deterministic True`). `--mode scvi --n_layers 1 --n_hidden 128 --latent_size 10 --batch_size 128 --distribution zinb --n_top_genes -1` matches scvi-tools' defaults (its ZINB likelihood, on the genes it is given) except the dispersion: the scripts keep one inverse dispersion per gene and batch (scvi-tools' `dispersion='gene-batch'`), where scvi-tools defaults to one per gene (the Composer's `dispersion='gene'`). Add `--exact True` (with one training file) for results bit-identical to scvi-tools run with `dispersion='gene-batch'`.
Gene selection: the scripts select genes as a pipeline step before training, in both modes: by default 4096 highly variable genes (Seurat v3 on the raw counts of all training files, with `--batch_key` as batches). The model classes and the Composer instead train on all genes they are given, in both modes, as scvi-tools does. Pass `--n_top_genes -1` to keep every gene, e.g. when the genes are already selected, for a targeted panel, or to reproduce scvi-tools; pass `--geneset_path` for a curated gene list, optionally with `--n_top_genes N` to select N highly variable genes within it.

## Advanced: the Composer (low-level API):
`piano.Composer` is the engine under the model classes: one object that holds the data, the model and the training settings of either mode (`mode='piano'` or `mode='scvi'`). It stays fully supported (nothing about it is deprecated), for settings the model classes do not take, such as `unlabeled`, and for existing scripts. Its arguments have the model classes' names (e.g. `latent_size`, `distribution`, `max_kld_weight`, `n_annealing_epochs`), of which scvi-tools' names (`n_latent`, `gene_likelihood`, `max_kl_weight`, `n_epochs_kl_warmup`) are the model classes' aliases; the rest of this section uses them; what it says about PIANO's training applies to `piano.model.PIANO` too. Unlike the model classes, the Composer writes checkpoint files to `outdir` (default './results/'; None writes none) and seeds the global random generators with `random_seed`.

PIANO is both an integration method and a generative model. Along with obtaining a latent space for scRNAseq raw counts data, PIANO is able to perform "batch" correction on the gene expression data itself. These can be obtained via the get_latent_representation() and get_counterfactual() functions. Moreover, the get_counterfactual() function also supports predicting how gene expression may be influenced by categorical and/or continuous covariates. The default functionality of the  get_counterfactual() function is to perform batch-correction by setting the covariates = "marginal", but specific combinations can be specified using a dictionary mapping covariates to their intended values (e.g., changing a categorical species covariate from mouse to human or changing a z-scored continuous covariate such as ag: {'species': 'Human', 'age': 1.5 }).

The most important integration parameters are the weights that dictate the strength of the integration. For adjusting the strength of batch correction, the min_adv_weight and max_adv_weight are available for fine-tuning when adversarial mode is set to True. Both default to 0.5, a constant adversary weight: a stronger adversary mixes batches more but can cost label-transfer accuracy in the largest cell types, and warming it up from 0 makes little difference. On small, balanced atlases a weight of 1 can do better, so raise it if your batches stay apart. The KL Divergence weight can similarly be adjusted with min_kld_weight and max_kld_weight; it is annealed linearly from min_kld_weight to max_kld_weight (default 1.0, as in scVI) over n_annealing_epochs (default 400, as in scVI, whatever max_epochs is; None also gives the default; pass n_annealing_epochs=max_epochs to anneal over the whole run) and then held at max_kld_weight, so training for fewer than 400 epochs ends below it (e.g. 0.25 after 100 epochs, and 0.125 after the default 50). With both left at their defaults and min_kld_weight 0, this is the same weight up to 200 epochs as the earlier default of 0.5 over 200 epochs, and longer runs keep raising it to 1.0; with a nonzero min_kld_weight, or with only one of the two changed from its default, the weights differ from before (e.g. n_annealing_epochs=max_epochs now anneals to 1.0, and an explicit max_kld_weight rises at half the earlier slope). Pass max_kld_weight=0.5, n_annealing_epochs=200 for the earlier schedule, holding the weight at 0.5 from epoch 200. The adversary weight, when min_adv_weight is below max_adv_weight, is warmed up over n_adv_annealing_epochs (default 200, likewise fixed; PIANO mode only). With the default posterior-mean latents, the KL weight changes the integration little up to 0.5, while a weight of 1 mixes batches markedly less. With latents drawn from the posterior, a higher KL weight gives much more batch correction but is more likely to over-correct, so a lower weight can still help if the latent space experiences over-correction, such as smaller, noisier datasets, or datasets with few genes (e.g., spatial transcriptomic atlases); these cases were not benchmarked. Alternatively, you can use stronger weights and perform a hierarchical integration, subsetting the data at each level of the integration to avoid losing biological conservation.

Training uses mini-batches of batch_size cells (default 512). Compared with smaller batches, 512 gives about the same integration and trains several times faster per epoch; much larger batches at the default learning rate can lose batch correction. With drop_last=True (default), a dataset with fewer cells per epoch than batch_size would have no full batch, so the Composer raises a ValueError when it is created: pass a smaller batch_size, or drop_last=False to train on one smaller batch.

The optimizer is AdamW with learning rate lr=2e-4, torch's eps 1e-8, and no weight decay (weight_decay=0). Compared with torch's default 1e-3, lr 2e-4 mapped cell types across modalities slightly better on a large atlas, while 1e-3 mixed batches more on a small, balanced one: try lr=1e-3 if your batches stay apart. The choice of optimizer (Adam or AdamW) and weight decay made little difference.

Training runs max_epochs=50 epochs by default, without early stopping. On a large atlas 20-50 epochs mapped cell types best, while on a small, balanced atlas the default mixed batches least of the lengths tried: train longer (e.g. max_epochs=200) or use lr=1e-3 when batches need more mixing.

dropout_rate (default 0.1) is the dropout of the encoder layers only, and decoder_dropout_rate that of the decoder layers (default 0, no dropout; None uses dropout_rate there too); the adversary has no dropout. More decoder dropout mixes batches less; it can raise label-transfer accuracy in the largest cell types, but not the average over cell types. On small, balanced atlases decoder_dropout_rate=0.1 can do slightly better.

Training and inference (train, get_latent_representation and get_counterfactual) use TF32 matmuls by default (matmul_precision='high'; 'highest' gives full FP32, and is the default in exact scVI mode). TF32 needs an Ampere or newer GPU and gives the same results as FP32 on the CPU. TF32 can train noticeably faster on GPUs when there are many genes, and changes the integration scores less than training with another seed does. The precision is set only while these methods run the model, and the caller's own setting (torch.set_float32_matmul_precision) is restored afterwards; since torch's setting is process-wide, other threads of the process see it during a call.

### The Composer step by step:
The Composer class provides an easy-to-use interface for performing data integration and generative modeling.
The PIANO pipeline works as follows:
1. First, the model hyperparameters are specified. The most important parameters are the model size, covariates, training epochs, and KL divergence weight. 
  - Select genes before passing the data (an AnnData or list of AnnDatas) to the Composer class, which takes no gene selection arguments and trains on all genes of the AnnDatas it is given, in both modes; several training AnnDatas must have the same genes in the same order (else a ValueError when the Composer is created). In two steps: `piano.highly_variable_genes(adatas, n_top_genes=4096, batch_key='batch', subset=True)`, then `pianist = piano.Composer(adatas, ...)`. Training on all genes of an AnnData that was not subset (e.g. a whole transcriptome) takes more memory and time. The Composer warns when it is created if a training AnnData has a boolean `var['highly_variable']` column with at least one False value (a mask that was not applied); a column of another dtype (e.g. strings) is not read as a mask and gives no warning. `piano.highly_variable_genes` computes ScanPy's "seurat_v3" and "seurat_v3_paper" flavors with the arguments and results of `scanpy.pp.highly_variable_genes` (e.g. `piano.highly_variable_genes(adata, n_top_genes=2000, batch_key='batch', layer='counts')`), and also takes a list of AnnDatas, in memory or backed: it selects genes jointly over multiple, separate AnnDatas without the need to concatenate the data into a single AnnData, which provides flexibility for larger datasets (see run_piano_integration.py for an example). For a curated gene list (a text file with one gene name per line), subset every AnnData to `genes = piano.read_gene_set_genes(adata.var_names, path)` with `adata = adata[:, genes].copy()`, or rank highly variable genes within it with `piano.highly_variable_genes(..., genes=genes)`. In backed mode (memory_mode='backed', AnnDatas read with `anndata.read_h5ad(path, backed='r')`), the Composer also takes a view of a backed AnnData that keeps every cell in order, such as the gene subset `adata[:, adata.var['highly_variable']]`, and reads only its genes from the file, for training and for queries (`piano.highly_variable_genes` also reads such a view from the file, in chunks; to annotate its var, call `piano.highly_variable_genes` with inplace=True on the full backed AnnData before taking the view, or use inplace=False); a view that drops, reorders or renames cells raises a ValueError, since cells are read by their position in the file: write such a subset to a new file, e.g. `adata = adata[cells].copy(filename='subset.h5ad')`, which returns it backed.
2. Next, an instance of the `Composer` class is initialized to hold all the parameters for the model and training. This "pianist" calls `.run_pipeline()`, which handles the following details:
  - The pianist uses `.initialize_features()` to encode the covariates and fix the training genes, all genes of the training AnnDatas. The pianist keeps its own AnnData for each training AnnData, with only X, obs and var (layers, obsm, obsp, varm and uns are dropped). In memory, an AnnData (not a view) shares its counts (adata.X) with the pianist instead of copying them, since counts can be very large: do not change adata.X in place while using the pianist. Pass copy_adata=True to the Composer for a full copy with no shared memory; views are always copied. Backed mode reads the counts from disk and is unaffected. If the raw counts are in a layer, e.g. `adata.layers['counts']` with normalized data in X, pass `layer='counts'` to the Composer: training and query AnnDatas then use that layer as their counts (shared or copied as X would be); backed mode reads X from disk and raises a ValueError with a layer.  
  - The pianist uses `.prepare_data()` to prepare the AnnDatasets for the data.  
  - The pianist uses `.prepare_model(**self.model_kwargs)` to prepare the `Etude` (PyTorch) model using the appropriate genes and covariates. It needs only `.initialize_features()`, not the prepared data, so `.get_latent_representation()` works right after it; `.train()` prepares the data if needed.  
  - The pianist uses `.train()` to train the `Etude` model.  
3. To retrieve the integrated latent representation on the data used for training, call `.get_latent_representation()`, which returns the cells of all training AnnDatas, in the order they were passed. You can also pass in an AnnData (that contains all of the genes used in the training data, in any order; extra genes are left out), which returns exactly its own cells. An AnnData missing some of the training genes (`.var_names`) raises a ValueError, in every memory mode.
4. To retrieve "batch-corrected" gene counts, call `.get_counterfactual()`, which uses the default argument of covariates='marginal'. To generate a probabilistic reconstruction, call `.get_counterfactual()` with covariates=None. To specify custom combinations of categorical or continuous covariates, you can also pass in a dictionary into the covariates argument, with the keys being the covariates and the respective value for each key as the desired value. These custom covariates are one-hot encoded if categorical or z-scored if continuous (using the training data as the distribution for z-scoring), with covariates that are not specified marginalized (averaged) across categories for categorical covariates or set to 0 (z-score) for continuous covariates.
   `.get_latent_representation()` and `.get_counterfactual()` both take a memory_mode argument (default: the Composer's memory mode). Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a warning, as for the Composer. A call in 'GPU' or 'SparseGPU' uses 0 DataLoader workers, with a warning if the Composer has num_workers > 0 (only creating a GPU or SparseGPU Composer with num_workers > 0 is an error).
5. Finally, we visualize the results by plotting the integrated UMAPs.  

### Relevant Classes:
#### AnnDataset:
Takes in an input AnnData object and creates a PyTorch Dataset. 
The counts matrix in .X is forced into non-sparse tensor.
Then, batch columns from .obs are integer-encoded if categorical and concatenated to the counts.

#### Etude:
The Etude class is a PyTorch module that implements a variational autoencoder (VAE).
The input to the encoder are the gene counts and batch columns, which are reconstructed by the decoder.
This model differs from the original VAE by also including sets of weights for each gene using a generalized linear model (GLM).
These weights mitigate the influence of batch effects, continuous or categorical keys in the latent space representation.
For these covariates, continous values are kept in one column, while categorical keys are one-hot encoded.
These batch keys are stored as augmented columns of the AnnDataset object used for training.

#### Composer:
This class handles the pipeline of training the model, saving or loading a trained model, and retrieving integrated latent spaces.  
Only load Composers (`Composer.load`) from files you trust: a pickle can run code when loaded. `Composer.load` refuses files holding classes that a Composer saved by `Composer.save` does not hold (pickle.UnpicklingError), but this is not a sandbox.  

The Composer's gene selection arguments n_top_genes, geneset_path, hvg_batch_key and flavor were removed in piano 0.3.0: passing any of them, even None, raises a ValueError when the Composer is created, saying how to select genes first (see above).  

Training settings can also be changed after creation, e.g. `pianist.configure_training(max_epochs=100, batch_size=256, device='cpu')` (see its docstring for the settings and rules): only the settings given change, they are checked as at creation together with the current ones, and a call that raises changes nothing. Setting an attribute (`pianist.max_epochs = 100`) is checked the same way; `mode`, `exact`, `batch_key` and `categorical_covariate_keys` are fixed at creation, and `model_kwargs` is read-only (set `n_hidden` and the other network attributes instead).  

The Composer class similarly supports training the Etude model over multiple adatas without the need to concatenate them.  
Shown below are the some of the recommended parameters with descriptions. Full parameters can be found in `utils/composer`.  
Other parameters that can be toggled include covariates, and number of layers, hidden nodes, and latent dimensions.  
`random_seed` also seeds the model's initial weights: `prepare_model()` forks torch's random generator, seeds it with `random_seed` to build the model, then restores the caller's state. So the same seed gives the same initial weights whatever was drawn before, and `prepare_model()` leaves the caller's torch random state unchanged (`Composer()` and `train()` still seed the global random generators with `random_seed`).  

```
# Training data
adata: Union[ad.AnnData | List[ad.AnnData]],

# Composer arguments
memory_mode: Literal['GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'] = 'GPU',  # Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a warning, also when a Composer saved in them is loaded
compile_model: bool | None = None,  # None: True (False in exact scVI mode). Compiles the training step with torch.compile on a CUDA GPU or the CPU; the CPU needs a C++ compiler (torch looks for $CXX, else g++, or clang++ on macOS), else a RuntimeError at creation: pass compile_model=False to train without compiling
categorical_covariate_keys=None,  # Each column holds one kind of value (number, str or bool), apart from missing values and the unlabeled value, else a ValueError; int mixed with float warns; a column with no labeled values (only missing values or the unlabeled value) in any training AnnData is a ValueError
continuous_covariate_keys=None,
unlabeled: str = 'Unknown',  # Cells with this value, or a missing value (NaN, None, pd.NA), in a categorical covariate have no label: their covariate values are all zeros; missing values warn once per column, at Composer creation and in get_latent_representation and get_counterfactual; a missing value given as a counterfactual categorical covariate raises (pass this value instead)

# Mode (see "scVI mode" below)
mode: Literal['piano', 'scvi'] = 'piano',
batch_key: str = None,  # scVI mode only: the batch column (None: all cells are one batch, as in scvi-tools)
exact: bool = False,  # scVI mode only: train bit-identically to scvi-tools (see "Exact scVI mode" below)

# Model kwargs (settings left as None take their mode's default: PIANO's, then scVI's)
## Architecture: 3 x 256 with 32 latent dimensions in both modes; for larger datasets such as whole-brain
## integrations, n_layers=4, n_hidden=512 is recommended
n_hidden: int = None,  # 256; scVI mode: 256 too (scvi-tools: 128)
n_layers: int = None,  # 3; scVI mode: 3 too (scvi-tools: 1)
latent_size: int = None,  # 32; scVI mode: 32 too (scvi-tools: 10)
## Training mode
adversarial: bool = None,  # True; scVI: False
## Hyperparameters
dropout_rate: float = 0.1,         # Encoder layers only (the adversary has no dropout), as scvi-tools' dropout_rate
decoder_dropout_rate: float | None = 0.0,  # Decoder layers; None: same as dropout_rate
batchnorm_eps: float | None = None,       # PIANO: 1e-5 (torch's default); scVI: 1e-3 (scvi-tools')
batchnorm_momentum: float | None = None,  # PIANO: 0.1 (torch's default); scVI: 0.01 (scvi-tools')
epsilon: float | None = None,             # PIANO: 1e-5, the posterior standard deviation's floor; scVI: 1e-4, added to the posterior variance
## Distribution
distribution: Literal['nb', 'zinb'] = 'nb',
dispersion: Literal['gene-batch', 'gene'] = 'gene-batch',  # scVI mode only: 'gene-batch' or 'gene' (scvi-tools' default)

# Training
max_epochs: int = None,  # 50, which ends at KL weight 0.125; scVI: 400 up to 20,000 cells, then fewer in proportion
## Beta annealing
batch_size: int = None,  # 512 cells per training mini-batch, also in scVI mode (with fewer cells per epoch, lower it or set drop_last=False)
min_kld_weight: float = 0.00,
max_kld_weight: float = None,  # 1.0, annealed linearly from min_kld_weight over n_annealing_epochs, then held; scVI: 1.0 too
min_adv_weight: float = 0.50,  # Equal to max_adv_weight: a constant adversary weight, no warm-up
max_adv_weight: float = 0.50,
n_annealing_epochs: int = None,  # 400 (KL weight only), fixed so training longer or shorter keeps the schedule; scVI: 400 too
n_adv_annealing_epochs: int = None,  # 200, the adversary's warm-up from min_adv_weight to max_adv_weight, fixed likewise; scVI mode has no adversary: None only
## Hyperparameters
lr: float = None,  # 2e-4 (see above for when to try 1e-3); scVI: 1e-3
weight_decay: float = None,  # 0.0; scVI: 1e-6
shuffle: bool = True,
drop_last: bool = None,  # True; scVI: False
num_workers: int = 0,  # must be 0 for GPU and SparseGPU memory modes
## Early stopping
early_stopping: bool = None,  # False: train all max_epochs (True stops after patience epochs without min_delta gain); scVI: False
min_delta: float = None,  # 1.0; scVI: 0.0
patience: int = None,  # 5; scVI: 45
## Checkpoints
save_initial_weights: bool = False,
checkpoint_every_n_epochs = None,
checkpoint_epochs: list[int] | None = None,  # e.g. [50, 100]: save the weights after exactly these numbers of epochs (see Checkpoints below)
## Precision
matmul_precision: Literal['highest', 'high'] | None = None,  # 'high' in both modes ('highest' in exact scVI mode). Any case; TF32 ('high') or FP32 ('highest') matmuls during train and inference, restoring the caller's setting afterwards (process-wide while a call runs)

# Reproducibility
deterministic: bool | None = True,  # None: same as False
random_seed: int | None = 0,  # None: no seeding; results depend on the caller's random state

# Output
run_name: str = 'piano_integration',
outdir: str | None = './results/',  # None: no files at all (see Checkpoints below)
```

#### Checkpoints
Training writes its weights to `<outdir>/checkpoints/`. With `outdir=None` it writes no files at all: the trained weights and `var_names` stay in the Composer (save it with `pianist.save(path)`), and `save_initial_weights`, `checkpoint_every_n_epochs` and `checkpoint_epochs` raise a ValueError when the Composer is created. `model_checkpoint.pt` is the final model: the best epoch by the early stopping metric in PIANO mode, the last epoch in scVI mode. `model_last.pt` always holds the last epoch trained (the epoch early stopping stopped at, if it did), which in PIANO mode can differ from the final model. With `checkpoint_epochs=[50, 100]` (command line: `--checkpoint_epochs 50 100`), the weights after exactly 50 and 100 trained epochs are saved to `model_epochs=50.pt` and `model_epochs=100.pt` (values from 1 to `max_epochs`; `max_epochs` itself saves the last epoch's weights, the same as `model_last.pt`), and the best epoch's to `model_best.pt`, with its number of epochs in `pianist.best_epoch`: in PIANO mode the final model's epoch, in scVI mode the epoch with the lowest validation ELBO, which is then scored every epoch (without changing training). The checkpoints do not change training, and `model_epochs=N.pt` gives the model of an N-epoch run with the same settings and seed, KL annealing schedule included. The KL weight warms up over `n_annealing_epochs` (by default a fixed 400 epochs in both modes, whatever `max_epochs` is), so checkpoints before then are taken while it is still rising. A listed epoch that training does not reach (early stopping stopped before it) is not saved, with a warning. In scVI mode, if the validation ELBO is not finite in any epoch, `model_best.pt` is not saved (with a warning) and `best_epoch` stays None. Load any of them with `pianist.load_model(path)`. They hold the weights only: calling `pianist.train()` after loading one trains for more epochs, starting from those weights, as a fine-tune, which starts the KL warm-up and the optimizer again; resuming training exactly where it stopped (optimizer, epoch count, random state) is not supported yet.

To train a finished run for more epochs, use a new `outdir` (also settable with `pianist.configure_training(outdir=...)`): the file names are fixed and epochs are counted from 1 again, so training into the same folder overwrites `model_last.pt`, `model_checkpoint.pt` and any `model_epochs=N.pt` it reaches.
```python
pianist = Composer(adata, ..., max_epochs=50, outdir='./results_more_epochs/')  # The same settings as the first run
pianist.initialize_features()
pianist.prepare_data()
pianist.prepare_model(**pianist.model_kwargs)
pianist.load_model('./results/checkpoints/model_last.pt')  # Or model_epochs=200.pt
pianist.train()  # 50 more epochs, from the loaded weights
```
The model classes do the same with `load_weights`, which checks that the file fits the model (and its genes, against the `var_names.csv` beside it):
```python
model = piano.model.PIANO(adata, ...)  # The same settings and genes as the first run
model.load_weights('./results/checkpoints/model_last.pt')  # Or model_epochs=200.pt
model.train(max_epochs=50, checkpoint_dir='./results_more_epochs/')  # 50 more epochs, from the loaded weights
```

#### scVI mode
`Composer(adata, mode='scvi', batch_key='batch', categorical_covariate_keys=[...])` trains the model of scvi-tools 1.4.2's `scvi.model.SCVI` (NB likelihood by default, or ZINB with `distribution='zinb'`, as scVI's `gene_likelihood`; one inverse dispersion per gene and batch, or with `dispersion='gene'` one per gene shared by all batches, as scVI's `dispersion`, whose default is 'gene' where the Composer's stays 'gene-batch'; the batch and other categorical covariates fed to every decoder layer, continuous covariates (`continuous_covariate_keys`, raw values as scVI uses them, e.g. the number of genes expressed per cell) appended to the latent at the decoder's input) with scVI's training: Adam with its large epsilon, the mean loss over cells, a KL weight that rises once per epoch over 400 epochs, 90% of the cells for training and 10% for validation (`train_size`), early stopping on the validation ELBO when `early_stopping=True` (off by default, as in scVI), and the last epoch's weights. Without `batch_key`, all cells are one batch, as in scvi-tools when `setup_anndata` gets no `batch_key`, and nothing is added to the AnnData. Settings left as None take scVI's defaults, listed above, and users may override them. They differ from scvi-tools' in three ways, for speed and a larger network with equivalent results: PIANO mode's network of 3 hidden layers of 256 units and 32 latent dimensions instead of scvi-tools' 1 x 128 with 10, which is rarely used as is (pass n_layers=1, n_hidden=128, latent_size=10 for scvi-tools' own; n_layers=4, n_hidden=512 is recommended for larger datasets such as whole-brain integrations); batch_size 512 instead of 128; and TF32 matmuls instead of FP32 (matmul_precision='highest' for FP32). dropout_rate is the encoder's dropout, as in scvi-tools. It runs on PIANO's faster path (data on the GPU, compiled training step) and aims for results equivalent to scvi-tools', not identical numbers. PIANO's own code computes the model; scvi-tools is not needed (it is only used by the tests, as a reference).

`pianist.history` holds each epoch's metrics after training, computed and named as scvi-tools' `model.history_` (`train_loss`, `elbo_train`, `reconstruction_loss_train`, `kl_local_train`, `kl_global_train`, and the same `_validation` metrics when the validation cells are scored: with early stopping, or with `checkpoint_epochs`): a dict of per-epoch lists of floats. Early stopping follows scvi-tools': an epoch improves when its validation ELBO plus `min_delta` is below the best so far (in float32), training stops after `patience` epochs without improvement or at once on a validation ELBO that is not finite.

#### Exact scVI mode
`Composer(adata, mode='scvi', exact=True, batch_key='batch', ...)` trains bit-identically to scvi-tools 1.4.2: given the same AnnData, settings and seed as `scvi.settings.seed = random_seed`, `scvi.model.SCVI.setup_anndata(adata, batch_key=..., categorical_covariate_keys=..., continuous_covariate_keys=...)`, `scvi.model.SCVI(adata, n_hidden=..., n_latent=latent_size, n_layers=..., dropout_rate=..., dispersion=dispersion, gene_likelihood=distribution)` and `.train(max_epochs=..., batch_size=..., early_stopping=..., ...)`, it gives the same trained weights, the same metrics in every epoch (`pianist.history` and `model.history_`; with `checkpoint_epochs` but no early stopping, `history` also holds validation metrics, which scvi-tools does not compute), the same early-stopping epoch and the same latent representation (`get_latent_representation()`, the posterior mean), to the last bit. Pass scvi-tools' settings explicitly where scVI mode's defaults differ (e.g. `n_layers=1, n_hidden=128, latent_size=10, batch_size=128` for scvi-tools' defaults). It replicates scvi-tools' random draws (the same initial weights, split, shuffling, dropout and posterior samples, in the same order) and its order of float operations, in every memory mode. It is slower than scVI mode's default path: the training step is not compiled (`compile_model` defaults to False; True raises), matmuls run in FP32 (`matmul_precision` defaults to 'highest'; 'high' raises), and `get_latent_representation` uses scvi-tools' minibatches of 128 cells unless given another `batch_size` (which may not be bit-identical).

Exact scVI mode needs one training AnnData (concatenate several first), a `random_seed` (scvi-tools' seed: an integer from 0 to 2**32 - 1), `shuffle=True`, and a label for every cell in `batch_key` (if given) and `categorical_covariate_keys` (no missing values, no unlabeled value); otherwise the Composer raises when it is created. Categories are numbered as scvi-tools does, in pandas' category order (a pandas Categorical keeps its order and its categories without cells; other columns are sorted by value). Training restores the random state after `prepare_model()` built the model (seeded with `random_seed`) and leaves the caller's random state unchanged; it runs with scvi-tools' cuDNN settings (`deterministic` has no effect on training), restored afterwards. Exactness holds for one `train()` after `prepare_model()`: a second call starts again from the same random state, where scvi-tools' would continue its stream. Bit-identity also needs the same torch version, device type (CPU, or the same GPU model with the same CUDA libraries), number of CPU threads and `CUBLAS_WORKSPACE_CONFIG` in both runs (with `deterministic=True`, the default, PIANO sets `CUBLAS_WORKSPACE_CONFIG=':4096:8'` when the Composer is created, unless it is set already: set the same in the scvi-tools run, or pass `deterministic=False`), counts below 65536 (PIANO stores integer counts as uint16 and clips larger ones, with a warning), and a finite training loss (PIANO stops with an error where scvi-tools would go on).

A `dispersion` other than 'gene-batch' raises in PIANO mode, whose model has its own. Settings that cannot apply in scVI mode raise when the Composer is created: adversarial training, parameterization, sparse continuous covariates, stratified sampling, and settings without a counterpart in scVI unless left at their default: the adversarial weights and decoder_dropout_rate (scVI's decoder has no dropout layers; ZINB's "dropout" is the zero-inflation probability, a separate output head). `get_counterfactual` is not available in scVI mode yet. As in PIANO mode, cells with the unlabeled value get zeros for that covariate (scVI would treat it as a category).

## Contact:
nw8333 at princeton dot edu
