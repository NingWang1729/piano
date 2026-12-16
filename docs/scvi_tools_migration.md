# Moving from scvi-tools and scanpy

PIANO's model classes, `piano.model.PIANO` and `piano.model.SCVI`, follow the API of scvi-tools' `scvi.model`. This
page shows how to port a scvi-tools script and lists where the classes differ from scvi-tools.

## Three changes

To move a scvi-tools script to PIANO, you make three changes:

- `import scvi` becomes `import piano`.
- `scvi.settings.seed = 0` becomes `piano.settings.seed = 0`.
- PIANO has no `setup_anndata`, so its arguments move into the model's constructor. These are `layer`, `batch_key`,
  `categorical_covariate_keys`, and `continuous_covariate_keys`.

## The worked example

The examples below leave out their imports. Take this scvi-tools script:

```python
# scvi-tools
scvi.settings.seed = 0
scvi.model.SCVI.setup_anndata(adata, layer='counts', batch_key='batch')
model = scvi.model.SCVI(adata, n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```

To train PIANO's own model instead, change the class and pass the batch as a categorical covariate. This example also
renames the latent representation:

```python
# piano.model.PIANO
piano.settings.seed = 0
model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch'],
                          n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_PIANO'] = model.get_latent_representation()
```

Or keep scvi-tools' SCVI model, and let PIANO train it:

```python
# piano.model.SCVI
piano.settings.seed = 0
model = piano.model.SCVI(adata, layer='counts', batch_key='batch',
                         n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```

`piano.model.PIANO` treats every categorical covariate alike, the batch included, so the batch goes in
`categorical_covariate_keys`. PIANO also accepts `batch_key`, for scripts written for scVI, and makes it the first
categorical covariate.

## About `piano.model.SCVI`

`piano.model.SCVI` trains the model of scvi-tools 1.4.2's `scvi.model.SCVI`. As in scvi-tools:

- The batch and the other categorical covariates are fed to every decoder layer.
- Continuous covariates are appended to the latent at the decoder's input. They enter as raw values, as scVI uses
  them.
- Training uses Adam with its large epsilon and the mean loss over cells, and a KL weight that rises once per epoch.
- Training keeps the last epoch's weights.
- Without `batch_key`, all cells are one batch.

By default, with `exact=False`, it trains on PIANO's own path. The training step is compiled with torch.compile, and
on a GPU the training data are kept on the GPU. This aims for results equivalent to scvi-tools', not identical
numbers. PIANO's own code computes the model, so you don't need scvi-tools. PIANO's tests use it only as a reference.

Early stopping follows scvi-tools'. An epoch counts as an improvement when its validation ELBO plus
`early_stopping_min_delta` is below the best so far, compared in float32. Training stops after
`early_stopping_patience` epochs without improvement. It also stops at once on a validation ELBO that is not finite.

## Settings and defaults

[Settings and defaults](usage.md#settings-and-defaults) shows the defaults of both classes and of scvi-tools, side by
side. It also lists the scvi-tools names that the classes take as aliases.

## Exact mode

With `exact=True`, `piano.model.SCVI` gives results bit-identical to scvi-tools 1.4.2. Give it the same AnnData,
settings, and seed as the scvi-tools run, setting the seed with `piano.settings.seed` or `random_seed` in place of
`scvi.settings.seed`. You then get:

- the same initial and trained weights, and the same training and validation cells;
- the same metrics in every epoch of `history`;
- the same early-stopping epoch and the same latent representation, to the last bit.

With `checkpoint_epochs` but no early stopping, `history` also holds validation metrics, which scvi-tools does not
compute.

Exact mode replicates scvi-tools' random draws, in the same order: initial weights, split, shuffling, dropout, and
posterior samples. It also replicates scvi-tools' order of float operations, in every memory mode. It trains
uncompiled, so `compile_model=True` raises an error. It uses FP32 matrix products, so `matmul_precision='high'`
raises an error. `get_latent_representation` uses scvi-tools' minibatches of 128 cells, unless you give another
`batch_size`, which may not be bit-identical.

Exact mode needs:

- One training AnnData. Concatenate several first.
- A label for every cell in `batch_key` and `categorical_covariate_keys`, with no missing values and no 'Unknown'.
  Otherwise creating the model raises an error.
- Counts below 65536. PIANO stores integer counts as uint16, and clips larger ones with a warning.
- A finite training loss. PIANO stops with an error where scvi-tools would go on.
- The same torch version, device type, number of CPU threads, and `CUBLAS_WORKSPACE_CONFIG` in both runs. The device
  type is the CPU, or the same GPU model with the same CUDA libraries.

With `deterministic=True`, `train()` sets `CUBLAS_WORKSPACE_CONFIG=':4096:8'` unless it is set already. Set the same
in the scvi-tools run.

Categories are numbered as scvi-tools does, in pandas' category order. A pandas Categorical keeps its order and its
categories without cells. Other columns are sorted by value.

Training starts from the random state of building the model, and leaves the caller's random state unchanged. It uses
scvi-tools' cuDNN settings and restores the caller's afterwards. `deterministic` has no effect on training.
Exactness holds for the first `train()` only. A second call starts again from the same random state, whereas
scvi-tools would continue its random stream.

To get scvi-tools' own results, pass scvi-tools' network and keep its other defaults:
`piano.model.SCVI(adata, ..., n_layers=1, n_hidden=128, n_latent=10, exact=True)`. With the same `piano.settings.seed`
and `train()` arguments as the scvi-tools run, this gives bit-identical results. Without `exact=True`, it gives
equivalent ones.

## What the classes take

The table goes by scvi-tools argument or method. "Raises" means a `NotImplementedError` that names what to use, unless
stated otherwise. The docstrings of `SCVI` and `SCVI.train` list the supported arguments.

| scvi-tools | `piano.model.SCVI` | `piano.model.PIANO` |
|---|---|---|
| `setup_anndata(layer, batch_key, categorical_covariate_keys, continuous_covariate_keys)` | constructor keywords | constructor keywords; the batch is one of `categorical_covariate_keys` (`batch_key` becomes the first) |
| `labels_key` | accepted, no effect (warns) | not accepted |
| `size_factor_key` | only None (raises) | not accepted |
| `n_hidden`, `n_latent`, `n_layers`, `dropout_rate` | yes | the same |
| `dispersion` | 'gene' (default) or 'gene-batch'; 'gene-label' and 'gene-cell' raise | `ValueError` (use `piano.model.SCVI`) |
| `gene_likelihood` | 'zinb' (default) or 'nb', in any case; 'poisson' and 'normal' raise | the same, with 'nb' the default |
| `use_observed_lib_size`, `latent_distribution` | only True and 'normal' ('ln' raises) | not accepted |
| PIANO's own keywords | `exact`, `copy_adata`, `batchnorm_eps`, `batchnorm_momentum`, `epsilon`, `memory_mode`, `num_workers`, `compile_model`, `matmul_precision`, `deterministic`, `random_seed` | the same but `exact`, plus `decoder_dropout_rate`, `adversarial`, `parameterization`, `sparse_continuous_covariate_keys`, `stratify_column`, `samples_per_class` |
| `train(max_epochs, batch_size, early_stopping)` | yes | yes (PIANO's defaults) |
| `train(accelerator, devices)` | 'auto', 'gpu', 'cuda' or 'cpu', in any case ('tpu', 'mps' and 'hpu' raise); one device: 'auto', 1 or `[i]` (several raise) | the same |
| `train(plan_kwargs=...)` | `lr`, `weight_decay` and the KL weights (note 1); other keys raise | the same, plus the adversary's `min_adv_weight`, `max_adv_weight`, `n_adv_annealing_epochs` |
| `train(early_stopping_patience, early_stopping_min_delta, early_stopping_monitor, enable_progress_bar)` | yes; the monitor only 'elbo_validation' | yes; the monitor one of PIANO's training losses (note 2) |
| `train(train_size)` | None (scvi-tools' default split) or a number in (0, 1] (note 3) | only None (no validation cells) |
| `train(validation_size, shuffle_set_split, load_sparse_tensor, datasplitter_kwargs, plan_config, datamodule, trainer_config)` | only their defaults (others raise), and `datasplitter_kwargs={}`; other trainer keywords raise | the same |
| PIANO's own `train()` keywords | `checkpoint_dir`, `checkpoint_epochs` (files only when given), `show_minibatch_progress`, `shuffle` (True; `exact=True` needs it), `drop_last` (default False) | the same; `drop_last` default True |
| `get_latent_representation(adata, indices, give_mean, mc_samples, batch_size)` | yes (note 4); `return_dist` only False, `dataloader` only None | the same |
| `history`, `is_trained`, `adata`, `device`, `train_indices`, `validation_indices` | yes | yes; `history`, `train_indices` and `validation_indices` are None |
| `var_names` (the model's genes, in order) | yes | yes |
| `module` (the torch network, live) | yes | yes |
| `best_epoch` (PIANO extension) | the epoch of `model_best.pt` (None without `checkpoint_epochs`) | the epoch of the final weights |
| `settings` (PIANO extension: the model's settings, read-only, by piano's names, as saves store them) | yes | yes; batch as the first categorical covariate key |
| `get_latent_representation(memory_mode=...)`, `get_counterfactual(memory_mode=...)` (PIANO extension, note 5) | yes (latents) | yes |
| `load_weights(path)` (PIANO extension, note 6) | yes | yes |
| `save`, `load` | yes; folders saved by scvi-tools raise | the same |
| `get_normalized_expression` | not yet | raises, pointing to `get_counterfactual` |
| `get_counterfactual` (PIANO's own) | no | batch-corrected or counterfactual expected counts |
| other methods (e.g. `differential_expression`, `get_elbo`, `to_device`) | not available | not available |

Notes:

1. The KL weights are `max_kld_weight`, `min_kld_weight`, and `n_annealing_epochs`. scvi-tools' names for them,
   `max_kl_weight`, `min_kl_weight`, and `n_epochs_kl_warmup`, work too. See the aliases in
   [Settings and defaults](usage.md#settings-and-defaults).
2. `train(patience, min_delta)` are piano's names of scvi-tools' `early_stopping_patience` and
   `early_stopping_min_delta`; PIANO's monitors are under "Behavioral differences" below.
3. Other values raise a `ValueError` (see "Behavioral differences" below).
4. With `give_mean=False`, `mc_samples` averages that many posterior draws. Its default, 0, lets `give_mean` decide.
   scvi-tools' `mc_samples` is for its log-normal latent, and is ignored for the normal one. Here, though,
   `give_mean=True` with `mc_samples` raises a `ValueError`.
5. This `memory_mode` says where the call reads its cells from. None, the default, means the model's memory mode.
   Without a GPU, GPU modes fall back to CPU ones, with a warning.
6. A weights file from training's `checkpoint_dir`, or a file saved with `torch.save(model.module.state_dict(), path)`.

Errors: scvi-tools options that PIANO does not have yet raise a `NotImplementedError` that names what to use. So do
unknown `train()` keywords. Unknown constructor or `get_latent_representation()` keywords raise a `TypeError`.
Arguments are checked when you give them. A value of the wrong type, or out of its range, raises a `ValueError` that
names the argument.

## Behavioral differences

- Nothing is written into the AnnData: there is no `setup_anndata`, and the constructor, `train()`, and `load()` add no
  fields to it. `model.adata` is the AnnData as given. A list of AnnDatas with the same genes in the same order also
  works (not with `exact=True`).
- Seeding: `piano.settings.seed` (default 0) is read each time a model is created, and `random_seed=` overrides it.
  Unlike `scvi.settings.seed`, setting it seeds nothing at once, and creating or training a model leaves the global
  random generators of Python, numpy and torch as they were, and those of CUDA once CUDA is in use. Before CUDA has
  started, torch keeps the model's CUDA seed waiting and applies it when CUDA starts. A model's training randomness is
  fixed when it is created, so changing the seed afterwards does not change it. A second `train()` trains the model for
  more epochs, starting from the current weights, with a fresh optimizer and the KL warm-up started again, and extends
  `history`, as in scvi-tools, but starts again from the model's random state, so it is not bit-identical to
  scvi-tools' second call, even with `exact=True`.
- Notes: `train()` prints only its epoch lines, and the inference methods print nothing. `python -m piano` also prints
  piano's notes, such as the device and settings line, compilation, early stopping, the best epoch, and saved files.
- Category encoding: by default, the categories of `batch_key` and `categorical_covariate_keys` are numbered in the
  order of their labels sorted as text, counting only labels that cells have; with `exact=True` they are numbered as
  scvi-tools does, in pandas' category order. Cells with the value 'Unknown' (this exact string, case-sensitive) or a
  missing value have no label: their covariate is all zeros (scvi-tools treats 'Unknown' as a category), with a warning
  for missing values; `exact=True` needs a label for every cell. Cells of a category not seen in training are encoded
  the same way in `get_latent_representation`, with a warning.
- Early stopping in `piano.model.PIANO`: with the same `train()` call, PIANO's early stopping watches a training loss
  (it holds no cells out for validation), `early_stopping_monitor`: 'unweighted_loss_train' by default (the unweighted
  sum of the reconstruction, KL and adversary losses, the epoch line's Ref), or 'train_loss' (Total, the loss trained
  on), 'reconstruction_loss_train' (Nll), 'kl_local_train' (Kld) or 'weighted_elbo_train' (Elbo, KL-weighted, without
  the adversary). The names follow scvi-tools' history keys where the quantity is the same, but scvi-tools' own early
  stopping takes only validation metrics. It stops after `patience` epochs whose loss falls by less than `min_delta`
  since the last improvement (or scvi-tools' `early_stopping_patience` and `early_stopping_min_delta`); min_delta is in
  the monitored loss's units, so set it for the loss chosen. PIANO also drops the last incomplete minibatch of each
  epoch, so data with fewer cells than `batch_size` raise a `ValueError` unless `train(drop_last=False)`.
- Training split: `piano.model.SCVI.train(train_size=...)` takes None (scvi-tools' default split) or a number in
  (0, 1], and keeps as many cells for training as scvi-tools does. `piano.model.SCVI` is stricter: 0, booleans and
  strings raise a `ValueError` (scvi-tools reads 0 and False as None, True as 1.0 and '0.8' as 0.8); an explicit
  fraction whose split leaves a last training minibatch of 1 cell also raises one, before training starts (scvi-tools
  fails in its first training step). `train_size=1.0` leaves no validation cells, so with `early_stopping=True` or
  `checkpoint_epochs` it raises a `ValueError`. `validation_size` takes only None: the cells not used for training
  validate. `piano.model.PIANO` has no split: it trains on all cells, so its `train_size` takes only None.
- Final weights: `piano.model.PIANO` ends every `train()` on the weights of its epoch with the lowest value of the
  monitored training loss (`early_stopping_monitor`), with or without early stopping, which can be an earlier epoch
  than the last; `piano.model.SCVI`, like scvi-tools, keeps the last epoch's weights.
- Before training, `get_latent_representation()` works from the initial weights (scvi-tools refuses an untrained
  model). `give_mean=False` returns one draw from each cell's posterior, from torch's global generator.
- Devices: the model stays on the CPU until `train()`. `accelerator='auto'` without a GPU uses the CPU with a warning,
  and `accelerator='gpu'` without one raises a `ValueError`. An integer `devices` is a number of devices, as in
  scvi-tools: only 1 is supported; pick a GPU with `devices=[i]`. A device chosen in `train()` with `accelerator` or
  `devices` sticks: later `train()` calls that leave both at 'auto' train with the same accelerator and devices
  (scvi-tools uses the default device on every call). Without a choice, each call trains on the default device. A call
  that raises keeps the earlier choice. A save keeps no choice, but a device chosen with `load()`'s `accelerator` or
  `device` sticks in the same way.
- Files and output: no files are written unless `train(checkpoint_dir=...)` is given. Training prints one line per
  epoch to stdout instead of scvi-tools' progress bar: `Epoch n/N:` (counted from 1 in each `train()` call; fewer lines
  than N mean early stopping), the epoch's losses (`piano.model.SCVI`: the training loss, its reconstruction and KL
  parts, and the validation ELBO on epochs that score it, i.e. with early stopping or `checkpoint_epochs`;
  `piano.model.PIANO`: its total, ELBO, reconstruction, KL, adversary and unweighted losses), the KL (and adversary)
  weight and the epoch's time in seconds. `train(show_minibatch_progress=True)` adds a progress bar over each epoch's
  minibatches, on stderr, and `enable_progress_bar=False` turns off all training output.
- In memory, PIANO stores integer counts as 16-bit integers: counts above 65535 are clipped, with a warning.
- Saving and loading: `load` needs the model's genes in the same order (scvi-tools only warns), saving over an earlier
  save without `overwrite=True` writes a new folder beside it (scvi-tools raises), and folders saved by scvi-tools
  cannot be loaded yet; the full rules are in the README's
  [model classes section](../README.md#model-classes-pianomodel).

## Coming from scanpy

Like scvi-tools, the model classes train on all genes they are given, so select genes before you create the model.
`piano.highly_variable_genes` replaces `scanpy.pp.highly_variable_genes` on raw counts, for the 'seurat_v3' and
'seurat_v3_paper' flavors. Other flavors raise an error.

- It takes scanpy's arguments for these flavors: `n_top_genes`, `layer`, `batch_key`, `span`, `subset`, `inplace`, and
  `check_values`. It writes the same columns and `uns['hvg']`.
- It also takes several AnnDatas, and selects genes jointly without concatenating them. It takes backed AnnDatas too.

## Coming from piano 0.2

piano 0.3.0 removes the `Composer`. The CHANGELOG's Removed entry for the Composer shows how its arguments, defaults,
and methods map to the model classes. See [CHANGELOG.md](../CHANGELOG.md).
