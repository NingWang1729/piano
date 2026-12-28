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

[Model defaults](defaults.md) shows the defaults of both classes and of scvi-tools, side by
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

Pass all training options after `max_epochs` by name, for example `model.train(20, batch_size=128)`.
Omit `early_stopping_monitor` or pass `'auto'` to use the model default on each call. Explicit `None` is invalid.

When upgrading to 0.4.0, remove these keywords even if you passed their defaults.

- `SCVI(...)` ignored `labels_key`. Remove it along with `size_factor_key`, `use_observed_lib_size`, and
  `latent_distribution`. SCVI uses observed library sizes and a normal latent distribution.
- From `train()`, remove `validation_size`, `shuffle_set_split`, `load_sparse_tensor`, `datasplitter_kwargs`
  (including `{}`), `plan_config`, `datamodule`, and `trainer_config`.
- From `get_latent_representation()`, remove `return_dist` and `dataloader`.

In the table, “raises” means `NotImplementedError` unless specified otherwise.

| scvi-tools | `piano.model.SCVI` | `piano.model.PIANO` |
|---|---|---|
| `setup_anndata(layer, batch_key, categorical_covariate_keys, continuous_covariate_keys)` | constructor keywords | constructor keywords; the batch is one of `categorical_covariate_keys` (`batch_key` becomes the first) |
| `n_hidden`, `n_latent`, `n_layers`, `dropout_rate` | yes | the same |
| `dispersion` | 'gene' (default) or 'gene-batch'; 'gene-label' and 'gene-cell' raise | `ValueError` (use `piano.model.SCVI`) |
| `gene_likelihood` | 'zinb' (default) or 'nb', in any case; 'poisson' and 'normal' raise | the same, with 'nb' the default |
| PIANO's own keywords | `exact`, `copy_adata`, `batchnorm_eps`, `batchnorm_momentum`, `epsilon`, `memory_mode`, `num_workers`, `compile_model`, `matmul_precision`, `deterministic`, `random_seed` | the same but `exact`, plus `decoder_dropout_rate`, `layer_norm`, `input_dropout_rate`, `panel_dropout_rate`, `count_thinning`, `adversarial`, `parameterization`, `sparse_continuous_covariate_keys`, `stratify_column`, `samples_per_class` |
| `train(max_epochs, batch_size, early_stopping)` | yes | yes (PIANO's defaults) |
| `train(accelerator, devices)` | 'auto', 'gpu', 'cuda' or 'cpu', in any case ('tpu', 'mps' and 'hpu' raise); one device: 'auto', 1 or `[i]` (several raise) | the same |
| `train(plan_kwargs=...)` | `lr`, `weight_decay` and the KL weights (note 1); other keys raise | the same, plus the adversary's `min_adv_weight`, `max_adv_weight`, `n_adv_annealing_epochs` |
| `train(early_stopping_patience, early_stopping_min_delta, early_stopping_monitor, enable_progress_bar)` | yes; the monitor defaults to 'elbo_validation' | yes; the monitor one of PIANO's training losses (note 2) |
| `train(train_size)` | None (scvi-tools' default split) or a number in (0, 1] (note 3) | only None (no validation cells) |
| PIANO's own `train()` keywords | `checkpoint_dir`, `checkpoint_epochs` (files only when given), `show_minibatch_progress`, `shuffle` (True; `exact=True` needs it), `drop_last` (default False) | the same; `drop_last` default True |
| `get_latent_representation(adata, indices, *, mc_samples, batch_size)` | yes (note 4) | the same |
| `history`, `is_trained`, `adata`, `device`, `train_indices`, `validation_indices` | yes | yes; `history`, `train_indices` and `validation_indices` are None |
| `var_names` (the model's genes, in order) | yes | yes |
| `module` (the torch network, live) | yes | yes |
| `best_epoch` (PIANO extension) | the epoch of `model_best.pt` (None without `checkpoint_epochs`) | the epoch of the final weights |
| `settings` (PIANO extension: the model's settings, read-only, by piano's names, as saves store them) | yes | yes; batch as the first categorical covariate key |
| `get_latent_representation(memory_mode=...)`, `get_counterfactuals(memory_mode=...)` (PIANO extension, note 5) | yes (latents) | yes |
| `load_weights(path, accelerator, device)` (PIANO extension, note 6) | yes | yes |
| `save`, `load` | yes; folders saved by scvi-tools raise | the same |
| `get_normalized_expression` | unavailable | use `get_counterfactuals()` for marginal expected counts |
| `get_counterfactuals` (PIANO's own) | no | batch-corrected or counterfactual expected counts |
| other methods (e.g. `differential_expression`, `get_elbo`, `to_device`) | not available | not available |

Notes:

1. The KL weights are `max_kld_weight`, `min_kld_weight`, and `n_annealing_epochs`. scvi-tools' names for them,
   `max_kl_weight`, `min_kl_weight`, and `n_epochs_kl_warmup`, work too. See the aliases in
   [Setting names and aliases](defaults.md#setting-names-and-aliases).
2. `train(patience, min_delta)` are piano's names for scvi-tools' `early_stopping_patience` and
   `early_stopping_min_delta`. PIANO's monitors are listed in
   [Early stopping and final weights](usage.md#early-stopping-and-final-weights).
3. Other values raise a `ValueError`. See [Training split (SCVI)](usage.md#training-split-scvi).
4. Pass options after `adata` and `indices` by keyword. Omit `give_mean=True` for posterior means.
   Replace `give_mean=False` with `mc_samples=1` for one draw per cell. A larger integer averages draws.
   Unlike scvi-tools, piano applies `mc_samples` to normal latents.
5. This `memory_mode` says where the call reads its cells from. None, the default, means the model's memory mode.
   Without a GPU, GPU modes fall back to CPU ones, with a warning.
6. A weights file from training's `checkpoint_dir`, or a file saved with `torch.save(model.module.state_dict(), path)`.
   As in `load()`, `accelerator` and `device` choose the model's device, which by default is a GPU if there is one.

Unknown keywords in the constructor, `train()`, or `get_latent_representation()` raise `TypeError`.
Unsupported keys in `plan_kwargs` raise `NotImplementedError`.
Arguments are checked when you give them. A value of the wrong type, or out of its range, raises a `ValueError` that
names the argument.

## Behavioral differences

Each difference is given in short here. The linked sections of the usage guide give the details.

- AnnData: nothing is written into it. There is no `setup_anndata`, and the constructor, `train()`, and `load()` add no
  fields. `model.adata` is the AnnData as given. A list of AnnDatas with the same genes in the same order also works,
  but not with `exact=True`.
- Seeding: unlike `scvi.settings.seed`, setting `piano.settings.seed` seeds nothing at once. It is read each time a
  model is created, and models leave the global random generators as they were. Before CUDA has started, torch keeps
  the model's CUDA seed waiting, and applies it when CUDA starts. See [Reproducibility](usage.md#reproducibility).
- A second `train()` trains on from the current weights, as in scvi-tools. But it starts again from the model's
  random state, so it is not bit-identical to scvi-tools' second call, even with `exact=True`. See
  [Training again](usage.md#training-again).
- Notes: `train()` prints only its epoch lines, and the inference methods print nothing. `python -m piano` also prints
  piano's notes, such as the device and settings line, compilation, early stopping, the best epoch, and saved files.
- Category encoding: categories are numbered in the order of their labels sorted as text. With `exact=True`, they are
  numbered as scvi-tools numbers them. Cells with the value 'Unknown' or a missing value have no label, and their
  covariate is all zeros. scvi-tools, in contrast, treats 'Unknown' as a category. See
  [Covariates](usage.md#covariates).
- Early stopping in `piano.model.PIANO`: with the same `train()` call, it watches a training loss, since it holds no
  cells out for validation. The monitor names follow scvi-tools' history keys where the quantity is the same. But
  scvi-tools' own early stopping takes only validation metrics. See
  [Early stopping and final weights](usage.md#early-stopping-and-final-weights).
- Minibatches: `piano.model.PIANO` drops the last incomplete minibatch of each epoch. So data with fewer cells than
  `batch_size` raise a `ValueError`, unless you pass `train(drop_last=False)`. See
  [Minibatches and optimizer](usage.md#minibatches-and-optimizer).
- Training split: `piano.model.SCVI` is stricter than scvi-tools about `train_size`. A value of 0, a boolean, or a
  string raises an error, and so does a split that leaves a last training minibatch of 1 cell. `piano.model.PIANO`
  has no split. See [Training split (SCVI)](usage.md#training-split-scvi).
- Final weights: `piano.model.PIANO` ends every `train()` on the weights of the epoch with the lowest monitored
  training loss, which can be an earlier epoch than the last. `piano.model.SCVI`, like scvi-tools, keeps the last
  epoch's weights. See [Early stopping and final weights](usage.md#early-stopping-and-final-weights).
- Before training, `get_latent_representation()` works from the initial weights. scvi-tools refuses an untrained
  model.
- Devices: a device chosen in `train()` sticks for later `train()` calls that leave `accelerator` and `devices` at
  'auto'. scvi-tools uses the default device on every call. See [Devices](usage.md#devices).
- Files and output: training writes no files unless you give `train(checkpoint_dir=...)`. It prints one line per
  epoch instead of scvi-tools' progress bar. See [Output](usage.md#output) and [Checkpoints](usage.md#checkpoints).
- History: `piano.model.SCVI`'s `history` holds scvi-tools' training metrics: `train_loss`, `elbo_train`,
  `reconstruction_loss_train`, `kl_local_train`, and `kl_global_train`. When validation is scored, it also holds the
  same five for the validation cells, e.g. `elbo_validation`. With `checkpoint_epochs` but no early stopping, the
  validation metrics are extra, since scvi-tools does not compute them.
- Counts: in memory, the model classes store integer counts as 16-bit integers. So counts above 65535 are clipped,
  with a warning. See [Counts](usage.md#counts).
- Saving and loading: `load` needs the model's genes in the same order, where scvi-tools only warns. Saving over an
  earlier save without `overwrite=True` writes a new folder beside it, where scvi-tools raises an error. Folders
  saved by scvi-tools cannot be loaded yet. See [Saving and loading](usage.md#saving-and-loading).

## Coming from scanpy

Like scvi-tools, the model classes train on all genes they are given, so select genes before you create the model.
`piano.pp.highly_variable_genes` replaces `scanpy.pp.highly_variable_genes` on raw counts, for the 'seurat_v3' and
'seurat_v3_paper' flavors. Other flavors raise an error.

- It takes scanpy's arguments for these flavors: `n_top_genes`, `layer`, `batch_key`, `span`, `subset`, `inplace`, and
  `check_values`. It writes the same columns and `uns['hvg']`.
- It also takes several AnnDatas, and selects genes jointly without concatenating them. It takes backed AnnDatas too.

## Coming from piano 0.2

piano 0.3.0 removes the `Composer`. The CHANGELOG's Removed entry for the Composer shows how its arguments, defaults,
and methods map to the model classes. See [CHANGELOG.md](../CHANGELOG.md).
