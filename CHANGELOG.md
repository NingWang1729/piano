# Changelog

All notable changes to PIANO are listed here, newest first, in the style of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow the package version on PyPI.

## [Unreleased]

### Added

- Set `panel_dropout_rate` in PIANO to hide genes from the encoder during training according to
  another panel. The reconstruction loss still uses all measured genes. The default is 0.

### Changed

- PIANO latent queries now accept any nonempty subset of model genes. Reordering is silent. One warning reports
  how many missing genes are filled with zeros and how many extra genes are ignored. SCVI is unchanged.
- PIANO now uses the negative binomial mean and inverse dispersion (`mu-theta`) by default in Python and
  on the command line. This changes training results. To select the previous parameterization, pass
  `parameterization='ksi-psi'` or `--parameterization ksi-psi`. Saved model folders retain their
  parameterization. scVI mode is unchanged.
- The `ksi-psi` parameterization now uses a minimum library size of 1 instead of 200 before taking
  the logarithm. This changes training and reconstruction for cells with fewer than 200 counts,
  including when using older weights.

## [0.5.0] - 2026-12-21

### Added

- Train PIANO or SCVI on a list of AnnData and AnnTile inputs with the same genes in the same order.
  Install `piano-integration[anntile]` for AnnTile support. Supply the inputs again when loading saved weights.
- Mix AnnTile and AnnData inputs in the CLI and in joint highly variable gene selection.
  Use `--train_only` to save the model without computing embeddings or plots.
- Select cells for latent representations and counterfactual predictions with `indices`.
  Pass positions, unique observation names, or a boolean mask. A scalar returns a vector.
  Repeated positions receive independent Monte Carlo draws.

### Changed

- Multiple inputs stay separate. Pass a list directly to the model in place of the removed
  `ConcatAnnDataset` class. Compatible AnnTile stores share a loader that shuffles blocks
  each epoch when shuffling is enabled. This can change seeded training order.
  PIANO reports when sampling requires indexed reads.
- Latent and counterfactual inference fill a single result array in request order.
  Reading compatible stores in blocks can change which cell receives each seeded draw.
  Use `traversal="logical"` for input-order batches. Direct Etude calls follow the supplied loader.
- Pass options after `adata` and `covariates` to `get_counterfactuals` by keyword.
  Omit `indices` to predict all cells. Counterfactual queries check covariate values only
  for selected cells. Latent queries ignore batch labels and covariates.
  Backed H5AD queries resolve cell names from the file.
- Backed CLI runs require AnnTile for every input used. The Python API still supports backed AnnData.
- For CLI neighbors and UMAP, replace the `[rapids]` extra with `[embedding]` (piu_mosso).
  Use `--embedding_backend scanpy` for the original CPU path.
  The `[all]` extra includes both `[embedding]` and `[anntile]`.

## [0.4.0] - 2026-12-20

### Summary

PIANO 0.4.0 reorganizes the Python API. Keep using `piano.model.PIANO` and `piano.model.SCVI`.
Update imports for networks, datasets, and analysis tools. Pass training options after `max_epochs`
by name and use `mc_samples` to control latent sampling. To reproduce a 0.3.1 scVI run, check the
batch size changes below before training.

### Added

- Use the `piano.data.DataSource` protocol to type functions that read observation and gene metadata.

### Changed

- Pass training options after `max_epochs` by name. The `train()` signature now lists all supported keywords.
  Use `early_stopping_monitor='auto'` for the model default. Remove unused scvi-tools options from SCVI
  construction, training, and latent inference as described in the [migration guide](docs/scvi_tools_migration.md).

- Both model classes now share `train(batch_size='auto')`. Python SCVI training defaults to 512 cells
  per batch in non-exact mode (previously 128). Exact scVI on the CLI defaults to 128 (previously 512).
  These changes can affect the training split and learned weights. To reproduce an earlier run,
  pass the previous batch size explicitly.

- Import dataset classes and `TensorBatchSampler` from `piano.data`. Pass AnnData directly to models.
  The public `TrainingData` wrapper and its dataset and loader customization options have been removed.
- Replace `piano.highly_variable_genes` with `piano.pp.highly_variable_genes` and `piano.plot_umaps`
  with `piano.pl.plot_umaps`. Use `piano.pp.neighbors` to build the graph, `piano.tl.umap` to compute
  coordinates, and `piano.pl.umap` for Scanpy plotting. See the [import paths](docs/classes.md#import-paths).
- Removed `encode_categorical_covariates`, `encode_continuous_covariates`, and `SparseTritonMatrix`
  from the public API. Models handle covariate encoding and sparse GPU storage internally.
- Removed the unsupported `PIANO.get_normalized_expression` method. For marginal expected counts,
  use `model.get_counterfactuals(covariates="marginal")`.

- Import PyTorch networks and gradient reversal utilities from `piano.nn`. The old `piano.models` package
  and top-level network exports have been removed. Replace `piano.Etude(...)` with `piano.nn.EtudeKsiPsi(...)`.
  Use the abstract `piano.nn.Etude` for type checks across all four networks. The public model classes
  remain `piano.model.PIANO` and `piano.model.SCVI`.
- All networks expose `get_counterfactuals`. The two scVI networks raise `NotImplementedError` when called.
- In `get_latent_representation`, pass all options after `adata` and `indices` by keyword. Remove `give_mean=True`
  for the default posterior mean. Replace `give_mean=False` with `mc_samples=1` for a single draw or keep an
  existing positive `mc_samples` value to average that many draws.
- Rename `PIANO.get_counterfactual()` to `PIANO.get_counterfactuals()` to match `piano.nn.Etude`.

### Fixed

- The CLI rejects invalid values for `--early_stopping`, `--compile_model`, `--deterministic`, and
  `--adversarial`. Use `True` or `False` with the capitalization shown.

- Saved models retain the original constructor arguments if the caller later modifies a list or array.
- The CLI aligns validation genes to the training order and reports missing genes before training.
- Importing `piano.__main__` with RAPIDS installed no longer replaces `scanpy.pp.neighbors` for other callers.
- PIANO and SCVI now reject `batch_size=1` before training because batch normalization requires at least
  two cells per training batch. Inference still accepts `batch_size=1`.

## [0.3.1] - 2026-12-18

### Added

- `load_weights(path, accelerator='auto', device='auto')` in `piano.model.PIANO` and `piano.model.SCVI`, which take
  `load()`'s `accelerator` and `device` arguments and choose the device the model runs on.
- `--num_workers` in `python -m piano`, the number of DataLoader workers, 'auto' (the default) or a number. On a
  machine with a CUDA GPU it refuses a number above 0 with `--memory_mode GPU` or `SparseGPU` before reading the data.

### Changed

- `load_weights` moves the model to the device its `accelerator` and `device` name. By default it keeps a device
  chosen earlier in `train()`, `load()`, or `load_weights()`, and otherwise picks a CUDA GPU if there is one, or else
  the CPU, with a warning. Before, the model stayed where it was, so a model built and given weights with
  `load_weights` ran inference on the CPU even on a GPU machine. `accelerator='cpu'` puts it on the CPU, and switches
  a 'GPU' or 'SparseGPU' memory mode to 'CPU' or 'SparseCPU' with a warning. A device chosen here sticks for later
  `train()` calls, as one chosen in `load()` does. `load_weights(path, accelerator='cpu')` raises a `ValueError` for a
  model whose earlier `train()` kept its training data in GPU memory.
- PIANO needs torch 2.3 or later (before, the requirement said 2.2). PIANO reads the counts it stores as uint16 with
  `torch.uint16`, which torch added in 2.3.
- Training on a GPU in the 'CPU' and 'SparseCPU' memory modes is faster than in 0.3.0 with DataLoader workers, and as
  fast or faster without them. For a model on a GPU, these modes' DataLoaders now send integer counts at two bytes
  per value (as the uint16 values they are stored as) and widen them to float32 on the GPU, as the GPU memory modes
  do. This holds for training and for inference (`get_latent_representation` and `get_counterfactual`). Before, the
  counts were widened to float32 on the CPU, so each batch that the workers sent, pinned, and copied to the GPU was
  twice the size. For a model on the CPU, the batches are built as before. With the same number of workers, results
  are unchanged, bit for bit. Non-integer counts are sent as float32 as before, and so are the counts of several
  AnnDatas of which some are non-integer. Indexing the dataset classes (`piano.AnnDataset`,
  `piano.SparseCPUAnnDataset`, and `piano.ConcatAnnDataset`) still gives float32 batches.
- `num_workers` defaults to 'auto' in `piano.model.PIANO`, `piano.model.SCVI`, and `python -m piano`, which picks the
  number of DataLoader workers for each training run and each inference call. Training on the CPU uses none, and on a
  GPU so do the GPU memory modes and 'CPU'. On a GPU, 'SparseCPU' uses 2 workers with 12 or more CPUs and none with
  fewer, and 'backed' uses 1 fewer worker than the CPUs, from 2 up to 32, or none with a single CPU. The count uses
  the CPUs the process may use, such as a job's allocation. Inference calls pick their workers the same way, from the
  call's memory mode and the model's device, and start them anew for each call. So a model on a GPU that answers many
  small queries in backed mode is faster with `num_workers=0`. Before, the model classes used no workers, so backed
  training on a GPU was much slower than it could be. The command line used 11 workers in 'CPU', 'SparseCPU', and
  'backed', also when training on the CPU, which slowed training down on machines with few CPUs. A number given is
  used as before. The command line's line that starts training names the number of workers used. A model saved with
  'auto' keeps it.
- With `deterministic=True`, training starts its DataLoader workers anew each epoch, as a loader without workers
  does, which costs a moment per epoch with many workers. The same seed still trains the same model with any number of
  workers. Without `deterministic=True` the workers are kept across epochs, for speed, so the batch
  order after the first epoch can depend on whether there are workers, and with `num_workers='auto'` on the number of
  CPUs.

### Fixed

- Training on the CPU with `compile_model=True` and no C++ compiler raises PIANO's error naming the fix before
  training starts, on every machine. Before, `train()` after `load()`, and `train(accelerator='cpu')` on a new model on
  a machine with a GPU, skipped the compiler check and failed inside torch.compile at the first step.

## [0.3.0] - 2026-12-16

### Summary

PIANO 0.3.0 makes the model classes `piano.model.PIANO` and `piano.model.SCVI` piano's model API and removes the
Composer. The classes follow scvi-tools' `scvi.model`, so PIANO can stand in for scvi-tools and scanpy: see the guide
[Moving from scvi-tools and scanpy](https://github.com/NingWang1729/piano/blob/master/docs/scvi_tools_migration.md).
In short (the detailed entries follow):

- Added: `piano.model.SCVI` and `piano.model.PIANO`, model classes with the API of scvi-tools' `scvi.model`
  (`setup_anndata`'s arguments in the constructor, `train()`, `get_latent_representation()`, `history`, `save`,
  and `load`), where `piano.model.SCVI(exact=True)` with scvi-tools' network is bit-identical to scvi-tools;
  `piano.settings.seed`; scanpy's `layer`, `flavor`, and `check_values` in `piano.highly_variable_genes`; `layer` in
  both classes; `dispersion='gene'` and training without `batch_key` in `piano.model.SCVI`; `n_adv_annealing_epochs`;
  scvi-tools' `train_size` in `piano.model.SCVI.train()`. The model classes also have:
  - PIANO's `decoder_dropout_rate`, the dropout of the decoder's hidden layers
  - `PIANO.train(early_stopping_monitor=...)`, which picks one of five of PIANO's training losses
  - `var_names`, the model's genes in order
  - `module`, the model's torch network, as in scvi-tools
  - `best_epoch`, the epoch of the best weights of the last `train()` call
  - `settings`, a read-only view of the model's settings by piano's setting names
  - `load_weights(path)`, which loads a weights file that training or `torch.save` wrote
  - `get_latent_representation(mc_samples=...)`, which averages several posterior draws
  - `memory_mode=...` in each inference call, where it reads its cells from
  - `copy_adata`, `batchnorm_eps`, `batchnorm_momentum`, `epsilon`, and `train(shuffle=..., drop_last=...)`
  - piano's setting names (`latent_size`, `distribution`, `max_kld_weight`, `min_kld_weight`, `n_annealing_epochs`,
    `patience`, `min_delta`), with scvi-tools' names as aliases, also as the command line's flags
  - one line of losses per epoch from `train()`, and `train(show_minibatch_progress=True)` (command line:
    `--show_minibatch_progress True`) for a progress bar over each epoch's minibatches
  - a device chosen in `train()` or `load()` that later calls keep
  - creating a model leaves torch's determinism flags as they are (`train()` sets them from `deterministic`), and
    nothing printed during the classes' calls is hidden
- Added: a new save format. `save()` writes a folder with `piano_model.json` (the piano version, the class, and its
  arguments) and `model_state.pt` (the settings, weights, and training results), which `load()` reads with
  `torch.load(weights_only=True)`, so loading a model runs no pickled code. The command line saves its model there
  too, in `model/`.
- Added: input checks. The model classes check every argument when it is given, before anything else happens (its
  type and range, covariate keys listed twice or given as both kinds of covariate, and true/false and string options),
  and each error names the argument as typed.
- Added: `run_piano_integration.py --counterfactual` (PIANO mode), which writes every cell's batch-corrected expected
  counts; `notes=False` in `piano.utils.data`'s count storage helpers and in-memory datasets; `EtudeSCVI`'s
  `dispersion` and `has_batch_column`.
- Changed: the default network is 3 x 256 with 32 latent dimensions everywhere (4 x 512 is recommended for large
  datasets); PIANO mode's KL weight rises to 1.0 over 400 epochs, as in scVI; `n_annealing_epochs` no longer sets the
  adversary's warm-up, which has its own `n_adv_annealing_epochs` (200).
- Changed: the command line (`python -m piano`) trains through the model classes and prints one line of losses per
  epoch; its scVI mode defaults to the ZINB likelihood, and in PIANO mode `--batch_key` is the model's first
  categorical covariate. It requires `--adata_train_list`, `--outdir`, and `--umap_labels`, and validates on the first
  training file when `--adata_valid` is left out. It stops with a usage error before reading any data for a missing
  required flag, a number out of its range, a covariate key listed twice or given as both kinds, PIANO-only flags in
  scVI mode, and `--scib_benchmarking` without `--batch_key`. Each training file is subset to the selected genes in
  the same order, var keeps only the `highly_variable` column, and the UMAP plots shuffle their points in another
  order.
- Changed: `run_piano_integration.py` is now a short, commented tutorial script to copy and edit, built on piano's
  public API with a few flags; `python -m piano` keeps every flag.
- Changed: `piano.highly_variable_genes` takes `adata` and keyword-only arguments as in scanpy, checks its arguments
  before reading any counts, warns on non-integer counts, annotates backed AnnDatas in place, and takes `genes` with
  `inplace` and `subset`; backed mode takes views of backed AnnDatas that keep every cell in order.
- Changed: `piano.encode_categorical_covariates` and `piano.encode_continuous_covariates` raise a `ValueError` naming
  the fix instead of an `AssertionError`; printed warnings are now `warnings.warn` warnings, which point at the line of
  your code that led to them; the PyTorch modules' `device` is the `torch.device` of their parameters;
  `piano.utils.scvi_mode` moved into the package-private `piano.core`.
- Changed: models saved by earlier versions (piano 0.2 included) no longer load (the detailed Changed entry says how to
  keep a trained model).
- Changed: the README is shorter, and new documentation pages in docs/ cover installation, usage, the command line,
  the classes, and the scvi-tools migration guide.
- Deprecated: nothing.
- Removed: the Composer (`piano.Composer`, the module `piano.utils.composer`), files saved by `Composer.save`, and the
  command line's `pianist.pkl`: use `piano.model.PIANO` or `piano.model.SCVI`; `piano.streaming_hvg_indices`: select
  genes first with `piano.highly_variable_genes` (statsmodels is no longer a dependency); the `unlabeled` keyword of
  `encode_categorical_covariates` and the dataset classes ('Unknown' is the fixed label); the example notebook
  `run_piano_integration.ipynb`; `EtudeSCVI`'s `exact` argument (exact scVI mode's model is `ExactEtudeSCVI`).
- Fixed: compiled GPU training in scVI mode with a single-category `batch_key`; `deterministic=True` with
  `num_workers > 0` under the spawn and forkserver start methods; `get_counterfactual` with labels given as an array, a
  generator, or an empty list, and its error for an unknown sparse continuous category; the `memory_mode` and
  `parameterization` errors now show the value as passed.

### Added

- `piano.model.SCVI` and `PIANO` take each setting by piano's name, as the settings view and saves show it:
  `latent_size` and `distribution` in the constructors, `max_kld_weight`, `min_kld_weight` and `n_annealing_epochs` in
  `train(plan_kwargs=...)`, and `patience` and `min_delta` as `train()` keywords. scvi-tools' names (`n_latent`,
  `gene_likelihood`, `max_kl_weight`, `min_kl_weight`, `n_epochs_kl_warmup`, `early_stopping_patience`,
  `early_stopping_min_delta`) stay accepted as aliases, with exactly the same inputs; both names of one setting raise
  a `TypeError`. In `train()`, None by either name is the class's default. The constructors' `latent_size`,
  `distribution` and their aliases default to None, the class's default (32; SCVI 'zinb', PIANO 'nb').
- `get_latent_representation(..., memory_mode=...)` of `piano.model.SCVI` and `PIANO`, and
  `PIANO.get_counterfactual(..., memory_mode=...)`, read the call's cells in the given memory mode; None (the default)
  keeps the model's memory mode. Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a
  warning; 'backed' needs backed AnnDatas, and a model with sparse continuous covariates reads only in 'SparseCPU' (else
  a `ValueError` naming the fix).
- `get_latent_representation(adata, indices, give_mean, mc_samples, batch_size, ...)` of `piano.model.SCVI` and
  `PIANO` takes `mc_samples`, after `give_mean` as in scvi-tools: with `give_mean=False`, a positive number averages
  that many draws from each cell's posterior, as `PIANO.get_counterfactual(mc_samples=...)` does; 0 (the default)
  keeps today's results. `give_mean=True` with `mc_samples` above 0 raises a `ValueError`. Many draws take memory:
  about `mc_samples x batch_size x n_latent` floats per minibatch.
- `load_weights(path)` of `piano.model.SCVI` and `PIANO` replaces the model's weights with those of a weights file
  that training wrote to `checkpoint_dir` (`model_checkpoint.pt`, `model_best.pt`, `model_last.pt`,
  `model_epochs=N.pt`) or that `torch.save(model.module.state_dict(), path)` wrote, read weights-only. A file that
  does not fit the model (other tensor names or shapes, or a `var_names.csv` beside it with other genes) raises a
  `ValueError` before any weight changes. A later `train()` fine-tunes the loaded weights: the optimizer, warm-ups and
  random state start again, as for a second `train()` call.
- `settings` of `piano.model.SCVI` and `PIANO`: the settings the class takes as a read-only flat mapping, by their
  field names in piano's settings object, as saves store them (e.g. `latent_size` for `n_latent`, `distribution`,
  `max_epochs`, `lr`, `max_kld_weight` for `max_kl_weight`), as resolved (e.g. the seed used for `random_seed=None`),
  with the last `train()` call's training settings; no output settings. PIANO's view has its batch as the first
  categorical covariate key and no `batch_key`.
- `best_epoch` of `piano.model.SCVI` and `PIANO`: the best epoch of the last finished `train()` call, counted from 1
  (PIANO: the epoch of the final weights; SCVI: the epoch of `model_best.pt`, scored with `checkpoint_epochs`, None
  without); None before training. Saves keep it.
- `module` of `piano.model.SCVI` and `PIANO`, as in scvi-tools: the model's torch network itself (not a copy), on the
  model's device, e.g. for `torch.save(model.module.state_dict(), path)`.
- `var_names` of `piano.model.SCVI` and `PIANO`: the model's genes (those it was built with), in order, as a pandas
  Index (a new one at each read), also after `load()` without an AnnData, so a query can be subset with
  `adata[:, model.var_names]`.
- `piano.model.PIANO.train(early_stopping_monitor=...)` monitors one of five of PIANO's epoch losses, named as
  scvi-tools' history keys where the quantity is the same: 'train_loss', 'reconstruction_loss_train', 'kl_local_train',
  'weighted_elbo_train' and 'unweighted_loss_train' (the default, the unweighted sum that early stopping watched
  before). The monitored loss also picks the final weights and `model_best.pt`; other names raise a `ValueError` before
  training. `early_stopping_min_delta` is in the monitored loss's units. The model's settings and saves keep the
  monitor. The command-line scripts take it as `--early_stopping_monitor` (PIANO mode only).
- `copy_adata`, `batchnorm_eps`, `batchnorm_momentum` and `epsilon` of `piano.model.SCVI` and `PIANO`, and
  `train(shuffle=True, drop_last=None)` of both classes, settings that only the Composer could set before.
  `copy_adata=True` copies the counts, so later edits of the AnnData do not reach training (default False shares them;
  with `memory_mode='backed'` it has no effect and warns). The network's constants default to each mode's own: PIANO's
  1e-5, 0.1 and 1e-5, and scVI's 1e-3, 0.01 and 1e-4, as scvi-tools. PIANO floors the posterior's standard deviation at
  `epsilon`, and scVI adds it to the posterior variance; with `exact=True` other values train, but no longer match
  scvi-tools. `drop_last=None` keeps the class's default (True for PIANO, False for SCVI). `exact=True` needs
  `shuffle=True`, and `shuffle=False` with `samples_per_class` raises a `ValueError`, as does a last training minibatch
  of 1 cell. The defaults train as before; the model's settings and saves keep these settings, and values of the wrong
  type or out of range raise a `ValueError`.
- `piano.model.PIANO(decoder_dropout_rate=0.0)` sets the dropout of the decoder's hidden layers, as `dropout_rate`
  does for the encoder: a number in [0, 1) (others, None included, raise a `ValueError`); the default 0.0 trains as
  before. The command-line scripts take it as `--decoder_dropout_rate` (PIANO mode only), and stop with a usage error
  for a value outside [0, 1) before reading any data.
- `piano.highly_variable_genes` takes scanpy's `layer`, `flavor` ('seurat_v3' or 'seurat_v3_paper', in any case) and
  `check_values`, and returns and writes the same columns and `uns['hvg']` as `scanpy.pp.highly_variable_genes`, so it
  can replace it on raw counts, for one AnnData or several. 'seurat_v3_paper' orders genes by the number of batches in
  which they are highly variable first, as Seurat's SelectIntegrationFeatures.
- `layer=...` of `piano.model.SCVI` and `PIANO` reads the raw counts of the training and query AnnDatas from
  `adata.layers[layer]` instead of `adata.X` (default None: X), with the same count checks; a layer that is neither None
  nor a str, or a missing layer, raises a `ValueError` when the model is created (a missing query layer, when the query
  is passed). Backed mode reads counts from X on disk, so it raises a `ValueError` with a layer.
- `piano.model.SCVI(dispersion=...)`: 'gene' (the default, as in scvi-tools) keeps one inverse dispersion per gene
  shared by all batches, also bit-identically to scvi-tools with `exact=True`; 'gene-batch' keeps one per gene and
  batch, as the command-line scripts' scVI mode does. Any case is accepted; scvi-tools' 'gene-label' and 'gene-cell'
  raise `NotImplementedError`, other values a `ValueError`. `EtudeSCVI` takes `dispersion`, and
  `EtudeSCVI.state_dict_from_scvi` maps a scvi-tools VAE of either dispersion.
- scVI mode without `batch_key` (`piano.model.SCVI`, and the command-line scripts without `--batch_key`) puts all cells
  in one batch, as scvi-tools does when `setup_anndata` gets no `batch_key`, also bit-identically with `exact=True`;
  nothing is added to the AnnData. It used to raise a `ValueError`. `EtudeSCVI` takes `has_batch_column=False` (with
  `n_batch=1`) for an augmented matrix without a batch block.
- `piano.model.PIANO.train(plan_kwargs={'n_adv_annealing_epochs': ...})` (command line: `--n_adv_annealing_epochs`):
  the number of epochs over which the adversary weight warms up from `min_adv_weight` to `max_adv_weight` (default
  200, the earlier length; 0 or more). Before, the adversary warmed up over `n_annealing_epochs`.
- `piano.model.SCVI.train(train_size=...)`: the fraction of the cells the split trains on, as scvi-tools' `train_size`.
  None (the default) is scVI's default split (90%, with a last training minibatch of 1 or 2 cells moved to the
  validation cells without `drop_last`); a number in (0, 1] trains on ceil(train_size * cells) cells and moves none, as
  scvi-tools, also bit-identically with `exact=True`. Other values (booleans and strings included) and a split whose
  last training minibatch holds 1 cell without `drop_last` raise a `ValueError`.
- `piano.settings.seed` (default 0), the random seed that piano's model classes read when they are created, like
  `scvi.settings.seed`; setting it reseeds nothing at once. A value that is not an integer from 0 to 2**32 - 1 raises a
  `ValueError`.
- `piano.model.SCVI`, scvi-tools' `scvi.model.SCVI` API trained by PIANO: `setup_anndata`'s arguments (`layer`,
  `batch_key`, covariate keys) go to the constructor, which builds the model from `piano.settings.seed` (or
  `random_seed`) without writing into the AnnData; `train()` takes scvi-tools' arguments (with `checkpoint_dir` and
  `checkpoint_epochs` for files, none by default), and `get_latent_representation()`, `history`, `is_trained`,
  `device`, `train_indices` and `validation_indices` follow scvi-tools. Its defaults are scvi-tools' except the network
  (3 x 256, 32 latent dimensions), and `exact=True` with scvi-tools' network is bit-identical to scvi-tools.
  `train()` takes `train_size`, None or a fraction in (0, 1], as scvi-tools; each call splits by its own `train_size`.
  Unsupported scvi-tools arguments raise `NotImplementedError`. `piano.models` (the PyTorch modules) is unchanged by it.
- `save(dir_path, prefix=None, overwrite=False, save_anndata=False)` and the classmethod `load(dir_path, adata=None,
  accelerator='auto', device='auto', prefix=None)` for piano's model classes, as in scvi-tools: weights, history,
  `is_trained` and the training split survive, and `train()` on a loaded model trains it for more epochs, starting from
  the saved weights. `load` needs the model's genes in the same order and its layer and covariate columns (else a
  `ValueError` naming the difference), writes nothing into the AnnData, raises `FileNotFoundError` for a missing folder,
  a `ValueError` naming the class for another class's folder, a `ValueError` for a folder without the model's state and
  `NotImplementedError` for a folder saved by scvi-tools; without an AnnData, latents and training raise a `ValueError`.
  `save` creates missing parent folders and returns the folder it saved to: where a save with the same prefix already
  is, without `overwrite=True`, a new folder beside it (`<dir_path>_<YYYYmmdd_HHMMSS>`) with a warning; `overwrite=True`
  replaces an earlier save's own files, its saved AnnData included. Files a save would write that no earlier save wrote
  are never changed: the model goes to a new folder beside them. `train()` on a loaded model raises a `ValueError` for
  categorical labels the model was not trained on, and `train()` without `max_epochs` takes scvi-tools' number of epochs
  for the cells given to `load`. The no-GPU warning of `accelerator='auto'` says "using the CPU" (it is also given
  by `load`), and `train(devices=[i])` with `accelerator='cpu'` says the accelerator is the CPU. The folder holds
  `piano_model.json` (the piano version, the class and its arguments), `model_state.pt` (the model's settings, weights
  and training results, written with `torch.save` and read by `load` with `torch.load(weights_only=True)`; the
  training and validation cells are kept as one bit per cell each, and a loaded model's `train_indices` and
  `validation_indices` list them in the order of the cells in the data) and, with `save_anndata=True`, `adata.h5ad`.
  `load` checks the saved settings again as at creation; a folder it cannot load (saved in an earlier format,
  unreadable, or with settings this version does not take) raises a `ValueError` naming the file, the piano version
  that saved it and the fix (for an earlier format or other settings: train the model again with this version and save
  it). Saves of earlier versions, development versions of 0.3.0 included, do not load; overwriting such a folder leaves
  its old `model_state.pkl` in place. `save` raises a `ValueError` naming the value, and writes nothing, for a value
  `load` could not read back, such as a pandas `Timestamp` among a sparse continuous covariate's categories.
- Creating a `piano.model.SCVI` or `piano.model.PIANO` leaves torch's process-wide determinism flags as they are:
  `train()` sets them from `deterministic` in every mode, `exact=True` included. Nothing printed during the model
  classes' calls is hidden (e.g. a library's own prints during `train()`); piano itself prints only `train()`'s epoch
  lines (no note on how the counts are stored). `None` for `batch_size`, `early_stopping` or a trainer keyword such as
  `early_stopping_patience` raises a `ValueError` naming that argument.
- `train()` of piano's model classes keeps the `accelerator` and `devices` a call chooses for later calls that leave
  both at 'auto' (scvi-tools uses the default device on every call); without a choice, each call trains on the default
  device. A call that raises keeps the earlier choice. A device chosen in `load()` sticks in the same way. A model built
  with `memory_mode='GPU'` or `'SparseGPU'` and loaded on the CPU (`accelerator='cpu'`, or without a GPU) switches to
  `'CPU'` or `'SparseCPU'`, with a warning. A later save keeps the CPU memory mode. To train in GPU memory again, build
  a new model (it starts from new weights).
- `piano.model.PIANO`, PIANO's own model with the API of `piano.model.SCVI` (constructor keys, `train()`,
  `get_latent_representation()`, save and load), so SCVI scripts that use the shared keys run by changing the class name
  (scVI-only arguments such as `labels_key`, `exact`, `dispersion` or a `train_size` are not accepted), with PIANO's
  defaults (`train()`: 512 cells per minibatch, 50 epochs). `batch_key` is the first categorical covariate (used once,
  with a warning, if also in `categorical_covariate_keys`); `dispersion` raises a `ValueError`; `history` is None;
  `get_counterfactual()` is exposed and `get_normalized_expression()` raises `NotImplementedError` pointing to it. The
  KL and adversary weights are training settings, set in `train(plan_kwargs=...)`: the KL keys and the adversary keys
  `min_adv_weight`, `max_adv_weight` and `n_adv_annealing_epochs`. Each `train()` call starts from PIANO's defaults.
  `min_adv_weight`, `max_adv_weight` and `n_adv_annealing_epochs` given to the constructor raise a `TypeError` naming
  the `plan_kwargs` key.
- The arguments of `piano.model.SCVI` and `PIANO` are checked when they are given, before anything else happens, and
  each error names the argument as typed:
  - `train()` checks every argument, also against the other settings and the cells, before it warns that it uses the
    CPU, sets torch's determinism flags or moves the model, so a call that raises leaves these as they were; an error
    about a `plan_kwargs` key or a trainer keyword names that key (e.g. `n_epochs_kl_warmup`). `load()` likewise warns
    about the CPU only once the model has loaded, after its memory-mode warning.
  - `train(plan_kwargs=...)` must be None or a dict: another value, such as False, 0, '' or a str of keys, raises a
    `ValueError` rather than counting as no keys.
  - Covariate keys are a list, tuple, pandas Index or one-dimensional numpy array of column names, which the settings
    hold as a tuple of str; a single str raises a `ValueError` naming the list it should be (e.g. `['batch']`), and a
    set, whose order varies between runs (0.2.3 took one), raises a `ValueError` too; `sparse_continuous_covariate_keys`
    must be (category column, value column) pairs.
  - A covariate key listed twice in `categorical_covariate_keys` or `continuous_covariate_keys`, or a pair listed
    twice in `sparse_continuous_covariate_keys`, raises a `ValueError` naming it, also in `python -m piano` before any
    data are read. PIANO's `batch_key` listed once more among the categorical covariate keys is still used once, with
    a warning.
  - A column given both as a categorical covariate (`batch_key` of either model class or of scVI mode's settings, or
    `categorical_covariate_keys`) and as a continuous one (`continuous_covariate_keys` or the value column of a
    `sparse_continuous_covariate_keys` pair) raises a `ValueError` naming it, also in `python -m piano` before any data
    are read. `batch_key` must be a column name (a str) or None.
  - True/false arguments must be True or False (numpy's bools are taken): `exact`, `adversarial`, `compile_model`,
    `deterministic` (None still means False), `use_observed_lib_size`, `copy_adata`, `train(early_stopping=...)`,
    `train(shuffle=..., drop_last=...)` (`drop_last=None` still means the mode's default),
    `get_latent_representation(give_mean=..., return_dist=...)` and `save(overwrite=..., save_anndata=...)`. A str
    such as 'False', or 0 and 1, raise a `ValueError`.
  - `train(enable_progress_bar=...)` must be True or False too; None raises a `ValueError` rather than turning the
    training output off.
  - Integer arguments must be integers (numpy's included; floats, even whole ones, and bools raise a `ValueError`)
    within their ranges: `n_hidden`, `n_layers` and `latent_size` (or its alias `n_latent`) at least 1, `num_workers`
    at least 0, `samples_per_class` at least 1, `random_seed` from 0 to 2**32 - 1 in every mode, and in `train()`
    `max_epochs` and `batch_size` at least 1, and `n_annealing_epochs` and `patience` (or their aliases) and PIANO's
    `n_adv_annealing_epochs` at least 0.
  - Number arguments must be finite numbers (ints and numpy's numbers are taken and held as floats; a str or a bool
    raises a `ValueError`) within their ranges: `dropout_rate` and PIANO's `decoder_dropout_rate` from 0 up to, but not
    including, 1 (`dropout_rate=1` is no longer taken), `batchnorm_eps` and `epsilon` above 0, `batchnorm_momentum`
    from 0 to 1, and in `train()` `lr` above 0, and `weight_decay`, `min_kld_weight`, `max_kld_weight`, `min_delta`
    (or their aliases) and PIANO's `min_adv_weight` and `max_adv_weight` at least 0.
  - A minimum weight (`min_kld_weight` or its alias `min_kl_weight`, PIANO's `min_adv_weight`) above its maximum
    warns, naming both and which of them is the default, once every check has passed, and then trains with the falling
    weight. It warns once per call that sets the weight: `train()` or a command-line run, and `build_config` (as a
    creation note) or `Config.replace`.
  - `distribution` (or its alias `gene_likelihood`) takes 'nb' and 'zinb' in any case in both classes; other values
    raise a `ValueError`, and scvi-tools' 'poisson' and 'normal' a `NotImplementedError`, each naming the argument as
    typed, 'nb' and 'zinb'.
  - `train(accelerator=...)` and `load(accelerator=...)` take the accelerator in any case ('CPU' is 'cpu', also in
    refusing a GPU memory mode, and 'AUTO' chooses no device). An accelerator piano does not know, such as 'Banana',
    raises a `ValueError` listing 'auto', 'gpu', 'cuda' and 'cpu'; scvi-tools' other accelerators ('tpu', 'mps',
    'hpu') raise `NotImplementedError`. Both errors show the value as typed.
  - `train(checkpoint_dir=...)` expands a leading '~' to the home folder, and '' or a value that is no str or path
    raises a `ValueError` (None writes no files).
  - The minibatch size of `get_latent_representation(batch_size=...)` and `PIANO.get_counterfactual(batch_size=...)`
    must be an integer of at least 1, or None for the mode's default.
- `train()` of piano's model classes prints one line per epoch to stdout, flushed: `Epoch n/N:` (counted from 1 within
  each call, N = `max_epochs`), the epoch's losses (`piano.model.SCVI`: the training loss, its reconstruction and KL
  parts, and the validation ELBO on epochs that score it, with early stopping or `checkpoint_epochs`;
  `piano.model.PIANO`: the total, ELBO, reconstruction, KL, adversary and unweighted losses), the KL (and adversary)
  weight and the epoch's time in seconds; piano's other notes stay quiet. The error raised when scVI-mode training
  diverges counts epochs from 1, as the epoch lines and `best_epoch` do. `train(enable_progress_bar=False)` turns off
  all training output. The progress bar over each epoch's minibatches is off by default and shown, on stderr with the
  same `Epoch n/N` label, with the new `train(show_minibatch_progress=True)`, which raises a `ValueError` with
  `enable_progress_bar=False` or for a value that is not a bool.
- The command line (`python -m piano`) trains through `piano.model.PIANO` (`--mode piano`) or `piano.model.SCVI`
  (`--mode scvi`), with the same settings as before, apart from `--batch_key` in PIANO mode (below), and also saves the
  trained model to `model/` in the run folder (load it with the mode's class's `load`). The checkpoint files, latents,
  plots and benchmarking outputs are written as before.
- `--show_minibatch_progress True/False` in the command-line scripts (default False) shows the progress bar over each
  epoch's minibatches, labeled with the epoch lines' `Epoch n/N`.
- `notes=False` in `to_stored_csr`, `to_stored_dense` and the in-memory dataset classes of `piano.utils.data` leaves
  out their notes on how the counts are stored (warnings are still given); piano's model classes use it.
- `run_piano_integration.py --counterfactual` (PIANO mode only, off by default) writes every cell's batch-corrected
  expected counts (`get_counterfactual(covariates='marginal')`), a dense cells x genes array, to `counterfactuals.h5ad`
  in `--outdir`.

### Changed

- `run_piano_integration.py` is now a short, commented tutorial script to copy and edit, built on piano's public API. It
  takes only `--adata_train_list`, `--outdir`, `--categorical_covariate_keys`, `--batch_key`, `--hvg_batch_key`,
  `--mode`, `--max_epochs`, `--umap_labels` and `--counterfactual` (see Added); runs that pass any other flag (e.g.
  `--adata_valid` or `--version`) stop with a usage error, and `python -m piano` takes every flag as before. In the
  script's PIANO mode the batch is one of `--categorical_covariate_keys`, and its `--batch_key` (scVI's batch, scVI mode
  only) is a usage error. It selects highly variable genes before training, within the batches of `--hvg_batch_key` (by
  default across all cells). It writes the model, the checkpoints, the latents (`latents.h5ad`, without counts) and the
  UMAP plots directly into `--outdir` (not `<outdir>/piano/piano_v<version>/`), reads .h5ad files only and prints no
  notes. Its scVI mode trains `piano.model.SCVI`'s defaults (one inverse dispersion per gene, minibatches of 128 cells,
  FP32 matmuls) with the same 3 x 256 network and 32 latent dimensions, not the command line's scVI mode. Both modes
  pick the device's memory mode (`memory_mode=None`) and load data without workers. In the other entries of this
  release, "the command-line scripts" means `python -m piano`.
- `python -m piano` requires `--adata_train_list`, `--outdir` and `--umap_labels`: a run without one is a usage error
  before reading any data. `--adata_valid` defaults to the first training file (previously a run without it failed
  after reading the training data).
- `python -m piano` refuses a covariate key listed twice, or a column given as both kinds of covariate, with a usage
  error before reading any data (0.2.3 took either).
- `piano.encode_categorical_covariates` and `piano.encode_continuous_covariates` raise a `ValueError` naming the fix
  for a covariate that is no column of an obs, or a categorical covariate without labeled values (previously an
  `AssertionError`, which `python -O` skipped).
- `python -m piano` stops before reading any data, with a usage error naming the flag (an alias flag by the alias), for
  numbers out of their range that 0.2.3 trained on or failed on during training, such as `--batch_size 0`,
  `--n_hidden 0`, a negative `--n_annealing_epochs`, `--lr 0` or a negative `--lr`, `--weight_decay` or
  `--max_kld_weight`.
- The command-line scripts' scVI mode (`--mode scvi`) now defaults to the ZINB likelihood, as `piano.model.SCVI` and
  scvi-tools do (previously 'nb'); pass `--distribution nb` for the old default. The scripts pass each setting by
  piano's name, and accept scvi-tools' names as alias flags (`--n_latent`, `--gene_likelihood`, `--max_kl_weight`,
  `--min_kl_weight`, `--n_epochs_kl_warmup`, `--early_stopping_patience`, `--early_stopping_min_delta`); giving a flag
  and its alias is a usage error. The new `--min_kld_weight` (default 0) sets the KL weight's starting value.
- The PyTorch modules' `device` (`Etude`, `EtudeSCVI`) is now the device of their parameters, a `torch.device` in
  canonical form, e.g. `torch.device('cuda', 0)` or `torch.device('cpu')`, instead of the value given. It no longer
  equals a string such as 'cpu' (compare `.type`), and assigning it raises `AttributeError`: move the module with
  `model.to(device)`.
- `piano.utils.scvi_mode` moved into the package-private `piano.core`, so importing it fails. The command line's
  `--help` lists scVI mode's defaults, and `piano.model.SCVI`'s signature lists its own.
- Models saved by earlier versions of piano (piano 0.2 and development versions of 0.3.0) no longer load. To keep a
  trained PIANO-mode model, load it with the version that saved it and save its weights with
  `torch.save(pianist.model.state_dict(), path)` (or use the training run's `model_checkpoint.pt`), then build
  `piano.model.PIANO` with the same settings (including the network: `n_hidden`, `n_layers` and `latent_size`) on the
  same training data subset to the model's genes (the old `pianist.var_names`), the same `categorical_covariate_keys` in
  the same order without `batch_key` (in 0.2 the batch was one of them) and the same category labels, and call
  `model.load_weights(path)`. A scVI-mode model's weights load the same way into `piano.model.SCVI` built with
  `dispersion='gene-batch'` and the old `distribution` (in 0.2, 'nb' unless given), the same `batch_key`, covariate keys
  and network, on the same genes; a model of exact scVI mode (`exact=True`) loads the same way into
  `piano.model.SCVI(exact=True)`.
- PIANO mode's KL schedule is scVI's: `max_kld_weight` defaults to 1.0 (was 0.5) and `n_annealing_epochs` to 400 (was
  200), in the command-line scripts, as in `piano.model.PIANO`. With both left at their defaults and `min_kld_weight` 0
  (its default), the slope is the same, so training up to 200 epochs, including the default 50, is unchanged; runs past
  200 epochs keep raising the KL weight to 1.0 instead of holding it at 0.5. With a nonzero `min_kld_weight`, or with
  only one of the two changed from its default, the weights change: e.g. `n_annealing_epochs=max_epochs` now anneals to
  1.0, and an explicit `max_kld_weight` rises at half the earlier slope. Pass
  `--max_kld_weight 0.5 --n_annealing_epochs 200` (`piano.model.PIANO.train(plan_kwargs=...)`:
  `max_kld_weight=0.5, n_annealing_epochs=200`) for the earlier schedule. `--n_annealing_epochs` no longer sets the
  adversary's warm-up, which keeps its 200 epochs (`--n_adv_annealing_epochs`).
- In PIANO mode, the command-line scripts' `--batch_key` now also changes the model: it is the first categorical
  covariate, as in `piano.model.PIANO` (before, it only chose the batches of gene selection and benchmarking). Runs
  that list the batch first in `--categorical_covariate_keys` (or only there) train the same model as before; runs
  that list it later, or not at all, train another model.
- In scVI mode, the command-line scripts stop with a usage error, before reading any data, for PIANO-only flags given
  away from their defaults (`--adversarial True`, `--parameterization`, `--min_adv_weight`, `--max_adv_weight`,
  `--n_adv_annealing_epochs`, `--stratify_column`, `--samples_per_class`); before, training raised for them after the
  data were loaded.
- The command-line scripts print each epoch's losses on one line, as `train()` of the model classes does (`Epoch n/N:`
  counted from 1, the mode's losses, the KL (and in PIANO mode the adversary) weight and the epoch's time; in scVI mode
  also the training loss, and the validation ELBO on epochs that score it), and print piano's notes, which the model
  classes keep quiet: the device and settings line, the compiling note, the early stopping and best epoch notes, the
  paths of saved checkpoints and the notes on how the counts are stored, with epochs counted from 1 as in the epoch
  lines. The progress bar over each epoch's minibatches is off by default:
  `--show_minibatch_progress True` shows it.
- The UMAP plots made after training (of the latent and counterfactual representations) shuffle their points in
  another order than in 0.2.3, reproducible for a `--random_seed`.
- Without a GPU, the warning of the command-line scripts' fallback from a GPU `--memory_mode` (the default 'GPU', or
  'SparseGPU') to its CPU counterpart now names the `--memory_mode` flag to pass.
- Counts above 65535 in an in-memory AnnData, a query AnnData with other genes or another gene order, and
  deterministic training with CUDA already in use now warn with `warnings.warn` (a `UserWarning`) instead of printing a
  "Warning:" line.
- The note that `adversarial=True` has no effect without categorical covariates (and is turned off) is now a
  `UserWarning` (`warnings.warn`) instead of a printed "Warning:" line.
- The default network is 3 hidden layers of 256 units with 32 latent dimensions in both modes of the command-line
  scripts, exact scVI mode included, in `piano.model.PIANO` and `SCVI`, and in `Etude`/`EtudeMuTheta` (was 4 x 512, with
  32 latent dimensions in PIANO mode and 10 in scVI mode, as in 0.2's Composer). Pass `--n_layers 4 --n_hidden 512`
  (Python: `n_layers=4, n_hidden=512`), and `--latent_size 10` (`latent_size=10`) in scVI mode, for the old network; it
  is recommended for larger datasets such as whole-brain integrations. `EtudeSCVI` keeps scvi-tools' defaults (1 x 128,
  10 latent dimensions).
- The command-line scripts stop with a usage error for `--scib_benchmarking` without `--batch_key`, before reading any
  data (it used to fail after training).
- `piano.highly_variable_genes`: the first argument is named `adata` (was `adata_list`) and the others are
  keyword-only, as in scanpy. A tuple of AnnDatas is taken as several AnnDatas (was one). Before reading any counts it
  raises a `ValueError` for an `n_top_genes` that is not a positive integer, a missing `layer`, and a `batch_key`
  missing from an AnnData's obs (was a bare `KeyError`); flavors for log-normalized data raise `NotImplementedError`.
- `piano.highly_variable_genes` warns once if the counts hold non-integer values (`check_values=True`, scanpy's
  default); this includes the highly variable gene selection of the command-line scripts.
- `piano.highly_variable_genes` annotates backed AnnDatas in place (their var and uns in memory, not their file) and
  returns their highly variable genes with `subset=True, inplace=False`; only `subset=True` with `inplace=True` still
  raises for them, suggesting the gene-subset view `adata[:, adata.var['highly_variable']]`, which backed mode reads
  (or its `.to_memory()`). Before, backed AnnDatas needed both False.
- `piano.highly_variable_genes(genes=...)` works with `inplace` and `subset` (it used to raise): the genes outside
  `genes` are not highly variable and get NaN statistics.
- The command-line scripts select genes with `piano.highly_variable_genes(..., inplace=False)`, by the same rules and
  with the same results: the training AnnDatas (and so the saved integrated AnnData) get only the `highly_variable`
  column in var, no longer the highly variable gene statistics or `uns['hvg']`.
- Backed mode takes views of backed AnnDatas that keep every cell in order, such as the gene subset
  `adata[:, adata.var['highly_variable']]`, for training and queries, and reads only their genes (it used to raise for
  any backed view when preparing the data). `piano.highly_variable_genes` reads such a view's counts from its file in
  chunks (before, it loaded the view's whole X into memory for every chunk). A view that drops, reorders or renames
  cells raises a `ValueError` when a model is created (for a query, when it is passed) and in
  `piano.highly_variable_genes`: write the subset to a new file, e.g. `adata[cells].copy(filename='subset.h5ad')`.
- The command-line scripts subset every training file to the selected genes in the same order; the genes they select are
  unchanged. A training file without all the selected genes raises a `ValueError` right after gene selection (before, it
  was subset to the selected genes it had, and training raised a `ValueError` later, when it started).
- Warnings point at the line of your code that led to them, also through `piano.model.SCVI` and `piano.model.PIANO`
  (before, some pointed into piano's own files); under the command-line scripts, at the script's line. Backed mode's
  warning about clipped counts, raised as the data loader reads a batch, still points at piano's dataset. The warnings
  now carry the module of your code, so a filter by `module='piano'` no longer matches them: filter by message or
  category instead.
- The README is shorter; installation, usage, the scvi-tools migration guide, the command line, and the classes are
  documented in docs/.

### Removed

- The Composer: `piano.Composer`, `piano.utils.Composer` and the module `piano.utils.composer`, with its constants
  `PIANO_DEFAULTS`, `SCVI_DEFAULTS`, `MODES`, `MATMUL_PRECISIONS` and `DEFAULT_INFERENCE_BATCH_SIZE`, and all its
  methods and attributes (the pipeline `run_pipeline`, `initialize_features`, `prepare_data` and `prepare_model`;
  `train`, `get_latent_representation`, `get_counterfactual`, `save`, `load`, `load_model`, `configure_training`,
  `set_determinism`, `deepcopy_model` and copies). Use `piano.model.PIANO` or `piano.model.SCVI`, which take the
  Composer's setting names (scvi-tools' names, such as `n_latent` for `latent_size`, are aliases). `mode` is the choice
  of class, and `exact=True` is `piano.model.SCVI(exact=True)`. The constructors take the data, covariate and network
  settings, including `copy_adata`, `batchnorm_eps`, `batchnorm_momentum` and `epsilon`, PIANO's `stratify_column` and
  `samples_per_class`, and the runtime settings `memory_mode`, `num_workers`, `compile_model`, `matmul_precision`,
  `deterministic` and `random_seed`; `max_epochs`, `batch_size`, `early_stopping`, `patience`, `min_delta`, `shuffle`,
  `drop_last`, `checkpoint_epochs` and SCVI's `train_size` are `train()` keywords; `lr`, `weight_decay`, the KL
  settings (`max_kld_weight`, `min_kld_weight`, `n_annealing_epochs`) and PIANO's adversary settings
  (`min_adv_weight`, `max_adv_weight`, `n_adv_annealing_epochs`) go to `train(plan_kwargs=...)`. `outdir` is
  `train(checkpoint_dir=...)` (files in the folder itself, not in `checkpoints/`), the training device
  (`configure_training(device=...)`) is `train(accelerator=..., devices=...)`, `early_stopping_metric` is
  `train(early_stopping_monitor=...)`, `load_model(path)` is `load_weights(path)`, the setting attributes are the
  read-only `model.settings`, and `model` is `module`. `unlabeled` (cells without a label are always 'Unknown'),
  `save_initial_weights`, `checkpoint_every_n_epochs` and `run_name` have no counterpart. Files saved by
  `Composer.save` (and `pianist.pkl`) no longer load: to keep a trained model, load its weights into a model class as
  Changed describes ("Models saved by earlier versions").
  - `early_stopping_metric`'s values have new names in `early_stopping_monitor`: 'ref' (the default) is
    'unweighted_loss_train', 'total' is 'train_loss', 'nll' is 'reconstruction_loss_train', 'kld' is
    'kl_local_train' and 'elbo' is 'weighted_elbo_train'; 'adv' has no counterpart.
  - Some defaults differ from those of 0.2's Composer: the network is 3 x 256 with 32 latent dimensions (0.2: 4 x 512,
    with 10 latent dimensions in scVI mode; see Changed); PIANO's KL weight rises to 1.0 over 400 epochs (0.2: to 0.5
    over 200; see Changed); the model classes train on all genes they are given (0.2's PIANO mode selected 4096 highly
    variable genes by default); `deterministic` is False (was True); `memory_mode` None picks 'GPU' when training on a
    GPU and 'CPU' on the CPU (was 'GPU', falling back to 'CPU' with a warning); and training writes no files unless
    `train(checkpoint_dir=...)` is given (0.2 wrote to `outdir='./results/'`).
    - The Composer's `n_top_genes`, `geneset_path`, `hvg_batch_key` and `flavor` have no counterpart: select genes first
      with `piano.highly_variable_genes`, e.g. 0.2's default is
      `piano.highly_variable_genes(adatas, n_top_genes=4096, subset=True)`, adding `batch_key=...` for `hvg_batch_key`.
      For a gene set file, `genes = piano.read_gene_set_genes(adata.var_names, geneset_path)` gives its genes: keep them
      all with `adata[:, genes].copy()` (0.2's choice when `n_top_genes` was None or at least the number of gene-set
      genes), or rank only them by passing `genes=genes` with your 0.2 `n_top_genes` (without it,
      `highly_variable_genes` selects 2000).
  - `piano.model.SCVI` defaults to scvi-tools' settings except for the network, not to those of 0.2's scVI mode: one
    inverse dispersion per gene (`dispersion='gene'`, was 'gene-batch'), the ZINB likelihood (was NB), minibatches of
    128 cells (was 512) and FP32 matmuls (`matmul_precision='highest'`, was 'high' outside exact mode); pass these, and
    the old network, to keep scVI mode's. `SCVI_DEFAULTS` is gone; the command line's `--help` lists the defaults of
    its `--mode scvi`.
- The command-line scripts no longer write `pianist.pkl`: load the run folder's `model/` with the mode's class, e.g.
  `piano.model.PIANO.load(path, adata=adata)`.
- The `unlabeled` keyword of `encode_categorical_covariates` and of the dataset classes of `piano.utils.data`
  (`AnnDataset`, `SparseGPUAnnDataset`, `SparseCPUAnnDataset`, `BackedAnnDataset`), and the datasets' `unlabeled`
  attribute: 'Unknown' is the fixed label of cells without a label, and passing `unlabeled` raises a `TypeError`.
- The example notebook `run_piano_integration.ipynb`, which used the Composer: see the README's quick start and
  `run_piano_integration.py`.
- `piano.streaming_hvg_indices` (also `piano.utils.streaming_hvg_indices`), which selected genes from log-normalized
  backed counts and so differed from Seurat v3: use `piano.highly_variable_genes`, which reads backed AnnDatas in
  chunks. statsmodels, used only by it, is no longer a dependency.
- `EtudeSCVI`'s `exact` argument (passing it raises a `TypeError`): exact scVI mode's model is its own class,
  `ExactEtudeSCVI` (`piano.ExactEtudeSCVI`, `piano.models.ExactEtudeSCVI`), with `EtudeSCVI`'s other arguments.
  `piano.model.SCVI(exact=True)` builds it and trains as before.

### Fixed

- Compiled GPU training in scVI mode with a `batch_key` of a single category (and the default per-gene-and-batch
  dispersion) failed with "CUDA error: misaligned address" in torch.compile's max-autotune matmul benchmarking. Outside
  exact mode, `EtudeSCVI` now takes the only batch's inverse dispersions without a matmul; the values are unchanged.
- `deterministic=True` with `num_workers > 0` failed to start the DataLoader workers under the spawn and forkserver
  start methods (the default on macOS and Windows, and on Linux from Python 3.14), because their seed function could
  not be pickled. It is now a module-level function, which pickles.
- `get_counterfactual` with several labels for a categorical covariate given as an array (a numpy array, or a pandas
  Series, Index or Categorical, e.g. `adata.obs[key].unique()`) failed with numpy's "truth value of an array is
  ambiguous" error; such labels now count as a list, each of the k labels weighted 1/k.
- `get_counterfactual` with a generator of labels for a categorical covariate failed an `assert` saying the list was
  empty (the missing-value check used the generator up); each covariate's labels are now read once, before any check,
  and the checks' errors show them as a list (e.g. `[nan]`). A 0-dimensional numpy array as a label raised a bare
  `TypeError`; it now raises a `ValueError` that names the covariate and the fix, before the other covariate checks.
- The error for an unknown sparse continuous category in `get_counterfactual`'s covariates named the category as if it
  were the covariate; it now names both.
- `get_counterfactual` with no values for a categorical covariate (an empty list, tuple or array, e.g.
  `covariates={key: []}`) failed an `assert` after the data were loaded; it now raises a `ValueError` naming the
  covariate before any data are read.
- The `memory_mode` and `parameterization` errors put every value in quotes, so a non-string such as `None` read as the
  string 'None'; they now show the value as passed (e.g. `None` or `5`).

## [0.2.3] - 2026-12-05

### Added

- Exact scVI mode, `Composer(mode='scvi', exact=True)`: training bit-identical to scvi-tools 1.4.2's `SCVI` given the
  same AnnData, settings and seed (weights, per-epoch metrics, early-stopping epoch and latent representation), on the
  same device type, in every memory mode, with NB or ZINB, the batch, categorical and continuous covariates and early
  stopping. It trains uncompiled in FP32 (`compile_model` and `matmul_precision` default to False and 'highest' there;
  True and 'high' raise), and needs one training AnnData, a `random_seed`, `shuffle=True` and a label for every cell
  in the categorical covariates. See "Exact scVI mode" in the README.
- `Composer.history` in scVI mode: each epoch's metrics, computed and named as scvi-tools' `model.history_`.
- `--mode piano|scvi` and `--exact True/False` in both command-line scripts, for scVI mode and exact scVI mode.

### Changed

- scVI mode computes its epoch metrics and early stopping as scvi-tools does: float32 sums over minibatches, the
  validation ELBO compared in float32 with `min_delta`, and a validation ELBO that is not finite stops training at once
  (before, it counted as an epoch without improvement). The KL weight is computed in scvi-tools' order of operations.
  These change the metrics in the last bits; near the `min_delta` margin this can move the early-stopping epoch or the
  epoch `checkpoint_epochs` keeps as the best.
- `compile_model` defaults to None, which compiles as before (True), except in exact scVI mode.
- `get_latent_representation`'s `batch_size` defaults to None: 4096 as before, or 128 (scvi-tools') in exact scVI mode.
- The command-line scripts leave the training settings not given to the Composer, which uses its mode's defaults; the
  defaults in PIANO mode are unchanged.

## [0.2.2] - 2026-11-07

### Changed

- `get_latent_representation` accepts query cells whose categorical covariate (in scVI mode also `batch_key`) has a
  value not seen in training, e.g. a new dataset's batch mapped onto a trained reference. It used to raise a bare
  `KeyError`. Now it warns once per column, naming each unseen value with its number of cells (so a typo shows), and
  encodes those cells as unlabeled. The latents are the same as with any other label, since the encoder sees the
  counts alone.
- `get_counterfactual` raises a `ValueError` for such cells when `covariates` keeps that covariate (`None`, or a dict
  without the column), since the decoder would see them as unlabeled, not as their own category. With
  `covariates='marginal'`, or a dict that replaces the column, it only warns.
- With `random_seed` set, the model's initial weights depend on `random_seed` alone, in PIANO and scVI mode:
  `prepare_model()` builds the model from torch's generator seeded with `random_seed` and then restores the caller's
  random state. Before, anything drawn between `Composer()` and `prepare_model()` (e.g. a notebook cell, or building
  another Composer first) changed the initial weights and so the trained results for the same seed. Python API users
  who drew random numbers in between get different, now reproducible, results. The command line and `run_pipeline`
  give the same results as before.

### Fixed

- `get_counterfactual(covariates={})` on a model trained without covariates failed with numpy's "need at least one
  array to concatenate". It now returns the reconstruction, as `covariates=None` and `'marginal'` do.
- The test suite passes under pytest 9.2.0. A test fixture that hides the C++ compiler patched torch's
  `config.cpp.cxx` with `monkeypatch`, whose undo deletes that setting since pytest 9.2.0, so 14 later tests failed.
  It now uses torch's own `config.patch`. piano itself was not affected.

## [0.2.1] - 2026-11-06

### Added

- Checkpoints at chosen epochs: `Composer(checkpoint_epochs=[50, 100])` (command line: `--checkpoint_epochs 50 100`, in
  both scripts) saves the weights after exactly 50 and 100 trained epochs to `checkpoints/model_epochs=50.pt` and
  `checkpoints/model_epochs=100.pt`, in PIANO and scVI mode, and the best epoch's weights to `checkpoints/model_best.pt`
  (its number of epochs in `best_epoch`): in PIANO mode the final model's epoch, by the early stopping metric; in scVI
  mode the epoch with the lowest validation ELBO, then scored every epoch. Values must be integers from 1 to
  `max_epochs`, each once (else a `ValueError` at creation). The KL weight warms up over `n_annealing_epochs` (by
  default 200, or 400 in scVI mode), so earlier checkpoints are taken while it still rises. A listed epoch that
  training does not reach (early stopping, or a lowered `max_epochs`) warns, and in scVI mode a validation ELBO that is
  never finite skips `model_best.pt` with a warning. The checkpoints do not change training.
- The last epoch's weights are always saved to `checkpoints/model_last.pt` (the epoch early stopping stopped at, if it
  did). In PIANO mode the final model is the best epoch, so this can differ from `model_checkpoint.pt`. Loading it and
  training again fine-tunes from those weights (the KL warm-up and the optimizer start again); resuming training
  exactly is not supported yet. Train on into a new `outdir` (README, Checkpoints), as the file names are fixed.
- Continuous covariates in scVI mode: `Composer(mode='scvi', continuous_covariate_keys=[...])`, as scvi-tools'
  `SCVI` with `continuous_covariate_keys`. Raw values (not rescaled, as scVI) are appended to the latent at the
  decoder's input; the encoder does not see them. Weights load from and match a scvi-tools VAE with continuous
  covariates. Sparse continuous covariates still raise `NotImplementedError` in scVI mode.
- `--compile_model` (`True`/`False`, default `True`) in both command-line scripts, to turn compilation off.

### Changed

- `compile_model=True` (the default) now compiles the training step on the CPU too, not only on a CUDA GPU, which
  trains faster after a one-off compilation in the first epoch. On the CPU this needs a C++ compiler (`$CXX`, else
  `g++`, or `clang++` on macOS); without one the Composer raises a `RuntimeError` when it is created. Pass
  `compile_model=False` (`--compile_model False` on the command line) for the old behaviour. A GPU memory mode falling
  back to the CPU no longer turns compilation off.
  - Linux usually has `g++` already. On macOS, install the Xcode Command Line Tools (`xcode-select --install`), which
    provide `clang++`; CPU compilation on macOS has not been tested yet. On Windows, torch needs MSVC (`cl`, from
    Visual Studio's C++ build tools); otherwise pass `compile_model=False`.
- A Composer pickled by 0.2.0 (`Composer.save`) lacks the checkpoint settings above, so it cannot be trained again with
  this version: pickles carry no compatibility promise between versions. Its weights (`checkpoints/*.pt`) still load
  with `load_model`.

### Fixed

- The command line's CPU UMAPs crashed with a segmentation fault (no Python error) when the neighbour graph had one
  connected component of about 1.66M-2M cells: umap-learn's spectral start overflows ARPACK's 32-bit indices there.
  The command line now uses piano's copy of `sc.tl.umap` (`piano.utils.scanpy_umap`), which gives the same UMAP and
  uses lobpcg for such components. The GPU path (rapids-singlecell) is unchanged.
- The command line's CPU UMAPs failed on 8,192 cells or more with pynndescent 0.7.0 (`AttributeError: 'csr_array'
  object has no attribute 'getnnz'`, from scanpy 1.11): pynndescent is now pinned below 0.7.

## [0.2.0] - 2026-11-03

### Changed

New training defaults, in the Composer and, where they have the option, both command-line scripts. Pass the old value
to get the old behaviour back:

- Model: 4 hidden layers of 512 units (was 3 x 256): `n_layers=3, n_hidden=256`.
- Batch size 512 (was 128): `batch_size=128`. Data with fewer than 512 training cells needs a smaller `batch_size` or
  `drop_last=False`.
- TF32 matrix multiplications on Ampere and newer GPUs (`matmul_precision='high'`; the command-line scripts already used
  TF32): `matmul_precision='highest'` for full FP32.
- No dropout in the decoder (`decoder_dropout_rate=0`): `decoder_dropout_rate=None` uses `dropout_rate` there, as
  before.
- Constant adversary weight 0.5 (was 1): `min_adv_weight=1, max_adv_weight=1`.
- KL weight annealed to 0.5 over a fixed 200 epochs, then held (was 0.25 over `max_epochs`):
  `max_kld_weight=0.25` and `n_annealing_epochs` equal to `max_epochs`.
- No early stopping (was on in the Composer): `early_stopping=True`.
- 50 training epochs (was 200): `max_epochs=200`.
- Learning rate: still 2e-4, now documented (the README listed 5e-4 by mistake).

Other changes:

- PIANO's ZINB likelihood (`distribution='zinb'`) is computed in plain torch instead of with pyro's
  `ZeroInflatedNegativeBinomial`: the same loss and gradients, but compiled ZINB training (`compile_model=True`) no longer
  splits into many graphs and runs about 25-30% faster. Compiled ZINB results may differ from before by float noise.
- Dependencies: `h5py`, `numba`, `statsmodels`, `tqdm` and `umap-learn`, which piano imports, are now declared; they
  used to arrive only because anndata and scanpy depend on them.
- The command line (`python -m piano`) and `plot_umaps` no longer need faiss, so they work on a plain install; only
  `faiss_knn`, `faiss_umap` and `FAISS_KNN` need it (the `misc` extra); `faiss_knn` and `faiss_umap` say so if it is
  missing.
- `import piano` no longer needs triton, which only the SparseGPU memory mode uses and which exists only on Linux (it
  comes with torch's CUDA builds there): piano now imports and trains in the other memory modes on macOS and Windows.
  `SparseTritonMatrix` loads on first use, and SparseGPU raises an ImportError naming triton if it is missing.
- pandas 3 is not supported yet: piano 0.2.0 requires pandas below 3.
- Packaging: `pyproject.toml` alone configures the build (setuptools 77 or newer), and the wheel holds only the `piano`
  package.

### Added

- `decoder_dropout_rate`: dropout of the decoder layers, separate from `dropout_rate`, which applies to the encoder
  only.
- `matmul_precision` (`'high'` or `'highest'`): the float32 matmul precision of training and inference, set only while
  the Composer runs the model; the command-line scripts no longer change it process-wide.
- scVI mode, `Composer(mode='scvi', batch_key=...)`: scvi-tools' model and training recipe with an NB or ZINB likelihood
  (`distribution='zinb'`), on PIANO's faster training path. Its defaults follow scvi-tools except a 4 x 512 network,
  batch size 512 and TF32; see "scVI mode" in the README.

### Removed

- Support for Composers pickled with PIANO 0.1.x: they lack settings added in 0.2.0 and fail when used. Create and train
  them again with 0.2.0.
- The `pyro-ppl` dependency: piano no longer uses pyro. The tests still compare against it; it is in the `misc` extra.
- `setup.py`: its metadata was already overridden by `pyproject.toml`.

### Fixed

- Categorical covariates work with pandas 3: encoding their labels no longer passes a list to `pd.factorize`, which
  pandas 3 rejects (it raised TypeError when creating the Composer) and pandas 2 warned about. Labels and codes are
  unchanged. Found and fixed by Wen-Jou Chang.

### Security

- `Composer.load` only unpickles the classes a Composer saved by `Composer.save` holds (piano's models and datasets,
  their torch layers, and numpy and pandas objects). A file naming any other class or function raises
  `pickle.UnpicklingError` before that code can run, and tensors load with `torch.load(weights_only=True)`. This is not
  a sandbox: only load files you trust.
