# Changelog

All notable changes to PIANO are listed here, newest first, in the style of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow the package version on PyPI.

## [Unreleased]

### Summary

PIANO 0.3.0 can stand in for scvi-tools and scanpy: see "Moving from scvi-tools and scanpy" in the README, which now
leads with the model classes. In short (the detailed entries follow):

- Added: `piano.model.SCVI` and `piano.model.PIANO`, model classes with the API of scvi-tools' `scvi.model`
  (`setup_anndata`'s arguments in the constructor, `train()`, `get_latent_representation()`, `history`, `save` and
  `load`), where `piano.model.SCVI(exact=True)` is bit-identical to scvi-tools 1.4.2; `piano.settings.seed`;
  `piano.highly_variable_genes` with scanpy's API; `Composer(layer=...)`, scVI mode's `dispersion='gene'` and scVI mode
  without `batch_key`; `Composer(outdir=None)` and `Composer.configure_training()`; `n_adv_annealing_epochs`;
  scvi-tools' `train_size` in `piano.model.SCVI.train()` and scVI mode. The model classes also have:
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
- Changed: the default network is 3 x 256 with 32 latent dimensions everywhere (4 x 512 is recommended for large
  datasets); PIANO mode's KL weight rises to 1.0 over 400 epochs, as in scVI, and the adversary warms up over its own
  200 epochs; the Composer trains on all genes it is given; the command-line scripts train through the model classes,
  print one line of losses per epoch and also save `model/`, and their scVI mode now defaults to the ZINB likelihood;
  several printed warnings are now `warnings.warn` warnings; models saved by earlier versions (piano 0.2 included) may
  no longer load (see Changed for how to keep a trained model).
- Deprecated: nothing.
- Removed: the Composer (`piano.Composer`, the module `piano.utils.composer`), files saved by `Composer.save` and the
  command line's `pianist.pkl`: use `piano.model.PIANO` or `piano.model.SCVI`; `piano.streaming_hvg_indices`: select
  genes first with `piano.highly_variable_genes`.

### Added

- `piano.model.SCVI` and `PIANO` take each setting by piano's name, as the settings view and saves show it:
  `latent_size` and `distribution` in the constructors, `max_kld_weight`, `min_kld_weight` and `n_annealing_epochs` in
  `train(plan_kwargs=...)`, and `patience` and `min_delta` as `train()` keywords. scvi-tools' names (`n_latent`,
  `gene_likelihood`, `max_kl_weight`, `min_kl_weight`, `n_epochs_kl_warmup`, `early_stopping_patience`,
  `early_stopping_min_delta`) stay accepted as aliases, with exactly the same inputs; both names of one setting raise
  a `TypeError`. In `train()`, None by either name is the class's default. The constructors' `latent_size`,
  `distribution` and their aliases default to None, the class's default (32; SCVI 'zinb', PIANO 'nb').
- `get_latent_representation(..., memory_mode=...)` of `piano.model.SCVI` and `PIANO`, and
  `PIANO.get_counterfactual(..., memory_mode=...)`, read the call's cells in the given memory mode, as the Composer's
  methods do; None (the default) keeps the model's memory mode. Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to
  'CPU' and 'SparseCPU' with a warning; 'backed' needs backed AnnDatas, and a model with sparse continuous covariates
  reads only in 'SparseCPU' (else a `ValueError` naming the fix).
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
  `train(shuffle=True, drop_last=None)` of both classes, settings only the Composer could set. `copy_adata=True` copies
  the counts, so later edits of the AnnData do not reach training (default False shares them; with
  `memory_mode='backed'` it has no effect and warns). The network's constants default to each mode's own: PIANO's
  1e-5, 0.1 and 1e-5, and scVI's 1e-3, 0.01 and 1e-4, as scvi-tools. PIANO floors the posterior's standard deviation
  at `epsilon`, and scVI adds it to the posterior variance; with `exact=True` other values train, but no longer match
  scvi-tools. `drop_last=None` keeps the class's default (True for PIANO, False for SCVI). `exact=True` needs
  `shuffle=True`, and `shuffle=False` with `samples_per_class` raises a `ValueError`, as does a last training
  minibatch of 1 cell. The defaults train as before; the model's settings and saves keep these settings, and values
  of the wrong type or out of range raise a `ValueError`.
- `piano.model.PIANO(decoder_dropout_rate=0.0)` sets the dropout of the decoder's hidden layers, as `dropout_rate`
  does for the encoder: a number in [0, 1) (others, None included, raise a `ValueError`); the default 0.0 trains as
  before. The command-line scripts take it as `--decoder_dropout_rate` (PIANO mode only).
- `piano.highly_variable_genes` takes scanpy's `layer`, `flavor` ('seurat_v3' or 'seurat_v3_paper', in any case) and
  `check_values`, and returns and writes the same columns and `uns['hvg']` as `scanpy.pp.highly_variable_genes`, so it
  can replace it on raw counts, for one AnnData or several. 'seurat_v3_paper' orders genes by the number of batches in
  which they are highly variable first, as Seurat's SelectIntegrationFeatures.
- `Composer(layer=...)` reads the raw counts of the training and query AnnDatas from `adata.layers[layer]` instead of
  `adata.X` (default None: X), with the same count checks; a layer that is neither None nor a str, or a missing layer,
  raises a `ValueError` when the Composer is created (a missing query layer, when the query is passed). Backed mode
  reads counts from X on disk, so it raises a `ValueError` with a layer.
- `Composer(dispersion=...)` in scVI mode: 'gene-batch' (the default, as before) keeps one inverse dispersion per gene
  and batch; 'gene' keeps one per gene shared by all batches, scvi-tools' SCVI default, also bit-identically to
  scvi-tools in exact scVI mode. Any case is accepted; scvi-tools' 'gene-label' and 'gene-cell' raise
  `NotImplementedError`, other values a `ValueError`, and in PIANO mode any value but 'gene-batch' raises a `ValueError`
  when the Composer is created. `EtudeSCVI` takes `dispersion`, and `EtudeSCVI.state_dict_from_scvi` maps a scvi-tools
  VAE of either dispersion.
- scVI mode without `batch_key` (in the Composer, and without `--batch_key` in the command-line scripts) puts all cells
  in one batch, as scvi-tools does when `setup_anndata` gets no `batch_key`, also bit-identically in exact scVI mode;
  nothing is added to the AnnData. It used to raise a `ValueError`. `EtudeSCVI` takes `has_batch_column=False` (with
  `n_batch=1`) for an augmented matrix without a batch block.
- `Composer(outdir=None)` writes no files at all: no checkpoint folder, `model_last.pt`, `model_checkpoint.pt` or
  `var_names.csv`; the trained weights and `var_names` stay in the Composer. `save_initial_weights`,
  `checkpoint_every_n_epochs` and `checkpoint_epochs` raise a `ValueError` with `outdir=None` when the Composer is
  created. Before, `outdir=None` wrote the files to a folder named `None`.
- `Composer.configure_training(...)` changes training settings after creation: `max_epochs`, `batch_size`, `lr`,
  `weight_decay`, `min_kld_weight`, `max_kld_weight`, `n_annealing_epochs`, `n_adv_annealing_epochs`,
  `early_stopping`, `patience`, `min_delta`, `memory_mode`, `device`, `outdir`, `checkpoint_epochs` and `train_size`
  (keyword-only). Settings left out keep their values; None raises except for `outdir`, `checkpoint_epochs` and
  `train_size`. Every creation check runs again on the merged settings, with the creation messages, and a call that
  raises changes nothing. `memory_mode` cannot change after `prepare_data()` (nor to or from 'backed' after
  `initialize_features()`); a new `device` moves a built model, a CUDA index the machine lacks raises a `ValueError`,
  and with `compile_model` a move to the CPU runs the creation check for a C++ compiler. No random state changes.
- `Composer(n_adv_annealing_epochs=...)` (command line: `--n_adv_annealing_epochs`), also in `configure_training`:
  the number of epochs over which PIANO mode's adversary weight warms up from `min_adv_weight` to `max_adv_weight`
  (default 200, the earlier length; 0 or more). Before, the adversary warmed up over `n_annealing_epochs`. scVI mode has
  no adversary, so a value other than None raises a `ValueError` there.
- `Composer(train_size=...)`, also in `configure_training`: the fraction of the cells scVI mode's split trains on, as
  scvi-tools' `train_size`. None (the default) is scVI's default split, as before (90%, with a last training minibatch
  of 1 or 2 cells moved to the validation cells without `drop_last`); a number in (0, 1] trains on ceil(train_size *
  cells) cells and moves none, as scvi-tools, also bit-identically in exact scVI mode. Other values (booleans and
  strings included), a split whose last training minibatch holds 1 cell without `drop_last`, and in PIANO mode any value
  but None raise a `ValueError`.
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
  for the cells given to `load`. The no-GPU warning of `accelerator='auto'` now says "using the CPU" (it is also given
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
  `get_latent_representation()`, save and load), so SCVI scripts that use the shared keys run by changing the class
  name (scVI-only arguments such as `labels_key`, `exact`, `dispersion` or a `train_size` are not
  accepted), with PIANO's defaults
  (`train()`: 512 cells per minibatch, 50 epochs). `batch_key` is the first categorical covariate (used once, with a
  warning, if also in `categorical_covariate_keys`); PIANO's options keep the Composer's names; `dispersion` raises a
  `ValueError`; `history` is None; `get_counterfactual()` is exposed and `get_normalized_expression()` raises
  `NotImplementedError` pointing to it. The KL and adversary weights are training settings, set in
  `train(plan_kwargs=...)`: the KL keys and the adversary keys `min_adv_weight`, `max_adv_weight` and
  `n_adv_annealing_epochs`. Each `train()` call starts from PIANO's defaults. The Composer's names `min_adv_weight`,
  `max_adv_weight` and `n_adv_annealing_epochs` given to the constructor raise a `TypeError` naming the `plan_kwargs`
  key.
- `train()` of piano's model classes prints one line per epoch to stdout, flushed: `Epoch n/N:` (counted from 1
  within each call, N = `max_epochs`), the epoch's losses (`piano.model.SCVI`: the training loss, its reconstruction
  and KL parts, and the validation ELBO on epochs that score it, with early stopping or `checkpoint_epochs`;
  `piano.model.PIANO`: the Composer's total, ELBO, reconstruction, KL, adversary and unweighted losses), the KL (and
  adversary) weight and the epoch's time in seconds; the Composer's other notes stay quiet. The error raised when
  scVI-mode training diverges counts epochs from 1, as the epoch lines and `best_epoch` do.
  `train(enable_progress_bar=False)` turns off all training output. The progress bar over each epoch's minibatches is
  off by default and shown, on stderr with the same `Epoch n/N` label, with the new
  `train(show_minibatch_progress=True)`, which raises a `ValueError` with `enable_progress_bar=False` or for a value
  that is not a bool. `Composer.train` prints as before.
- The command-line scripts (`python -m piano` and `run_piano_integration.py`) train through `piano.model.PIANO`
  (`--mode piano`) or `piano.model.SCVI` (`--mode scvi`), with the same settings as before, apart from `--batch_key` in
  PIANO mode (below), and also save the trained model to `model/` in the run folder (load it with the mode's class's
  `load`). The checkpoint files, latents, plots and benchmarking outputs are written as before.
- `--show_minibatch_progress True/False` in the command-line scripts (default False) shows the progress bar over each
  epoch's minibatches, labeled with the epoch lines' `Epoch n/N`.
- `notes=False` in `to_stored_csr`, `to_stored_dense` and the in-memory dataset classes of `piano.utils.data` leaves
  out their notes on how the counts are stored (warnings are still given); piano's model classes use it.

### Changed

- The command-line scripts' scVI mode (`--mode scvi`) now defaults to the ZINB likelihood, as `piano.model.SCVI` and
  scvi-tools do (previously 'nb'); pass `--distribution nb` for the old default. The scripts pass each setting by
  piano's name, and accept scvi-tools' names as alias flags (`--n_latent`, `--gene_likelihood`, `--max_kl_weight`,
  `--min_kl_weight`, `--n_epochs_kl_warmup`, `--early_stopping_patience`, `--early_stopping_min_delta`); giving a flag
  and its alias is a usage error. The new `--min_kld_weight` (default 0) sets the KL weight's starting value.
- `mc_samples` of `get_counterfactual` (the Composer's and `piano.model.PIANO`'s) and the Composer's
  `get_latent_representation` must be an integer: bools and floats raise a `ValueError`, as negative numbers did.
- The errors of the restricted unpickler of `Composer.load` say "piano refuses to ..." (e.g. "piano refuses to
  unpickle ..." and "piano refuses to load the tensors ..."); they said "Composer.load refuses to ...". `Composer.load`
  still raises `pickle.UnpicklingError` for refused pickles; the model classes' `load` raises `ValueError`.
- An empty list or tuple of AnnDatas raises a `ValueError` naming the fix in the Composer (it was an
  `AssertionError`), `piano.model.SCVI`, `piano.model.PIANO` and their `load()`, whose `adata` is checked as at
  creation: also a `TypeError` for an entry that is not an AnnData. The `TypeError` for such an entry now says "piano
  takes AnnData objects" (it said "Composer").
- Setting a Composer setting by assignment (e.g. `pianist.max_epochs = 100`) runs the checks of creation and
  `configure_training`: a value they refuse, or None for one of `configure_training`'s settings, raises the same error
  and leaves the setting unchanged (it used to be stored and fail later, or not at all); settings that have no check at
  creation are still stored as given. A memory mode is taken in any case
  and falls back without a GPU, with a warning. `mode`, `exact` and `batch_key` are fixed at creation and
  `categorical_covariate_keys` is read-only: writing them raises a `ValueError` (create a new Composer instead).
  `set_determinism(random_seed=..., deterministic=...)` checks its values the same way.
- The network settings `n_hidden`, `n_layers`, `latent_size`, `adversarial`, `dropout_rate`, `decoder_dropout_rate`,
  `batchnorm_eps`, `batchnorm_momentum` and `epsilon` are now Composer attributes, and writing them (or
  `distribution`) changes `model_kwargs` for the next `prepare_model()`. `model_kwargs` is a read-only mapping, not a
  dict: changing it in place, `copy.deepcopy`, pickling or JSON-encoding it raise a `TypeError` (copy it with
  `dict(pianist.model_kwargs)`; pass one-off changes to `prepare_model(**model_kwargs)`).
- `sparse_continuous_covariate_keys` reads back as a new list of tuples, not the list given.
- The device is read from where the model's weights are, never stored apart from them: `pianist.device` and the
  PyTorch modules' `device` (`Etude`, `EtudeSCVI`: now the device of their parameters) are a `torch.device` in
  canonical form once a model exists, e.g. `torch.device('cuda', 0)` (a bare 'cuda' is the current CUDA device) or
  `torch.device('cpu')`, instead of the value given; `pianist.device` is `None` before `prepare_model()` builds the
  model (it is built on the device given to `configure_training(device=...)`, by default a CUDA GPU if there is one).
  They no longer equal a string such as 'cpu' (compare `.type`), messages print e.g. `cuda:0`, and assigning
  `pianist.device` or a module's `device` raises AttributeError: move with `configure_training(device=...)` or
  `model.to(device)`; `train()` trains where the weights are and no longer moves them back to the device last given to
  `configure_training`.
- `Composer.configure_training(...)` on a Composer without training AnnDatas (loaded by `Composer.load`, or a copy)
  now sets `batch_size`, `early_stopping`, `checkpoint_epochs`, `memory_mode` and `train_size` instead of raising a
  `ValueError`, checking their values only (assignment does the same). With training AnnDatas these settings are still
  checked against the cells when they change, and `train()` checks them again before training.
- When one call has several problems, which error or warning comes first can change: at creation, settings errors
  come before AnnData errors, the creation warnings (`batch_key` unused in PIANO mode, scVI's one-epoch default, no
  adversary to train, `stratify_column` without `samples_per_class`) after the AnnData checks, and the GPU fallback
  warning first; the checks of settings against the cells come after the value checks. Single errors keep their
  messages, except that `configure_training(max_epochs=0)` with `checkpoint_epochs` set now names `max_epochs`, and
  `checkpoint_epochs` messages show a tuple given as a list. The `stratify_column` warning now points at the caller's
  line.
- Exact scVI mode (`exact=True`) trains on one AnnData. If a Composer or `piano.model.SCVI` in exact mode is given
  several AnnDatas that also have other problems, those other errors (and any covariate warnings) now come first, and
  the one-AnnData error last. The error messages themselves are unchanged.
- The Composer's encoding attributes (`var_names`, `input_size`, `obs_encoding_dict`, ..., `categorical_mask`),
  `adata` and `train_adataset` are read-only, and the encodings hold plain Python values: codes are `int` instead of
  numpy integers (so the printed "Encoding covariates with" note shows plain numbers), and `var_names` no longer keeps
  the name of the AnnData's gene index. A second `prepare_data()` returns the training dataset it built before instead
  of building a new one. Calling `initialize_features()` again keeps the training AnnDatas it prepared and drops that
  dataset: `train_adataset` is None and `memory_mode` can change until the next `prepare_data()`.
  `initialize_features()` returns None instead of True. After `initialize_features()`, writing a new `copy_adata` or
  `layer` raises a ValueError while the Composer holds the training AnnDatas it prepared (they are prepared once, so
  it would have no effect): set them before it, or create a new Composer. A Composer from `Composer.load` holds none,
  so its `layer`, used for queries, can still change. A saved Composer holds its encodings as one object and no longer
  holds a dataset builder.
- The Composer's `exact_training_rng_state`, torch's CPU generator state right after `prepare_model()` built the model,
  is kept in every mode, not only in exact scVI mode (so a saved Composer holds it in every mode). It is read-only and
  returns a copy, so changing the array changes nothing; before a model is built it is None.
- `piano.utils.scvi_mode` moved into the package-private `piano.core`, so importing it fails. The command line's
  `--help` lists scVI mode's defaults, and `piano.model.SCVI`'s signature lists its own.
- Every Composer has `train_indices` and `validation_indices` (None until scVI mode splits the cells). In PIANO mode
  `checkpoint_path` is set when a training call ends, not when it starts, so a call that fails keeps the previous
  call's `checkpoint_path` (as it already kept `best_epoch`); the model's weights and `train_adata_loader` are those of
  the failed call.
- scVI mode keeps its training loader in `train_adata_loader`, as PIANO mode does (it stayed None). As in PIANO mode,
  `checkpoint_path` is set when a training call ends, so a call that fails keeps the previous call's `history`,
  `best_epoch`, `train_indices`, `validation_indices` and `checkpoint_path` (it left a partial history); the model's
  weights and `train_adata_loader` are those of the failed call.
- Models saved by earlier versions of piano (piano 0.2 and development versions of 0.3.0) may no longer load. To keep
  a trained model, load it with the version that saved it and save its weights with
  `torch.save(pianist.model.state_dict(), path)` (or use the training run's `model_checkpoint.pt`), then create a
  Composer with the same settings (including the network: `n_hidden`, `n_layers`, `latent_size`, as in the old
  `pianist.model_kwargs`) on the same training data subset to the model's genes (the old `pianist.var_names`), call
  `pianist.prepare_model()` and then `pianist.load_model(path)`. For a PIANO-mode model, whose network is unchanged,
  `piano.model.PIANO` does the same: build it on the same genes with the same settings, including the network
  (`n_hidden`, `n_layers`, `n_latent`), the same `categorical_covariate_keys` in the same order without `batch_key`
  (in 0.2 the batch was one of them) and the same category labels, and call `model.load_weights(path)`.
- PIANO mode's KL schedule is scVI's: `max_kld_weight` defaults to 1.0 (was 0.5) and `n_annealing_epochs` to 400 (was
  200), in the Composer and the command-line scripts. With both left at their defaults and `min_kld_weight` 0 (its
  default), the slope is the same, so training up to 200 epochs, including the default 50, is unchanged; runs past 200
  epochs keep raising the KL weight to 1.0 instead of holding it at 0.5. With a nonzero `min_kld_weight`, or with only
  one of the two changed from its default, the weights change: e.g. `n_annealing_epochs=max_epochs` now anneals to
  1.0, and an explicit `max_kld_weight` rises at half the earlier slope. Pass `max_kld_weight=0.5,
  n_annealing_epochs=200` for the earlier schedule.
  `n_annealing_epochs` no longer sets the adversary's warm-up, which keeps its 200 epochs (`n_adv_annealing_epochs`).
- In PIANO mode, the command-line scripts' `--batch_key` now also changes the model: it is the first categorical
  covariate, as in `piano.model.PIANO` (before, it only chose the batches of gene selection and benchmarking). Runs
  that list the batch first in `--categorical_covariate_keys` (or only there) train the same model as before; runs
  that list it later, or not at all, train another model.
- In scVI mode, the command-line scripts stop with a usage error, before reading any data, for PIANO-only flags given
  away from their defaults (`--adversarial True`, `--parameterization`, `--min_adv_weight`, `--max_adv_weight`,
  `--n_adv_annealing_epochs`, `--stratify_column`, `--samples_per_class`); before, the Composer raised for them
  after the data were loaded.
- The command-line scripts print each epoch's losses on one line, as `train()` of the model classes does (`Epoch n/N:`
  counted from 1, the mode's losses, the KL (and in PIANO mode the adversary) weight and the epoch's time; in scVI mode
  also the training loss, and the validation ELBO on epochs that score it), and print piano's notes, which the model
  classes keep quiet: the device and settings line, the compiling note, the early stopping and best epoch notes, the
  paths of saved checkpoints and the notes on how the counts are stored, with epochs counted from 1 as in the epoch
  lines. The progress bar over each epoch's minibatches is off by default:
  `--show_minibatch_progress True` shows it.
- The UMAP plots made after training (of the latent and counterfactual representations) shuffle their points in
  another order than in 0.2.3, reproducible for a `--random_seed`.
- Without a GPU, the command-line scripts' GPU `--memory_mode` (the default 'GPU', or 'SparseGPU') falls back to its
  CPU counterpart with one warning naming the `--memory_mode` to pass.
- Counts above 65535 in an in-memory AnnData, a query AnnData with other genes or another gene order, and
  deterministic training with CUDA already in use now warn with `warnings.warn` (a `UserWarning`) instead of printing a
  "Warning:" line.

- The Composer's note that `adversarial=True` has no effect without categorical covariates (and is turned off) is now
  a `UserWarning` (`warnings.warn`) instead of a printed "Warning:" line.
- `Composer.prepare_model()` no longer prepares the training data (it called `prepare_data()`): it builds the model
  from the sizes `initialize_features()` found, calling that if needed, so `get_latent_representation()` works without
  building a training dataset. `train()` prepares the data if needed, as before, with the same results.

- The default network is 3 hidden layers of 256 units with 32 latent dimensions in both modes, also in exact scVI mode,
  the command-line scripts and `Etude`/`EtudeMuTheta` (was 4 x 512, with 32 latent dimensions in PIANO mode and 10 in
  scVI mode). Pass `n_layers=4, n_hidden=512` (and `latent_size=10` in scVI mode) for the old network; it is
  recommended for larger datasets such as whole-brain integrations. `EtudeSCVI` keeps scvi-tools' defaults (1 x 128, 10
  latent dimensions); the Composer always passes its own.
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
  cells raises a `ValueError` when the Composer is created (for a query, when it is passed) and in
  `piano.highly_variable_genes`: write the subset to a new file, e.g. `adata[cells].copy(filename='subset.h5ad')`.
- The Composer trains on all genes of the AnnDatas it is given, in both modes. Before, a PIANO-mode Composer selected
  4096 highly variable genes by default; it now trains on every gene, which takes more memory and time on AnnDatas
  that were not subset to selected genes: select genes first, e.g.
  `piano.highly_variable_genes(adatas, n_top_genes=4096, batch_key='batch', subset=True)`, then create the Composer.
- Several training AnnDatas must have the same genes in the same order, else a `ValueError` when the Composer is
  created; before, the first AnnData's genes were used and the other AnnDatas' extra genes left out silently, and a
  missing gene raised only when the genes were selected. Query AnnDatas still need only contain the model's genes.
- The Composer warns when it is created if a training AnnData has a boolean `var['highly_variable']` column with at
  least one False value, since it trains on all genes, not only those marked; a column of another dtype is not read
  as a mask and gives no warning.
- The Composer no longer warns when it shares the counts of an in-memory training AnnData (not a view); it still
  shares them (documented: do not change `adata.X` in place while using the Composer, or pass
  `copy_adata=True`).
- The command-line scripts subset every training file to the selected genes in the same order, and no longer pass
  `n_top_genes` or `hvg_batch_key` to the Composer; the genes they select are unchanged. A training file without all
  the selected genes raises a `ValueError` right after gene selection (before, it was subset to the selected genes it
  had, and the Composer raised a `ValueError` later, when training started).
- Warnings point at the line of your code that led to them, also through `piano.model.SCVI` and `piano.model.PIANO`
  (before, some pointed into piano's own files); under the command-line scripts, at the script's line. Backed mode's
  warning about clipped counts, raised as the data loader reads a batch, still points at piano's dataset. The warnings
  now carry the module of your code, so a filter by `module='piano'` no longer matches them: filter by message or
  category instead.
- `get_counterfactual(covariates={key: np.array(['marginal'])})`, a one-element array holding `'marginal'`, averaged
  over the categories; it is now the label `'marginal'` (which raises unless it is a training label), as the list
  `['marginal']` already was. Pass the string `'marginal'` to average.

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
- The example notebook `run_piano_integration.ipynb`, which used the Composer: see the README's quick start and
  `run_piano_integration.py`.
- `piano.streaming_hvg_indices` (also `piano.utils.streaming_hvg_indices`), which selected genes from log-normalized
  backed counts and so differed from Seurat v3: use `piano.highly_variable_genes`, which reads backed AnnDatas in
  chunks. statsmodels, used only by it, is no longer a dependency.
- The Composer's gene selection arguments `n_top_genes`, `geneset_path`, `hvg_batch_key` and `flavor`: passing any of
  them, even None, raises a `ValueError` when the Composer is created, naming them and the fix: select genes first with
  `piano.highly_variable_genes(adatas, n_top_genes=4096, batch_key='batch', subset=True)`, or subset every AnnData to a
  gene list with `adata[:, genes].copy()` (for a gene set file, `genes = piano.read_gene_set_genes(adata.var_names,
  path)`). The Composer's parameters after `exact`, from `copy_adata` on, moved position, as did those after
  `n_annealing_epochs`, where `n_adv_annealing_epochs` was added, and those after `drop_last`, where `train_size` was
  added: pass them by keyword.
- `n_top_genes` from `piano.utils.scvi_mode.SCVI_DEFAULTS` (the module is now `piano.core.scvi_mode`), which no
  Composer reads any more.
- `EtudeSCVI`'s `exact` argument (passing it raises a `TypeError`): exact scVI mode's model is its own class,
  `ExactEtudeSCVI` (`piano.ExactEtudeSCVI`, `piano.models.ExactEtudeSCVI`), with `EtudeSCVI`'s other arguments.
  `Composer(mode='scvi', exact=True)` and `piano.model.SCVI(exact=True)` build it and train as before.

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
