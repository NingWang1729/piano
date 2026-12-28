# Using PIANO's model classes

This guide shows how to train, use, and save `piano.model.PIANO` and `piano.model.SCVI`. To port code from
scvi-tools, see [Moving from scvi-tools and scanpy](scvi_tools_migration.md).

## The two model classes

- `piano.model.PIANO` trains PIANO's own model. It is a variational autoencoder whose encoder reads the counts and the
  covariates. It also has an adversary on the categorical covariates, and a generalized linear model of weights for
  each gene that keeps the covariates' effects out of the latent space.
  - PIANO treats every categorical covariate alike, the batch included, so pass the batch in
    `categorical_covariate_keys`. It also accepts `batch_key`, for scripts written for scVI, and makes it the first
    categorical covariate.
  - Its `get_counterfactuals()` gives batch-corrected or counterfactual counts.
- `piano.model.SCVI` trains scvi-tools' SCVI model. With `exact=True` it is bit-identical to scvi-tools 1.4.2. See
  [Exact mode](scvi_tools_migration.md#exact-mode).
- Both classes take the same calls. A script for `piano.model.SCVI` that uses only the keywords both classes share
  runs with `piano.model.PIANO` once you change the class name.

What the two classes share:

- Each model is built when you create it, so `get_latent_representation()` works before training too. It is built
  from `piano.settings.seed`, which is read at each construction. A `random_seed=` argument takes precedence.
- Nothing is written into the AnnData. Training writes no files unless you give `train(checkpoint_dir=...)`.
- Only `max_epochs` can be positional in `train()`. For example, use `model.train(20, accelerator='cpu')`.
  Unknown keywords in the constructor, `train()`, or `get_latent_representation()` raise `TypeError`.
  Unsupported keys inside `plan_kwargs` raise `NotImplementedError`.
- Arguments are checked when you give them. A value of the wrong type, or out of its range, raises a `ValueError` that
  names the argument. For example, the str 'False' is the wrong type for a True/False argument, and so is 2.0 for an
  integer.

The constructor options specific to `piano.model.PIANO` include `decoder_dropout_rate`, `layer_norm`, `count_thinning`, `input_dropout_rate`,
`panel_dropout_rate`, `adversarial`, `parameterization`, `sparse_continuous_covariate_keys`, `stratify_column`, and `samples_per_class`.

PIANO does not accept `exact` or `dispersion`. Its `train()` takes `train_size` only as None and does not take
`early_stopping_monitor='elbo_validation'`. Its `history` is None.

## Settings and defaults

See [model defaults](defaults.md) for the Python and CLI settings, the scvi-tools
comparison and [accepted aliases](defaults.md#setting-names-and-aliases).

For large datasets such as whole-brain data, consider a larger network
(`n_layers=4, n_hidden=512`). Without categorical covariates, PIANO warns and disables
the adversary when `adversarial=True`. See [KL and adversary weights](#kl-and-adversary-weights)
for the training schedules.

## Preparing the data

### Counts

The model classes train on raw counts, in `adata.X` or in a layer. If the raw counts are in a layer, pass its name.
For example, if `adata.layers['counts']` holds the raw counts and X holds normalized data, pass `layer='counts'`.
Training and query AnnDatas then use that layer as their counts.

- Counts can be very large, so in memory a training AnnData that is not a view shares its counts with the model,
  instead of copying them. Don't change `adata.X`, or the layer trained on, in place while you use the model. Views
  are copied.
- `copy_adata=True` copies the counts instead, which takes more memory. A layer is shared or copied just as X would
  be. In backed mode `copy_adata` has no effect, and warns.
- In memory, the model classes store integer counts as 16-bit integers. Counts above 65535 are clipped, with a
  warning.

### Gene selection

The model classes train on all genes of the AnnDatas you give them, so select genes first. Training on every gene of
an AnnData that was not subset takes more memory and time.

```python
piano.pp.highly_variable_genes(adata, n_top_genes=4096, layer='counts', batch_key='batch', subset=True)
```

- `piano.pp.highly_variable_genes` computes scanpy's 'seurat_v3' and 'seurat_v3_paper' flavors on raw counts. It also
  takes a list of AnnDatas, in memory or backed, and selects genes jointly without concatenating them.
- Backed AnnDatas are read from disk in chunks. A backed AnnData's layer, though, is read into memory.
- For a gene-subset view of a backed AnnData, annotate the full backed AnnData (`inplace=True`) before you take the
  view. Or use `inplace=False`.
- A curated gene list is a text file with one gene name per line. To use one, you can subset every AnnData to
  `genes = piano.utils.read_gene_set_genes(adata.var_names, path)` with `adata = adata[:, genes].copy()`. Or rank
  highly variable genes within the list with `piano.pp.highly_variable_genes(..., genes=genes)`.
- By default, several training AnnDatas must have the same genes in the same order.
- Creating a model warns if a training AnnData has a boolean `var['highly_variable']` column with False values,
  because that is a mask that was not applied. A column of another dtype is not read as a mask, and does not warn.

### Different gene panels

Suppose you have two AnnData objects or AnnTile datasets. In `single_cell_data`, the
`platform` column in `.obs` contains `single_cell` and the measured genes are A and B.
In `spatial_data`, the label is `spatial` and the measured genes are B and C.

If each dataset contains only its measured genes, pass
`PIANO([single_cell_data, spatial_data], batch_key='platform', gene_availability='auto')`.
If you have already padded both datasets to the same columns, use the labels in
`.obs['platform']` as keys and list the genes measured in each batch explicitly.

```python
panels = {'single_cell': ['A', 'B'], 'spatial': ['B', 'C']}
model = PIANO([single_cell_data, spatial_data], batch_key='platform', gene_availability=panels)
```

A zero count alone cannot tell PIANO whether a gene was measured.
Every input gene must be measured in at least one training batch.
List only training batches. A batch that appears only in a latent query needs no entry and is rejected
if included in the mapping.

Use the default negative binomial distribution and `parameterization='mu-theta'`. During training,
PIANO encodes the union in first-seen order with unmeasured counts set to zero. The joint decoder
normalizes over measured genes in each cell and excludes unmeasured genes from the loss.

`get_latent_representation()` uses the training panels to mask unmeasured entries. With an explicit
query, `get_latent_representation(adata)` uses every supplied model gene and ignores batch labels
and covariates. Replace nonzero placeholders in padded queries with zeros before calling it.
A query containing only A and C is valid even though neither training panel measured both genes.
Check embedding quality on held-out cells when the query differs from the training panels.

For `get_counterfactuals`, supply known batch labels and all genes measured in those batches.
The original batch labels identify the measured genes even when you request a different target batch.

With `get_counterfactuals(covariates=None)`, genes outside the cell's panel have zero output.
A target batch predicts its own genes. A mixture of batches predicts their union, and the default marginal
predicts all genes. Each draw is scaled so that the predicted total on genes shared with the source
matches the observed count on those genes. An empty overlap or zero predicted mass raises an error.
A shared count of zero yields zero predictions. Small overlaps can give unstable estimates.

## Covariates

- `categorical_covariate_keys` lists the obs columns of categorical covariates.
  - For `piano.model.PIANO`, the batch is one of them, and `batch_key` becomes the first. If you also list the batch
    key among them, you get a warning, and it is used once.
  - For `piano.model.SCVI`, `batch_key` is scVI's batch, and `categorical_covariate_keys` holds the other covariates.
    Without `batch_key`, all cells are one batch.
- `continuous_covariate_keys` lists the obs columns of continuous covariates. The model classes use them as given,
  without scaling or centering them, so normalizing them beforehand is up to you.
- `sparse_continuous_covariate_keys` lists pairs of a category column and a value column, such as a drug and its dose.
  Only `piano.model.PIANO` takes them, and only `memory_mode='SparseCPU'` reads them. Other memory modes raise a
  `ValueError`.
- Pass the categorical and continuous keys as lists of column names. A tuple, pandas Index, or one-dimensional numpy
  array also works. A single str or a set raises a `ValueError`.
- List each key or pair once. A column also cannot be both a categorical covariate (or `batch_key`) and a continuous
  one (or a pair's value column). Either mistake raises a `ValueError`.

Labels and missing values:

- Cells with the value 'Unknown' have no label. The value must be this exact string, and it is case-sensitive. Cells
  with a missing value have no label either. The covariate of a cell without a label is all zeros, and missing values
  also give a warning. `exact=True` needs a label for every cell.
- For explicit queries, `get_latent_representation` ignores batch labels and covariates, including unseen categories.
  `get_counterfactuals` raises a `ValueError` for unseen categories unless `covariates` replaces that covariate.
  With gene panels, the original batch label must always be known so PIANO can identify the source panel.
  'marginal' replaces every categorical covariate. A dict that names a sparse continuous covariate's category column
  replaces that covariate.
- A categorical column must hold one kind of value, so not both 1 and '1'. Otherwise you get a `ValueError`.
  Integers mixed with floats, or floats that are not whole numbers, give a warning.
- A column with no labeled value in any training AnnData raises a `ValueError`.
- Categories are numbered in the order of their labels sorted as text, counting only labels that cells have. With
  `exact=True`, they are numbered in pandas' category order, as scvi-tools numbers them.

## Memory modes

`memory_mode` sets where the training data are held. Case doesn't matter. None, the default, picks 'GPU' when training
on a GPU and 'CPU' when training on the CPU.

| Memory mode | Counts held | Notes |
|---|---|---|
| `'GPU'` | dense, in GPU memory | |
| `'SparseGPU'` | sparse (CSR), in GPU memory | |
| `'CPU'` | dense, in CPU memory | `num_workers` allowed |
| `'SparseCPU'` | sparse (CSR), in CPU memory | `num_workers` allowed; the only mode for `sparse_continuous_covariate_keys` |
| `'backed'` | on disk, in the .h5ad file | `num_workers` allowed; AnnDatas read with `anndata.read_h5ad(path, backed='r')`; no `layer` |

- `train(accelerator='cpu')` trains on the CPU even on a machine with a GPU. The data are then held in CPU memory.
  `memory_mode=None` picks 'CPU', and an explicit 'CPU' or 'SparseCPU' is kept. An explicit 'GPU' or 'SparseGPU'
  raises a `ValueError` that names the fix, which is to pass `memory_mode='CPU'` or None to the constructor.
- A model built with 'GPU' or 'SparseGPU' can be loaded on the CPU, with `load(..., accelerator='cpu')` or on a
  machine without a GPU. It then switches to 'CPU' or 'SparseCPU', with a warning. A later save keeps the CPU memory
  mode. To train in GPU memory again, build a new model, which starts from new weights.
- Backed mode reads the counts from disk, and a `layer` raises a `ValueError`.
- A view of a backed AnnData that keeps every cell in order, such as `adata[:, adata.var['highly_variable']]`, is read
  with only its genes. This holds for training and for queries.
- A view of a backed AnnData that drops, reorders, or renames cells raises a `ValueError`. Write such a subset to a new
  file instead, e.g. with `adata = adata[cells].copy(filename='subset.h5ad')`, which returns the subset backed.
- An inference call that reads its cells in a GPU memory mode uses 0 workers. It warns if `num_workers` is a number
  above 0.
- The inference methods take their own `memory_mode`, which says where that call reads its cells from. None, the
  default, means the model's memory mode. Without a GPU, GPU modes fall back to CPU ones, with a warning.

### DataLoader workers

`num_workers` sets how many worker processes read the training data while the model trains. The default, 'auto',
picks the number for each run from the device the model trains on, the memory mode, and the number of CPUs the
process may run on (its CPU affinity). On a cluster, that is the CPUs the job was given, not all the CPUs of the
machine. A container's CPU quota is not counted, so in a container limited to a few CPUs, pass a number.

| Training device | Memory mode | `num_workers='auto'` uses |
|---|---|---|
| CPU | any | 0 |
| GPU | 'GPU', 'SparseGPU', or 'CPU' | 0 |
| GPU | 'SparseCPU' | 2 with 12 or more CPUs, else 0 |
| GPU | 'backed' | 1 fewer than the CPUs, at least 2 and at most 32; 0 with a single CPU |

Workers help only when building a minibatch takes long enough to keep the GPU waiting. On the CPU they would take CPUs
away from training itself. The GPU memory modes hold the data on the GPU, which worker processes cannot use, and
'CPU' builds its minibatches quickly enough on its own. 'SparseCPU' builds dense rows from sparse ones, which gains a
little from a couple of workers on a machine with many CPUs and is slower with workers on one with few. Backed mode
reads every minibatch from disk, so it trains much faster with about one worker per CPU. It leaves one CPU to the
training process itself.

A number, such as `num_workers=4`, is used as given and overrides 'auto'. A number above 0 is allowed only in the CPU
memory modes. In 'GPU' or 'SparseGPU', or with `memory_mode=None` on a machine with a GPU, it raises a `ValueError`.
Inference calls resolve 'auto' the same way, from the call's memory mode and the device the model is on. They start
their workers anew for each call, which takes a moment, so a model meant for many small queries in backed mode on a
GPU is faster built with `num_workers=0`. The model's settings keep 'auto', and so does a saved model. The command
line prints the number used in the line that starts training.

The number of workers can change the order in which the cells are drawn. By default, with `deterministic=False`,
the workers are kept from one epoch to the next, which saves the time to start them. The order of the batches after
the first epoch then depends on whether there are workers. So the same seed can train a slightly different model on
machines with different numbers of CPUs, since 'auto' picks the workers from the CPUs. With `deterministic=True`,
the loader seeds its own random generator and starts the workers anew each epoch, and the same seed trains the same
model with any number of workers.

## Devices

- The model stays on the CPU until `train()` or `load_weights()` moves it.
- `accelerator` is 'auto', 'gpu', 'cuda', or 'cpu', and case doesn't matter. Other values raise a `ValueError`, and
  scvi-tools' 'tpu', 'mps', and 'hpu' raise a `NotImplementedError`.
- `accelerator='auto'` without a GPU uses the CPU, with a warning. `accelerator='gpu'` without a GPU raises a
  `ValueError`.
- `devices` is 'auto', 1, or `[i]`. As in scvi-tools, an integer is a number of devices, and only 1 is supported. To
  pick a GPU, pass `devices=[i]`. Several devices raise an error.
- A device you choose in `train()` with `accelerator` or `devices` sticks. Later `train()` calls that leave both at
  'auto' train with the same accelerator and devices. Without a choice, each call trains on the default device. A
  call that raises keeps the earlier choice.
- A save keeps no device choice. But a device you choose with the `accelerator` or `device` of `load()` or
  `load_weights()` sticks in the same way.

## Training

### Minibatches and optimizer

- Training uses minibatches of `batch_size` cells. The default `'auto'` selects 512 for PIANO and SCVI,
  or 128 for SCVI with `exact=True`.
- PIANO drops the last incomplete minibatch of each epoch. So if your data have fewer cells than `batch_size`, you
  get a `ValueError`. Pass a smaller `batch_size`, or `train(drop_last=False)`.
- `piano.model.PIANO` trains with AdamW, with learning rate 2e-4, torch's eps 1e-8, and no weight decay. You set the
  learning rate with `plan_kwargs={'lr': ...}`.
- `piano.model.SCVI` trains as scvi-tools does, with Adam, lr 1e-3, weight decay 1e-6, and eps 0.01.
- `dropout_rate` (0.1) is the dropout of the encoder layers only. `decoder_dropout_rate` (PIANO only, 0 by default)
  is that of the decoder layers. The adversary has no dropout.
- Set `layer_norm=True` to normalize each cell across hidden units before batch normalization in every
  encoder and decoder hidden layer. This applies during both training and inference. Layer normalization
  uses `batchnorm_eps` and has no learned scale or shift. The adversary stays unchanged.
  Use at least two hidden units (`n_hidden >= 2`) because a single unit normalizes to zero for every cell.
  The default is `False`. Use the same setting when loading weights.
- With `input_dropout_rate=0.1`, PIANO independently hides each gene of each cell with probability 0.1
  after optional count thinning. It leaves retained counts unchanged. This affects only the encoder during
  training. Library sizes, reconstruction targets, and inference use the original counts. The default is 0.

### Panel dropout

With at least two distinct panels in `gene_availability`, set `panel_dropout_rate=0.5` to restrict the
encoder inputs of each cell to a panel overlap with probability 0.5 during training. PIANO draws uniformly
from the distinct panels that omit at least one gene measured in the cell. A panel shared by multiple
batches counts once.
The encoder receives only the genes shared with the drawn panel, after any count thinning and
input dropout. If no panel can hide a gene, the cell keeps its inputs.

For example, if one panel measures A and B and another measures only A, the first panel's cells can
lose B. The second panel's cells always keep A. All originally measured genes remain in the reconstruction
loss and library size. Inference uses all measured genes. The rate must be at least 0 and below 1.
The default of 0 disables panel dropout.

### Count thinning

To train PIANO to reconstruct the original counts from fewer observations, pass
`count_thinning=(0.25, 1.0)` to `piano.model.PIANO`. Each time a cell is used for training, PIANO draws a
retention probability independently for each gene, uniformly between the two bounds. It samples the retained
count from a binomial distribution with that probability and the original count as the number of trials.
Only the encoder receives these counts. Library sizes, reconstruction targets, and inference use the original data.

Use nonnegative integer training counts. Backed AnnData files are checked as batches are read.
The bounds must satisfy `0 < minimum <= maximum <= 1`. For a fixed retention probability, use equal bounds.
The default `count_thinning=None` disables thinning.

### KL and adversary weights

The adversary's weight and the KL weight set the strength of batch correction. You set both in
`train(plan_kwargs=...)`.

- The KL weight rises linearly from `min_kld_weight` to `max_kld_weight` (1.0) over `n_annealing_epochs` (400)
  epochs, whatever `max_epochs` is, and is then held. In `piano.model.SCVI` it rises once per epoch.
- So training for fewer than 400 epochs ends below 1.0: at 0.25 after 100 epochs, and at 0.125 after PIANO's default
  50.
- To anneal over the whole run, pass `plan_kwargs={'n_annealing_epochs': max_epochs}`. To get piano 0.2's schedule,
  pass `plan_kwargs={'max_kld_weight': 0.5, 'n_annealing_epochs': 200}`.
- PIANO's adversary weight goes from `min_adv_weight` to `max_adv_weight`, both 0.5 by default, so by default the
  weight is constant. When `min_adv_weight` is below `max_adv_weight`, the weight warms up over
  `n_adv_annealing_epochs` (200), whatever the KL schedule.
- A minimum weight above its maximum gives a warning, and the weight then falls over its warm-up.

### Matrix precision

`piano.model.PIANO` uses TF32 matmuls by default (`matmul_precision='high'`). Pass 'highest' for full FP32.
`piano.model.SCVI` uses FP32. TF32 needs an Ampere or newer GPU, and on the CPU it gives the same results as FP32.

The precision is set only while a method runs the model. Afterwards, the caller's own setting
(`torch.set_float32_matmul_precision`) is restored. Since torch's setting is process-wide, other threads of the
process see it during a call.

### Early stopping and final weights

`piano.model.PIANO` holds no cells out for validation. So its early stopping watches a training loss, which you choose
with `early_stopping_monitor`:

| Monitor | Epoch line | Loss |
|---|---|---|
| `'unweighted_loss_train'` (default) | Ref | the unweighted sum of the reconstruction, KL and adversary losses |
| `'train_loss'` | Total | the loss trained on |
| `'reconstruction_loss_train'` | Nll | the reconstruction loss |
| `'kl_local_train'` | Kld | the KL divergence |
| `'weighted_elbo_train'` | Elbo | the KL-weighted ELBO, without the adversary |

- With `early_stopping=True`, training stops after `patience` (5) epochs whose loss has fallen by less than
  `min_delta` (1.0) since the last improvement. `min_delta` is in the units of the monitored loss, so set it for the
  loss you choose.
- `early_stopping_monitor='auto'` selects the model default on each call, even after a custom monitor.
  SCVI uses `elbo_validation` and PIANO uses `unweighted_loss_train`. Passing `None` raises an error.
- `piano.model.PIANO` ends every `train()` on the weights of the epoch with the lowest monitored loss. This holds with
  or without early stopping, and that epoch can be earlier than the last.
- `piano.model.SCVI` keeps the last epoch's weights, and stops on the validation ELBO. See
  [About `piano.model.SCVI`](scvi_tools_migration.md#about-pianomodelscvi).

### Training split (SCVI)

- `piano.model.SCVI.train(train_size=...)` takes None or a number in (0, 1]. None gives scvi-tools' default split, in
  which 90% of the cells train and 10% validate. Either way, it keeps as many cells for training as scvi-tools does.
- A `train_size` of 0, a boolean, or a string raises a `ValueError`. scvi-tools instead reads 0 and False as None,
  True as 1.0, and the string '0.8' as 0.8.
- An explicit fraction whose split leaves a last training minibatch of 1 cell raises a `ValueError` before training
  starts. scvi-tools fails in its first training step instead.
- `train_size=1.0` leaves no validation cells. So with `early_stopping=True` or `checkpoint_epochs`, it raises a
  `ValueError`.
- `piano.model.PIANO` has no split. It trains on all cells, so its `train_size` takes only None.

### Training again

A second `train()` trains the model for more epochs, starting from the current weights. It uses a fresh optimizer and
starts the KL warm-up again. For `piano.model.SCVI`, it extends `history`. It also starts again from the model's
random state.

## Inference

- `get_latent_representation()` without an AnnData returns the cells of all training AnnDatas, in the order you gave
  them. With a query AnnData, it returns exactly that AnnData's cells.
- For PIANO latent inference, a query must share at least one gene with `model.var_names`. Use unique string gene names.
  PIANO aligns columns by name and ignores batch labels and covariates, including unseen batches. Reordering alone
  is silent. One warning per call reports how many model genes are filled with zeros and how many extra query
  genes are ignored. A query with little overlap may give unreliable embeddings.
- SCVI latent queries and ordinary PIANO counterfactual queries still require all model genes.
- Pass options after `adata` and `indices` by keyword. The default `mc_samples=0` returns posterior means.
  Use `mc_samples=1` for one draw per cell from torch's global generator or a larger integer to average draws.
- Before training, the inference methods work from the initial weights.

`piano.model.PIANO`'s `get_counterfactuals()` gives each cell's expected counts, decoded with other covariate values.
With `indices`, the query still needs all required columns. PIANO checks covariate values
only for selected cells. Omit `indices` to check the entire query. For backed H5AD,
cell names and covariate values come from the file. Editing the in-memory annotations alone does not
change the values used by the reader.

Its `covariates` argument says which values:

- `covariates='marginal'`, the default, gives batch-corrected counts. It averages each categorical covariate over its
  labels, and keeps each cell's continuous covariates.
- `covariates=None` keeps each cell's own covariates, which gives the reconstruction.
- A dict, e.g. `{'species': 'Human', 'age': 1.5}`, replaces the covariates it names for every cell, and keeps the
  others.
  - A categorical covariate takes one label, several labels, or 'marginal'. A missing value given for a categorical
    covariate raises an error.
  - A continuous covariate takes a value, which replaces each cell's own.
  - A sparse continuous covariate takes a dict `{category: value}`, under its category column. This sets its other
    categories to 0. It is the only way to replace that covariate for query cells whose category was not seen in
    training.
- `mc_samples=0`, the default, decodes each cell's posterior mean. `mc_samples=n` averages n posterior draws.
- The result is a dense cells x genes array. So for many cells, pass a query AnnData that holds some of them.
  `batch_size` (4096) sets how many cells are decoded at once.

For marginal expected counts, call `model.get_counterfactuals(covariates="marginal")`.

## Saving and loading

`model.save(dir_path)` saves a model, and `piano.model.PIANO.load(dir_path, adata=adata)` (or
`piano.model.SCVI.load`) loads it. They work as in scvi-tools, with `prefix`, `overwrite`, and `save_anndata`. A save
holds the model's weights, history, and training split.

- `load` attaches training data. For a PIANO model with gene panels, each dataset needs known batch
  labels and all genes measured in its batches, in any order. Other models require the model genes
  in the original order. Missing layers or required covariates raise an error. To embed a new panel,
  load the saved PIANO model and pass the query directly to `get_latent_representation`.
  `load` writes nothing into the AnnData.
- `train()` on a loaded model trains it for more epochs, starting from the saved weights. A loaded model cannot learn
  new categorical labels, so `train()` raises a `ValueError` for them.
- A model trained on a GPU loads without one.
- If you save where a save already is, without `overwrite=True`, the model is saved to a new folder beside it,
  `<dir_path>_<date>_<time>`. A warning names that folder, and `save` returns it. scvi-tools raises an error instead.
- `overwrite=True` replaces only an earlier save's files. Other files are never changed or removed.
- Folders saved by scvi-tools cannot be loaded yet.
- The model's state is read with `torch.load(weights_only=True)`, which reads only plain values and tensors. Still,
  only load folders you trust.

## Checkpoints

With `train(checkpoint_dir=...)`, training writes its weights directly into that folder. Without it, training writes
no files. A leading '~' in the folder stands for the home folder, and '' raises a `ValueError`.

| File | Holds | Written |
|---|---|---|
| `model_checkpoint.pt` | the final weights: PIANO's best epoch by the monitored loss, SCVI's last epoch | always |
| `model_last.pt` | the last epoch trained (where early stopping stopped, if it did) | always |
| `model_epochs=N.pt` | the weights after exactly N trained epochs | for each N in `checkpoint_epochs` |
| `model_best.pt` | the best epoch's weights; its number of epochs is `model.best_epoch` | with `checkpoint_epochs` |
| `var_names.csv` | the model's genes | always |

- `checkpoint_epochs=[50, 100]` takes values from 1 to `max_epochs`. If training does not reach a listed epoch,
  because early stopping stopped before it, that epoch is not saved, and you get a warning. If the list holds
  `max_epochs`, its file holds the same weights as `model_last.pt`.
- For PIANO, `model_best.pt` holds the final weights. For SCVI, it holds the weights of the epoch with the lowest
  validation ELBO, which SCVI then computes every epoch, without changing training. If the validation ELBO is not
  finite in any epoch, SCVI saves no `model_best.pt`, warns, and leaves `best_epoch` at None.
- The checkpoints do not change training. `model_epochs=N.pt` gives the model of an N-epoch run with the same settings
  and seed, KL warm-up included.
- The files hold the weights only, and their names are fixed. So training again into the same folder replaces them.

### Training on from a checkpoint

To train a finished run for more epochs, load one of its files into a model built with the same settings and genes.
For weights trained with PIANO 0.5.0's default, pass `parameterization='ksi-psi'` when creating the model before
`load_weights()`. A folder written by `save()` already records the parameterization for `load()`.

The `ksi-psi` parameterization now uses a minimum library size of 1 before taking the logarithm,
even with older weights. For cells with fewer than 200 counts, reconstructions can differ from
those produced with the previous minimum of 200.

Train into a new folder.

```python
model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch'])
model.train(max_epochs=200, checkpoint_dir='./results/')

# Later: the same settings and genes, from the last epoch's weights, into a new folder
model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch'])
model.load_weights('./results/model_last.pt')  # Or model_epochs=N.pt, saved with checkpoint_epochs
model.train(max_epochs=50, checkpoint_dir='./results_more_epochs/')  # 50 more epochs, from the loaded weights
```

This fine-tunes the model. The optimizer, the KL and adversary warm-ups, and the random state start again, and epochs
are counted from 1. If the file does not fit the model, `load_weights` raises a `ValueError` before it changes any
weight. The file does not fit if its tensors don't, or if a `var_names.csv` beside it lists other genes. Resuming
training exactly where it stopped is not supported yet.

Like `load()`, `load_weights` moves the model to a GPU if there is one, so inference after it runs there. Pass
`accelerator='cpu'` to put the model on the CPU. A device chosen earlier, in `train()`, `load()`, or `load_weights()`,
is kept when both arguments are left at 'auto'.

## Reproducibility

- `piano.settings.seed` is read each time a model is created. It defaults to 0, and takes values from 0 to
  2**32 - 1. A `random_seed=` argument, with the same range, overrides it.
- Setting `piano.settings.seed` seeds nothing at once.
- Creating or training a model leaves the global random generators of Python, numpy, and torch as they were. Once
  CUDA is in use, this also holds for CUDA's generators.
- A model's training randomness is fixed when the model is created. Changing the seed afterwards does not change it.
- `deterministic=True` makes `train()` use torch's deterministic algorithms, which it sets process-wide. It also sets
  `CUBLAS_WORKSPACE_CONFIG=':4096:8'`, unless that is set already.

## Output

- `train()` prints one line per epoch to stdout. Each line starts with `Epoch n/N:`, counted from 1 in each `train()`
  call. Fewer lines than N mean that early stopping stopped training. The line then gives the epoch's losses, the KL
  weight and, where there is one, the adversary's weight, and the epoch's time in seconds.
- `piano.model.SCVI`'s line holds the training loss and its reconstruction and KL parts. On epochs that score the
  validation ELBO, with early stopping or `checkpoint_epochs`, it holds that too.
- `piano.model.PIANO`'s line holds its total, ELBO, reconstruction, KL, adversary, and unweighted losses.
- `train(show_minibatch_progress=True)` adds a progress bar over each epoch's minibatches, on stderr.
- `enable_progress_bar=False` turns off all training output.
- The inference methods print nothing.
