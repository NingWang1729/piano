# Model defaults

Choose a column by how you start training. The PIANO column covers both `PIANO` and
`python -m piano --mode piano`. The CLI scVI columns cover
`python -m piano --mode scvi`.
For Python `SCVI(exact=True)`, use the Python SCVI column with compilation off
and a training batch size of 128. The scvi-tools column provides a migration reference.
A dash means the option does not apply. A blank comparison cell means no comparison is given.

**To reproduce a CLI scVI run in Python**, check two settings first. The CLI uses
`dispersion='gene-batch'` and `matmul_precision='high'`
(`'highest'` with `--exact True`). Use the same input genes, covariates, seed, and device too.

## Where to pass an option

```python
model = piano.model.SCVI(adata, latent_size=16)
model.train(batch_size=256, plan_kwargs={'lr': 0.001})
```

Set the network size when you create the model. Pass the batch size directly to
`train()` and the learning rate inside `plan_kwargs`. The corresponding CLI flags
are `--latent_size 16 --batch_size 256 --lr 0.001`.

## Network

The network settings below take effect when you create the model. See [model usage](usage.md) for examples.

| Argument | PIANO | Python SCVI | CLI scVI | CLI exact scVI | scvi-tools |
|---|---|---|---|---|---|
| `n_hidden` | 256 | 256 | 256 | 256 | 128 |
| `n_layers` | 3 | 3 | 3 | 3 | 1 |
| `latent_size` | 32 | 32 | 32 | 32 | 10 |
| `distribution` | nb | zinb | zinb | zinb | zinb |
| `parameterization` | mu-theta | — | — | — |  |
| `dispersion` | — | gene | gene-batch | gene-batch | gene |
| `dropout_rate` | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| `decoder_dropout_rate` | 0 | — | — | — | — |
| `gene_availability` | `None` | — | — | — | — |
| `input_dropout_rate` | 0 | — | — | — | — |
| `panel_dropout_rate` | 0 | — | — | — | — |
| `count_thinning` | None | — | — | — | — |
| `layer_norm` | False | — | — | — | — |
| `batchnorm_eps` | 1e-5 | 1e-3 | 1e-3 | 1e-3 | 1e-3 |
| `batchnorm_momentum` | 0.1 | 0.01 | 0.01 | 0.01 | 0.01 |
| `epsilon` | 1e-5 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| `adversarial` | True with categorical covariates | — | — | — | — |
| `compile_model` | True | True for fast, False for exact | True | False |  |
| `matmul_precision` | high | highest | high | highest | FP32 |
| `deterministic` | False | False | False | False |  |

PIANO puts the batch column first among the categorical covariates. SCVI treats
the batch separately. Both start without covariate keys.

## Training

Pass these arguments to `model.train()`. The CLI columns show effective values,
including settings that have no flag, such as `train_size`.

| Argument | PIANO | Python SCVI | CLI scVI | CLI exact scVI | scvi-tools |
|---|---|---|---|---|---|
| `max_epochs` | 50 | By cell count | By cell count | By cell count | By cell count |
| `train_size` | — | None | None | None | None |
| `batch_size` | 512 | 512 | 512 | 128 | 128 |
| `drop_last` | True | False | False | False | False |
| `shuffle` | True | True | True | True |  |
| `early_stopping` | False | False | False | False | False |
| `early_stopping_monitor` | unweighted_loss_train | elbo_validation | elbo_validation | elbo_validation | elbo_validation |
| `patience` | 5 | 45 | 45 | 45 | 45 |
| `min_delta` | 1 | 0 | 0 | 0 | 0.0 |

In Python, omit `batch_size` or pass `batch_size='auto'` for the default. Exact SCVI uses 128 cells
per training batch in both Python and the CLI. All other modes use 512. A positive integer overrides
the default for one call. Passing `batch_size=None` raises a `ValueError`.
SCVI trains for 400 epochs up to 20,000 cells. For larger inputs it rounds
`400 * 20_000 / n_cells` to the nearest integer, with a minimum of one epoch.
Its default split uses 90% of cells for training, rounded up. PIANO trains on all cells.

## Optimizer and schedules

In Python, pass these keys in `plan_kwargs`, for example `model.train(plan_kwargs={'lr': 0.001})`.
The [command line](command_line.md) uses individual flags such as `--lr`.

| Key | PIANO | Python SCVI | CLI scVI | CLI exact scVI | scvi-tools |
|---|---|---|---|---|---|
| `lr` | 2e-4 | 1e-3 | 1e-3 | 1e-3 | 1e-3 |
| `weight_decay` | 0 | 1e-6 | 1e-6 | 1e-6 | 1e-6 |
| `min_kld_weight` | 0 | 0 | 0 | 0 | 0.0 |
| `max_kld_weight` | 1 | 1 | 1 | 1 | 1.0 |
| `n_annealing_epochs` | 400 | 400 | 400 | 400 | 400 |
| `min_adv_weight` | 0.5 | — | — | — | — |
| `max_adv_weight` | 0.5 | — | — | — | — |
| `n_adv_annealing_epochs` | 200 | — | — | — | — |

PIANO uses AdamW with epsilon 1e-8. SCVI and scvi-tools use Adam with epsilon 0.01.
The adversary weight stays constant when its minimum and maximum are equal.
The KL warm-up length stays at 400 epochs even for shorter runs.

## Setting names and aliases

Use either spelling in Python or prefix it with `--` on the CLI.
Supplying a value under both names raises `TypeError` in Python. The CLI rejects
both flags together. Use the first column when reading `model.settings`.

| piano name | scvi-tools alias | Where |
|---|---|---|
| `latent_size` | `n_latent` | constructor |
| `distribution` | `gene_likelihood` | constructor |
| `max_kld_weight` | `max_kl_weight` | `train(plan_kwargs=...)` |
| `min_kld_weight` | `min_kl_weight` | `train(plan_kwargs=...)` |
| `n_annealing_epochs` | `n_epochs_kl_warmup` | `train(plan_kwargs=...)` |
| `patience` | `early_stopping_patience` | `train()` |
| `min_delta` | `early_stopping_min_delta` | `train()` |

The adversary's warm-up, `n_adv_annealing_epochs`, has no alias, since scvi-tools has no adversary.

In Python, `None` leaves either spelling of `latent_size`, `distribution`, `patience`
or `min_delta` unspecified.
For example, `latent_size=None, n_latent=16` selects 16 dimensions. Inside
`plan_kwargs`, omit a key to use its default. An explicit `None` there raises
`NotImplementedError`.

## Data and devices

| Setting | Python models | Command line |
|---|---|---|
| Count matrix | `layer=None` reads `adata.X` | Reads `X` |
| Gene selection | All supplied genes | 4,096 highly variable genes by default without a gene list |
| `memory_mode` | `None` follows the training device | GPU with a CPU fallback |
| `num_workers` | auto | auto |
| `random_seed` | `None` uses `piano.settings.seed`, initially 0 | 0 |
| `show_minibatch_progress` | False | False |

Choose the storage location with `memory_mode` and the training device with
`train(accelerator=...)`. For example, `SparseCPU` keeps sparse counts on the CPU
even when training on a GPU. Automatic loading uses no worker processes for CPU
training. On a GPU it can use workers for `SparseCPU` and `backed` when enough CPUs are available.

## Inference and saving

- `get_latent_representation()` returns posterior means. Set `mc_samples=1` for one draw per cell
  or use a larger integer to average that many draws.
  The default inference batch size is 4,096 cells, or 128 for exact SCVI.
- `PIANO.get_counterfactuals()` uses marginal covariates and decodes the posterior mean.
  Its default batch size is 4,096. Both inference methods use the model's memory mode by default.
- `save()` leaves out the AnnData and refuses to overwrite an existing save by default.
  Pass `save_anndata=True` to include the data. Otherwise provide `adata` when loading
  to continue training. The CLI saves the model without the data and enables overwriting.

## Inspect a run

Use `dict(model.settings)` to inspect resolved settings. Before training, it shows
the defaults for the model you built. After training or reloading a trained model,
it shows the last run's settings. Each new call to `train()` starts with the training
defaults again. To keep a custom learning rate, pass it on every call.
