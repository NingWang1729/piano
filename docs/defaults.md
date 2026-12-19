# Model defaults

Choose a column by how you start training. The PIANO column covers both `PIANO` and
`python -m piano --mode piano`. The last two cover `python -m piano --mode scvi`.
For Python `SCVI(exact=True)`, use the Python SCVI column with compilation off
(the default in exact mode). A dash means the option does not apply.

**To reproduce a CLI scVI run in Python**, check three settings first. The CLI uses
`dispersion='gene-batch'`, `batch_size=512`, and `matmul_precision='high'`
(`'highest'` with `--exact True`). Use the same input genes, covariates, seed, and device too.

## Network

Pass these arguments when creating the model. See [model usage](usage.md) for examples.

| Argument | PIANO | Python SCVI | CLI scVI | CLI exact scVI |
|---|---|---|---|---|
| `n_hidden` | 256 | 256 | 256 | 256 |
| `n_layers` | 3 | 3 | 3 | 3 |
| `latent_size` | 32 | 32 | 32 | 32 |
| `distribution` | nb | zinb | zinb | zinb |
| `parameterization` | ksi-psi | — | — | — |
| `dispersion` | — | gene | gene-batch | gene-batch |
| `dropout_rate` | 0.1 | 0.1 | 0.1 | 0.1 |
| `decoder_dropout_rate` | 0 | — | — | — |
| `batchnorm_eps` | 1e-5 | 1e-3 | 1e-3 | 1e-3 |
| `batchnorm_momentum` | 0.1 | 0.01 | 0.01 | 0.01 |
| `epsilon` | 1e-5 | 1e-4 | 1e-4 | 1e-4 |
| `adversarial` | True with categorical covariates | — | — | — |
| `compile_model` | True | True for fast, False for exact | True | False |
| `matmul_precision` | high | highest | high | highest |
| `deterministic` | False | False | False | False |

PIANO puts the batch column first among the categorical covariates. SCVI treats
the batch separately. Both start without covariate keys. The aliases `n_latent`
and `gene_likelihood` stand for `latent_size` and `distribution` respectively.

## Training

Pass these arguments to `model.train()`. The table gives effective defaults when you omit them.

| Argument | PIANO | Python SCVI | CLI scVI | CLI exact scVI |
|---|---|---|---|---|
| `max_epochs` | 50 | By cell count | By cell count | By cell count |
| `batch_size` | 512 | 128 | 512 | 512 |
| `drop_last` | True | False | False | False |
| `shuffle` | True | True | True | True |
| `early_stopping` | False | False | False | False |
| `early_stopping_monitor` | unweighted_loss_train | elbo_validation | elbo_validation | elbo_validation |
| `patience` | 5 | 45 | 45 | 45 |
| `min_delta` | 1 | 0 | 0 | 0 |

SCVI trains for 400 epochs up to 20,000 cells. For larger inputs it rounds
`400 * 20_000 / n_cells` to the nearest integer, with a minimum of one epoch.
Its default split uses 90% of cells for training, rounded up. PIANO trains on all cells.

## Optimizer and schedules

In Python, pass these keys in `plan_kwargs`, for example `model.train(plan_kwargs={'lr': 0.001})`.
The [command line](command_line.md) uses individual flags such as `--lr`.

| Key | PIANO | Python SCVI | CLI scVI | CLI exact scVI |
|---|---|---|---|---|
| `lr` | 2e-4 | 1e-3 | 1e-3 | 1e-3 |
| `weight_decay` | 0 | 1e-6 | 1e-6 | 1e-6 |
| `min_kld_weight` | 0 | 0 | 0 | 0 |
| `max_kld_weight` | 1 | 1 | 1 | 1 |
| `n_annealing_epochs` | 400 | 400 | 400 | 400 |
| `min_adv_weight` | 0.5 | — | — | — |
| `max_adv_weight` | 0.5 | — | — | — |
| `n_adv_annealing_epochs` | 200 | — | — | — |

The adversary weight stays constant when its minimum and maximum are equal.
The KL warm-up length stays at 400 epochs even for shorter runs.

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

- `get_latent_representation()` returns posterior means. Set `give_mean=False` to draw
  one sample per cell or supply a positive `mc_samples` with `give_mean=False` to average draws.
  The default inference batch size is 4,096 cells, or 128 for exact SCVI.
- `PIANO.get_counterfactual()` uses marginal covariates and decodes the posterior mean.
  Its default batch size is 4,096. Both inference methods use the model's memory mode by default.
- `save()` leaves out the AnnData and refuses to overwrite an existing save by default.
  Pass `save_anndata=True` to include the data. Otherwise provide `adata` when loading
  to continue training. The CLI saves the model without the data and enables overwriting.

## Inspect a run

Use `dict(model.settings)` to inspect resolved settings. Before training, it shows
the defaults for the model you built. After training or reloading a trained model,
it shows the last run's settings. Each new call to `train()` starts with the training
defaults again. To keep a custom learning rate, pass it on every call.
