# Using PIANO's model classes

This guide shows how to train, use, and save `piano.model.PIANO` and `piano.model.SCVI`. To port code from
scvi-tools, see [Moving from scvi-tools and scanpy](scvi_tools_migration.md).

## Settings and defaults

### Defaults

The table lists each setting by piano's name, with scvi-tools' alias in parentheses. It gives each class's default, and
scvi-tools' default for comparison. "n/a" marks a setting that the class does not have.

| Setting | `piano.model.SCVI` | `piano.model.PIANO` | scvi-tools |
|---|---|---|---|
| `n_layers` | `3` | `3` | 1 |
| `n_hidden` | `256` | `256` | 128 |
| `latent_size` (`n_latent`) | `32` | `32` | 10 |
| `distribution` (`gene_likelihood`) | `'zinb'` | `'nb'` | 'zinb' |
| `dispersion` | `'gene'` | n/a | 'gene' |
| `dropout_rate` (encoder) | `0.1` | `0.1` | 0.1 |
| `decoder_dropout_rate` | n/a | `0.0` | - |
| `adversarial` | n/a | `True` (with categorical covariates) | - |
| `batch_size` | `128` | `512` | 128 |
| `max_epochs` | 400 up to 20,000 cells, then fewer in proportion | `50` | as `piano.model.SCVI` |
| optimizer | Adam, eps 0.01 | AdamW, torch's eps 1e-8 | Adam, eps 0.01 |
| `lr` | `1e-3` | `2e-4` | 1e-3 |
| `weight_decay` | `1e-6` | `0.0` | 1e-6 |
| `min_kld_weight` (`min_kl_weight`) | `0.0` | `0.0` | 0.0 |
| `max_kld_weight` (`max_kl_weight`) | `1.0` | `1.0` | 1.0 |
| `n_annealing_epochs` (`n_epochs_kl_warmup`) | `400` | `400` | 400 |
| `min_adv_weight` | n/a | `0.5` | - |
| `max_adv_weight` | n/a | `0.5` | - |
| `n_adv_annealing_epochs` | n/a | `200` | - |
| `train_size` | `None` (90% of the cells train, 10% validate) | n/a (trains on all cells) | None |
| `early_stopping` | `False` | `False` | False |
| `early_stopping_monitor` | `'elbo_validation'` | `'unweighted_loss_train'` | 'elbo_validation' |
| `patience` (`early_stopping_patience`) | `45` | `5` | 45 |
| `min_delta` (`early_stopping_min_delta`) | `0.0` | `1.0` | 0.0 |
| `matmul_precision` | `'highest'` (FP32) | `'high'` (TF32 on Ampere and newer GPUs) | FP32 |
| `batchnorm_eps` | `1e-3` | `1e-5` | 1e-3 |
| `batchnorm_momentum` | `0.01` | `0.1` | 0.01 |
| `epsilon` | `1e-4` | `1e-5` | 1e-4 |
| `drop_last` | `False` | `True` | False |

- Network: both classes default to 3 hidden layers of 256 units (3 x 256), with 32 latent dimensions. For large
  datasets, such as whole-brain data, we suggest a 4 x 512 network (`n_layers=4, n_hidden=512`).
- KL weight: it rises linearly (once per epoch in `piano.model.SCVI`) from `min_kld_weight` to `max_kld_weight` over
  `n_annealing_epochs` epochs, whatever `max_epochs` is, and is then held. PIANO's default 50 epochs therefore end at a
  KL weight of 0.125 (0.25 after 100).
- Adversary weight: PIANO's `min_adv_weight` and `max_adv_weight` are equal by default, a constant weight, so
  `n_adv_annealing_epochs` has no effect unless `min_adv_weight` is below `max_adv_weight`.
- `adversarial=True` has no effect without categorical covariates. The model then trains without an adversary, and
  warns.
- `model.settings` shows a model's settings by piano's names. Before training, it holds the defaults of `train()`.

### Setting names and aliases

The classes take each setting by piano's name, which is the name that `model.settings` and saves show. They also take
scvi-tools' name as an alias. Passing both names of one setting raises a `TypeError`.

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
