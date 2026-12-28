# Command line

You can run PIANO from the command line in two ways. `python -m piano` runs the full pipeline, with every setting as a
flag. Or you can copy the example script `run_piano_integration.py` and edit it to your needs.

## Two ways to run

`python -m piano` reads the training files, selects genes, trains the model, and writes the model and plots into a
run folder. It can also write the latents and benchmarking results there. `python -m piano --help` lists every flag.

```bash
python -m piano \
  --version 0.0_piano_integration \
  --adata_train_list /path/to/adata.h5ad \
  --outdir ../results \
  --categorical_covariate_keys batch donor \
  --umap_labels batch donor cell_type
```

To customize the pipeline, copy and edit the example script
[`run_piano_integration.py`](../run_piano_integration.py). It runs the pipeline with `import piano` and the public API,
and its comments describe its settings. It writes four things into its `--outdir`: the model, its checkpoints, the
latents of all cells (`latents.h5ad`), and UMAP plots.

The script also has an opt-in `--counterfactual` flag, for PIANO mode only. With it, the script also writes every
cell's batch-corrected expected counts to `counterfactuals.h5ad`. These counts are a dense cells x genes array.

## Modes

`--mode` chooses the model class. It takes 'piano' (the default) or 'scvi', and case doesn't matter. 'piano' trains
`piano.model.PIANO`, and 'scvi' trains `piano.model.SCVI`. See
[About `piano.model.SCVI`](scvi_tools_migration.md#about-pianomodelscvi) for that class.

In PIANO mode, list every categorical covariate in `--categorical_covariate_keys`, the batch included.

`--batch_key` names the batch column, for gene selection and for `--scib_benchmarking`. In PIANO mode it is also a
convenience: the batch key becomes the model's first categorical covariate. Listing it in
`--categorical_covariate_keys` as well is fine. The PIANO examples on this page pass the batch in
`--categorical_covariate_keys` only. Add `--batch_key batch` if you want batch-aware gene selection or
`--scib_benchmarking`.

Some flags only make sense in one mode:

- `--exact True` needs `--mode scvi`. Otherwise it is a usage error.
- In scVI mode, leave out PIANO-only flags to avoid a usage error. The PIANO-only flags are the
  adversary's flags, `--parameterization`, `--decoder_dropout_rate`, `--input_dropout_rate`, `--panel_dropout_rate`,
  `--count_thinning`, `--gene_availability`, `--stratify_column`, `--samples_per_class`, `--layer_norm`, and
  `--early_stopping_monitor`.
  - For compatibility, scVI mode accepts the former PIANO default `--parameterization ksi-psi` in any case.
    It rejects `--parameterization mu-theta`.
  - `--adversarial False` asks for no adversary, so it is allowed in scVI mode.

## How flags reach the model classes

Each model flag goes to the constructor or `train()` keyword of the same name. A few go to `train(plan_kwargs=...)`
instead:

- `--lr` and `--weight_decay`;
- the KL flags, `--max_kld_weight`, `--min_kld_weight`, and `--n_annealing_epochs`;
- the adversary's weight and warm-up flags, `--min_adv_weight`, `--max_adv_weight`, and `--n_adv_annealing_epochs`.

You can also use scvi-tools' names, which are accepted as alias flags and passed on as the classes' aliases. They are
`--n_latent`, `--gene_likelihood`, `--max_kl_weight`, `--min_kl_weight`, `--n_epochs_kl_warmup`,
`--early_stopping_patience`, and `--early_stopping_min_delta`.

These mistakes are usage errors, and they stop the run before any data are read:

- giving both flags of one setting;
- a number flag out of its setting's range, such as `--batch_size 0`;
- a covariate key listed twice in one flag;
- a column given both as a categorical covariate (or `--batch_key`) and as a continuous one.

On/off settings take the case-sensitive strings `True` or `False`, for example `--early_stopping True`. The pipeline switches
`--plot_unintegrated`, `--plot_counterfactual`, `--scib_benchmarking`, and `--save_adata` take no value.

A setting you don't give takes `python -m piano`'s default for the mode. `--help` lists the defaults of both modes.

## Mode defaults

In scVI mode, two of `python -m piano`'s defaults differ from those of `piano.model.SCVI`:

| Setting | `piano.model.SCVI` | `python -m piano --mode scvi` |
|---|---|---|
| dispersion | one inverse dispersion per gene (`'gene'`) | one per gene and batch (`'gene-batch'`) |
| matrix precision | FP32 | TF32 (FP32 with `--exact True`) |

Omit `--batch_size` for 512 cells per training batch, or 128 with `--mode scvi --exact True`.
The flag takes an integer. Only the Python API accepts the string `'auto'`.

`--distribution` takes the class's default, which is 'nb' in PIANO mode and 'zinb' in scVI mode.

## scVI mode

- `--batch_key` is the scVI batch, so don't also list it in `--categorical_covariate_keys`. Without it, all cells are
  one batch.
- `--scib_benchmarking` needs `--batch_key`, in both modes.
- `--mode scvi --exact True` trains in [exact mode](scvi_tools_migration.md#exact-mode), which needs a single
  training file.
- `--plot_counterfactual` is not available in scVI mode.
- `python -m piano` passes `--deterministic False` by default. For exact runs on a GPU, set `CUBLAS_WORKSPACE_CONFIG`
  to the same value as in the scvi-tools run you compare with, or pass `--deterministic True`.

With these flags, scVI mode matches scvi-tools' defaults on the genes it is given:
`--mode scvi --n_layers 1 --n_hidden 128 --latent_size 10 --batch_size 128 --distribution zinb --n_top_genes -1`.
A few differences remain:

- `python -m piano` keeps one inverse dispersion per gene and batch, which is scvi-tools' `dispersion='gene-batch'`.
  scvi-tools defaults to one per gene.
- Without `--exact True`, scVI mode uses TF32 (faster, slightly less precise GPU matrix products) and a compiled
  training step.

For results bit-identical to scvi-tools run with `dispersion='gene-batch'`, add `--exact True` and use one training
file.

## Gene selection

For [different gene panels](usage.md#different-gene-panels), use `--batch_key platform --gene_availability auto`
when each training file contains exactly its measured genes. For padded training files, replace `auto` with a path to a JSON
object such as `{"single_cell": ["A", "B"], "spatial": ["B", "C"]}`. This mode uses the full union. Omit
`--geneset_path` and `--n_top_genes`. Select genes in each file before training if necessary.

Without panel information, `python -m piano` selects genes before training. It uses
`piano.pp.highly_variable_genes`, which runs Seurat v3 on the raw counts of all training files.
The `--batch_key` column identifies the batches.

- By default, it selects 4096 highly variable genes. With `--geneset_path`, it takes the whole gene set instead.
- `--n_top_genes N` selects N highly variable genes. With `--geneset_path`, they are ranked within the gene set.
- `--n_top_genes` of 0 or less (e.g. -1) keeps all genes of the first training file, or the whole gene set. Use it
  when the genes are already selected, for a targeted panel, or to reproduce scvi-tools.
- Without panel information, every training file must have the selected genes.

## Devices and output

- Without a GPU, a GPU `--memory_mode` falls back to its CPU counterpart, with one warning that names the
  `--memory_mode` to pass. This applies to the default, 'GPU', and to 'SparseGPU'.
- `--num_workers auto`, the default, picks the number of DataLoader workers for the device, the memory mode, and the
  CPUs the job may use, as the model classes do. A number overrides it. A number above 0 with a GPU `--memory_mode`
  on a machine with a GPU is a usage error, before any data are read.
- Each epoch prints one line of losses, as the model classes' `train()` does. piano's notes print too: the device and
  settings line, compilation, early stopping, the best epoch, and the saved files.
- `--show_minibatch_progress True` adds a progress bar over each epoch's minibatches.

## Output folder

The run folder is `<outdir>/piano/piano_v<version>/`. It holds:

- `model/`, the trained model. Load it with the mode's class, e.g. `piano.model.PIANO.load(path, adata=adata)`.
- `checkpoints/`, the [checkpoint files](usage.md#checkpoints).
- `figures/`, the UMAP plots.
- `integration_results/`, which holds the benchmarking results if you pass `--scib_benchmarking`. With `--save_adata`
  it also holds the integrated AnnData, `adata_integrated.h5ad`, whose obsm holds the latents.

## Flags

Pass `--adata_train_list` and `--outdir`. For the usual run, also pass `--umap_labels`.
The validation file defaults to the first training input. With `--train_only`, the CLI saves the
model and skips the validation file, inference, and plots. Training-time validation still follows
the model settings. Omit plotting, benchmarking, and integrated data export flags in this mode.

The CLI supports `--memory_mode backed` only when every training input and the
validation file are `.anntile` stores. With `--train_only`, the validation file is ignored.
For mixed H5AD and AnnTile inputs, use `CPU` or `SparseCPU` to train from host memory.
The Python API still accepts backed AnnData objects.

AnnTile inputs use backed counts during gene selection. Training uses the requested memory mode.
Ordinary latent plots use embeddings. Budget RAM for all validation genes with `--plot_unintegrated`
(normalization precedes gene selection), dense predictions with `--plot_counterfactual`, and
selected validation counts with `--save_adata`.

### Which validation genes reach the encoder?

For PIANO latent inference, a separate `--adata_valid` file needs unique gene names and at least
one gene in common with the model. PIANO matches genes by name in each minibatch, fills missing
genes with zeros, and ignores extra genes. It reports missing and extra gene counts once.

For example, suppose the encoder expects `[A, B, C]`. A validation cell with counts `[7, 2, 9]`
for `[C, A, D]` enters the encoder as `[2, 0, 7]`. The encoder ignores batch labels and covariates.
Include any observation columns requested for plot colors or benchmarking.

`--gene_availability` changes which genes the model trains on. The same validation rule applies
with or without it. Without the flag, the encoder uses the selected training genes. With the flag,
it uses the union of the training panels.

**List only training batches.** For example, if the training files have `single_cell` and `spatial`
in the `platform` column, the complete mapping could be
`{"single_cell": ["A", "B"], "spatial": ["B", "C"]}`. With `auto`, PIANO infers the mapping from the training
files alone. Adding a batch found only in validation raises an unused batch error. Even if the
validation cell above is labeled `single_cell`, the encoder still receives its count for C. Replace nonzero
placeholders for unmeasured genes with zeros before passing a separate validation file.

- `--save_adata` saves the shared genes in model order, without zero padding.
- `--plot_unintegrated` normalizes all validation genes before computing principal components on
  shared genes. It needs at least two cells and two shared genes. The component count is capped
  below both dimensions.
- scVI mode requires all selected training genes. For `--plot_counterfactual` with declared panels,
  supply known training batch labels and all genes measured in those batches. Otherwise counterfactual
  plots require all selected training genes.

`python -m piano --help` lists the defaults. In the tables, "both" means both modes. "PIANO" marks the PIANO-only
flags. See the scVI mode exceptions above.

### Data and run

| Flag | Meaning | Modes |
|---|---|---|
| `--adata_train_list` | required: training files, .h5ad, .zarr, .loom, or .anntile | both |
| `--train_only` | stop after saving the model | both |
| `--adata_valid` | the file whose latents and plots are computed; by default the first training file | both |
| `--outdir` | required: the folder the run folder is written into | both |
| `--version` | the run's name, in the run folder's name | both |
| `--mode` | 'piano' or 'scvi' | both |
| `--exact` | train bit-identically to scvi-tools (`True`/`False`) | scVI |
| `--random_seed` | the random seed | both |
| `--memory_mode` | where the training data are held: 'GPU', 'SparseGPU', 'CPU', 'SparseCPU', or 'backed' (AnnTile inputs only) | both |
| `--num_workers` | DataLoader worker processes: 'auto' (the default) or a number; see [DataLoader workers](usage.md#dataloader-workers) | both |
| `--deterministic` | use torch's deterministic algorithms (`True`/`False`) | both |
| `--compile_model` | compile the training step with torch.compile (`True`/`False`) | both |
| `--save_adata` | save the integrated AnnData | both |

### Covariates

| Flag | Meaning | Modes |
|---|---|---|
| `--categorical_covariate_keys` | obs columns of categorical covariates (in PIANO mode, the batch too) | both |
| `--continuous_covariate_keys` | obs columns of continuous covariates | both |
| `--batch_key` | the batch column for gene selection and benchmarking; PIANO's first covariate, scVI's batch | both |

### Gene selection

| Flag | Meaning | Modes |
|---|---|---|
| `--n_top_genes` | the number of highly variable genes; 0 or less keeps all genes | both |
| `--geneset_path` | a gene set file (one gene per line, no header) to select genes from | both |

### Model

| Flag | Meaning | Modes |
|---|---|---|
| `--n_hidden` | units per hidden layer | both |
| `--n_layers` | number of hidden layers | both |
| `--latent_size` (`--n_latent`) | number of latent dimensions | both |
| `--distribution` (`--gene_likelihood`) | the count distribution, 'nb' or 'zinb' | both |
| `--parameterization` | the negative binomial parameterization, 'mu-theta' (default) or 'ksi-psi' | PIANO |
| `--adversarial` | train with an adversary (`True`/`False`) | PIANO |
| `--decoder_dropout_rate` | the dropout of the decoder's hidden layers | PIANO |
| `--gene_availability` | `auto` or a JSON file of measured genes by training batch. [How validation genes are aligned](#which-validation-genes-reach-the-encoder) | PIANO |
| `--input_dropout_rate` | probability of hiding each encoder input during training, from 0 (default) up to but excluding 1 | PIANO |
| `--panel_dropout_rate` | probability of [panel dropout](usage.md#panel-dropout) during training, from 0 (default) up to but excluding 1. Requires distinct panels in `--gene_availability` when positive | PIANO |
| `--count_thinning MIN MAX` | [thin integer encoder inputs](usage.md#count-thinning) during training (0 < MIN ≤ MAX ≤ 1) | PIANO |
| `--layer_norm` | apply layer normalization before batch normalization in the encoder and decoder (`True`/`False`, default `False`). Requires `--n_hidden` of at least 2 | PIANO |

### Training

| Flag | Meaning | Modes |
|---|---|---|
| `--max_epochs` | number of training epochs | both |
| `--batch_size` | cells per minibatch | both |
| `--lr` | the learning rate | both |
| `--weight_decay` | the weight decay | both |
| `--max_kld_weight` (`--max_kl_weight`) | the KL weight the warm-up reaches | both |
| `--min_kld_weight` (`--min_kl_weight`) | the KL weight at the first epoch | both |
| `--n_annealing_epochs` (`--n_epochs_kl_warmup`) | epochs of the KL warm-up | both |
| `--min_adv_weight` | the adversary's weight at the first epoch | PIANO |
| `--max_adv_weight` | the adversary's weight after its warm-up | PIANO |
| `--n_adv_annealing_epochs` | epochs of the adversary's warm-up | PIANO |
| `--stratify_column` | an obs column for stratified sampling of each epoch's cells | PIANO |
| `--samples_per_class` | at most this many cells of each class per epoch; needs `--stratify_column` | PIANO |
| `--show_minibatch_progress` | a progress bar over each epoch's minibatches (`True`/`False`) | both |

### Early stopping

| Flag | Meaning | Modes |
|---|---|---|
| `--early_stopping` | stop early (`True`/`False`) | both |
| `--patience` (`--early_stopping_patience`) | epochs without improvement before stopping | both |
| `--min_delta` (`--early_stopping_min_delta`) | the smallest improvement that counts | both |
| `--early_stopping_monitor` | the training loss early stopping watches, which also picks the final weights | PIANO |

### Checkpoints

| Flag | Meaning | Modes |
|---|---|---|
| `--checkpoint_epochs` | save the weights after exactly these numbers of epochs (e.g. `50 100`) | both |

### Plots and benchmarking

| Flag | Meaning | Modes |
|---|---|---|
| `--umap_labels` | required unless training only: obs columns to color the UMAPs by | both |
| `--plot_unintegrated` | also plot UMAPs of the PCA of the unintegrated data | both |
| `--plot_counterfactual` | also plot UMAPs of the counterfactual (batch-corrected) data | PIANO |
| `--n_pcs_pca` | number of principal components for the PCA plots | both |
| `--scib_benchmarking` | run integration benchmarking; needs `--batch_key` | both |
| `--celltype` | the obs column of cell types for benchmarking | both |
