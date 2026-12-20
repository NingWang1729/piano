# Classes and functions

This page lists the public names of the `piano` package and shows how the classes fit together. Most users need only
the model classes and `piano.pp.highly_variable_genes`. The rest are building blocks.

## Import paths

After `import piano`, choose the namespace by task.

| Task | Where to look |
|---|---|
| Fit a model or run inference on AnnData | `piano.model` |
| Work with PyTorch networks | `piano.nn` |
| Customize training inputs or loaders | `piano.data` |
| Select highly variable genes or build a neighbor graph | `piano.pp` |
| Compute a UMAP embedding | `piano.tl` |
| Plot a UMAP or export one PNG per label | `piano.pl` |
| Read a gene list, encode covariates, or use dataset classes | `piano.utils` |
| Set the package seed | `piano.settings` |

## Model classes

- `piano.model.PIANO`: PIANO's own model, with the API of scvi-tools' `scvi.model`.
- `piano.model.SCVI`: scvi-tools' SCVI model, trained by PIANO. Pass `exact=True` to get scvi-tools' own numbers.

`import piano` also loads `piano.model`. [Using PIANO's model classes](usage.md) describes both classes.

## PyTorch modules

Each model exposes its PyTorch network as `model.module`. The networks in `piano.nn` share the abstract
base class `Etude`. A model handles AnnData, training, and saved state. A module works with tensors.
For example, `model.train(max_epochs=10)` fits the model and `model.module.eval()` switches the network to evaluation mode.

For AnnData, use `model.get_latent_representation(adata)`. If you already have a loader of tensors, you can
call any network directly. Each batch contains gene counts followed by encoded covariates in the order the
network expects.

```python
from piano.nn import Etude

def embed(network: Etude, loader):
    return network.get_latent_representation(loader)

latents = embed(model.module, loader)
```

`network.posterior(counts)` takes just the gene counts.
Counterfactual inference is optional. On both PIANO variants, `network.get_counterfactuals(loader)` reconstructs
counts. Pass `mask` and `counterfactuals` to replace encoded covariates, or use `model.get_counterfactuals` with
named covariates and AnnData. Both scVI variants raise `NotImplementedError` on the network call.

- `EtudeKsiPsi`: PIANO's default negative binomial parameterization (`parameterization='ksi-psi'`).
- `EtudeMuTheta`: PIANO with mean and inverse dispersion (`parameterization='mu-theta'`).
- `EtudeSCVI`: scvi-tools 1.4.2's VAE. It is the network of `piano.model.SCVI`.
- `ExactEtudeSCVI`: an `EtudeSCVI` that computes bit for bit as scvi-tools does. It is the network of
  `piano.model.SCVI(exact=True)`.
- `GradReverse` and `grad_reverse`: gradient reversal, which trains PIANO's adversary against the encoder.

## Training data

Pass an AnnData directly for the defaults. To reuse the same inputs or change how batches are built, pass
`piano.data.TrainingData` to either model.

```python
data = piano.data.TrainingData(adata)
model = piano.model.PIANO(data, batch_key="batch")
reference = piano.model.SCVI(data, batch_key="batch")
```

Each model applies its own layer, copy policy and memory mode. It fits one covariate mapping across its
training inputs and reuses it for queries. The models keep separate training caches. Inference can use a
matching cache, but it never populates or replaces it.

To customize loading, supply one or both factories when creating the inputs.

```python
def load_batches(dataset, **options):
    loader, cells = piano.data.make_loader(dataset, **options)
    print(f"Reading {cells} cells in {len(loader)} batches")
    return loader, cells

data = piano.data.TrainingData(adata, loader_factory=load_batches)
```

- `dataset_factory(adata, memory_mode, config, encodings, stratify_column)` prepares one dataset per input.
  Use the supplied gene order and fitted encodings. Queries pass `None` for the stratification column.
  The default is `piano.data.make_dataset`.
- `loader_factory(dataset, **options)` returns a repeatable iterable with a batch count (`len(loader)`)
  and the number of cells actually yielded per epoch. Keep the final partial batch unless `drop_last=True`.
  Honor the supplied indices, generator, worker initialization function, and sampling options.
  Keep inference rows in order. Yield float32 batches of counts followed by covariates, or use
  `piano.data.make_loader` for the built-in transfer optimizations.

Saved models keep the encodings and omit the factories. Pass `adata=data` to `load()` to use the same
factories again. The current input format is AnnData.

## Datasets

The PyTorch datasets in `piano.utils` hold counts and encoded covariates. The memory mode selects the dataset.

- `AnnDataset`: dense counts, in CPU or GPU memory. It serves the memory modes 'CPU' and 'GPU'.
- `SparseGPUAnnDataset`: sparse counts in GPU memory, for 'SparseGPU'. The counts are stored as a
  `SparseTritonMatrix`, a CSR matrix on the GPU, which needs triton.
- `SparseCPUAnnDataset`: sparse counts in CPU memory, for 'SparseCPU'. It is the only dataset that takes sparse
  continuous covariates.
- `BackedAnnDataset`: counts read from a .h5ad file on disk, for 'backed'.
- `ConcatAnnDataset`: several datasets as one, for several training AnnDatas.
- `TensorBatchSampler`: draws minibatches of cell indices. It can limit each epoch to at most `samples_per_class`
  cells of each class.

## Functions and settings

- `piano.settings`: the package settings. `piano.settings.seed` is the seed of the models you create afterwards.
- `piano.pp.highly_variable_genes`: selects Seurat v3 highly variable genes from raw counts, with scanpy's API. It works across
  one or several AnnDatas, in memory or backed.
- `piano.utils.read_gene_set_genes`: returns the genes of `var_names` (e.g. `adata.var_names`) that a gene set file lists.
- `piano.utils.encode_categorical_covariates`: gives the integer codes of categorical covariates, as the datasets use them.
- `piano.utils.encode_continuous_covariates`: gives z-scored continuous covariates. The model classes themselves use continuous
  covariates as given.
- `piano.utils.time_code`: a context manager that prints how long its block took.

## UMAP and KNN helpers

With latent coordinates in `adata.obsm["X_PIANO"]`, build the graph with Scanpy's neighbor function.
PIANO's CPU UMAP reads the graph and writes coordinates to `adata.obsm["X_umap"]`.

```python
piano.pp.neighbors(adata, use_rep="X_PIANO")
piano.tl.umap(adata)
```

Use `piano.pl.umap` for Scanpy's plotting options. The CLI and tutorial use `piano.pl.plot_umaps`
to write a separate PNG for each observation column, such as `figures/X_umap__batch.png`.

```python
piano.pl.umap(adata, color="batch")
piano.pl.plot_umaps(adata, ["batch", "cell_type"], outdir="figures")
```

The following helpers in `piano.utils` load on first use and may change.
They are `faiss_knn`, `faiss_knn_to_umap_graph`, `FAISS_KNN`, `pca_init`,
`optimize_embedding`, and `faiss_umap`.

## How the classes fit together

The diagram shows the classes you meet in the code. Those marked internal live in `piano.core` and may change.

```mermaid
flowchart TD
  M["piano.model.PIANO / piano.model.SCVI"] -->|"settings"| C["Config (internal):<br/>model, data, training and output settings"]
  M -->|"training data"| TD["piano.data.TrainingData"]
  TD -->|"encode_covariates"| E["Encodings (internal):<br/>covariate encodings"]
  TD --> D["datasets: AnnDataset, SparseGPUAnnDataset,<br/>SparseCPUAnnDataset, BackedAnnDataset, ConcatAnnDataset"]
  C --> F["build_network (internal)"]
  E --> F
  F --> N["piano.nn.Etude implementations:<br/>EtudeKsiPsi, EtudeMuTheta,<br/>EtudeSCVI, ExactEtudeSCVI"]
  M -->|"holds"| S["ModelState (internal):<br/>settings, encodings, network"]
  S --> N
  M -->|"train()"| R["TrainingRun (internal)"]
  R --> T["Trainer (internal)"]
  T --> P["training plans (internal): PianoTrainingPlan,<br/>ScviTrainingPlan, ExactScviTrainingPlan"]
  P --> N
  R --> D
  P --> L["loader factory"]
  I --> L
  M -->|"get_latent_representation(), get_counterfactuals()"| N
  M -->|"prepare loader"| I["inference (internal)"]
  I -->|"query datasets"| D
  M -->|"save(), load(), load_weights()"| FS["files: settings, weights, history and training state"]
```
