# Classes and functions

This page lists the public names of the `piano` package and shows how the classes fit together. Most users need only
the model classes and `piano.highly_variable_genes`. The rest are building blocks.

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

## Datasets

These PyTorch datasets hold an AnnData's counts, with its covariates encoded. The memory mode picks which one is used.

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
- `highly_variable_genes`: selects Seurat v3 highly variable genes from raw counts, with scanpy's API. It works across
  one or several AnnDatas, in memory or backed.
- `read_gene_set_genes`: returns the genes of `var_names` (e.g. `adata.var_names`) that a gene set file lists.
- `encode_categorical_covariates`: gives the integer codes of categorical covariates, as the datasets use them.
- `encode_continuous_covariates`: gives z-scored continuous covariates. The model classes themselves use continuous
  covariates as given.
- `time_code`: a context manager that prints how long its block took.

## UMAP and KNN helpers

These are the building blocks of `python -m piano`'s plots. They are imported when first used, and they are not a
stable API. They are `plot_umaps`, `faiss_knn`, `faiss_knn_to_umap_graph`, `FAISS_KNN`, `pca_init`,
`optimize_embedding`, and `faiss_umap`.

## How the classes fit together

The diagram shows the classes you meet in the code. Those marked internal live in `piano.core` and may change.

```mermaid
flowchart TD
  M["piano.model.PIANO / piano.model.SCVI"] -->|"settings"| C["Config (internal):<br/>model, data, training and output settings"]
  M -->|"training data"| TD["TrainingData (internal)"]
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
  M -->|"get_latent_representation(), get_counterfactuals()"| N
  M -->|"prepare loader"| I["inference (internal)"]
  I -->|"query datasets"| D
  M -->|"save(), load(), load_weights()"| FS["files: settings, weights, history and training state"]
```
