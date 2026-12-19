# PIANO

PIANO (Probabilistic Inference Autoencoder Networks for multi-Omics) integrates single-cell and spatial datasets by
learning a generative model of gene expression data. PIANO enables latent-space integration, batch-corrected counts,
and in silico simulations. PIANO follows the API design used by scvi-tools, which facilitates easy adoption of PIANO
into existing integration pipelines that currently use scvi-tools.

## Installation
With [uv](https://docs.astral.sh/uv/) (recommended):
```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install "piano-integration[rapids]"  # Or "piano-integration[all]"
```
The `rapids` extra adds GPU neighbors and UMAP for `python -m piano`, and `all` adds every optional package. Both need
Linux and an NVIDIA GPU with CUDA 12. On other machines, install `piano-integration` without these two extras.

Or with conda:
```bash
conda create -n piano python=3.11 -y
conda activate piano
pip install "piano-integration[rapids]"
```
The [Installation](https://github.com/NingWang1729/piano/blob/master/docs/installation.md) page
lists the extras and shows how to install from source. It also covers the C++ compiler that CPU training needs, and
Triton on ARM.

## Quick start

PIANO trains on raw counts, either in `adata.X` or in a layer. The examples shown here keep them in a layer,
`layer='counts'`. All genes in the input AnnData are used for training, so select the genes to use beforehand.

```python
import piano

piano.highly_variable_genes(adata, n_top_genes=4096, layer='counts', batch_key='batch', subset=True)
```

To adopt PIANO in an existing scvi-tools script, switch out the import, the seed line, and the class, and move the
arguments of `setup_anndata` into the constructor.

Example scvi-tools script:
```python
# scvi-tools
scvi.settings.seed = 0
scvi.model.SCVI.setup_anndata(adata, layer='counts', batch_key='batch')
model = scvi.model.SCVI(adata, n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```
To train using PIANO instead, switch the class and pass in the batch as a categorical covariate. This example also
renames the latent representation:
```python
# piano.model.PIANO
piano.settings.seed = 0
model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch'],
                          n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_PIANO'] = model.get_latent_representation()
```
Or keep scvi-tools' SCVI architecture and training mode, and use PIANO's implementation for faster training:
```python
# piano.model.SCVI
piano.settings.seed = 0
model = piano.model.SCVI(adata, layer='counts', batch_key='batch',
                         n_layers=4, n_hidden=512, n_latent=32, gene_likelihood='zinb')
model.train(max_epochs=2048, batch_size=128, early_stopping=True)
adata.obsm['X_scVI'] = model.get_latent_representation()
```

A `piano.model.PIANO` model also provides batch-corrected expected counts through `get_counterfactuals()`. See
[Inference](https://github.com/NingWang1729/piano/blob/master/docs/usage.md#inference) for details.

`piano.model.SCVI(..., exact=True)` reproduces scvi-tools 1.4.2's SCVI bit for bit. The conditions for this are listed
under [Exact mode](https://github.com/NingWang1729/piano/blob/master/docs/scvi_tools_migration.md#exact-mode).

## Command line
```bash
python -m piano --adata_train_list adata.h5ad --outdir results \
  --categorical_covariate_keys batch donor --umap_labels batch donor
```
`python -m piano` runs the whole pipeline, with every setting as a flag. It selects genes, trains the model, and plots
the results. It can also save the latents and run benchmarking.

To customize the pipeline, copy and edit the example script
[run_piano_integration.py](https://github.com/NingWang1729/piano/blob/master/run_piano_integration.py), which uses
`import piano`. The [Command line](https://github.com/NingWang1729/piano/blob/master/docs/command_line.md)
page describes the flags, the modes, and the output.

## Documentation

- [Installation](https://github.com/NingWang1729/piano/blob/master/docs/installation.md): the extras, conda, installing
  from source, the C++ compiler, and Triton on ARM.
- [Using PIANO's model classes](https://github.com/NingWang1729/piano/blob/master/docs/usage.md): data, covariates,
  memory modes, training, inference, saving, and checkpoints. It also lists the
  [settings and defaults](https://github.com/NingWang1729/piano/blob/master/docs/usage.md#settings-and-defaults).
- [Moving from scvi-tools and scanpy](https://github.com/NingWang1729/piano/blob/master/docs/scvi_tools_migration.md):
  how to port a script, what the classes take, exact mode, and how the classes differ from scvi-tools.
- [Command line](https://github.com/NingWang1729/piano/blob/master/docs/command_line.md): the modes, flags, and output
  of `python -m piano`.
- [Model defaults](https://github.com/NingWang1729/piano/blob/master/docs/defaults.md) compares Python and CLI settings.
- [Classes and functions](https://github.com/NingWang1729/piano/blob/master/docs/classes.md): the public API, and how
  the classes fit together.
- [CHANGELOG](https://github.com/NingWang1729/piano/blob/master/CHANGELOG.md): what changed in each version. If you
  used piano 0.2's `Composer`, the entry that removes it shows how its arguments, defaults, and methods map to the
  model classes.

## Citation

Wang N, Cardenas C, Nieto-Caballero VE, Turner D, Feinberg H, Yuan D, Scott N, DeBerardine M, Dan S, Caceres L,
Schembri J, Chang W-J, Yao Z, Lee C, Pillow JW, Krienen FM. PIANO enables generative modeling of gene expression and
scales multi-omics integration to 100 million cells. *Cell Reports Methods* (2026), 101661.
[doi:10.1016/j.crmeth.2026.101661](https://doi.org/10.1016/j.crmeth.2026.101661)

## License

PIANO is free software under the GNU General Public License, version 3 or (at your option) any later version. See
[LICENSE](https://github.com/NingWang1729/piano/blob/master/LICENSE).

## Contact

nw8333 at princeton dot edu
