# PIANO

PIANO (Probabilistic Inference Autoencoder Networks for multi-Omics) integrates single-cell and spatial datasets by
learning a generative model of gene expression data. PIANO enables latent-space integration, batch-corrected counts,
and in silico simulations. PIANO follows the API design used by scvi-tools, which facilitates easy adoption of PIANO
into existing integration pipelines that currently use scvi-tools.

## Installation
For AnnData alone, install `piano-integration`. For large datasets or mixed AnnData and AnnTile inputs,
we recommend `piano-integration[anntile]`. The extra supports CPU and GPU training.

With [uv](https://docs.astral.sh/uv/) (recommended):
```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install "piano-integration[anntile]"
```
For faster CLI plots, install `piano-integration[anntile,embedding]`. The `embedding` extra adds
piu_mosso for neighbors and UMAP. Use `--embedding_backend scanpy` to keep the Scanpy path.

Or with conda:
```bash
conda create -n piano python=3.11 -y
conda activate piano
pip install "piano-integration[anntile]"
```
The [Installation](https://github.com/NingWang1729/piano/blob/master/docs/installation.md) page
lists the extras and shows how to install from source. It also covers the C++ compiler that CPU training needs, and
Triton on ARM.

## Quick start

PIANO trains on raw counts, either in `adata.X` or in a layer. The examples shown here keep them in a layer,
`layer='counts'`. All genes in the input AnnData are used for training, so select the genes to use beforehand.

```python
import piano

piano.pp.highly_variable_genes(adata, n_top_genes=4096, layer='counts', batch_key='batch', subset=True)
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

## Training across AnnData and AnnTile

Pass open objects to the Python model API. Each input needs the same genes in the same order and
the covariate columns used by the model. Select a shared panel before training. Both inputs here
contain raw counts in `X` and batch labels in `obs["batch"]`.

```python
import anndata as ad
import anntile
import piano

adata = ad.read_h5ad("rna.h5ad")
tiles = anntile.open("spatial.anntile", mode="backed")
genes = adata.var_names.intersection(tiles.var_names, sort=False)
sources = [adata[:, genes], tiles[:, genes]]
model = piano.model.PIANO(sources, batch_key="batch")
model.train(batch_size=512, drop_last=False)
latent = model.get_latent_representation()
```

Both gene slices create views. When you construct the model, PIANO copies the selected
counts from the in-memory AnnData view, even with `copy_adata=False`. It keeps the AnnTile
view and shares its compressed counts. Training may cache data according to `memory_mode`.

The first rows of `latent` correspond to `adata`, followed by the cells in the original AnnData order or the requested view order.
PIANO fits one batch vocabulary across sources and applies `drop_last` once per epoch. A final training
batch of one cell is incompatible with batch normalization.

For GPU training, open tiles with `mode="backed"` and set the model's `memory_mode="GPU"`.
Opening tiles with `mode="gpu"` also keeps compressed frames for random access in GPU memory.
For analysis alongside training, open with `mode="cpu"` to keep those frames in host RAM.

Use one `memory_mode` for the model. For a backed H5AD with an AnnTile, pass `memory_mode="backed"`.
Keep the sources open and unchanged. Save the model without embedding the data and pass the same
sources to `piano.model.PIANO.load(path, adata=sources)` to train again from the saved weights.

### How PIANO chooses the loader

AnnData alone uses the usual PyTorch loader. With a mixture of sources, PIANO shuffles
individual AnnData cells and blocks from randomized AnnTile stores in one pool each epoch.
Each store uses its own block size. A short final block stays in the pool. The proportions
of the sources can vary across minibatches. PIANO chooses a random starting cell so that
every cell has the same chance of falling in a dropped final batch.

Randomized stores with a common block size that divides the batch size use one shared `AnnTileLoader`.
Pooling blocks changes the seeded training order compared with sampling each store separately.
With `shuffle=False`, PIANO keeps input order. It uses indexed reads for stores whose
blocks would reorder the cells. AnnTile reports eligibility through `block_size(shuffle=...)`.
Gene-only views work directly. CPU and SparseCPU use AnnTile's compressed
CPU mode, GPU and SparseGPU use GPU mode, and backed reads from disk.

When shuffling, PIANO samples file-order and user-ordered stores by cell because their
neighbors may be correlated. These stores and cell subsets use indexed reads from the open tiles.
Other eligible stores can still stream blocks in the same run. Stratified sampling, scVI
splits, and explicit positive worker counts use indexed reads for all tiles. PIANO warns
when training takes this path.

PIANO applies `drop_last=True` once across all sources. Pass `drop_last=False` to include
a partial batch. Compiled block training can cache separate graphs for the two sizes.

### Per-cell inference

Use the same model calls for AnnData and AnnTile. Results follow the input cells.
For example, store a latent representation in an AnnData object's observation matrix:

```python
adata.obsm["X_latent"] = model.get_latent_representation(adata)
```

PIANO latent queries need the count layer and at least one model gene. They ignore batch labels and all other
covariates. Genes are aligned by name. PIANO warns once if it pads missing genes with zeros or ignores extra genes.
SCVI latent queries require all training genes.
Counterfactual queries still need the model’s covariate columns.

Both methods predict all cells by default. To select a subset, pass positions, unique observation names, or a boolean mask.
Positions refer to the inputs in the order supplied. Only selected rows go through
the model. Repeats get independent Monte Carlo draws.

```python
latent = model.get_latent_representation(indices=[8, 2, 8])
counts = model.get_counterfactuals(indices=[8, 2, 8])
```

By default, PIANO can group reads across batches and restore the requested
output order. This can change which cells receive which seeded draws. Pass
`traversal="logical"` to either prediction method to process rows in request
order. Exact scVI always uses logical traversal.

On shuffled stores, the cells in the final short batch can change. GPU kernels
may round differently for different batch sizes, especially with TF32. Use
`matmul_precision="highest"` to request full FP32 matrix multiplication.

### Fixed training order

Pass `model.train(cell_order=order, drop_last=False)` to repeat an exact sequence each epoch.
Use each zero-based row position once, numbering all inputs consecutively in their current
order. For example, with two cells in each of two inputs, `[0, 2, 1, 3]` alternates sources.
This overrides shuffling for one training call. The usual `drop_last=True` omits the same
remainder every epoch. Supply the order again when resuming. AnnTile uses indexed reads.
This option requires PIANO without stratified sampling. For the CLI, save the integer
array with `np.save("order.npy", order)` and pass `--cell_order order.npy`.

## Command line
```bash
python -m piano --adata_train_list adata.h5ad --outdir results \
  --categorical_covariate_keys batch donor --umap_labels batch donor
```

With the `[anntile]` extra, `--adata_train_list counts.anntile other.h5ad` can mix formats.
Use matching gene names in the same order for joint HVG selection. The CLI opens tiles
backed and passes selected views to the model. `--memory_mode` controls training storage.
Plots use the first input unless you pass a separate `--adata_valid` file.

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
  memory modes, training, inference, saving, and checkpoints.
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
