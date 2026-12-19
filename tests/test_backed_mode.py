"""
PIANO: Probabilistic Inference Autoencoder Networks for multi-Omics
Copyright (C) 2025 Ning Wang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import pickle
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csc_matrix, csr_matrix

import piano.model
from piano.utils import highly_variable_genes
from piano.utils.data import AnnDataset, BackedAnnDataset

N_CELLS = 300
N_GENES = 80
N_TOP_GENES = 30
COVARIATES = ['species', 'donor']
SMALL_MODEL = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 8}  # Fast to train; the data path is what is tested
CLASS_NAMES = ['PIANO', 'SCVI']
LARGE_COUNTS = [65535, 65536, 70000, 1_000_000]  # The largest uint16, then counts above it (as in test_count_storage)


# ---------------------------------------------------------------------------
# Helper: negative binomial counts with a species batch, written as CSR and dense .h5ad once per test module
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    mu = 10 ** rng.uniform(-1.5, 1, N_GENES) * rng.uniform(0.5, 2.0, (N_CELLS, N_GENES))
    counts = rng.negative_binomial(2, 2 / (2 + mu)).astype(np.float32)
    obs = pd.DataFrame({
        'species': pd.Categorical(rng.choice(['human', 'macaque', 'marmoset'], N_CELLS)),
        'donor': pd.Categorical(rng.choice(['d1', 'd2'], N_CELLS)),
    }, index=[f'cell_{seed}_{i}' for i in range(N_CELLS)])
    return ad.AnnData(X=csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f'gene_{i}' for i in range(N_GENES)]))


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    """The data in memory, and paths of it written with X stored as CSR and as dense."""
    directory = tmp_path_factory.mktemp('backed')
    adata = make_adata()
    paths = {'csr': str(directory / 'csr.h5ad'), 'dense': str(directory / 'dense.h5ad')}
    adata.write_h5ad(paths['csr'])
    ad.AnnData(X=adata.X.toarray(), obs=adata.obs, var=adata.var).write_h5ad(paths['dense'])
    return adata, paths


def in_memory_batch(adata, rows):
    return AnnDataset(adata.copy(), memory_mode='CPU', categorical_covariate_keys=COVARIATES)[rows]


# ---------------------------------------------------------------------------
# Backed batches read only their cells from disk and equal the in-memory batches
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('source', ['csr', 'dense', 'backed_anndata'])
def test_backed_batches_match_in_memory(files, source):
    adata, paths = files
    data = ad.read_h5ad(paths['csr'], backed='r') if source == 'backed_anndata' else paths[source]
    dataset = BackedAnnDataset(data, categorical_covariate_keys=COVARIATES)
    rows = torch.tensor([7, 3, N_CELLS - 1, 3, 0])  # Unsorted, with a repeat
    # Previously backed batches held only the covariates (no genes)
    assert torch.equal(dataset[rows], in_memory_batch(adata, rows))
    assert dataset.adata.isbacked  # The counts stay on disk


def test_backed_var_subset_reads_genes_in_requested_order(files):
    adata, paths = files
    genes = adata.var_names[::-1][:10]  # Not in file order
    dataset = BackedAnnDataset(paths['csr'])
    dataset.set_var_subset(genes)
    rows = torch.arange(5)
    assert torch.equal(dataset[rows], torch.from_numpy(adata[:5, genes].X.toarray()))
    with pytest.raises(ValueError, match='missing'):
        dataset.set_var_subset(['not_a_gene'])

@pytest.mark.parametrize('source', ['csr', 'dense'])
def test_backed_gene_subset_keeps_covariates_aligned(tmp_path, source):
    # Coverage for repeated cells with distinct donors. Write both storage formats under tmp_path.
    counts = np.arange(12, dtype=np.float32).reshape(3, 4)
    obs = pd.DataFrame({'donor': pd.Categorical(['a', 'b', 'c'])}, index=['x', 'y', 'z'])
    adata = ad.AnnData(X=csr_matrix(counts) if source == 'csr' else counts, obs=obs)
    path = tmp_path / 'counts.h5ad'
    adata.write_h5ad(path)

    dataset = BackedAnnDataset(path, categorical_covariate_keys=['donor'])
    dataset.set_var_subset(adata.var_names[[3, 1]])
    rows = torch.tensor([2, 0, 2, 1])
    expected = AnnDataset(adata[:, [3, 1]].copy(), memory_mode='CPU', categorical_covariate_keys=['donor'])
    assert torch.equal(dataset[rows], expected[rows])

def test_backed_dataset_reopens_its_file_after_pickling(files):
    # DataLoader workers receive a pickled copy, which must not carry the open file
    _, paths = files
    dataset = BackedAnnDataset(paths['csr'], categorical_covariate_keys=COVARIATES)
    rows = torch.tensor([4, 1])
    assert torch.equal(pickle.loads(pickle.dumps(dataset))[rows], dataset[rows])


def test_backed_dataset_refuses_in_memory_anndata(files):
    adata, _ = files
    with pytest.raises(ValueError, match='keeps counts on disk'):
        BackedAnnDataset(adata)


def test_backed_dataset_refuses_csc_on_disk(tmp_path):
    adata = make_adata()
    adata.X = csc_matrix(adata.X)
    adata.write_h5ad(tmp_path / 'csc.h5ad')
    with pytest.raises(ValueError, match='CSC'):
        BackedAnnDataset(str(tmp_path / 'csc.h5ad'))


# ---------------------------------------------------------------------------
# Counts above 65535 are clipped as they are read, as the in-memory modes store them
# ---------------------------------------------------------------------------
def write_first_cell(tmp_path, X_format, values):
    """make_adata() with the first cell's first genes set to values, written to tmp_path with X as CSR or dense."""
    adata = make_adata()
    X = adata.X.toarray()
    X[0, :len(values)] = values
    adata.X = csr_matrix(X) if X_format == 'csr' else X
    path = str(tmp_path / f'{X_format}.h5ad')
    adata.write_h5ad(path)
    return adata, path


def clipping_warnings(records):
    return [record for record in records if 'above 65535' in str(record.message)]


@pytest.mark.parametrize('X_format', ['csr', 'dense'])
def test_backed_batches_clip_counts_above_uint16_max(tmp_path, X_format):
    adata, path = write_first_cell(tmp_path, X_format, LARGE_COUNTS)
    dataset = BackedAnnDataset(path, categorical_covariate_keys=COVARIATES)
    rows = torch.tensor([0, 5, 0])

    # Previously backed batches kept 65536, 70000 and 1e6, while the in-memory modes stored 65535; now both clip them,
    # and the first batch that clips warns once for the dataset
    with pytest.warns(UserWarning, match='above 65535') as records:
        batch = dataset[rows]
        dataset[torch.tensor([3, 0])]
    assert len(clipping_warnings(records)) == 1
    assert batch[0, :len(LARGE_COUNTS)].tolist() == [65535] * len(LARGE_COUNTS)
    assert torch.equal(batch, in_memory_batch(adata, rows))
    assert ad.read_h5ad(path).X[0, 2] == 70000  # The file is unchanged


def test_backed_batches_check_only_selected_genes(tmp_path):
    # Coverage: counts above 65535 in genes that set_var_subset leaves out are not read, so they raise no warning
    adata, path = write_first_cell(tmp_path, 'csr', LARGE_COUNTS)
    dataset = BackedAnnDataset(path)
    dataset.set_var_subset(adata.var_names[len(LARGE_COUNTS):])
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        dataset[torch.tensor([0])]
    assert clipping_warnings(records) == []


def test_backed_batches_keep_non_integers_but_clip_above_uint16_max(tmp_path):
    # The one known difference from the in-memory modes, which store a file with any non-integer value as float32,
    # unclipped: backed mode keeps 2.7 unrounded but clips 70000 in any file. Previously it kept 70000
    _, path = write_first_cell(tmp_path, 'csr', [2.7, 70000])
    with pytest.warns(UserWarning, match='above 65535'):
        batch = BackedAnnDataset(path)[torch.tensor([0])]
    torch.testing.assert_close(batch[0, :2], torch.tensor([2.7, 65535.0]))


# ---------------------------------------------------------------------------
# Seurat v3 HVGs on backed data, read from disk in chunks, equal the in-memory result
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('source', ['csr', 'dense'])
@pytest.mark.parametrize('batch_key', ['species', None], ids=['batch_key', 'no_batch_key'])
@pytest.mark.parametrize('chunk_size', [10_000, 97, 299], ids=['one_chunk', 'chunks', 'one_cell_remainder'])
def test_backed_hvgs_match_in_memory(files, source, batch_key, chunk_size):
    adata, paths = files
    expected = highly_variable_genes(adata.copy(), n_top_genes=N_TOP_GENES, batch_key=batch_key, inplace=False)
    backed = highly_variable_genes(ad.read_h5ad(paths[source], backed='r'), n_top_genes=N_TOP_GENES, batch_key=batch_key,
                                   inplace=False, chunk_size=chunk_size)
    np.testing.assert_array_equal(backed['highly_variable'].to_numpy(), expected['highly_variable'].to_numpy())
    for column in ['means', 'variances', 'variances_norm']:
        np.testing.assert_allclose(backed[column].to_numpy(dtype=np.float64), expected[column].to_numpy(dtype=np.float64),
                                   rtol=1e-10, err_msg=column)
    # Chunked sums differ in the last bits, which can swap the ranks of genes tied to that precision
    np.testing.assert_allclose(backed['highly_variable_rank'].to_numpy(dtype=np.float64),
                               expected['highly_variable_rank'].to_numpy(dtype=np.float64), atol=1, equal_nan=True)


def test_backed_model_trains_on_genes_selected_first_like_in_memory(files):
    # Coverage: genes selected first with highly_variable_genes, subset in memory and as a gene-subset view of the backed
    # AnnData (which cannot be subset in place); the model trains on the same genes in both
    adata, paths = files
    in_memory = adata.copy()
    highly_variable_genes(in_memory, n_top_genes=N_TOP_GENES, batch_key='species', subset=True)
    backed = ad.read_h5ad(paths['csr'], backed='r')
    hvg = highly_variable_genes(backed, n_top_genes=N_TOP_GENES, batch_key='species', inplace=False)
    backed_view = backed[:, hvg.index[hvg['highly_variable'].to_numpy()]]
    models = [piano.model.PIANO(in_memory, memory_mode='CPU', compile_model=False, **SMALL_MODEL),
              piano.model.PIANO(backed_view, memory_mode='backed', compile_model=False, **SMALL_MODEL)]
    assert len(models[0].var_names) == N_TOP_GENES
    np.testing.assert_array_equal(np.asarray(models[1].var_names), np.asarray(models[0].var_names))


# ---------------------------------------------------------------------------
# End-to-end: one CPU training epoch in backed mode
# ---------------------------------------------------------------------------
def train_one_epoch(adata, **kwargs):
    """The latents of a small PIANO model on adata in backed mode, trained for one epoch on the CPU."""
    model = piano.model.PIANO(adata, memory_mode='backed', compile_model=False, categorical_covariate_keys=COVARIATES,
                              **SMALL_MODEL, **kwargs)
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')
    return model.get_latent_representation()


def test_backed_model_trains_one_epoch(files):
    _, paths = files
    latent = train_one_epoch(ad.read_h5ad(paths['csr'], backed='r'))
    assert latent.shape == (N_CELLS, SMALL_MODEL['n_latent']) and np.isfinite(latent).all()


def test_backed_model_trains_on_several_datasets(files):
    # Several backed datasets train together through ConcatAnnDataset
    _, paths = files
    latent = train_one_epoch([ad.read_h5ad(paths['csr'], backed='r'), ad.read_h5ad(paths['dense'], backed='r')])
    assert latent.shape == (2 * N_CELLS, SMALL_MODEL['n_latent']) and np.isfinite(latent).all()


# ---------------------------------------------------------------------------
# Unsupported inputs fail when the model is created
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_backed_model_refuses_in_memory_anndata(files, class_name):
    adata, _ = files
    with pytest.raises(ValueError, match='keeps counts on disk'):
        getattr(piano.model, class_name)(adata, memory_mode='backed', compile_model=False)


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_in_memory_modes_refuse_backed_anndata(files, class_name):
    _, paths = files
    with pytest.raises(ValueError, match="memory_mode='backed'"):
        getattr(piano.model, class_name)(ad.read_h5ad(paths['csr'], backed='r'), memory_mode='CPU',
                                         compile_model=False)


def test_backed_model_refuses_sparse_continuous_covariates(files):
    _, paths = files
    with pytest.raises(ValueError, match='sparse_continuous_covariate_keys'):
        piano.model.PIANO(ad.read_h5ad(paths['csr'], backed='r'), memory_mode='backed', compile_model=False,
                          sparse_continuous_covariate_keys=[('species', 'donor')])


def test_backed_datasets_must_share_genes(files, tmp_path):
    adata, paths = files
    adata[:, :N_GENES // 2].copy().write_h5ad(tmp_path / 'half_genes.h5ad')
    # The model trains on all genes, so the AnnDatas must have the same genes: raised at creation
    with pytest.raises(ValueError, match='adata 1 has other genes than adata 0'):
        piano.model.PIANO([ad.read_h5ad(paths['csr'], backed='r'),
                           ad.read_h5ad(tmp_path / 'half_genes.h5ad', backed='r')], memory_mode='backed',
                          compile_model=False)
