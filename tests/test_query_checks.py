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

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix, hstack

import piano.model

N_CELLS = 200
N_GENES = 50
SMALL_MODEL = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 8}  # Fast to train; the query checks are what is tested


# ---------------------------------------------------------------------------
# Helpers: small count matrix with a batch covariate, optionally with some invalid values, and a model trained on it once
# ---------------------------------------------------------------------------
def make_adata(invalid_values=(), sparse=True, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)
    X[0, :len(invalid_values)] = invalid_values
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(X) if sparse else X, obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


@pytest.fixture(scope='module')
def model():
    """A PIANO model trained for one CPU epoch on valid counts, in memory mode 'CPU'."""
    model = piano.model.PIANO(make_adata(), memory_mode='CPU', compile_model=False, categorical_covariate_keys=['batch'],
                              **SMALL_MODEL)
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')
    return model


def get_latent_representation(model, adata, **kwargs):
    return model.get_latent_representation(adata, **kwargs)


def get_counterfactuals(model, adata, **kwargs):
    return model.get_counterfactuals(adata, **kwargs)


QUERIES = [get_latent_representation, get_counterfactuals]


# ---------------------------------------------------------------------------
# Invalid query counts raise instead of being changed (NaN stored as 0, -5 as 65531 in uint16)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('query', QUERIES)
@pytest.mark.parametrize('sparse', [True, False], ids=['csr', 'dense'])
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
@pytest.mark.parametrize('invalid_value', [np.nan, np.inf, -5.0])
def test_invalid_query_counts_raise(model, query, sparse, memory_mode, invalid_value):
    with pytest.raises(ValueError, match=r'adata query\.X has .* must be finite and non-negative'):
        query(model, make_adata([invalid_value], sparse=sparse, seed=1), memory_mode=memory_mode)


@pytest.mark.parametrize('query', QUERIES)
def test_valid_query_returns_one_row_per_cell(model, query):
    result = query(model, make_adata(seed=1))
    assert result.shape[0] == N_CELLS and np.isfinite(result).all()


# ---------------------------------------------------------------------------
# The backed or in-memory check uses the memory mode requested for the query, not the training one
# ---------------------------------------------------------------------------
@pytest.fixture
def backed_query(tmp_path):
    make_adata(seed=1).write_h5ad(tmp_path / 'query.h5ad')
    return ad.read_h5ad(tmp_path / 'query.h5ad', backed='r')


@pytest.mark.parametrize('query', QUERIES)
@pytest.mark.parametrize('memory_mode', [None, 'CPU', 'SparseCPU'])
def test_backed_query_refused_in_memory_modes(model, query, backed_query, memory_mode):
    expected_mode = memory_mode or model.settings['memory_mode']
    with pytest.raises(ValueError, match=f"adata query keeps its counts on disk, which memory_mode='{expected_mode}'"):
        query(model, backed_query, memory_mode=memory_mode)


@pytest.mark.parametrize('query', QUERIES)
def test_in_memory_query_refused_in_backed_mode(model, query):
    with pytest.raises(ValueError, match='adata query is in memory, but backed mode keeps counts on disk'):
        query(model, make_adata(seed=1), memory_mode='backed')


def test_backed_query_in_backed_mode_matches_in_memory(model, backed_query):
    # A model trained in memory embeds a backed query when backed mode is requested (posterior means)
    latent = model.get_latent_representation(backed_query, memory_mode='backed')
    np.testing.assert_allclose(latent, model.get_latent_representation(make_adata(seed=1)), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Latent queries can use partial panels. Counterfactuals still need every model gene here.
# ---------------------------------------------------------------------------
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
ALL_MODES = ['CPU', 'SparseCPU', 'backed', pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU)]


def as_memory_mode(adata, memory_mode, tmp_path):
    # Backed mode needs an AnnData read from disk, so it is written to tmp_path and read back with backed='r'
    if memory_mode != 'backed':
        return adata
    adata.write_h5ad(tmp_path / 'query.h5ad')
    return ad.read_h5ad(tmp_path / 'query.h5ad', backed='r')


@pytest.mark.parametrize('memory_mode', ALL_MODES)
def test_counterfactual_missing_training_gene_raises(model, memory_mode, tmp_path):
    adata = make_adata(seed=1)
    adata = adata[:, [gene for gene in adata.var_names if gene != 'gene_3']].copy()
    with pytest.raises(ValueError, match=r"adata query is missing 1 of the 50 selected genes, e\.g\. \['gene_3'\]"):
        model.get_counterfactuals(as_memory_mode(adata, memory_mode, tmp_path), memory_mode=memory_mode)

@pytest.mark.parametrize('memory_mode', ALL_MODES)
@pytest.mark.parametrize('sparse', [True, False])
def test_latent_query_aligns_partial_panel_once(model, memory_mode, sparse, tmp_path):
    query = make_adata(seed=1, sparse=sparse)
    # Keep the first and last model genes, with an unrelated column between them.
    # Slice after opening the file to detect accidental reads of genes outside a backed view.
    expected = query.copy()
    counts = expected.X.toarray() if sparse else expected.X
    counts[:, 1:-1] = 0
    expected.X = counts
    query.var_names = ['extra' if name == 'gene_4' else name for name in query.var_names]
    del query.obs['batch']
    subset = as_memory_mode(query, memory_mode, tmp_path)[:, [49, 4, 0]]
    rows = [7, 3, 7, 1, 0]
    reference = model.get_latent_representation(expected, rows, batch_size=2)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        actual = model.get_latent_representation(subset, rows, memory_mode=memory_mode, batch_size=2)
    messages = [str(item.message) for item in record if item.category is UserWarning]
    assert len(messages) == 1
    assert '2 of 50' in messages[0] and 'fill 48 with zeros' in messages[0]
    assert 'ignore 1 from the query' in messages[0]
    np.testing.assert_array_equal(actual, reference)

@pytest.mark.parametrize('missing, extra', [(0, 0), (1, 0), (0, 1)])
def test_latent_query_warns_only_for_gene_set_changes(model, missing, extra):
    query = make_adata(seed=1)[:, missing:].copy()
    if extra:
        query = ad.concat([query, ad.AnnData(np.ones((N_CELLS, 1)), obs=query.obs.copy(),
                                            var=pd.DataFrame(index=['extra']))], axis=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.get_latent_representation(query)
    messages = [str(item.message) for item in record if item.category is UserWarning]
    assert len(messages) == int(bool(missing or extra))
    if messages:
        assert f'fill {missing} with zeros' in messages[0]
        assert f'ignore {extra} from the query' in messages[0]

@pytest.mark.parametrize('label', ['a', 'unseen', None])
def test_latent_query_reorders_silently_regardless_of_batch(model, label):
    query = make_adata(seed=1)
    reference = model.get_latent_representation(query)
    query.obs['batch'] = label
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        actual = model.get_latent_representation(query[:, ::-1])
    np.testing.assert_array_equal(actual, reference)

def test_latent_query_validates_genes_even_for_empty_selection(model):
    query = make_adata(seed=1)
    with pytest.warns(UserWarning, match='Model gene coverage in the query is 1 of 50'):
        result = model.get_latent_representation(query[:, :1], indices=[])
    assert result.shape == (0, 8)
    query.var_names = [f'other_{i}' for i in range(N_GENES)]
    with pytest.raises(ValueError, match='no genes in common'):
        model.get_latent_representation(query, indices=[])

@pytest.mark.parametrize('names', [['gene_1', 'gene_1'], ['gene_1', 42]])
def test_latent_query_rejects_ambiguous_gene_names(model, names):
    query = make_adata(seed=1)[:, :2].copy()
    query.var.index = pd.Index(names)
    with pytest.raises(ValueError, match='unique'):
        model.get_latent_representation(query)

@pytest.mark.parametrize('query', QUERIES)
@pytest.mark.parametrize('memory_mode', ALL_MODES)
def test_query_with_reordered_and_extra_genes_works(model, query, memory_mode, tmp_path):
    # Coverage (unchanged behaviour): a query with every training gene, in another order and with an extra gene,
    # is subset to the training genes
    adata = make_adata(seed=1)
    X = hstack([adata.X, csr_matrix(np.ones((N_CELLS, 1), dtype=np.float32))], format='csr')
    adata = ad.AnnData(X=X, obs=adata.obs.copy(), var=pd.DataFrame(index=list(adata.var_names) + ['not_a_training_gene']))
    adata = adata[:, adata.var_names[::-1]].copy()
    result = query(model, as_memory_mode(adata, memory_mode, tmp_path), memory_mode=memory_mode)
    assert result.shape[0] == N_CELLS and np.isfinite(result).all()
