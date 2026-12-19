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

# Training and queries on the counts of a layer (layer='counts') through the model classes: the same model, latents and
# counterfactuals as the same counts in X; the layer's checks; backed mode refuses a layer.

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 200
N_GENES = 50
N_LATENT = 4

# Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a warning, so every in-memory memory
# mode runs on any node. GPU memory modes train with accelerator='auto': on the GPU where there is one, else on the CPU
# with a warning (accelerator='cpu' refuses a GPU memory mode asked for)
IN_MEMORY_MODES = ['GPU', 'SparseGPU', 'CPU', 'SparseCPU']
IGNORE_FALLBACK = pytest.mark.filterwarnings('ignore:memory_mode=.*needs a CUDA GPU',
                                             'ignore:No CUDA GPU is available')

BACKED_LAYER_MESSAGE = (
    r"layer='counts' cannot be used with memory_mode='backed': backed mode reads counts from X on disk: write the "
    r"counts layer to X, or use an in-memory memory mode"
)


# ---------------------------------------------------------------------------
# Helpers: small count matrix with a batch covariate, either in X or in the layer 'counts' (with X holding other values,
# so a model that read X would give other results), and a PIANO model trained on it for one epoch
# ---------------------------------------------------------------------------
def make_counts(seed=0):
    rng = np.random.default_rng(seed)
    return rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)


def make_x_adata(counts, seed=0):
    """An AnnData with counts in X."""
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], len(counts)))},
                       index=[str(i) for i in range(len(counts))])
    adata = ad.AnnData(X=counts.copy(), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(counts.shape[1])]
    return adata


def make_layer_adata(counts, seed=0, x_values=None):
    """The AnnData of make_x_adata, with counts in layers['counts'] (sparse) and X holding x_values (default: normalized
    log values, which are not counts)."""
    adata = make_x_adata(counts, seed)
    adata.layers['counts'] = csr_matrix(counts)
    if x_values is None:
        x_values = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1) * 1e4)
    adata.X = x_values.astype(np.float32)
    return adata


def make_model(adata, memory_mode='CPU', **kwargs):
    """A small PIANO model on adata in memory_mode, seeded, so two models on the same counts are the same."""
    return piano.model.PIANO(adata, memory_mode=memory_mode, categorical_covariate_keys=['batch'], n_hidden=16,
                             n_layers=1, n_latent=N_LATENT, compile_model=False, random_seed=0, **kwargs)


def trained_model(adata, memory_mode='CPU', **kwargs):
    """make_model(adata, memory_mode, **kwargs), trained for one epoch."""
    model = make_model(adata, memory_mode, **kwargs)
    model.train(max_epochs=1, batch_size=64, accelerator='auto' if memory_mode in ('GPU', 'SparseGPU') else 'cpu')
    return model


def model_weights(model):
    return [weight.detach().cpu().clone() for weight in model.module.state_dict().values()]


def write_backed(adata, path):
    """Write adata to path and read it back backed, as backed mode takes it."""
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


# ---------------------------------------------------------------------------
# Training on a layer gives the same model and latents as training on the same counts in X
# ---------------------------------------------------------------------------
@IGNORE_FALLBACK
@pytest.mark.parametrize('memory_mode', IN_MEMORY_MODES)
def test_layer_trains_like_counts_in_x(memory_mode):
    counts = make_counts()
    from_x = trained_model(make_x_adata(counts), memory_mode)
    from_layer = trained_model(make_layer_adata(counts), memory_mode, layer='counts')

    assert from_layer.settings['layer'] == 'counts'
    assert all(torch.equal(a, b) for a, b in zip(model_weights(from_x), model_weights(from_layer)))
    assert np.array_equal(from_layer.get_latent_representation(), from_x.get_latent_representation())


def test_layer_training_data_in_another_memory_mode_matches_x():
    # The training cells read in another memory mode are read from the layer too
    counts = make_counts()
    from_x = trained_model(make_x_adata(counts))
    from_layer = trained_model(make_layer_adata(counts), layer='counts')

    assert np.array_equal(from_layer.get_latent_representation(memory_mode='SparseCPU'),
                          from_x.get_latent_representation(memory_mode='SparseCPU'))


@pytest.mark.parametrize('layer', [1, ['counts'], True])
def test_layer_that_is_not_a_name_raises_at_creation(layer):
    with pytest.raises(ValueError, match=r"layer must be the name of the layer that holds the raw counts \(a str\), or "
                                         r"None to use X"):
        make_model(make_layer_adata(make_counts()), layer=layer)


# ---------------------------------------------------------------------------
# Queries read the same layer
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
def test_query_layer_gives_the_latents_and_counterfactuals_of_counts_in_x(memory_mode):
    counts = make_counts()
    from_x = trained_model(make_x_adata(counts), memory_mode)
    from_layer = trained_model(make_layer_adata(counts), memory_mode, layer='counts')
    query_counts = make_counts(seed=1)

    assert np.array_equal(
        from_layer.get_latent_representation(make_layer_adata(query_counts, seed=1)),
        from_x.get_latent_representation(make_x_adata(query_counts, seed=1)),
    )
    assert np.array_equal(
        from_layer.get_counterfactuals(make_layer_adata(query_counts, seed=1)),
        from_x.get_counterfactuals(make_x_adata(query_counts, seed=1)),
    )


def test_query_layer_is_subset_to_the_training_genes():
    # A query with the training genes in another order and an extra gene uses the layer's columns of the training genes
    model = trained_model(make_layer_adata(make_counts()), layer='counts')
    query_counts = make_counts(seed=1)
    query = make_layer_adata(query_counts, seed=1)
    shuffled = make_layer_adata(np.hstack([query_counts[:, ::-1], np.ones((N_CELLS, 1), dtype=np.float32)]), seed=1)
    shuffled.var_names = [f'gene_{i}' for i in reversed(range(N_GENES))] + ['extra']

    with pytest.warns(UserWarning):
        # The extra gene is left out with a warning, which is not under test here
        latent = model.get_latent_representation(shuffled)
    assert np.array_equal(latent, model.get_latent_representation(query))


# ---------------------------------------------------------------------------
# A missing layer raises: at creation for training data, at the call for a query
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('missing_index', [0, 1])
def test_missing_training_layer_raises_at_creation(missing_index):
    adatas = [make_layer_adata(make_counts(seed)) for seed in range(2)]
    del adatas[missing_index].layers['counts']
    adatas[missing_index].layers['raw'] = adatas[missing_index].X.copy()

    message = (rf"adata {missing_index} has no layer 'counts' \(its layers: \['raw'\]\): give the layer that holds "
               r"the raw counts, or layer=None to use X")
    with pytest.raises(ValueError, match=message):
        make_model(adatas, layer='counts')


@pytest.mark.parametrize('method', ['get_latent_representation', 'get_counterfactuals'])
def test_missing_query_layer_raises_at_the_call(method):
    model = trained_model(make_layer_adata(make_counts()), layer='counts')

    with pytest.raises(ValueError, match=r"adata query has no layer 'counts' \(its layers: \[\]\)"):
        getattr(model, method)(make_x_adata(make_counts(seed=1)))


# ---------------------------------------------------------------------------
# The count checks read the layer, not X
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('invalid_value, counted', [(np.nan, '1 NaN, 0 infinite and 0 negative'),
                                                    (-1.0, '0 NaN, 0 infinite and 1 negative')])
def test_invalid_layer_counts_raise_naming_the_layer(invalid_value, counted):
    counts = make_counts()
    counts[0, 0] = invalid_value

    with pytest.raises(ValueError, match=rf"adata 0\.layers\['counts'\] has {counted} values.*check that "
                                         r"adata\.layers\['counts'\] holds raw counts"):
        make_model(make_layer_adata(counts, x_values=np.ones_like(counts)), layer='counts')


def test_invalid_query_layer_counts_raise_naming_the_layer():
    model = trained_model(make_layer_adata(make_counts()), layer='counts')
    query_counts = make_counts(seed=1)
    query_counts[0, 0] = -1.0

    message = r"adata query\.layers\['counts'\] has 0 NaN, 0 infinite and 1 negative values"
    with pytest.raises(ValueError, match=message):
        model.get_latent_representation(make_layer_adata(query_counts, seed=1, x_values=np.ones_like(query_counts)))


def test_invalid_x_with_valid_layer_trains_and_queries():
    # X is not counts here (e.g. scaled data), so it is not checked
    counts = make_counts()
    x_values = np.full_like(counts, -1.0)
    x_values[0, :2] = np.nan, np.inf
    model = trained_model(make_layer_adata(counts, x_values=x_values), layer='counts')

    assert model.get_latent_representation(make_layer_adata(counts, x_values=x_values)).shape == (N_CELLS, N_LATENT)


# ---------------------------------------------------------------------------
# Backed mode reads counts from X on disk, so a layer raises
# ---------------------------------------------------------------------------
def test_backed_mode_with_layer_raises_at_creation(tmp_path):
    backed = write_backed(make_layer_adata(make_counts()), tmp_path / 'adata.h5ad')

    with pytest.raises(ValueError, match=BACKED_LAYER_MESSAGE):
        make_model(backed, memory_mode='backed', layer='counts')


def test_backed_mode_with_layer_raises_before_the_data_checks():
    # An in-memory AnnData in backed mode would otherwise raise that it is in memory: the layer error comes first
    with pytest.raises(ValueError, match=BACKED_LAYER_MESSAGE):
        make_model(make_layer_adata(make_counts()), memory_mode='backed', layer='counts')


@pytest.mark.parametrize('backed_query', [True, False], ids=['backed_query', 'in_memory_query'])
@pytest.mark.parametrize('method', ['get_latent_representation', 'get_counterfactuals'])
def test_backed_query_on_layer_model_raises_at_the_call(method, backed_query, tmp_path):
    model = trained_model(make_layer_adata(make_counts()), layer='counts')
    query = make_layer_adata(make_counts(seed=1), seed=1)
    if backed_query:
        query = write_backed(query, tmp_path / 'query.h5ad')

    with pytest.raises(ValueError, match=BACKED_LAYER_MESSAGE):
        getattr(model, method)(query, memory_mode='backed')
