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

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.utils.composer
from piano import Composer

N_CELLS = 200
N_GENES = 50

# Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and 'SparseCPU' with a warning, so every in-memory memory
# mode runs on any node
IN_MEMORY_MODES = ['GPU', 'SparseGPU', 'CPU', 'SparseCPU']
IGNORE_FALLBACK = pytest.mark.filterwarnings('ignore:memory_mode=.*needs a CUDA GPU')

BACKED_LAYER_MESSAGE = (
    r"layer='counts' cannot be used with memory_mode='backed': backed mode reads counts from X on disk: write the "
    r"counts layer to X, or use an in-memory memory mode"
)


# ---------------------------------------------------------------------------
# Helpers: small count matrix with a batch covariate, either in X or in the layer 'counts' (with X holding other values,
# so a Composer that read X would give other results), and a Composer trained on it for one epoch
# ---------------------------------------------------------------------------
def make_counts(seed=0):
    rng = np.random.default_rng(seed)
    return rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)


def make_x_adata(counts, seed=0):
    """An AnnData with counts in X."""
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], len(counts)))}, index=[str(i) for i in range(len(counts))])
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


def make_composer(adata, outdir, memory_mode='CPU', **kwargs):
    return Composer(
        adata, memory_mode=memory_mode, compile_model=False, categorical_covariate_keys=['batch'],
        max_epochs=1, batch_size=64, early_stopping=False, deterministic=False, random_seed=0, outdir=str(outdir), **kwargs,
    )


def train_composer(adata, outdir, memory_mode='CPU', **kwargs):
    pianist = make_composer(adata, outdir, memory_mode, **kwargs)
    pianist.run_pipeline()
    return pianist


def model_weights(pianist):
    return [weight.detach().cpu().clone() for weight in pianist.model.state_dict().values()]


def write_backed(adata, path):
    """Write adata to path and read it back backed, as backed mode takes it."""
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


# ---------------------------------------------------------------------------
# Training on a layer gives the same model and latents as training on the same counts in X
# ---------------------------------------------------------------------------
@IGNORE_FALLBACK
@pytest.mark.parametrize('memory_mode', IN_MEMORY_MODES)
def test_layer_trains_like_counts_in_x(memory_mode, tmp_path):
    counts = make_counts()
    from_x = train_composer(make_x_adata(counts), tmp_path / 'x', memory_mode)
    from_layer = train_composer(make_layer_adata(counts), tmp_path / 'layer', memory_mode, layer='counts')

    assert from_layer.layer == 'counts'
    assert all(torch.equal(a, b) for a, b in zip(model_weights(from_x), model_weights(from_layer)))
    assert np.array_equal(from_layer.get_latent_representation(), from_x.get_latent_representation())


def test_layer_training_data_in_another_memory_mode_matches_x(tmp_path):
    # adata=None in another memory mode rebuilds the training dataset from the Composer's own AnnData copy
    counts = make_counts()
    from_x = train_composer(make_x_adata(counts), tmp_path / 'x')
    from_layer = train_composer(make_layer_adata(counts), tmp_path / 'layer', layer='counts')

    assert np.array_equal(
        from_layer.get_latent_representation(memory_mode='SparseCPU'), from_x.get_latent_representation(memory_mode='SparseCPU'),
    )


def test_layer_composer_initializes_features_twice(tmp_path):
    # run_pipeline calls initialize_features again, which rebuilds from the Composer's own AnnDatas (counts in X)
    counts = make_counts()
    from_x = train_composer(make_x_adata(counts), tmp_path / 'x')
    from_layer = make_composer(make_layer_adata(counts), tmp_path / 'layer', layer='counts')
    from_layer.initialize_features()
    from_layer.run_pipeline()

    assert np.array_equal(from_layer.get_latent_representation(), from_x.get_latent_representation())


def test_layer_composer_retries_initialize_features_after_a_failure(tmp_path, monkeypatch):
    # A first initialize_features that fails after replacing the training AnnDatas by the Composer's own (here in the
    # covariate encoding) used to make the retry read the layer from them and fail with a bare KeyError
    counts = make_counts()
    from_x = train_composer(make_x_adata(counts), tmp_path / 'x')
    from_layer = make_composer(make_layer_adata(counts), tmp_path / 'layer', layer='counts')
    encode = piano.utils.composer.encode_categorical_covariates
    with monkeypatch.context() as patch:
        patch.setattr(piano.utils.composer, 'encode_categorical_covariates', lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            from_layer.initialize_features()
    assert piano.utils.composer.encode_categorical_covariates is encode
    from_layer.run_pipeline()

    assert np.array_equal(from_layer.get_latent_representation(), from_x.get_latent_representation())


@pytest.mark.parametrize('layer', [1, ['counts'], True])
def test_layer_that_is_not_a_name_raises_at_creation(layer, tmp_path):
    with pytest.raises(ValueError, match=r"layer must be the name of the layer that holds the raw counts \(a str\), or None to use X"):
        make_composer(make_layer_adata(make_counts()), tmp_path, layer=layer)


@pytest.mark.parametrize('copy_adata', [False, True])
def test_composer_shares_the_layer_unless_copy_adata(copy_adata, tmp_path):
    # The Composer's own AnnData takes the layer as X: shared as adata.X would be, or copied with copy_adata=True
    adata = make_layer_adata(make_counts())
    pianist = make_composer(adata, tmp_path, layer='counts', copy_adata=copy_adata)
    pianist.initialize_features()

    own_counts = pianist.adata[0].X
    assert np.array_equal(own_counts.toarray(), adata.layers['counts'].toarray())
    assert (own_counts is adata.layers['counts']) is not copy_adata


def own_counts_share_memory(own_counts, layer_counts):
    """True if the Composer's counts and the layer's counts use the same buffer (the nonzero values for CSR)."""
    if isinstance(layer_counts, csr_matrix):
        return np.shares_memory(own_counts.data, layer_counts.data)
    return np.shares_memory(own_counts, layer_counts)


# Coverage of the memory cost of a layer: the buffers themselves are shared or copied, for dense and CSR layers
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
@pytest.mark.parametrize('layer_format', ['dense', 'csr'])
@pytest.mark.parametrize('copy_adata', [False, True])
def test_layer_counts_use_no_extra_memory_unless_copy_adata(copy_adata, layer_format, memory_mode, tmp_path):
    # By default the Composer's own AnnData holds the layer's buffer, so a layer costs no more memory than counts in X;
    # copy_adata=True gives the Composer its own copy
    counts = make_counts()
    adata = make_layer_adata(counts)
    if layer_format == 'dense':
        adata.layers['counts'] = counts.copy()
    pianist = make_composer(adata, tmp_path, memory_mode, layer='counts', copy_adata=copy_adata)
    pianist.initialize_features()

    assert own_counts_share_memory(pianist.adata[0].X, adata.layers['counts']) is not copy_adata


def test_layer_of_a_view_is_copied(tmp_path):
    # A view re-reads its parent, so its layer is copied, as its X would be
    counts = make_counts()
    parent = make_layer_adata(counts)
    parent.layers['counts'] = counts.copy()
    view = parent[: N_CELLS // 2]
    # A row slice of a dense layer is a numpy view of the parent's buffer, so a shared layer would show up below
    assert np.shares_memory(view.layers['counts'], parent.layers['counts'])
    pianist = make_composer(view, tmp_path, layer='counts')
    pianist.initialize_features()

    own_counts = pianist.adata[0].X
    assert np.array_equal(own_counts, counts[: N_CELLS // 2])
    assert not np.shares_memory(own_counts, parent.layers['counts'])


# ---------------------------------------------------------------------------
# Queries read the same layer
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
def test_query_layer_gives_the_latents_and_counterfactuals_of_counts_in_x(memory_mode, tmp_path):
    counts = make_counts()
    from_x = train_composer(make_x_adata(counts), tmp_path / 'x', memory_mode)
    from_layer = train_composer(make_layer_adata(counts), tmp_path / 'layer', memory_mode, layer='counts')
    query_counts = make_counts(seed=1)

    assert np.array_equal(
        from_layer.get_latent_representation(make_layer_adata(query_counts, seed=1)),
        from_x.get_latent_representation(make_x_adata(query_counts, seed=1)),
    )
    assert np.array_equal(
        from_layer.get_counterfactual(make_layer_adata(query_counts, seed=1)),
        from_x.get_counterfactual(make_x_adata(query_counts, seed=1)),
    )


def test_query_layer_is_subset_to_the_training_genes(tmp_path):
    # A query with the training genes in another order and an extra gene uses the layer's columns of the training genes
    counts = make_counts()
    pianist = train_composer(make_layer_adata(counts), tmp_path, layer='counts')
    query_counts = make_counts(seed=1)
    query = make_layer_adata(query_counts, seed=1)
    shuffled = make_layer_adata(np.hstack([query_counts[:, ::-1], np.ones((N_CELLS, 1), dtype=np.float32)]), seed=1)
    shuffled.var_names = [f'gene_{i}' for i in reversed(range(N_GENES))] + ['extra']

    assert np.array_equal(pianist.get_latent_representation(shuffled), pianist.get_latent_representation(query))


# ---------------------------------------------------------------------------
# A missing layer raises: at creation for training data, at the call for a query
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('missing_index', [0, 1])
def test_missing_training_layer_raises_at_creation(missing_index, tmp_path):
    adatas = [make_layer_adata(make_counts(seed)) for seed in range(2)]
    del adatas[missing_index].layers['counts']
    adatas[missing_index].layers['raw'] = adatas[missing_index].X.copy()

    with pytest.raises(ValueError, match=rf"adata {missing_index} has no layer 'counts' \(its layers: \['raw'\]\): give the layer that holds the raw counts, or layer=None to use X"):
        make_composer(adatas, tmp_path, layer='counts')


@pytest.mark.parametrize('method', ['get_latent_representation', 'get_counterfactual'])
def test_missing_query_layer_raises_at_the_call(method, tmp_path):
    pianist = train_composer(make_layer_adata(make_counts()), tmp_path, layer='counts')

    with pytest.raises(ValueError, match=r"adata query has no layer 'counts' \(its layers: \[\]\)"):
        getattr(pianist, method)(make_x_adata(make_counts(seed=1)))


# ---------------------------------------------------------------------------
# The count checks read the layer, not X
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('invalid_value, counted', [(np.nan, '1 NaN, 0 infinite and 0 negative'), (-1.0, '0 NaN, 0 infinite and 1 negative')])
def test_invalid_layer_counts_raise_naming_the_layer(invalid_value, counted, tmp_path):
    counts = make_counts()
    counts[0, 0] = invalid_value

    with pytest.raises(ValueError, match=rf"adata 0\.layers\['counts'\] has {counted} values.*check that adata\.layers\['counts'\] holds raw counts"):
        make_composer(make_layer_adata(counts, x_values=np.ones_like(counts)), tmp_path, layer='counts')


def test_invalid_query_layer_counts_raise_naming_the_layer(tmp_path):
    pianist = train_composer(make_layer_adata(make_counts()), tmp_path, layer='counts')
    query_counts = make_counts(seed=1)
    query_counts[0, 0] = -1.0

    with pytest.raises(ValueError, match=r"adata query\.layers\['counts'\] has 0 NaN, 0 infinite and 1 negative values"):
        pianist.get_latent_representation(make_layer_adata(query_counts, seed=1, x_values=np.ones_like(query_counts)))


def test_invalid_x_with_valid_layer_trains_and_queries(tmp_path):
    # X is not counts here (e.g. scaled data), so it is not checked
    counts = make_counts()
    x_values = np.full_like(counts, -1.0)
    x_values[0, :2] = np.nan, np.inf
    pianist = train_composer(make_layer_adata(counts, x_values=x_values), tmp_path, layer='counts')

    assert pianist.get_latent_representation(make_layer_adata(counts, x_values=x_values)).shape == (N_CELLS, pianist.model.latent_size)


# ---------------------------------------------------------------------------
# Backed mode reads counts from X on disk, so a layer raises
# ---------------------------------------------------------------------------
def test_backed_mode_with_layer_raises_at_creation(tmp_path):
    backed = write_backed(make_layer_adata(make_counts()), tmp_path / 'adata.h5ad')

    with pytest.raises(ValueError, match=BACKED_LAYER_MESSAGE):
        make_composer(backed, tmp_path, memory_mode='backed', layer='counts')


def test_backed_mode_with_layer_raises_before_the_data_checks(tmp_path):
    # An in-memory AnnData in backed mode would otherwise raise that it is in memory: the layer error comes first
    with pytest.raises(ValueError, match=BACKED_LAYER_MESSAGE):
        make_composer(make_layer_adata(make_counts()), tmp_path, memory_mode='backed', layer='counts')


@pytest.mark.parametrize('backed_query', [True, False], ids=['backed_query', 'in_memory_query'])
@pytest.mark.parametrize('method', ['get_latent_representation', 'get_counterfactual'])
def test_backed_query_on_layer_composer_raises_at_the_call(method, backed_query, tmp_path):
    pianist = train_composer(make_layer_adata(make_counts()), tmp_path, layer='counts')
    query = make_layer_adata(make_counts(seed=1), seed=1)
    if backed_query:
        query = write_backed(query, tmp_path / 'query.h5ad')

    with pytest.raises(ValueError, match=BACKED_LAYER_MESSAGE):
        getattr(pianist, method)(query, memory_mode='backed')


# Coverage of unchanged behaviour: a Composer without a layer still takes backed AnnDatas and backed queries (on the parent
# it fails only at reading the new layer attribute)
def test_backed_mode_without_layer_still_trains(tmp_path):
    counts = make_counts()
    backed = write_backed(make_x_adata(counts), tmp_path / 'adata.h5ad')
    pianist = train_composer(backed, tmp_path, memory_mode='backed')

    assert pianist.layer is None
    assert pianist.get_latent_representation(backed).shape == (N_CELLS, pianist.model.latent_size)


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def test_layer_composer_saves_and_loads(tmp_path):
    counts = make_counts()
    pianist = train_composer(make_layer_adata(counts), tmp_path, layer='counts')
    query = make_layer_adata(make_counts(seed=1), seed=1)
    pianist.save(tmp_path / 'pianist.pkl')

    loaded = Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=f'{pianist.checkpoint_path}/model_checkpoint.pt')

    assert loaded.layer == 'counts'
    assert np.allclose(loaded.get_latent_representation(query), pianist.get_latent_representation(query), atol=1e-5)


def test_composer_pickled_without_layer_loads_with_counts_from_x(tmp_path):
    # A Composer pickled by an older version of piano has no layer attribute, and may hold attributes a current Composer
    # no longer has: Composer.load (through its allowlisted unpickler) fills in layer=None, keeps the others, and queries
    # read X
    counts = make_counts()
    pianist = train_composer(make_x_adata(counts), tmp_path)
    del pianist.layer
    del pianist._holds_own_training_adatas
    pianist.retired_setting = 4096
    pianist.save(tmp_path / 'pianist.pkl')

    loaded = Composer.load(tmp_path / 'pianist.pkl')

    assert 'layer' in loaded.__dict__ and loaded.layer is None
    assert loaded._holds_own_training_adatas is False
    assert loaded.retired_setting == 4096
    query = make_x_adata(make_counts(seed=1), seed=1)
    assert loaded.get_latent_representation(query).shape == (N_CELLS, loaded.model.latent_size)
