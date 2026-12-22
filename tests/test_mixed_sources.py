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
from test_cpu_mode_batches import record_training_batches
from test_source_model import BATCH_SIZE, IndexedSource

from piano.model import PIANO
from piano.utils.data import batch_on_device

def make_store(size, seed, categories):
    rng = np.random.default_rng(seed)
    counts = csr_matrix(rng.poisson(2, size=(size, 12)).astype(np.uint16))
    obs = pd.DataFrame({'batch': pd.Categorical(np.resize(categories, size)), 'dose': rng.random(size)},
                       index=[f'{seed}_{i}' for i in range(size)])
    return ad.AnnData(counts, obs=obs)

@pytest.fixture
def stores():
    # The shared batch has different local codes. The second minibatch spans the two stores.
    return [make_store(19, 1, ['a', 'b']), make_store(21, 2, ['b', 'c'])]

def check_batches(batches, reference, sizes):
    rows = [batch_on_device(batch, 'cpu').numpy() for batch in batches]
    assert [len(batch) for batch in rows] == sizes
    codes = pd.Categorical(reference.obs['batch'], categories=['a', 'b', 'c']).codes
    expected = np.column_stack((reference.X.toarray(), np.eye(3)[codes], reference.obs['dose']))
    np.testing.assert_array_equal(np.vstack(rows), expected[:sum(sizes)].astype(np.float32))

def check_training(sources, stores, memory_mode, monkeypatch, use_default=False):
    batches = record_training_batches(monkeypatch)
    model = PIANO(sources, batch_key='batch', continuous_covariate_keys=['dose'], memory_mode=memory_mode,
                  num_workers=0, n_hidden=8, n_layers=1, n_latent=4, compile_model=False, random_seed=0)
    options = {} if use_default else {'drop_last': False}
    model.train(max_epochs=1, batch_size=BATCH_SIZE, accelerator='cpu', shuffle=False, **options)
    reference = ad.concat(stores)
    check_batches(batches, reference, [16, 16] if use_default else [16, 16, 8])
    for source in sources:
        if isinstance(source, IndexedSource):
            assert source.X.reads > 0

    # Use the same weights to encode the original cells with one global batch vocabulary.
    boundary = stores[0].n_obs
    rows = [boundary, 0, boundary - 1, reference.n_obs - 1, boundary]
    expected = model.get_latent_representation(reference, memory_mode='CPU', batch_size=BATCH_SIZE)
    actual = model.get_latent_representation(indices=rows, batch_size=BATCH_SIZE)
    np.testing.assert_allclose(actual, expected[rows], rtol=1e-4, atol=1e-5)
    # Reconstruction uses each cell's own batch and dose.
    expected = model.get_counterfactuals(reference, covariates=None, memory_mode='CPU', batch_size=BATCH_SIZE)
    actual = model.get_counterfactuals(covariates=None, batch_size=BATCH_SIZE)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

@pytest.mark.parametrize('memory_mode', [None, 'CPU'])
@pytest.mark.parametrize('tile_index', [0, 1])
def test_mixed_in_memory(stores, memory_mode, tile_index, monkeypatch):
    sources = stores.copy()
    sources[tile_index] = IndexedSource(stores[tile_index])
    check_training(sources, stores, memory_mode, monkeypatch)

def test_mixed_backed(stores, tmp_path, monkeypatch):
    # Use a temporary h5ad to exercise AnnData's backed CSR reader alongside indexed counts.
    path = tmp_path / 'counts.h5ad'
    stores[0].write_h5ad(path)
    backed = ad.read_h5ad(path, backed='r')
    try:
        check_training([backed, IndexedSource(stores[1])], stores, 'backed', monkeypatch)
    finally:
        backed.file.close()

def test_multiple_indexed_sources(stores, monkeypatch):
    check_training([IndexedSource(store) for store in stores], stores, 'backed', monkeypatch)

def test_default_drops_only_the_final_incomplete_batch(stores, monkeypatch):
    sources = [stores[0], IndexedSource(stores[1])]
    check_training(sources, stores, 'CPU', monkeypatch, use_default=True)

@pytest.mark.parametrize('mode', ['CPU', 'SparseCPU', 'GPU', 'SparseGPU'])
def test_uncached_selection(stores, monkeypatch, mode):
    if 'GPU' in mode and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from piano.core import training_data

    model = PIANO(stores, batch_key='batch', memory_mode=mode, num_workers=0, compile_model=False)
    expected = model.get_latent_representation(ad.concat(stores))
    prepared = []
    build = training_data.make_dataset

    def record(source, *args, **kwargs):
        prepared.append(source.n_obs)
        return build(source, *args, **kwargs)

    monkeypatch.setattr(training_data, 'make_dataset', record)
    assert model.get_latent_representation(indices=[]).shape == expected[:0].shape
    assert not prepared
    rows = [20, 1, 20, 4]
    actual = model.get_latent_representation(indices=rows)
    np.testing.assert_allclose(actual, expected[rows], atol=1e-5)
    assert sum(prepared) <= len(rows)
    prepared.clear()
    model.get_counterfactuals(indices=['2_1'], covariates=None)
    assert prepared == [1]

@pytest.fixture(params=['memory', 'indexed', 'backed'])
def counterfactual_query(stores, tmp_path, request):
    query = stores[0].copy()
    query.obs['batch'] = query.obs.batch.astype(object)
    query.obs.iloc[0, 0] = 'unknown'
    query.obs.iloc[2, 1] = np.nan
    if request.param == 'indexed':
        yield IndexedSource(query), 'CPU'
    elif request.param == 'backed':
        path = tmp_path / 'query.h5ad'
        query.write_h5ad(path)
        backed = ad.read_h5ad(path, backed='r')
        try:
            # The reader uses file metadata. An in-memory edit must neither hide nor introduce an error.
            backed.obs['dose'] = np.nan
            yield backed, 'backed'
        finally:
            backed.file.close()
    else:
        yield query, 'CPU'

def test_selected_counterfactual_values(stores, counterfactual_query):
    model = PIANO(stores, batch_key='batch', continuous_covariate_keys=['dose'], memory_mode='CPU',
                  num_workers=0, compile_model=False)
    query, mode = counterfactual_query
    rows = [4, 1, 4]
    expected = model.get_counterfactuals(stores[0], covariates=None)[rows]
    actual = model.get_counterfactuals(query, indices=rows, covariates=None, memory_mode=mode)
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    for invalid, message in [(0, 'unknown'), (2, 'finite')]:
        with pytest.raises(ValueError, match=message):
            model.get_counterfactuals(query, indices=[invalid], covariates=None, memory_mode=mode)

def test_empty_counterfactual_checks_columns(stores, counterfactual_query):
    for store in stores:
        store.obs['missing'] = 0.0
    model = PIANO(stores, batch_key='batch', continuous_covariate_keys=['missing'],
                  memory_mode='CPU', num_workers=0, compile_model=False)
    query, mode = counterfactual_query
    with pytest.raises(ValueError, match='missing'):
        model.get_counterfactuals(query, indices=[], memory_mode=mode)

@pytest.mark.parametrize('explicit', [True, False])
def test_backed_names_follow_file(stores, tmp_path, explicit):
    path = tmp_path / 'names.h5ad'
    stores[0].write_h5ad(path)
    data = ad.read_h5ad(path, backed='r')
    try:
        model = PIANO(data, batch_key='batch', memory_mode='backed', num_workers=0,
                      compile_model=False, random_seed=1)
        rows = [1, 0, 1]
        names = data.obs_names[rows].tolist()
        expected = model.get_counterfactuals(covariates=None)[rows]
        data.obs_names = data.obs_names[::-1]
        actual = model.get_counterfactuals(data if explicit else None, indices=names, covariates=None)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    finally:
        data.file.close()
