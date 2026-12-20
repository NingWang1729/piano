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
from scipy.sparse import csr_matrix

from piano.model import PIANO

N_CELLS = 64
N_GENES = 12
BATCH_SIZE = 16

class IndexedCounts:
    def __init__(self, counts):
        self._counts = counts
        self.shape = counts.shape
        self.dtype = counts.dtype
        self.reads = 0

    def read(self, cells, genes):
        rows = self._counts[cells]
        assert rows.shape[0] <= BATCH_SIZE, 'Read more than a minibatch'
        self.reads += 1
        return rows[:, genes] if genes is not None else rows

class IndexedSource:
    isbacked = True

    def __init__(self, adata):
        self.obs, self.var = adata.obs.copy(), adata.var.copy()
        self.obs_names, self.var_names = self.obs.index, self.var.index
        self.shape = adata.shape
        self.n_obs, self.n_vars = self.shape
        self.X = IndexedCounts(adata.X)

@pytest.fixture
def adata():
    rng = np.random.default_rng(3)
    counts = csr_matrix(rng.poisson(2, size=(N_CELLS, N_GENES)).astype(np.uint16))
    obs = pd.DataFrame({'batch': rng.choice(['a', 'b'], N_CELLS), 'dose': rng.random(N_CELLS)},
                       index=[f'cell_{i}' for i in rng.permutation(N_CELLS)])
    return ad.AnnData(counts, obs=obs)

@pytest.mark.parametrize('memory_mode', [None, 'backed'])
def test_train_reload_with_supplied_source(adata, memory_mode, tmp_path):
    source = IndexedSource(adata)
    model = PIANO(source, batch_key='batch', continuous_covariate_keys=['dose'], memory_mode=memory_mode,
                  num_workers=0, n_hidden=8, n_layers=1, n_latent=4, compile_model=False, random_seed=0)
    model.train(max_epochs=1, batch_size=BATCH_SIZE, accelerator='cpu')
    assert source.X.reads > 0
    expected = model.get_latent_representation(batch_size=BATCH_SIZE)
    path = tmp_path / 'model'
    model.save(path, save_anndata=False)
    supplied = IndexedSource(adata)
    loaded = PIANO.load(path, adata=supplied, accelerator='cpu')
    np.testing.assert_allclose(loaded.get_latent_representation(batch_size=BATCH_SIZE), expected, rtol=1e-6)
    assert supplied.X.reads > 0

def test_query_preserves_cell_order_and_aligns_genes(adata):
    model = PIANO(adata, batch_key='batch', continuous_covariate_keys=['dose'], memory_mode="CPU", num_workers=0, compile_model=False, random_seed=0)
    order = np.random.default_rng(4).permutation(N_CELLS)
    source = IndexedSource(adata[order].copy()[:, ::-1].copy())
    rows = [23, 1, 23, 0]
    expected = model.get_latent_representation(adata, indices=order[rows], batch_size=BATCH_SIZE)
    actual = model.get_latent_representation(source, indices=rows, batch_size=BATCH_SIZE, memory_mode='backed')
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    # Reconstruction uses each cell's own batch and dose, unlike marginal predictions.
    expected = model.get_counterfactuals(adata, covariates=None, batch_size=BATCH_SIZE)
    actual = model.get_counterfactuals(source, covariates=None, batch_size=BATCH_SIZE, memory_mode='backed')
    np.testing.assert_allclose(actual, expected[order], rtol=1e-5, atol=1e-6)

@pytest.mark.parametrize('axis', ['obs', 'var'])
def test_reject_inconsistent_metadata_before_reading_counts(adata, axis):
    source = IndexedSource(adata)
    setattr(source, axis, getattr(source, axis).iloc[:-1])
    with pytest.raises(ValueError, match=axis):
        PIANO(source, memory_mode="backed", compile_model=False)
    assert source.X.reads == 0

def test_copy_adata_warns_for_shared_indexed_counts(adata):
    with pytest.warns(UserWarning, match='copy_adata=True.*indexed.*shared'):
        PIANO([adata, IndexedSource(adata)], batch_key='batch', copy_adata=True, memory_mode='CPU',
              compile_model=False)
