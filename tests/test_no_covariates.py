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

import piano.model

N_CELLS = 200
N_GENES = 50
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


# ---------------------------------------------------------------------------
# Helpers: small count matrix whose obs has no columns, so there are no covariates to encode; a small PIANO model on it
# trained for one epoch
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)
    adata = ad.AnnData(X=X, obs=pd.DataFrame(index=[str(i) for i in range(N_CELLS)]))
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def trained_model(memory_mode):
    model = piano.model.PIANO(make_adata(), memory_mode=memory_mode, compile_model=False, adversarial=False,
                              n_hidden=16, n_layers=1, n_latent=4)
    accelerator = 'gpu' if memory_mode in ('GPU', 'SparseGPU') else 'cpu'
    model.train(max_epochs=1, batch_size=64, accelerator=accelerator)
    return model


@pytest.mark.parametrize('memory_mode', [
    'CPU',
    'SparseCPU',
    pytest.param('GPU', marks=needs_cuda),
    pytest.param('SparseGPU', marks=needs_cuda),
])
def test_training_without_covariates(memory_mode):
    # Sparse modes used to fail at dataset creation with "RuntimeError: hstack expects a non-empty TensorList"
    model = trained_model(memory_mode)

    # Inference works end to end
    assert model.get_latent_representation().shape == (N_CELLS, 4)
    assert model.get_counterfactuals().shape == (N_CELLS, N_GENES)


def test_counterfactual_with_an_empty_covariates_dict():
    # Used to fail with numpy's "need at least one array to concatenate". Without covariates there is nothing
    # to replace, so {} gives the reconstruction, as None and 'marginal' do (posterior means, so all three are exact)
    model = trained_model('CPU')

    counts = model.get_counterfactuals(covariates={})
    assert counts.shape == (N_CELLS, N_GENES)
    np.testing.assert_array_equal(counts, model.get_counterfactuals(covariates=None))
    np.testing.assert_array_equal(counts, model.get_counterfactuals(covariates='marginal'))
