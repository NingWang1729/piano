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

import piano.model

N_CELLS = 200
N_GENES = 50


# ---------------------------------------------------------------------------
# Helper: a PIANO model trained for one epoch on a small count matrix with a batch covariate. Latents from the posterior
# mean or its draws, and their mc_samples checks, are tested in test_model_class_latent_samples.py
# ---------------------------------------------------------------------------
def train_model(parameterization='ksi-psi'):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    model = piano.model.PIANO(adata, memory_mode='CPU', compile_model=False, categorical_covariate_keys=['batch'],
                              parameterization=parameterization, n_hidden=16, n_layers=1, n_latent=4)
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')
    return model


@pytest.fixture(scope='module', params=['ksi-psi', 'mu-theta'])
def model_by_parameterization(request):
    # EtudeKsiPsi and EtudeMuTheta each decode counterfactuals
    return train_model(parameterization=request.param)


def test_counterfactuals_decode_the_posterior_mean_by_default(model_by_parameterization):
    # Previously counterfactuals were decoded from one random posterior draw, so two calls differed
    first, second = model_by_parameterization.get_counterfactuals(), model_by_parameterization.get_counterfactuals()
    assert np.array_equal(first, second)


def test_counterfactuals_from_posterior_draws_on_request(model_by_parameterization):
    # mc_samples=1 decodes one draw (reproducible with the same seed); many draws average towards the posterior mean's decoding
    mean = model_by_parameterization.get_counterfactuals()
    torch.manual_seed(0)
    one_draw = model_by_parameterization.get_counterfactuals(mc_samples=1)
    torch.manual_seed(0)
    assert np.array_equal(one_draw, model_by_parameterization.get_counterfactuals(mc_samples=1))
    assert not np.allclose(one_draw, mean)
    assert np.isfinite(model_by_parameterization.get_counterfactuals(mc_samples=20)).all()

@pytest.mark.parametrize('operation', ['training_step', 'get_batch_counterfactuals'])
def test_piano_uses_overridden_posterior(operation):
    class CustomEtude(piano.nn.EtudeKsiPsi):
        def posterior(self, x):
            raise ValueError("custom posterior rejected the counts")

    module = CustomEtude(input_size=3, n_hidden=4, n_layers=1, latent_size=2, adversarial=False)
    counts = torch.ones(4, 3)
    with pytest.raises(ValueError, match="custom posterior rejected the counts"):
        if operation == 'training_step':
            module.training_step(counts, kld_weight=1.0, adv_weight=0.0)
        else:
            with torch.no_grad():
                module.get_batch_counterfactuals(counts)
