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
# Helper: small count matrix with a batch covariate
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


@pytest.mark.parametrize('parameterization', ['ksi-psi', 'mu-theta'])
def test_training_without_adversarial_loss(parameterization):
    # Without adversarial training the adversarial loss is a zero tensor, so the training step can detach it like the others
    model = piano.model.PIANO(make_adata(), memory_mode='CPU', compile_model=False, categorical_covariate_keys=['batch'],
                              adversarial=False, parameterization=parameterization, n_hidden=16, n_layers=1, n_latent=4)
    adversarial_losses = []
    training_step = model.module.training_step

    def recording_step(batch, kld_weight, adv_weight):
        losses = training_step(batch, kld_weight, adv_weight)
        adversarial_losses.append(losses['adv'])
        return losses

    model.module.training_step = recording_step
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')

    assert adversarial_losses
    assert all(torch.is_tensor(loss) and loss.item() == 0 for loss in adversarial_losses)
    assert np.asarray(model.get_latent_representation()).shape == (N_CELLS, 4)
