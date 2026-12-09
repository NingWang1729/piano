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

import copy

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

import piano.model
from test_trainer import call_at_each_epoch_end

N_CELLS = 200
N_GENES = 30


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column
# ---------------------------------------------------------------------------
def make_adata():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def list_files(path):
    return sorted(str(file.relative_to(path)) for file in path.rglob('*'))


def test_without_checkpoint_dir_the_model_keeps_the_best_weights(tmp_path, monkeypatch):
    # PIANO's final model is the best epoch, also without files: with every later epoch made worse in the loss that picks
    # it (the default monitor, unweighted_loss_train: the plan's 'ref'), the model holds the first epoch's weights, not
    # the last
    monkeypatch.chdir(tmp_path)
    model = piano.model.PIANO(make_adata(), memory_mode='CPU', compile_model=False, categorical_covariate_keys=['batch'],
                              n_hidden=16, n_layers=1, n_latent=4)
    first_epoch_weights = {}

    # Records the first epoch's weights when that epoch ends
    def keep_first_epoch_weights(epoch_losses):
        if not first_epoch_weights:
            first_epoch_weights.update(copy.deepcopy(model.module.state_dict()))

    call_at_each_epoch_end(monkeypatch, 'PianoTrainingPlan', keep_first_epoch_weights)
    training_step = model.module.training_step

    # Adds 1e6 to the 'ref' loss in every epoch after the first
    def training_step_with_later_epochs_worse(batch, kld_weight, adv_weight):
        losses = training_step(batch, kld_weight, adv_weight)
        if first_epoch_weights:
            losses['ref'] = losses['ref'] + 1e6
        return losses

    model.module.training_step = training_step_with_later_epochs_worse

    model.train(max_epochs=3, batch_size=64, accelerator='cpu')
    assert model.best_epoch == 1
    for name, weights in model.module.state_dict().items():
        assert torch.equal(weights, first_epoch_weights[name]), name
    assert list_files(tmp_path) == []
