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
import torch
from scipy.sparse import csr_matrix

import piano.model
from test_trainer import call_at_each_epoch_end

N_CELLS = 400
N_GENES = 60


# ---------------------------------------------------------------------------
# Helper: negative binomial counts with batch and donor covariates
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'donor': pd.Categorical(rng.choice(['d1', 'd2'], N_CELLS)),
    }, index=[f'cell_{i}' for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.negative_binomial(2, 0.3, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def test_model_after_training_is_the_saved_best_model(tmp_path, monkeypatch):
    # Make every epoch after the first look worse in the loss that picks the best epoch (the default monitor,
    # unweighted_loss_train: the plan's 'ref'), so the best epoch is the first, not the last; training itself follows
    # the 'total' loss and is unchanged. Epochs are counted where training ends each one, so this does not depend on
    # the number of cells or the batch size
    finished_epochs = 0

    def count_finished_epochs(epoch_losses):
        nonlocal finished_epochs
        finished_epochs += 1

    call_at_each_epoch_end(monkeypatch, 'PianoTrainingPlan', count_finished_epochs)
    model = piano.model.PIANO(make_adata(), categorical_covariate_keys=['batch', 'donor'], memory_mode='CPU',
                              compile_model=False, n_hidden=16, n_layers=1, n_latent=4)
    training_step = model.module.training_step

    def training_step_with_later_epochs_worse(batch, kld_weight, adv_weight):
        losses = training_step(batch, kld_weight, adv_weight)
        if finished_epochs > 0:
            losses['ref'] = losses['ref'] + 1e6
        return losses

    model.module.training_step = training_step_with_later_epochs_worse

    model.train(max_epochs=4, batch_size=64, accelerator='cpu', checkpoint_dir=str(tmp_path))

    # The epoch counter saw every epoch (no early stopping), so later epochs were made worse
    assert finished_epochs == 4
    assert model.best_epoch == 1
    saved = torch.load(f'{tmp_path}/model_checkpoint.pt', weights_only=True)
    # The model keeps the best epoch's weights, which the checkpoint holds, not the last epoch's
    for name, weights in model.module.state_dict().items():
        assert torch.equal(weights.cpu(), saved[name].cpu()), name
