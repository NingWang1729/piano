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


import dataclasses
import math

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano.model
from piano.core.config import LOSS_KEYS
from test_trainer import call_at_each_epoch_end, training_run

N_CELLS = 200
N_GENES = 50
BATCH_SIZE = 64
MAX_EPOCHS = 2


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch covariate, and a training step that leaves a loss out of each epoch's last batch
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(memory_mode):
    return piano.model.PIANO(make_adata(), memory_mode=memory_mode, compile_model=False,
                              categorical_covariate_keys=['batch'], n_hidden=16, n_layers=1, n_latent=4)


def record_losses_without_kld_on_last_batch(network, n_batches):
    """
    Make network's training steps leave 'kld' (non-zero, unlike 'adv' without an adversary) out of the last of every
    n_batches batches, as a training step that returns fewer keys would; return the list of each epoch's recorded batch
    losses, filled as training runs. No current model leaves a key out, so the training step is patched to do it.
    """
    recorded = [[] for _ in range(MAX_EPOCHS)]
    n_calls = [0]
    training_step = network.training_step

    def training_step_without_kld_on_last_batch(batch, kld_weight, adv_weight):
        losses = training_step(batch, kld_weight, adv_weight)
        epoch_idx, batch_idx = divmod(n_calls[0], n_batches)
        n_calls[0] += 1
        if batch_idx == n_batches - 1:
            del losses['kld']
        recorded[epoch_idx].append({k: float(v.detach()) for k, v in losses.items()})
        return losses

    network.training_step = training_step_without_kld_on_last_batch
    return recorded


def check_epoch_losses_are_per_cell(recorded, printed, n_cells_seen):
    """Assert that every epoch loss, 'kld' included, is the sum of its batches' losses divided by the cells seen."""
    assert all('kld' not in recorded[epoch_idx][-1] for epoch_idx in range(MAX_EPOCHS))
    assert len(printed) == MAX_EPOCHS
    for epoch_idx in range(MAX_EPOCHS):
        for k in LOSS_KEYS:
            expected = sum(losses.get(k, 0.0) for losses in recorded[epoch_idx]) / n_cells_seen
            assert printed[epoch_idx][k] == pytest.approx(expected, rel=1e-4, abs=1e-6), k


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
def test_epoch_losses_are_per_cell_when_last_batch_drops_a_key(memory_mode, monkeypatch):
    # PIANO drops each epoch's last incomplete minibatch, so the epoch sees the cells of its full minibatches only
    model = make_model(memory_mode)
    n_batches = N_CELLS // BATCH_SIZE
    recorded = record_losses_without_kld_on_last_batch(model.module, n_batches)
    # Keep a copy of the epoch losses that are printed and used to pick the best epoch, at the end of each epoch
    printed = []
    call_at_each_epoch_end(monkeypatch, 'PianoTrainingPlan',
                           lambda epoch_losses: printed.append({k: float(v) for k, v in epoch_losses.items()}))

    model.train(max_epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, accelerator='cpu')

    assert sum(len(batches) for batches in recorded) == MAX_EPOCHS * n_batches
    check_epoch_losses_are_per_cell(recorded, printed, n_batches * BATCH_SIZE)


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
def test_epoch_losses_are_per_cell_with_the_last_batch_kept(memory_mode, monkeypatch):
    # drop_last=False (PIANO's train() default is True): every cell is seen once per epoch, in a last
    # smaller minibatch too, and the epoch losses are divided by N_CELLS. The Trainer trains the run a model's train()
    # builds, with that setting changed
    from piano.core.trainer import Trainer
    from piano.core.training_plans import PianoTrainingPlan

    model = make_model(memory_mode)
    n_batches = math.ceil(N_CELLS / BATCH_SIZE)
    recorded = record_losses_without_kld_on_last_batch(model.module, n_batches)
    printed = []
    call_at_each_epoch_end(monkeypatch, 'PianoTrainingPlan',
                           lambda epoch_losses: printed.append({k: float(v) for k, v in epoch_losses.items()}))
    run = training_run(model, max_epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, accelerator='cpu')
    run = dataclasses.replace(run, config=run.config.replace(drop_last=False))

    Trainer(run, PianoTrainingPlan, 'ref').fit()

    assert sum(len(batches) for batches in recorded) == MAX_EPOCHS * n_batches
    check_epoch_losses_are_per_cell(recorded, printed, N_CELLS)
