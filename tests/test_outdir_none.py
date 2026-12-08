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
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.core.training_output as training_output
from piano import Composer

N_CELLS = 200
N_GENES = 30
# Small explicit settings, so the tests do not depend on the default network
SMALL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 4, 'batch_size': 64, 'max_epochs': 2}
# Each mode with its batch column
MODES = {
    'piano': {'mode': 'piano', 'categorical_covariate_keys': ['batch']},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch'},
}


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, and a small Composer on them
# ---------------------------------------------------------------------------
def make_adata():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(mode='piano', **kwargs):
    return Composer(make_adata(), memory_mode='CPU', compile_model=False, deterministic=False, **MODES[mode],
                    **{**SMALL, **kwargs})


def list_files(path):
    return sorted(str(file.relative_to(path)) for file in path.rglob('*'))


@pytest.mark.parametrize('mode', MODES)
def test_outdir_none_writes_no_files(tmp_path, monkeypatch, capsys, mode):
    # Run in tmp_path, so a file written relative to the working directory (e.g. 'None/checkpoints') shows up there
    monkeypatch.chdir(tmp_path)
    pianist = make_composer(mode, outdir=None)
    pianist.initialize_features()
    pianist.prepare_data()
    pianist.prepare_model()
    initial_weights = copy.deepcopy(pianist.model.state_dict())
    pianist.train()
    latents = pianist.get_latent_representation()

    assert list_files(tmp_path) == []
    # Trained all the same: the weights moved, and the latent representation covers every cell
    assert any(not torch.equal(initial_weights[name], weights) for name, weights in pianist.model.state_dict().items())
    assert latents.shape == (N_CELLS, SMALL['latent_size'])
    assert pianist.trained_model
    assert list(pianist.var_names) == [f'gene_{i}' for i in range(N_GENES)]
    # No message names a checkpoint path, which would be a None path
    assert 'None/' not in capsys.readouterr().out


def test_outdir_none_loads_the_best_weights(tmp_path, monkeypatch):
    # PIANO mode's final model is the best epoch, also without files: with every later epoch made worse in the loss that
    # picks it ('ref'), the model holds the first epoch's weights, not the last
    monkeypatch.chdir(tmp_path)
    pianist = make_composer(outdir=None, max_epochs=3)
    pianist.initialize_features()
    pianist.prepare_data()
    pianist.prepare_model()
    first_epoch_weights = {}
    format_piano_losses = training_output.format_piano_losses
    # Records the first epoch's weights when that epoch ends (training formats the epoch's losses once, at its end)
    def keep_first_epoch_weights(*args, **kwargs):
        if not first_epoch_weights:
            first_epoch_weights.update(copy.deepcopy(pianist.model.state_dict()))
        return format_piano_losses(*args, **kwargs)
    monkeypatch.setattr(training_output, 'format_piano_losses', keep_first_epoch_weights)
    training_step = pianist.model.training_step
    # Adds 1e6 to the 'ref' loss in every epoch after the first
    def training_step_with_later_epochs_worse(batch, kld_weight, adv_weight):
        losses = training_step(batch, kld_weight, adv_weight)
        if first_epoch_weights:
            losses['ref'] = losses['ref'] + 1e6
        return losses
    pianist.model.training_step = training_step_with_later_epochs_worse

    pianist.train()
    assert pianist.best_epoch == 1
    for name, weights in pianist.model.state_dict().items():
        assert torch.equal(weights, first_epoch_weights[name]), name
    assert list_files(tmp_path) == []


@pytest.mark.parametrize('kwargs, option', [
    ({'save_initial_weights': True}, 'save_initial_weights'),
    ({'checkpoint_every_n_epochs': 1}, 'checkpoint_every_n_epochs'),
    ({'checkpoint_epochs': [1]}, 'checkpoint_epochs'),
])
def test_outdir_none_refuses_checkpoint_options(tmp_path, monkeypatch, kwargs, option):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=rf"{option} saves weights to files, but outdir=None writes none: give an outdir"):
        make_composer(outdir=None, **kwargs)
    assert list_files(tmp_path) == []


def test_default_outdir_still_writes_its_files(tmp_path, monkeypatch):
    # Coverage only (passes before outdir=None existed): the default outdir, ./results/, still gets the usual files
    monkeypatch.chdir(tmp_path)
    pianist = make_composer()
    pianist.run_pipeline()
    checkpoints = tmp_path / 'results' / 'checkpoints'
    assert sorted(file.name for file in checkpoints.iterdir()) == ['model_checkpoint.pt', 'model_last.pt', 'var_names.csv']
