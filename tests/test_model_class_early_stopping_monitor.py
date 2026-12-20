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

# Tests of piano.model.PIANO's early_stopping_monitor: each of five of PIANO's epoch losses can be monitored, the
# monitored loss stops training early and picks the final weights (and model_best.pt), and bad names (the adversary's
# loss included) raise before training.
# PIANO keeps no history, so the epoch losses are read from the epoch lines, which print each loss with 3 decimals.

import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 128
N_GENES = 12
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
TRAINING = {'batch_size': 16, 'accelerator': 'cpu'}
# Each monitor name and its label in the epoch line
LABELS = {
    'train_loss': 'Total', 'reconstruction_loss_train': 'Nll', 'kl_local_train': 'Kld',
    'weighted_elbo_train': 'Elbo', 'unweighted_loss_train': 'Ref',
}
# A KL warm-up to a very large weight, so that the epochs' losses move in different directions: the KL-weighted losses
# rise with the weight while the reconstruction loss falls
FAST_WARMUP = {'n_epochs_kl_warmup': 5, 'max_kl_weight': 1000.0}


def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': np.resize(['a', 'b'], N_CELLS)}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(**kwargs):
    return piano.model.PIANO(make_adata(), batch_key='batch', **{**SMALL, **kwargs})


def epoch_losses(text, label):
    """The printed value of the loss labelled label in each epoch line of text."""
    return [float(value) for value in re.findall(rf'^Epoch \d+/\d+: .*\b{label}: (\S+?),', text, flags=re.MULTILINE)]


def state_dicts_equal(first, second):
    return first.keys() == second.keys() and all(torch.equal(first[key], second[key]) for key in first)


@pytest.mark.parametrize('monitor', list(LABELS))
def test_each_monitor_trains_with_early_stopping(monitor, capsys):
    # An unreachable min_delta: the first epoch improves on infinity, then patience epochs pass without improving
    make_model().train(max_epochs=8, early_stopping=True, early_stopping_monitor=monitor, early_stopping_patience=2,
                       early_stopping_min_delta=1e9, **TRAINING)

    assert len(epoch_losses(capsys.readouterr().out, LABELS[monitor])) == 3


@pytest.mark.parametrize('monitor', list(LABELS))
def test_each_monitor_picks_the_epoch_of_its_lowest_loss(monitor, tmp_path, capsys):
    # model_best.pt is written only with checkpoint_epochs; with every epoch listed, the chosen epoch is the one whose
    # weights model_best.pt and model_checkpoint.pt hold. Rounded values can tie, so the chosen epoch's printed value
    # must equal the lowest printed value
    n_epochs = 5
    make_model().train(max_epochs=n_epochs, early_stopping_monitor=monitor, checkpoint_dir=str(tmp_path),
                       checkpoint_epochs=list(range(1, n_epochs + 1)), plan_kwargs=FAST_WARMUP, **TRAINING)
    losses = epoch_losses(capsys.readouterr().out, LABELS[monitor])

    best = torch.load(tmp_path / 'model_best.pt', weights_only=True)
    chosen = [epoch for epoch in range(1, n_epochs + 1)
              if state_dicts_equal(best, torch.load(tmp_path / f'model_epochs={epoch}.pt', weights_only=True))]
    assert len(chosen) == 1
    assert losses[chosen[0] - 1] == min(losses)
    assert state_dicts_equal(best, torch.load(tmp_path / 'model_checkpoint.pt', weights_only=True))


def test_two_monitors_that_pick_different_epochs_give_different_weights(capsys):
    # The total rises with the fast KL warm-up while the reconstruction loss falls, so they pick different epochs: the
    # name reaches the training loop
    latents = {}
    for monitor in ('train_loss', 'reconstruction_loss_train'):
        model = make_model()
        model.train(max_epochs=5, early_stopping_monitor=monitor, plan_kwargs=FAST_WARMUP, **TRAINING)
        latents[monitor] = model.get_latent_representation()
    text = capsys.readouterr().out
    total, reconstruction = epoch_losses(text, 'Total'), epoch_losses(text, 'Nll')

    assert np.argmin(total[:5]) != np.argmin(reconstruction[5:])
    assert not np.array_equal(latents['train_loss'], latents['reconstruction_loss_train'])


def test_default_monitor_trains_as_the_unweighted_loss(tmp_path, capsys):
    # The default keeps the epoch of the lowest unweighted loss (Ref), and with the fast KL warm-up the total's lowest
    # epoch is another one, so the default is not a monitor that merely happens to pick the same epoch; the explicit
    # name then trains the same model
    n_epochs = 5
    default, explicit = make_model(), make_model()
    default.train(max_epochs=n_epochs, checkpoint_dir=str(tmp_path), checkpoint_epochs=list(range(1, n_epochs + 1)),
                  plan_kwargs=FAST_WARMUP, **TRAINING)
    text = capsys.readouterr().out
    explicit.train(max_epochs=n_epochs, plan_kwargs=FAST_WARMUP, early_stopping_monitor='unweighted_loss_train',
                   **TRAINING)

    best = torch.load(tmp_path / 'model_best.pt', weights_only=True)
    chosen = [epoch for epoch in range(1, n_epochs + 1)
              if state_dicts_equal(best, torch.load(tmp_path / f'model_epochs={epoch}.pt', weights_only=True))]
    unweighted, total = epoch_losses(text, 'Ref'), epoch_losses(text, 'Total')
    assert len(chosen) == 1
    assert unweighted[chosen[0] - 1] == min(unweighted)
    assert total[chosen[0] - 1] > min(total)
    np.testing.assert_array_equal(default.get_latent_representation(), explicit.get_latent_representation())
    assert default.settings['early_stopping_monitor'] == 'unweighted_loss_train'


@pytest.mark.parametrize('monitor', ['ref', 'elbo', 'elbo_train', 'elbo_validation', 'TRAIN_LOSS', 'loss', None, 1,
                                     'adversary_loss_train', 'adv'])
def test_unknown_monitor_raises_before_training(monitor, tmp_path):
    # Exact names only; the plans' short names, scvi-tools' validation metrics, other cases and the adversary's loss
    # (whose lowest epoch is the least integrated) are refused
    model = make_model()
    with pytest.raises(ValueError, match='early_stopping_monitor') as error:
        model.train(max_epochs=2, early_stopping_monitor=monitor, checkpoint_dir=str(tmp_path / 'files'), **TRAINING)

    assert "'unweighted_loss_train'" in str(error.value)
    assert not model.is_trained
    assert not (tmp_path / 'files').exists()


@pytest.mark.parametrize('kwargs', [{}, {'early_stopping_monitor': 'auto'}])
def test_monitor_is_a_per_call_training_setting_kept_by_save(tmp_path, kwargs):
    # Each call starts from the default, as the other training settings; the last call's monitor is saved
    model = make_model()
    model.train(max_epochs=1, early_stopping_monitor='kl_local_train', **TRAINING)
    assert model.settings['early_stopping_monitor'] == 'kl_local_train'
    model.save(tmp_path / 'model')
    loaded = piano.model.PIANO.load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')
    assert loaded.settings['early_stopping_monitor'] == 'kl_local_train'

    loaded.train(max_epochs=1, **TRAINING, **kwargs)
    assert loaded.settings['early_stopping_monitor'] == 'unweighted_loss_train'


def test_non_default_monitor_trains_and_infers():
    # End to end: training with another monitor, then latents
    model = make_model()
    model.train(max_epochs=2, early_stopping=True, early_stopping_monitor='reconstruction_loss_train', **TRAINING)

    latent = model.get_latent_representation()
    assert latent.shape == (N_CELLS, 4) and np.isfinite(latent).all()
