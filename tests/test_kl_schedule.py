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

import re
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano import Composer
from piano.core.config import PIANO_DEFAULTS, build_config
from settings_helpers import config_arguments
from test_cli_scvi_mode import (
    CLI_ENTRY_POINTS, CPU_ENV, REPO_ROOT, cli_args, run_cli, training_settings, write_adata,
)

N_CELLS = 64
N_GENES = 20
# Small explicit settings: a tiny network on the CPU without torch.compile, so two runs with the same seed in this
# process train identically; training takes 2 batches of 32 cells per epoch
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
SMALL_TRAINING = {'batch_size': 32, 'accelerator': 'cpu'}
# The adversary weight is constant by default (equal ends); a warm-up from 0 to 1 exercises its ramp
ADVERSARIES = {'constant': {}, 'ramped': {'min_adv_weight': 0.0, 'max_adv_weight': 1.0}}
# PIANO's KL schedule before scVI's: the same slope (0.5 over 200 epochs is 1.0 over 400), held at 0.5 from epoch 200
OLD_KL = {'max_kl_weight': 0.5, 'n_epochs_kl_warmup': 200}


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, a small PIANO model, and the weights each training step received
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))}, index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def warmup_weight(*args, **kwargs):
    """The plans' warmup_weight, imported here so this file is collected where it does not exist yet."""
    from piano.core.training_plans import warmup_weight
    return warmup_weight(*args, **kwargs)


def make_model():
    """Return a small PIANO model with the batch as its categorical covariate."""
    return piano.model.PIANO(make_adata(), categorical_covariate_keys=['batch'], **SMALL)


# The Composer's settings, for its configure_training and save tests (which go with it)
COMPOSER_SMALL = {'n_hidden': 8, 'n_layers': 1, 'latent_size': 4, 'batch_size': 32, 'memory_mode': 'CPU',
                  'compile_model': False, 'deterministic': False, 'random_seed': 0, 'outdir': None}
COMPOSER_MODES = {'piano': {'categorical_covariate_keys': ['batch']}, 'scvi': {'mode': 'scvi', 'batch_key': 'batch'}}


def make_composer(mode='piano', **kwargs):
    return Composer(make_adata(), **{**COMPOSER_SMALL, **COMPOSER_MODES[mode], **kwargs})


def train_recording_weights(model, max_epochs=None, plan_kwargs=None, adversary=None):
    """
    Train model with plan_kwargs and the adversary schedule adversary (min_adv_weight, max_adv_weight,
    n_adv_annealing_epochs, which PIANO takes in plan_kwargs); return the (KL weight, adversary weight) that its
    network's training step received at each mini-batch, in training order, and the number of mini-batches per epoch.
    """
    weights = []
    training_step = model.module.training_step

    def recording_step(batch, kld_weight, adv_weight):
        weights.append((kld_weight.item(), adv_weight.item()))
        return training_step(batch, kld_weight, adv_weight)

    model.module.training_step = recording_step
    model.train(max_epochs=max_epochs, plan_kwargs={**(plan_kwargs or {}), **(adversary or {})}, **SMALL_TRAINING)
    return weights, len(weights) // model.settings['max_epochs']


def expected_weights(model, n_batches, max_kl_weight, n_epochs_kl_warmup, n_adv_annealing_epochs):
    """The (KL weight, adversary weight) of each mini-batch for this schedule, as float32 like the training's."""
    settings = model.settings
    weights = []
    for epoch in range(settings['max_epochs']):
        for batch_idx in range(n_batches):
            kl = warmup_weight(epoch, batch_idx, n_batches, settings['min_kld_weight'], max_kl_weight,
                               n_epochs_kl_warmup)
            adv = warmup_weight(epoch, batch_idx, n_batches, settings['min_adv_weight'], settings['max_adv_weight'],
                                n_adv_annealing_epochs)
            weights.append((np.float32(kl).item(), np.float32(adv).item()))
    return weights


def assert_same_weights(model, other):
    other_weights = other.state_dict()
    for name, weights in model.state_dict().items():
        assert torch.equal(weights, other_weights[name]), name


# ---------------------------------------------------------------------------
# Defaults: scVI's KL schedule (up to 1.0 over 400 epochs), with the adversary still warming up over 200
# ---------------------------------------------------------------------------
def test_piano_defaults():
    # Previously max_kl_weight 0.5 over 200 epochs, the adversary warming up over the same 200
    settings = make_model().settings
    assert (settings['max_kld_weight'], settings['n_annealing_epochs'], settings['n_adv_annealing_epochs']) == (
        1.0, 400, 200)
    assert {key: PIANO_DEFAULTS[key] for key in ('max_kld_weight', 'n_annealing_epochs', 'n_adv_annealing_epochs')} == {
        'max_kld_weight': 1.0, 'n_annealing_epochs': 400, 'n_adv_annealing_epochs': 200}


def test_n_adv_annealing_epochs_none_is_not_a_value():
    # Leaving it out gives the default (above); None is refused, as for every plan_kwargs setting
    with pytest.raises(NotImplementedError, match="'n_adv_annealing_epochs'=None"):
        train_recording_weights(make_model(), 1, adversary={'n_adv_annealing_epochs': None})


def test_scvi_defaults_are_unchanged():
    # SCVI has no adversary, so no adversary warm-up
    settings = piano.model.SCVI(make_adata(), batch_key='batch', **SMALL).settings
    assert (settings['max_kld_weight'], settings['n_annealing_epochs']) == (1.0, 400)
    assert 'n_adv_annealing_epochs' not in settings


# ---------------------------------------------------------------------------
# The default 50 epochs train as before; longer runs differ only in the KL weight after the old 200 epochs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('adversary', list(ADVERSARIES))
def test_default_50_epochs_train_as_with_the_old_kl_schedule(adversary):
    # Coverage of the old defaults (passes on the old code, where the defaults were the old schedule): every
    # mini-batch's KL and adversary weights are those of the old schedule, exactly, and the trained weights are those of
    # the old settings given explicitly
    model = make_model()
    weights, n_batches = train_recording_weights(model, adversary=ADVERSARIES[adversary])
    assert model.settings['max_epochs'] == 50
    assert n_batches == 2
    assert weights == expected_weights(model, n_batches, 0.5, 200, 200)

    old = make_model()
    train_recording_weights(old, plan_kwargs=OLD_KL, adversary=ADVERSARIES[adversary])
    assert_same_weights(model.module, old.module)


@pytest.mark.parametrize('epoch', [1, 50, 199])
def test_nonzero_min_kld_weight_changes_the_warm_up(epoch):
    # Coverage of the documented caveat (passes on the old code too): the same slope as 0.5 over 200 epochs holds only
    # with min_kld_weight 0; with 0.1 the new defaults' (1.0 - 0.1) / 400 per epoch is above the old (0.5 - 0.1) / 200
    new = warmup_weight(epoch, 0, 2, 0.1, 1.0, 400)
    old = warmup_weight(epoch, 0, 2, 0.1, 0.5, 200)
    assert new == pytest.approx(0.1 + 0.9 * epoch / 400)
    assert old == pytest.approx(0.1 + 0.4 * epoch / 200)
    assert new > old


def test_past_the_old_annealing_length_only_the_kl_weight_differs():
    # Scaled down: annealing over 4 epochs to 1.0 against 2 epochs to 0.5 (the same slope), the adversary over 2
    # epochs in both; 4 epochs of training
    adversary = {'n_adv_annealing_epochs': 2, **ADVERSARIES['ramped']}
    new, n_batches = train_recording_weights(make_model(), 4, {'max_kl_weight': 1.0, 'n_epochs_kl_warmup': 4},
                                             adversary)
    old, _ = train_recording_weights(make_model(), 4, {'max_kl_weight': 0.5, 'n_epochs_kl_warmup': 2}, adversary)
    first_two_epochs = 2 * n_batches
    assert new[:first_two_epochs] == old[:first_two_epochs]
    assert [adv for _, adv in new] == [adv for _, adv in old]
    # Afterwards the old KL weight is held at 0.5 while the new one, 0.5 at the start of epoch 2, keeps rising towards 1.0
    assert all(kl == 0.5 for kl, _ in old[first_two_epochs:])
    assert new[first_two_epochs][0] == 0.5
    assert all(kl > 0.5 for kl, _ in new[first_two_epochs + 1:])


def test_adversary_warms_up_over_n_adv_annealing_epochs():
    # The adversary reaches its maximum after 2 epochs while the KL weight anneals over 8; previously both used 8
    model = make_model()
    weights, n_batches = train_recording_weights(model, 3, {'n_epochs_kl_warmup': 8},
                                                 {'n_adv_annealing_epochs': 2, **ADVERSARIES['ramped']})
    assert weights == expected_weights(model, n_batches, model.settings['max_kld_weight'], 8, 2)
    assert [adv for _, adv in weights[2 * n_batches:]] == [1.0] * n_batches


def test_no_adversary_annealing_gives_the_maximum_from_the_start():
    adversary = {'n_adv_annealing_epochs': 0, **ADVERSARIES['ramped']}
    weights, _ = train_recording_weights(make_model(), 1, adversary=adversary)
    assert all(adv == 1.0 for _, adv in weights)
    assert weights[0][0] == 0.0  # The KL weight still anneals


# ---------------------------------------------------------------------------
# Errors: scVI mode has no adversary; a negative length raises as for the KL warm-up
# ---------------------------------------------------------------------------
def test_scvi_mode_settings_refuse_n_adv_annealing_epochs():
    # SCVI takes no adversary schedule at all; the settings refuse one in scVI mode
    with pytest.raises(ValueError, match='scVI mode has no adversary'):
        build_config(N_CELLS, **config_arguments(mode='scvi', batch_key='batch', n_adv_annealing_epochs=200))


def test_negative_n_adv_annealing_epochs_raise():
    model = make_model()
    with pytest.raises(ValueError, match='n_adv_annealing_epochs must be 0'):
        train_recording_weights(model, 1, adversary={'n_adv_annealing_epochs': -1})
    assert not model.is_trained


# ---------------------------------------------------------------------------
# configure_training
# ---------------------------------------------------------------------------
def test_configure_training_trains_as_given_at_creation():
    settings = {'max_epochs': 3, 'n_annealing_epochs': 8, **ADVERSARIES['ramped']}
    created = make_composer(n_adv_annealing_epochs=1, **settings)
    created.run_pipeline()

    pianist = make_composer(**settings)
    pianist.configure_training(n_adv_annealing_epochs=1)
    assert pianist.n_adv_annealing_epochs == 1
    pianist.run_pipeline()
    assert_same_weights(pianist.model, created.model)


@pytest.mark.parametrize('mode, value, error', [
    ('scvi', 5, 'scVI mode has no adversary'),
    ('piano', -1, 'n_adv_annealing_epochs must be 0'),
    ('piano', None, 'n_adv_annealing_epochs=None is not a value'),
], ids=['scvi_mode', 'negative', 'none'])
def test_configure_training_raises_and_changes_nothing(mode, value, error):
    # max_epochs is valid, and stays unchanged with the setting that raises
    pianist = make_composer(mode)
    before = (pianist.n_adv_annealing_epochs, pianist.max_epochs)
    with pytest.raises(ValueError, match=error):
        pianist.configure_training(n_adv_annealing_epochs=value, max_epochs=7)
    assert (pianist.n_adv_annealing_epochs, pianist.max_epochs) == before


# ---------------------------------------------------------------------------
# Saved Composers keep their adversary schedule
# ---------------------------------------------------------------------------
def test_saved_composer_keeps_its_n_adv_annealing_epochs(tmp_path):
    pianist = make_composer(n_annealing_epochs=7, n_adv_annealing_epochs=3)
    pianist.prepare_model()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')
    assert (loaded.n_annealing_epochs, loaded.n_adv_annealing_epochs) == (7, 3)


# ---------------------------------------------------------------------------
# Command line: both scripts show the defaults and train with --n_adv_annealing_epochs
# ---------------------------------------------------------------------------
def help_default(entry_point, option):
    """The 'Default = <value>' of option in the script's --help."""
    result = subprocess.run(CLI_ENTRY_POINTS[entry_point] + ['--help'], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=CPU_ENV)
    assert result.returncode == 0, result.stderr[-2000:]
    # Argparse wraps the help over several lines; join them, then take the text from the option to the next option.
    # The usage paragraph is skipped: there a flag and its alias flag read '[--flag FLAG | --alias ALIAS]'
    text = ' '.join(result.stdout.split('usage:', 1)[1].split('\n\n', 1)[1].split())
    match = re.search(rf'--{option} {option.upper()} (.*?)(?= --|$)', text)
    assert match, f'--{option} is not in the help'
    return re.search(r'Default = ([^\s.]+(?:\.\d+)?)', match.group(1)).group(1)


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_cli_help_shows_the_kl_and_adversary_schedule_defaults(entry_point):
    # Previously --max_kld_weight 0.5 and --n_annealing_epochs 200, and no --n_adv_annealing_epochs
    defaults = {option: help_default(entry_point, option)
                for option in ('max_kld_weight', 'n_annealing_epochs', 'n_adv_annealing_epochs')}
    assert {option: float(value) for option, value in defaults.items()} == {
        'max_kld_weight': 1.0, 'n_annealing_epochs': 400.0, 'n_adv_annealing_epochs': 200.0}


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('extra, expected', [([], 200), (['--n_adv_annealing_epochs', '3'], 3)], ids=['default', 'given'])
def test_cli_trains_with_n_adv_annealing_epochs(tmp_path, entry_point, extra, expected):
    args = cli_args(tmp_path, write_adata(tmp_path), '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--categorical_covariate_keys', 'batch', '--batch_size', '64', '--compile_model', 'False', *extra)
    assert training_settings(entry_point, args)['n_adv_annealing_epochs'] == expected


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_cli_scvi_mode_refuses_n_adv_annealing_epochs(tmp_path, entry_point):
    # A usage error naming the flag, before any data is read (piano.model.SCVI has no adversary)
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scvi', '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--compile_model', 'False', '--n_adv_annealing_epochs', '3')
    result = run_cli(entry_point, args)
    assert result.returncode == 2, result.stderr[-2000:]
    assert '--n_adv_annealing_epochs' in result.stderr, result.stderr[-2000:]
