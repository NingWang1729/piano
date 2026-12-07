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

import json
import pickle
import re
import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano import Composer
from piano.utils.composer import PIANO_DEFAULTS
from test_cli_scvi_mode import CLI_ENTRY_POINTS, CPU_ENV, REPO_ROOT, RUN_ENTRY_POINTS, cli_args, run_cli, write_adata

N_CELLS = 64
N_GENES = 20
# Small explicit settings: 2 batches of 32 cells per epoch, a tiny network, the CPU without torch.compile, so two runs
# with the same seed in this process train identically
SMALL = {'n_hidden': 8, 'n_layers': 1, 'latent_size': 4, 'batch_size': 32, 'memory_mode': 'CPU', 'compile_model': False,
         'deterministic': False, 'random_seed': 0, 'outdir': None}
MODES = {
    'piano': {'categorical_covariate_keys': ['batch']},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch'},
}
# The adversary weight is constant by default (equal ends); a warm-up from 0 to 1 exercises its ramp
ADVERSARIES = {'constant': {}, 'ramped': {'min_adv_weight': 0.0, 'max_adv_weight': 1.0}}
# PIANO mode's KL schedule before scVI's: the same slope (0.5 over 200 epochs is 1.0 over 400), held at 0.5 from epoch 200
OLD_KL = {'max_kld_weight': 0.5, 'n_annealing_epochs': 200}


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, a small Composer, and the weights each training step received
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))}, index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(mode='piano', **kwargs):
    return Composer(make_adata(), **{**SMALL, **MODES[mode], **kwargs})


def train_recording_weights(pianist):
    """
    Train; return the (KL weight, adversary weight) that the model's training step received at each mini-batch, in
    training order, and the number of mini-batches per epoch.
    """
    pianist.prepare_model()
    weights = []
    training_step = pianist.model.training_step

    def recording_step(batch, kld_weight, adv_weight):
        weights.append((kld_weight.item(), adv_weight.item()))
        return training_step(batch, kld_weight, adv_weight)

    pianist.model.training_step = recording_step
    pianist.train()
    return weights, len(weights) // pianist.max_epochs


def expected_weights(pianist, n_batches, max_kld_weight, n_annealing_epochs, n_adv_annealing_epochs):
    """The (KL weight, adversary weight) of each mini-batch for this schedule, as float32 like the training's."""
    weights = []
    for epoch in range(pianist.max_epochs):
        for batch_idx in range(n_batches):
            kl = pianist._get_warmup(epoch, batch_idx, n_batches, pianist.min_kld_weight, max_kld_weight, n_annealing_epochs)
            adv = pianist._get_warmup(epoch, batch_idx, n_batches, pianist.min_adv_weight, pianist.max_adv_weight,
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
def test_piano_mode_defaults():
    # Previously max_kld_weight 0.5 over 200 epochs, the adversary warming up over the same 200
    pianist = make_composer()
    assert (pianist.max_kld_weight, pianist.n_annealing_epochs, pianist.n_adv_annealing_epochs) == (1.0, 400, 200)
    assert {key: PIANO_DEFAULTS[key] for key in ('max_kld_weight', 'n_annealing_epochs', 'n_adv_annealing_epochs')} == {
        'max_kld_weight': 1.0, 'n_annealing_epochs': 400, 'n_adv_annealing_epochs': 200}


def test_n_adv_annealing_epochs_none_gives_the_default():
    assert make_composer(n_adv_annealing_epochs=None).n_adv_annealing_epochs == 200


def test_scvi_mode_defaults_are_unchanged():
    # scVI mode has no adversary, so no adversary warm-up
    pianist = make_composer('scvi')
    assert (pianist.max_kld_weight, pianist.n_annealing_epochs, pianist.n_adv_annealing_epochs) == (1.0, 400, None)


# ---------------------------------------------------------------------------
# The default 50 epochs train as before; longer runs differ only in the KL weight after the old 200 epochs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('adversary', list(ADVERSARIES))
def test_default_50_epochs_train_as_with_the_old_kl_schedule(adversary):
    # Coverage of the old defaults (passes on the old code, where the defaults were the old schedule): every
    # mini-batch's KL and adversary weights are those of the old schedule, exactly, and the trained weights are those of
    # the old settings given explicitly
    pianist = make_composer(**ADVERSARIES[adversary])
    assert pianist.max_epochs == 50
    weights, n_batches = train_recording_weights(pianist)
    assert n_batches == 2
    assert weights == expected_weights(pianist, n_batches, 0.5, 200, 200)

    old = make_composer(**OLD_KL, **ADVERSARIES[adversary])
    train_recording_weights(old)
    assert_same_weights(pianist.model, old.model)


@pytest.mark.parametrize('epoch', [1, 50, 199])
def test_nonzero_min_kld_weight_changes_the_warm_up(epoch):
    # Coverage of the documented caveat (passes on the old code too): the same slope as 0.5 over 200 epochs holds only
    # with min_kld_weight 0; with 0.1 the new defaults' (1.0 - 0.1) / 400 per epoch is above the old (0.5 - 0.1) / 200
    pianist = make_composer()
    new = pianist._get_warmup(epoch, 0, 2, 0.1, 1.0, 400)
    old = pianist._get_warmup(epoch, 0, 2, 0.1, 0.5, 200)
    assert new == pytest.approx(0.1 + 0.9 * epoch / 400)
    assert old == pytest.approx(0.1 + 0.4 * epoch / 200)
    assert new > old


def test_past_the_old_annealing_length_only_the_kl_weight_differs():
    # Scaled down: annealing over 4 epochs to 1.0 against 2 epochs to 0.5 (the same slope), the adversary over 2
    # epochs in both; 4 epochs of training
    settings = {'max_epochs': 4, 'n_adv_annealing_epochs': 2, **ADVERSARIES['ramped']}
    new, n_batches = train_recording_weights(make_composer(max_kld_weight=1.0, n_annealing_epochs=4, **settings))
    old, _ = train_recording_weights(make_composer(max_kld_weight=0.5, n_annealing_epochs=2, **settings))
    first_two_epochs = 2 * n_batches
    assert new[:first_two_epochs] == old[:first_two_epochs]
    assert [adv for _, adv in new] == [adv for _, adv in old]
    # Afterwards the old KL weight is held at 0.5 while the new one, 0.5 at the start of epoch 2, keeps rising towards 1.0
    assert all(kl == 0.5 for kl, _ in old[first_two_epochs:])
    assert new[first_two_epochs][0] == 0.5
    assert all(kl > 0.5 for kl, _ in new[first_two_epochs + 1:])


def test_adversary_warms_up_over_n_adv_annealing_epochs():
    # The adversary reaches its maximum after 2 epochs while the KL weight anneals over 8; previously both used 8
    pianist = make_composer(max_epochs=3, n_annealing_epochs=8, n_adv_annealing_epochs=2, **ADVERSARIES['ramped'])
    weights, n_batches = train_recording_weights(pianist)
    assert weights == expected_weights(pianist, n_batches, pianist.max_kld_weight, 8, 2)
    assert [adv for _, adv in weights[2 * n_batches:]] == [1.0] * n_batches


def test_no_adversary_annealing_gives_the_maximum_from_the_start():
    pianist = make_composer(max_epochs=1, n_adv_annealing_epochs=0, **ADVERSARIES['ramped'])
    weights, _ = train_recording_weights(pianist)
    assert all(adv == 1.0 for _, adv in weights)
    assert weights[0][0] == 0.0  # The KL weight still anneals


# ---------------------------------------------------------------------------
# Errors: scVI mode has no adversary; a negative length raises as for n_annealing_epochs
# ---------------------------------------------------------------------------
def test_scvi_mode_raises_for_n_adv_annealing_epochs():
    with pytest.raises(ValueError, match='scVI mode has no adversary'):
        make_composer('scvi', n_adv_annealing_epochs=200)


def test_negative_n_adv_annealing_epochs_raise():
    with pytest.raises(ValueError, match='n_adv_annealing_epochs must be 0'):
        make_composer(n_adv_annealing_epochs=-1)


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
@pytest.mark.parametrize('mode, expected', [('piano', 7), ('scvi', None)])
def test_composer_pickled_before_the_setting_keeps_its_adversary_schedule(mode, expected):
    # Before the setting existed, PIANO mode's adversary warmed up over n_annealing_epochs; scVI mode has no adversary
    pianist = make_composer(mode, n_annealing_epochs=7)
    state = pianist.__getstate__()
    del state['n_adv_annealing_epochs']
    old = Composer.__new__(Composer)
    old.__setstate__(pickle.loads(pickle.dumps(state)))
    assert old.n_adv_annealing_epochs == expected


def test_saved_composer_keeps_its_n_adv_annealing_epochs(tmp_path):
    pianist = make_composer(n_annealing_epochs=7, n_adv_annealing_epochs=3)
    pianist.prepare_model()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')
    assert (loaded.n_annealing_epochs, loaded.n_adv_annealing_epochs) == (7, 3)


# ---------------------------------------------------------------------------
# Command line: both scripts show the defaults and pass --n_adv_annealing_epochs to the Composer
# ---------------------------------------------------------------------------
def help_default(entry_point, option):
    """The 'Default = <value>' of option in the script's --help."""
    result = subprocess.run(CLI_ENTRY_POINTS[entry_point] + ['--help'], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=CPU_ENV)
    assert result.returncode == 0, result.stderr[-2000:]
    # Argparse wraps the help over several lines; join them, then take the text from the option to the next option
    text = ' '.join(result.stdout.split())
    match = re.search(rf'--{option} {option.upper()} (.*?)(?= --|$)', text)
    assert match, f'--{option} is not in the help'
    return re.search(r'Default = ([^\s.]+(?:\.\d+)?)', match.group(1)).group(1)


def composer_n_adv_annealing_epochs(entry_point, args):
    """
    The n_adv_annealing_epochs of the Composer the script trains: Composer.train, which the script's model class calls,
    prints it (to the real stdout, as the model classes discard the Composer's prints) and stops the script there, so
    nothing is trained.
    """
    code = f'''
        import json, runpy, sys
        import piano

        class TrainingStarted(Exception):
            pass

        def record_composer(pianist):
            print(json.dumps(pianist.n_adv_annealing_epochs), file=sys.__stdout__, flush=True)
            raise TrainingStarted

        piano.Composer.train = record_composer
        sys.argv = {['entry_point', *args]!r}
        try:
            {RUN_ENTRY_POINTS[entry_point]}
        except TrainingStarted:
            pass
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=CPU_ENV)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_cli_help_shows_the_kl_and_adversary_schedule_defaults(entry_point):
    # Previously --max_kld_weight 0.5 and --n_annealing_epochs 200, and no --n_adv_annealing_epochs
    defaults = {option: help_default(entry_point, option)
                for option in ('max_kld_weight', 'n_annealing_epochs', 'n_adv_annealing_epochs')}
    assert {option: float(value) for option, value in defaults.items()} == {
        'max_kld_weight': 1.0, 'n_annealing_epochs': 400.0, 'n_adv_annealing_epochs': 200.0}


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('extra, expected', [([], 200), (['--n_adv_annealing_epochs', '3'], 3)], ids=['default', 'given'])
def test_cli_passes_n_adv_annealing_epochs_to_the_composer(tmp_path, entry_point, extra, expected):
    args = cli_args(tmp_path, write_adata(tmp_path), '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--categorical_covariate_keys', 'batch', '--batch_size', '64', '--compile_model', 'False', *extra)
    assert composer_n_adv_annealing_epochs(entry_point, args) == expected


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_cli_scvi_mode_refuses_n_adv_annealing_epochs(tmp_path, entry_point):
    # A usage error naming the flag, before any data is read (piano.model.SCVI has no adversary)
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scvi', '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--compile_model', 'False', '--n_adv_annealing_epochs', '3')
    result = run_cli(entry_point, args)
    assert result.returncode == 2, result.stderr[-2000:]
    assert '--n_adv_annealing_epochs' in result.stderr, result.stderr[-2000:]
