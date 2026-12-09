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

import inspect
import os
import re
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
import torch

from piano import Composer
from piano.models.base_models import Etude, EtudeMuTheta
from test_trainer import composer_training_run

N_GENES = 50
SMALL_BATCH = 32  # Tests on tiny data pass a small batch_size; only the default checks below leave it out
# Repository root, so the subprocesses import this checkout of piano and find run_piano_integration.py
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI_ENTRY_POINTS = {
    'piano': [sys.executable, '-m', 'piano', '--help'],
    'run_piano_integration': [sys.executable, os.path.join(REPO_ROOT, 'run_piano_integration.py'), '--help'],
}
# The PIANO-mode defaults that both CLIs' --help must show (the network and max_kld_weight since 0.3.0, the rest since 0.2.0)
DEFAULTS = {'n_hidden': 256, 'n_layers': 3, 'latent_size': 32, 'max_kld_weight': 1.0, 'batch_size': 512,
            'min_adv_weight': 0.5, 'max_adv_weight': 0.5, 'lr': 2e-4, 'max_epochs': 50}
# The default network of every mode since 0.3.0: 3 hidden layers of 256 units and 32 latent dimensions
NETWORK = {'n_hidden': 256, 'n_layers': 3, 'latent_size': 32}
# The default network of 0.2.x, passed explicitly below: 4 x 512, with 32 latent dimensions (PIANO mode) or 10
OLD_NETWORKS = {'piano': {'n_hidden': 512, 'n_layers': 4, 'latent_size': 32},
                'scvi': {'n_hidden': 512, 'n_layers': 4, 'latent_size': 10}}
# Composer arguments of each mode (exact scVI mode needs a seed); the batch is a covariate in PIANO mode
MODE_KWARGS = {
    'piano': {'categorical_covariate_keys': ['batch']},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch'},
    'exact_scvi': {'mode': 'scvi', 'exact': True, 'batch_key': 'batch', 'random_seed': 0},
}
N_ANNEALING_EPOCHS = 400  # Composer default since 0.3.0 (scVI's); 200 before, as the CLIs' --n_annealing_epochs


# ---------------------------------------------------------------------------
# Helper: small count matrix with a batch covariate
# ---------------------------------------------------------------------------
def make_adata(n_cells=300, seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))}, index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


# ---------------------------------------------------------------------------
# Composer and model defaults
# ---------------------------------------------------------------------------
def warmup_weight(*args, **kwargs):
    """The plans' warmup_weight, imported here so this file is collected where it does not exist yet."""
    from piano.core.training_plans import warmup_weight
    return warmup_weight(*args, **kwargs)


@pytest.mark.parametrize('mode', list(MODE_KWARGS))
def test_default_network_is_3_layers_of_256_with_32_latent_dimensions(tmp_path, mode):
    # In every mode (previously 4 x 512, with 32 latent dimensions in PIANO mode and 10 in scVI mode). batch_size is
    # passed so the 300 cells give batches; only the network is left to its default. One epoch, for the latent's width
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH, max_epochs=1,
                       deterministic=False, outdir=str(tmp_path), **MODE_KWARGS[mode])
    assert {key: pianist.model_kwargs[key] for key in NETWORK} == NETWORK
    pianist.run_pipeline()
    assert (pianist.model.n_hidden, pianist.model.n_layers, pianist.model.latent_size) == (256, 3, 32)
    assert pianist.get_latent_representation().shape == (300, 32)


@pytest.mark.parametrize('model_class', [Etude, EtudeMuTheta])
def test_model_class_defaults_match_the_composer(model_class):
    # Users who build the model directly get the Composer's default network (previously 4 x 512)
    parameters = inspect.signature(model_class.__init__).parameters
    assert {key: parameters[key].default for key in NETWORK} == NETWORK


@pytest.mark.parametrize('mode', list(OLD_NETWORKS))
def test_saved_composer_keeps_its_network(tmp_path, mode):
    # Coverage only (passes before the default changed): a Composer saved with a non-default network (0.2.x's, passed
    # explicitly) loads with it, with or without the checkpoint. The pickle and checkpoint go to the temporary directory
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH, max_epochs=1,
                       deterministic=False, outdir=str(tmp_path), **MODE_KWARGS[mode], **OLD_NETWORKS[mode])
    pianist.run_pipeline()
    pianist.save(tmp_path / 'pianist.pkl')
    checkpoint = f'{pianist.checkpoint_path}/model_checkpoint.pt'
    expected = OLD_NETWORKS[mode]
    for loaded in [Composer.load(tmp_path / 'pianist.pkl'),
                   Composer.load(tmp_path / 'pianist.pkl', model_checkpoint_path=checkpoint)]:
        assert (loaded.model.n_hidden, loaded.model.n_layers) == (expected['n_hidden'], expected['n_layers'])
        assert loaded.get_latent_representation(make_adata()).shape == (300, expected['latent_size'])


def test_default_max_kld_weight_is_1(tmp_path):
    # The annealing schedule itself is tested in test_training_schedule.py; here only the default maximum
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH,
                       deterministic=False, outdir=str(tmp_path))
    # Previously 0.5 (0.25 before 0.2.0)
    assert pianist.max_kld_weight == DEFAULTS['max_kld_weight']


@pytest.mark.parametrize('max_epochs, epoch, expected', [(50, 49, 0.1225), (200, 100, 0.25), (400, 300, 0.75)])
def test_kl_weight_reaches_its_maximum_at_epoch_400_whatever_max_epochs(tmp_path, max_epochs, epoch, expected):
    # Before 0.2.0 the annealing ran over max_epochs, so 50 epochs reached the maximum; in 0.2.x it reached 0.5 at epoch 200
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH,
                       max_epochs=max_epochs, deterministic=False, outdir=str(tmp_path))
    assert pianist.n_annealing_epochs == N_ANNEALING_EPOCHS
    weight = warmup_weight(epoch, 0, 10, pianist.min_kld_weight, pianist.max_kld_weight, pianist.n_annealing_epochs)
    assert weight == pytest.approx(expected)


def test_n_annealing_epochs_none_gives_the_default(tmp_path):
    # None means the default schedule (400 epochs), no longer max_epochs
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH,
                       max_epochs=50, n_annealing_epochs=None, deterministic=False, outdir=str(tmp_path))
    assert pianist.n_annealing_epochs == N_ANNEALING_EPOCHS


def test_default_adversary_weight_is_a_constant_05(tmp_path):
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, categorical_covariate_keys=['batch'],
                       batch_size=SMALL_BATCH, deterministic=False, outdir=str(tmp_path))
    # Previously 1 and 1; equal ends make the annealed weight constant (the schedule is tested in test_training_schedule.py)
    assert (pianist.min_adv_weight, pianist.max_adv_weight) == (DEFAULTS['min_adv_weight'], DEFAULTS['max_adv_weight'])


def test_explicit_adversary_weights_are_kept(tmp_path):
    # Users who relied on the old default pass it explicitly
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, categorical_covariate_keys=['batch'],
                       batch_size=SMALL_BATCH, min_adv_weight=1.0, max_adv_weight=1.0, deterministic=False,
                       outdir=str(tmp_path))
    assert (pianist.min_adv_weight, pianist.max_adv_weight) == (1.0, 1.0)


def test_default_optimizer_settings(tmp_path):
    # AdamW with lr 2e-4 (unchanged), torch's default eps (1e-8) and no weight decay
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH,
                       deterministic=False, outdir=str(tmp_path))
    pianist.prepare_data()
    pianist.prepare_model()
    from piano.core.training_plans import PianoTrainingPlan  # Here, so this file is collected where it does not exist
    optimizer = PianoTrainingPlan(composer_training_run(pianist), 'ref').optimizer()
    settings = optimizer.param_groups[0]
    assert isinstance(optimizer, torch.optim.AdamW)
    assert (settings['lr'], settings['eps'], settings['weight_decay']) == (DEFAULTS['lr'], 1e-8, 0.0)


def test_default_training_runs_50_epochs_and_ends_at_kl_weight_0125(tmp_path, capsys):
    # Previously 200 epochs, ending at KL weight 0.5; the KL annealing runs over a fixed 400 epochs, so the last
    # epoch's weight is about 1.0 * 50 / 400 (the weight printed is that of the epoch's last mini-batch)
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH,
                       deterministic=False, outdir=str(tmp_path))
    pianist.run_pipeline()
    epoch_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('Epoch Total')]
    assert len(epoch_lines) == DEFAULTS['max_epochs']
    last_kl_weight = float(epoch_lines[-1].split('KLD weight:')[1].split(',')[0])
    assert last_kl_weight == pytest.approx(0.125, abs=1e-3)


@pytest.mark.parametrize('early_stopping, expected_epochs', [(None, 4), (True, 2)])
def test_default_trains_every_epoch_without_early_stopping(tmp_path, capsys, early_stopping, expected_epochs):
    # min_delta is out of reach, so early stopping (patience 1) ends training after the first epoch without that gain;
    # previously the default did so too, like early_stopping=True still does
    kwargs = {} if early_stopping is None else {'early_stopping': early_stopping}
    pianist = Composer(make_adata(), memory_mode='CPU', compile_model=False, batch_size=SMALL_BATCH,
                       max_epochs=4, min_delta=1e9, patience=1, deterministic=False, outdir=str(tmp_path), **kwargs)
    pianist.run_pipeline()
    epoch_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('Epoch Total')]
    assert len(epoch_lines) == expected_epochs


def test_default_batch_size_is_512(tmp_path):
    # 600 cells, so one default batch fits
    pianist = Composer(make_adata(n_cells=600), memory_mode='CPU', compile_model=False, deterministic=False,
                       outdir=str(tmp_path))
    # Previously 128
    assert pianist.batch_size == DEFAULTS['batch_size']


def test_fewer_cells_than_default_batch_raise_at_creation(tmp_path):
    # 300 cells are fewer than one default batch, which drop_last=True drops; previously accepted with batches of 128
    with pytest.raises(ValueError, match=r'Training would have no batches: an epoch draws 300 cells, fewer than batch_size=512'):
        Composer(make_adata(), memory_mode='CPU', compile_model=False, deterministic=False, outdir=str(tmp_path))


# ---------------------------------------------------------------------------
# Both CLI entry points show the same defaults in their --help
# ---------------------------------------------------------------------------
def options_text(help_text):
    """
    Return an argparse --help text without its usage paragraph, joined into one line.

    The usage paragraph is skipped because there a flag and its alias flag read '[--flag FLAG | --alias ALIAS]', which
    a search for an option's help would match first.
    """
    # The usage paragraph runs from 'usage:' to the first blank line (any notes printed at import come before it)
    return ' '.join(help_text.split('usage:', 1)[1].split('\n\n', 1)[1].split())


def get_help_default(help_text, option):
    """Return the 'Default = <value>' of option in an argparse --help text, or None if its help names no default."""
    # Argparse wraps the help over several lines; join them, then take the text from the option to the next option
    text = options_text(help_text)
    match = re.search(rf'--{option} {option.upper()} (.*?)(?= --|$)', text)
    assert match, f'--{option} is not in the help'
    default = re.search(r'Default = ([^\s.]+(?:\.\d+)?)', match.group(1))
    return None if default is None else default.group(1)


@pytest.fixture(scope='module', params=list(CLI_ENTRY_POINTS))
def cli_help(request):
    # One --help run per entry point; its imports take a few seconds. CUDA is hidden as the help needs no GPU
    result = subprocess.run(CLI_ENTRY_POINTS[request.param], cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize('option', list(DEFAULTS))
def test_cli_help_shows_the_new_defaults(cli_help, option):
    # Before 0.2.0 Default = 256, 3, 0.25, 1.00 and 1.00, --batch_size and --lr named no default (128, 2e-4), and
    # --max_epochs named none (200); in 0.2.x the network was 4 x 512
    default = get_help_default(cli_help, option)
    assert default is not None, f'the help of --{option} names no default'
    assert float(default) == DEFAULTS[option]


@pytest.mark.parametrize('option', list(NETWORK))
def test_cli_help_shows_the_scvi_mode_network(cli_help, option):
    # scVI mode has PIANO mode's network too (previously 4 x 512 with 10 latent dimensions). The help is joined into
    # one line and searched up to the next option
    text = options_text(cli_help)
    match = re.search(rf'--{option} {option.upper()} (?:(?! --).)*?\(scVI mode: (\d+)\)', text)
    assert match, f'the help of --{option} names no scVI-mode default'
    assert int(match.group(1)) == NETWORK[option]


def test_cli_help_shows_compile_model_default(cli_help):
    # --compile_model is new: previously both CLIs always passed compile_model=True, with no way to turn it off
    assert get_help_default(cli_help, 'compile_model') == 'True'
