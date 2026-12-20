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
import os
import subprocess
import sys
import textwrap
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from test_trainer import call_at_each_epoch_end

N_CELLS = 200
N_GENES = 30
MODES = ['piano', 'scvi']
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
# Repository root, so the subprocesses import this checkout of piano
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The training settings of every train() call here, unless a test changes them. The KL warm-up is set (and short), so
# the KL weight changes from epoch to epoch and does not depend on max_epochs
TRAIN = {'max_epochs': 3, 'batch_size': 64, 'accelerator': 'cpu', 'plan_kwargs': {'n_epochs_kl_warmup': 3}}


# ---------------------------------------------------------------------------
# Helpers: small count matrix with a batch covariate, a small model of either class, and checkpoint utilities
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(mode='piano', **kwargs):
    """
    A small PIANO model (mode 'piano', the batch as its covariate) or SCVI model (mode 'scvi', the batch as batch_key),
    on the CPU without torch.compile, so two models with the same seed in this process train identically.
    """
    if mode == 'scvi':
        model_class, covariates = piano.model.SCVI, {'batch_key': 'batch'}
    else:
        model_class, covariates = piano.model.PIANO, {'categorical_covariate_keys': ['batch']}
    settings = {'memory_mode': 'CPU', 'compile_model': False, 'n_hidden': 16, 'n_layers': 1, 'n_latent': 4,
                'random_seed': 0, **covariates, **kwargs}
    return model_class(make_adata(), **settings)


def train(folder, mode='piano', **train_kwargs):
    """A new model of mode, trained with TRAIN and train_kwargs, writing its files to folder."""
    model = make_model(mode)
    model.train(**{**TRAIN, 'checkpoint_dir': str(folder), **train_kwargs})
    return model


def checkpoint(folder, name):
    return torch.load(f'{folder}/{name}', map_location='cpu', weights_only=True)


def saved_weight_files(folder):
    return {name for name in os.listdir(folder) if name.endswith('.pt')}


def same_weights(a, b):
    assert a.keys() == b.keys()
    return all(torch.equal(a[name].cpu(), b[name].cpu()) for name in a)


def model_weights(model):
    return {name: weights.detach().cpu().clone() for name, weights in model.module.state_dict().items()}


def latent_of_checkpoint(mode, path):
    """The latents of a new model of mode with the weights of the file path."""
    model = make_model(mode)
    model.load_weights(path)
    return model.get_latent_representation()  # The posterior mean, which is deterministic


def add_to_loss_while(network, key, value, condition):
    """Make network's training steps add value to their loss key whenever condition() is true."""
    training_step = network.training_step

    def training_step_with_loss_changed(batch, kld_weight, adv_weight):
        losses = training_step(batch, kld_weight, adv_weight)
        if condition():
            losses[key] = losses[key] + value
        return losses

    network.training_step = training_step_with_loss_changed


def make_validation_elbo_nan(network):
    """Make network's validation steps (in eval mode) return a NaN reconstruction loss, so a NaN validation ELBO."""
    add_to_loss_while(network, 'reconstruction', float('nan'), lambda: not network.training)


@pytest.fixture
def restore_determinism():
    # deterministic=True turns deterministic algorithms on, which is process-wide; restore the settings for later tests
    algorithms, cudnn = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic
    yield
    torch.use_deterministic_algorithms(algorithms)
    torch.backends.cudnn.deterministic = cudnn


# ---------------------------------------------------------------------------
# Checking the values when train() is called
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('checkpoint_epochs', [[0], [4], [1, 1], [1.5], ['2']],
                         ids=['zero', 'above_max_epochs', 'duplicate', 'float', 'string'])
def test_invalid_checkpoint_epochs_raise_before_training(tmp_path, mode, checkpoint_epochs):
    # max_epochs=3: values must be integers from 1 to 3, each at most once
    model = make_model(mode)
    with pytest.raises(ValueError, match='checkpoint_epochs'):
        model.train(**TRAIN, checkpoint_dir=str(tmp_path / 'files'), checkpoint_epochs=checkpoint_epochs)
    assert not model.is_trained
    assert not (tmp_path / 'files').exists()


@pytest.mark.parametrize('plan_kwargs', [{}, {'n_epochs_kl_warmup': 3}], ids=['default_warmup', 'warmup_3'])
@pytest.mark.parametrize('mode', MODES)
def test_no_warning_about_the_kl_warmup(tmp_path, mode, plan_kwargs):
    # The default KL warm-up is a fixed number of epochs, so the epoch-N weights match an N-epoch run with either
    # setting: nothing to warn about, and the default must not warn on every run
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        train(tmp_path, mode, checkpoint_epochs=[1], plan_kwargs=plan_kwargs)
    names = ('checkpoint_epochs', 'n_epochs_kl_warmup', 'n_annealing_epochs')
    assert not [w for w in caught if any(name in str(w.message) for name in names)]


# ---------------------------------------------------------------------------
# Which files training writes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', MODES)
def test_only_the_listed_epochs_are_saved(tmp_path, mode):
    # max_epochs itself is allowed: it saves the last epoch's weights
    train(tmp_path, mode, checkpoint_epochs=[1, 3])
    assert saved_weight_files(tmp_path) == {
        'model_epochs=1.pt', 'model_epochs=3.pt', 'model_best.pt', 'model_last.pt', 'model_checkpoint.pt',
    }


@pytest.mark.parametrize('mode', MODES)
def test_without_checkpoint_epochs_only_the_last_and_final_models_are_saved(tmp_path, mode):
    # model_last.pt is always written; model_best.pt and model_epochs=N.pt only with checkpoint_epochs
    train(tmp_path, mode)
    assert saved_weight_files(tmp_path) == {'model_last.pt', 'model_checkpoint.pt'}


@pytest.mark.parametrize('mode', MODES)
def test_checkpoint_epochs_do_not_change_training(tmp_path, mode):
    # SCVI then scores the validation ELBO every epoch, which must not change the training either
    plain = model_weights(train(tmp_path / 'plain', mode))
    with_checkpoints = model_weights(train(tmp_path / 'with_checkpoints', mode, checkpoint_epochs=[1, 2]))
    assert same_weights(plain, with_checkpoints)

def test_scvi_checkpoints_preserve_early_stopping_validation(tmp_path, capfd):
    plain = train(tmp_path / 'plain', 'scvi', early_stopping=True)
    capfd.readouterr()
    saved = train(tmp_path / 'saved', 'scvi', early_stopping=True, checkpoint_epochs=[1])

    lines = [line for line in capfd.readouterr().out.splitlines() if 'Validation ELBO' in line]
    assert len(lines) == len(plain.history['elbo_validation'])
    assert all(line.count('Validation ELBO') == 1 for line in lines)
    assert plain.history.keys() == saved.history.keys()
    for name, values in plain.history.items():
        pd.testing.assert_frame_equal(values, saved.history[name], check_exact=True)
    np.testing.assert_array_equal(plain.get_latent_representation(), saved.get_latent_representation())

@GPU
def test_scvi_checkpoint_epochs_do_not_change_gpu_training(tmp_path, restore_determinism):
    # On the GPU the posterior samples of the validation ELBO draw from the CUDA generator, which training draws from too
    def train_on_the_gpu(folder, **train_kwargs):
        model = make_model('scvi', memory_mode='GPU', deterministic=True)
        model.train(**{**TRAIN, 'accelerator': 'gpu', 'checkpoint_dir': str(folder), **train_kwargs})
        return model_weights(model)

    plain = train_on_the_gpu(tmp_path / 'plain')
    with_checkpoints = train_on_the_gpu(tmp_path / 'with_checkpoints', checkpoint_epochs=[1, 2])
    assert same_weights(plain, with_checkpoints)


# ---------------------------------------------------------------------------
# Listed epochs that training does not reach
# ---------------------------------------------------------------------------
# min_delta is out of reach, so with patience=1 training stops after its 2nd epoch
STOP_AFTER_2_EPOCHS = {'early_stopping': True, 'early_stopping_min_delta': 1e9, 'early_stopping_patience': 1}


@pytest.mark.parametrize('mode', MODES)
def test_listed_epoch_after_early_stopping_warns_and_is_not_saved(tmp_path, mode):
    with pytest.warns(UserWarning, match=r'checkpoint_epochs \[4\] were not saved.*early stopping'):
        train(tmp_path, mode, max_epochs=5, checkpoint_epochs=[1, 4], **STOP_AFTER_2_EPOCHS)
    assert 'model_epochs=1.pt' in saved_weight_files(tmp_path)
    assert 'model_epochs=4.pt' not in saved_weight_files(tmp_path)


@pytest.mark.parametrize('mode', MODES)
def test_listed_epoch_above_max_epochs_raises(tmp_path, mode):
    model = make_model(mode)
    with pytest.raises(ValueError, match=r'checkpoint_epochs must be from 1 to max_epochs=2'):
        model.train(**{**TRAIN, 'max_epochs': 2}, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1, 3])


@pytest.mark.parametrize('mode', MODES)
def test_no_warning_when_every_listed_epoch_is_saved(tmp_path, mode):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        train(tmp_path, mode, checkpoint_epochs=[1, 3])
    assert not [w for w in caught if 'were not saved' in str(w.message)]


# ---------------------------------------------------------------------------
# Training on from model_last.pt, as docs/usage.md shows: a new model with a new checkpoint_dir
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', MODES)
def test_continue_training_from_model_last_in_a_new_checkpoint_dir(tmp_path, mode):
    first = tmp_path / 'first_200_epochs'
    train(first, mode, max_epochs=2, checkpoint_epochs=[2])
    first_files = {name: checkpoint(first, name) for name in saved_weight_files(first)}

    more = tmp_path / 'more_epochs'
    model = make_model(mode)
    model.load_weights(first / 'model_last.pt')
    loaded = model_weights(model)
    model.train(**{**TRAIN, 'max_epochs': 1}, checkpoint_dir=str(more))

    # Training started from the loaded weights and changed them; the first run's files are untouched
    assert same_weights(loaded, first_files['model_last.pt'])
    assert not same_weights(checkpoint(more, 'model_last.pt'), first_files['model_last.pt'])
    assert saved_weight_files(first) == first_files.keys()
    assert all(same_weights(checkpoint(first, name), weights) for name, weights in first_files.items())


# ---------------------------------------------------------------------------
# What the checkpoints hold
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', MODES)
def test_epoch_n_checkpoint_gives_the_latent_of_an_n_epoch_run(tmp_path, mode):
    # Both runs save the weights after their 2nd epoch; the 2-epoch run's own final model is not compared, since
    # PIANO's final model is its best epoch, not necessarily its last
    train(tmp_path / 'long', mode, max_epochs=3, checkpoint_epochs=[2])
    train(tmp_path / 'short', mode, max_epochs=2, checkpoint_epochs=[2])
    latent = latent_of_checkpoint(mode, tmp_path / 'long' / 'model_epochs=2.pt')
    expected = latent_of_checkpoint(mode, tmp_path / 'short' / 'model_epochs=2.pt')
    np.testing.assert_array_equal(latent, expected)


def test_piano_best_model_is_the_final_saved_model(tmp_path, monkeypatch):
    # Make every epoch after the first look worse in the loss that picks the best epoch (the default monitor,
    # unweighted_loss_train: the plan's 'ref'), so the best epoch is the first, not the last; training itself follows
    # the 'total' loss and is unchanged (as in test_training_checkpoints.py). Epochs are counted where training ends
    # each one
    finished_epochs = 0

    def count_finished_epochs(epoch_losses):
        nonlocal finished_epochs
        finished_epochs += 1

    call_at_each_epoch_end(monkeypatch, 'PianoTrainingPlan', count_finished_epochs)
    model = make_model()
    add_to_loss_while(model.module, 'ref', 1e6, lambda: finished_epochs > 0)

    model.train(**TRAIN, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1, 2, 3])

    # The epoch counter saw every epoch (max_epochs=3, no early stopping), so later epochs were made worse
    assert finished_epochs == TRAIN['max_epochs']
    # best_epoch counts epochs trained (1-based)
    assert model.best_epoch == 1
    best = checkpoint(tmp_path, 'model_best.pt')
    assert same_weights(best, checkpoint(tmp_path, 'model_checkpoint.pt'))
    assert same_weights(best, checkpoint(tmp_path, 'model_epochs=1.pt'))
    assert same_weights(best, model_weights(model))
    # The last epoch's weights differ from the best: model_last.pt holds the last
    last = checkpoint(tmp_path, 'model_last.pt')
    assert same_weights(last, checkpoint(tmp_path, 'model_epochs=3.pt'))
    assert not same_weights(last, best)


def test_scvi_best_model_is_the_lowest_validation_elbo(tmp_path):
    # early_stopping is off, so the validation ELBO is scored every epoch only because checkpoint_epochs is set
    model = make_model('scvi')
    network = model.module

    # Make the validation ELBO of every epoch after the first much worse, so the best epoch is the first, not the last
    # SCVI keeps; only the network's eval-mode (validation) losses change, so training is unchanged. Validation runs in
    # eval mode after each epoch's training steps, so each switch from training to eval mode starts an epoch's
    # validation
    validations_started, last_step_trained = 0, True

    def count_validations():
        nonlocal validations_started, last_step_trained
        if last_step_trained and not network.training:
            validations_started += 1
        last_step_trained = network.training
        return not network.training and validations_started > 1

    add_to_loss_while(network, 'reconstruction', 1e6, count_validations)

    model.train(**TRAIN, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1, 2, 3])

    # One validation per epoch, as the counter above assumes
    assert validations_started == TRAIN['max_epochs']
    elbos = list(model.history['elbo_validation']['elbo_validation'])
    assert len(elbos) == 3, 'the validation ELBO is scored every epoch'
    assert int(np.argmin(elbos)) + 1 == model.best_epoch == 1
    best = checkpoint(tmp_path, 'model_best.pt')
    assert same_weights(best, checkpoint(tmp_path, 'model_epochs=1.pt'))
    # SCVI still keeps the last epoch as its model, which model_last.pt holds
    last = checkpoint(tmp_path, 'model_last.pt')
    assert same_weights(last, model_weights(model))
    assert same_weights(last, checkpoint(tmp_path, 'model_epochs=3.pt'))
    assert not same_weights(last, best)


def test_scvi_without_a_finite_validation_elbo_warns_and_skips_model_best(tmp_path):
    # A validation ELBO that is NaN in every epoch (training itself finite) leaves no best epoch: training still finishes
    # and saves its model, without model_best.pt
    model = make_model('scvi')
    make_validation_elbo_nan(model.module)

    with pytest.warns(UserWarning, match='model_best.pt'):
        model.train(**TRAIN, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1])
    assert model.is_trained
    assert model.best_epoch is None
    assert saved_weight_files(tmp_path) == {'model_epochs=1.pt', 'model_last.pt', 'model_checkpoint.pt'}


@pytest.mark.parametrize('exact', [False, True], ids=['scvi', 'exact_scvi'])
def test_scvi_non_finite_validation_elbo_warning_points_at_the_train_call(tmp_path, exact):
    # Coverage: the warning that model_best.pt was not saved names the user's train() line (here, in this file)
    model = make_model('scvi', exact=exact)
    make_validation_elbo_nan(model.module)

    with pytest.warns(UserWarning, match='model_best.pt') as record:
        model.train(**TRAIN, checkpoint_dir=str(tmp_path), checkpoint_epochs=[1])
    assert [warning.filename for warning in record if 'model_best.pt' in str(warning.message)] == [__file__]


@pytest.mark.parametrize('mode', MODES)
def test_model_last_is_the_epoch_early_stopping_stopped_at(tmp_path, mode):
    # Training stops after its 2nd epoch of 5, before the listed epoch 3
    with pytest.warns(UserWarning, match='were not saved'):
        train(tmp_path, mode, max_epochs=5, checkpoint_epochs=[1, 2, 3], **STOP_AFTER_2_EPOCHS)
    assert 'model_epochs=2.pt' in saved_weight_files(tmp_path)
    assert 'model_epochs=3.pt' not in saved_weight_files(tmp_path)
    assert same_weights(checkpoint(tmp_path, 'model_last.pt'), checkpoint(tmp_path, 'model_epochs=2.pt'))


# ---------------------------------------------------------------------------
# End to end: train, then load an epoch-N checkpoint and embed
# ---------------------------------------------------------------------------
def test_end_to_end_with_checkpoint_epochs(tmp_path):
    train(tmp_path, checkpoint_epochs=[1, 2], max_epochs=2)
    for name in ['model_epochs=1.pt', 'model_epochs=2.pt', 'model_best.pt', 'model_last.pt']:
        latent = latent_of_checkpoint('piano', tmp_path / name)
        assert latent.shape == (N_CELLS, 4)
        assert np.isfinite(latent).all()


# ---------------------------------------------------------------------------
# Command-line flag: --checkpoint_epochs reaches the model's train() in python -m piano
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('flag, expected', [(['--checkpoint_epochs', '20', '50'], [20, 50]), ([], None)],
                         ids=['given', 'default'])
def test_cli_passes_checkpoint_epochs_to_the_model(tmp_path, flag, expected):
    # A fresh interpreter in which piano.model.PIANO.train records its arguments and stops the script, so nothing is
    # trained
    path = tmp_path / 'adata.h5ad'
    make_adata().write_h5ad(path)
    argv = ['entry_point', '--adata_train_list', str(path), '--adata_valid', str(path), '--outdir', str(tmp_path),
            '--umap_labels', 'batch', '--memory_mode', 'CPU', '--n_top_genes', '-1', '--batch_key', 'batch',
            '--categorical_covariate_keys', 'batch', *flag]
    code = f'''
        import functools, json, runpy, sys
        import piano.model

        class TrainCalled(Exception):
            pass

        # functools.wraps keeps train's signature, whose defaults the class reads at construction
        @functools.wraps(piano.model.PIANO.train)
        def record_train(model, **kwargs):
            print(json.dumps(kwargs.get('checkpoint_epochs', 'not passed')))
            raise TrainCalled

        piano.model.PIANO.train = record_train
        sys.argv = {argv!r}
        try:
            runpy.run_module('piano.__main__', run_name='__main__')
        except TrainCalled:
            pass
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == expected
