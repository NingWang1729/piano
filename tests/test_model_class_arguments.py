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

# The model classes check each argument's value when it is given, before anything else happens: at construction, or
# in train() before any device warning, determinism flag or training. Their errors name the argument as the user typed
# it (n_latent, a plan_kwargs key, a trainer keyword), never the setting behind it.

import os
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 200
N_GENES = 30
LATENT_SIZE = 4

# A small network, uncompiled; deterministic=True, so that a train() call that raises can be seen to leave torch's
# determinism flags as they were
SMALL_MODEL = {'n_hidden': 16, 'n_layers': 1, 'n_latent': LATENT_SIZE, 'compile_model': False, 'deterministic': True}
# One small epoch on the CPU
SMALL_TRAINING = {'max_epochs': 1, 'batch_size': 64, 'accelerator': 'cpu'}

NO_GPU = pytest.mark.skipif(torch.cuda.is_available(), reason='needs a machine without a CUDA GPU')


@pytest.fixture(autouse=True)
def restore_flags(restore_determinism_flags):
    """
    Restore torch's determinism flags and CUBLAS_WORKSPACE_CONFIG after each test, as the models are deterministic.
    """
    yield restore_determinism_flags


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, a continuous and a sparse continuous covariate; small model classes on
# them; train() calls that must raise before training; errors that must name the typed argument
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells)),
        'depth': rng.random(n_cells),
        'cell_type': pd.Categorical(rng.choice(['x', 'y', 'z'], n_cells)),
        'score': rng.random(n_cells).astype(np.float32),
    }, index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_scvi_model(**kwargs):
    return piano.model.SCVI(make_adata(), batch_key='batch', **{**SMALL_MODEL, **kwargs})


def make_piano_model(**kwargs):
    return piano.model.PIANO(make_adata(), batch_key='batch', **{**SMALL_MODEL, **kwargs})


MAKE_MODELS = [make_scvi_model, make_piano_model]


def assert_train_raises_before_training(model, match, error=ValueError, **kwargs):
    """
    Assert that model.train(**kwargs), with small settings, raises error matching match before training.

    The call must leave everything as it was: torch's determinism flags off and CUBLAS_WORKSPACE_CONFIG unset (the model
    is deterministic, so train() would set both), no warning that the CPU is used, and the model untrained, with its
    weights unchanged.
    """
    torch.use_deterministic_algorithms(False)
    # Restored after the test by the restore_flags fixture
    os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
    weights = {name: tensor.clone() for name, tensor in model.module.state_dict().items()}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        with pytest.raises(error, match=match):
            model.train(**{**SMALL_TRAINING, **kwargs})
    assert not torch.are_deterministic_algorithms_enabled()
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    assert not [warning for warning in record if 'No CUDA GPU' in str(warning.message)]
    assert not model.is_trained
    assert model.history is None
    for name, tensor in model.module.state_dict().items():
        assert torch.equal(tensor, weights[name]), name


def assert_error_names(call, error_type, message, setting):
    """
    Assert that call() raises error_type matching message, which names the model class's argument.

    No message may name the setting behind it ('<setting> must ...', setting not part of a longer name).
    """
    with pytest.raises(error_type, match=message) as error:
        call()
    assert re.search(rf'(?<!\w){setting} must', str(error.value)) is None


# ---------------------------------------------------------------------------
# Every check of train() comes before its side effects, also the checks across settings
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_checkpoint_epochs_beyond_max_epochs_raise_before_training(make_model, tmp_path):
    assert_train_raises_before_training(make_model(), 'checkpoint_epochs must be from 1 to max_epochs=1',
                                        checkpoint_dir=str(tmp_path), checkpoint_epochs=[5])


def test_batch_size_larger_than_the_cells_raises_before_training():
    # PIANO drops the last incomplete minibatch, so an epoch would have none
    assert_train_raises_before_training(make_piano_model(), 'Training would have no batches', batch_size=10**4)


@NO_GPU
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_auto_accelerator_without_a_gpu_does_not_warn_before_a_raise(make_model, tmp_path):
    assert_train_raises_before_training(make_model(), 'checkpoint_epochs must be from 1', accelerator='auto',
                                        checkpoint_dir=str(tmp_path), checkpoint_epochs=[5])


@NO_GPU
def test_load_that_raises_gives_no_cpu_warning(tmp_path):
    # load() warns about the CPU only once the model has loaded: here a gene of the model is missing
    model = make_scvi_model()
    model.train(**SMALL_TRAINING)
    model.save(tmp_path / 'model')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        # The missing gene's error, which comes after the device is chosen
        with pytest.raises(ValueError, match='gene_0'):
            piano.model.SCVI.load(tmp_path / 'model', adata=make_adata()[:, 1:].copy(), accelerator='auto')
    assert not [warning for warning in caught if 'No CUDA GPU' in str(warning.message)]


# ---------------------------------------------------------------------------
# Errors name the argument as typed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model, key, value, message, setting', [
    (make_scvi_model, 'n_epochs_kl_warmup', -1, 'must be', 'n_annealing_epochs'),
])
def test_model_class_plan_kwargs_errors_name_the_key(make_model, key, value, message, setting):
    model = make_model()
    assert_error_names(lambda: model.train(**SMALL_TRAINING, plan_kwargs={key: value}), ValueError,
                       f'{key} {message}', setting)
    assert not model.is_trained


# ---------------------------------------------------------------------------
# plan_kwargs: only None means no keys
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('plan_kwargs', [False, 0, '', 'lr', ['lr']])
def test_plan_kwargs_that_is_no_dict_raises_before_training(make_model, plan_kwargs):
    # Previously False, 0 and '' trained as no keys, and 'lr' was read as the unknown key 'l'
    assert_train_raises_before_training(make_model(), 'plan_kwargs must be None or a dict', plan_kwargs=plan_kwargs)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_plan_kwargs_none_or_empty_trains(make_model):
    # Coverage: None and {} still mean no keys
    model = make_model()
    model.train(**SMALL_TRAINING, plan_kwargs=None)
    model.train(**SMALL_TRAINING, plan_kwargs={})
    assert model.is_trained
