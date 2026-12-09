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

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from piano import Composer

N_CELLS = 200
N_GENES = 50


# ---------------------------------------------------------------------------
# Helper: small count matrix with a batch covariate and a sparse continuous covariate (category and value columns)
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'cell_type': pd.Categorical(rng.choice(['x', 'y', 'z'], N_CELLS)),
        'score': rng.random(N_CELLS).astype(np.float32),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(X), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(outdir, memory_mode='CPU', **kwargs):
    kwargs.setdefault('categorical_covariate_keys', ['batch'])
    kwargs.setdefault('max_epochs', 1)
    return Composer(
        make_adata(), memory_mode=memory_mode, compile_model=False,
        batch_size=64, early_stopping=False, deterministic=False, outdir=str(outdir), **kwargs,
    )


# ---------------------------------------------------------------------------
# adversarial: without categorical covariates the adversary has nothing to predict
# ---------------------------------------------------------------------------
def test_adversarial_without_categorical_covariates_is_turned_off(tmp_path):
    # Previously trained silently with a 0-output batch classifier: no adversarial loss, but its layers ran every step.
    # A warning (it used to be printed), so that model classes that silence the Composer's prints still show it
    with pytest.warns(UserWarning, match='adversarial=True has no effect without categorical_covariate_keys, so '
                                         'adversarial training is turned off'):
        pianist = make_composer(tmp_path, adversarial=True, categorical_covariate_keys=None)
    assert pianist.model_kwargs['adversarial'] is False

    # Training builds the model without an adversary
    pianist.run_pipeline()
    assert pianist.trained_model
    assert pianist.model.batch_classifier is None


@pytest.mark.parametrize('adversarial, categorical_covariate_keys', [(True, ['batch']), (False, None)])
def test_adversarial_setting_kept_when_it_has_effect(adversarial, categorical_covariate_keys, tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pianist = make_composer(tmp_path, adversarial=adversarial, categorical_covariate_keys=categorical_covariate_keys)
    assert not [warning for warning in caught if 'adversarial=True has no effect' in str(warning.message)]
    assert pianist.model_kwargs['adversarial'] is adversarial


# ---------------------------------------------------------------------------
# prepare_model: defaults to the Composer's own model kwargs
# ---------------------------------------------------------------------------
def test_prepare_model_without_arguments_uses_composer_settings(tmp_path):
    pianist = make_composer(tmp_path, n_hidden=64, adversarial=False)
    pianist.initialize_features()
    pianist.prepare_data()
    # Previously failed with KeyError: 'adversarial'
    model = pianist.prepare_model()
    assert model.n_hidden == 64 and model.batch_classifier is None

    # One cheap training epoch with the model built this way
    pianist.train()
    assert pianist.trained_model


def test_prepare_model_arguments_override_composer_settings(tmp_path):
    pianist = make_composer(tmp_path, n_hidden=64)
    pianist.initialize_features()
    pianist.prepare_data()
    model = pianist.prepare_model(n_hidden=32)
    assert model.n_hidden == 32 and model.batch_classifier is not None
    assert pianist.model_kwargs['n_hidden'] == 64  # The Composer's settings are left unchanged


# ---------------------------------------------------------------------------
# Arguments that previously failed late: checked at Composer creation
# ---------------------------------------------------------------------------
def test_zero_max_epochs_raise_when_composer_is_created(tmp_path):
    # Previously failed after training with "TypeError: Expected state_dict to be dict-like, got <class 'NoneType'>"
    with pytest.raises(ValueError, match='max_epochs must be at least 1, not 0'):
        make_composer(tmp_path, max_epochs=0)


def test_zero_checkpoint_interval_raises_when_composer_is_created(tmp_path):
    # Previously failed after the first epoch with "ZeroDivisionError: integer modulo by zero"
    with pytest.raises(ValueError, match='checkpoint_every_n_epochs must be at least 1, not 0'):
        make_composer(tmp_path, checkpoint_every_n_epochs=0)


def test_checkpoint_interval_of_one_epoch_saves_checkpoints(tmp_path):
    pianist = make_composer(tmp_path, checkpoint_every_n_epochs=1)
    pianist.run_pipeline()
    assert (tmp_path / 'checkpoints' / 'model_epoch=0.pt').exists()


# ---------------------------------------------------------------------------
# train: early_stopping_metric checked before training
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('early_stopping_metric', ['loss', None])
def test_unknown_early_stopping_metric_raises_before_training(early_stopping_metric, tmp_path):
    # The check runs before any data or device work, so one memory mode is enough
    pianist = make_composer(tmp_path)
    pianist.initialize_features()
    pianist.prepare_data()

    # Previously trained a whole epoch (and could write a checkpoint) before failing with "KeyError: 'loss'"
    with pytest.raises(ValueError, match=rf"early_stopping_metric must be one of \('total', 'elbo', 'nll', 'kld', 'adv', 'ref'\) \(in any case\), not '{early_stopping_metric}'"):
        pianist.train(early_stopping_metric=early_stopping_metric)

    # Training never started: no checkpoint folder was created (train() creates it before the first epoch) and no model was trained
    assert not (tmp_path / 'checkpoints').exists()
    assert pianist.trained_model is False


@pytest.mark.parametrize('early_stopping_metric', ['REF', 'Nll'])
def test_early_stopping_metric_in_any_case_is_accepted(early_stopping_metric, tmp_path):
    # Trains one CPU epoch, writing its outputs under tmp_path
    pianist = make_composer(tmp_path)
    pianist.initialize_features()
    pianist.prepare_data()

    # Previously failed after the first epoch with "KeyError: 'REF'"
    pianist.train(early_stopping_metric=early_stopping_metric)
    assert pianist.trained_model is True
