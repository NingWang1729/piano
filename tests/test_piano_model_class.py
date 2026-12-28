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

# Tests of piano.model.PIANO, the scvi-tools-style model class for PIANO's own model. Its keywords are PIANO's own
# names, or the scvi-tools-style names piano.model.SCVI uses; the KL weight is a training setting (train's plan_kwargs),
# not a constructor argument; get_counterfactuals(covariates=None) gives the reconstruction with each cell's own
# covariates. Save and load: test_model_class_save_load.py.

import copy
import inspect
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import torch

import piano
import piano.model
from piano.core.config import PIANO_DEFAULTS

# Above 512, PIANO's default batch size, so that train() with its default batch size has a minibatch per epoch (PIANO
# drops an epoch's last incomplete minibatch)
N_CELLS = 640
N_GENES = 30
SEED = 0
# Small explicit settings, so the tests run in seconds; only the defaults tests leave the network out. CPU memory mode
# and CPU training, uncompiled, so two runs with the same seed give the same floats. The equality tests rely on
# same-seed CPU training being bit-identical
SMALL_NETWORK = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 4}
SMALL_SETUP = {'memory_mode': 'CPU', 'compile_model': False}
SMALL_TRAINING = {'max_epochs': 1, 'batch_size': 32, 'accelerator': 'cpu'}
# The default network of PIANO and SCVI: 3 hidden layers of 256 units and 32 latent dimensions
DEFAULT_NETWORK = {'n_hidden': 256, 'n_layers': 3, 'n_latent': 32}
BATCH_KEY_WARNING = 'is also in categorical_covariate_keys: it is used once'
NO_GPU = pytest.mark.skipif(torch.cuda.is_available(), reason='checks the behavior without a GPU')


# ---------------------------------------------------------------------------
# Helpers: small counts (in X and in a 'counts' layer) with two covariates of two categories each, a cell type and a
# sparse continuous covariate ('drug', 'dose'); a small model; one epoch of training
# ---------------------------------------------------------------------------
def make_adata(seed=0, n_cells=N_CELLS):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells)),
        'donor': pd.Categorical(rng.choice(['x', 'y'], n_cells)),
        # Balanced classes (214, 213 and 213 of 640 cells), so stratified sampling of 180 per class draws 540 cells
        'cell_type': pd.Categorical(rng.permutation(np.resize(['t1', 't2', 't3'], n_cells))),
        'drug': rng.choice(['A', 'B'], n_cells),
        'dose': rng.uniform(size=n_cells),
    }, index=[str(i) for i in range(n_cells)])
    counts = csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32))
    adata = ad.AnnData(X=counts, obs=obs, layers={'counts': counts.copy()})
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


@pytest.fixture(autouse=True)
def same_seed_for_every_model():
    # Every model of a test draws its weights from the same seed; the user's seed is restored afterwards
    original = piano.settings.seed
    piano.settings.seed = SEED
    yield
    piano.settings.seed = original


def make_model(adata=None, **kwargs):
    """A small PIANO model, with the batch as its covariate unless kwargs say otherwise."""
    settings = {**SMALL_SETUP, **SMALL_NETWORK, 'batch_key': 'batch', **kwargs}
    return piano.model.PIANO(make_adata() if adata is None else adata, **settings)


def trained_latent(plan_kwargs=None, **kwargs):
    """Latent representation of a small PIANO model after one epoch of CPU training."""
    model = make_model(**kwargs)
    model.train(**SMALL_TRAINING, plan_kwargs=plan_kwargs)
    return np.asarray(model.get_latent_representation())


@pytest.fixture(scope='module')
def default_latent():
    """
    trained_latent() with the default settings, trained once per module (the function-scoped seed fixture runs later).
    """
    original = piano.settings.seed
    piano.settings.seed = SEED
    try:
        return trained_latent()
    finally:
        piano.settings.seed = original


def reconstruction(model):
    """Counterfactual with each cell's own covariates: the model's reconstruction of its training cells."""
    return np.asarray(model.get_counterfactuals(covariates=None))


# ---------------------------------------------------------------------------
# The migration guide's piano.model.SCVI script runs with PIANO by changing the class name
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('model_class', [piano.model.SCVI, piano.model.PIANO], ids=['SCVI', 'PIANO'])
def test_scvi_script_runs_with_either_class(model_class):
    # The migration guide's piano.model.SCVI script at a tiny size (network, epochs, batch size), uncompiled on the CPU;
    # early stopping stays on, though two epochs end before PIANO's patience runs out
    adata = make_adata()
    piano.settings.seed = 0
    model = model_class(adata, layer='counts', batch_key='batch', n_layers=1, n_hidden=16, n_latent=4,
                        gene_likelihood='zinb', **SMALL_SETUP)
    model.train(max_epochs=2, batch_size=32, early_stopping=True, accelerator='cpu')
    adata.obsm['X_scVI'] = model.get_latent_representation()

    latent = np.asarray(adata.obsm['X_scVI'])
    assert latent.shape == (N_CELLS, 4)
    assert np.isfinite(latent).all()


# ---------------------------------------------------------------------------
# batch_key is the first categorical covariate
# ---------------------------------------------------------------------------
# The decoder takes the one-hot covariates in key order, so with the same seed and the same number of categories per
# key, models whose keys come in the same order reconstruct alike before training, and the other order does not. The
# encoder sees counts only, so the latent representation alone cannot tell the order before training
def test_batch_key_is_the_first_categorical_covariate():
    with_batch_key = reconstruction(make_model(batch_key='batch', categorical_covariate_keys=['donor']))
    batch_first = reconstruction(make_model(batch_key=None, categorical_covariate_keys=['batch', 'donor']))
    donor_first = reconstruction(make_model(batch_key=None, categorical_covariate_keys=['donor', 'batch']))

    np.testing.assert_array_equal(with_batch_key, batch_first)
    assert not np.array_equal(with_batch_key, donor_first)


def test_batch_key_trains_as_the_first_categorical_covariate():
    # After one epoch too: the same latent as with the batch listed first, another with it listed second
    with_batch_key = trained_latent(batch_key='batch', categorical_covariate_keys=['donor'])
    batch_first = trained_latent(batch_key=None, categorical_covariate_keys=['batch', 'donor'])
    donor_first = trained_latent(batch_key=None, categorical_covariate_keys=['donor', 'batch'])

    np.testing.assert_array_equal(with_batch_key, batch_first)
    assert not np.array_equal(with_batch_key, donor_first)


@pytest.mark.parametrize('categorical_covariate_keys', [['batch', 'donor'], ['donor', 'batch']])
def test_batch_key_also_in_categorical_covariate_keys_warns_and_is_used_once(categorical_covariate_keys):
    # Wherever the batch is listed, it is used once and first: the same model as batch_key with the other keys alone (a
    # batch used twice would give the decoder more inputs, and so other weights)
    with pytest.warns(UserWarning, match=BATCH_KEY_WARNING):
        repeated = make_model(batch_key='batch', categorical_covariate_keys=categorical_covariate_keys)
    # Without the repetition there is no such warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        once = make_model(batch_key='batch', categorical_covariate_keys=['donor'])
    assert not [warning for warning in caught if BATCH_KEY_WARNING in str(warning.message)]

    np.testing.assert_array_equal(reconstruction(repeated), reconstruction(once))
    # Coverage: the batch column is encoded once, first, and the adversary predicts each covariate's labels once
    assert repeated.settings['categorical_covariate_keys'] == ('batch', 'donor')
    encodings = repeated._model_state.encodings
    assert list(encodings.categorical) == ['batch', 'donor']
    assert repeated.module.batch_classifier[-1].out_features == encodings.n_categorical_dims
    assert encodings.n_categorical_dims == once._model_state.encodings.n_categorical_dims


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
def test_constructor_defaults_are_piano_mode_defaults():
    # The network is 3 x 256 with 32 latent dimensions; the other settings are PIANO mode's
    parameters = inspect.signature(piano.model.PIANO).parameters
    defaults = {key: parameters[key].default for key in parameters}

    network = {key: value for key, value in DEFAULT_NETWORK.items() if key != 'n_latent'}
    assert {key: defaults[key] for key in network} == network
    assert defaults['adversarial'] == PIANO_DEFAULTS['adversarial']
    # latent_size and distribution, and their aliases, default to None, the class's default
    for key in ['latent_size', 'distribution', 'n_latent', 'gene_likelihood']:
        assert defaults[key] is None, key
    settings = piano.model.PIANO(make_adata(), batch_key='batch', **SMALL_SETUP).settings
    assert (settings['latent_size'], settings['distribution']) == (DEFAULT_NETWORK['n_latent'], 'nb')
    assert defaults['matmul_precision'] == PIANO_DEFAULTS['matmul_precision']
    # PIANO mode's values of the settings PIANO_DEFAULTS leaves out, pinned
    pinned = {'dropout_rate': 0.1, 'parameterization': 'mu-theta'}
    assert {key: defaults[key] for key in pinned} == pinned
    for key in ['layer', 'batch_key', 'categorical_covariate_keys', 'continuous_covariate_keys',
                'sparse_continuous_covariate_keys', 'stratify_column', 'samples_per_class']:
        assert defaults[key] is None, key


def test_default_model_has_32_latent_dimensions():
    # The weights are drawn at construction, so the default network's latent width shows before training
    model = piano.model.PIANO(make_adata(), batch_key='batch', **SMALL_SETUP)

    assert np.asarray(model.get_latent_representation()).shape == (N_CELLS, DEFAULT_NETWORK['n_latent'])


@pytest.mark.parametrize('model_class', [piano.model.PIANO, piano.model.SCVI])
def test_train_signature_defaults_to_auto_batch_size(model_class):
    parameters = inspect.signature(model_class.train).parameters
    assert parameters['early_stopping'].default is False
    assert parameters['batch_size'].default == 'auto'

def test_train_max_epochs_defaults_to_piano_mode():
    # max_epochs=None trains PIANO's number of epochs (not scVI's heuristic): the same model as that number given, and
    # another than one epoch fewer. Two minibatches per epoch keep the runs short
    def latent(max_epochs):
        model = make_model()
        model.train(**{**SMALL_TRAINING, 'max_epochs': max_epochs, 'batch_size': N_CELLS // 2})
        return np.asarray(model.get_latent_representation())

    default = latent(None)

    np.testing.assert_array_equal(default, latent(PIANO_DEFAULTS['max_epochs']))
    assert not np.array_equal(default, latent(PIANO_DEFAULTS['max_epochs'] - 1))


# Each training setting of plan_kwargs, PIANO mode's default value, and another valid value. The KL defaults are read
# from PIANO_DEFAULTS (min_kl_weight and the adversary's weights, which it leaves out, are pinned): one-epoch runs only
# see the KL schedule's slope. The adversary's warm-up has no effect while its weight is constant (the default), so
# test_adversary_warm_up_changes_the_trained_model tests its other value
PLAN_DEFAULTS = {
    'lr': (PIANO_DEFAULTS['lr'], 10 * PIANO_DEFAULTS['lr']),
    'weight_decay': (PIANO_DEFAULTS['weight_decay'], 0.5),
    'min_kl_weight': (0.0, 0.25),
    'max_kl_weight': (PIANO_DEFAULTS['max_kld_weight'], 50.0),
    'n_epochs_kl_warmup': (PIANO_DEFAULTS['n_annealing_epochs'], 1),
    'min_adv_weight': (0.5, 0.0),
    'max_adv_weight': (0.5, 5.0),
    'n_adv_annealing_epochs': (PIANO_DEFAULTS['n_adv_annealing_epochs'], None),
}


@pytest.mark.parametrize('key', list(PLAN_DEFAULTS))
def test_plan_kwargs_default_to_piano_mode_and_reach_training(key, default_latent):
    # Giving PIANO mode's default trains as leaving the key out (so it is the default); another value trains otherwise
    # (so the key reaches training). The explicit-default run repeats the default run, so the inequality is not
    # run-to-run noise
    default_value, other_value = PLAN_DEFAULTS[key]

    np.testing.assert_array_equal(trained_latent(plan_kwargs={key: default_value}), default_latent)
    if other_value is not None:
        assert not np.array_equal(trained_latent(plan_kwargs={key: other_value}), default_latent)


# ---------------------------------------------------------------------------
# PIANO options reach training
# ---------------------------------------------------------------------------
def test_same_seed_trains_the_same(default_latent):
    # The basis of the option tests below: a change of result comes from the option, not from the run
    np.testing.assert_array_equal(trained_latent(), default_latent)


# Each option against the default, with the same seed: constructor arguments, and train's plan_kwargs for the KL and
# adversary weights
OPTIONS = {
    'no_adversary': ({'adversarial': False}, None),
    'adversary_weight': ({}, {'min_adv_weight': 5.0, 'max_adv_weight': 5.0}),
    'ksi_psi': ({'parameterization': 'ksi-psi'}, None),
    'zinb': ({'gene_likelihood': 'zinb'}, None),
    'kl_weight': ({}, {'min_kl_weight': 0.5, 'max_kl_weight': 0.5}),
    'stratified_sampling': ({'stratify_column': 'cell_type', 'samples_per_class': 180}, None),
    'decoder_dropout': ({'decoder_dropout_rate': 0.5}, None),
}


@pytest.mark.parametrize('option', list(OPTIONS))
def test_option_changes_the_trained_model(option, default_latent):
    kwargs, plan_kwargs = OPTIONS[option]

    assert not np.array_equal(trained_latent(plan_kwargs=plan_kwargs, **kwargs), default_latent)


@pytest.mark.parametrize('kwargs', [{'adversarial': True}, {'parameterization': 'mu-theta'}, {'gene_likelihood': 'nb'},
                                    {'decoder_dropout_rate': 0.0}],
                         ids=['adversary', 'mu_theta', 'nb', 'no_decoder_dropout'])
def test_explicit_default_option_trains_as_the_default(kwargs, default_latent):
    np.testing.assert_array_equal(trained_latent(**kwargs), default_latent)


def test_saved_model_keeps_the_previous_parameterization(tmp_path):
    # A saved model records the constructor arguments, including the previous default.
    model = make_model(parameterization='ksi-psi')
    model.train(**SMALL_TRAINING)
    model.save(tmp_path / 'model')
    loaded = piano.model.PIANO.load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')

    assert loaded.settings['parameterization'] == 'ksi-psi'
    np.testing.assert_array_equal(loaded.get_latent_representation(), model.get_latent_representation())


@pytest.mark.parametrize('rate', [-0.1, 1.0, 1.5, float('nan'), True, '0.1', None])
def test_decoder_dropout_rate_outside_zero_to_one_raises_at_construction(rate):
    # A dropout probability is a number in [0, 1); None (piano 0.2's "same as dropout_rate") is refused too
    with pytest.raises(ValueError, match='decoder_dropout_rate must be a number in \\[0, 1\\)'):
        make_model(decoder_dropout_rate=rate)


def test_decoder_dropout_rate_is_kept_by_save_and_load(tmp_path):
    model = make_model(decoder_dropout_rate=0.5)
    model.train(**SMALL_TRAINING)
    model.save(tmp_path / 'model')
    loaded = piano.model.PIANO.load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')

    assert loaded.settings['decoder_dropout_rate'] == 0.5
    # Further training of the loaded model uses the decoder dropout, as the original's second call does
    model.train(**SMALL_TRAINING)
    loaded.train(**SMALL_TRAINING)
    np.testing.assert_array_equal(loaded.get_latent_representation(), model.get_latent_representation())


def test_scvi_takes_no_decoder_dropout_rate():
    with pytest.raises(TypeError, match='decoder_dropout_rate'):
        piano.model.SCVI(make_adata(), decoder_dropout_rate=0.1, **SMALL_SETUP, **SMALL_NETWORK)


def test_adversary_warm_up_changes_the_trained_model():
    # A one-epoch warm-up to a larger adversary weight trains otherwise than the default warm-up
    latent = trained_latent(plan_kwargs={'min_adv_weight': 0.0, 'max_adv_weight': 5.0, 'n_adv_annealing_epochs': 1})
    slow = trained_latent(plan_kwargs={'min_adv_weight': 0.0, 'max_adv_weight': 5.0})

    assert not np.array_equal(latent, slow)


def test_continuous_covariate_trains():
    # Smoke test: a continuous covariate is accepted and training gives a finite latent of the expected shape
    latent = trained_latent(continuous_covariate_keys=['dose'])

    assert latent.shape == (N_CELLS, SMALL_NETWORK['n_latent'])
    assert np.isfinite(latent).all()


def test_sparse_continuous_covariates_change_the_trained_model():
    # Sparse continuous covariates need SparseCPU memory mode, so the default model to compare with uses it too
    sparse = trained_latent(memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('drug', 'dose')])
    default = trained_latent(memory_mode='SparseCPU')

    assert sparse.shape == (N_CELLS, SMALL_NETWORK['n_latent'])
    assert not np.array_equal(sparse, default)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('dispersion', ['gene', 'gene-batch'])
def test_dispersion_raises_naming_scvi(dispersion):
    # scVI's inverse dispersion setting has no meaning for PIANO's model, which has its own
    with pytest.raises(ValueError, match=r'dispersion.*piano\.model\.SCVI'):
        make_model(dispersion=dispersion)


@pytest.mark.parametrize('train_size', [0.8, 0.9, 1.0])
def test_train_size_raises(train_size):
    # Coverage: PIANO trains on all cells and holds none out, so no training fraction can be honored, not even 1.0
    # (which SCVI accepts)
    model = make_model()
    with pytest.raises(NotImplementedError, match='train_size'):
        model.train(**SMALL_TRAINING, train_size=train_size)
    assert not model.is_trained


def test_adversarial_without_categorical_covariates_warns_once_at_the_call():
    # One warning, pointing at the user's PIANO(...) and naming the fixes; the model is the one without an adversary
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = piano.model.PIANO(make_adata(), **SMALL_SETUP, **SMALL_NETWORK)
    adversary_warnings = [warning for warning in caught if 'adversarial=True has no effect' in str(warning.message)]
    assert len(adversary_warnings) == 1
    assert adversary_warnings[0].filename == __file__
    for fix in ('batch_key', 'categorical_covariate_keys', 'adversarial=False'):
        assert fix in str(adversary_warnings[0].message)

    model.train(**SMALL_TRAINING)
    np.testing.assert_array_equal(np.asarray(model.get_latent_representation()),
                                  trained_latent(batch_key=None, adversarial=False))


# ---------------------------------------------------------------------------
# Small data: the batch size is checked in train(), which takes it, not at construction
# ---------------------------------------------------------------------------
def test_fewer_cells_than_the_default_batch_size_build_and_train_with_a_smaller_batch():
    # 200 cells are fewer than PIANO's default minibatch of 512, so train() needs a smaller batch_size
    model = make_model(make_adata(n_cells=200))
    model.train(**{**SMALL_TRAINING, 'batch_size': 64})

    assert model.is_trained
    assert np.asarray(model.get_latent_representation()).shape == (200, SMALL_NETWORK['n_latent'])


def test_batch_size_above_the_cells_of_an_epoch_raises_before_training():
    # PIANO drops an epoch's last incomplete minibatch, so a batch larger than the epoch leaves none
    model = make_model(make_adata(n_cells=200))
    with pytest.raises(ValueError, match='no batches'):
        model.train(**{**SMALL_TRAINING, 'batch_size': PIANO_DEFAULTS['batch_size']})
    assert not model.is_trained


def test_stratified_epoch_below_the_default_batch_size_builds_and_trains():
    # 3 classes x 10 cells per epoch, fewer than the default 512
    model = make_model(stratify_column='cell_type', samples_per_class=10)
    model.train(**{**SMALL_TRAINING, 'batch_size': 16})
    assert model.is_trained


# ---------------------------------------------------------------------------
# Early stopping monitors PIANO's training loss
# ---------------------------------------------------------------------------
def test_early_stopping_monitor_default_name_trains():
    model = make_model()
    model.train(**SMALL_TRAINING, early_stopping=True, early_stopping_monitor='unweighted_loss_train')
    assert model.is_trained


def test_early_stopping_monitor_of_scvi_raises():
    # PIANO holds no validation cells, so scvi-tools' default monitor cannot be honored
    model = make_model()
    with pytest.raises(ValueError, match='early_stopping_monitor'):
        model.train(**SMALL_TRAINING, early_stopping=True, early_stopping_monitor='elbo_validation')
    assert not model.is_trained


# ---------------------------------------------------------------------------
# Devices: accelerator='cpu' never trains in a GPU memory mode
# ---------------------------------------------------------------------------
def test_explicit_cpu_memory_mode_is_kept_with_cpu_accelerator():
    # Sparse continuous covariates are read only in SparseCPU memory mode, so training shows that it was kept
    model = make_model(memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('drug', 'dose')])
    model.train(**SMALL_TRAINING)
    assert model.is_trained


def test_no_memory_mode_trains_on_the_cpu_with_cpu_accelerator():
    model = make_model(memory_mode=None)
    model.train(**SMALL_TRAINING)
    assert model.is_trained and model.device == torch.device('cpu')


@NO_GPU
@pytest.mark.parametrize('model_class', ['SCVI', 'PIANO'])
@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
def test_gpu_memory_mode_with_cpu_accelerator_raises(model_class, memory_mode):
    # Without a GPU, a GPU memory mode falls back to the CPU at construction (with a warning), but accelerator='cpu'
    # never trains in a GPU memory mode: the error names the fix
    with pytest.warns(UserWarning, match='needs a CUDA GPU'):
        model = getattr(piano.model, model_class)(make_adata(), batch_key='batch', memory_mode=memory_mode,
                                                  compile_model=False, **SMALL_NETWORK)
    with pytest.raises(ValueError, match="memory_mode=.*accelerator='cpu'"):
        model.train(**SMALL_TRAINING)
    assert not model.is_trained


# The adversary's schedule is a training setting, given in train(plan_kwargs=...) by its field names; each name given
# to the constructor, by the key that replaces it
ADVERSARY_SCHEDULE_ARGUMENTS = {'min_adv_weight': 'min_adv_weight', 'max_adv_weight': 'max_adv_weight',
                                'n_adv_annealing_epochs': 'n_adv_annealing_epochs'}
ADVERSARY_SCHEDULE_PLAN_KWARGS = {'min_adv_weight': 0.1, 'max_adv_weight': 0.9, 'n_adv_annealing_epochs': 1}


@pytest.mark.parametrize('name', ADVERSARY_SCHEDULE_ARGUMENTS)
def test_adversary_schedule_in_the_constructor_names_its_plan_kwargs_key(name):
    key = ADVERSARY_SCHEDULE_ARGUMENTS[name]
    with pytest.raises(TypeError, match=rf"{name} .*train\(plan_kwargs=\{{'{key}': 1\}}\)"):
        make_model(**{name: 1})


@pytest.mark.parametrize('name', ADVERSARY_SCHEDULE_ARGUMENTS)
def test_adversary_schedule_of_none_in_the_constructor_says_to_leave_it_out(name):
    # plan_kwargs takes no None, so the message does not suggest passing it there
    with pytest.raises(TypeError, match=rf"{name} .*leave it out") as error:
        make_model(**{name: None})
    assert 'None}' not in str(error.value)


def test_unknown_constructor_keyword_raises_a_type_error():
    # Coverage: as for any Python function
    with pytest.raises(TypeError, match='unexpected keyword argument .n_epochs.'):
        make_model(n_epochs=1)


def test_constructor_keeps_the_stratified_sampling_settings():
    # Coverage: the stratified sampling settings stay constructor arguments
    model = make_model(stratify_column='cell_type', samples_per_class=100)
    model.train(**SMALL_TRAINING)
    assert model.is_trained


def test_train_takes_the_adversary_schedule_in_plan_kwargs(default_latent):
    # Bitwise on the CPU: the adversary schedule in plan_kwargs trains another model than the default
    assert not np.array_equal(trained_latent(plan_kwargs=ADVERSARY_SCHEDULE_PLAN_KWARGS), default_latent)


def printed_adversary_weights(model, capsys, **train_kwargs):
    """Return the adversary weights that the epoch lines of one train() call print, as text."""
    capsys.readouterr()
    model.train(**SMALL_TRAINING, **train_kwargs)
    return re.findall(r'ADV weight: ([0-9.]+)', capsys.readouterr().out)


def test_plain_call_after_an_adversary_schedule_uses_the_default_weight(capsys, tmp_path):
    # Each train() call starts from PIANO's adversary weight 0.5, also on a model loaded after a call with another one
    # (its saved settings hold that call's weight)
    model = make_model()
    schedule = {'plan_kwargs': {'min_adv_weight': 5.0, 'max_adv_weight': 5.0}}
    assert printed_adversary_weights(model, capsys, **schedule) == ['5.000000']
    assert printed_adversary_weights(model, capsys) == ['0.500000']
    printed_adversary_weights(model, capsys, **schedule)
    model.save(tmp_path / 'model')
    loaded = piano.model.PIANO.load(tmp_path / 'model', adata=make_adata())
    assert printed_adversary_weights(loaded, capsys) == ['0.500000']


@pytest.mark.parametrize('key', ['min_adv_weight', 'max_adv_weight', 'n_adv_annealing_epochs'])
def test_scvi_refuses_the_adversary_schedule_in_plan_kwargs(key):
    # Coverage: scVI's model has no adversary
    model = piano.model.SCVI(make_adata(), batch_key='batch', **SMALL_SETUP, **SMALL_NETWORK)
    with pytest.raises(NotImplementedError, match=key):
        model.train(**SMALL_TRAINING, plan_kwargs={key: 1})


def test_piano_exposes_only_the_supported_expression_method():
    assert not hasattr(piano.model.PIANO, 'get_normalized_expression')
    assert callable(piano.model.PIANO.get_counterfactuals)


def test_unsupported_plan_kwargs_key_raises_before_training():
    # A training plan setting of scvi-tools that PIANO's training has no counterpart for
    model = make_model()
    with pytest.raises(NotImplementedError, match='reduce_lr_on_plateau'):
        model.train(**SMALL_TRAINING, plan_kwargs={'reduce_lr_on_plateau': True})
    assert not model.is_trained


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def test_latent_representation_before_and_after_training():
    # The weights are drawn at construction, so the latent representation exists before training, and training changes
    # it
    model = make_model()
    before = np.asarray(model.get_latent_representation())
    model.train(**SMALL_TRAINING)
    after = np.asarray(model.get_latent_representation())

    for latent in (before, after):
        assert latent.shape == (N_CELLS, SMALL_NETWORK['n_latent'])
        assert np.isfinite(latent).all()
    assert not np.array_equal(before, after)


def test_get_counterfactuals_returns_counts_per_cell_per_gene():
    model = make_model()
    assert not hasattr(model, 'get_counterfactual')
    model.train(**SMALL_TRAINING)
    counts = np.asarray(model.get_counterfactuals())

    assert counts.shape == (N_CELLS, N_GENES)
    assert np.isfinite(counts).all()


def test_get_counterfactuals_accepts_a_label_generator():
    # The labels are read once, before the checks: a generator used up by a check would leave the encoder no labels
    model = make_model()
    np.testing.assert_array_equal(model.get_counterfactuals(covariates={'batch': (label for label in ['a', 'b'])}),
                                  model.get_counterfactuals(covariates={'batch': ['a', 'b']}))


def test_is_trained_and_history():
    # PIANO's training keeps no per-epoch history, so history stays None
    model = make_model()
    assert not model.is_trained
    model.train(**SMALL_TRAINING)

    assert model.is_trained
    assert model.history is None


def test_counterfactual_of_a_model_loaded_without_anndata_needs_one(tmp_path):
    adata = make_adata()
    model = make_model(adata)
    model.save(str(tmp_path / 'model'))
    loaded = piano.model.PIANO.load(str(tmp_path / 'model'), accelerator='cpu')

    with pytest.raises(ValueError, match='adata'):
        loaded.get_counterfactuals()
    assert np.asarray(loaded.get_counterfactuals(adata)).shape == (N_CELLS, N_GENES)


def test_training_without_checkpoint_dir_writes_no_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = make_model()
    model.train(**SMALL_TRAINING)
    model.get_latent_representation()

    assert list(tmp_path.iterdir()) == []


def test_anndata_is_unchanged_by_construction_training_and_inference():
    adata = make_adata()
    adata.obsm['X_pca'] = np.zeros((N_CELLS, 2))
    adata.uns['note'] = 'kept'
    original = copy.deepcopy(adata)

    model = make_model(adata, layer='counts', categorical_covariate_keys=['donor'])
    model.train(**SMALL_TRAINING)
    model.get_latent_representation()
    model.get_counterfactuals()

    pd.testing.assert_frame_equal(adata.obs, original.obs)
    pd.testing.assert_frame_equal(adata.var, original.var)
    np.testing.assert_array_equal(adata.X.toarray(), original.X.toarray())
    np.testing.assert_array_equal(adata.layers['counts'].toarray(), original.layers['counts'].toarray())
    assert list(adata.layers) == list(original.layers)
    assert list(adata.obsm) == list(original.obsm)
    assert list(adata.obsp) == list(original.obsp)
    assert list(adata.uns) == list(original.uns)


# ---------------------------------------------------------------------------
# Creation checks of sparse continuous covariates and parameterization
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU', 'CPU'])
def test_sparse_continuous_covariates_outside_sparse_cpu_raise_at_construction(memory_mode, monkeypatch):
    # Without a GPU, GPU modes fall back to CPU modes (SparseGPU to SparseCPU, which supports these covariates), so
    # pretend a GPU is present to test the GPU-mode rule on any node; the check comes before the network is built
    if memory_mode in ('GPU', 'SparseGPU'):
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

    # Earlier piano versions failed at the first batch: "mat1 and mat2 shapes cannot be multiplied"
    with pytest.raises(ValueError, match='only supported in SparseCPU memory mode'):
        make_model(memory_mode=memory_mode, sparse_continuous_covariate_keys=[('drug', 'dose')])


@pytest.mark.parametrize('parameterization', ['mu_theta', 'MU_THETA', None])
def test_unknown_parameterization_raises_at_construction(parameterization):
    # Earlier piano versions only warned and trained the ksi-psi model (None failed in .lower() with an
    # AttributeError)
    # The message names the setting and the value as passed
    with pytest.raises(ValueError, match=rf"parameterization .*{re.escape(repr(parameterization))}"):
        make_model(parameterization=parameterization)


@pytest.mark.parametrize('parameterization', ['ksi-psi', 'mu-theta', 'Mu-Theta', 'KSI-PSI'])
def test_known_parameterizations_are_accepted_in_any_case(parameterization):
    assert make_model(parameterization=parameterization).settings['parameterization'] == parameterization.lower()


# ---------------------------------------------------------------------------
# Training checks and warnings of PIANO's training
# ---------------------------------------------------------------------------
def test_zero_max_epochs_raise_before_training(tmp_path):
    model = make_model()
    with pytest.raises(ValueError, match='max_epochs must be at least 1, not 0'):
        model.train(**{**SMALL_TRAINING, 'max_epochs': 0}, checkpoint_dir=str(tmp_path / 'files'))
    assert not model.is_trained
    assert not (tmp_path / 'files').exists()


@pytest.mark.parametrize('settings', [
    {'adversarial': True, 'batch_key': 'batch'},
    {'adversarial': True, 'batch_key': None, 'categorical_covariate_keys': ['donor']},
    {'adversarial': False, 'batch_key': None},
], ids=['batch_key', 'categorical_covariate_keys', 'adversary_off_without_covariates'])
def test_no_adversary_warning_where_the_setting_has_an_effect(settings):
    # The adversary trains with categorical covariates, and adversarial=False needs none: neither is warned about
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = make_model(**settings)
        model.train(**SMALL_TRAINING)
    assert not [warning for warning in caught if 'adversarial=True has no effect' in str(warning.message)]


def test_a_new_model_has_no_split_or_history():
    # As SCVI's (test_scvi_model_class.py), before and after training: PIANO trains on all cells, keeping no split
    model = make_model()
    assert model.train_indices is None and model.validation_indices is None and model.history is None

    model.train(**SMALL_TRAINING)
    assert model.is_trained
    assert model.train_indices is None and model.validation_indices is None
