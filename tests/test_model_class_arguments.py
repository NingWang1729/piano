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

import math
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
    (make_scvi_model, 'n_epochs_kl_warmup', -1, 'must be at least 0', 'n_annealing_epochs'),
    (make_piano_model, 'n_epochs_kl_warmup', 1.5, 'must be an integer', 'n_annealing_epochs'),
    (make_scvi_model, 'max_kl_weight', -0.1, 'must be a finite number of at least 0', 'max_kld_weight'),
    (make_piano_model, 'min_kl_weight', '0.1', 'must be a finite number of at least 0', 'min_kld_weight'),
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


# ---------------------------------------------------------------------------
# Covariate keys: any one-dimensional list-like of column names, stored as a tuple of str; a bare str raises naming the
# list it should be
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('name, column', [
    ('categorical_covariate_keys', 'cell_type'), ('continuous_covariate_keys', 'depth'),
])
def test_covariate_keys_given_as_one_str_raise_naming_the_list(make_model, name, column):
    # Read as a sequence, 'depth' would be the columns 'd', 'e', 'p', 't', 'h'
    with pytest.raises(ValueError, match=rf"{name}.*\['{column}'\]"):
        make_model(**{name: column})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('name', ['categorical_covariate_keys', 'continuous_covariate_keys'])
def test_covariate_keys_that_are_not_column_names_raise(make_model, name):
    with pytest.raises(ValueError, match=rf'{name} must hold column names \(str\), not 1'):
        make_model(**{name: [1]})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('name, column', [
    ('categorical_covariate_keys', 'cell_type'), ('continuous_covariate_keys', 'depth'),
])
def test_covariate_keys_given_as_a_set_raise(make_model, name, column):
    # A set's order varies between runs, and the key order sets the encoding order
    with pytest.raises(ValueError, match=rf'{name} must be a list of column names'):
        make_model(**{name: {column}})


@pytest.mark.parametrize('keys', [
    'cell_type',  # a bare str
    ['cell_type', 'score'],  # one pair without its list: two str, not pairs
    [('cell_type', 1)],  # a pair whose value column is no name
    [('cell_type', 'score', 'depth')],  # not a pair
])
def test_sparse_continuous_covariate_keys_that_are_not_pairs_of_names_raise(keys):
    match = r'sparse_continuous_covariate_keys must be a list of \(category column, value column\) pairs'
    with pytest.raises(ValueError, match=match):
        make_piano_model(memory_mode='SparseCPU', sparse_continuous_covariate_keys=keys)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('name, column', [
    ('categorical_covariate_keys', 'cell_type'), ('continuous_covariate_keys', 'depth'),
])
def test_covariate_key_listed_twice_raises_naming_it(make_model, name, column):
    # Before, the column was taken twice
    with pytest.raises(ValueError, match=rf"{name}\b.*'{column}'"):
        make_model(**{name: [column, column]})


def test_batch_key_listed_twice_among_piano_covariates_raises():
    # batch_key listed once more is used once, with a warning; listed twice within the keys is a repetition
    with pytest.raises(ValueError, match="categorical_covariate_keys.*'batch'"):
        make_piano_model(categorical_covariate_keys=['batch', 'batch'])


def test_sparse_covariate_pair_listed_twice_raises_naming_it():
    with pytest.raises(ValueError, match=r"sparse_continuous_covariate_keys.*\('cell_type', 'score'\)"):
        make_piano_model(memory_mode='SparseCPU',
                         sparse_continuous_covariate_keys=[('cell_type', 'score'), ['cell_type', 'score']])


@pytest.mark.parametrize('entry_point', ['piano'])
@pytest.mark.parametrize('flags, message', [
    # --batch_key batch is given too: PIANO mode takes the batch key out of the list, which must not hide the repetition
    (['--categorical_covariate_keys', 'batch', 'batch'], "--categorical_covariate_keys.*'batch'"),
    (['--continuous_covariate_keys', 'depth', 'depth'], "--continuous_covariate_keys.*'depth'"),
])
def test_script_with_a_covariate_key_listed_twice_stops_before_reading_data(tmp_path, entry_point, flags, message):
    # The data file does not exist: the flag's usage error (exit code 2) comes before any data are read
    from test_cli_scvi_mode import cli_args, run_cli

    result = run_cli(entry_point, cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), *flags))
    assert result.returncode == 2
    assert re.search(message, result.stderr), result.stderr[-2000:]


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_column_given_as_both_kinds_of_covariate_raises_naming_it(make_model):
    # Before, 'depth' was encoded both as categories and as a continuous value
    with pytest.raises(ValueError, match=r"categorical_covariate_keys\b.*continuous_covariate_keys\b.*'depth'"):
        make_model(categorical_covariate_keys=['depth'], continuous_covariate_keys=['depth'])


@pytest.mark.parametrize('model_class', ['SCVI', 'PIANO'])
def test_batch_key_among_continuous_covariates_raises_naming_batch_key(model_class):
    with pytest.raises(ValueError, match=r"batch_key\b.*continuous_covariate_keys\b.*'depth'"):
        getattr(piano.model, model_class)(make_adata(), batch_key='depth', continuous_covariate_keys=['depth'],
                                          **SMALL_MODEL)


@pytest.mark.parametrize('model_class', ['SCVI', 'PIANO'])
def test_batch_key_that_is_no_str_raises_naming_it(model_class):
    with pytest.raises(ValueError, match=r'batch_key.*\b5\b'):
        getattr(piano.model, model_class)(make_adata(), batch_key=5, **SMALL_MODEL)


def test_sparse_value_column_among_categorical_covariates_raises_naming_it():
    with pytest.raises(ValueError, match=r"categorical_covariate_keys\b.*sparse_continuous_covariate_keys\b.*'score'"):
        make_piano_model(memory_mode='SparseCPU', categorical_covariate_keys=['score'],
                         sparse_continuous_covariate_keys=[('cell_type', 'score')])


@pytest.mark.parametrize('flags, message', [
    (['--categorical_covariate_keys', 'depth', '--continuous_covariate_keys', 'depth'],
     r"--categorical_covariate_keys\b.*--continuous_covariate_keys\b.*'depth'"),
    # cli_args gives --batch_key batch
    (['--continuous_covariate_keys', 'batch'], r"--batch_key\b.*--continuous_covariate_keys\b.*'batch'"),
])
def test_script_with_a_column_given_as_both_kinds_stops_before_reading_data(tmp_path, flags, message):
    # The data file does not exist: the flags' usage error (exit code 2) comes before any data are read
    from test_cli_scvi_mode import cli_args, run_cli

    result = run_cli('piano', cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), *flags))
    assert result.returncode == 2
    assert re.search(message, result.stderr), result.stderr[-2000:]


def test_covariate_keys_as_lists_or_tuples_train():
    # The cheap end-to-end check: keys as lists and as tuples are both taken
    model = make_piano_model(categorical_covariate_keys=('cell_type',), continuous_covariate_keys=['depth'],
                             memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('cell_type', 'score')])
    model.train(**SMALL_TRAINING)
    assert model.is_trained


@pytest.mark.parametrize('keys', [[['cell_type', 'score']], (('cell_type', 'score'),)])
def test_sparse_continuous_covariate_pairs_as_lists_or_tuples_read_back_as_tuples(keys):
    model = make_piano_model(memory_mode='SparseCPU', sparse_continuous_covariate_keys=keys)
    assert model.settings['sparse_continuous_covariate_keys'] == (('cell_type', 'score'),)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('make_keys', [pd.Index, np.array, list, tuple])
def test_covariate_keys_as_any_list_like_read_back_as_a_tuple_of_str_and_train(make_model, make_keys):
    # Any one-dimensional list-like of column names, e.g. adata.obs.columns[2:], is stored as the tuple of its keys,
    # each a builtin str (numpy's elements are numpy.str_). PIANO puts its batch_key first among them, which reads the
    # keys, and shows the batch as its first categorical covariate
    model = make_model(categorical_covariate_keys=make_keys(['cell_type']),
                       continuous_covariate_keys=make_keys(['depth', 'score']))
    batch = ('batch',) if make_model is make_piano_model else ()
    assert model.settings['categorical_covariate_keys'] == (*batch, 'cell_type')
    assert model.settings['continuous_covariate_keys'] == ('depth', 'score')
    for key in (*model.settings['categorical_covariate_keys'], *model.settings['continuous_covariate_keys']):
        assert type(key) is str
    model.train(**SMALL_TRAINING)
    assert model.is_trained


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('make_keys', [pd.Index, np.array])
def test_covariate_keys_as_an_index_or_array_must_be_columns(make_model, make_keys):
    # Converted keys are checked as given ones: a missing column raises naming it
    with pytest.raises(ValueError, match='no_such_column'):
        make_model(categorical_covariate_keys=make_keys(['cell_type', 'no_such_column']))


# ---------------------------------------------------------------------------
# True/false arguments must be True or False (numpy's bools are taken)
# ---------------------------------------------------------------------------
# Values that are no bool: a str that reads as false but is true, and the integers 0 and 1
NOT_BOOLS = ['False', 0, 1]


@pytest.mark.parametrize('value', NOT_BOOLS)
@pytest.mark.parametrize('make_model, name', [
    (make_scvi_model, 'exact'), (make_scvi_model, 'compile_model'), (make_scvi_model, 'deterministic'),
    (make_scvi_model, 'use_observed_lib_size'), (make_piano_model, 'adversarial'),
    (make_piano_model, 'compile_model'), (make_piano_model, 'deterministic'),
])
def test_model_class_argument_that_is_no_bool_raises(make_model, name, value):
    # Before, 'False' for exact trained exactly, and the str or integer was read by its truth value elsewhere
    with pytest.raises(ValueError, match=f'{name} must be True or False'):
        make_model(**{name: value})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_deterministic_none_is_still_taken_as_false(make_model):
    assert make_model(deterministic=None).settings['deterministic'] is False


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('value', NOT_BOOLS)
def test_early_stopping_that_is_no_bool_raises_before_training(make_model, value):
    assert_train_raises_before_training(make_model(), 'early_stopping must be True or False', early_stopping=value)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_numpy_bools_are_taken_as_bools(make_model):
    # Before, copy_adata, shuffle, drop_last and show_minibatch_progress refused numpy's bools
    model = make_model(deterministic=np.False_, compile_model=np.False_, copy_adata=np.False_)
    assert model.settings['deterministic'] is False
    assert model.settings['compile_model'] is False
    assert model.settings['copy_adata'] is False
    model.train(**SMALL_TRAINING, early_stopping=np.False_, shuffle=np.True_, drop_last=np.False_,
                show_minibatch_progress=np.False_)
    assert model.is_trained
    assert model.settings['early_stopping'] is False
    assert model.settings['shuffle'] is True
    assert model.settings['drop_last'] is False


@pytest.mark.parametrize('value', NOT_BOOLS)
@pytest.mark.parametrize('name', ['give_mean', 'return_dist'])
def test_latent_argument_that_is_no_bool_raises(name, value):
    with pytest.raises(ValueError, match=f'{name} must be True or False'):
        make_scvi_model().get_latent_representation(**{name: value})


@pytest.mark.parametrize('value', NOT_BOOLS)
@pytest.mark.parametrize('name', ['overwrite', 'save_anndata'])
def test_save_argument_that_is_no_bool_raises_and_writes_nothing(name, value, tmp_path):
    with pytest.raises(ValueError, match=f'{name} must be True or False'):
        make_scvi_model().save(tmp_path / 'model', **{name: value})
    assert not (tmp_path / 'model').exists()


@pytest.mark.parametrize('value', [*NOT_BOOLS, None])
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_enable_progress_bar_that_is_no_bool_raises_before_training(make_model, value):
    # Read by its truth value before, so 'False' showed the training output and None hid it
    assert_train_raises_before_training(make_model(), 'enable_progress_bar must be True or False',
                                        enable_progress_bar=value)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_enable_progress_bar_takes_numpy_bools(make_model, capsys):
    model = make_model()
    model.train(**SMALL_TRAINING, enable_progress_bar=np.True_)
    assert 'Epoch 1/1' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Integer arguments must be integers within their bounds (numpy's integers are taken)
# ---------------------------------------------------------------------------
# Values that are no int: a float (even a whole one), a str, and a bool (Python's or numpy's), which Python counts as
# an int
NOT_INTS = [2.0, 2.5, '2', True, np.True_]
# Integer constructor arguments of both classes, and of PIANO only (with what they need)
CONSTRUCTOR_INTS = ['n_hidden', 'n_layers', 'n_latent', 'random_seed', 'num_workers']
PIANO_CONSTRUCTOR_INTS = {'samples_per_class': {'stratify_column': 'cell_type'}}


@pytest.mark.parametrize('value', NOT_INTS)
@pytest.mark.parametrize('make_model, name, needed', [
    *[(make_model, name, {}) for make_model in MAKE_MODELS for name in CONSTRUCTOR_INTS],
    *[(make_piano_model, name, needed) for name, needed in PIANO_CONSTRUCTOR_INTS.items()],
])
def test_constructor_argument_that_is_no_int_raises(make_model, name, needed, value):
    # Before, a float was truncated or failed deep in torch
    with pytest.raises(ValueError, match=f'{name} must be an integer'):
        make_model(**needed, **{name: value})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('value', NOT_INTS)
@pytest.mark.parametrize('name', ['max_epochs', 'batch_size'])
def test_train_argument_that_is_no_int_raises_before_training(make_model, name, value):
    assert_train_raises_before_training(make_model(), f'{name} must be an integer', **{name: value})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('value', NOT_INTS)
def test_train_keyword_that_is_no_int_raises_before_training(make_model, value):
    for key in ('n_epochs_kl_warmup', 'n_annealing_epochs'):
        assert_train_raises_before_training(make_model(), f'{key} must be an integer', plan_kwargs={key: value})
    for key in ('early_stopping_patience', 'patience'):
        assert_train_raises_before_training(make_model(), f'{key} must be an integer', early_stopping=True,
                                            **{key: value})


@pytest.mark.parametrize('value, message', [(1.5, 'must be an integer'), (-1, 'must be at least 0')])
def test_piano_adversary_warm_up_that_is_no_count_raises_before_training(value, message):
    # n_adv_annealing_epochs is a plan_kwargs key of PIANO's, without an alias
    assert_train_raises_before_training(make_piano_model(), f'n_adv_annealing_epochs {message}',
                                        plan_kwargs={'n_adv_annealing_epochs': value})


@pytest.mark.parametrize('batch_size', [0, -1])
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_batch_size_below_one_raises_before_training(make_model, batch_size):
    # 0 divided by zero deep in training, and a negative value trained
    assert_train_raises_before_training(make_model(), 'batch_size must be at least 1', batch_size=batch_size)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('name', ['n_hidden', 'n_layers', 'n_latent'])
def test_network_size_below_one_raises(make_model, name):
    # n_layers=0 built one layer before
    with pytest.raises(ValueError, match=f'{name} must be at least 1'):
        make_model(**{name: 0})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('random_seed', [-1, 2**32])
def test_random_seed_outside_its_range_raises(make_model, random_seed):
    with pytest.raises(ValueError, match=r'random_seed must be an integer from 0 to 2\*\*32 - 1'):
        make_model(random_seed=random_seed)


@pytest.mark.parametrize('make_model, name, needed, minimum', [
    (make_scvi_model, 'num_workers', {}, 0), (make_piano_model, 'num_workers', {}, 0),
    (make_piano_model, 'samples_per_class', {'stratify_column': 'cell_type'}, 1),
])
def test_constructor_argument_below_its_minimum_raises(make_model, name, needed, minimum):
    with pytest.raises(ValueError, match=f'{name} must be at least {minimum}'):
        make_model(**needed, **{name: minimum - 1})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_negative_early_stopping_patience_raises_before_training(make_model):
    assert_train_raises_before_training(make_model(), 'early_stopping_patience must be at least 0',
                                        early_stopping=True, early_stopping_patience=-1)


@pytest.mark.parametrize('value, message', [(2.0, 'must be an integer'), (0, 'must be at least 1')])
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_model_class_n_latent_errors_name_n_latent(make_model, value, message):
    assert_error_names(lambda: make_model(n_latent=value), ValueError, f'n_latent {message}', 'latent_size')


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_both_names_of_a_setting_raise_the_type_error_whatever_their_values(make_model):
    # Coverage: a setting given by its field name and its alias raises the same TypeError, also for values its rule
    # refuses, so neither name is checked before the other
    with pytest.raises(TypeError, match=r'latent_size\b.*n_latent'):
        make_model(latent_size=0, n_latent=2.0)
    model = make_model()
    with pytest.raises(TypeError, match=r'n_annealing_epochs\b.*n_epochs_kl_warmup'):
        model.train(**SMALL_TRAINING, plan_kwargs={'n_annealing_epochs': -1, 'n_epochs_kl_warmup': 1.5})


@pytest.mark.parametrize('key, value, message, setting', [
    ('early_stopping_patience', -1, 'must be at least 0', 'patience'),
    ('early_stopping_patience', 1.5, 'must be an integer', 'patience'),
    ('early_stopping_min_delta', -1.0, 'must be a finite number of at least 0', 'min_delta'),
])
def test_model_class_early_stopping_errors_name_the_keyword(key, value, message, setting):
    model = make_scvi_model()
    assert_error_names(lambda: model.train(**SMALL_TRAINING, early_stopping=True, **{key: value}),
                       ValueError, f'{key} {message}', setting)
    assert not model.is_trained


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_numpy_integers_are_taken_as_ints(make_model):
    model = make_model(n_hidden=np.int64(16), random_seed=np.uint32(3), num_workers=np.int8(0))
    for name, value in (('n_hidden', 16), ('random_seed', 3), ('num_workers', 0)):
        assert type(model.settings[name]) is int and model.settings[name] == value, name
    model.train(**{**SMALL_TRAINING, 'batch_size': np.int32(64), 'max_epochs': np.int64(1)},
                plan_kwargs={'n_epochs_kl_warmup': np.int16(2)})
    assert model.is_trained
    assert type(model.settings['batch_size']) is int


# ---------------------------------------------------------------------------
# The command-line scripts pass their numbers to the model classes, so a bad one stops them before training
# ---------------------------------------------------------------------------
def assert_script_stops_before_training(tmp_path, entry_point, flags, message):
    """
    Assert that a script run with flags exits with an error matching message and writes no weights file.
    """
    from test_cli_scvi_mode import cli_args, run_cli, write_adata

    args = cli_args(tmp_path, write_adata(tmp_path), '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--compile_model', 'False', '--max_epochs', '1', *flags)
    result = run_cli(entry_point, args)
    assert result.returncode != 0
    assert re.search(message, result.stderr), result.stderr[-2000:]
    assert not list((tmp_path / 'outdir').rglob('*.pt'))


@pytest.mark.parametrize('entry_point', ['piano'])
def test_script_with_batch_size_zero_stops_before_training(tmp_path, entry_point):
    assert_script_stops_before_training(tmp_path, entry_point, ['--batch_size', '0'], 'batch_size must be at least 1')


@pytest.mark.parametrize('entry_point', ['piano'])
def test_script_with_a_negative_learning_rate_stops_before_training(tmp_path, entry_point):
    # The scripts pass --lr as plan_kwargs' lr, which the message names
    assert_script_stops_before_training(tmp_path, entry_point, ['--lr', '-1'], 'lr must be a finite number above 0')


@pytest.mark.parametrize('entry_point', ['piano'])
@pytest.mark.parametrize('flags, message', [
    (['--decoder_dropout_rate', '1'], r'--decoder_dropout_rate must be a number in \[0, 1\), not 1\.0'),
    (['--min_kld_weight', '-1'], '--min_kld_weight must be a finite number of at least 0'),
    (['--min_kl_weight', '-1'], '--min_kl_weight must be a finite number of at least 0'),
    (['--n_latent', '0'], '--n_latent must be at least 1'),
    (['--lr', 'nan'], '--lr must be a finite number above 0'),
])
def test_script_with_a_number_flag_out_of_range_stops_before_reading_data(tmp_path, entry_point, flags, message):
    # The data file does not exist: the flag's usage error (exit code 2) comes before any data are read
    from test_cli_scvi_mode import cli_args, run_cli

    result = run_cli(entry_point, cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), *flags))
    assert result.returncode == 2
    assert re.search(message, result.stderr), result.stderr[-2000:]


@pytest.mark.parametrize('entry_point', ['piano'])
def test_script_with_an_unknown_early_stopping_monitor_stops_before_reading_data(tmp_path, entry_point):
    # Coverage: argparse's choices already refuse it before any data are read
    from test_cli_scvi_mode import cli_args, run_cli

    flags = ['--early_stopping_monitor', 'bogus']
    result = run_cli(entry_point, cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), *flags))
    assert result.returncode == 2
    assert re.search(r"--early_stopping_monitor\b.*'bogus'", result.stderr), result.stderr[-2000:]


# ---------------------------------------------------------------------------
# Number arguments must be finite numbers within their bounds (ints and numpy's numbers are taken, stored as floats)
# ---------------------------------------------------------------------------
# Values that are no number: a str and a bool (Python's or numpy's)
NOT_NUMBERS = ['0.1', True, np.True_]
# Numbers that are not finite
NOT_FINITE = [math.nan, math.inf, -math.inf]
# The number keys of plan_kwargs in both classes
PLAN_NUMBERS = ['lr', 'weight_decay', 'min_kl_weight', 'max_kl_weight']

# The number arguments of both constructors; PIANO's decoder_dropout_rate is PIANO's only
CONSTRUCTOR_NUMBERS = ['dropout_rate', 'batchnorm_eps', 'batchnorm_momentum', 'epsilon']


@pytest.mark.parametrize('value', NOT_NUMBERS + NOT_FINITE)
@pytest.mark.parametrize('make_model, name', [
    *[(make_model, name) for make_model in MAKE_MODELS for name in CONSTRUCTOR_NUMBERS],
    (make_piano_model, 'decoder_dropout_rate'),
])
def test_constructor_argument_that_is_no_finite_number_raises(make_model, name, value):
    with pytest.raises(ValueError, match=f'{name} must be a (finite )?number'):
        make_model(**{name: value})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('value', NOT_NUMBERS + NOT_FINITE)
def test_train_number_that_is_no_finite_number_raises_before_training(make_model, value):
    adversary = ['min_adv_weight', 'max_adv_weight'] if make_model is make_piano_model else []
    for key in [*PLAN_NUMBERS, *adversary]:
        assert_train_raises_before_training(make_model(), f'{key} must be a (finite )?number', plan_kwargs={key: value})
    assert_train_raises_before_training(make_model(), 'early_stopping_min_delta must be a (finite )?number',
                                        early_stopping=True, early_stopping_min_delta=value)


@pytest.mark.parametrize('make_model, key, value, bound', [
    (make_scvi_model, 'lr', 0, 'a finite number above 0'), (make_piano_model, 'lr', -1e-3, 'a finite number above 0'),
    (make_scvi_model, 'weight_decay', -1e-6, 'a finite number of at least 0'),
    (make_piano_model, 'min_kl_weight', -0.1, 'a finite number of at least 0'),
])
def test_plan_kwargs_number_outside_its_range_raises_before_training(make_model, key, value, bound):
    assert_train_raises_before_training(make_model(), f'{key} must be {bound}', plan_kwargs={key: value})


@pytest.mark.parametrize('name', ['min_adv_weight', 'max_adv_weight'])
def test_negative_adversary_weight_raises_before_training(name):
    assert_train_raises_before_training(make_piano_model(), f'{name} must be a finite number of at least 0',
                                        plan_kwargs={name: -0.1})


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('name, value, bound', [
    ('batchnorm_eps', 0, 'a finite number above 0'), ('epsilon', -1e-5, 'a finite number above 0'),
    ('batchnorm_momentum', 1.1, r'a number in \[0, 1\]'),
])
def test_network_constant_outside_its_range_raises(make_model, name, value, bound):
    with pytest.raises(ValueError, match=f'{name} must be {bound}'):
        make_model(**{name: value})


@pytest.mark.parametrize('value', [-0.1, 1.0])
def test_decoder_dropout_rate_outside_zero_to_one_raises(value):
    # The settings took 1.0 before (PIANO's own check refused it); one rule now gives [0, 1) for both
    with pytest.raises(ValueError, match=r'decoder_dropout_rate must be a number in \[0, 1\)'):
        make_piano_model(decoder_dropout_rate=value)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('value', [-0.1, 1.0])
def test_dropout_rate_outside_zero_to_one_raises(make_model, value):
    # A rate of 1 drops every unit; it was taken before
    with pytest.raises(ValueError, match=r'dropout_rate must be a number in \[0, 1\)'):
        make_model(dropout_rate=value)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_numbers_are_stored_as_floats_and_train(make_model):
    model = make_model(dropout_rate=np.float32(0.25), batchnorm_eps=np.float64(1e-3), batchnorm_momentum=1)
    assert type(model.settings['dropout_rate']) is float and model.settings['dropout_rate'] == 0.25
    assert type(model.settings['batchnorm_momentum']) is float and model.settings['batchnorm_momentum'] == 1.0
    assert type(make_model(dropout_rate=0).settings['dropout_rate']) is float
    # Ints for number keys, and numpy numbers
    model.train(**SMALL_TRAINING, plan_kwargs={'lr': np.float64(1e-3), 'weight_decay': 0, 'max_kl_weight': 1},
                early_stopping=True, early_stopping_min_delta=0)
    assert model.is_trained
    # The settings view shows them by their field names
    for key in ('lr', 'weight_decay', 'max_kld_weight', 'min_delta'):
        assert type(model.settings[key]) is float, key


@pytest.mark.parametrize('call, message', [
    (lambda model: model.train(**SMALL_TRAINING, plan_kwargs={'n_annealing_epochs': -1}),
     'n_annealing_epochs must be at least 0'),
    (lambda model: model.train(**SMALL_TRAINING, plan_kwargs={'max_kld_weight': -0.1}),
     'max_kld_weight must be a finite number of at least 0'),
    (lambda model: model.train(**SMALL_TRAINING, early_stopping=True, patience=-1), 'patience must be at least 0'),
    (lambda model: model.train(**SMALL_TRAINING, early_stopping=True, min_delta=-1.0),
     'min_delta must be a finite number of at least 0'),
])
def test_train_errors_name_the_field_name_when_it_is_typed(call, message):
    # piano's names are the main ones; the aliases' errors name the alias (test_model_class_plan_kwargs_errors_...)
    model = make_scvi_model()
    with pytest.raises(ValueError, match=message):
        call(model)
    assert not model.is_trained


@pytest.mark.parametrize('name, value, message', [
    ('latent_size', 0, 'latent_size must be at least 1'), ('n_latent', 0, 'n_latent must be at least 1'),
])
def test_constructor_errors_name_the_name_typed(name, value, message):
    # SMALL_MODEL gives the size as n_latent, so it is left out here
    small = {key: setting for key, setting in SMALL_MODEL.items() if key != 'n_latent'}
    with pytest.raises(ValueError, match=message):
        piano.model.SCVI(make_adata(), batch_key='batch', **small, **{name: value})


# ---------------------------------------------------------------------------
# A minimum weight above its maximum warns once per call, naming both, and trains (the warm-up then lowers the weight)
# ---------------------------------------------------------------------------
def falling_weight_messages(record):
    """The texts among the warnings record that are about a minimum weight above its maximum."""
    return [str(warning.message) for warning in record if ' is above max_' in str(warning.message)]


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_minimum_kl_weight_above_its_maximum_warns_once_naming_its_keys_and_trains(make_model):
    model = make_model()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.train(**SMALL_TRAINING, plan_kwargs={'min_kl_weight': 0.8, 'max_kl_weight': 0.2})
    # One warning, though train() also changes the model's settings
    messages = falling_weight_messages(record)
    assert len(messages) == 1 and re.search(r'min_kl_weight=0\.8\b.*max_kl_weight=0\.2\b', messages[0]), messages
    assert model.is_trained


@pytest.mark.parametrize('plan_kwargs, shown', [
    ({'min_adv_weight': 0.8, 'max_adv_weight': 0.2}, r'min_adv_weight=0\.8\b.*max_adv_weight=0\.2\b'),
    # One key given meets the other's default (PIANO's adversary weight is 0.5 throughout)
    ({'max_adv_weight': 0.2}, r'min_adv_weight=0\.5 \(the default\).*max_adv_weight=0\.2\b'),
])
def test_minimum_adversary_weight_above_its_maximum_warns_once_and_trains(plan_kwargs, shown):
    model = make_piano_model()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.train(**SMALL_TRAINING, plan_kwargs=plan_kwargs)
    messages = falling_weight_messages(record)
    assert len(messages) == 1 and re.search(shown, messages[0]), messages
    assert model.is_trained


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_minimum_weight_above_the_default_maximum_warns_naming_the_default(make_model):
    # Each call starts from the class's defaults, so one key given meets the other's default (1.0 for the KL weight)
    model = make_model()
    # The key given is named as typed; the default by its field name
    with pytest.warns(UserWarning, match=r'min_kl_weight=1\.5\b.*max_kld_weight=1\.0 \(the default\)'):
        model.train(**SMALL_TRAINING, plan_kwargs={'min_kl_weight': 1.5})
    assert model.is_trained


def test_minimum_weight_warning_names_each_key_as_typed():
    model = make_scvi_model()
    with pytest.warns(UserWarning, match=r'min_kld_weight=0\.8\b.*max_kl_weight=0\.2\b'):
        model.train(**SMALL_TRAINING, plan_kwargs={'min_kld_weight': 0.8, 'max_kl_weight': 0.2})


def test_minimum_weight_at_its_maximum_does_not_warn():
    model = make_scvi_model()
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*min_kl_weight')
        model.train(**SMALL_TRAINING, plan_kwargs={'min_kl_weight': 0.5, 'max_kl_weight': 0.5})
    assert model.is_trained


def test_script_with_a_minimum_weight_above_its_maximum_warns_once_and_trains(tmp_path):
    from test_cli_scvi_mode import cli_args, run_cli, without_rapids_env, write_adata

    args = cli_args(tmp_path, write_adata(tmp_path), '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--compile_model', 'False', '--max_epochs', '1', '--batch_size', '64', '--min_adv_weight', '0.9',
                    '--max_adv_weight', '0.1')
    # Without rapids_singlecell, whose neighbors need a GPU, the script runs to the end on the CPU
    result = run_cli('piano', args, env=without_rapids_env(tmp_path))
    assert result.returncode == 0, result.stderr[-2000:]
    # Counted once, matching the names and values rather than the wording
    shown = re.findall(r'min_adv_weight=0\.9\b.*max_adv_weight=0\.1\b', result.stderr)
    assert len(shown) == 1, result.stderr[-2000:]


def test_minimum_weight_above_its_maximum_does_not_warn_on_a_call_that_raises():
    model = make_scvi_model()
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*min_kl_weight')
        with pytest.raises(ValueError, match='batch_size must be at least 1'):
            model.train(**{**SMALL_TRAINING, 'batch_size': 0}, plan_kwargs={'min_kl_weight': 0.8, 'max_kl_weight': 0.2})


# ---------------------------------------------------------------------------
# gene_likelihood: 'nb' or 'zinb' in any case; other values raise naming gene_likelihood and both distributions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model, gene_likelihood', [(make_piano_model, 'NB'), (make_scvi_model, 'Zinb')])
def test_gene_likelihood_in_any_case_trains_and_reads_back_in_lowercase(make_model, gene_likelihood):
    model = make_model(gene_likelihood=gene_likelihood)
    # The settings view shows it by its field name
    assert model.settings['distribution'] == gene_likelihood.lower()
    model.train(**SMALL_TRAINING)
    assert model.is_trained


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('gene_likelihood', ['Poisson', 'NORMAL'])
def test_other_gene_likelihoods_raise_not_implemented_naming_the_distributions(make_model, gene_likelihood):
    # scvi-tools' other likelihoods, which piano may support later
    with pytest.raises(NotImplementedError, match=r"gene_likelihood.*'nb'.*'zinb'"):
        make_model(gene_likelihood=gene_likelihood)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('gene_likelihood', ['bogus', 5])
def test_unknown_gene_likelihood_errors_name_gene_likelihood(make_model, gene_likelihood):
    # Before: a NotImplementedError naming no fix (PIANO), or an AttributeError for a value that is no str. None is
    # the class's default
    assert_error_names(lambda: make_model(gene_likelihood=gene_likelihood), ValueError,
                       r"gene_likelihood must be 'nb' or 'zinb'", 'distribution')


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_unknown_distribution_error_names_distribution(make_model):
    with pytest.raises(ValueError, match=r"distribution\b.*'bogus'"):
        make_model(distribution='bogus')


# ---------------------------------------------------------------------------
# accelerator in any case, in train() and load(): every device rule sees its lowercase spelling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_cpu_accelerator_in_capitals_trains_on_the_cpu(make_model):
    model = make_model()
    model.train(**{**SMALL_TRAINING, 'accelerator': 'CPU'})
    assert model.is_trained and model.device.type == 'cpu'


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_cpu_accelerator_in_capitals_refuses_a_gpu_memory_mode(make_model):
    # As accelerator='cpu' does; before, 'CPU' raised NotImplementedError
    with warnings.catch_warnings():
        # Without a GPU, building in a GPU memory mode warns that it falls back
        warnings.simplefilter('ignore')
        model = make_model(memory_mode='GPU')
    assert_train_raises_before_training(model, r"memory_mode='GPU' holds the data on a GPU, but accelerator='cpu'",
                                        accelerator='CPU')


@NO_GPU
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_auto_accelerator_in_capitals_takes_the_cpu_with_a_warning(make_model):
    model = make_model()
    with pytest.warns(UserWarning, match='No CUDA GPU is available'):
        model.train(**{**SMALL_TRAINING, 'accelerator': 'AUTO'})
    assert model.is_trained


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_gpu_accelerator_in_capitals_trains_on_the_gpu(make_model):
    model = make_model(deterministic=False)
    model.train(**{**SMALL_TRAINING, 'accelerator': 'GPU'})
    assert model.is_trained and model.device.type == 'cuda'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_auto_accelerator_in_capitals_keeps_the_chosen_device(make_model):
    # 'AUTO' chooses no device, as 'auto' does, so the call trains on the CPU an earlier call chose
    model = make_model(deterministic=False)
    model.train(**{**SMALL_TRAINING, 'accelerator': 'cpu'})
    model.train(**{**SMALL_TRAINING, 'accelerator': 'AUTO'})
    assert model.device.type == 'cpu'


def test_load_takes_the_accelerator_in_any_case(tmp_path):
    model = make_scvi_model()
    model.save(tmp_path / 'model')
    loaded = piano.model.SCVI.load(tmp_path / 'model', adata=make_adata(), accelerator='CPU')
    assert loaded.device.type == 'cpu'
    np.testing.assert_array_equal(loaded.get_latent_representation(), model.get_latent_representation())


# ---------------------------------------------------------------------------
# checkpoint_dir: '~' is the home folder; the empty str raises naming None
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_empty_checkpoint_dir_raises_before_training_naming_none(make_model):
    # Before, '' wrote the files into the working folder
    assert_train_raises_before_training(make_model(), r'checkpoint_dir must be a folder or None', checkpoint_dir='')
    model = make_model()
    assert_error_names(lambda: model.train(**SMALL_TRAINING, checkpoint_dir=''), ValueError, 'checkpoint_dir must be',
                       'outdir')


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_checkpoint_dir_that_is_no_folder_raises_before_training(make_model):
    assert_train_raises_before_training(make_model(), r'checkpoint_dir must be a folder', checkpoint_dir=5)


@pytest.mark.parametrize('make_model', MAKE_MODELS)
def test_checkpoint_dir_under_home_is_expanded(make_model, tmp_path, monkeypatch):
    home, work = tmp_path / 'home', tmp_path / 'work'
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.chdir(work)
    make_model().train(**SMALL_TRAINING, checkpoint_dir='~/results')
    assert (home / 'results' / 'model_last.pt').is_file()
    assert not (work / '~').exists()


# ---------------------------------------------------------------------------
# Inference minibatches: an integer of at least 1, or None for the mode's default
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('make_model', MAKE_MODELS)
@pytest.mark.parametrize('batch_size, message', [
    (0, 'batch_size must be at least 1'), (-1, 'batch_size must be at least 1'),
    (2.0, 'batch_size must be an integer'), ('64', 'batch_size must be an integer'),
])
def test_latent_batch_size_that_is_no_positive_integer_raises(make_model, batch_size, message):
    # 0 looped or failed deep in torch before
    with pytest.raises(ValueError, match=message):
        make_model().get_latent_representation(batch_size=batch_size)


# np.int64: a numpy integer, which torch's split refused before
@pytest.mark.parametrize('batch_size', [None, 1, np.int64(50)])
def test_latent_batch_size_takes_none_and_positive_integers(batch_size):
    latent = make_scvi_model().get_latent_representation(batch_size=batch_size)
    assert latent.shape == (N_CELLS, LATENT_SIZE)


@pytest.mark.parametrize('batch_size, message', [
    (0, 'batch_size must be at least 1'), (2.0, 'batch_size must be an integer'),
])
def test_counterfactual_batch_size_that_is_no_positive_integer_raises(batch_size, message):
    with pytest.raises(ValueError, match=message):
        make_piano_model().get_counterfactual(batch_size=batch_size)


def test_counterfactual_batch_size_none_gives_the_default_counts():
    # None means the mode's default inference minibatch size, as in get_latent_representation
    model = make_piano_model()
    np.testing.assert_array_equal(model.get_counterfactual(batch_size=None), model.get_counterfactual())
