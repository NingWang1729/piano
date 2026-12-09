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

# Tests of the data, network and loader settings the model classes take: copy_adata and the network's constants
# (batchnorm_eps, batchnorm_momentum, epsilon, each mode's own by default) in both constructors, and train()'s shuffle
# and drop_last. Each reaches training, is checked, shows in the settings view and survives save and load; the
# defaults train as before.

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 72
N_GENES = 12
# Small explicit settings, CPU and uncompiled, so the tests run in seconds
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
TRAINING = {'max_epochs': 1, 'batch_size': 16, 'accelerator': 'cpu'}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}
# Each mode's network constants by default (scVI's are scvi-tools'), and values that are neither mode's
DEFAULT_CONSTANTS = {
    'SCVI': {'batchnorm_eps': 1e-3, 'batchnorm_momentum': 0.01, 'epsilon': 1e-4},
    'PIANO': {'batchnorm_eps': 1e-5, 'batchnorm_momentum': 0.1, 'epsilon': 1e-5},
}
OTHER_CONSTANTS = {'batchnorm_eps': 1e-2, 'batchnorm_momentum': 0.3, 'epsilon': 1e-3}


def make_adata(n_cells=N_CELLS, seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': np.resize(['a', 'b'], n_cells), 'cell_type': np.resize(['x', 'y', 'z'], n_cells)},
                       index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(name, adata=None, **kwargs):
    return CLASSES[name](make_adata() if adata is None else adata, batch_key='batch', **{**SMALL, **kwargs})


def trained_weights(model):
    return {key: value.clone() for key, value in model.module.state_dict().items()}


def trained_latent(model):
    model.train(**TRAINING)
    return model.get_latent_representation()


def network_constants(model):
    """The constants the model's network uses: its batch normalization's eps and momentum, and its epsilon."""
    batch_norms = [module for module in model.module.modules() if isinstance(module, torch.nn.BatchNorm1d)]
    assert batch_norms
    eps, momentum = {norm.eps for norm in batch_norms}, {norm.momentum for norm in batch_norms}
    assert len(eps) == len(momentum) == 1
    # PIANO's floor of the posterior's standard deviation, or scVI's addition to the posterior variance
    epsilon = model.module.var_eps if isinstance(model, piano.model.SCVI) else model.module.epsilon
    return {'batchnorm_eps': eps.pop(), 'batchnorm_momentum': momentum.pop(), 'epsilon': epsilon}


def shown_constants(model):
    return {name: model.settings[name] for name in OTHER_CONSTANTS}


# ---------------------------------------------------------------------------
# copy_adata: False (default) shares the caller's counts; True gives the model its own copy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
def test_copy_adata_keeps_later_edits_of_the_counts_out_of_training(name):
    # train() reads the counts the model was built with: an in-place edit of the caller's counts after construction
    # reaches training only when they are shared. End to end: each model trains and gives latents
    def edit(adata):
        adata.X.data[:] = adata.X.data * 3

    edited = make_adata()
    edit(edited)
    expected = {True: trained_latent(make_model(name)), False: trained_latent(make_model(name, edited))}
    assert not np.array_equal(expected[True], expected[False])

    for copy_adata in (False, True):
        adata = make_adata()
        model = make_model(name, adata, copy_adata=copy_adata)
        edit(adata)
        np.testing.assert_array_equal(trained_latent(model), expected[copy_adata])


@pytest.mark.parametrize('name', list(CLASSES))
def test_copy_adata_warns_that_backed_mode_has_nothing_to_copy(name, tmp_path):
    make_adata().write_h5ad(tmp_path / 'adata.h5ad')
    with pytest.warns(UserWarning, match="copy_adata=True has no effect with memory_mode='backed'"):
        make_model(name, ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r'), copy_adata=True, memory_mode='backed')

    # Without copy_adata there is nothing to warn about
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(name, ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r'), memory_mode='backed')
    assert not [warning for warning in record if 'copy_adata' in str(warning.message)]


# ---------------------------------------------------------------------------
# The network's constants: each mode's own by default, and other values reach the network
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
def test_network_constants_default_to_the_modes_own(name):
    model = make_model(name)
    assert network_constants(model) == DEFAULT_CONSTANTS[name]
    assert shown_constants(model) == DEFAULT_CONSTANTS[name]


@pytest.mark.parametrize('name', list(CLASSES))
def test_explicit_default_network_constants_train_as_the_defaults(name):
    np.testing.assert_array_equal(trained_latent(make_model(name, **DEFAULT_CONSTANTS[name])),
                                  trained_latent(make_model(name)))


@pytest.mark.parametrize('exact', [False, True], ids=['fast', 'exact'])
@pytest.mark.parametrize('name', list(CLASSES))
def test_other_network_constants_reach_the_network(name, exact):
    # exact=True takes them too (no longer scvi-tools' network); PIANO has no exact mode
    if exact and name == 'PIANO':
        pytest.skip('PIANO has no exact mode')
    kwargs = {'exact': True, 'matmul_precision': 'highest'} if exact else {}
    model = make_model(name, **OTHER_CONSTANTS, **kwargs)
    assert network_constants(model) == OTHER_CONSTANTS
    assert shown_constants(model) == OTHER_CONSTANTS

    # End to end, with other results than the defaults'
    latent = trained_latent(model)
    assert np.isfinite(latent).all()
    assert not np.array_equal(latent, trained_latent(make_model(name, **kwargs)))


@pytest.mark.parametrize('scalar_type', [float, np.float32], ids=['float', 'numpy'])
@pytest.mark.parametrize('name', list(CLASSES))
def test_network_constants_are_kept_by_save_and_load(name, scalar_type, tmp_path):
    # numpy scalars are stored as Python floats, which the weights-only save can hold (the values are exact in float32)
    constants = {'batchnorm_eps': 0.0078125, 'batchnorm_momentum': 0.25, 'epsilon': 0.0009765625}
    model = make_model(name, **{setting: scalar_type(value) for setting, value in constants.items()})
    latent = trained_latent(model)
    model.save(tmp_path / 'model')
    loaded = CLASSES[name].load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')

    assert shown_constants(loaded) == constants
    assert all(type(value) is float for value in shown_constants(loaded).values())
    assert network_constants(loaded) == constants
    np.testing.assert_array_equal(loaded.get_latent_representation(), latent)


@pytest.mark.parametrize('name', list(CLASSES))
def test_default_network_constants_are_kept_by_save_and_load(name, tmp_path):
    # A save stores the mode's own values, which the loaded network uses
    model = make_model(name)
    model.save(tmp_path / 'model')
    loaded = CLASSES[name].load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')
    assert network_constants(loaded) == shown_constants(loaded) == DEFAULT_CONSTANTS[name]


# ---------------------------------------------------------------------------
# train(shuffle, drop_last): each call's loader
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
def test_shuffle_false_trains_in_the_cells_order(name):
    # Without shuffling, two models from the same seed train alike, and unlike a shuffled model
    weights = {}
    for label, shuffle in (('first', False), ('second', False), ('shuffled', True)):
        model = make_model(name)
        model.train(**TRAINING, shuffle=shuffle)
        weights[label] = trained_weights(model)

    assert all(torch.equal(weights['first'][key], weights['second'][key]) for key in weights['first'])
    assert not all(torch.equal(weights['first'][key], weights['shuffled'][key]) for key in weights['first'])


def test_exact_scvi_refuses_shuffle_false():
    model = make_model('SCVI', exact=True, matmul_precision='highest')
    with pytest.raises(ValueError, match='leave shuffle=True'):
        model.train(**TRAINING, shuffle=False)


def test_shuffle_false_with_stratified_sampling_raises_before_training():
    # Every epoch would draw the same first cells of each class
    model = make_model('PIANO', stratify_column='cell_type', samples_per_class=20)
    with pytest.raises(ValueError, match='shuffle=False with samples_per_class=20.*leave shuffle=True'):
        model.train(**TRAINING, shuffle=False)
    assert not model.is_trained

    model.train(**TRAINING)
    assert model.is_trained


def test_piano_drop_last_false_trains_on_fewer_cells_than_a_minibatch():
    # PIANO drops an epoch's last incomplete minibatch by default, so 12 cells give no minibatch of 16
    adata = make_adata(n_cells=12)
    with pytest.raises(ValueError, match='drop_last=False'):
        make_model('PIANO', adata).train(**TRAINING)

    model = make_model('PIANO', adata)
    model.train(**TRAINING, drop_last=False)
    assert model.is_trained


@pytest.mark.parametrize('n_cells, kwargs', [(17, {}), (N_CELLS, {'stratify_column': 'cell_type',
                                                                   'samples_per_class': 11})],
                         ids=['all_cells', 'stratified'])
def test_piano_last_minibatch_of_one_cell_raises_before_training(n_cells, kwargs):
    # Batch normalization cannot train on 1 cell: 17 cells, or 3 classes x 11 cells drawn, leave 1 after minibatches
    # of 16
    model = make_model('PIANO', make_adata(n_cells=n_cells), **kwargs)
    with pytest.raises(ValueError, match='holds 1 cell.*leave drop_last at None or True'):
        model.train(**TRAINING, drop_last=False)
    assert not model.is_trained

    # Dropping the last minibatch trains
    model.train(**TRAINING)
    assert model.is_trained


@pytest.mark.parametrize('exact', [False, True])
def test_scvi_drop_last_true_drops_the_last_training_minibatch(exact):
    # scVI keeps the last minibatch by default; with drop_last=True, 72 cells x 0.5 = 36 training cells give two
    # minibatches of 16, so a batch_size of 40 leaves none
    kwargs = {'exact': True, 'matmul_precision': 'highest'} if exact else {}
    model = make_model('SCVI', **kwargs)
    model.train(**{**TRAINING, 'batch_size': 40}, train_size=0.5)
    with pytest.raises(ValueError, match='drop_last=True'):
        model.train(**{**TRAINING, 'batch_size': 40}, train_size=0.5, drop_last=True)
    model.train(**TRAINING, train_size=0.5, drop_last=True)
    assert model.settings['drop_last'] is True


@pytest.mark.parametrize('name', list(CLASSES))
def test_each_train_call_starts_from_the_loader_defaults(name):
    model = make_model(name)
    model.train(**TRAINING, shuffle=False, drop_last=False)
    assert (model.settings['shuffle'], model.settings['drop_last']) == (False, False)

    model.train(**TRAINING)
    assert (model.settings['shuffle'], model.settings['drop_last']) == (True, name == 'PIANO')


# ---------------------------------------------------------------------------
# Value checks: bools for the switches, numbers in their range (or None) for the network's constants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
@pytest.mark.parametrize('value', ['True', 1, None])
def test_copy_adata_takes_only_a_bool(name, value):
    with pytest.raises(ValueError, match='copy_adata must be True or False'):
        make_model(name, copy_adata=value)


@pytest.mark.parametrize('name', list(CLASSES))
@pytest.mark.parametrize('setting, value', [
    ('batchnorm_eps', 0), ('batchnorm_eps', -1e-5), ('batchnorm_eps', True), ('batchnorm_eps', 'small'),
    ('batchnorm_eps', float('nan')), ('batchnorm_eps', float('inf')),
    ('batchnorm_momentum', -0.1), ('batchnorm_momentum', 1.5), ('batchnorm_momentum', True),
    ('batchnorm_momentum', '0.1'), ('epsilon', 0.0), ('epsilon', -1.0), ('epsilon', float('nan')),
])
def test_network_constants_take_only_numbers_in_their_range(name, setting, value):
    with pytest.raises(ValueError, match=setting):
        make_model(name, **{setting: value})


@pytest.mark.parametrize('name', list(CLASSES))
@pytest.mark.parametrize('setting, value', [('shuffle', 'False'), ('shuffle', None), ('drop_last', 'True'),
                                            ('drop_last', 0)])
def test_loader_settings_take_only_a_bool(name, setting, value):
    model = make_model(name)
    with pytest.raises(ValueError, match=f'{setting} must be'):
        model.train(**TRAINING, **{setting: value})
    assert not model.is_trained


# ---------------------------------------------------------------------------
# The settings view and save/load
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
def test_the_settings_show_the_given_values(name, tmp_path):
    model = make_model(name, copy_adata=True, **OTHER_CONSTANTS)
    model.train(**TRAINING, shuffle=False, drop_last=True)
    expected = {'copy_adata': True, **OTHER_CONSTANTS, 'shuffle': False, 'drop_last': True}
    assert {setting: model.settings[setting] for setting in expected} == expected

    model.save(tmp_path / 'model')
    loaded = CLASSES[name].load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')
    assert dict(loaded.settings) == dict(model.settings)
