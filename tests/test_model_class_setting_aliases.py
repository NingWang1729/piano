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

# Tests of the model classes' setting names: the constructors, plan_kwargs and train() take each setting by its field
# name (latent_size, distribution, max_kld_weight, min_kld_weight, n_annealing_epochs, PIANO's n_adv_annealing_epochs,
# patience, min_delta), and scvi-tools' names stay accepted as aliases. Both names for one setting raise a TypeError
# naming the fix. The adversary's warm-up has no alias (scvi-tools has no adversary). Keys a dict of train() does not
# take, and train() keywords it does not take, raise NotImplementedError naming the key and the keys it takes.

import inspect

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 72
N_GENES = 12
# Small explicit settings, CPU and uncompiled, so the tests run in seconds (latent size given per test)
SMALL = {'n_hidden': 8, 'n_layers': 1, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
TRAINING = {'max_epochs': 2, 'batch_size': 16, 'accelerator': 'cpu'}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}
# Each setting's scvi-tools alias, by where it is given, with a value other than the default (the distribution's
# per class, in OTHER_DISTRIBUTION)
CONSTRUCTOR_ALIASES = {'latent_size': ('n_latent', 3), 'distribution': ('gene_likelihood', None)}
OTHER_DISTRIBUTION = {'SCVI': 'nb', 'PIANO': 'zinb'}
PLAN_KWARGS_ALIASES = {'max_kld_weight': ('max_kl_weight', 0.5), 'min_kld_weight': ('min_kl_weight', 0.25),
                       'n_annealing_epochs': ('n_epochs_kl_warmup', 3)}
TRAIN_ALIASES = {'patience': ('early_stopping_patience', 7), 'min_delta': ('early_stopping_min_delta', 0.5)}


def make_adata(n_cells=N_CELLS, seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': np.resize(['a', 'b'], n_cells)}, index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(name, adata=None, **kwargs):
    return CLASSES[name](make_adata() if adata is None else adata, batch_key='batch', **{**SMALL, **kwargs})


def other_value(name, setting):
    """A value of a constructor setting other than the class's default."""
    return OTHER_DISTRIBUTION[name] if setting == 'distribution' else CONSTRUCTOR_ALIASES[setting][1]


def outcome(call):
    """What call() gives: ('accepted', its result) or ('raised', the error's type and message)."""
    try:
        return 'accepted', call()
    except Exception as error:
        return 'raised', (type(error), str(error))


def named_by_field(result, alias, setting):
    """
    An outcome with alias renamed to setting in its error message, which names the argument as given (a message that
    names both stays as it is).
    """
    kind, value = result
    error_type, message = value if kind == 'raised' else (None, '')
    # The setting's name may be part of the alias (patience in early_stopping_patience), so it is looked for elsewhere
    if kind == 'accepted' or setting in message.replace(alias, ''):
        return result
    return kind, (error_type, message.replace(alias, setting))


# ---------------------------------------------------------------------------
# The constructors: latent_size and distribution, with n_latent and gene_likelihood as aliases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
def test_constructors_take_the_field_names(name):
    model = make_model(name, latent_size=3, distribution=OTHER_DISTRIBUTION[name])

    assert (model.settings['latent_size'], model.settings['distribution']) == (3, OTHER_DISTRIBUTION[name])
    # End to end: the network has the given latent size
    model.train(**TRAINING)
    assert model.get_latent_representation().shape == (N_CELLS, 3)


@pytest.mark.parametrize('setting', list(CONSTRUCTOR_ALIASES))
@pytest.mark.parametrize('name', list(CLASSES))
def test_constructor_aliases_build_the_same_model(name, setting):
    alias, value = CONSTRUCTOR_ALIASES[setting][0], other_value(name, setting)
    by_field_name = make_model(name, **{setting: value})
    by_alias = make_model(name, **{alias: value})

    assert dict(by_alias.settings) == dict(by_field_name.settings)
    assert by_alias.settings[setting] == value
    np.testing.assert_array_equal(by_alias.get_latent_representation(), by_field_name.get_latent_representation())


@pytest.mark.parametrize('name', list(CLASSES))
def test_constructor_defaults_are_the_classes(name):
    model = make_model(name)

    assert model.settings['latent_size'] == 32
    assert model.settings['distribution'] == ('zinb' if name == 'SCVI' else 'nb')


@pytest.mark.parametrize('setting', list(CONSTRUCTOR_ALIASES))
@pytest.mark.parametrize('name', list(CLASSES))
def test_constructor_refuses_a_setting_and_its_alias(name, setting):
    alias, value = CONSTRUCTOR_ALIASES[setting][0], other_value(name, setting)
    # Also with equal values: one name per setting
    with pytest.raises(TypeError, match=f"pass {setting} or its alias {alias}, not both"):
        make_model(name, **{setting: value, alias: value})


@pytest.mark.parametrize('value', ['poisson', 'zip'])
@pytest.mark.parametrize('name', list(CLASSES))
def test_unsupported_distributions_raise_alike_by_either_name(name, value):
    # The same error, which names the argument as given
    by_field_name = outcome(lambda: make_model(name, distribution=value))
    by_alias = outcome(lambda: make_model(name, gene_likelihood=value))
    assert by_field_name[0] == 'raised'
    assert named_by_field(by_alias, 'gene_likelihood', 'distribution') == by_field_name


# Values each name of a setting is given, valid and invalid, None included
CONSTRUCTOR_INPUTS = {'latent_size': [None, 3, 0, -1, 2.5, '3', True], 'distribution': [None, 'nb', 'zinb', 'zip', 3]}


@pytest.mark.parametrize('setting, value', [(setting, value) for setting, values in CONSTRUCTOR_INPUTS.items()
                                            for value in values])
@pytest.mark.parametrize('name', list(CLASSES))
def test_constructor_aliases_take_exactly_the_field_names_inputs(name, setting, value):
    # The alias accepts what the field name accepts, None included, with the same settings, and refuses the rest with
    # the same error (naming the argument as given)
    alias = CONSTRUCTOR_ALIASES[setting][0]
    by_field_name = outcome(lambda: dict(make_model(name, **{setting: value}).settings))
    by_alias = outcome(lambda: dict(make_model(name, **{alias: value}).settings))

    assert named_by_field(by_alias, alias, setting) == by_field_name


# ---------------------------------------------------------------------------
# train(): plan_kwargs' max_kld_weight, min_kld_weight and n_annealing_epochs, and train()'s patience and min_delta,
# with scvi-tools' plan and trainer keywords as aliases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
def test_train_takes_the_field_names(name):
    model = make_model(name, latent_size=4)
    plan_kwargs = {setting: value for setting, (_, value) in PLAN_KWARGS_ALIASES.items()}
    model.train(**TRAINING, plan_kwargs=plan_kwargs, patience=7, min_delta=0.5)

    assert {setting: model.settings[setting] for setting in plan_kwargs} == plan_kwargs
    assert (model.settings['patience'], model.settings['min_delta']) == (7, 0.5)


@pytest.mark.parametrize('name', list(CLASSES))
def test_train_aliases_give_the_same_settings(name):
    by_field_name, by_alias = make_model(name, latent_size=4), make_model(name, latent_size=4)
    by_field_name.train(**TRAINING, plan_kwargs={setting: value for setting, (_, value) in PLAN_KWARGS_ALIASES.items()},
                        **{setting: value for setting, (_, value) in TRAIN_ALIASES.items()})
    by_alias.train(**TRAINING, plan_kwargs={alias: value for alias, value in PLAN_KWARGS_ALIASES.values()},
                   **{alias: value for alias, value in TRAIN_ALIASES.values()})

    assert dict(by_alias.settings) == dict(by_field_name.settings)
    np.testing.assert_array_equal(by_alias.get_latent_representation(), by_field_name.get_latent_representation())


@pytest.mark.parametrize('setting', list(PLAN_KWARGS_ALIASES))
def test_plan_kwargs_refuse_a_setting_and_its_alias(setting):
    alias, value = PLAN_KWARGS_ALIASES[setting]
    model = make_model('SCVI', latent_size=4)
    with pytest.raises(TypeError, match=f"pass {setting} or its alias {alias}, not both"):
        model.train(**TRAINING, plan_kwargs={setting: value, alias: value})


@pytest.mark.parametrize('setting', list(TRAIN_ALIASES))
def test_train_refuses_a_setting_and_its_alias(setting):
    alias, value = TRAIN_ALIASES[setting]
    model = make_model('SCVI', latent_size=4)
    with pytest.raises(TypeError, match=f"pass {setting} or its alias {alias}, not both"):
        model.train(**TRAINING, **{setting: value, alias: value})


@pytest.mark.parametrize('kwargs, message', [
    ({'plan_kwargs': {'lr': None, 'unknown': 1}}, "plan_kwargs 'unknown'"),
    ({'plan_kwargs': {'max_kld_weight': 1, 'max_kl_weight': 1, 'lr': None}}, "plan_kwargs 'lr'=None"),
    ({'patience': 1, 'early_stopping_patience': 1, 'early_stopping_monitor': None}, 'early_stopping_monitor=None'),
])
def test_train_reports_the_first_option_error(kwargs, message):
    model = make_model('SCVI', latent_size=4)
    with pytest.raises(NotImplementedError, match=message):
        model.train(**TRAINING, **kwargs)


# Values each name of a train() setting is given, valid and invalid, None included
PLAN_KWARGS_INPUTS = [None, 0.5, 0, -1, 'a']
TRAIN_INPUTS = {'patience': [None, 7, 0, -1, 2.5, 'a'], 'min_delta': [None, 0.5, 0, -1, 'a']}


def trained_settings(name, plan_kwargs=None, **train_kwargs):
    """The settings of a model trained for one epoch with the given plan_kwargs and train() keywords."""
    model = make_model(name, latent_size=4)
    model.train(**{**TRAINING, 'max_epochs': 1}, plan_kwargs=plan_kwargs, **train_kwargs)
    return dict(model.settings)


@pytest.mark.parametrize('value', PLAN_KWARGS_INPUTS)
@pytest.mark.parametrize('setting', list(PLAN_KWARGS_ALIASES))
@pytest.mark.parametrize('name', list(CLASSES))
def test_plan_kwargs_aliases_take_exactly_the_field_names_inputs(name, setting, value):
    alias = PLAN_KWARGS_ALIASES[setting][0]
    by_field_name = outcome(lambda: trained_settings(name, plan_kwargs={setting: value}))
    by_alias = outcome(lambda: trained_settings(name, plan_kwargs={alias: value}))

    assert named_by_field(by_alias, alias, setting) == by_field_name


@pytest.mark.parametrize('setting, value', [(setting, value) for setting, values in TRAIN_INPUTS.items()
                                            for value in values])
@pytest.mark.parametrize('name', list(CLASSES))
def test_train_aliases_take_exactly_the_field_names_inputs(name, setting, value):
    # Also None: the class's default by either name
    alias = TRAIN_ALIASES[setting][0]
    by_field_name = outcome(lambda: trained_settings(name, **{setting: value}))
    by_alias = outcome(lambda: trained_settings(name, **{alias: value}))

    assert named_by_field(by_alias, alias, setting) == by_field_name


def test_piano_trains_with_the_adversary_warmup_by_its_field_name():
    assert trained_settings('PIANO', plan_kwargs={'n_adv_annealing_epochs': 2})['n_adv_annealing_epochs'] == 2


def test_piano_takes_the_adversary_warmups_earlier_key_as_any_unknown_key():
    # n_epochs_adv_warmup is neither an alias nor an scvi-tools key (scvi-tools has no adversary), so it is refused
    # like any key plan_kwargs does not take, by the message that lists PIANO's keys, n_adv_annealing_epochs among them
    model = make_model('PIANO', latent_size=4)
    with pytest.raises(NotImplementedError, match=r"plan_kwargs 'n_epochs_adv_warmup' .*n_adv_annealing_epochs"):
        model.train(**TRAINING, plan_kwargs={'n_epochs_adv_warmup': 2})
    assert not model.is_trained


# Each dict of train() with an unknown key, and train()'s keywords outside its signature with an unknown keyword, and
# the start of the message: the key, then the keys taken (for train(), also piano's names patience and min_delta, which
# are in its signature)
UNKNOWN_KEYS = {
    'plan_kwargs': ({'plan_kwargs': {'no_such_key': 1}},
                    r"plan_kwargs 'no_such_key' is not a key piano's model classes take: the keys it takes are lr, "
                    r"weight_decay, "),
    'trainer_kwargs': ({'no_such_key': 1},
                       r"train\(\) keyword 'no_such_key' is not one piano's model classes take: besides the arguments "
                       r"in its signature, such as patience and min_delta, train\(\) takes enable_progress_bar, "
                       r"early_stopping_monitor, early_stopping_patience, early_stopping_min_delta$"),
    'datasplitter_kwargs': ({'datasplitter_kwargs': {'no_such_key': 1}},
                            r"datasplitter_kwargs 'no_such_key' is not a key piano's model classes take: it takes no "
                            r"keys"),
}


@pytest.mark.parametrize('dict_name', list(UNKNOWN_KEYS))
@pytest.mark.parametrize('name', list(CLASSES))
def test_unknown_keys_raise_naming_the_key_and_the_keys_taken(name, dict_name):
    # The same neutral message for the two dicts and train()'s keywords: an unknown key need not be an scvi-tools
    # option, so the message does not call it one
    train_kwargs, message = UNKNOWN_KEYS[dict_name]
    model = make_model(name, latent_size=4)
    with pytest.raises(NotImplementedError, match=message) as error:
        model.train(**TRAINING, **train_kwargs)
    assert 'scvi-tools' not in str(error.value) and 'not supported yet' not in str(error.value)
    assert not model.is_trained


def test_an_empty_datasplitter_kwargs_trains_as_none():
    # An empty dict has no key piano does not take, so it is no reason to refuse training
    model = make_model('SCVI', latent_size=4)
    model.train(**TRAINING, datasplitter_kwargs={})
    assert model.is_trained


@pytest.mark.parametrize('value', [False, 0, '', 'ab', ['no_such_key']])
def test_datasplitter_kwargs_that_is_no_dict_raises(value):
    # Only None means not given: a false value is no empty dict, and a string's characters are no keys
    model = make_model('SCVI', latent_size=4)
    with pytest.raises(ValueError, match=r"datasplitter_kwargs must be None or a dict, not "):
        model.train(**TRAINING, datasplitter_kwargs=value)
    assert not model.is_trained


def test_none_by_either_name_is_not_a_second_name():
    # None is not given, so it does not count toward giving both names
    by_alias = trained_settings('SCVI', patience=None, early_stopping_patience=7, min_delta=0.5,
                                early_stopping_min_delta=None)

    assert (by_alias['patience'], by_alias['min_delta']) == (7, 0.5)


def test_unsupported_plan_kwargs_name_the_field_names_and_aliases():
    model = make_model('SCVI', latent_size=4)
    with pytest.raises(NotImplementedError, match='max_kld_weight.*max_kl_weight'):
        model.train(**TRAINING, plan_kwargs={'reduce_lr_on_plateau': True})


# ---------------------------------------------------------------------------
# The signatures list both names
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(CLASSES))
def test_signatures_take_the_field_names_and_the_aliases(name):
    init = inspect.signature(CLASSES[name].__init__).parameters
    train = inspect.signature(CLASSES[name].train).parameters

    assert {'latent_size', 'distribution', 'n_latent', 'gene_likelihood'} <= set(init)
    assert {'patience', 'min_delta'} <= set(train)
