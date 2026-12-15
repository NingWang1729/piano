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

import copy
import dataclasses
import json
import os
import re
import warnings

import numpy as np
import pytest

from settings_helpers import config_arguments

N_CELLS = 200
# Small explicit settings, so the tests do not depend on the default network
SMALL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 4, 'batch_size': 64, 'max_epochs': 2}
# Each mode with its batch column; exact scVI mode needs a seed and trains uncompiled
MODES = {
    'piano': {'mode': 'piano', 'categorical_covariate_keys': ['batch'], 'compile_model': False},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch', 'compile_model': False},
    'exact': {'mode': 'scvi', 'batch_key': 'batch', 'exact': True, 'random_seed': 3},
}

# The fields of each settings group (design: the settings object's fields)
GROUP_FIELDS = {
    'model': (
        'mode', 'exact', 'n_hidden', 'n_layers', 'latent_size', 'adversarial', 'dropout_rate', 'decoder_dropout_rate',
        'batchnorm_eps', 'batchnorm_momentum', 'epsilon', 'distribution', 'parameterization', 'dispersion',
    ),
    'data': (
        'layer', 'copy_adata', 'batch_key', 'categorical_covariate_keys', 'continuous_covariate_keys',
        'sparse_continuous_covariate_keys', 'memory_mode', 'num_workers', 'stratify_column', 'samples_per_class',
        'shuffle', 'drop_last',
    ),
    'training': (
        'max_epochs', 'batch_size', 'train_size', 'lr', 'weight_decay', 'min_kld_weight', 'max_kld_weight',
        'n_annealing_epochs', 'min_adv_weight', 'max_adv_weight', 'n_adv_annealing_epochs', 'early_stopping', 'patience',
        'min_delta', 'compile_model', 'matmul_precision', 'deterministic', 'random_seed', 'early_stopping_monitor',
    ),
    'output': (
        'outdir', 'checkpoint_epochs', 'print_epoch_lines', 'show_minibatch_progress', 'print_notes',
    ),
}


# ---------------------------------------------------------------------------
# Helpers: build_config's arguments for a small model
# ---------------------------------------------------------------------------
def small_config(mode='piano', /, **changes):
    """Return the Config of a small model of mode with changes, from build_config, and its creation notes."""
    from piano.core.config import build_config
    return build_config(N_CELLS, **config_arguments(**{**MODES[mode], **SMALL, **changes}))


def get_field(config, name):
    """A setting of config, read from its group."""
    group = next(group for group, names in GROUP_FIELDS.items() if name in names)
    return getattr(getattr(config, group), name)


# ---------------------------------------------------------------------------
# The settings object: groups, frozen values, canonical spellings and builtins
# ---------------------------------------------------------------------------
def test_config_groups_hold_every_setting_once():
    from piano.core.config import Config, DataConfig, ModelConfig, OutputConfig, TrainingConfig

    classes = {'model': ModelConfig, 'data': DataConfig, 'training': TrainingConfig, 'output': OutputConfig}
    assert [field.name for field in dataclasses.fields(Config)] == list(classes)
    for group, cls in classes.items():
        assert {field.name for field in dataclasses.fields(cls)} == set(GROUP_FIELDS[group]), group
    # No setting is in two groups
    all_fields = [name for names in GROUP_FIELDS.values() for name in names]
    assert len(all_fields) == len(set(all_fields))


def test_config_is_frozen():
    config, _ = small_config()
    before = config.training.lr
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.training.lr = 1e-3
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.training = config.training
    assert config.training.lr == before


# Settings given in any case, by name: (mode settings, value given, canonical value)
SPELLINGS = {
    'mode': ('scvi', 'SCVI', 'scvi'),
    'memory_mode': ('piano', 'sparsecpu', 'SparseCPU'),
    'dispersion': ('scvi', 'GENE', 'gene'),
    'parameterization': ('piano', 'Mu-Theta', 'mu-theta'),
    'matmul_precision': ('piano', 'HIGHEST', 'highest'),
    'distribution': ('scvi', 'ZINB', 'zinb'),
}


@pytest.mark.parametrize('name', SPELLINGS)
def test_settings_in_any_case_are_stored_canonically(name):
    mode, given, canonical = SPELLINGS[name]
    config, _ = small_config(mode, **{name: given})
    assert get_field(config, name) == canonical
    # replace canonicalizes too (the mode itself is not changed after creation)
    if name != 'mode':
        assert get_field(small_config(mode)[0].replace(**{name: given}), name) == canonical


def test_lists_are_stored_as_tuples_of_ints_and_train_size_as_a_float(tmp_path):
    config, _ = small_config(checkpoint_epochs=[np.int64(1), 2], outdir=str(tmp_path / 'results'))
    assert config.output.checkpoint_epochs == (1, 2)
    assert all(type(epoch) is int for epoch in config.output.checkpoint_epochs)
    config, _ = small_config('scvi', train_size=1)
    assert type(config.training.train_size) is float and config.training.train_size == 1.0
    # The derived covariate keys put scVI mode's batch first
    config, _ = small_config('scvi', categorical_covariate_keys=['donor'])
    assert config.data.categorical_covariate_keys == ('donor',)
    assert list(config.categorical_covariate_keys) == ['batch', 'donor']


@pytest.mark.parametrize('make_keys', [list, tuple, np.array])
def test_covariate_keys_are_stored_as_tuples_of_str(make_keys):
    config, _ = small_config(categorical_covariate_keys=make_keys(['batch', 'donor']),
                             continuous_covariate_keys=make_keys(['depth']))
    assert config.data.categorical_covariate_keys == ('batch', 'donor')
    assert config.data.continuous_covariate_keys == ('depth',)
    assert all(type(key) is str for key in (*config.data.categorical_covariate_keys,
                                            *config.data.continuous_covariate_keys))


@pytest.mark.parametrize('name, value, message', [
    ('categorical_covariate_keys', 'batch',
     r"categorical_covariate_keys must be a list of column names, such as \['batch'\]"),
    ('continuous_covariate_keys', [1], r'continuous_covariate_keys must hold column names \(str\), not 1'),
    ('sparse_continuous_covariate_keys', [('cell_type', 'score', 'depth')],
     r'sparse_continuous_covariate_keys must be a list of \(category column, value column\) pairs'),
])
def test_covariate_keys_that_are_no_list_of_names_raise_naming_the_setting(name, value, message):
    with pytest.raises(ValueError, match=message):
        small_config(**{name: value})


@pytest.mark.parametrize('name, value, key', [
    ('categorical_covariate_keys', ['batch', 'donor', 'batch'], "'batch'"),
    ('continuous_covariate_keys', ('depth', 'depth'), "'depth'"),
    ('sparse_continuous_covariate_keys', [('cell_type', 'score'), ('cell_type', 'score')], r"\('cell_type', 'score'\)"),
])
def test_covariate_key_listed_twice_raises_naming_the_setting_and_key(name, value, key):
    with pytest.raises(ValueError, match=rf'{name}\b.*{key}'):
        small_config(memory_mode='SparseCPU', **{name: value})


@pytest.mark.parametrize('mode, changes, categorical, continuous', [
    ('piano', {'continuous_covariate_keys': ['batch']}, 'categorical_covariate_keys', 'continuous_covariate_keys'),
    ('piano', {'memory_mode': 'SparseCPU', 'sparse_continuous_covariate_keys': [('cell_type', 'batch')]},
     'categorical_covariate_keys', 'sparse_continuous_covariate_keys'),
    ('scvi', {'continuous_covariate_keys': ['batch']}, 'batch_key', 'continuous_covariate_keys'),
])
def test_column_given_as_both_kinds_of_covariate_raises_naming_it(mode, changes, categorical, continuous):
    # Each mode's batch column, 'batch', is a categorical covariate (scVI mode: its batch)
    with pytest.raises(ValueError, match=rf"{categorical}\b.*{continuous}\b.*'batch'"):
        small_config(mode, **changes)


def test_piano_mode_batch_key_among_continuous_covariates_builds():
    # PIANO mode's settings have no batch_key (noted at creation), so 'depth' enters the model once, as continuous
    small_config(batch_key='depth', continuous_covariate_keys=['depth'])


def test_batch_key_that_is_no_str_raises_naming_it():
    with pytest.raises(ValueError, match=r'batch_key.*\b5\b'):
        small_config('scvi', batch_key=5)


def test_sparse_pair_category_column_may_be_a_categorical_covariate():
    # Coverage: a pair's category column only says which covariate its value belongs to
    small_config(memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('batch', 'score')])


# The settings each value rule covers, and the values it takes besides its own kind, by kind of rule. Each table's rows
# are checked the same way: a wrong value raises naming the setting, and the boundary values (None included where the
# setting takes it) build
BOOL_SETTINGS = {
    'exact': (), 'adversarial': (None,), 'early_stopping': (), 'compile_model': (None,), 'deterministic': (None,),
    'print_epoch_lines': (), 'show_minibatch_progress': (), 'print_notes': (), 'copy_adata': (), 'shuffle': (),
    'drop_last': (),
}


@pytest.mark.parametrize('value', ['False', 0, 1])
@pytest.mark.parametrize('name', BOOL_SETTINGS)
def test_bool_setting_that_is_no_bool_raises_naming_the_setting(name, value):
    with pytest.raises(ValueError, match=f'{name} must be True or False'):
        small_config(**{name: value})


@pytest.mark.parametrize('name', BOOL_SETTINGS)
def test_bool_setting_takes_bools_and_its_none(name):
    for value in (False, np.False_, *BOOL_SETTINGS[name]):
        small_config(**{name: value})


# Integer settings: (minimum, maximum or None, whether None is taken)
INT_SETTINGS = {
    'n_hidden': (1, None, True), 'n_layers': (1, None, True), 'latent_size': (1, None, True),
    'num_workers': (0, None, False), 'samples_per_class': (1, None, True), 'max_epochs': (1, None, False),
    'batch_size': (1, None, False), 'n_annealing_epochs': (0, None, False), 'n_adv_annealing_epochs': (0, None, True),
    'patience': (0, None, False), 'random_seed': (0, 2**32 - 1, True),
}
# Values that are no int: a float (even a whole one), a str, and a bool (Python's or numpy's)
NOT_INTS = [2.0, 2.5, '2', True, np.True_]


def int_setting_changes(name, value):
    """Return the settings that build a small model with the integer setting name at value."""
    # Stratified sampling needs its column
    return {name: value, **({'stratify_column': 'batch'} if name == 'samples_per_class' else {})}


@pytest.mark.parametrize('name', INT_SETTINGS)
def test_int_setting_that_is_no_int_raises_naming_the_setting(name):
    for value in NOT_INTS:
        with pytest.raises(ValueError, match=f'{name} must be an integer'):
            small_config(**int_setting_changes(name, value))


@pytest.mark.parametrize('name', INT_SETTINGS)
def test_int_setting_outside_its_range_raises_naming_the_setting(name):
    minimum, maximum, _ = INT_SETTINGS[name]
    outside = [minimum - 1] if maximum is None else [minimum - 1, maximum + 1]
    for value in outside:
        with pytest.raises(ValueError, match=f'{name} must be'):
            small_config(**int_setting_changes(name, value))


@pytest.mark.parametrize('name', INT_SETTINGS)
def test_int_setting_takes_its_bounds_numpy_integers_and_its_none(name):
    minimum, maximum, takes_none = INT_SETTINGS[name]
    values = [minimum, np.int64(minimum + 1), *([] if maximum is None else [maximum]), *([None] if takes_none else [])]
    for value in values:
        config, _ = small_config(**int_setting_changes(name, value))
        if value is not None:
            stored = get_field(config, name)
            assert type(stored) is int and stored == value


# 'REF': the plan took the metric in any case before
@pytest.mark.parametrize('metric', ['REF', 'unweighted_loss_train', None])
def test_unknown_early_stopping_metric_raises_naming_no_argument(metric):
    # The model classes name the metric through early_stopping_monitor; the plan takes only LOSS_KEYS' own spelling
    from piano.core.config import check_early_stopping_metric

    with pytest.raises(RuntimeError, match=re.escape(repr(metric))) as error:
        check_early_stopping_metric(metric)
    assert 'early_stopping_metric' not in str(error.value)


@pytest.mark.parametrize('metric', ['total', 'elbo', 'nll', 'kld', 'adv', 'ref'])
def test_early_stopping_metric_takes_the_loss_keys(metric):
    from piano.core.config import check_early_stopping_metric

    check_early_stopping_metric(metric)


def test_exact_mode_without_a_seed_raises_naming_random_seed():
    # The model classes always pass a seed; a Config built directly may not, and exact training cannot reproduce
    # scvi-tools without one
    with pytest.raises(ValueError, match='random_seed'):
        small_config('exact', random_seed=None)


# Number settings: (values that raise for their bounds, boundary values taken, whether None is taken)
NUMBER_SETTINGS = {
    'dropout_rate': ([-0.1, 1.0], [0, 0.99], False), 'decoder_dropout_rate': ([-0.1, 1.0], [0, 0.99], False),
    'lr': ([0, -1e-3], [1e-12], False), 'weight_decay': ([-1e-6], [0], False),
    'min_kld_weight': ([-0.1], [0], False), 'max_kld_weight': ([-0.1], [0], False),
    'min_adv_weight': ([-0.1], [0], False), 'max_adv_weight': ([-0.1], [0], False), 'min_delta': ([-1.0], [0], False),
    # The network's constants take None until build_config fills in the mode's default
    'batchnorm_eps': ([0, -1e-5], [1e-12], True), 'epsilon': ([0, -1e-5], [1e-12], True),
    'batchnorm_momentum': ([-0.1, 1.1], [0, 1], True),
}


@pytest.mark.parametrize('name', NUMBER_SETTINGS)
def test_number_setting_that_is_no_finite_number_raises_naming_the_setting(name):
    for value in ['0.1', True, np.True_, np.nan, np.inf]:
        with pytest.raises(ValueError, match=f'{name} must be a (finite )?number'):
            small_config(**{name: value})


@pytest.mark.parametrize('name', NUMBER_SETTINGS)
def test_number_setting_outside_its_range_raises_naming_the_setting(name):
    for value in NUMBER_SETTINGS[name][0]:
        with pytest.raises(ValueError, match=f'{name} must be'):
            small_config(**{name: value})


def test_batchnorm_momentum_above_one_raises_naming_its_range():
    # The share of each minibatch in the running statistics: only [0, 1] mixes the old and new statistics
    with pytest.raises(ValueError, match=re.escape('batchnorm_momentum must be a number in [0, 1], not 1.1')):
        small_config(batchnorm_momentum=1.1)


@pytest.mark.parametrize('name', NUMBER_SETTINGS)
def test_number_setting_takes_its_bounds_as_floats_and_its_none(name):
    from piano.core.config import PIANO_DEFAULTS

    _, taken, takes_none = NUMBER_SETTINGS[name]
    for value in [*taken, np.float32(taken[-1]), *([None] if takes_none else [])]:
        stored = get_field(small_config(**{name: value})[0], name)
        # None takes the mode's default
        expected = PIANO_DEFAULTS[name] if value is None else float(value)
        assert type(stored) is float and stored == expected


@pytest.mark.parametrize('value, error', [
    ('bogus', ValueError), (5, ValueError), (None, ValueError), ('Poisson', NotImplementedError),
])
def test_unknown_distribution_raises_naming_the_distributions(value, error):
    with pytest.raises(error, match=r"distribution.*'nb'.*'zinb'"):
        small_config(distribution=value)


@pytest.mark.parametrize('value', ['', 5])
def test_outdir_that_is_no_folder_raises_naming_outdir(value):
    with pytest.raises(ValueError, match='outdir must be a folder'):
        small_config(outdir=value)


def test_outdir_under_home_is_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path))
    config, _ = small_config(outdir='~/results')
    assert config.output.outdir == str(tmp_path / 'results')


def test_sparse_covariate_pairs_read_back_from_json_lists_as_tuples():
    from piano.core.config import Config

    config, _ = small_config(memory_mode='SparseCPU', sparse_continuous_covariate_keys=[('cell_type', 'score')])
    # JSON gives the pairs back as lists of lists
    as_lists = json.loads(json.dumps(config.as_dict()))
    assert as_lists['data']['sparse_continuous_covariate_keys'] == [['cell_type', 'score']]
    assert Config.from_dict(as_lists).data.sparse_continuous_covariate_keys == (('cell_type', 'score'),)


def test_numpy_values_and_paths_are_stored_as_builtins(tmp_path):
    numpy_values = {'max_epochs': np.int64(3), 'batch_size': np.int64(32), 'lr': np.float32(0.5),
                    'weight_decay': np.float64(0.25), 'random_seed': np.int64(7)}
    config, _ = small_config(outdir=tmp_path, **numpy_values)
    replaced = small_config()[0].replace(outdir=tmp_path, **numpy_values)
    for stored in (config, replaced):
        for name, value in numpy_values.items():
            stored_value = get_field(stored, name)
            assert type(stored_value) is type(value.item()) and stored_value == value.item(), name
        assert type(stored.output.outdir) is str and stored.output.outdir == os.fspath(tmp_path)


def test_as_dict_and_from_dict_round_trip(tmp_path):
    from piano.core.config import Config

    config, _ = small_config('scvi', categorical_covariate_keys=['donor'], checkpoint_epochs=[1, 2], outdir=str(tmp_path / 'results'),
                             train_size=0.5, lr=1e-3)
    as_dict = config.as_dict()
    assert Config.from_dict(as_dict) == config
    # Plain values only, so an info file can hold them; lists read back from JSON are stored as tuples again
    assert Config.from_dict(json.loads(json.dumps(as_dict))) == config


# ---------------------------------------------------------------------------
# Config.replace: each name to its group, checked as at creation
# ---------------------------------------------------------------------------
def test_replace_routes_each_setting_to_its_group():
    config, _ = small_config()
    replaced = config.replace(n_hidden=8, memory_mode='SparseCPU', lr=1e-3, print_notes=False)
    assert (replaced.model.n_hidden, replaced.data.memory_mode, replaced.training.lr, replaced.output.print_notes) == (
        8, 'SparseCPU', 1e-3, False)
    # The other settings are kept, and the old config is unchanged
    assert replaced.replace(n_hidden=16, memory_mode='CPU', lr=config.training.lr,
                            print_notes=config.output.print_notes) == config
    assert config.model.n_hidden == 16
    # An unknown name is a programming error, as a bad keyword argument
    with pytest.raises(TypeError):
        config.replace(n_epochs=3)


# Changes that raise a ValueError, with the mode they need and the message (build_config gives the same ones)
INVALID_CHANGES = [
    ('piano', {'max_epochs': 0}, 'max_epochs must be at least 1, not 0'),
    ('piano', {'n_annealing_epochs': -1}, 'n_annealing_epochs must be at least 0, not -1'),
    ('piano', {'train_size': 0.5},
     "train_size is for mode='scvi': PIANO mode trains on all cells and holds none out for validation, so it cannot "
     "take train_size=0.5: leave train_size as None or set mode='scvi'"),
    ('scvi', {'n_adv_annealing_epochs': 10},
     'scVI mode has no adversary, so no adversary warm-up: leave n_adv_annealing_epochs as None'),
    ('piano', {'checkpoint_epochs': [5]},
     'checkpoint_epochs must be from 1 to max_epochs=2 (numbers of trained epochs), not 5 in [5]'),
    ('piano', {'memory_mode': 'floppy'},
     "memory_mode must be one of ('GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed') (in any case), not 'floppy'"),
]


@pytest.mark.parametrize('mode, changes, expected', INVALID_CHANGES)
def test_replace_raises_and_keeps_the_config(mode, changes, expected, tmp_path):
    config, _ = small_config(mode, outdir=str(tmp_path))
    before = copy.deepcopy(config)
    with pytest.raises(ValueError, match=re.escape(expected)):
        config.replace(**changes)
    assert config == before


# ---------------------------------------------------------------------------
# A minimum weight above its maximum: a creation note of build_config, a warning of Config.replace
# ---------------------------------------------------------------------------
def falling_weight_messages(record):
    """The texts among the warnings record that are about a minimum weight above its maximum."""
    return [str(warning.message) for warning in record if ' is above max_' in str(warning.message)]


def matches_one_to_one(texts, patterns):
    """Whether there is one text per pattern, each matching its pattern (names, values and markers, not wording)."""
    return len(texts) == len(patterns) and all(re.search(pattern, text) for pattern, text in zip(patterns, texts))


def test_build_config_notes_a_minimum_weight_above_its_maximum_naming_the_default():
    # max_kld_weight=None takes PIANO mode's 1.0
    _, notes = small_config(min_kld_weight=1.5, max_kld_weight=None)
    falling = [note for note in notes if 'is above' in note]
    assert matches_one_to_one(falling, [r'min_kld_weight=1\.5\b.*max_kld_weight=1\.0 \(the default\)']), falling


def test_build_config_marks_a_maximum_weight_left_out_as_the_default():
    # max_adv_weight not given at all takes its field's default, 0.5
    from piano.core.config import build_config
    arguments = config_arguments(**{**MODES['piano'], **SMALL, 'min_adv_weight': 0.8})
    del arguments['max_adv_weight']
    _, notes = build_config(N_CELLS, **arguments)
    falling = [note for note in notes if 'is above' in note]
    assert matches_one_to_one(falling, [r'min_adv_weight=0\.8\b.*max_adv_weight=0\.5 \(the default\)']), falling


def test_build_config_notes_each_falling_weight():
    _, notes = small_config(min_kld_weight=0.8, max_kld_weight=0.2, min_adv_weight=0.9, max_adv_weight=0.1)
    falling = [note for note in notes if 'is above' in note]
    assert matches_one_to_one(falling, [r'min_kld_weight=0\.8\b.*max_kld_weight=0\.2\b',
                                        r'min_adv_weight=0\.9\b.*max_adv_weight=0\.1\b']), falling


def test_build_config_does_not_note_a_minimum_weight_at_its_maximum():
    _, notes = small_config(min_kld_weight=0.5, max_kld_weight=0.5, min_adv_weight=0.2, max_adv_weight=0.7)
    assert not [note for note in notes if 'is above' in note]


def test_replace_warns_once_for_a_minimum_weight_above_its_maximum_naming_the_unchanged_one():
    config, _ = small_config(min_kld_weight=0.5)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        changed = config.replace(max_kld_weight=0.2)
    messages = falling_weight_messages(record)
    assert matches_one_to_one(messages, [r'min_kld_weight=0\.5 \(unchanged\).*max_kld_weight=0\.2\b']), messages
    assert changed.training.max_kld_weight == 0.2


def test_replace_warns_only_for_the_weights_it_changes():
    # The falling KL weight was noted at creation; a change of another setting checks no weight
    config, _ = small_config(min_kld_weight=0.8, max_kld_weight=0.2)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        config.replace(lr=0.01, min_adv_weight=0.3)
    assert falling_weight_messages(record) == []


def test_replace_does_not_warn_for_a_minimum_weight_at_its_maximum():
    config, _ = small_config()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        config.replace(min_kld_weight=0.5, max_kld_weight=0.5)
    assert falling_weight_messages(record) == []


# ---------------------------------------------------------------------------
# build_config: the mode's defaults, scVI's epochs and the creation notes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('implementation', ['piano', 'scvi', 'exact'])
def test_build_config_fills_the_mode_defaults(implementation):
    from piano.core.config import EXACT_SCVI_DEFAULTS, PIANO_DEFAULTS, SCVI_DEFAULTS, build_config

    defaults = {'piano': PIANO_DEFAULTS, 'scvi': SCVI_DEFAULTS, 'exact': EXACT_SCVI_DEFAULTS}[implementation]
    arguments = {**MODES[implementation], 'compile_model': None}
    config, _ = build_config(N_CELLS, **config_arguments(**arguments))
    for name, value in defaults.items():
        assert get_field(config, name) == value, name
    # None compiles, except in exact scVI mode
    assert config.training.compile_model is (implementation != 'exact')
    # A value given is kept
    config, _ = build_config(N_CELLS, **config_arguments(**arguments, lr=0.5, n_hidden=8))
    assert (config.training.lr, config.model.n_hidden) == (0.5, 8)


@pytest.mark.parametrize('n_cells, max_epochs', [(N_CELLS, 400), (40_000, 200), (10**8, 1)])
def test_build_config_takes_scvi_epochs_from_the_number_of_cells(n_cells, max_epochs):
    from piano.core.config import build_config

    with warnings.catch_warnings():
        # A 1-epoch default is returned as a note rather than warned
        warnings.simplefilter('error')
        config, notes = build_config(n_cells, **config_arguments(**MODES['scvi']))
    assert config.training.max_epochs == max_epochs
    assert [('epochs is 1' in note) for note in notes] == ([True] if max_epochs == 1 else [])
    config, _ = build_config(n_cells, **config_arguments(**MODES['scvi'], max_epochs=7))
    assert config.training.max_epochs == 7


def test_build_config_raises_for_an_unknown_setting():
    # As Config.replace: a name no group holds would otherwise be dropped, and the model built without it
    from piano.core.config import build_config

    with pytest.raises(TypeError, match="'no_such_setting'"):
        build_config(N_CELLS, **config_arguments(no_such_setting=1))


# Creation notes: (settings, the word each note names, or None for no note)
NOTES = {
    'adversarial without covariates': ({'categorical_covariate_keys': None}, 'adversarial'),
    'adversarial with covariates': ({}, None),
    'adversarial off without covariates': ({'categorical_covariate_keys': None, 'adversarial': False}, None),
    'batch_key in PIANO mode': ({'batch_key': 'batch'}, 'batch_key'),
    'stratify_column alone': ({'stratify_column': 'batch'}, 'stratify_column'),
}


@pytest.mark.parametrize('case', NOTES)
def test_build_config_returns_the_creation_warnings_as_notes(case):
    # Imported before warnings become errors below
    import piano.core.config  # noqa: F401

    settings, word = NOTES[case]
    with warnings.catch_warnings():
        # build_config returns its notes rather than warning
        warnings.simplefilter('error')
        config, notes = small_config('piano', **settings)
    assert isinstance(notes, tuple)
    assert [word in note for note in notes] == ([] if word is None else [True])
    if case == 'adversarial without covariates':
        assert config.model.adversarial is False
    if case == 'adversarial with covariates':
        assert config.model.adversarial is True


@pytest.mark.parametrize('mode, settings, name', [
    ('piano', {}, 'piano-ksi-psi'),
    ('piano', {'parameterization': 'mu-theta'}, 'piano-mu-theta'),
    ('scvi', {}, 'scvi'),
    ('exact', {}, 'scvi-exact'),
])
def test_implementation_name(mode, settings, name):
    from piano.core.config import implementation_name

    config, _ = small_config(mode, **settings)
    assert implementation_name(config.model) == name


def test_defaults_by_implementation():
    from piano.core.config import DEFAULTS_BY_IMPLEMENTATION, EXACT_SCVI_DEFAULTS, PIANO_DEFAULTS, SCVI_DEFAULTS

    expected = {'piano-ksi-psi': PIANO_DEFAULTS, 'piano-mu-theta': PIANO_DEFAULTS, 'scvi': SCVI_DEFAULTS,
                'scvi-exact': EXACT_SCVI_DEFAULTS}
    assert set(DEFAULTS_BY_IMPLEMENTATION) == set(expected)
    for implementation, defaults in expected.items():
        assert defaults.items() <= DEFAULTS_BY_IMPLEMENTATION[implementation].items(), implementation
        # compile_model's default is the implementation's: only exact scVI mode trains uncompiled
        compiles = implementation != 'scvi-exact'
        assert DEFAULTS_BY_IMPLEMENTATION[implementation]['compile_model'] is compiles, implementation


# ---------------------------------------------------------------------------
# scVI mode's fixed settings
# ---------------------------------------------------------------------------
def test_scvi_fixed_settings_default_to_scvi_modes_values():
    # scVI mode requires these settings at their field defaults: pinned, so a changed default fails here
    from piano.core.config import SCVI_MODE_FIXED_SETTINGS, Config

    field_defaults = {
        group_field.name: group_field.default
        for group in dataclasses.fields(Config) for group_field in dataclasses.fields(group.type)
        if group_field.name in SCVI_MODE_FIXED_SETTINGS
    }
    assert field_defaults == {'min_adv_weight': 0.5, 'max_adv_weight': 0.5, 'decoder_dropout_rate': 0.0}
