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
import inspect
import json
import os
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from piano import Composer

# piano.core.config is imported inside each test, so a missing module fails each test that needs it, and the Composer
# tests that do not need it fail (or pass) for their own reasons

N_CELLS = 200
N_GENES = 30

# Small explicit settings, so the tests do not depend on the default network
SMALL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 4, 'batch_size': 64, 'max_epochs': 2}
# Each mode with its batch column; exact scVI mode needs a seed and trains uncompiled
MODES = {
    'piano': {'mode': 'piano', 'categorical_covariate_keys': ['batch'], 'compile_model': False},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch', 'compile_model': False},
    'exact': {'mode': 'scvi', 'batch_key': 'batch', 'exact': True, 'random_seed': 3},
}

# The fields of each settings group, by the Composer's argument names (design: the settings object's fields)
GROUP_FIELDS = {
    'model': (
        'mode', 'exact', 'n_hidden', 'n_layers', 'latent_size', 'adversarial', 'dropout_rate', 'decoder_dropout_rate',
        'batchnorm_eps', 'batchnorm_momentum', 'epsilon', 'distribution', 'parameterization', 'dispersion',
    ),
    'data': (
        'layer', 'copy_adata', 'batch_key', 'categorical_covariate_keys', 'continuous_covariate_keys',
        'sparse_continuous_covariate_keys', 'unlabeled', 'memory_mode', 'num_workers', 'stratify_column',
        'samples_per_class', 'shuffle', 'drop_last',
    ),
    'training': (
        'max_epochs', 'batch_size', 'train_size', 'lr', 'weight_decay', 'min_kld_weight', 'max_kld_weight',
        'n_annealing_epochs', 'min_adv_weight', 'max_adv_weight', 'n_adv_annealing_epochs', 'early_stopping', 'patience',
        'min_delta', 'compile_model', 'matmul_precision', 'deterministic', 'random_seed',
    ),
    'output': ('outdir', 'run_name', 'save_initial_weights', 'checkpoint_every_n_epochs', 'checkpoint_epochs'),
}


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, a small Composer on them, and build_config's arguments
# ---------------------------------------------------------------------------
def make_adata(n_cells=N_CELLS):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))}, index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(mode='piano', **kwargs):
    settings = {'memory_mode': 'CPU', 'deterministic': False, 'outdir': None, **MODES[mode], **SMALL, **kwargs}
    return Composer(make_adata(), **settings)


def composer_defaults():
    """The Composer's argument defaults, by name: every setting (not adata, nor the removed keyword-only gene arguments)."""
    parameters = inspect.signature(Composer.__init__).parameters.values()
    return {
        p.name: p.default for p in parameters
        if p.name not in ('self', 'adata') and p.kind is not inspect.Parameter.KEYWORD_ONLY
    }


def config_arguments(**changes):
    """build_config's arguments: the Composer's defaults on the CPU memory mode, updated by changes."""
    return {**composer_defaults(), 'memory_mode': 'CPU', **changes}


def small_config(mode='piano', /, **changes):
    """The Config of make_composer(mode, **changes), from build_config, and its creation notes."""
    from piano.core.config import build_config
    return build_config(N_CELLS, **config_arguments(**{'deterministic': False, 'outdir': None, **MODES[mode], **SMALL, **changes}))


def get_field(config, name):
    """A setting of config, read from its group."""
    group = next(group for group, names in GROUP_FIELDS.items() if name in names)
    return getattr(getattr(config, group), name)


def get_error(call):
    """The message of the ValueError that call raises."""
    with pytest.raises(ValueError) as error:
        call()
    return str(error.value)


# ---------------------------------------------------------------------------
# The settings object: groups, frozen values, canonical spellings and builtins
# ---------------------------------------------------------------------------
def test_config_groups_hold_every_composer_setting_once():
    from piano.core.config import Config, DataConfig, ModelConfig, OutputConfig, TrainingConfig

    classes = {'model': ModelConfig, 'data': DataConfig, 'training': TrainingConfig, 'output': OutputConfig}
    assert [field.name for field in dataclasses.fields(Config)] == list(classes)
    for group, cls in classes.items():
        assert {field.name for field in dataclasses.fields(cls)} == set(GROUP_FIELDS[group]), group
    # Each Composer argument is one field, in one group
    all_fields = [name for names in GROUP_FIELDS.values() for name in names]
    assert sorted(all_fields) == sorted(composer_defaults())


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
    # The derived covariate keys put scVI mode's batch first, as the Composer's attribute does
    config, _ = small_config('scvi', categorical_covariate_keys=['donor'])
    assert config.data.categorical_covariate_keys == ('donor',)
    assert list(config.categorical_covariate_keys) == ['batch', 'donor']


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
# Config.replace: each name to its group, validated as configure_training validates it
# ---------------------------------------------------------------------------
def test_replace_routes_each_setting_to_its_group():
    config, _ = small_config()
    replaced = config.replace(n_hidden=8, memory_mode='SparseCPU', lr=1e-3, run_name='other')
    assert (replaced.model.n_hidden, replaced.data.memory_mode, replaced.training.lr, replaced.output.run_name) == (
        8, 'SparseCPU', 1e-3, 'other')
    # The other settings are kept, and the old config is unchanged
    assert replaced.replace(n_hidden=16, memory_mode='CPU', lr=config.training.lr, run_name=config.output.run_name) == config
    assert config.model.n_hidden == 16
    # An unknown name is a programming error, as a bad keyword argument
    with pytest.raises(TypeError):
        config.replace(n_epochs=3)


# configure_training calls that raise a ValueError, with the mode they need
INVALID_CHANGES = [
    ('piano', {'max_epochs': 0}),
    ('piano', {'n_annealing_epochs': -1}),
    ('piano', {'train_size': 0.5}),
    ('scvi', {'n_adv_annealing_epochs': 10}),
    ('piano', {'checkpoint_epochs': [5]}),
    ('piano', {'memory_mode': 'floppy'}),
]


@pytest.mark.parametrize('mode, changes', INVALID_CHANGES)
def test_replace_raises_as_configure_training_and_keeps_the_config(mode, changes, tmp_path):
    config, _ = small_config(mode, outdir=str(tmp_path))
    expected = get_error(lambda: make_composer(mode, outdir=str(tmp_path)).configure_training(**changes))
    before = copy.deepcopy(config)
    with pytest.raises(ValueError, match=re.escape(expected)):
        config.replace(**changes)
    assert config == before


# ---------------------------------------------------------------------------
# build_config: the mode's defaults, scVI's epochs and the creation notes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('variant', ['piano', 'scvi', 'exact'])
def test_build_config_fills_the_mode_defaults(variant):
    from piano.core.config import EXACT_SCVI_DEFAULTS, PIANO_DEFAULTS, SCVI_DEFAULTS, build_config

    defaults = {'piano': PIANO_DEFAULTS, 'scvi': SCVI_DEFAULTS, 'exact': EXACT_SCVI_DEFAULTS}[variant]
    arguments = {**MODES[variant], 'compile_model': None}
    config, _ = build_config(N_CELLS, **config_arguments(**arguments))
    for name, value in defaults.items():
        assert get_field(config, name) == value, name
    # None compiles, except in exact scVI mode
    assert config.training.compile_model is (variant != 'exact')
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
    # Each note is the warning a Composer with the same settings gives today
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_composer('piano', **settings)
    assert set(notes) <= {str(warning.message) for warning in record}


@pytest.mark.parametrize('mode, settings, name', [
    ('piano', {}, 'piano-ksi-psi'),
    ('piano', {'parameterization': 'mu-theta'}, 'piano-mu-theta'),
    ('scvi', {}, 'scvi'),
    ('exact', {}, 'scvi-exact'),
])
def test_variant_name(mode, settings, name):
    from piano.core.config import variant_name

    config, _ = small_config(mode, **settings)
    assert variant_name(config.model) == name


def test_defaults_by_variant():
    from piano.core.config import DEFAULTS_BY_VARIANT, EXACT_SCVI_DEFAULTS, PIANO_DEFAULTS, SCVI_DEFAULTS

    expected = {'piano-ksi-psi': PIANO_DEFAULTS, 'piano-mu-theta': PIANO_DEFAULTS, 'scvi': SCVI_DEFAULTS,
                'scvi-exact': EXACT_SCVI_DEFAULTS}
    assert set(DEFAULTS_BY_VARIANT) == set(expected)
    for variant, defaults in expected.items():
        assert defaults.items() <= DEFAULTS_BY_VARIANT[variant].items(), variant
        # compile_model's default is the variant's: only exact scVI mode trains uncompiled
        assert DEFAULTS_BY_VARIANT[variant]['compile_model'] is (variant != 'scvi-exact'), variant


def test_scvi_fixed_settings_default_to_the_composer_defaults():
    # scVI mode requires these settings at their field defaults, so those must be the Composer's
    from piano.core.config import SCVI_MODE_FIXED_SETTINGS, Config

    field_defaults = {
        group_field.name: group_field.default
        for group in dataclasses.fields(Config) for group_field in dataclasses.fields(group.type)
        if group_field.name in SCVI_MODE_FIXED_SETTINGS
    }
    assert field_defaults == {name: composer_defaults()[name] for name in SCVI_MODE_FIXED_SETTINGS}
