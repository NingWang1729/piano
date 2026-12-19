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

import random
from contextlib import nullcontext

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano.core.adata_checks import check_exact_categorical_labels, check_one_adata
from piano.core.config import DEFAULTS_BY_IMPLEMENTATION, build_config
from piano.core.model_factory import (
    MODEL_IMPLEMENTATIONS, build_network, model_implementation, piano_network_arguments, scvi_network_arguments,
)
from piano.core.torch_settings import scvi_tools_backend_settings
from piano.core.training_data import encode_covariates
from piano.nn import Etude, EtudeKsiPsi, EtudeMuTheta, EtudeSCVI, ExactEtudeSCVI
from piano.utils.covariates import encode_categorical_covariates, encode_categorical_covariates_as_pandas
from settings_helpers import config_arguments

# Networks are compared bit for bit with a reference built directly from the module class, with literal sizes, under a
# CPU generator seeded as a seeded build seeds it.

# The counts of the 8 cells (rows) and 4 genes of make_adata
COUNTS = np.array([
    [1, 0, 0, 3], [3, 1, 1, 2], [1, 0, 2, 3], [2, 0, 2, 3], [1, 1, 1, 0], [1, 2, 1, 0], [0, 1, 0, 0], [1, 0, 1, 1],
], dtype=np.float32)

# Small explicit settings on the CPU, so the cases are cheap and the default network is not built
SMALL = {
    'n_hidden': 8, 'n_layers': 1, 'latent_size': 2, 'batch_size': 4, 'max_epochs': 1, 'memory_mode': 'CPU',
    'compile_model': False, 'deterministic': False, 'early_stopping': False, 'outdir': None,
}
SEED = 3

# Each configuration by name: its settings, the name of the implementation (row) it maps to, and the sizes its network
# is built with from make_adata (batch and cls have 3 categories each; age is one continuous column). The distribution,
# the dispersion and the batch column change only the network's arguments, not its row
CONFIGURATIONS = {
    'piano-ksi-psi': (
        {'categorical_covariate_keys': ['batch', 'cls'], 'continuous_covariate_keys': ['age'], 'distribution': 'nb'},
        'piano-ksi-psi',
        {'input_size': 4, 'n_categorical_covariate_dims': 6, 'n_total_covariate_dims': 7},
    ),
    'piano-mu-theta': (
        {
            'categorical_covariate_keys': ['batch', 'cls'], 'continuous_covariate_keys': ['age'], 'distribution': 'nb',
            'parameterization': 'mu-theta',
        },
        'piano-mu-theta',
        {'input_size': 4, 'n_categorical_covariate_dims': 6, 'n_total_covariate_dims': 7},
    ),
    'piano-zinb-no-adversary': (
        {'categorical_covariate_keys': ['batch'], 'distribution': 'zinb', 'adversarial': False},
        'piano-ksi-psi',
        {'input_size': 4, 'n_categorical_covariate_dims': 3, 'n_total_covariate_dims': 3},
    ),
    'scvi': (
        {
            'mode': 'scvi', 'batch_key': 'batch', 'categorical_covariate_keys': ['cls'],
            'continuous_covariate_keys': ['age'], 'distribution': 'zinb',
        },
        'scvi',
        {
            'input_size': 4, 'n_batch': 3, 'n_cats_per_cov': (3,), 'n_continuous_cov': 1, 'dispersion': 'gene-batch',
            'has_batch_column': True,
        },
    ),
    'scvi-gene-no-batch': (
        {'mode': 'scvi', 'categorical_covariate_keys': ['cls'], 'distribution': 'nb', 'dispersion': 'gene'},
        'scvi',
        {
            'input_size': 4, 'n_batch': 1, 'n_cats_per_cov': (3,), 'n_continuous_cov': 0, 'dispersion': 'gene',
            'has_batch_column': False,
        },
    ),
    'scvi-exact-nb': (
        {
            'mode': 'scvi', 'exact': True, 'batch_key': 'batch', 'categorical_covariate_keys': ['cls'],
            'continuous_covariate_keys': ['age'], 'distribution': 'nb', 'random_seed': SEED,
        },
        'scvi-exact',
        {
            'input_size': 4, 'n_batch': 3, 'n_cats_per_cov': (3,), 'n_continuous_cov': 1, 'dispersion': 'gene-batch',
            'has_batch_column': True,
        },
    ),
    'scvi-exact-zinb': (
        {
            'mode': 'scvi', 'exact': True, 'batch_key': 'batch', 'categorical_covariate_keys': ['cls'],
            'distribution': 'zinb', 'random_seed': SEED,
        },
        'scvi-exact',
        {
            'input_size': 4, 'n_batch': 3, 'n_cats_per_cov': (3,), 'n_continuous_cov': 0, 'dispersion': 'gene-batch',
            'has_batch_column': True,
        },
    ),
}
# One configuration per row
ONE_PER_ROW = ['piano-ksi-psi', 'piano-mu-theta', 'scvi-gene-no-batch', 'scvi-exact-nb']
# The model class and its arguments for each configuration of ONE_PER_ROW, with SMALL's network on the CPU
MODEL_CLASS_ARGUMENTS = {
    'piano-ksi-psi': ('PIANO', {'categorical_covariate_keys': ['batch', 'cls'], 'continuous_covariate_keys': ['age'],
                                'gene_likelihood': 'nb'}),
    'piano-mu-theta': ('PIANO', {'categorical_covariate_keys': ['batch', 'cls'], 'continuous_covariate_keys': ['age'],
                                 'gene_likelihood': 'nb', 'parameterization': 'mu-theta'}),
    'scvi-gene-no-batch': ('SCVI', {'categorical_covariate_keys': ['cls'], 'gene_likelihood': 'nb',
                                    'dispersion': 'gene'}),
    'scvi-exact-nb': ('SCVI', {'exact': True, 'batch_key': 'batch', 'categorical_covariate_keys': ['cls'],
                               'continuous_covariate_keys': ['age'], 'gene_likelihood': 'nb',
                               'dispersion': 'gene-batch'}),
}
# The saved state file of a model class (the save format's), which holds the random state after building
STATE_FILE = 'model_state.pt'

# Each row's expected pieces: the network class (build_network) and its constructor arguments (PIANO mode's or
# scVI mode's), the training plan (by name), the covariate numbering (encode_covariates), the inference batch size and
# context (get_latent_representation: scvi-tools' 128 cells under its backend settings in exact scVI mode, else 4096
# cells), and the extra training-AnnData checks (exact scVI mode: one AnnData, a label in every cell)
ROWS = {
    'piano-ksi-psi': {
        'network': EtudeKsiPsi, 'network_arguments': piano_network_arguments, 'plan': 'PianoTrainingPlan',
        'encode_categorical': encode_categorical_covariates, 'inference_batch_size': 4096,
        'inference_context': nullcontext, 'adata_checks': (),
    },
    'piano-mu-theta': {
        'network': EtudeMuTheta, 'network_arguments': piano_network_arguments, 'plan': 'PianoTrainingPlan',
        'encode_categorical': encode_categorical_covariates, 'inference_batch_size': 4096,
        'inference_context': nullcontext, 'adata_checks': (),
    },
    'scvi': {
        'network': EtudeSCVI, 'network_arguments': scvi_network_arguments, 'plan': 'ScviTrainingPlan',
        'encode_categorical': encode_categorical_covariates, 'inference_batch_size': 4096,
        'inference_context': nullcontext, 'adata_checks': (),
    },
    'scvi-exact': {
        'network': ExactEtudeSCVI, 'network_arguments': scvi_network_arguments, 'plan': 'ExactScviTrainingPlan',
        'encode_categorical': encode_categorical_covariates_as_pandas, 'inference_batch_size': 128,
        'inference_context': scvi_tools_backend_settings,
        'adata_checks': (check_one_adata, check_exact_categorical_labels),
    },
}


def plan_class(name):
    """The training plan class of that name, imported here so this file is collected where its module does not exist."""
    from piano.core import training_plans
    return getattr(training_plans, name)


@pytest.fixture(autouse=True)
def restore_global_random_state():
    """Restore Python's, numpy's and torch's CPU random state after each test, since the tests seed and draw."""
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(torch_state)


# ---------------------------------------------------------------------------
# Helpers: a small AnnData, the Config and encodings of a configuration, and the reference network
# ---------------------------------------------------------------------------
def make_adata():
    """COUNTS in X (CSR) with obs columns batch (a/b/c), cls (int) and age (float); every cell labeled."""
    obs = pd.DataFrame({
        'batch': np.array(['b', 'a', 'b', 'a', 'c', 'c', 'a', 'b'], dtype=object),
        'cls': np.array([2, 10, 2, 10, 1, 1, 2, 10]),
        'age': np.arange(8, dtype=np.float64),
    }, index=[f'cell_{i}' for i in range(8)])
    adata = ad.AnnData(X=csr_matrix(COUNTS), obs=obs)
    adata.var_names = ['gene_0', 'gene_1', 'gene_2', 'gene_3']
    return adata


def make_config(name):
    """Return the Config of a model on make_adata() for configuration name with SMALL settings."""
    settings, _, _ = CONFIGURATIONS[name]
    return build_config(8, **config_arguments(**{**SMALL, **settings}))[0]


def make_inputs(name):
    """build_network's Config and encodings for configuration name, the encodings numbered as its row numbers them."""
    config = make_config(name)
    return config, encode_covariates([make_adata()], config, model_implementation(config.model).encode_categorical)


def make_model(name, **changes):
    """Return a model class's model on make_adata() for configuration name of ONE_PER_ROW, with SMALL's network."""
    import piano.model  # Here, so this file is collected where the module does not exist
    class_name, arguments = MODEL_CLASS_ARGUMENTS[name]
    small = {'n_hidden': SMALL['n_hidden'], 'n_layers': SMALL['n_layers'], 'n_latent': SMALL['latent_size'],
             'memory_mode': 'CPU', 'compile_model': False}
    return getattr(piano.model, class_name)(make_adata(), **small, **arguments, **changes)


def saved_random_state(model, folder):
    """Return the random state after building that model's save in folder holds (a numpy uint8 array)."""
    model.save(str(folder))
    return torch.load(folder / STATE_FILE, weights_only=True)['random_state'].numpy()


def seed_cpu_generator(seed):
    """Seed torch's CPU generator only (torch.manual_seed would also reseed the CUDA generators)."""
    torch.random.default_generator.manual_seed(seed)


def construct(name, **changes):
    """
    The network of configuration name, constructed directly from its row's class with the literal sizes and the
    config's model settings (changes override them), drawing from torch's current CPU generator.
    """
    _, implementation_key, sizes = CONFIGURATIONS[name]
    model_kwargs = {**make_config(name).model_kwargs, **changes}
    network_class = ROWS[implementation_key]['network']
    if network_class in (EtudeKsiPsi, EtudeMuTheta):
        return network_class(**model_kwargs, **sizes)
    scvi_kwargs = ('n_hidden', 'latent_size', 'n_layers', 'dropout_rate', 'distribution')
    return network_class(**sizes, **{key: model_kwargs[key] for key in scvi_kwargs})


def reference(name, **changes):
    """
    construct(name, **changes) under a fork of torch's CPU generator seeded with SEED, and the generator's state right
    after it (a numpy uint8 array); the caller's generator is unchanged.
    """
    with torch.random.fork_rng(devices=[]):
        seed_cpu_generator(SEED)
        network = construct(name, **changes)
        state = torch.random.get_rng_state().numpy()
    return network, state


def assert_same_weights(first, second):
    """Assert that two networks have the same state dict, bit for bit, wherever each is."""
    first, second = first.state_dict(), second.state_dict()
    assert first.keys() == second.keys()
    for key in first:
        assert torch.equal(first[key].cpu(), second[key].cpu()), f'{key} differs'


# ---------------------------------------------------------------------------
# The table: each configuration's row, and its rows' pieces
# ---------------------------------------------------------------------------
def test_implementations_and_defaults_have_the_same_keys():
    assert set(MODEL_IMPLEMENTATIONS) == set(DEFAULTS_BY_IMPLEMENTATION)
    assert set(MODEL_IMPLEMENTATIONS) == set(ROWS)


@pytest.mark.parametrize('name', CONFIGURATIONS)
def test_each_configuration_maps_to_its_row(name):
    _, implementation_key, _ = CONFIGURATIONS[name]
    assert model_implementation(make_config(name).model) is MODEL_IMPLEMENTATIONS[implementation_key]


@pytest.mark.parametrize('implementation_key', ROWS)
def test_each_row_has_its_pieces(implementation_key):
    row, expected = MODEL_IMPLEMENTATIONS[implementation_key], ROWS[implementation_key]
    assert row.network is expected['network']
    assert row.network_arguments is expected['network_arguments']
    assert row.plan is plan_class(expected['plan'])
    assert row.encode_categorical is expected['encode_categorical']
    assert row.inference_batch_size == expected['inference_batch_size']
    assert row.inference_context is expected['inference_context']
    assert tuple(row.adata_checks) == expected['adata_checks']


# ---------------------------------------------------------------------------
# build_network: a seeded fork for an integer seed, the caller's generator for None
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', CONFIGURATIONS)
def test_build_network_with_a_seed_builds_the_rows_network(name):
    """
    With an integer seed: the row's class with the reference's initial weights, built in a seeded fork (so earlier
    draws do not matter and the caller's generator is unchanged), and the fork's state right after building.
    """
    config, encodings = make_inputs(name)
    expected, expected_state = reference(name)
    seed_cpu_generator(11)
    torch.rand(100)  # earlier draws of the caller
    before = torch.random.get_rng_state()

    network, state = build_network(config, encodings, SEED)

    assert type(network) is ROWS[CONFIGURATIONS[name][1]]['network']
    assert_same_weights(network, expected)
    assert isinstance(state, np.ndarray) and state.dtype == np.uint8
    np.testing.assert_array_equal(state, expected_state)
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize('name', ['piano-ksi-psi', 'scvi'])
def test_build_network_without_a_seed_draws_from_the_callers_generator(name):
    """Seed None builds from (and advances) the caller's generator: after seeding it with 3, as a seed of 3 builds."""
    config, encodings = make_inputs(name)
    expected, expected_state = reference(name)
    seed_cpu_generator(SEED)
    before = torch.random.get_rng_state()

    network, state = build_network(config, encodings, None)

    after = torch.random.get_rng_state()
    assert not torch.equal(after, before)
    assert_same_weights(network, expected)
    np.testing.assert_array_equal(state, after.numpy())
    np.testing.assert_array_equal(state, expected_state)


# ---------------------------------------------------------------------------
# The model classes: the reference's initial weights, and the state after building kept in every implementation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', ONE_PER_ROW)
def test_model_builds_the_rows_network_and_keeps_the_state_after_building(name, tmp_path):
    """
    A model class with random_seed=3 builds the reference's initial weights, and in every implementation its save holds
    the CPU generator's state right after building.
    """
    expected, expected_state = reference(name)

    model = make_model(name, random_seed=SEED)

    assert type(model.module) is ROWS[CONFIGURATIONS[name][1]]['network']
    assert_same_weights(model.module, expected)
    np.testing.assert_array_equal(saved_random_state(model, tmp_path / 'model'), expected_state)


def test_model_keeps_the_state_after_building_through_save_and_load(tmp_path):
    """A loaded model holds the state after building of the saved one (here PIANO's), which its own save keeps."""
    import piano.model  # Here, so this file is collected where the module does not exist
    _, expected_state = reference('piano-ksi-psi')
    model = make_model('piano-ksi-psi', random_seed=SEED)
    model.save(str(tmp_path / 'model'))

    loaded = piano.model.PIANO.load(str(tmp_path / 'model'), adata=make_adata(), accelerator='cpu')

    np.testing.assert_array_equal(saved_random_state(loaded, tmp_path / 'loaded'), expected_state)

def test_etude_module_api():
    # A caller can request latent representations without checking which network the model uses.
    assert issubclass(Etude, torch.nn.Module)
    assert issubclass(ExactEtudeSCVI, EtudeSCVI)
    assert not issubclass(EtudeMuTheta, EtudeKsiPsi)
    batch = torch.ones(3, 5)
    for network in (EtudeKsiPsi, EtudeMuTheta, EtudeSCVI, ExactEtudeSCVI):
        options = (dict(n_batch=1) if issubclass(network, EtudeSCVI) else
                   dict(n_total_covariate_dims=1, n_categorical_covariate_dims=1))
        module = network(input_size=4, n_hidden=8, latent_size=2, **options)
        assert isinstance(module, Etude)
        assert module.device == batch.device
        latents = module.get_latent_representation([batch[:2], batch[2:]])
        assert latents.shape == (3, 2)
        assert np.isfinite(latents).all()

@pytest.mark.parametrize('network', [EtudeSCVI, ExactEtudeSCVI])
def test_scvi_counterfactuals_are_unsupported(network):
    module = network(input_size=4, n_batch=1, n_hidden=8, latent_size=2)
    with pytest.raises(NotImplementedError, match='counterfactual') as error:
        module.get_counterfactuals([], mask=[0], counterfactuals=[1], mc_samples=2)
    assert network.__name__ in str(error.value)
