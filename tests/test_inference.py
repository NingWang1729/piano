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

import importlib
import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano.core import counterfactuals
from piano.core.config import build_config
from piano.core.model_factory import model_implementation
from piano.core.training_data import encode_covariates
from piano.utils.covariates import encode_categorical_covariates
from settings_helpers import config_arguments

# Expected values: the counterfactual encodings written out as literals, and latents and counterfactual counts compared
# bit for bit with the model classes' calls.

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')

# The counts of the 8 cells (rows) and 4 genes of make_adata
COUNTS = np.array([
    [1, 0, 0, 3], [3, 1, 1, 2], [1, 0, 2, 3], [2, 0, 2, 3], [1, 1, 1, 0], [1, 2, 1, 0], [0, 1, 0, 0], [1, 0, 1, 1],
], dtype=np.float32)
GENES = ['gene_0', 'gene_1', 'gene_2', 'gene_3']
# The warning of query_dataset for a query whose genes are not the training genes in their order
GENE_SUBSET_WARNING = (
    "adata has other genes than the model's, or another order: only the model's genes (var_names), in its order, are "
    "used"
)

# Small explicit settings on the CPU, so the cases are cheap and the default network is not built
SMALL = {
    'n_hidden': 8, 'n_layers': 1, 'latent_size': 2, 'batch_size': 4, 'max_epochs': 1, 'memory_mode': 'CPU',
    'compile_model': False, 'deterministic': False, 'early_stopping': False, 'outdir': None, 'random_seed': 3,
}
# PIANO mode with every kind of covariate: two categorical (int labels; str labels with the unlabeled value), one
# continuous and one sparse continuous (int categories), which needs the SparseCPU memory mode
ALL_COVARIATES = {
    'categorical_covariate_keys': ['cls', 'tissue'], 'continuous_covariate_keys': ['age'],
    'sparse_continuous_covariate_keys': [('drug', 'dose')], 'memory_mode': 'SparseCPU',
}
# The configurations whose latents are compared with the model classes': PIANO, fast and exact scVI modes
LATENT_CONFIGURATIONS = {
    'piano': {'categorical_covariate_keys': ['cls', 'tissue'], 'continuous_covariate_keys': ['age']},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch', 'categorical_covariate_keys': ['cls']},
    'scvi-exact': {'mode': 'scvi', 'exact': True, 'batch_key': 'batch', 'categorical_covariate_keys': ['cls']},
}

# The covariate columns of ALL_COVARIATES, in the network's order: cls ('1', '10', '2': labels sorted as str), tissue
# ('x', 'y'; 'Unknown' is the unlabeled value), age, then drug's categories 1, 2, 3
N_COLUMNS = 9


# ---------------------------------------------------------------------------
# Helpers: the module under test, a small AnnData, its Config and encodings, a small model
# ---------------------------------------------------------------------------
@pytest.fixture
def inference():
    """The module under test, imported here so that its absence fails only the tests that use it."""
    return importlib.import_module('piano.core.inference')


@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend that no CUDA GPU is available, so the fallbacks are tested on GPU nodes too."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def make_adata():
    """COUNTS in X (CSR) with obs columns batch (a/b/c), cls (int), tissue (str with 'Unknown'), age, drug and dose."""
    obs = pd.DataFrame({
        'batch': np.array(['b', 'a', 'b', 'a', 'c', 'c', 'a', 'b'], dtype=object),
        'cls': np.array([2, 10, 2, 10, 1, 1, 2, 10]),
        'tissue': np.array(['x', 'Unknown', 'y', 'x', 'x', 'y', 'Unknown', 'x'], dtype=object),
        'age': np.arange(8, dtype=np.float64),
        'drug': np.array([3, 1, 3, 1, 2, 2, 3, 1]),
        'dose': np.linspace(0.0, 1.0, 8),
    }, index=[f'cell_{i}' for i in range(8)])
    adata = ad.AnnData(X=csr_matrix(COUNTS), obs=obs)
    adata.var_names = GENES
    return adata


def make_config(**changes):
    """Return the Config of a model on make_adata's 8 cells with SMALL settings and changes, from build_config."""
    return build_config(8, **config_arguments(**{**SMALL, **changes}))[0]


def make_encodings(config):
    """The encodings of make_adata for config, numbered as PIANO and fast scVI modes number them."""
    return encode_covariates([make_adata()], config, encode_categorical_covariates)


# SMALL's network and torch settings under the model classes' names
MODEL_SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 2, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 3}
# The model's settings its inference reads: the covariates, the memory mode and the torch settings
INFERENCE_SETTINGS = ('batch_key', 'categorical_covariate_keys', 'continuous_covariate_keys',
                      'sparse_continuous_covariate_keys', 'memory_mode', 'matmul_precision', 'exact')


def make_model(name, **changes):
    """Return a small model of the configuration name of LATENT_CONFIGURATIONS with changes, built on make_adata."""
    arguments = {key: value for key, value in {**LATENT_CONFIGURATIONS[name], **changes}.items() if key != 'mode'}
    model_class = piano.model.PIANO if name == 'piano' else piano.model.SCVI
    return model_class(make_adata(), **{**MODEL_SMALL, **arguments})


def model_config(model):
    """Return the Config of model's inference, built by build_config from its settings view."""
    mode = 'piano' if isinstance(model, piano.model.PIANO) else 'scvi'
    settings = {name: model.settings[name] for name in INFERENCE_SETTINGS if name in model.settings}
    return make_config(mode=mode, **settings)


def model_encodings(config):
    """Return the encodings of make_adata for config, numbered as config's implementation numbers them."""
    return encode_covariates([make_adata()], config, model_implementation(config.model).encode_categorical)


def loader_over(inference, config, device, batch_size=3):
    """
    Return an inference loader over make_adata as a query of a model with config on device, in its memory mode,
    without workers.
    """
    memory_mode = config.data.memory_mode
    dataset = inference.query_dataset(make_adata(), memory_mode, config, model_encodings(config))
    return inference.inference_loader(dataset, batch_size, memory_mode, 0, device)


def cpu_query_dataset(inference, memory_mode='CPU'):
    """make_adata as a query dataset in memory_mode, for a Config with SMALL settings (no covariates)."""
    config = make_config(memory_mode=memory_mode)
    return inference.query_dataset(make_adata(), memory_mode, config, make_encodings(config))


def encoded(covariates):
    """The (mask, values) of covariates (a dict) for ALL_COVARIATES' encodings."""
    return counterfactuals.counterfactual_mask_and_values(covariates, make_encodings(make_config(**ALL_COVARIATES)))


def raised_message(call):
    """The message of the ValueError that call() raises."""
    with pytest.raises(ValueError) as error:
        call()
    return str(error.value)


@pytest.fixture
def caller_settings():
    """Set torch's matmul precision and cuDNN benchmark flag to values no Config uses, and restore them afterwards."""
    precision, benchmark = torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark
    torch.set_float32_matmul_precision('medium')
    torch.backends.cudnn.benchmark = False
    yield {'matmul_precision': 'medium', 'cudnn_benchmark': False}
    torch.set_float32_matmul_precision(precision)
    torch.backends.cudnn.benchmark = benchmark


# ---------------------------------------------------------------------------
# counterfactual_mask_and_values: the mask (0 where covariates replace a column) and the values put there
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('covariates, expected_mask, expected_values', [
    # Nothing replaced: every column keeps the cells' own values
    ({}, [1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0]),
    # One label is one-hot; the int 10 matches the label '10'; a continuous value replaces its column
    ({'cls': 10, 'age': 2.5}, [0, 0, 0, 1, 1, 0, 1, 1, 1], [0, 1, 0, 0, 0, 2.5, 0, 0, 0]),
    # k labels get 1/k each; the unlabeled value is all zeros
    ({'tissue': ['x', 'y']}, [1, 1, 1, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0.5, 0.5, 0, 0, 0, 0]),
    ({'tissue': 'Unknown'}, [1, 1, 1, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ({'cls': ['1', 'Unknown']}, [0, 0, 0, 1, 1, 1, 1, 1, 1], [0.5, 0, 0, 0, 0, 0, 0, 0, 0]),
    # A sparse continuous covariate: the given categories get their values, the others 0; None or {} sets all to 0
    ({'drug': {3: 0.5, 1: 2}}, [1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 2, 0, 0.5]),
    ({'drug': None}, [1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ({'drug': {}}, [1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0]),
], ids=['nothing', 'one-label-and-continuous', 'two-labels', 'unlabeled', 'label-and-unlabeled', 'sparse',
        'sparse-none', 'sparse-empty'])
def test_counterfactual_mask_and_values_of_a_dict(covariates, expected_mask, expected_values):
    mask, values = encoded(covariates)
    assert mask.dtype == np.float32 and values.dtype == np.float32
    np.testing.assert_array_equal(mask, np.float32(expected_mask))
    np.testing.assert_array_equal(values, np.float32(expected_values))


def test_marginal_categorical_values_equal_the_marginal_covariates():
    # covariates='marginal' (the encodings' marginal mask and values) is 'marginal' for every categorical key
    encodings = make_encodings(make_config(**ALL_COVARIATES))
    mask, values = counterfactuals.counterfactual_mask_and_values({'cls': 'marginal', 'tissue': 'marginal'}, encodings)
    np.testing.assert_array_equal(mask, encodings.marginal_counterfactual_mask)
    np.testing.assert_array_equal(values, encodings.marginal_counterfactual_values)
    np.testing.assert_array_equal(values[:3], np.full(3, 1 / 3, dtype=np.float32))


def test_counterfactual_mask_and_values_without_covariates():
    # No covariate columns: an empty mask and values, for a dict as for 'marginal'
    encodings = make_encodings(make_config())
    mask, values = counterfactuals.counterfactual_mask_and_values({}, encodings)
    assert mask.shape == values.shape == (0,)
    assert mask.dtype == values.dtype == np.float32
    mask, values = counterfactuals.counterfactual_mask_and_values('marginal', encodings)
    assert mask.shape == values.shape == (0,)
    assert mask.dtype == values.dtype == np.float32


def test_marginal_mask_and_values_are_the_encodings():
    # 'marginal' averages every categorical covariate over its categories and keeps the other covariates
    encodings = make_encodings(make_config(**ALL_COVARIATES))
    mask, values = counterfactuals.counterfactual_mask_and_values('marginal', encodings)
    assert mask.dtype == np.float32 and values.dtype == np.float32
    np.testing.assert_array_equal(mask, encodings.marginal_counterfactual_mask)
    np.testing.assert_array_equal(values, encodings.marginal_counterfactual_values)


@pytest.mark.parametrize('labels', [np.array(['x', 'y']), pd.Series(['x', 'y']), pd.Categorical(['x', 'y'])],
                         ids=['numpy', 'series', 'categorical'])
def test_counterfactual_labels_as_an_array_get_1_over_k_each(labels):
    # Behavior change: an array of several labels used to raise numpy's 'truth value of an array is ambiguous' error
    mask, values = encoded({'tissue': labels})
    np.testing.assert_array_equal(mask, np.float32([1, 1, 1, 0, 0, 1, 1, 1, 1]))
    np.testing.assert_array_equal(values, np.float32([0, 0, 0, 0.5, 0.5, 0, 0, 0, 0]))


def test_one_element_array_holding_marginal_is_the_label_marginal():
    # Behavior change: np.array(['marginal']) used to be the marginal; now it is the label, as ['marginal'] already was
    expected = raised_message(lambda: encoded({'tissue': ['marginal']}))
    assert expected.startswith("Invalid value 'marginal' for covariate 'tissue'")
    assert raised_message(lambda: encoded({'tissue': np.array(['marginal'])})) == expected


def test_counterfactual_takes_labels_as_a_numpy_array():
    # End to end: the same counts as the list of the same labels
    model = make_model('piano')
    np.testing.assert_array_equal(model.get_counterfactuals(covariates={'tissue': np.array(['x', 'y'])}),
                                  model.get_counterfactuals(covariates={'tissue': ['x', 'y']}))


def test_canonical_counterfactual_covariates_list_the_categorical_labels():
    # Each categorical covariate's labels become a list, read once; 'marginal' and the other covariates stay as given
    config = make_config(**ALL_COVARIATES)
    covariates = {'cls': (label for label in ['1', '2']), 'tissue': 'x', 'age': 1.5, 'drug': {3: 0.5}}
    assert counterfactuals.canonical_counterfactual_covariates(covariates, config) == {
        'cls': ['1', '2'], 'tissue': ['x'], 'age': 1.5, 'drug': {3: 0.5},
    }
    assert counterfactuals.canonical_counterfactual_covariates({'cls': 'marginal'}, config) == {'cls': 'marginal'}
    for covariates in ['marginal', None]:
        assert counterfactuals.canonical_counterfactual_covariates(covariates, config) == covariates


def test_counterfactual_with_a_0d_array_label_raises_a_value_error():
    # Behavior change: a 0-dimensional array used to raise a bare TypeError ('iteration over a 0-d array')
    model = make_model('piano')
    message = raised_message(lambda: model.get_counterfactuals(covariates={'tissue': np.array('x')}))
    assert message == (
        "Categorical covariate 'tissue' got a 0-dimensional array (array('x', dtype='<U1')): pass the label itself, "
        "e.g. value.item(), or a list of labels"
    )


def test_counterfactual_label_that_is_not_a_training_label_raises():
    message = raised_message(lambda: encoded({'cls': [1, 7]}))
    assert message == (
        "Invalid value '7' for covariate 'cls': use one of the training labels ['1', '10', '2'], a list of them, or "
        "'marginal'"
    )


def test_unknown_sparse_category_raises():
    message = raised_message(lambda: encoded({'drug': {9: 0.5}}))
    assert message == "Unknown category '9' for sparse continuous covariate 'drug': use a category seen in training"


def test_non_numeric_sparse_value_raises():
    message = raised_message(lambda: encoded({'drug': {3: 'high'}}))
    assert message == "Value for category '3' in 'drug' must be numeric, got high"


# ---------------------------------------------------------------------------
# check_counterfactual_covariates, check_mc_samples, check_unseen_values_not_used: raise before any data is read
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('covariates', ['marginal', None, {}, {'cls': '1', 'age': 0.0, 'drug': {3: 1.0}}])
def test_check_counterfactual_covariates_passes(covariates):
    assert counterfactuals.check_counterfactual_covariates(covariates, make_config(**ALL_COVARIATES)) is None


@pytest.mark.parametrize('covariates, expected', [
    ('reconstruction', "covariates must be 'marginal', None or a dict mapping covariate keys to values, got "
                       "'reconstruction'"),
    (['cls'], "covariates must be 'marginal', None or a dict mapping covariate keys to values, got ['cls']"),
    ({'nope': 1}, "Unknown covariate keys ['nope'] in covariates; valid keys are ['cls', 'tissue', 'age', 'drug']"),
    ({'dose': 1.0}, "'dose' is the value column of sparse continuous covariate 'drug'; give counterfactual values as "
                    "{'drug': {category: value}}"),
    ({'cls': np.nan}, "Missing value in covariates for categorical covariate 'cls' (got nan): missing values are not "
                      "labels; pass the unlabeled value 'Unknown' to mean 'no label'"),
    # Several problems: the keys first, then missing values, then empty value lists
    ({'nope': 1, 'cls': []}, "Unknown covariate keys ['nope'] in covariates; valid keys are ['cls', 'tissue', 'age', "
                             "'drug']"),
    ({'tissue': [], 'cls': [np.nan]}, "Missing value in covariates for categorical covariate 'cls' (got [nan]): "
                                      "missing values are not labels; pass the unlabeled value 'Unknown' to mean "
                                      "'no label'"),
])
def test_check_counterfactual_covariates_raises(covariates, expected):
    config = make_config(**ALL_COVARIATES)
    assert raised_message(lambda: counterfactuals.check_counterfactual_covariates(covariates, config)) == expected


def empty_values_error(got):
    """The error for no values (an empty iterable) of categorical covariate cls, given as got (its repr)."""
    return (
        f"No values in covariates for categorical covariate 'cls' (got {got}): give a training label, a list of them, "
        f"or 'marginal'"
    )


@pytest.mark.parametrize('values, got', [
    ([], '[]'), ((), '()'), (np.array([], dtype=object), 'array([], dtype=object)'),
], ids=['list', 'tuple', 'array'])
def test_empty_categorical_values_raise_a_value_error(values, got):
    # Behavior change: no values (an empty list, tuple or array) used to fail an assert (AssertionError) after the data
    # were loaded
    config = make_config(**ALL_COVARIATES)
    message = raised_message(lambda: counterfactuals.check_counterfactual_covariates({'cls': values}, config))
    assert message == empty_values_error(got)


def test_counterfactual_with_empty_values_raises_a_value_error():
    # The training cells and valid settings, so nothing else raises (the code before this check failed an assert in
    # the encoder, after the dataset was built)
    model = make_model('piano', categorical_covariate_keys=['cls'], continuous_covariate_keys=None)
    message = raised_message(lambda: model.get_counterfactuals(covariates={'cls': []}))
    assert message == empty_values_error('[]')


def test_counterfactual_with_empty_values_raises_before_reading_data():
    # The query lacks the continuous covariate column and mc_samples is negative, which later checks refuse: the empty
    # list is refused first, before the query is read
    model = make_model('piano', categorical_covariate_keys=['cls'], continuous_covariate_keys=['age'])
    query = make_adata()
    del query.obs['age']
    message = raised_message(lambda: model.get_counterfactuals(query, covariates={'cls': []}, mc_samples=-1))
    assert message == empty_values_error('[]')


def test_counterfactual_checks_covariates_before_mc_samples():
    model = make_model('piano', categorical_covariate_keys=['cls'], continuous_covariate_keys=None)
    message = raised_message(lambda: model.get_counterfactuals(covariates='bad', mc_samples=-1))
    assert message == "covariates must be 'marginal', None or a dict mapping covariate keys to values, got 'bad'"


@pytest.mark.parametrize('mc_samples', [0, 1, 5])
def test_check_mc_samples_passes(mc_samples, inference):
    assert inference.check_mc_samples(mc_samples) is None


def test_check_mc_samples_raises(inference):
    message = raised_message(lambda: inference.check_mc_samples(-1))
    assert message == "mc_samples must be 0 (posterior mean) or a positive number of posterior draws, not -1"


# The unseen query values of the cases below: categorical cls, sparse continuous drug
UNSEEN_CLS = {'cls': {'99': 2}}
UNSEEN_DRUG = {'drug': {7: 3}}
CLS_UNSEEN_ERROR = (
    "adata.obs column 'cls' of categorical_covariate_keys has values not seen in training ('99': 2 cells), and "
    "covariates does not replace this covariate, so those cells would be decoded as unlabeled ('Unknown'), not as "
    "their own category; pass covariates='marginal' or {'cls': <a training label, or 'marginal'>} to replace it, or "
    "relabel those cells"
)
DRUG_UNSEEN_ERROR = (
    "adata.obs column 'drug' of sparse_continuous_covariate_keys has values not seen in training (7: 3 cells), and "
    "covariates does not replace this covariate, so those cells would be encoded as zeros in every column of it, i.e. "
    "as untreated; pass covariates={'drug': {category: value}} or {'drug': {}} to replace it, or drop or relabel those "
    "cells"
)


@pytest.mark.parametrize('unseen_categorical, unseen_sparse, covariates', [
    ({}, {}, None),
    (UNSEEN_CLS, {}, 'marginal'),  # 'marginal' replaces every categorical covariate
    (UNSEEN_CLS, {}, {'cls': '1'}),
    (UNSEEN_CLS, UNSEEN_DRUG, {'cls': 'marginal', 'drug': {}}),
])
def test_check_unseen_values_not_used_passes(unseen_categorical, unseen_sparse, covariates):
    config = make_config(**ALL_COVARIATES)
    assert counterfactuals.check_unseen_values_not_used(unseen_categorical, unseen_sparse, covariates, config) is None


@pytest.mark.parametrize('unseen_categorical, unseen_sparse, covariates, expected', [
    (UNSEEN_CLS, {}, None, CLS_UNSEEN_ERROR),
    (UNSEEN_CLS, {}, {'age': 1.0}, CLS_UNSEEN_ERROR),
    ({}, UNSEEN_DRUG, 'marginal', DRUG_UNSEEN_ERROR),  # 'marginal' keeps every sparse continuous covariate
    (UNSEEN_CLS, UNSEEN_DRUG, None, DRUG_UNSEEN_ERROR),  # The sparse continuous covariates are checked first
])
def test_check_unseen_values_not_used_raises(unseen_categorical, unseen_sparse, covariates, expected):
    config = make_config(**ALL_COVARIATES)
    message = raised_message(
        lambda: counterfactuals.check_unseen_values_not_used(unseen_categorical, unseen_sparse, covariates, config)
    )
    assert message == expected


# ---------------------------------------------------------------------------
# query_dataset, inference_memory_mode, inference_loader
# ---------------------------------------------------------------------------
def test_query_dataset_uses_the_training_genes_in_order(inference):
    config = make_config()
    query = make_adata()
    query = query[:, query.var_names[::-1]].copy()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        dataset = inference.query_dataset(query, 'CPU', config, make_encodings(config))
    assert [str(warning.message) for warning in record] == [GENE_SUBSET_WARNING]
    # Without covariates the rows are the counts, in the training genes' order
    np.testing.assert_array_equal(np.asarray(dataset[np.arange(8)].cpu()), COUNTS)


@pytest.mark.parametrize('memory_mode, expected', [(None, 'SparseCPU'), ('cpu', 'CPU'), ('backed', 'backed')])
def test_inference_memory_mode(memory_mode, expected, inference):
    # None is the Config's memory mode; another is taken in any case
    assert inference.inference_memory_mode(memory_mode, make_config(**ALL_COVARIATES)) == expected


@pytest.mark.parametrize('memory_mode, fallback', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU')])
def test_inference_memory_mode_falls_back_without_a_gpu(memory_mode, fallback, inference, no_gpu):
    with pytest.warns(UserWarning, match=f"memory_mode='{memory_mode}' needs a CUDA GPU"):
        assert inference.inference_memory_mode(memory_mode, make_config()) == fallback


@pytest.mark.parametrize('num_workers, memory_mode, expected', [
    (4, 'GPU', 0), (4, 'SparseGPU', 0), (0, 'GPU', 0), (4, 'CPU', 4), (4, 'SparseCPU', 4), (4, 'backed', 4),
    (0, 'CPU', 0),
])
def test_inference_loader_workers(num_workers, memory_mode, expected, inference):
    # GPU memory modes hold CUDA tensors, which worker processes cannot use. The loader is only built, not read, so a
    # CPU dataset serves every memory mode
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = inference.inference_loader(cpu_query_dataset(inference), 3, memory_mode, num_workers, 'cpu')
    assert loader.num_workers == expected


def test_inference_loader_warns_of_workers_in_a_gpu_memory_mode(inference):
    with pytest.warns(UserWarning, match="using num_workers=0 for this call instead of num_workers=4"):
        inference.inference_loader(cpu_query_dataset(inference), 3, 'GPU', 4, 'cpu')


@pytest.mark.parametrize('memory_mode, device, expected', [
    ('SparseCPU', 'cuda', 2), ('SparseCPU', 'cuda:0', 2), ('SparseCPU', 'cpu', 0), ('CPU', 'cuda', 0),
    ('backed', 'cpu', 0),
])
def test_inference_loader_resolves_auto_for_the_models_device(memory_mode, device, expected, inference, monkeypatch):
    # The same rule as training, with the call's memory mode and the device of the model's network. The loader is
    # only built, not read, so no GPU is needed
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(16)), raising=False)
    loader = inference.inference_loader(cpu_query_dataset(inference), 3, memory_mode, 'auto', device)
    assert loader.num_workers == expected


@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
def test_inference_loader_takes_auto_in_a_gpu_memory_mode_without_a_warning(memory_mode, inference):
    # 'auto' asks for no number of workers, so using none in GPU memory changes nothing the caller asked for
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        loader = inference.inference_loader(cpu_query_dataset(inference), 3, memory_mode, 'auto', 'cuda')
    assert loader.num_workers == 0
    assert record == []


def test_inference_loader_reads_every_cell_once_in_order(inference):
    dataset = cpu_query_dataset(inference)
    loader = inference.inference_loader(dataset, 3, 'CPU', 0, 'cpu')
    batches = [batch.cpu().numpy() for batch in loader]
    # Minibatches of batch_size, the last one smaller (not dropped), in the cells' order (not shuffled)
    assert [len(batch) for batch in batches] == [3, 3, 2]
    np.testing.assert_array_equal(np.vstack(batches), np.asarray(dataset[np.arange(8)].cpu()))


def test_inference_loader_keeps_workers_in_a_cpu_memory_mode(inference):
    dataset = cpu_query_dataset(inference)
    assert inference.inference_loader(dataset, 3, 'CPU', 2, 'cpu').num_workers == 2


@GPU
def test_inference_loader_uses_no_workers_in_a_gpu_memory_mode(inference):
    dataset = cpu_query_dataset(inference, 'GPU')
    with pytest.warns(UserWarning, match='num_workers=0'):
        assert inference.inference_loader(dataset, 3, 'GPU', 2, 'cpu').num_workers == 0


# ---------------------------------------------------------------------------
# Compare public inference with the network and check the settings used during each call.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', list(LATENT_CONFIGURATIONS))
def test_inference_accepts_batches_of_one_cell(name):
    model = make_model(name)
    adata = make_adata()
    latents = model.get_latent_representation(adata, batch_size=1, mc_samples=0)
    assert latents.shape == (adata.n_obs, MODEL_SMALL['n_latent'])


@pytest.mark.parametrize('mc_samples', [0, 1, 2])
@pytest.mark.parametrize('name', list(LATENT_CONFIGURATIONS))
def test_latent_representation_equals_the_model_classes(name, mc_samples, inference):
    model = make_model(name)
    config = model_config(model)
    # The same draws for mc_samples > 0: the global generator is seeded before each call
    torch.manual_seed(0)
    expected = model.get_latent_representation(make_adata(), batch_size=3, mc_samples=mc_samples)
    torch.manual_seed(0)
    loader = loader_over(inference, config, model.module.device)
    latents = model.module.get_latent_representation(loader, mc_samples=mc_samples)
    assert latents.dtype == np.float32 and latents.shape == (8, MODEL_SMALL['n_latent'])
    np.testing.assert_array_equal(latents, expected)


@pytest.mark.parametrize('settings, covariates, mc_samples', [
    (LATENT_CONFIGURATIONS['piano'], 'marginal', 0),
    (LATENT_CONFIGURATIONS['piano'], None, 0),
    (LATENT_CONFIGURATIONS['piano'], {'cls': '10', 'age': 1.5}, 0),
    (LATENT_CONFIGURATIONS['piano'], {'tissue': ['x', 'Unknown']}, 0),
    (LATENT_CONFIGURATIONS['piano'], {'cls': '10', 'age': 1.5}, 2),
    (ALL_COVARIATES, {'drug': {3: 0.5}, 'cls': ['1', '2']}, 0),
], ids=['marginal', 'reconstruction', 'one-label-and-continuous', 'labels', 'sampled', 'sparse'])
def test_counterfactual_counts_equal_the_model_classes(settings, covariates, mc_samples, inference):
    model = make_model('piano', **settings)
    config = model_config(model)
    # The same draws for mc_samples > 0: the global generator is seeded before each call
    torch.manual_seed(0)
    expected = model.get_counterfactuals(make_adata(), covariates=covariates, batch_size=3, mc_samples=mc_samples)
    mask, values = None, None  # A reconstruction decodes the cells' own covariates
    if covariates is not None:
        mask, values = counterfactuals.counterfactual_mask_and_values(covariates, model_encodings(config))
    torch.manual_seed(0)
    loader = loader_over(inference, config, model.module.device)
    counts = model.module.get_counterfactuals(loader, mask=mask, counterfactuals=values, mc_samples=mc_samples)
    assert counts.shape == (8, len(GENES))
    np.testing.assert_array_equal(counts, expected)

@pytest.mark.parametrize('name, precision, method', [
    ('piano', 'highest', 'get_latent_representation'),
    ('piano', 'high', 'get_latent_representation'),
    ('piano', 'highest', 'get_counterfactuals'),
    ('piano', 'high', 'get_counterfactuals'),
    ('scvi', 'highest', 'get_latent_representation'),
    ('scvi-exact', 'highest', 'get_latent_representation'),
])
def test_inference_settings_during_and_after_prediction(name, precision, method, monkeypatch,
                                                        caller_settings):
    model = make_model(name, matmul_precision=precision)
    observed = []

    def record_settings(*args, **kwargs):
        observed.append((torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark))
        return np.zeros((1, 1), dtype=np.float32)

    monkeypatch.setattr(model.module, method, record_settings)
    getattr(model, method)()
    assert observed == [(precision, name == 'scvi-exact')]
    assert torch.get_float32_matmul_precision() == caller_settings['matmul_precision']
    assert torch.backends.cudnn.benchmark == caller_settings['cudnn_benchmark']

def test_predict_copies_reused_batches_before_advancing(inference):
    from piano.nn._inference import predict_in_batches

    loader = inference.inference_loader(cpu_query_dataset(inference), 3, 'CPU', 0, 'cpu')
    buffer = np.empty((3, 1), dtype=np.float32)
    position = 0

    def predict(batch):
        nonlocal position
        buffer[:len(batch), 0] = np.arange(position, position + len(batch))
        position += len(batch)
        return buffer[:len(batch)]

    actual = predict_in_batches(loader, 'cpu', predict)
    np.testing.assert_array_equal(actual[:, 0], np.arange(len(loader.dataset)))

@pytest.mark.parametrize('has_mapper', [True, False])
def test_external_prediction_respects_sample(inference, has_mapper):
    from piano.nn._inference import predict_in_batches

    class Dataset:
        def __len__(self):
            pytest.fail("Sample size cannot be inferred from the full dataset")

    class Sample:
        dataset = Dataset()

        def __iter__(self):
            yield next(iter(inference.inference_loader(cpu_query_dataset(inference), 3, 'CPU', 0, 'cpu')))

    sample = Sample()
    if has_mapper:
        sample.map_batches = lambda predict: pytest.fail("Only model loaders may change traversal")
    result = predict_in_batches(sample, 'cpu', lambda batch: batch.cpu().numpy())
    np.testing.assert_array_equal(result, next(iter(sample)).numpy())
    assert result.base is None

def test_predict_uneven_stream():
    from piano.nn._inference import predict_in_batches

    values = torch.arange(22).reshape(11, 2).float()
    batches = iter(values.split([1, 2, 5, 3]))
    actual = predict_in_batches(batches, 'cpu', lambda batch: batch.numpy())
    np.testing.assert_array_equal(actual, values.numpy())

@pytest.mark.parametrize('order', [None, np.array([2, 0, 1])])
def test_known_prediction_count(order):
    from piano.core.loaders import map_ordered

    values = np.arange(4)[:, None]
    for size in (2, 4):
        with pytest.raises(ValueError, match='row'):
            map_ordered([values[:1], values[1:size]], lambda x: x, n_cells=3, order=order)
    actual = map_ordered([values[:2], values[2:3]], lambda x: x, n_cells=3, order=order)
    expected = values[:3] if order is None else values[np.argsort(order)]
    np.testing.assert_array_equal(actual, expected)
