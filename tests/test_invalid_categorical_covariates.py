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


import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano import Composer
from test_count_storage import accelerator

N_CELLS = 200
N_GENES = 50
SMALL_MODEL = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 8}  # Fast to train; the covariate labels are what is tested
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
MEMORY_MODES = ['CPU', 'SparseCPU', 'backed', pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU)]


# ---------------------------------------------------------------------------
# Helpers: small counts with categorical 'batch' and 'donor' covariates
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'donor': rng.choice(['d1', 'd2', 'd3'], N_CELLS),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(adata, categorical_covariate_keys, memory_mode='CPU'):
    """A small uncompiled PIANO model on adata; creating it runs the checks, not training."""
    return piano.model.PIANO(adata, memory_mode=memory_mode, compile_model=False,
                             categorical_covariate_keys=categorical_covariate_keys, **SMALL_MODEL)


def train(model, memory_mode='CPU'):
    """Train model for one epoch in memory_mode and return it."""
    model.train(max_epochs=1, batch_size=64, accelerator=accelerator(memory_mode))
    return model


MIXED_TYPES_ERROR = r"adata {}\.obs\['{}'\] mixes value types"
MIXED_INT_FLOAT_WARNING = r"adata {}\.obs\['cov'\] .*int and float"


QUERY_METHODS = {
    'latent': lambda model, query: model.get_latent_representation(adata=query),
    'counterfactual': lambda model, query: model.get_counterfactual(adata=query, covariates='marginal'),
}


# ---------------------------------------------------------------------------
# Missing columns
# ---------------------------------------------------------------------------
def test_missing_categorical_covariate_column_raises_when_the_model_is_created():
    # Previously no error at creation; training then failed with a bare AssertionError from encode_categorical_covariates
    second = make_adata(seed=1)
    del second.obs['donor']
    with pytest.raises(ValueError, match=r"adata 1\.obs has no column 'donor', which categorical_covariate_keys names"):
        make_model([make_adata(), second], ['batch', 'donor'], 'SparseCPU')


@pytest.fixture(scope='module')
def trained_model():
    # One epoch in SparseCPU mode
    return train(make_model(make_adata(), ['batch', 'donor'], 'SparseCPU'))


@pytest.mark.parametrize('method', QUERY_METHODS.values(), ids=QUERY_METHODS.keys())
def test_missing_query_categorical_covariate_column_raises(trained_model, method):
    # Previously a bare KeyError from building the query dataset
    query = make_adata(seed=2)
    del query.obs['donor']
    with pytest.raises(ValueError, match=r"adata query\.obs has no column 'donor', which categorical_covariate_keys names"):
        method(trained_model, query)


# ---------------------------------------------------------------------------
# Labels: each cell is looked up by the value Series.unique() returns, as the encoding's labels are str() of those values
# ---------------------------------------------------------------------------
def make_covariate_adata(columns, seed=0):
    """A small count matrix whose obs holds the given columns, each repeated to N_CELLS values."""
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {key: values[np.arange(N_CELLS) % len(values)] for key, values in columns.items()},
        index=[str(i) for i in range(N_CELLS)],
    )
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def read_backed(adata, path):
    """Write adata to path and read it back backed, so its counts stay on disk."""
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


def train_covariate_model(adata, memory_mode, categorical_covariate_keys):
    return train(make_model(adata, categorical_covariate_keys, memory_mode), memory_mode)


@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_float32_categorical_covariate_trains_and_queries(memory_mode, tmp_path):
    # Previously KeyError '0.10000000149011612': cells were labelled by str() of the Python float they iterate as,
    # while the encoding uses str() of the float32 values from unique(), '0.1' and '0.2'
    columns = {'cov': np.array([0.1, 0.2], dtype=np.float32)}
    train, query = make_covariate_adata(columns, seed=0), make_covariate_adata(columns, seed=1)
    if memory_mode == 'backed':
        # Files go to the temporary directory from pytest
        train, query = read_backed(train, tmp_path / 'train.h5ad'), read_backed(query, tmp_path / 'query.h5ad')
    model = train_covariate_model(train, memory_mode, ['cov'])
    assert np.isfinite(model.get_latent_representation()).all()
    assert np.isfinite(model.get_counterfactual(covariates={'cov': '0.1'})).all()
    assert np.isfinite(model.get_latent_representation(query)).all()
    assert np.isfinite(model.get_counterfactual(query, covariates={'cov': '0.2'})).all()


def test_equal_int_and_float_values_share_a_label():
    # Previously KeyError '1.0': unique() returns 1 for both 1 and 1.0, so the encoding has no label '1.0'.
    # The column mixes int and float, so it also warns (see 'Mixed value types' below)
    columns = {'cov': np.array([1, 1.0, 2], dtype=object)}
    with pytest.warns(UserWarning, match=MIXED_INT_FLOAT_WARNING.format('0')):
        model = train_covariate_model(make_covariate_adata(columns), 'CPU', ['cov'])
    assert np.isfinite(model.get_counterfactual(covariates={'cov': '1'})).all()
    with pytest.raises(ValueError, match=r"Invalid value '1\.0' for covariate 'cov'"):
        model.get_counterfactual(covariates={'cov': '1.0'})


def test_labels_that_worked_before_are_unchanged():
    # Coverage: these columns already trained on master; the labels of their non-missing values stay the same
    # (missing values are encoded as unlabeled, tests/test_missing_categorical_values.py)
    columns = {
        'none_nan': np.array([None, np.nan, 'x'], dtype=object),
        'int_na': pd.array([1, pd.NA, 2], dtype='Int64'),
        'categorical_float32': pd.Categorical(np.array([0.1, 0.2], dtype=np.float32)),
    }
    model = train_covariate_model(make_covariate_adata(columns), 'CPU', list(columns))
    for key, label in [
        ('none_nan', 'x'), ('int_na', '1'), ('int_na', '2'), ('categorical_float32', '0.10000000149011612'),
    ]:
        assert np.isfinite(model.get_counterfactual(covariates={key: label})).all()


# ---------------------------------------------------------------------------
# Float columns: values that are not whole numbers usually measure a quantity, so they warn but are still used
# ---------------------------------------------------------------------------
NON_WHOLE_FLOAT_WARNING = r"adata {}\.obs\['cov'\] .*2 distinct.*continuous_covariate_keys"


def make_cov_model(adata, memory_mode='CPU'):
    """A model with the 'cov' column as its only categorical covariate; creating it runs the checks, not training."""
    return make_model(adata, ['cov'], memory_mode)


@pytest.mark.parametrize('values', [
    np.array([0.1, 0.2]), np.array([0.1, 0.2], dtype=np.float32), pd.Categorical([0.1, 0.2]),
], ids=['float64', 'float32', 'categorical_float64'])
def test_non_whole_float_categorical_covariate_warns_when_the_model_is_created(values):
    # Previously no warning
    adata = make_covariate_adata({'cov': values})
    with pytest.warns(UserWarning, match=NON_WHOLE_FLOAT_WARNING.format('0')):
        make_cov_model(adata)


def test_non_whole_float_query_categorical_covariate_warns():
    # Previously no warning; the model is trained on the same values, so the query is only warned about
    columns = {'cov': np.array([0.1, 0.2])}
    with pytest.warns(UserWarning, match=NON_WHOLE_FLOAT_WARNING.format('0')):
        model = make_cov_model(make_covariate_adata(columns, seed=0))
    train(model)
    with pytest.warns(UserWarning, match=NON_WHOLE_FLOAT_WARNING.format('query')):
        model.get_latent_representation(make_covariate_adata(columns, seed=1))


@pytest.mark.parametrize('values', [
    np.array([1.0, 2.0]), np.array([1.0, 2.0], dtype=np.float32), np.array([1.0, np.nan, 2.0]),
], ids=['float64', 'float32', 'float64_with_nan'])
def test_whole_float_categorical_covariate_does_not_warn(values):
    # Coverage: whole-number floats are often integer labels stored as floats; missing values are not checked
    # Only warnings naming the 'cov' column count: the model may warn about other things
    adata = make_covariate_adata({'cov': values})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        make_cov_model(adata)
    assert not cov_warnings(caught)


# ---------------------------------------------------------------------------
# Mixed value types: a column must hold one kind of value (number, str, bool, or one other Python type), as values of
# different kinds that look alike (1 and '1') share a label and values that are equal (1 and True) merge silently.
# Missing values and the unlabeled value are not a kind. A column that mixes only int and float warns.
# ---------------------------------------------------------------------------
def make_cov_composer(adata, outdir, memory_mode='CPU', **kwargs):
    """
    A Composer with the 'cov' column as its only categorical covariate; creating it runs the checks, not training. Only
    for a custom unlabeled value, which the model classes do not take (these tests go with that setting).
    """
    return Composer(
        adata, memory_mode=memory_mode, compile_model=False, categorical_covariate_keys=['cov'],
        max_epochs=1, batch_size=64, early_stopping=False, deterministic=False, outdir=str(outdir), n_hidden=16,
        n_layers=1, latent_size=8, **kwargs,
    )


def cov_warnings(caught):
    """
    The caught warnings that name the 'cov' column, other than the warning about its missing values (tested in
    test_missing_categorical_values.py).
    """
    return [
        str(w.message) for w in caught
        if re.search(r"\.obs\['cov'\]", str(w.message)) and not re.search(r"\.obs\['cov'\] has \d+ missing values", str(w.message))
    ]


@pytest.mark.parametrize('values, kinds', [
    (np.array([1, '1', 'b'], dtype=object), ['number', 'str']),
    (np.array([1, True, 2], dtype=object), ['number', 'bool']),
    (np.array(['a', True], dtype=object), ['str', 'bool']),
    (np.array([1, 1.0, True, '1', 'a'], dtype=object), ['number', 'bool', 'str']),
    (pd.Categorical([1, 'a']), ['number', 'str']),
    (np.array([b'1', '1'], dtype=object), ['bytes', 'str']),
    (np.array([pd.Timestamp('2020-01-01'), 'a'], dtype=object), ['Timestamp', 'str']),
    (np.array([1, 'a', np.nan, None], dtype=object), ['number', 'str']),
], ids=['int_str', 'int_bool', 'str_bool', 'int_float_bool_str', 'categorical_int_str', 'bytes_str', 'timestamp_str',
        'int_str_with_missing'])
def test_mixed_type_categorical_covariate_raises_when_the_model_is_created(values, kinds):
    # Previously accepted silently: 1 and '1' shared the label '1', True merged into 1, and the rest had no message.
    # The mixed column is in the second adata, so the message must name it; the first adata holds one kind
    first = make_covariate_adata({'cov': np.array([1, 2])}, seed=0)
    second = make_covariate_adata({'cov': values}, seed=1)
    with pytest.raises(ValueError, match=MIXED_TYPES_ERROR.format('1', 'cov')) as error:
        make_cov_model([first, second])
    for kind in kinds:
        assert kind in str(error.value)


def test_unlabeled_value_counts_as_a_kind_when_unlabeled_is_changed(tmp_path):
    # Previously accepted silently: 'Unknown' is exempt only as the unlabeled value, which here is '?'
    adata = make_covariate_adata({'cov': np.array([1, 2, 'Unknown'], dtype=object)})
    with pytest.raises(ValueError, match=MIXED_TYPES_ERROR.format('0', 'cov')):
        make_cov_composer(adata, tmp_path, unlabeled='?')


@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_mixed_type_categorical_covariate_raises_in_every_memory_mode(memory_mode, tmp_path):
    # Previously accepted silently. The check runs at model creation, before any memory-mode-specific work
    if memory_mode == 'backed':
        # h5ad cannot store a column of mixed types, so the column is set after reading; files go to tmp_path
        adata = read_backed(make_covariate_adata({'cov': np.array([1, 2])}), tmp_path / 'train.h5ad')
        adata.obs['cov'] = np.array([1, '1'] * (N_CELLS // 2), dtype=object)
    else:
        adata = make_covariate_adata({'cov': np.array([1, '1'], dtype=object)})
    with pytest.raises(ValueError, match=MIXED_TYPES_ERROR.format('0', 'cov')):
        make_cov_model(adata, memory_mode)


@pytest.mark.parametrize('method', QUERY_METHODS.values(), ids=QUERY_METHODS.keys())
def test_mixed_type_query_categorical_covariate_raises(trained_model, method):
    # Previously a bare KeyError '1': the cells with 1 got the label '1', which the encoding of 'donor' does not have
    query = make_covariate_adata({
        'batch': pd.Categorical(['a', 'b']), 'donor': np.array(['d1', 1], dtype=object),
    }, seed=2)
    with pytest.raises(ValueError, match=MIXED_TYPES_ERROR.format('query', 'donor')):
        method(trained_model, query)


@pytest.mark.parametrize('values', [
    np.array([1, 2, 'Unknown'], dtype=object),
    pd.Categorical([1, 2, 'Unknown']),
    np.array(['a', np.nan, None], dtype=object),
    np.array(['a', pd.NA, pd.NaT], dtype=object),
    np.array([1, np.nan, 2], dtype=object),
    pd.array([1, pd.NA, 2], dtype='Int64'),
    pd.Categorical(['a', 'b']),
    pd.Categorical(['a', 'b'], categories=['a', 'b', 1]),
    np.array([np.str_('a'), 'b'], dtype=object),
    np.array([np.int64(1), 2], dtype=object),
    np.array([True, False], dtype=object),
    np.array([b'a', b'b'], dtype=object),
], ids=['int_unlabeled', 'categorical_int_unlabeled', 'str_nan_none', 'str_na_nat', 'int_nan', 'Int64_na',
        'categorical_str', 'categorical_unused_int_category', 'numpy_str_and_str', 'numpy_int_and_int', 'bool', 'bytes'])
def test_single_type_categorical_covariates_are_accepted(values):
    # Coverage: these columns hold one kind of value once missing values and 'Unknown' are left out (the unlabeled
    # value is compared by str(), as the encoding drops it); unused categories of a pd.Categorical are not checked.
    # They neither raise nor warn about the 'cov' column
    adata = make_covariate_adata({'cov': values})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        make_cov_model(adata)
    assert not cov_warnings(caught)


def test_single_type_categorical_covariate_with_a_custom_unlabeled_value_is_accepted(tmp_path):
    # Coverage: the unlabeled value is compared by str(), so -1 is unlabeled for unlabeled='-1'
    adata = make_covariate_adata({'cov': np.array(['a', 'b', -1], dtype=object)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        make_cov_composer(adata, tmp_path, unlabeled='-1')
    assert not cov_warnings(caught)


@pytest.mark.parametrize('values', [
    np.array([1, 1.0, 2], dtype=object), np.array([1, 2.5], dtype=object),
], ids=['whole_float', 'non_whole_float'])
def test_mixed_int_float_categorical_covariate_warns_when_the_model_is_created(values):
    # Previously no warning: int and float are both numbers, so the column is used, but 1 and 1.0 share one label
    adata = make_covariate_adata({'cov': values})
    with pytest.warns(UserWarning, match=MIXED_INT_FLOAT_WARNING.format('0')):
        make_cov_model(adata)


def test_mixed_int_float_query_categorical_covariate_warns():
    # Previously no warning. 1.0 shares the label '1' with 1 (unique() returns 1 first), so the query still embeds
    model = train(make_cov_model(make_covariate_adata({'cov': np.array([1, 2])}, seed=0)))
    query = make_covariate_adata({'cov': np.array([1, 2, 1.0], dtype=object)}, seed=1)
    with pytest.warns(UserWarning, match=MIXED_INT_FLOAT_WARNING.format('query')):
        latent = model.get_latent_representation(query)
    assert np.isfinite(latent).all()
