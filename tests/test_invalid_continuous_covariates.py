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


import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 200
N_GENES = 50


# ---------------------------------------------------------------------------
# Helper: small counts with a batch and a continuous 'age' covariate
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'age': rng.normal(0.0, 1.0, N_CELLS),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(adata, class_name='PIANO', categorical_covariate_keys=('batch',)):
    """A small uncompiled model on adata with the 'age' covariate; creating it runs the checks, not training."""
    covariates = {'continuous_covariate_keys': ['age'], 'categorical_covariate_keys': list(categorical_covariate_keys)}
    if class_name == 'PIANO':
        covariates['memory_mode'] = 'SparseCPU'
    return getattr(piano.model, class_name)(adata, compile_model=False, n_hidden=16, n_layers=1, n_latent=4,
                                            **covariates)


def train(model):
    """Train model for one epoch on the CPU and return it."""
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')
    return model


@pytest.mark.parametrize('invalid_value', [np.nan, np.inf, -np.inf, 1e39], ids=['nan', 'inf', '-inf', 'float32_overflow'])
def test_invalid_continuous_covariate_raises_when_the_model_is_created(invalid_value):
    # Previously one NaN gave NaN losses from the first epoch, and training failed with an error from torch or with
    # "Expected state_dict to be dict-like, got <class 'NoneType'>"
    adata = make_adata()
    adata.obs.loc['0', 'age'] = invalid_value
    message = r"adata 0\.obs\['age'\] has [01] NaN and [01] infinite values, but continuous covariates must be finite"
    with pytest.raises(ValueError, match=message):
        make_model(adata)


def test_missing_value_in_nullable_column_raises():
    adata = make_adata()
    adata.obs['age'] = adata.obs['age'].astype('Float64')
    adata.obs.loc['0', 'age'] = pd.NA
    with pytest.raises(ValueError, match=r"adata 0\.obs\['age'\] has 1 NaN and 0 infinite values"):
        make_model(adata)


@pytest.mark.parametrize('class_name', ['PIANO', 'SCVI'])
def test_error_names_the_adata_with_invalid_values(class_name):
    second = make_adata(seed=1)
    second.obs.loc['5', 'age'] = np.nan
    with pytest.raises(ValueError, match=r"adata 1\.obs\['age'\] has 1 NaN"):
        make_model([make_adata(), second], class_name)


def test_valid_continuous_covariates_train():
    # Finite continuous covariates pass the check and train for one epoch
    model = train(make_model(make_adata()))
    assert np.isfinite(model.get_latent_representation()).all()


def test_missing_continuous_covariate_column_raises_when_the_model_is_created():
    # Previously a bare KeyError from pandas, which did not say which AnnData or argument named the column
    second = make_adata(seed=1)
    del second.obs['age']
    with pytest.raises(ValueError, match=r"adata 1\.obs has no column 'age', which continuous_covariate_keys names"):
        make_model([make_adata(), second])


NON_NUMERIC_AGES = {
    'object_strings': lambda age: age.astype(object).where(age.index != '0', 'abc'),
    'object_number_like_strings': lambda age: age.astype(str).astype(object),
    'object_floats': lambda age: age.astype(object),
    'string_dtype': lambda age: age.astype(str).astype('string'),
    'numeric_categorical': lambda age: age.round().astype('category'),
    'bool': lambda age: age > 0,
    'nullable_boolean': lambda age: (age > 0).astype('boolean'),
    'complex': lambda age: age.astype(np.complex64),
}


@pytest.mark.parametrize('make_age', NON_NUMERIC_AGES.values(), ids=NON_NUMERIC_AGES.keys())
def test_non_numeric_continuous_covariate_dtype_raises_when_the_model_is_created(make_age):
    # Previously strings failed with numpy's "could not convert string to float: 'abc'", and number-like strings,
    # categories and bools were accepted at creation, though object columns then failed in torch when training
    adata = make_adata()
    adata.obs['age'] = make_age(adata.obs['age'])
    with pytest.raises(
        ValueError, match=r"adata 0\.obs\['age'\] has dtype .*, but continuous covariates must be numbers \(float or int\)",
    ) as error:
        make_model(adata)
    if pd.api.types.is_bool_dtype(adata.obs['age']):
        assert 'categorical_covariate_keys' in str(error.value)


def test_dtype_is_checked_before_values():
    # A categorical column that also holds a NaN gets the dtype error, which is the one to fix first
    adata = make_adata()
    adata.obs['age'] = adata.obs['age'].round().astype('category')
    adata.obs.loc['0', 'age'] = np.nan
    with pytest.raises(ValueError, match=r"has dtype .*, but continuous covariates must be numbers"):
        make_model(adata)


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'int64', 'uint8', 'Float64', 'Int64'])
def test_numeric_continuous_covariate_dtypes_are_accepted(dtype):
    # Coverage: floats in any precision, signed and unsigned ints, and nullable floats and ints without missing values
    # pass the checks and train for one epoch (training reads the column into a float32 tensor)
    adata = make_adata()
    adata.obs['age'] = (adata.obs['age'].abs() * 10).round().astype(dtype)  # Non-negative whole numbers for uint8 and Int64
    model = train(make_model(adata))
    assert np.isfinite(model.get_latent_representation()).all()


def test_bool_column_is_accepted_as_categorical_covariate():
    # Coverage: the error message's advice for bool columns works
    adata = make_adata()
    adata.obs['old'] = adata.obs['age'] > 0
    make_model(adata, categorical_covariate_keys=['batch', 'old'])


@pytest.fixture(scope='module')
def trained_model():
    # One epoch in SparseCPU mode
    return train(make_model(make_adata()))


def drop_age(adata):
    del adata.obs['age']


def make_age_non_numeric(adata):
    adata.obs['age'] = adata.obs['age'].astype(object)
    adata.obs.loc['0', 'age'] = 'abc'


def make_age_nan(adata):
    adata.obs.loc['0', 'age'] = np.nan


QUERY_METHODS = {
    'latent': lambda model, query: model.get_latent_representation(adata=query),
    'counterfactual': lambda model, query: model.get_counterfactuals(adata=query, covariates='marginal'),
}


@pytest.mark.parametrize('method', QUERY_METHODS.values(), ids=QUERY_METHODS.keys())
@pytest.mark.parametrize('make_invalid, message', [
    (drop_age, r"adata query\.obs has no column 'age', which continuous_covariate_keys names"),
    (make_age_non_numeric, r"adata query\.obs\['age'\] has dtype .*, but continuous covariates must be numbers \(float or int\)"),
    (make_age_nan, r"adata query\.obs\['age'\] has 1 NaN and 0 infinite values, but continuous covariates must be finite"),
], ids=['missing_column', 'non_numeric', 'nan'])
def test_invalid_query_continuous_covariate_raises(trained_model, method, make_invalid, message):
    # Previously a KeyError or numpy error from building the query dataset, or, for NaN, NaN latents and counts
    query = make_adata(seed=2)
    make_invalid(query)
    with pytest.raises(ValueError, match=message):
        method(trained_model, query)


def test_valid_query_gives_finite_results(trained_model):
    # Coverage: a query with finite continuous covariates passes the checks
    query = make_adata(seed=2)
    assert np.isfinite(trained_model.get_latent_representation(adata=query)).all()
    assert np.isfinite(trained_model.get_counterfactuals(adata=query, covariates='marginal')).all()
