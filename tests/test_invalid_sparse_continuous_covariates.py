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
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 200
N_GENES = 50
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


# ---------------------------------------------------------------------------
# Helper: small counts with a batch and a sparse continuous ('drug', 'dose') covariate
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'drug': rng.choice(['A', 'B'], N_CELLS),
        'dose': rng.uniform(size=N_CELLS),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(adata):
    # SparseCPU is the only memory mode with sparse continuous covariates: the other modes raise at creation (#62)
    # before these checks run. Creating the model runs the checks, not training
    return piano.model.PIANO(
        adata, memory_mode='SparseCPU', compile_model=False, categorical_covariate_keys=['batch'],
        sparse_continuous_covariate_keys=[('drug', 'dose')], n_hidden=16, n_layers=1, n_latent=4,
    )


def train(model):
    """Train model for one epoch on the CPU and return it."""
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')
    return model


@pytest.mark.parametrize('column', ['drug', 'dose'], ids=['category', 'value'])
def test_missing_sparse_continuous_covariate_column_raises_when_the_model_is_created(column):
    # Previously creation passed and training failed with a bare KeyError, which did not say which AnnData or
    # argument named the column
    second = make_adata(seed=1)
    del second.obs[column]
    message = rf"adata 1\.obs has no column '{column}', which sparse_continuous_covariate_keys names"
    with pytest.raises(ValueError, match=message):
        make_model([make_adata(), second])


@pytest.mark.parametrize('invalid_value', [np.nan, np.inf, -np.inf, 1e39], ids=['nan', 'inf', '-inf', 'float32_overflow'])
def test_invalid_sparse_continuous_value_raises_when_the_model_is_created(invalid_value):
    # Previously creation passed and training failed in the first epoch with torch's
    # "Expected parameter loc ... Normal ... Real()"
    adata = make_adata()
    adata.obs.loc['0', 'dose'] = invalid_value
    message = r"adata 0\.obs\['dose'\] has [01] NaN and [01] infinite values, but continuous covariates must be finite"
    with pytest.raises(ValueError, match=message):
        make_model(adata)


def test_missing_value_in_nullable_value_column_raises():
    adata = make_adata()
    adata.obs['dose'] = adata.obs['dose'].astype('Float64')
    adata.obs.loc['0', 'dose'] = pd.NA
    with pytest.raises(ValueError, match=r"adata 0\.obs\['dose'\] has 1 NaN and 0 infinite values"):
        make_model(adata)


def test_error_names_the_adata_with_invalid_values():
    second = make_adata(seed=1)
    second.obs.loc['5', 'dose'] = np.nan
    with pytest.raises(ValueError, match=r"adata 1\.obs\['dose'\] has 1 NaN"):
        make_model([make_adata(), second])


def test_valid_sparse_continuous_covariates_train():
    # Coverage: finite values pass the checks and train for one epoch
    model = train(make_model(make_adata()))
    assert np.isfinite(model.get_latent_representation()).all()


NON_NUMERIC_DOSES = {
    'object_strings': lambda dose: dose.astype(object).where(dose.index != '0', 'abc'),
    'object_number_like_strings': lambda dose: dose.astype(str).astype(object),
    'object_floats': lambda dose: dose.astype(object),
    'string_dtype': lambda dose: dose.astype(str).astype('string'),
    'numeric_categorical': lambda dose: (dose * 10).round().astype('category'),
    'bool': lambda dose: dose > 0.5,
    'nullable_boolean': lambda dose: (dose > 0.5).astype('boolean'),
    'complex': lambda dose: dose.astype(np.complex64),
}


@pytest.mark.parametrize('make_dose', NON_NUMERIC_DOSES.values(), ids=NON_NUMERIC_DOSES.keys())
def test_non_numeric_sparse_continuous_value_dtype_raises_when_the_model_is_created(make_dose):
    # Previously 'abc' failed in training with numpy's "could not convert string to float: 'abc'", naming no column, and
    # number-like strings, string dtype, bools and numeric categories trained without error
    adata = make_adata()
    adata.obs['dose'] = make_dose(adata.obs['dose'])
    with pytest.raises(
        ValueError, match=r"adata 0\.obs\['dose'\] has dtype .*, but continuous covariates must be numbers \(float or int\)",
    ) as error:
        make_model(adata)
    # A value column cannot become a categorical covariate, so the advice must not suggest it
    assert 'categorical_covariate_keys' not in str(error.value)


def test_dtype_is_checked_before_values():
    # A categorical value column that also holds a NaN gets the dtype error, which is the one to fix first
    adata = make_adata()
    adata.obs['dose'] = (adata.obs['dose'] * 10).round().astype('category')
    adata.obs.loc['0', 'dose'] = np.nan
    with pytest.raises(ValueError, match=r"has dtype .*, but continuous covariates must be numbers"):
        make_model(adata)


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'int64', 'uint8', 'Float64', 'Int64'])
def test_numeric_sparse_continuous_value_dtypes_are_accepted(dtype):
    # Coverage: floats in any precision, signed and unsigned ints, and nullable floats and ints without missing values
    # pass the checks and train for one epoch
    adata = make_adata()
    adata.obs['dose'] = (adata.obs['dose'] * 10).round().astype(dtype)  # Non-negative whole numbers for uint8 and Int64
    model = train(make_model(adata))
    assert np.isfinite(model.get_latent_representation()).all()


@pytest.fixture(scope='module')
def trained_model():
    # One epoch in SparseCPU mode
    return train(make_model(make_adata()))


def drop_drug(adata):
    del adata.obs['drug']


def drop_dose(adata):
    del adata.obs['dose']


def make_dose_non_numeric(adata):
    adata.obs['dose'] = adata.obs['dose'].astype(object)
    adata.obs.loc['0', 'dose'] = 'abc'


def make_dose_nan(adata):
    adata.obs.loc['0', 'dose'] = np.nan


QUERY_METHODS = {
    'latent': lambda model, query: model.get_latent_representation(adata=query),
    'counterfactual': lambda model, query: model.get_counterfactuals(adata=query, covariates='marginal'),
}


@pytest.mark.parametrize('method', QUERY_METHODS.values(), ids=QUERY_METHODS.keys())
@pytest.mark.parametrize('make_invalid, message', [
    (drop_drug, r"adata query\.obs has no column 'drug', which sparse_continuous_covariate_keys names"),
    (drop_dose, r"adata query\.obs has no column 'dose', which sparse_continuous_covariate_keys names"),
    (make_dose_non_numeric, r"adata query\.obs\['dose'\] has dtype .*, but continuous covariates must be numbers \(float or int\)"),
    (make_dose_nan, r"adata query\.obs\['dose'\] has 1 NaN and 0 infinite values, but continuous covariates must be finite"),
], ids=['missing_category', 'missing_value', 'non_numeric', 'nan'])
def test_invalid_query_sparse_continuous_covariate_raises(trained_model, method, make_invalid, message):
    # Previously a bare KeyError or numpy error from building the query dataset, or, for NaN, non-finite counterfactuals
    query = make_adata(seed=2)
    make_invalid(query)
    with pytest.raises(ValueError, match=message):
        method(trained_model, query)


def test_nan_value_of_unseen_category_in_query_raises(trained_model):
    # Every query cell is checked, also one whose category was not seen in training: its encoding is all zeros, so the
    # value is not used, but one rule for all cells needs no category lookup
    # (unseen categories: test_unseen_sparse_categories.py)
    query = make_adata(seed=2)
    query.obs.loc['0', 'drug'] = 'C'
    query.obs.loc['0', 'dose'] = np.nan
    with pytest.raises(ValueError, match=r"adata query\.obs\['dose'\] has 1 NaN and 0 infinite values"):
        trained_model.get_latent_representation(adata=query)


def read_backed(adata, tmp_path):
    adata.write_h5ad(tmp_path / 'query.h5ad')
    return ad.read_h5ad(tmp_path / 'query.h5ad', backed='r')


@pytest.mark.parametrize('memory_mode', [
    'CPU', 'backed', pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU),
])
def test_invalid_query_sparse_continuous_value_is_refused_in_every_memory_mode(trained_model, memory_mode, tmp_path):
    # No memory mode gives latents of a query with a NaN dose (the encoder reads only genes, so they would be finite):
    # a model with sparse continuous covariates reads queries only in SparseCPU, where the values are checked (above),
    # and refuses the other memory modes before reading the query
    query = make_adata(seed=2)
    query.obs.loc['0', 'dose'] = np.nan
    if memory_mode == 'backed':
        query = read_backed(query, tmp_path)
    with pytest.raises(ValueError, match="only memory_mode='SparseCPU' reads"):
        trained_model.get_latent_representation(adata=query, memory_mode=memory_mode)


def test_valid_query_gives_finite_results(trained_model):
    # Coverage: a query with finite sparse continuous covariates passes the checks
    query = make_adata(seed=2)
    assert np.isfinite(trained_model.get_latent_representation(adata=query)).all()
    assert np.isfinite(trained_model.get_counterfactuals(adata=query, covariates='marginal')).all()


def test_valid_query_with_unseen_category_passes_the_checks(trained_model):
    # Coverage: these checks read only the value column, so an unseen category with a finite value passes them; the
    # unseen category itself only warns where its covariate is not used (test_unseen_sparse_categories.py)
    query = make_adata(seed=2)
    query.obs.loc['0', 'drug'] = 'C'
    with pytest.warns(UserWarning, match='not seen in training'):
        assert np.isfinite(trained_model.get_latent_representation(adata=query)).all()
    with pytest.warns(UserWarning, match='not seen in training'):
        assert np.isfinite(trained_model.get_counterfactuals(adata=query, covariates={'drug': {}})).all()
