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

# Tests of the model classes' rule for cells without a label: 'Unknown' (this exact string, case-sensitive) in
# batch_key or a categorical covariate marks a cell without a label for it, encoded as all zeros, and exact scVI mode
# needs a label in every cell. A missing value (NaN, None, pd.NA) is encoded the same way, with a warning. The
# messages model-class users see name 'Unknown' and only fixes the model classes can honor.

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano
import piano.model

N_CELLS = 64
N_GENES = 12
# Small explicit settings, CPU and uncompiled, so the tests run in seconds
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
TRAINING = {'max_epochs': 1, 'batch_size': 16, 'accelerator': 'cpu'}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}


def make_adata(batch=None, seed=0):
    """Small counts with a batch column of 'a' and 'b', or the labels given."""
    rng = np.random.default_rng(seed)
    if batch is None:
        batch = np.resize(['a', 'b'], N_CELLS)
    obs = pd.DataFrame({'batch': list(batch)}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def with_unknown(n_unknown=8, seed=0):
    """make_adata with the first n_unknown cells labelled 'Unknown'."""
    batch = np.resize(['a', 'b'], N_CELLS).astype(object)
    batch[:n_unknown] = 'Unknown'
    return make_adata(batch, seed)


def piano_warnings(record):
    """The warnings piano gave for this file's lines (piano points its warnings at the caller's line)."""
    return [str(w.message) for w in record if w.filename == __file__]


@pytest.mark.parametrize('name', list(CLASSES))
def test_unknown_cells_train_and_are_queried_without_a_warning(name):
    # End to end: build, train one epoch, latents of the training cells and of a query with 'Unknown' cells
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model = CLASSES[name](with_unknown(), batch_key='batch', **SMALL)
        model.train(**TRAINING)
        latent = model.get_latent_representation()
        query_latent = model.get_latent_representation(with_unknown(seed=1))

    assert piano_warnings(record) == []
    assert np.isfinite(latent).all() and np.isfinite(query_latent).all()


def test_unknown_query_cells_are_decoded_without_a_label():
    # A reconstruction of 'Unknown' cells decodes their covariate as all zeros, as the counterfactual label 'Unknown'
    # does for the same cells labelled 'a'; latents do not use covariates, so only counterfactuals can show it
    model = piano.model.PIANO(make_adata(), batch_key='batch', **SMALL)
    model.train(**TRAINING)
    unknown = with_unknown(n_unknown=N_CELLS, seed=1)
    labelled = make_adata(['a'] * N_CELLS, seed=1)

    unknown_counts = model.get_counterfactuals(unknown, covariates=None)
    no_label_counts = model.get_counterfactuals(labelled, covariates={'batch': 'Unknown'})

    np.testing.assert_array_equal(unknown_counts, no_label_counts)


def test_exact_scvi_with_unknown_cells_raises_naming_unknown():
    with pytest.raises(ValueError, match="'Unknown'") as error:
        piano.model.SCVI(with_unknown(), batch_key='batch', exact=True, **SMALL)

    # The model classes take no unlabeled setting, so the message gives no fix through one
    assert 'unlabeled)' not in str(error.value) and 'pass another' not in str(error.value)


# ---------------------------------------------------------------------------
# A missing value (NaN, None, pd.NA) has no label either: it warns, naming 'Unknown' as the fill value, at construction
# and in counterfactual queries. Latent queries ignore batch labels.
# ---------------------------------------------------------------------------
# One column of each kind of missing value, with labels 'a' and 'b' (or 1 and 2) around it
MISSING_KINDS = {
    'float_nan': lambda: np.resize([1.0, 2.0, np.nan, 1.0], N_CELLS),
    'object_none': lambda: np.resize(np.array(['a', 'b', None, 'a'], dtype=object), N_CELLS),
    'string_na': lambda: pd.array(np.resize(np.array(['a', 'b', None, 'a'], dtype=object), N_CELLS), dtype='string'),
    'category_nan': lambda: pd.Categorical(np.resize(np.array(['a', 'b', np.nan, 'a'], dtype=object), N_CELLS)),
}
MISSING_MESSAGE = ("obs['batch'] has 16 missing values, encoded as 'Unknown' (no label): fill them with 'Unknown' "
                   "to silence this")


def with_missing(kind, seed=0):
    """make_adata with every fourth cell's batch missing, as the given kind of missing value."""
    adata = make_adata(seed=seed)
    adata.obs['batch'] = MISSING_KINDS[kind]()
    return adata


def assert_warns_missing(call, index):
    """Assert that call() warns once about the missing batch values of AnnData index, without naming unlabeled."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        call()
    missing_warnings = [message for message in piano_warnings(record) if 'missing values' in message]
    assert missing_warnings == [f'adata {index}.{MISSING_MESSAGE}']
    # The model classes take no unlabeled setting, so the message does not name one
    assert 'unlabeled' not in missing_warnings[0]


@pytest.mark.parametrize('kind', list(MISSING_KINDS))
@pytest.mark.parametrize('name', list(CLASSES))
def test_missing_training_values_warn_at_construction(name, kind):
    assert_warns_missing(lambda: CLASSES[name](with_missing(kind), batch_key='batch', **SMALL), 0)


@pytest.fixture(scope='module', params=list(CLASSES))
def trained(request):
    model = CLASSES[request.param](make_adata(), batch_key='batch', **SMALL)
    model.train(**TRAINING)
    return model


@pytest.mark.parametrize('kind', list(MISSING_KINDS))
def test_latent_queries_ignore_missing_labels(trained, kind):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        trained.get_latent_representation(with_missing(kind, seed=1))
    assert not any('missing values' in str(w.message) for w in record)


@pytest.mark.parametrize('kind', list(MISSING_KINDS))
def test_counterfactual_queries_warn_about_missing_labels(trained, kind):
    if not isinstance(trained, piano.model.PIANO):
        pytest.skip('piano.model.SCVI has no get_counterfactuals')
    assert_warns_missing(lambda: trained.get_counterfactuals(with_missing(kind, seed=1)), 'query')


def test_missing_query_cells_are_decoded_as_unknown_cells():
    # End to end: a query whose missing labels are filled with 'Unknown' gives the same counterfactuals
    model = piano.model.PIANO(make_adata(), batch_key='batch', **SMALL)
    model.train(**TRAINING)
    missing = with_missing('object_none', seed=1)
    filled = missing.copy()
    filled.obs['batch'] = filled.obs['batch'].fillna('Unknown')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        missing_counts = model.get_counterfactuals(missing, covariates=None)
    np.testing.assert_array_equal(missing_counts, model.get_counterfactuals(filled, covariates=None))
