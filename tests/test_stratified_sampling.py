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

from collections import Counter

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model
from piano.core.config import build_config
from piano.core.inference import query_dataset
from piano.core.training_data import encode_covariates
from piano.utils.covariates import encode_categorical_covariates
from settings_helpers import config_arguments
from piano.utils.data import AnnDataset, ConcatAnnDataset, TensorBatchSampler

CLASS_SIZES = {'x': 200, 'y': 80, 'z': 20}  # Uneven so a cap of 50 trims x and y but not z
N_GENES = 50
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
MEMORY_MODES = ['CPU', 'SparseCPU', 'backed', pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU)]
# A tiny network, uncompiled; only the sampling and the checks are tested
SMALL = {'n_hidden': 16, 'n_layers': 1, 'n_latent': 8, 'compile_model': False}


# ---------------------------------------------------------------------------
# Helper: small count matrix with a batch covariate and uneven cell type classes
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    cell_types = np.repeat(list(CLASS_SIZES), list(CLASS_SIZES.values()))
    n_cells = len(cell_types)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells)),
        'cell_type': pd.Categorical(cell_types),
    }, index=[str(i) for i in range(n_cells)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def read_backed(adata, path):
    """Write adata to path and read it back backed, so its counts stay on disk."""
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


def set_first_label_missing(adata, column_kind):
    """Give the first cell no cell_type label, in a categorical, object or pandas string column."""
    first_cell = adata.obs_names[0]
    if column_kind == 'categorical':
        # The category stays, only the label of one cell is NaN
        adata.obs.loc[first_cell, 'cell_type'] = np.nan
    elif column_kind == 'object':
        adata.obs['cell_type'] = adata.obs['cell_type'].astype(object)
        adata.obs.loc[first_cell, 'cell_type'] = None
    else:
        adata.obs['cell_type'] = adata.obs['cell_type'].astype('string')
        adata.obs.loc[first_cell, 'cell_type'] = pd.NA
    return adata


def sample_one_epoch(sampler):
    return torch.cat(list(sampler)).numpy()


def test_sampler_without_stratification_yields_every_cell_once():
    dataset = AnnDataset(make_adata(), memory_mode='CPU')
    sampler = TensorBatchSampler(dataset, batch_size=32, shuffle=True, drop_last=False)
    assert np.array_equal(np.sort(sample_one_epoch(sampler)), np.arange(len(dataset)))


def test_stratified_sampler_caps_each_class():
    dataset = AnnDataset(make_adata(), memory_mode='CPU', stratify_column='cell_type')
    sampler = TensorBatchSampler(dataset, batch_size=32, shuffle=True, drop_last=False, samples_per_class=50)
    indices = sample_one_epoch(sampler)

    # Each class contributes min(cap, class size) distinct cells per epoch
    counts = Counter(dataset.obs['cell_type'].to_numpy()[indices])
    assert counts == {name: min(50, size) for name, size in CLASS_SIZES.items()}
    assert len(np.unique(indices)) == len(indices)


def test_stratify_column_without_samples_per_class_warns():
    # Training would silently use all cells, so the user is told stratification is off, with a UserWarning
    with pytest.warns(UserWarning, match="stratify_column 'cell_type' is set but samples_per_class is None"):
        piano.model.PIANO(make_adata(), memory_mode='CPU', stratify_column='cell_type', **SMALL)


# ---------------------------------------------------------------------------
# The stratify column is checked in every training AnnData when the model
# is created, whether samples_per_class is set or None: a missing column or
# missing labels raise a clear ValueError naming the AnnData
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
@pytest.mark.parametrize('samples_per_class', [5, None])
def test_missing_stratify_column_raises_when_the_model_is_created(samples_per_class, memory_mode, tmp_path):
    # Previously a bare KeyError, at creation (samples_per_class set) or in prepare_data (samples_per_class None)
    adata = make_adata()
    if memory_mode == 'backed':
        adata = read_backed(adata, tmp_path / 'train.h5ad')
    with pytest.raises(ValueError, match=r"adata 0\.obs has no column 'nope', which stratify_column names"):
        piano.model.PIANO(adata, memory_mode=memory_mode, stratify_column='nope', samples_per_class=samples_per_class,
                          **SMALL)


def test_stratify_column_missing_from_second_adata_raises():
    # Every training AnnData is checked, not only the first
    adata_2 = make_adata(seed=1)
    del adata_2.obs['cell_type']
    with pytest.raises(ValueError, match=r"adata 1\.obs has no column 'cell_type', which stratify_column names"):
        piano.model.PIANO([make_adata(seed=0), adata_2], memory_mode='CPU', stratify_column='cell_type',
                          samples_per_class=5, **SMALL)


@pytest.mark.parametrize('column_kind', ['categorical', 'object', 'string'])
@pytest.mark.parametrize('samples_per_class', [5, None])
def test_nan_stratify_label_raises_when_the_model_is_created(samples_per_class, column_kind):
    # Previously "TypeError: '<' not supported between instances of 'str' and 'float'" from np.unique, or no error
    adata = set_first_label_missing(make_adata(), column_kind)
    with pytest.raises(ValueError, match=r"adata 0\.obs\['cell_type'\] has 1 NaN values"):
        piano.model.PIANO(adata, memory_mode='CPU', stratify_column='cell_type', samples_per_class=samples_per_class,
                          **SMALL)


@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_nan_stratify_label_raises_in_every_memory_mode(memory_mode, tmp_path):
    # The check reads only obs, so it raises the same way whether the counts are in memory or on disk
    adata = set_first_label_missing(make_adata(), 'categorical')
    if memory_mode == 'backed':
        adata = read_backed(adata, tmp_path / 'train.h5ad')
    with pytest.raises(ValueError, match=r"adata 0\.obs\['cell_type'\] has 1 NaN values"):
        piano.model.PIANO(adata, memory_mode=memory_mode, stratify_column='cell_type', samples_per_class=5, **SMALL)


def test_nan_stratify_label_in_second_adata_raises():
    adata_2 = set_first_label_missing(make_adata(seed=1), 'categorical')
    with pytest.raises(ValueError, match=r"adata 1\.obs\['cell_type'\] has 1 NaN values"):
        piano.model.PIANO([make_adata(seed=0), adata_2], memory_mode='CPU', stratify_column='cell_type',
                          samples_per_class=5, **SMALL)


def test_samples_per_class_without_stratify_column_raises():
    # Previously failed with "TypeError: 'NoneType' object is not iterable"
    dataset = AnnDataset(make_adata(), memory_mode='CPU')
    with pytest.raises(ValueError, match='stratify_column'):
        TensorBatchSampler(dataset, batch_size=32, samples_per_class=50)


def test_model_rejects_samples_per_class_without_stratify_column():
    # Fails on creation, before any data or model preparation
    with pytest.raises(ValueError, match='stratify_column'):
        piano.model.PIANO(make_adata(), memory_mode='CPU', samples_per_class=1000, **SMALL)


def test_concat_dataset_merges_classes_by_name():
    # The second dataset lacks class 'x', so its local class numbers differ from the first dataset's
    adata_1 = make_adata(seed=0)
    adata_2 = make_adata(seed=1)
    adata_2 = adata_2[adata_2.obs['cell_type'] != 'x'].copy()
    concat = ConcatAnnDataset([AnnDataset(adata, memory_mode='CPU', stratify_column='cell_type') for adata in (adata_1, adata_2)])
    labels = np.concatenate([adata_1.obs['cell_type'].to_numpy(), adata_2.obs['cell_type'].to_numpy()])

    # Every index in a class must point to a cell with that label, and every cell belongs to one class
    for class_name, idx in zip(concat.classes, concat.class_indices):
        assert set(labels[idx.numpy()]) == {class_name}
    assert sum(concat.class_sizes) == len(concat)

    # The cap applies per class across both datasets combined: x 200, y 80 + 80, z 20 + 20
    sampler = TensorBatchSampler(concat, batch_size=32, shuffle=True, drop_last=False, samples_per_class=50)
    assert Counter(labels[sample_one_epoch(sampler)]) == {'x': 50, 'y': 50, 'z': 40}


# ---------------------------------------------------------------------------
# End-to-end: one CPU training epoch must not crash, with the default
# (unstratified) settings and with stratified training, on one AnnData
# and on two (which trains on a ConcatAnnDataset)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('n_adatas', [1, 2])
@pytest.mark.parametrize('stratify_kwargs', [{}, {'stratify_column': 'cell_type', 'samples_per_class': 50}], ids=['default', 'stratified'])
def test_model_trains_one_epoch(stratify_kwargs, n_adatas):
    model = piano.model.PIANO([make_adata(seed=seed) for seed in range(n_adatas)], memory_mode='CPU',
                              categorical_covariate_keys=['batch'], **SMALL, **stratify_kwargs)
    model.train(max_epochs=1, batch_size=32, accelerator='cpu')
    assert model.is_trained


# ---------------------------------------------------------------------------
# Queries: inference never samples by class, so a query needs no stratify column.
# Query datasets are built without class labels, even when the query has the column
# ---------------------------------------------------------------------------
NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
MEMORY_MODES = [
    pytest.param('GPU', marks=NEEDS_GPU), pytest.param('SparseGPU', marks=NEEDS_GPU), 'CPU', 'SparseCPU', 'backed',
]
STRATIFIED = {'categorical_covariate_keys': ['batch'], 'stratify_column': 'cell_type', 'samples_per_class': 50}


@pytest.fixture(scope='module')
def stratified_model():
    """A model trained for one CPU epoch with stratified sampling on cell_type."""
    model = piano.model.PIANO(make_adata(), memory_mode='CPU', **STRATIFIED, **SMALL)
    model.train(max_epochs=1, batch_size=32, accelerator='cpu')
    return model


def make_query(stratify_column_state, memory_mode, tmp_path):
    """Query AnnData whose cell_type column is missing, partly NaN, or intact; read back from disk for backed mode."""
    query = make_adata(seed=1)
    if stratify_column_state == 'missing':
        del query.obs['cell_type']
    elif stratify_column_state == 'nan':
        query.obs.loc[query.obs_names[::10], 'cell_type'] = np.nan  # Unlabelled cells: a categorical keeps NaN as missing
    # Backed mode refuses an in-memory query, so the query is written and opened backed, as in test_query_checks.py
    if memory_mode == 'backed':
        query.write_h5ad(tmp_path / 'query.h5ad')
        query = ad.read_h5ad(tmp_path / 'query.h5ad', backed='r')
    return query


@pytest.mark.parametrize('query', ['get_latent_representation', 'get_counterfactuals'])
@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
@pytest.mark.parametrize('stratify_column_state', ['missing', 'nan'])
def test_query_without_stratify_column(stratified_model, query, memory_mode, stratify_column_state, tmp_path):
    # Previously failed with KeyError: 'cell_type' (missing) or a TypeError from np.unique (NaN)
    adata = make_query(stratify_column_state, memory_mode, tmp_path)
    result = np.asarray(getattr(stratified_model, query)(adata, memory_mode=memory_mode))
    n_features = SMALL['n_latent'] if query == 'get_latent_representation' else N_GENES
    assert result.shape == (adata.n_obs, n_features)


@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_query_dataset_has_no_class_labels(memory_mode, tmp_path):
    # Decision: query datasets never read the stratify column, even when the query has it
    # The query dataset is the only place the labels are visible: queries return latents or counts, not datasets. A
    # core unit: the settings and encodings of a stratified model, from build_config and encode_covariates
    config, _ = build_config(len(make_adata()), **config_arguments(**STRATIFIED, memory_mode=memory_mode))
    encodings = encode_covariates([make_adata()], config, encode_categorical_covariates)
    query = make_query('intact', memory_mode, tmp_path)
    adataset = query_dataset(query, memory_mode, config, encodings)
    assert adataset.stratify_column is None and adataset.labels is None
