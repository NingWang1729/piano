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

from piano import Composer
from piano.core.config import build_config
from piano.core.inference import query_dataset
from piano.core.training_data import TrainingData, encode_covariates
from piano.utils.covariates import encode_categorical_covariates
from settings_helpers import config_arguments

UNLABELED = 'Unknown'  # The label of cells with no label, fixed
CUSTOM_UNLABELED = 'NA'  # A Composer's custom unlabeled value, instead of 'Unknown'
BATCHES = ['a', 'b', 'c', UNLABELED]
N_CELLS = 40
N_GENES = 20
NO_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
MEMORY_MODES = ['CPU', 'SparseCPU', pytest.param('GPU', marks=NO_GPU), pytest.param('SparseGPU', marks=NO_GPU)]


# ---------------------------------------------------------------------------
# Helpers: a small count matrix whose batch covariate holds 'Unknown', and its datasets built by the core steps
# ---------------------------------------------------------------------------
def make_adata():
    # Every batch value appears on N_CELLS / 4 cells, in a fixed order
    batches = [BATCHES[i % len(BATCHES)] for i in range(N_CELLS)]
    obs = pd.DataFrame({'batch': pd.Categorical(batches)}, index=[f'cell_{i}' for i in range(N_CELLS)])
    rng = np.random.default_rng(0)
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def write_backed_adata(directory):
    # Backed mode reads counts from an .h5ad file, written to pytest's temporary folder
    path = directory / 'adata.h5ad'
    make_adata().write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


def settings_and_encodings(adata, memory_mode):
    """Return the Config of a small model with the batch covariate in memory_mode, and adata's encodings."""
    config = build_config(N_CELLS, **config_arguments(memory_mode=memory_mode, categorical_covariate_keys=['batch'],
                                                       batch_size=16))[0]
    return config, encode_covariates([adata], config, encode_categorical_covariates)


def training_and_query_datasets(adata, query, memory_mode):
    """Return the dataset of the training AnnData adata in memory_mode, and that of the query AnnData query."""
    config, encodings = settings_and_encodings(adata, memory_mode)
    data = TrainingData([adata])
    data.prepare_adatas(config.data.layer, config.data.copy_adata, memory_mode)
    return data.inference_dataset(memory_mode, config, encodings), query_dataset(query, memory_mode, config, encodings)


def assert_unlabeled_cells_are_zeros(adataset):
    # The batch covariate is the only one, so aug_data holds its one-hot columns: a, b and c (sorted)
    aug_data = adataset.aug_data.cpu().numpy()
    batches = adataset.obs['batch'].astype(str).to_numpy()
    assert aug_data.shape == (N_CELLS, 3)
    assert (aug_data[batches == UNLABELED] == 0).all()
    for column, label in enumerate(['a', 'b', 'c']):
        assert (aug_data[batches == label, column] == 1).all()
    assert (aug_data[batches != UNLABELED].sum(axis=1) == 1).all()


@pytest.fixture(scope='module')
def composer(tmp_path_factory):
    # Shared across tests: the Composer is never trained, so every call builds a new dataset
    return make_composer(make_adata(), 'CPU', tmp_path_factory.mktemp('piano'))


def make_composer(adata, memory_mode, outdir):
    # No training is needed: initialize_features sets the encodings that the datasets use
    composer = Composer(
        adata, memory_mode=memory_mode, compile_model=False, categorical_covariate_keys=['batch'],
        unlabeled=CUSTOM_UNLABELED, batch_size=16, deterministic=False, outdir=str(outdir),
    )
    composer.initialize_features()
    return composer


def training_adataset(composer, memory_mode):
    # The dataset of the Composer's training AnnDatas in memory_mode that its latents without adata run on: a new one,
    # since no prepare_data() kept one
    return composer._data.inference_dataset(memory_mode, composer._config, composer._encodings)


def query_adataset(composer, adata, memory_mode):
    return query_dataset(adata, memory_mode, composer._config, composer._encodings)


# ---------------------------------------------------------------------------
# The datasets use the Composer's custom unlabeled value
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_training_dataset_uses_composer_unlabeled(composer, memory_mode):
    adataset = training_adataset(composer, memory_mode)
    assert adataset.unlabeled == CUSTOM_UNLABELED


@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_query_dataset_uses_composer_unlabeled(composer, memory_mode):
    adataset = query_adataset(composer, make_adata(), memory_mode)
    assert adataset.unlabeled == CUSTOM_UNLABELED


def test_backed_datasets_use_composer_unlabeled(tmp_path):
    composer = make_composer(write_backed_adata(tmp_path), 'backed', tmp_path)
    assert training_adataset(composer, 'backed').unlabeled == CUSTOM_UNLABELED

    query_directory = tmp_path / 'query'
    query_directory.mkdir()
    assert query_adataset(composer, write_backed_adata(query_directory), 'backed').unlabeled == CUSTOM_UNLABELED


# ---------------------------------------------------------------------------
# Cells labeled 'Unknown' are encoded as all zeros, in training and query datasets of every memory mode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_unlabeled_cells_encoded_as_zeros(memory_mode):
    for adataset in training_and_query_datasets(make_adata(), make_adata(), memory_mode):
        assert_unlabeled_cells_are_zeros(adataset)


def test_unlabeled_cells_encoded_as_zeros_backed(tmp_path):
    query_directory = tmp_path / 'query'
    query_directory.mkdir()
    datasets = training_and_query_datasets(write_backed_adata(tmp_path), write_backed_adata(query_directory), 'backed')
    for adataset in datasets:
        assert_unlabeled_cells_are_zeros(adataset)
