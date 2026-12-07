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

N_CELLS = 200
N_GENES = 30
# Small explicit settings, so the tests do not depend on the default network
SMALL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 4, 'batch_size': 64, 'max_epochs': 2}
# Each mode with its batch column; exact scVI mode needs a seed
MODES = {
    'piano': {'mode': 'piano', 'categorical_covariate_keys': ['batch']},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch'},
    'exact': {'mode': 'scvi', 'batch_key': 'batch', 'exact': True, 'random_seed': 3},
}


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, and a small Composer on them that writes no files
# ---------------------------------------------------------------------------
def make_adata():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_composer(mode='piano', memory_mode='CPU', tmp_path=None):
    """A small Composer; backed mode reads its AnnData from an h5ad file written under tmp_path."""
    adata = make_adata()
    if memory_mode == 'backed':
        tmp_path.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(tmp_path / 'adata.h5ad')
        adata = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')
    compile_model = None if mode == 'exact' else False  # exact scVI mode trains uncompiled
    return Composer(adata, memory_mode=memory_mode, compile_model=compile_model, deterministic=False, outdir=None,
                    **MODES[mode], **SMALL)


def assert_same_weights(model, other):
    other_weights = other.state_dict()
    for name, weights in model.state_dict().items():
        assert torch.equal(weights, other_weights[name]), name


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed'])
@pytest.mark.parametrize('mode', ['piano', 'scvi'])
def test_prepare_model_builds_no_training_dataset(tmp_path, mode, memory_mode):
    pianist = make_composer(mode, memory_mode, tmp_path)
    pianist.initialize_features()
    pianist.prepare_model()

    assert not pianist.prepared_data
    assert pianist.train_adataset is None
    # The latent representation of the training cells needs no prepared data, and matches a Composer that prepared it
    prepared = make_composer(mode, memory_mode, tmp_path / 'prepared')  # Its own file, as the first stays open
    prepared.initialize_features()
    prepared.prepare_data()
    prepared.prepare_model()
    np.testing.assert_array_equal(pianist.get_latent_representation(), prepared.get_latent_representation())


def test_prepare_model_initializes_features(capsys):
    pianist = make_composer()
    pianist.prepare_model()

    assert 'Warning: Features not initialized. Calling self.initialize_features()' in capsys.readouterr().out
    assert pianist.initialized_features
    assert not pianist.prepared_data
    assert pianist.get_latent_representation().shape == (N_CELLS, SMALL['latent_size'])


@pytest.mark.parametrize('mode', MODES)
def test_train_prepares_the_data_after_prepare_model(mode):
    # Coverage only for the weights (training after prepare_model trained the same before, as prepare_model prepared the
    # data): training prepares the data itself, and gives the same weights as preparing it first, also bit-identically
    # in exact scVI mode, whose random state comes from prepare_model
    pianist = make_composer(mode)
    pianist.initialize_features()
    pianist.prepare_model()
    pianist.train()
    assert pianist.prepared_data and pianist.trained_model

    prepared = make_composer(mode)
    prepared.initialize_features()
    prepared.prepare_data()
    prepared.prepare_model()
    prepared.train()
    assert_same_weights(pianist.model, prepared.model)
    if mode != 'piano':
        assert pianist.history == prepared.history


def test_initialize_features_after_prepare_data_prepares_the_data_again(capsys):
    # initialize_features() sets the training AnnDatas anew, so the dataset prepare_data() built on the earlier ones is
    # stale: train() prepares the data again, and trains as a Composer that prepared it once
    pianist = make_composer()
    pianist.prepare_data()
    stale_dataset = pianist.train_adataset
    pianist.initialize_features()

    assert not pianist.prepared_data
    pianist.train()
    assert pianist.prepared_data and pianist.train_adataset is not stale_dataset
    assert 'Data not prepared' in capsys.readouterr().out

    prepared_once = make_composer()
    prepared_once.prepare_data()
    prepared_once.train()
    assert_same_weights(pianist.model, prepared_once.model)
