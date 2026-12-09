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

import piano
import piano.model

N_CELLS = 200
N_GENES = 50
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
MEMORY_MODES = ['CPU', 'SparseCPU', 'backed', pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU)]


# ---------------------------------------------------------------------------
# Helpers: small count matrix with a batch covariate, and a fixture that restores torch's process-wide settings
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=X, obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(deterministic=False, memory_mode='CPU', random_seed=0, adata=None, model='ksi-psi'):
    """
    Return a small model of the class model names: a PIANO parameterization ('ksi-psi', 'mu-theta') with the batch as its
    categorical covariate, or 'scvi' for SCVI with 'batch' as its batch_key.
    """
    model_kwargs = (dict(batch_key='batch') if model == 'scvi'
                    else dict(parameterization=model, categorical_covariate_keys=['batch']))
    model_class = piano.model.SCVI if model == 'scvi' else piano.model.PIANO
    return model_class(make_adata() if adata is None else adata, memory_mode=memory_mode, compile_model=False,
                       deterministic=deterministic, random_seed=random_seed, n_hidden=16, n_layers=1, n_latent=4,
                       **model_kwargs)


def network_weights(model):
    """Return a copy of the weights of model's network."""
    return {name: value.clone() for (name, value) in model.module.state_dict().items()}


def assert_same_weights(weights, other_weights):
    assert weights.keys() == other_weights.keys()
    for name in weights:
        assert torch.equal(weights[name], other_weights[name]), f'{name} differs'


@pytest.fixture
def restore_determinism():
    # These tests turn deterministic algorithms on, which is process-wide; restore the settings for later tests
    algorithms, cudnn = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic
    yield
    torch.use_deterministic_algorithms(algorithms)
    torch.backends.cudnn.deterministic = cudnn


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_gpu_training_after_a_deterministic_training(restore_determinism):
    make_model(deterministic=True).train(max_epochs=1, batch_size=64, accelerator='cpu')

    # Previously failed in the first GPU matrix multiplication with the CuBLAS determinism error
    # ("... set CUBLAS_WORKSPACE_CONFIG ..."), as deterministic algorithms were still on
    model = make_model(deterministic=False, memory_mode='GPU')
    model.train(max_epochs=1, batch_size=64, accelerator='gpu')
    assert model.is_trained


# ---------------------------------------------------------------------------
# random_seed=None: the Composer seeds nothing, so results follow the caller's random state
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
@pytest.mark.parametrize('deterministic', [True, False])
def test_model_accepts_random_seed_none(restore_determinism, tmp_path, memory_mode, deterministic):
    adata = make_adata()
    if memory_mode == 'backed':
        # Backed mode reads the counts from an h5ad file, written to tmp_path
        adata.write_h5ad(tmp_path / 'adata.h5ad')
        adata = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')

    # Previously raised AttributeError: 'Composer' object has no attribute 'random_seed'. The model classes then seed
    # from piano.settings.seed, which the settings show
    model = make_model(deterministic=deterministic, memory_mode=memory_mode, random_seed=None, adata=adata)
    assert model.settings['random_seed'] == piano.settings.seed


# ---------------------------------------------------------------------------
# deterministic=None: same as deterministic=False, stored as False
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
def test_model_accepts_deterministic_none(restore_determinism, tmp_path, memory_mode):
    adata = make_adata()
    if memory_mode == 'backed':
        # Backed mode reads the counts from an h5ad file, written to tmp_path
        adata.write_h5ad(tmp_path / 'adata.h5ad')
        adata = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')

    # Previously raised AttributeError: 'Composer' object has no attribute 'deterministic'
    model = make_model(deterministic=None, memory_mode=memory_mode, adata=adata)
    assert model.settings['deterministic'] is False


def test_training_with_deterministic_none_runs_like_false(restore_determinism):
    # Turn deterministic algorithms on first, so the check below is not just torch's default
    make_model(deterministic=True).train(max_epochs=1, batch_size=64, accelerator='cpu')
    assert torch.are_deterministic_algorithms_enabled()

    # One CPU epoch: train() sets the flags from the setting, stored as False
    model = make_model(deterministic=None)
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')
    assert model.is_trained
    assert model.settings['deterministic'] is False
    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.deterministic


# ---------------------------------------------------------------------------
# Initial model weights come from random_seed, not from the caller's torch RNG
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('model', ['ksi-psi', 'mu-theta', 'scvi'])
@pytest.mark.parametrize('memory_mode', [
    'CPU', pytest.param('GPU', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')),
])
def test_initial_weights_ignore_draws_before_building(restore_determinism, memory_mode, model):
    weights = network_weights(make_model(memory_mode=memory_mode, model=model))

    # Previously the extra draw (e.g. from a notebook cell) changed the initial weights for the same random_seed
    torch.rand(1)
    if memory_mode == 'GPU':
        torch.rand(1, device='cuda')  # Nor does a draw from the CUDA generator, which is not seeded for building
    assert_same_weights(weights, network_weights(make_model(memory_mode=memory_mode, model=model)))
