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

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 200
N_GENES = 50
N_LATENT = 4
SPARSE_CONTINUOUS_COVARIATES = [('cell_type', 'score')]
CLASS_NAMES = ['PIANO', 'SCVI']
# One epoch on the CPU. A model whose GPU memory mode fell back trains with accelerator='auto', which picks the CPU
# with a warning: accelerator='cpu' refuses a GPU memory mode asked for
TRAINING = {'max_epochs': 1, 'batch_size': 64, 'accelerator': 'cpu'}
AUTO_WITHOUT_GPU = 'No CUDA GPU is available'



# ---------------------------------------------------------------------------
# Helpers: small CSR count matrix with a batch covariate and a sparse continuous covariate (category and value columns)
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
        'cell_type': pd.Categorical(rng.choice(['x', 'y', 'z'], N_CELLS)),
        'score': rng.random(N_CELLS).astype(np.float32),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(X), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(memory_mode='CPU', adata=None, class_name='PIANO', **kwargs):
    """A small model of class_name in memory_mode, with the batch column as its batch covariate."""
    return getattr(piano.model, class_name)(
        make_adata() if adata is None else adata, batch_key='batch', memory_mode=memory_mode, n_hidden=16, n_layers=1,
        n_latent=N_LATENT, compile_model=False, **kwargs,
    )


def train_fallen_back(model):
    """Train model, whose GPU memory mode fell back, for one epoch on the CPU, which accelerator='auto' picks."""
    with pytest.warns(UserWarning, match=AUTO_WITHOUT_GPU):
        model.train(**{**TRAINING, 'accelerator': 'auto'})


def trained_model(memory_mode='CPU', **kwargs):
    """make_model(memory_mode, **kwargs), trained for one epoch on the CPU."""
    model = make_model(memory_mode, **kwargs)
    model.train(**TRAINING)
    return model


@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend that no CUDA GPU is available, so the fallback is tested (and fails on old code) on GPU nodes too."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def memory_mode_warnings(record):
    """The recorded warnings about the memory mode, out of all recorded warnings."""
    return [warning for warning in record if 'memory_mode' in str(warning.message)]


# ---------------------------------------------------------------------------
# Creation: GPU memory modes fall back to the matching CPU memory mode, with a warning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode', ['SparseGPU', 'sparsegpu'])
def test_sparse_gpu_falls_back_to_sparse_cpu(memory_mode, class_name, no_gpu):
    # Not to dense 'CPU'. A memory mode in any case is canonicalized before the fallback, so the warning uses the
    # canonical spelling
    with pytest.warns(UserWarning, match="memory_mode='SparseGPU'.*'SparseCPU'"):
        model = make_model(memory_mode, class_name=class_name)

    assert model.settings['memory_mode'] == 'SparseCPU'
    assert model.device == torch.device('cpu')


def test_fallback_trains_and_embeds_training_data(no_gpu):
    with pytest.warns(UserWarning, match="memory_mode='SparseGPU'.*'SparseCPU'"):
        model = make_model('SparseGPU')
    train_fallen_back(model)

    assert model.is_trained
    assert model.get_latent_representation().shape == (N_CELLS, N_LATENT)


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed'])
def test_cpu_modes_do_not_warn(memory_mode, no_gpu, tmp_path):
    adata = make_adata()
    if memory_mode == 'backed':
        adata.write_h5ad(tmp_path / 'adata.h5ad')
        adata = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model = make_model(memory_mode, adata=adata)
    assert memory_mode_warnings(record) == []
    assert model.settings['memory_mode'] == memory_mode


def test_sparse_gpu_fallback_accepts_sparse_continuous_covariates(no_gpu):
    # The sparse continuous covariate check runs on the memory mode actually used, SparseCPU, which supplies sparse
    # continuous covariates, not on the SparseGPU asked for
    with pytest.warns(UserWarning, match="memory_mode='SparseGPU'.*'SparseCPU'"):
        model = make_model('SparseGPU', sparse_continuous_covariate_keys=SPARSE_CONTINUOUS_COVARIATES)

    assert model.settings['memory_mode'] == 'SparseCPU'
    assert model.settings['sparse_continuous_covariate_keys'] == tuple(SPARSE_CONTINUOUS_COVARIATES)


# ---------------------------------------------------------------------------
# Inference: the memory_mode passed to get_latent_representation and get_counterfactuals falls back the same way
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('query', [True, False], ids=['query_data', 'training_data'])
def test_latent_representation_in_sparse_gpu_mode_falls_back(query, no_gpu):
    model = trained_model('CPU')
    adata = make_adata() if query else None

    with pytest.warns(UserWarning, match="memory_mode='SparseGPU'.*'SparseCPU'") as record:
        latent = model.get_latent_representation(adata, memory_mode='SparseGPU')
    assert latent.shape == (N_CELLS, N_LATENT)
    # The warning names the user's get_latent_representation(...) line
    assert [warning.filename for warning in memory_mode_warnings(record)] == [__file__]

    # The model keeps its own memory mode: later calls without a memory mode work and do not warn
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        assert model.get_latent_representation(adata).shape == (N_CELLS, N_LATENT)
        assert model.get_counterfactuals(adata).shape == (N_CELLS, N_GENES)
    assert memory_mode_warnings(record) == []
    assert model.settings['memory_mode'] == 'CPU'


def test_counterfactual_in_gpu_mode_falls_back_with_warning(no_gpu):
    model = trained_model('CPU')

    with pytest.warns(UserWarning, match="memory_mode='GPU'.*'CPU'") as record:
        counterfactual = model.get_counterfactuals(make_adata(), memory_mode='GPU')
    assert counterfactual.shape == (N_CELLS, N_GENES)
    # The warning names the user's get_counterfactuals(...) line
    assert [warning.filename for warning in memory_mode_warnings(record)] == [__file__]


def test_counterfactual_in_sparse_gpu_mode_with_sparse_continuous_covariates(no_gpu):
    model = trained_model('SparseCPU', sparse_continuous_covariate_keys=SPARSE_CONTINUOUS_COVARIATES)

    # The check runs on the memory mode actually used, SparseCPU, which supplies sparse continuous covariates
    with pytest.warns(UserWarning, match="memory_mode='SparseGPU'.*'SparseCPU'"):
        counterfactual = model.get_counterfactuals(memory_mode='SparseGPU')
    assert counterfactual.shape == (N_CELLS, N_GENES)


def test_inference_without_memory_mode_does_not_warn(no_gpu):
    with pytest.warns(UserWarning, match="memory_mode='SparseGPU'.*'SparseCPU'"):
        model = make_model('SparseGPU')
    train_fallen_back(model)

    # The memory mode was resolved when the model was created, so inference does not warn again
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        assert model.get_latent_representation().shape == (N_CELLS, N_LATENT)
        assert model.get_counterfactuals().shape == (N_CELLS, N_GENES)
    assert memory_mode_warnings(record) == []
