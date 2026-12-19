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

# Tests of the per-call memory_mode of the model classes' get_latent_representation and PIANO's get_counterfactuals:
# None keeps the model's memory mode, another mode reads the call's cells there and gives the same results.

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 64
N_GENES = 12
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
TRAINING = {'max_epochs': 1, 'batch_size': 16, 'accelerator': 'cpu'}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({
        'batch': np.resize(['a', 'b'], N_CELLS),
        'drug': rng.choice(['A', 'B'], N_CELLS),
        'dose': rng.uniform(size=N_CELLS),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


@pytest.fixture(scope='module', params=list(CLASSES))
def model(request):
    # End to end: a model trained for one epoch on the CPU in memory mode 'CPU'
    model = CLASSES[request.param](make_adata(), batch_key='batch', **SMALL)
    model.train(**TRAINING)
    return model


@pytest.fixture(scope='module')
def piano_model():
    model = piano.model.PIANO(make_adata(), batch_key='batch', **SMALL)
    model.train(**TRAINING)
    return model


@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend that no CUDA GPU is available, so the fallback is tested on GPU nodes too."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


# ---------------------------------------------------------------------------
# The same results in every CPU memory mode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', ['CPU', 'cpu', 'SparseCPU', 'sparsecpu'])
@pytest.mark.parametrize('use_query', [False, True])
def test_latents_are_the_same_in_every_cpu_memory_mode(model, memory_mode, use_query):
    adata = make_adata(seed=1) if use_query else None
    default = model.get_latent_representation(adata)
    # Same mode, same code path: bitwise; the sparse mode reads the same counts another way
    np.testing.assert_allclose(model.get_latent_representation(adata, memory_mode=memory_mode), default, rtol=1e-6)
    if memory_mode.lower() == 'cpu':
        np.testing.assert_array_equal(model.get_latent_representation(adata, memory_mode=memory_mode), default)


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'sparseCPU'])
@pytest.mark.parametrize('use_query', [False, True])
def test_counterfactuals_are_the_same_in_every_cpu_memory_mode(piano_model, memory_mode, use_query):
    adata = make_adata(seed=1) if use_query else None
    default = piano_model.get_counterfactuals(adata)
    np.testing.assert_allclose(piano_model.get_counterfactuals(adata, memory_mode=memory_mode), default, rtol=1e-5)


def test_a_backed_query_reads_from_its_file(model, tmp_path):
    query = make_adata(seed=1)
    query.write_h5ad(tmp_path / 'query.h5ad')
    backed = ad.read_h5ad(tmp_path / 'query.h5ad', backed='r')
    np.testing.assert_allclose(model.get_latent_representation(backed, memory_mode='backed'),
                               model.get_latent_representation(query), rtol=1e-6)


# ---------------------------------------------------------------------------
# Errors, before any data are read
# ---------------------------------------------------------------------------
def test_an_unknown_memory_mode_raises(model):
    with pytest.raises(ValueError, match='memory_mode must be one of'):
        model.get_latent_representation(memory_mode='disk')


def test_an_unknown_memory_mode_raises_for_counterfactuals(piano_model):
    with pytest.raises(ValueError, match='memory_mode must be one of'):
        piano_model.get_counterfactuals(memory_mode='disk')


@pytest.mark.parametrize('use_query', [False, True])
def test_backed_with_in_memory_cells_raises_naming_the_fix(model, use_query):
    adata = make_adata(seed=1) if use_query else None
    with pytest.raises(ValueError, match=r"is in memory, but backed mode keeps counts on disk: read it with "
                                         r"ad.read_h5ad\(path, backed='r'\)"):
        model.get_latent_representation(adata, memory_mode='backed')


def test_backed_counterfactual_with_an_in_memory_query_raises(piano_model):
    with pytest.raises(ValueError, match='is in memory, but backed mode keeps counts on disk'):
        piano_model.get_counterfactuals(make_adata(seed=1), memory_mode='backed')


def test_sparse_continuous_covariates_are_read_only_in_sparse_cpu():
    model = piano.model.PIANO(make_adata(), batch_key='batch', sparse_continuous_covariate_keys=[('drug', 'dose')],
                              **{**SMALL, 'memory_mode': 'SparseCPU'})
    model.train(**TRAINING)

    for method in (model.get_latent_representation, model.get_counterfactuals):
        with pytest.raises(ValueError,
                           match="only memory_mode='SparseCPU' reads: pass memory_mode='SparseCPU' or None"):
            method(memory_mode='CPU')
        method(memory_mode='SparseCPU')


# ---------------------------------------------------------------------------
# The training cells in another memory mode leave the kept training data alone
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', list(CLASSES))
def test_another_memory_mode_on_the_training_cells_leaves_training_unchanged(class_name):
    # Two identical models trained twice; one reads its training cells in another memory mode in between
    models = [CLASSES[class_name](make_adata(), batch_key='batch', **SMALL) for _ in range(2)]
    for model in models:
        model.train(**TRAINING)
    np.testing.assert_allclose(models[0].get_latent_representation(memory_mode='SparseCPU'),
                               models[0].get_latent_representation(), rtol=1e-6)
    for model in models:
        model.train(**TRAINING)

    for name, weight in models[0].module.state_dict().items():
        assert torch.equal(weight, models[1].module.state_dict()[name]), name


# ---------------------------------------------------------------------------
# GPU memory modes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode, fallback', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU')])
def test_a_gpu_memory_mode_without_a_gpu_falls_back_with_a_warning(model, no_gpu, memory_mode, fallback):
    with pytest.warns(UserWarning, match=f"memory_mode='{memory_mode}' needs a CUDA GPU.*memory_mode='{fallback}'"):
        latent = model.get_latent_representation(memory_mode=memory_mode)
    np.testing.assert_allclose(latent, model.get_latent_representation(), rtol=1e-6)


def test_a_gpu_memory_mode_without_a_gpu_falls_back_for_counterfactuals(piano_model, no_gpu):
    with pytest.warns(UserWarning, match="memory_mode='GPU' needs a CUDA GPU"):
        counts = piano_model.get_counterfactuals(memory_mode='GPU')
    np.testing.assert_allclose(counts, piano_model.get_counterfactuals(), rtol=1e-5)


def test_a_bad_counterfactual_argument_raises_before_the_gpu_fallback_warns(piano_model, no_gpu):
    # The arguments are checked before the memory mode is resolved, so a typo raises without a fallback warning first
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match='typo'):
            piano_model.get_counterfactuals(covariates={'typo': 'A'}, memory_mode='GPU')


@GPU
@pytest.mark.parametrize('class_name', list(CLASSES))
def test_gpu_memory_modes_match_the_cpu_after_training_on_the_gpu(class_name):
    # End to end on a GPU: trained in 'GPU', read in every memory mode; a GPU mode uses no workers, with one warning
    model = CLASSES[class_name](make_adata(), batch_key='batch', **{**SMALL, 'memory_mode': 'GPU'})
    model.train(**{**TRAINING, 'accelerator': 'gpu'})
    default = model.get_latent_representation()

    for memory_mode in ('CPU', 'SparseCPU', 'SparseGPU'):
        np.testing.assert_allclose(model.get_latent_representation(memory_mode=memory_mode), default,
                                   rtol=1e-4, atol=1e-5)
    if class_name == 'PIANO':
        np.testing.assert_allclose(model.get_counterfactuals(memory_mode='CPU'), model.get_counterfactuals(),
                                   rtol=1e-4, atol=1e-5)

    cpu_model = CLASSES[class_name](make_adata(), batch_key='batch', **{**SMALL, 'num_workers': 2})
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        cpu_model.get_latent_representation(memory_mode='GPU')
    assert len([w for w in record if 'using num_workers=0 for this call' in str(w.message)]) == 1
