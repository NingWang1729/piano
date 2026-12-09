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
# The fixture that makes torch report no CUDA GPU, used here by name
from test_compile_model import no_gpu  # noqa: F401

N_CELLS = 600
N_GENES = 30
NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
NEEDS_TWO_GPUS = pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two CUDA GPUs')
# The warning of accelerator='auto' on a machine without a CUDA GPU
NO_GPU_WARNING = 'No CUDA GPU is available'
CLASS_NAMES = ('SCVI', 'PIANO')
# Small explicit settings: a small network, uncompiled, and a short training with a fixed seed, so that two runs on the
# CPU give the same floats
SMALL_MODEL = {'batch_key': 'batch', 'n_hidden': 16, 'n_layers': 1, 'n_latent': 4, 'compile_model': False,
               'random_seed': 0}
SMALL_TRAINING = {'max_epochs': 1, 'batch_size': 64}


def make_adata():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))},
                       index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(class_name, **kwargs):
    return getattr(piano.model, class_name)(make_adata(), **SMALL_MODEL, **kwargs)


# ---------------------------------------------------------------------------
# A device the user chose with train(accelerator, devices) sticks for later train() calls that choose none; without a
# choice, each call uses the default device
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_plain_call_after_choosing_the_cpu_does_not_warn_without_a_gpu(class_name, no_gpu):
    # Without a GPU, accelerator='auto' warns that it uses the CPU; the plain call trains with the chosen 'cpu' instead
    model = make_model(class_name)
    model.train(**SMALL_TRAINING, accelerator='cpu')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model.train(**SMALL_TRAINING)
    assert not [warning for warning in record if NO_GPU_WARNING in str(warning.message)]


@NEEDS_GPU
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_chosen_device_sticks_for_later_calls(class_name):
    # A plain second call trains on the CPU as the first did, bit-identically to choosing the CPU again
    model = make_model(class_name)
    model.train(**SMALL_TRAINING, accelerator='cpu')
    model.train(**SMALL_TRAINING)
    assert model.device == torch.device('cpu')
    chosen_twice = make_model(class_name)
    chosen_twice.train(**SMALL_TRAINING, accelerator='cpu')
    chosen_twice.train(**SMALL_TRAINING, accelerator='cpu')
    np.testing.assert_array_equal(model.get_latent_representation(), chosen_twice.get_latent_representation())


@NEEDS_GPU
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_later_choice_replaces_the_earlier_one(class_name):
    # memory_mode='CPU' holds the training data in CPU memory, so that one model can train on the CPU and on a GPU
    model = make_model(class_name, memory_mode='CPU')
    model.train(**SMALL_TRAINING, accelerator='gpu')
    model.train(**SMALL_TRAINING, accelerator='cpu')
    model.train(**SMALL_TRAINING)
    assert model.device == torch.device('cpu')


@NEEDS_GPU
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_without_a_chosen_device_each_call_uses_the_default(class_name):
    model = make_model(class_name)
    model.train(**SMALL_TRAINING)
    assert model.device.type == 'cuda'
    model.train(**SMALL_TRAINING)
    assert model.device.type == 'cuda'


@NEEDS_GPU
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_call_that_raises_keeps_the_earlier_choice(class_name):
    # The training data are built for the CPU by the first call, so a call on the GPU raises; the plain call after it
    # trains on the CPU, as first chosen
    model = make_model(class_name)
    model.train(**SMALL_TRAINING, accelerator='cpu')
    with pytest.raises(ValueError, match='memory_mode'):
        model.train(**SMALL_TRAINING, accelerator='gpu')
    model.train(**SMALL_TRAINING)
    assert model.device == torch.device('cpu')


def load_on_the_cpu(class_name, folder):
    """Return a small model, trained and saved to folder, loaded with accelerator='cpu'."""
    model = make_model(class_name)
    model.train(**SMALL_TRAINING, accelerator='cpu')
    model.save(folder)
    return getattr(piano.model, class_name).load(folder, adata=make_adata(), accelerator='cpu')


@NEEDS_GPU
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_device_chosen_in_load_sticks(class_name, tmp_path):
    loaded = load_on_the_cpu(class_name, tmp_path / 'model')
    loaded.train(**SMALL_TRAINING)
    assert loaded.device == torch.device('cpu')


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_plain_call_after_loading_on_the_cpu_does_not_warn_without_a_gpu(class_name, no_gpu, tmp_path):
    # Without a GPU, accelerator='auto' warns that it uses the CPU; the plain call trains with load()'s 'cpu' instead
    loaded = load_on_the_cpu(class_name, tmp_path / 'model')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        loaded.train(**SMALL_TRAINING)
    assert not [warning for warning in record if NO_GPU_WARNING in str(warning.message)]


def save_model_built_with(class_name, memory_mode, folder):
    """Save a small model built with memory_mode and trained with the default accelerator to folder."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = make_model(class_name, memory_mode=memory_mode)
        model.train(**SMALL_TRAINING)
    model.save(folder)


def check_falls_back_when_loaded(class_name, folder, accelerator, fallback):
    """Raise unless loading folder with accelerator warns of the fallback memory mode, then trains on the CPU."""
    with pytest.warns(UserWarning, match=f"now uses memory_mode='{fallback}'"):
        loaded = getattr(piano.model, class_name).load(folder, adata=make_adata(), accelerator=accelerator)
    # A plain call and an explicit accelerator='cpu' both train, which a GPU memory mode on the CPU would not
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loaded.train(**SMALL_TRAINING)
        loaded.train(**SMALL_TRAINING, accelerator='cpu')
    assert loaded.device == torch.device('cpu')


@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode, fallback', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU')])
@pytest.mark.parametrize('accelerator', ['cpu', 'auto'])
def test_gpu_memory_mode_switches_to_its_cpu_fallback_when_loaded_on_the_cpu(class_name, memory_mode, fallback,
                                                                             accelerator, no_gpu, tmp_path):
    # Without a GPU, load() puts the model on the CPU with either accelerator, and the saved memory_mode setting has
    # already fallen back to the CPU one
    save_model_built_with(class_name, memory_mode, tmp_path / 'model')
    check_falls_back_when_loaded(class_name, tmp_path / 'model', accelerator, fallback)


@NEEDS_GPU
@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode, fallback', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU')])
def test_gpu_memory_mode_switches_to_its_cpu_fallback_when_loaded_on_the_cpu_with_a_gpu(class_name, memory_mode,
                                                                                        fallback, tmp_path):
    # With a GPU, a model trained and saved in a GPU memory mode and loaded with accelerator='cpu' warns of the CPU
    # fallback and trains on the CPU
    save_model_built_with(class_name, memory_mode, tmp_path / 'model')
    check_falls_back_when_loaded(class_name, tmp_path / 'model', 'cpu', fallback)


@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode, fallback', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU')])
def test_save_after_the_cpu_fallback_keeps_the_cpu_memory_mode(class_name, memory_mode, fallback, no_gpu, tmp_path):
    # A model that fell back to the CPU memory mode when loaded is a CPU-memory model: saved again, it loads without
    # the fallback warning, in the CPU memory mode, and trains
    model_class = getattr(piano.model, class_name)
    save_model_built_with(class_name, memory_mode, tmp_path / 'built')
    with pytest.warns(UserWarning, match=f"A save of this model keeps memory_mode='{fallback}'"):
        loaded = model_class.load(tmp_path / 'built', adata=make_adata(), accelerator='cpu')
    loaded.save(tmp_path / 'saved_again')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        reloaded = model_class.load(tmp_path / 'saved_again', adata=make_adata(), accelerator='cpu')
    assert not [warning for warning in record if 'now uses memory_mode' in str(warning.message)]
    assert reloaded._requested_memory_mode == fallback
    reloaded.train(**SMALL_TRAINING)
    assert reloaded.device == torch.device('cpu')


@NEEDS_TWO_GPUS
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_devices_alone_choose_a_device(class_name):
    # devices=[1] with accelerator='auto' is a choice: the plain call trains on GPU 1, not on the current GPU 0
    model = make_model(class_name)
    model.train(**SMALL_TRAINING, devices=[1])
    model.train(**SMALL_TRAINING)
    assert model.device == torch.device('cuda:1')


@NEEDS_TWO_GPUS
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_gpu_chosen_in_load_sticks(class_name, tmp_path):
    # load()'s device='1' names GPU 1: the plain call trains there, not on the current GPU 0
    model = make_model(class_name)
    model.train(**SMALL_TRAINING, accelerator='cpu')
    model.save(tmp_path / 'model')
    loaded = getattr(piano.model, class_name).load(tmp_path / 'model', adata=make_adata(), device='1')
    loaded.train(**SMALL_TRAINING)
    assert loaded.device == torch.device('cuda:1')
