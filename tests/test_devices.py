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

import importlib
import json
import os
import re
import runpy
import subprocess
import sys
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import torch
import torch._inductor.config
from scipy.sparse import csr_matrix

import piano.model
from piano import Composer

# piano.core.devices is imported inside each test (the device_rules fixture), so a missing module fails each test that
# needs it, and the tests of the callers' own messages pass or fail for their own reasons

N_CELLS = 100
N_GENES = 20

# Each memory mode, and the CPU memory mode with the same data layout that a GPU one falls back to without a GPU
CPU_FALLBACKS = {'GPU': 'CPU', 'SparseGPU': 'SparseCPU'}
CPU_MEMORY_MODES = ('CPU', 'SparseCPU', 'backed')

# A small scVI model class network and training call, so the model classes' errors are cheap to reach
SMALL_NETWORK = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 2}
SMALL_TRAINING = {'max_epochs': 1, 'batch_size': 32}

# The tests folder and the repository root, for subprocesses that import this checkout and this file's helpers
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def device_rules():
    """The module under test, imported here so that its absence fails only the tests that use it."""
    return importlib.import_module('piano.core.devices')


@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend that no CUDA GPU is available, so the fallbacks are tested on GPU nodes too."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def make_adata():
    """Poisson counts in X (CSR) with a two-level batch column."""
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))},
                       index=[f'cell_{i}' for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(memory_mode='CPU'):
    """A small piano.model.SCVI on make_adata(), built without compiling."""
    return piano.model.SCVI(make_adata(), batch_key='batch', memory_mode=memory_mode, compile_model=False,
                            random_seed=0, **SMALL_NETWORK)


@pytest.fixture(scope='module')
def saved_model_dir(tmp_path_factory):
    """A folder holding a saved untrained model, for the device errors of load()."""
    dir_path = tmp_path_factory.mktemp('saved') / 'model'
    make_model().save(str(dir_path))
    return str(dir_path)


def current_gpu():
    """The current CUDA device, in canonical form: torch.device('cuda', <index>)."""
    return torch.device('cuda', torch.cuda.current_device())


def canonical_gpu(device):
    """The canonical form of a CUDA device given as 'cuda', 'cuda:<index>' or a torch.device."""
    device = torch.device(device)
    return current_gpu() if device.index is None else device


def raised(call):
    """The type and message of the exception that call() raises, so two calls' errors compare as equal or not."""
    with pytest.raises(Exception) as info:
        call()
    return type(info.value), str(info.value)


def recorded_warnings(call):
    """call()'s result and the warnings it gives (all warnings recorded, none filtered)."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        result = call()
    return result, record


def recorded_messages(call):
    """call()'s result and the (category, message) of each warning it gives."""
    result, record = recorded_warnings(call)
    return result, [(warning.category, str(warning.message)) for warning in record]


# ---------------------------------------------------------------------------
# The GPU-to-CPU fallback rule: GPU to CPU, SparseGPU to SparseCPU; the CPU memory modes have none
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', list(CPU_FALLBACKS))
def test_gpu_memory_modes_have_a_cpu_fallback(memory_mode, device_rules):
    assert device_rules.has_cpu_fallback(memory_mode) is True
    assert device_rules.cpu_fallback(memory_mode) == CPU_FALLBACKS[memory_mode]


@pytest.mark.parametrize('memory_mode', CPU_MEMORY_MODES)
def test_cpu_memory_modes_have_no_cpu_fallback(memory_mode, device_rules):
    assert device_rules.has_cpu_fallback(memory_mode) is False


# ---------------------------------------------------------------------------
# available_memory_mode: the Composer's policy (warn and fall back without a GPU), with the caller's warning text
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', list(CPU_FALLBACKS))
def test_available_memory_mode_falls_back_with_the_given_warning(memory_mode, device_rules, no_gpu):
    # The caller's text, filled in with the memory mode asked for and the one used instead
    warning_text = 'asked {memory_mode}, using {fallback_memory_mode}'
    result, messages = recorded_messages(lambda: device_rules.available_memory_mode(memory_mode, warning_text))
    assert result == CPU_FALLBACKS[memory_mode]
    assert messages == [(UserWarning, f'asked {memory_mode}, using {CPU_FALLBACKS[memory_mode]}')]


@pytest.mark.parametrize('memory_mode', CPU_MEMORY_MODES)
def test_available_memory_mode_keeps_cpu_memory_modes_without_a_gpu(memory_mode, device_rules, no_gpu):
    result, messages = recorded_messages(lambda: device_rules.available_memory_mode(memory_mode, '{memory_mode}'))
    assert (result, messages) == (memory_mode, [])


@GPU
@pytest.mark.parametrize('memory_mode', list(CPU_FALLBACKS) + list(CPU_MEMORY_MODES))
def test_available_memory_mode_keeps_every_memory_mode_with_a_gpu(memory_mode, device_rules):
    result, messages = recorded_messages(lambda: device_rules.available_memory_mode(memory_mode, '{memory_mode}'))
    assert (result, messages) == (memory_mode, [])


# ---------------------------------------------------------------------------
# The Composer's device policy: default_device, available_device, canonical_device, check_cuda_device_exists
# ---------------------------------------------------------------------------
def test_default_device_is_the_cpu_without_a_gpu(device_rules, no_gpu):
    assert device_rules.default_device() == 'cpu'


@GPU
def test_default_device_is_cuda_with_a_gpu(device_rules):
    assert device_rules.default_device() == 'cuda'


@pytest.mark.parametrize('device', ['cpu', torch.device('cpu')])
def test_available_device_gives_the_cpu_without_a_gpu_and_without_warning(device, device_rules, no_gpu):
    result, messages = recorded_messages(lambda: device_rules.available_device(device))
    assert (result, messages) == (torch.device('cpu'), [])


@pytest.mark.parametrize('device', ['cuda', 'cuda:1', torch.device('cuda', 0)])
def test_available_device_falls_back_from_cuda_to_the_cpu_with_a_warning(device, device_rules, no_gpu):
    result, messages = recorded_messages(lambda: device_rules.available_device(device))
    assert result == torch.device('cpu')
    assert messages == [(UserWarning, f"device='{torch.device(device)}' needs a CUDA GPU, but none is available: "
                                      "using device='cpu' instead.")]


@GPU
@pytest.mark.parametrize('device', ['cuda', torch.device('cuda')])
def test_available_device_keeps_cuda_without_an_index_with_a_gpu(device, device_rules):
    # 'cuda' stays as given (canonical_device would ask torch for the current GPU, which initializes CUDA)
    result, messages = recorded_messages(lambda: device_rules.available_device(device))
    assert (result, messages) == (torch.device('cuda'), [])


@GPU
@pytest.mark.parametrize('device, expected', [('cuda:0', torch.device('cuda', 0)),
                                              (torch.device('cuda', 0), torch.device('cuda', 0)),
                                              ('cpu', torch.device('cpu'))])
def test_available_device_keeps_the_device_with_a_gpu(device, expected, device_rules):
    result, messages = recorded_messages(lambda: device_rules.available_device(device))
    assert (result, messages) == (expected, [])


@pytest.mark.parametrize('device, expected', [('cpu', torch.device('cpu')), ('cuda', torch.device('cuda')),
                                              ('cuda:1', torch.device('cuda', 1))])
def test_canonical_device_without_a_gpu(device, expected, device_rules, no_gpu):
    # Without a GPU there is no current CUDA device, so 'cuda' keeps no index
    assert device_rules.canonical_device(device) == expected


@GPU
def test_canonical_device_gives_cuda_the_current_index(device_rules):
    current = torch.device('cuda', torch.cuda.current_device())
    assert device_rules.canonical_device('cuda') == current
    assert device_rules.canonical_device(f'cuda:{current.index}') == current


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'cuda:0'])
def test_check_cuda_device_exists_accepts_existing_devices(device, device_rules, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    device_rules.check_cuda_device_exists(device)


def test_check_cuda_device_exists_rejects_a_missing_index(device_rules, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    with pytest.raises(ValueError, match=re.escape("device='cuda:1' does not exist")):
        device_rules.check_cuda_device_exists('cuda:1')


# ---------------------------------------------------------------------------
# The Composer's device is read from its model's weights: a torch.device in canonical form ('cuda' with the current
# index) after prepare_model, Composer.load, load_model and configure_training, and None before a model exists
# ---------------------------------------------------------------------------
def make_composer(**settings):
    """A small CPU-memory scVI-mode Composer on make_adata(), without compiling or files."""
    return Composer(make_adata(), mode='scvi', batch_key='batch', memory_mode='CPU', compile_model=False, outdir=None,
                    n_hidden=8, n_layers=1, latent_size=2, batch_size=32, max_epochs=1, **settings)


def save_weights(pianist, tmp_path):
    """Save the prepared model's weights to a checkpoint for load_model, and return its path."""
    path = str(tmp_path / 'weights.pt')
    torch.save(pianist.model.state_dict(), path)
    return path


def prepared_composer():
    """make_composer() with its model built (no training)."""
    pianist = make_composer()
    pianist.initialize_features()
    pianist.prepare_model()
    return pianist


def test_composer_device_is_none_before_a_model():
    # Before prepare_model() there are no weights, so no device; the device asked for is where the model will be built
    assert make_composer().device is None


def test_prepared_composer_device_is_canonical_without_a_gpu(no_gpu):
    assert prepared_composer().device == torch.device('cpu')


@GPU
def test_prepared_composer_device_is_canonical():
    assert prepared_composer().device == current_gpu()


@GPU
def test_configure_training_before_a_model_builds_it_on_that_device():
    # The device asked for before prepare_model() is where the model is built, without a move or its warning
    pianist = make_composer()
    pianist.configure_training(device='cpu')
    assert pianist.device is None
    _, messages = recorded_messages(pianist.prepare_model)
    assert [message for _, message in messages if 'device' in message] == []
    assert {weights.device for weights in pianist.model.parameters()} == {torch.device('cpu')}
    assert pianist.device == torch.device('cpu')


# Creates a Composer and the two model classes with deterministic=True in a fresh interpreter (another test may have
# initialized CUDA in the pytest process) and prints whether CUDA was initialized and the warnings, as JSON
CREATE_WITHOUT_CUDA = """
import json, sys, warnings
sys.path.insert(0, {tests_dir!r})
import torch

import piano.model
from test_devices import make_composer, make_adata, SMALL_NETWORK
with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter('always')
    make_composer(deterministic=True)
    for model_class in (piano.model.SCVI, piano.model.PIANO):
        model_class(make_adata(), batch_key='batch', compile_model=False, deterministic=True, **SMALL_NETWORK)
print(json.dumps({{'cuda_initialized': torch.cuda.is_initialized(), 'warnings': [str(w.message) for w in record]}}))
"""


@GPU
def test_creation_does_not_initialize_cuda():
    # Creating a Composer or a model class reads the requested device's type only, so CUDA stays uninitialized and a
    # deterministic Composer does not warn that CUDA is already in use
    environment = {name: value for name, value in os.environ.items() if name != 'CUBLAS_WORKSPACE_CONFIG'}
    result = subprocess.run([sys.executable, '-c', CREATE_WITHOUT_CUDA.format(tests_dir=TESTS_DIR)], cwd=REPO_ROOT,
                            capture_output=True, text=True, timeout=600, env=environment)
    assert result.returncode == 0, result.stderr[-3000:]
    run = json.loads(result.stdout.strip().splitlines()[-1])
    assert run['cuda_initialized'] is False
    assert [message for message in run['warnings'] if 'CUDA is already in use' in message] == []


def test_configure_training_device_is_canonical_without_a_gpu(no_gpu):
    pianist = prepared_composer()
    pianist.configure_training(device='cpu')
    assert (pianist.device, pianist.model.device) == (torch.device('cpu'), torch.device('cpu'))


@GPU
@pytest.mark.parametrize('device', ['cuda', 'cuda:0', torch.device('cuda')])
def test_configure_training_device_is_canonical(device):
    pianist = prepared_composer()
    pianist.configure_training(device='cpu')
    pianist.configure_training(device=device)
    expected = canonical_gpu(device)
    assert (pianist.device, pianist.model.device) == (expected, expected)


def test_load_device_is_canonical_without_a_gpu(tmp_path, no_gpu):
    # The model's tensors are unpickled to the CPU, and the device is read from them
    prepared_composer().save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')
    assert (loaded.device, loaded.model.device) == (torch.device('cpu'), torch.device('cpu'))


@GPU
@pytest.mark.parametrize('device', [None, 'cuda', 'cpu'])
def test_load_device_is_canonical(device, tmp_path):
    # Saved on the GPU, loaded to the GPU (None: the default) or to the CPU
    prepared_composer().save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device=device)
    expected = torch.device('cpu') if device == 'cpu' else current_gpu()
    assert (loaded.device, loaded.model.device) == (expected, expected)


def test_load_model_device_is_canonical_without_a_gpu(tmp_path, no_gpu):
    pianist = prepared_composer()
    pianist.load_model(save_weights(pianist, tmp_path), device='cpu')
    assert (pianist.device, pianist.model.device) == (torch.device('cpu'), torch.device('cpu'))


@GPU
@pytest.mark.parametrize('device', ['cuda', 'cuda:0', torch.device('cuda')])
def test_load_model_to_the_same_gpu_given_another_way_does_not_warn(device, tmp_path):
    pianist = prepared_composer()
    pianist.configure_training(device='cuda:0')
    _, messages = recorded_messages(lambda: pianist.load_model(save_weights(pianist, tmp_path), device=device))
    assert [message for _, message in messages if 'moves the model' in message] == []
    assert pianist.device == canonical_gpu(device)


@GPU
def test_load_model_move_message_names_the_canonical_device(tmp_path):
    # The Composer's device prints in canonical form, e.g. cuda:0 for a model built on the default 'cuda'
    pianist = prepared_composer()
    _, messages = recorded_messages(lambda: pianist.load_model(save_weights(pianist, tmp_path), device='cpu'))
    assert (UserWarning, f"load_model moves the model from device='{current_gpu()}' to device='cpu'. Leave device "
                         "empty to keep the model on the Composer's device.") in messages
    assert pianist.device == torch.device('cpu')


def test_trained_composer_saves_and_loads_with_a_canonical_device(tmp_path, no_gpu):
    # End to end on the CPU: train, save, load and infer, with the device in canonical form throughout
    pianist = make_composer()
    pianist.run_pipeline()
    assert pianist.device == torch.device('cpu')
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl')
    assert (loaded.device, loaded.model.device) == (torch.device('cpu'), torch.device('cpu'))
    assert loaded.get_latent_representation(make_adata()).shape == (N_CELLS, 2)


def test_composer_pickle_holds_no_device_once_a_model_exists(tmp_path, no_gpu):
    # The device is where the weights are, so a saved Composer with a model stores no device of its own, nor its model
    prepared_composer().save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')
    assert 'device' not in vars(loaded) and 'device' not in vars(loaded.model)


def test_composer_without_a_model_saves_and_loads(tmp_path, no_gpu):
    # Its pickle holds the device asked for (a torch.device, which Composer.load's unpickler accepts); the device reads
    # None until prepare_model() builds the model there. The features are fixed before saving, as the save holds no
    # training AnnData to fix them from
    pianist = make_composer()
    pianist.initialize_features()
    pianist.save(tmp_path / 'pianist.pkl')
    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')
    assert loaded.device is None
    loaded.prepare_model()
    assert loaded.device == torch.device('cpu')


def test_composer_device_cannot_be_assigned(no_gpu):
    pianist = prepared_composer()
    with pytest.raises(AttributeError, match=re.escape('configure_training(device=...)')):
        pianist.device = 'cpu'


def test_model_device_is_its_weights_device_and_cannot_be_assigned(no_gpu):
    pianist = prepared_composer()
    assert pianist.model.device == next(pianist.model.parameters()).device == torch.device('cpu')
    with pytest.raises(AttributeError, match=re.escape('model.to(device)')):
        pianist.model.device = 'cpu'


@GPU
def test_composer_device_follows_its_models_weights():
    # Moving the weights moves the Composer: there is no stored device to fall out of step
    pianist = prepared_composer()
    pianist.model.to('cpu')
    assert (pianist.device, pianist.model.device) == (torch.device('cpu'), torch.device('cpu'))
    pianist.model.to('cuda')
    assert (pianist.device, pianist.model.device) == (current_gpu(), current_gpu())


# ---------------------------------------------------------------------------
# The model classes' device policy: train_device and load_device raise, never fall back. The expected errors and
# warning are today's text of train() and load(), written out so a reworded message fails here
# ---------------------------------------------------------------------------
SEVERAL_DEVICES = ("devices={!r} asks for several devices: training on one device only is supported yet: use "
                   "devices='auto', 1 or a list of one GPU index such as [0]")
INVALID_DEVICES = ("devices must be 'auto', 1 (a number of devices, as in scvi-tools) or a list of one GPU index such "
                   "as [0], not {!r}")
INVALID_LOAD_DEVICE = "device must be 'auto' or a GPU index such as 0, not {!r}"
NO_GPU_FOR_ACCELERATOR = "accelerator={!r} needs a CUDA GPU, but none is available: use accelerator='cpu' (or 'auto')"
UNSUPPORTED_ACCELERATOR = "accelerator='tpu' is not supported yet: use 'auto', 'gpu' or 'cpu'"
INVALID_ACCELERATOR = "accelerator must be 'auto', 'gpu', 'cuda' or 'cpu', not 5"
AUTO_WITHOUT_GPU_WARNING = ("No CUDA GPU is available: using the CPU, which is much slower to train on. Pass "
                            "accelerator='cpu' to use the CPU without this warning")

# (accelerator, devices) that train() refuses without a GPU, and its error. ('gpu', 3): devices is checked first
TRAIN_DEVICE_ERRORS = [
    ('cpu', 2, NotImplementedError, SEVERAL_DEVICES.format(2)),
    ('cpu', -1, NotImplementedError, SEVERAL_DEVICES.format(-1)),
    ('gpu', 3, NotImplementedError, SEVERAL_DEVICES.format(3)),
    ('cpu', 0, ValueError, INVALID_DEVICES.format(0)),
    ('cpu', 'cuda', ValueError, INVALID_DEVICES.format('cuda')),
    ('cpu', [0], ValueError, "devices=[0] names a GPU, but the accelerator is the CPU: use devices='auto' or 1"),
    ('tpu', 'auto', NotImplementedError, UNSUPPORTED_ACCELERATOR),
    (5, 'auto', ValueError, INVALID_ACCELERATOR),
    ('gpu', 'auto', ValueError, NO_GPU_FOR_ACCELERATOR.format('gpu')),
    ('cuda', [0], ValueError, NO_GPU_FOR_ACCELERATOR.format('cuda')),
]
# (accelerator, device) that load() refuses without a GPU, and its error
LOAD_DEVICE_ERRORS = [
    ('cpu', 0, ValueError, "device=0 names a GPU, but the accelerator is the CPU: use device='auto'"),
    ('cpu', '0', ValueError, "device='0' names a GPU, but the accelerator is the CPU: use device='auto'"),
    ('cpu', -1, ValueError, INVALID_LOAD_DEVICE.format(-1)),
    ('cpu', 'cuda:0', ValueError, INVALID_LOAD_DEVICE.format('cuda:0')),
    ('tpu', 'auto', NotImplementedError, UNSUPPORTED_ACCELERATOR),
    (5, 'auto', ValueError, INVALID_ACCELERATOR),
    ('gpu', 'auto', ValueError, NO_GPU_FOR_ACCELERATOR.format('gpu')),
    ('cuda', 0, ValueError, NO_GPU_FOR_ACCELERATOR.format('cuda')),
]


@pytest.mark.parametrize('accelerator, devices', [('cpu', 'auto'), ('cpu', 1)])
def test_train_device_gives_the_cpu_for_the_cpu_accelerator(accelerator, devices, device_rules):
    assert device_rules.train_device(accelerator, devices) == 'cpu'


@pytest.mark.parametrize('accelerator, devices, error, message', TRAIN_DEVICE_ERRORS)
def test_train_device_raises(accelerator, devices, error, message, device_rules, no_gpu):
    assert raised(lambda: device_rules.train_device(accelerator, devices)) == (error, message)


@pytest.mark.parametrize('accelerator, devices, error, message', TRAIN_DEVICE_ERRORS)
def test_train_raises_the_device_errors(accelerator, devices, error, message, no_gpu):
    # The caller keeps the same errors
    model = make_model()
    assert raised(lambda: model.train(**SMALL_TRAINING, accelerator=accelerator, devices=devices)) == (error, message)


def test_load_device_gives_the_cpu_for_the_cpu_accelerator(device_rules):
    assert device_rules.load_device('cpu', 'auto') == 'cpu'


@pytest.mark.parametrize('accelerator, device, error, message', LOAD_DEVICE_ERRORS)
def test_load_device_raises(accelerator, device, error, message, device_rules, no_gpu):
    assert raised(lambda: device_rules.load_device(accelerator, device)) == (error, message)


@pytest.mark.parametrize('accelerator, device, error, message', LOAD_DEVICE_ERRORS)
def test_load_raises_the_device_errors(accelerator, device, error, message, saved_model_dir, no_gpu):
    # The caller keeps the same errors
    assert (raised(lambda: piano.model.SCVI.load(saved_model_dir, accelerator=accelerator, device=device))
            == (error, message))


def test_auto_accelerator_without_a_gpu_warns(device_rules, no_gpu):
    expected = ('cpu', [(UserWarning, AUTO_WITHOUT_GPU_WARNING)])
    assert recorded_messages(lambda: device_rules.load_device('auto', 'auto')) == expected
    assert recorded_messages(lambda: device_rules.train_device('auto', 'auto')) == expected


def auto_warnings(record):
    """The 'auto' accelerator's warnings without a GPU, out of all the warnings recorded."""
    return [warning for warning in record if str(warning.message) == AUTO_WITHOUT_GPU_WARNING]


def test_load_with_auto_accelerator_warns_at_the_callers_line(saved_model_dir, no_gpu):
    _, record = recorded_warnings(lambda: piano.model.SCVI.load(saved_model_dir, accelerator='auto'))
    assert [(warning.category, warning.filename) for warning in auto_warnings(record)] == [(UserWarning, __file__)]


def test_train_with_auto_accelerator_falls_back_and_warns_at_the_callers_line(no_gpu):
    # A GPU memory mode falls back when the model is built (with the Composer's warning), so training with 'auto' on
    # the CPU, one epoch end to end, uses the CPU memory mode instead of raising as accelerator='cpu' does
    with pytest.warns(UserWarning, match='needs a CUDA GPU'):
        model = make_model('SparseGPU')
    _, record = recorded_warnings(lambda: model.train(**SMALL_TRAINING, accelerator='auto'))
    assert [(warning.category, warning.filename) for warning in auto_warnings(record)] == [(UserWarning, __file__)]
    assert model.is_trained
    assert model.get_latent_representation().shape == (N_CELLS, SMALL_NETWORK['n_latent'])


@GPU
def test_train_and_load_device_name_the_gpu(device_rules):
    current = f'cuda:{torch.cuda.current_device()}'
    assert device_rules.train_device('auto', 'auto') == current
    assert device_rules.train_device('gpu', 1) == current
    assert device_rules.train_device('cuda', [0]) == 'cuda:0'
    assert device_rules.load_device('auto', 'auto') == current
    assert device_rules.load_device('gpu', 0) == 'cuda:0'
    assert device_rules.load_device('gpu', '0') == 'cuda:0'


def missing_gpu_error(argument, value, gpu_count):
    """Today's error of train() and load() for a GPU index this machine lacks (value names GPU gpu_count)."""
    index_format = '[{}]' if argument == 'devices' else '{}'
    first, last = index_format.format(0), index_format.format(gpu_count - 1)
    valid = first if gpu_count == 1 else f'{first} to {last}'
    return (ValueError, f"{argument}={value!r} names GPU {gpu_count}, but this machine has {gpu_count} CUDA "
                        f"GPU{'s' if gpu_count > 1 else ''}: use {argument}={valid}, or {argument}='auto'")


@GPU
def test_train_and_load_device_reject_a_missing_gpu(device_rules, saved_model_dir):
    missing = torch.cuda.device_count()
    train_error = missing_gpu_error('devices', [missing], missing)
    load_error = missing_gpu_error('device', missing, missing)
    assert raised(lambda: device_rules.train_device('gpu', [missing])) == train_error
    assert raised(lambda: device_rules.load_device('gpu', missing)) == load_error
    # The callers keep the same errors
    model = make_model()
    assert raised(lambda: model.train(**SMALL_TRAINING, accelerator='gpu', devices=[missing])) == train_error
    assert raised(lambda: piano.model.SCVI.load(saved_model_dir, accelerator='gpu', device=missing)) == load_error


# ---------------------------------------------------------------------------
# training_memory_mode: the model classes' memory mode for a training device
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('requested, expected', [(None, 'GPU'), ('GPU', 'GPU'), ('SparseGPU', 'SparseGPU'),
                                                 ('CPU', 'CPU'), ('SparseCPU', 'SparseCPU'), ('backed', 'backed')])
def test_training_memory_mode_on_a_gpu_keeps_the_request(requested, expected, device_rules):
    # A pure rule: the device string alone says it is a GPU, so this runs without one
    assert device_rules.training_memory_mode(requested, 'auto', 'cuda:0') == expected


@pytest.mark.parametrize('requested, expected', [(None, 'CPU'), ('GPU', 'CPU'), ('SparseGPU', 'SparseCPU'),
                                                 ('CPU', 'CPU'), ('SparseCPU', 'SparseCPU'), ('backed', 'backed')])
def test_training_memory_mode_on_the_cpu_with_auto(requested, expected, device_rules):
    # With 'auto' the GPU memory mode already fell back (with the Composer's warning) when the model was built
    result, messages = recorded_messages(lambda: device_rules.training_memory_mode(requested, 'auto', 'cpu'))
    assert (result, messages) == (expected, [])


@pytest.mark.parametrize('requested, expected', [(None, 'CPU'), ('CPU', 'CPU'), ('SparseCPU', 'SparseCPU'),
                                                 ('backed', 'backed')])
def test_training_memory_mode_keeps_cpu_memory_modes_with_cpu_accelerator(requested, expected, device_rules):
    assert device_rules.training_memory_mode(requested, 'cpu', 'cpu') == expected


def cpu_accelerator_error(memory_mode):
    """Today's error of train() for a GPU memory mode with accelerator='cpu'."""
    fallback = CPU_FALLBACKS[memory_mode]
    return (ValueError, f"memory_mode='{memory_mode}' holds the data on a GPU, but accelerator='cpu': pass "
                        f"memory_mode='{fallback}' (or None) to the constructor, or train on a GPU")


@pytest.mark.parametrize('memory_mode', list(CPU_FALLBACKS))
def test_training_memory_mode_raises_for_a_gpu_memory_mode_on_the_cpu_accelerator(memory_mode, device_rules):
    expected = cpu_accelerator_error(memory_mode)
    assert raised(lambda: device_rules.training_memory_mode(memory_mode, 'cpu', 'cpu')) == expected


# ---------------------------------------------------------------------------
# check_cpp_compiler, sampler_device, inference_num_workers
# ---------------------------------------------------------------------------
@pytest.fixture
def no_cpp_compiler():
    """Make torch find no C++ compiler: inductor searches only torch._inductor.config.cpp.cxx."""
    # torch's own config patch, not monkeypatch, as in test_compile_model.py: since pytest 9.2.0 monkeypatch's undo
    # deletes the dynamically resolved setting instead of restoring it
    with torch._inductor.config.patch({'cpp.cxx': ('no_such_cpp_compiler',)}):
        yield


def test_check_cpp_compiler_passes_with_a_compiler(device_rules):
    assert device_rules.check_cpp_compiler() is None


def test_check_cpp_compiler_raises_without_a_compiler(device_rules, no_cpp_compiler):
    with pytest.raises(RuntimeError, match=r'needs a C\+\+ compiler.*compile_model=False'):
        device_rules.check_cpp_compiler()


@pytest.mark.parametrize('memory_mode', list(CPU_FALLBACKS) + list(CPU_MEMORY_MODES))
def test_sampler_device_is_the_cpu_without_a_gpu(memory_mode, device_rules, no_gpu):
    assert device_rules.sampler_device(memory_mode) == 'cpu'


@GPU
@pytest.mark.parametrize('memory_mode, expected', [('GPU', 'cuda'), ('SparseGPU', 'cuda'), ('CPU', 'cpu'),
                                                   ('SparseCPU', 'cpu'), ('backed', 'cpu')])
def test_sampler_device_with_a_gpu(memory_mode, expected, device_rules):
    assert device_rules.sampler_device(memory_mode) == expected


@pytest.mark.parametrize('num_workers, memory_mode, expected', [
    (4, 'GPU', 0), (4, 'SparseGPU', 0), (0, 'GPU', 0), (4, 'CPU', 4), (4, 'SparseCPU', 4), (4, 'backed', 4),
    (0, 'CPU', 0),
])
def test_inference_num_workers(num_workers, memory_mode, expected, device_rules):
    # GPU memory modes hold CUDA tensors, which worker processes cannot use. Whether the rule or its caller warns is
    # not pinned here (the Composer's warning: test_num_workers.py)
    result, _ = recorded_messages(lambda: device_rules.inference_num_workers(num_workers, memory_mode))
    assert result == expected


# ---------------------------------------------------------------------------
# Each caller of the fallback rule keeps its own message, byte for byte (they name the argument or flag to change);
# these pass before the move too. Composer.load's message: test_save_load.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', list(CPU_FALLBACKS))
def test_composer_fallback_message(memory_mode, no_gpu):
    fallback = CPU_FALLBACKS[memory_mode]
    expected = (f"memory_mode='{memory_mode}' needs a CUDA GPU, but none is available: using "
                f"memory_mode='{fallback}' on the CPU instead. Pass memory_mode='{fallback}' to use the CPU without "
                "this warning.")
    _, messages = recorded_messages(lambda: Composer(
        make_adata(), mode='scvi', batch_key='batch', memory_mode=memory_mode, compile_model=False, outdir=None,
        n_hidden=8, n_layers=1, latent_size=2, batch_size=32, max_epochs=1))
    assert (UserWarning, expected) in messages


@pytest.mark.parametrize('memory_mode', list(CPU_FALLBACKS))
def test_model_class_cpu_accelerator_message(memory_mode, no_gpu):
    with pytest.warns(UserWarning, match='needs a CUDA GPU'):
        model = make_model(memory_mode)
    assert raised(lambda: model.train(**SMALL_TRAINING, accelerator='cpu')) == cpu_accelerator_error(memory_mode)


# Both command-line entry points: piano's (python -m piano) and the repository's run_piano_integration.py
CLI_SCRIPTS = ('piano', 'run_piano_integration')


def cli_function(script, name):
    """
    A function of the CLI script (one of CLI_SCRIPTS), loaded when a test needs it, not when this file is collected:
    loading a CLI sets process-wide options (numpy's and torch's print options, scanpy's jobs, and rapids_singlecell's
    neighbors in scanpy when it is installed).
    """
    if script == 'piano':
        return getattr(importlib.import_module('piano.__main__'), name)
    # run_piano_integration.py is a script, not a module: run it under another name, so its main() does not run
    return runpy.run_path(os.path.join(REPO_ROOT, 'run_piano_integration.py'), run_name='not_main')[name]


@pytest.fixture
def restore_scanpy():
    """
    Put scanpy's neighbors, umap and n_jobs back after the test: loading a CLI replaces sc.pp.neighbors (and
    run_piano_integration.py also sc.tl.umap) with rapids_singlecell's when that is installed, which would change the
    neighbour graphs and UMAPs of later tests in the process.
    """
    neighbors, umap, n_jobs = sc.pp.neighbors, sc.tl.umap, sc.settings.n_jobs
    yield
    sc.pp.neighbors, sc.tl.umap, sc.settings.n_jobs = neighbors, umap, n_jobs


@pytest.mark.parametrize('script', CLI_SCRIPTS)
@pytest.mark.parametrize('flag, expected', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU'), ('gpu', 'CPU'),
                                            ('sparsegpu', 'SparseCPU')])
def test_cli_fallback_message(script, flag, expected, no_gpu, restore_scanpy):
    # The flag in any case falls back to the canonical CPU memory mode; the message repeats the flag as given
    get_usable_memory_mode = cli_function(script, 'get_usable_memory_mode')
    result, messages = recorded_messages(lambda: get_usable_memory_mode(flag))
    assert result == expected
    assert messages == [(UserWarning, f"--memory_mode {flag} needs a CUDA GPU, but none is available: training with "
                                      f"--memory_mode {expected} on the CPU instead. Pass --memory_mode {expected} to "
                                      "use the CPU without this warning")]


@pytest.mark.parametrize('script', CLI_SCRIPTS)
@pytest.mark.parametrize('flag', ['CPU', 'cpu', 'SparseCPU', 'backed'])
def test_cli_keeps_cpu_memory_modes_as_given(script, flag, no_gpu, restore_scanpy):
    get_usable_memory_mode = cli_function(script, 'get_usable_memory_mode')
    assert recorded_messages(lambda: get_usable_memory_mode(flag)) == (flag, [])
