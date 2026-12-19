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
import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix
from torch.utils.data import DataLoader

import piano.model
from settings_helpers import turn_notes_on

N_CELLS = 200
N_GENES = 50
N_LATENT = 4
NUM_WORKERS = 2

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


# ---------------------------------------------------------------------------
# Helpers: small CSR count matrix with a batch covariate
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)
    obs = pd.DataFrame({
        'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
    }, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(X), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(memory_mode='CPU', adata=None, num_workers=NUM_WORKERS):
    """A small PIANO model in memory_mode with num_workers, the batch column as its categorical covariate."""
    return piano.model.PIANO(
        make_adata() if adata is None else adata, memory_mode=memory_mode, num_workers=num_workers,
        categorical_covariate_keys=['batch'], n_hidden=16, n_layers=1, n_latent=N_LATENT, compile_model=False,
    )


def trained_model(memory_mode='CPU', adata=None, num_workers=NUM_WORKERS, accelerator='cpu'):
    """make_model(memory_mode, adata, num_workers), trained for one epoch on accelerator."""
    model = make_model(memory_mode, adata, num_workers)
    model.train(max_epochs=1, batch_size=64, accelerator=accelerator)
    return model


@pytest.fixture
def no_gpu(monkeypatch):
    """Pretend that no CUDA GPU is available, so the fallback is tested (and fails on old code) on GPU nodes too."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def num_workers_warnings(record):
    """The recorded warnings about num_workers, out of all recorded warnings."""
    return [warning for warning in record if 'num_workers' in str(warning.message)]


def get_inference(model, function, adata, memory_mode=None):
    """Call get_latent_representation or get_counterfactuals on adata (training data if None) and check the result's shape."""
    if function == 'latent':
        result = model.get_latent_representation(adata, memory_mode=memory_mode)
        assert result.shape == (N_CELLS, N_LATENT)
    else:
        result = model.get_counterfactuals(adata, memory_mode=memory_mode)
        assert result.shape == (N_CELLS, N_GENES)
    return result


# ---------------------------------------------------------------------------
# Creation: num_workers > 0 is refused in GPU memory modes
# ---------------------------------------------------------------------------
@GPU
@pytest.mark.parametrize('memory_mode, canonical', [('GPU', 'GPU'), ('SparseGPU', 'SparseGPU'), ('sparsegpu', 'SparseGPU')])
def test_gpu_memory_mode_with_workers_raises(memory_mode, canonical):
    # Worker processes cannot use CUDA. The error names the canonical memory mode
    with pytest.raises(ValueError, match=f"num_workers.*memory_mode='{canonical}'"):
        make_model(memory_mode)


@GPU
def test_sparse_gpu_without_workers_trains_and_embeds():
    # Control: num_workers=0 is the supported way to use a GPU memory mode
    model = trained_model('SparseGPU', num_workers=0, accelerator='gpu')
    assert model.is_trained
    get_inference(model, 'latent', None)


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed'])
def test_cpu_memory_modes_keep_workers(memory_mode, tmp_path):
    # Coverage: worker processes work in CPU memory modes, so num_workers is kept for training
    adata = make_adata()
    if memory_mode == 'backed':
        # Backed mode reads the counts from an .h5ad file, written to tmp_path
        adata.write_h5ad(tmp_path / 'adata.h5ad')
        adata = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')

    model = trained_model(memory_mode, adata=adata)
    assert model.is_trained
    assert model.settings['num_workers'] == NUM_WORKERS


@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
def test_gpu_memory_mode_fallback_keeps_workers(memory_mode, no_gpu):
    # Coverage: without a GPU, the memory mode falls back to a CPU memory mode before num_workers is checked,
    # so there is no error and the workers are kept, also for training
    with pytest.warns(UserWarning, match=f"memory_mode='{memory_mode}'"):
        model = make_model(memory_mode)
    assert model.settings['memory_mode'] in ('CPU', 'SparseCPU')
    assert model.settings['num_workers'] == NUM_WORKERS

    # accelerator='auto' picks the CPU with a warning (accelerator='cpu' refuses a GPU memory mode asked for)
    with pytest.warns(UserWarning, match='No CUDA GPU is available'):
        model.train(max_epochs=1, batch_size=64)
    assert model.is_trained
    assert model.settings['num_workers'] == NUM_WORKERS


# ---------------------------------------------------------------------------
# Inference: a query in a GPU memory mode uses 0 workers, with a warning
# ---------------------------------------------------------------------------
@GPU
@pytest.mark.parametrize('query', [True, False], ids=['query_data', 'training_data'])
@pytest.mark.parametrize('function', ['latent', 'counterfactual'])
@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
def test_inference_in_gpu_memory_mode_uses_no_workers(memory_mode, function, query):
    model = trained_model('CPU')
    adata = make_adata() if query else None

    # Worker processes cannot use the CUDA tensors of a GPU memory mode
    with pytest.warns(UserWarning, match='num_workers') as record:
        get_inference(model, function, adata, memory_mode=memory_mode)
    # One warning per call, naming the user's get_*(...) line (here, in get_inference in this file)
    assert [warning.filename for warning in num_workers_warnings(record)] == [__file__]

    # Coverage: the model keeps its workers, so later queries in a CPU memory mode use them without a warning
    assert model.settings['num_workers'] == NUM_WORKERS
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        get_inference(model, function, adata, memory_mode='CPU')
    assert num_workers_warnings(record) == []


@GPU
def test_inference_in_gpu_memory_mode_without_workers_does_not_warn():
    # Coverage: with num_workers=0 there is nothing to change, so there is no warning
    model = trained_model('CPU', num_workers=0)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        get_inference(model, 'latent', None, memory_mode='SparseGPU')
    assert num_workers_warnings(record) == []


def test_inference_fallback_to_cpu_memory_mode_keeps_workers(no_gpu):
    # Coverage: without a GPU, a SparseGPU query falls back to SparseCPU, which can use the workers, so only the
    # memory_mode fallback warns
    model = trained_model('CPU')

    with pytest.warns(UserWarning, match="memory_mode='SparseGPU'.*'SparseCPU'") as record:
        get_inference(model, 'latent', make_adata(), memory_mode='SparseGPU')
    assert num_workers_warnings(record) == []


# ---------------------------------------------------------------------------
# num_workers='auto', the default: the number of workers per training device, memory mode and usable CPUs
# ---------------------------------------------------------------------------
# (memory mode, usable CPUs, workers 'auto' picks on a GPU). On the CPU it picks 0 in every case
AUTO_ON_A_GPU = [
    ('GPU', 64, 0), ('SparseGPU', 64, 0), ('CPU', 64, 0),
    ('SparseCPU', 1, 0), ('SparseCPU', 11, 0), ('SparseCPU', 12, 2), ('SparseCPU', 64, 2),
    ('backed', 1, 0), ('backed', 2, 2), ('backed', 3, 2), ('backed', 4, 3), ('backed', 8, 7), ('backed', 12, 11),
    ('backed', 32, 31), ('backed', 33, 32), ('backed', 64, 32),
]


@pytest.fixture
def devices():
    """piano.core.devices, imported here so that a missing function fails only the tests that use it."""
    return importlib.import_module('piano.core.devices')


def use_cpus(monkeypatch, n_cpus):
    """Pretend that this process may run on n_cpus CPUs."""
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(n_cpus)), raising=False)


def training_note(capsys, model, **train_kwargs):
    """Train model for one epoch with piano's notes on, and return its training-start note."""
    capsys.readouterr()
    model.train(max_epochs=1, batch_size=64, **train_kwargs)
    return next(line for line in capsys.readouterr().out.splitlines() if 'using device=' in line)


def backed_adata(tmp_path):
    """make_adata() written to an .h5ad file in tmp_path and read back backed."""
    make_adata().write_h5ad(tmp_path / 'adata.h5ad')
    return ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')


@pytest.mark.parametrize('device', ['cuda', 'cuda:0', torch.device('cuda', 0)])
@pytest.mark.parametrize('memory_mode, n_cpus, expected', AUTO_ON_A_GPU)
def test_auto_workers_on_a_gpu(memory_mode, n_cpus, expected, device, devices, monkeypatch):
    use_cpus(monkeypatch, n_cpus)
    assert devices.auto_num_workers(memory_mode, device) == expected


@pytest.mark.parametrize('device', ['cpu', torch.device('cpu')])
@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed'])
def test_auto_workers_on_the_cpu_are_none(memory_mode, device, devices, monkeypatch):
    # Training on the CPU: the workers would compete with training for the same CPUs
    use_cpus(monkeypatch, 64)
    assert devices.auto_num_workers(memory_mode, device) == 0


def test_auto_workers_count_all_cpus_where_there_is_no_affinity(devices, monkeypatch):
    # Some platforms (macOS) have no os.sched_getaffinity: the CPUs are then all of the machine's
    monkeypatch.delattr(os, 'sched_getaffinity', raising=False)
    monkeypatch.setattr(os, 'cpu_count', lambda: 12)
    assert devices.auto_num_workers('SparseCPU', 'cuda') == 2
    assert devices.auto_num_workers('backed', 'cuda') == 11


@pytest.mark.parametrize('num_workers, expected', [('auto', 7), (0, 0), (3, 3), (40, 40)])
def test_loader_workers_resolve_only_auto(num_workers, expected, devices, monkeypatch):
    # An explicit number always wins, also above the usable CPUs
    use_cpus(monkeypatch, 8)
    assert devices.loader_num_workers(num_workers, 'backed', 'cuda') == expected


@pytest.mark.parametrize('model_class', [piano.model.PIANO, piano.model.SCVI])
def test_auto_is_the_default_and_is_kept_through_training_and_saving(model_class, tmp_path):
    model = model_class(make_adata(), batch_key='batch', memory_mode='CPU', n_hidden=16, n_layers=1,
                        n_latent=N_LATENT, compile_model=False)
    assert model.settings['num_workers'] == 'auto'

    # The setting stays 'auto' after training and through a save and load: the number is chosen for each run
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')
    assert model.settings['num_workers'] == 'auto'
    model.save(tmp_path / 'model')
    loaded = model_class.load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')
    assert loaded.settings['num_workers'] == 'auto'


@pytest.mark.parametrize('value, message', [
    ('automatic', "num_workers must be an integer or 'auto'"), ('all', "num_workers must be an integer or 'auto'"),
    (1.5, "num_workers must be an integer or 'auto'"), (True, "num_workers must be an integer or 'auto'"),
    (-1, 'num_workers must be at least 0'),
])
def test_num_workers_that_is_neither_auto_nor_a_count_raises(value, message):
    with pytest.raises(ValueError, match=message):
        make_model(num_workers=value)


@pytest.mark.parametrize('memory_mode', ['GPU', 'SparseGPU'])
def test_auto_in_a_gpu_memory_mode_trains_without_workers(memory_mode, capsys, monkeypatch):
    # 'auto' is no request for workers, so a GPU memory mode takes it (without a GPU, the memory mode falls back to
    # its CPU one, where training on the CPU uses no workers either)
    turn_notes_on(monkeypatch)
    use_cpus(monkeypatch, 64)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # The fallback's warnings without a GPU
        model = make_model(memory_mode, num_workers='auto')
        note = training_note(capsys, model)
    assert '(num_workers=0)' in note


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU', 'backed'])
def test_training_on_the_cpu_uses_no_workers_by_default(memory_mode, capsys, monkeypatch, tmp_path):
    turn_notes_on(monkeypatch)
    use_cpus(monkeypatch, 64)
    adata = backed_adata(tmp_path) if memory_mode == 'backed' else None
    note = training_note(capsys, make_model(memory_mode, adata=adata, num_workers='auto'), accelerator='cpu')
    assert f'memory_mode={memory_mode} (num_workers=0)' in note


@pytest.mark.parametrize('model_class', [piano.model.PIANO, piano.model.SCVI])
def test_scvi_and_piano_notes_name_the_workers_used(model_class, capsys, monkeypatch):
    # scVI mode builds its loaders in its own plan, which uses the same number
    turn_notes_on(monkeypatch)
    model = model_class(make_adata(), batch_key='batch', memory_mode='SparseCPU', num_workers=1, n_hidden=16,
                        n_layers=1, n_latent=N_LATENT, compile_model=False)
    assert '(num_workers=1)' in training_note(capsys, model, accelerator='cpu')


@GPU
@pytest.mark.parametrize('memory_mode, n_cpus, num_workers, expected', [
    ('SparseCPU', 16, 'auto', 2), ('SparseCPU', 8, 'auto', 0), ('backed', 8, 'auto', 7), ('backed', 1, 'auto', 0),
    ('CPU', 64, 'auto', 0),
    # An explicit number always wins
    ('SparseCPU', 16, 1, 1), ('SparseCPU', 4, 3, 3), ('CPU', 64, 2, 2), ('backed', 8, 0, 0),
])
def test_training_on_a_gpu_uses_the_auto_workers(memory_mode, n_cpus, num_workers, expected, capsys, monkeypatch,
                                                 tmp_path):
    turn_notes_on(monkeypatch)
    use_cpus(monkeypatch, n_cpus)
    adata = backed_adata(tmp_path) if memory_mode == 'backed' else None
    model = make_model(memory_mode, adata=adata, num_workers=num_workers)
    note = training_note(capsys, model, accelerator='gpu')
    assert f'memory_mode={memory_mode} (num_workers={expected})' in note
    assert model.settings['num_workers'] == num_workers


@GPU
def test_auto_workers_train_the_same_model_as_no_workers(monkeypatch):
    # The workers only read the batches the main process's sampler picks, in its order, so deterministic training
    # gives the same weights bit for bit with 'auto' (2 workers here) as with none
    use_cpus(monkeypatch, 16)
    latents = []
    for num_workers in ('auto', 0):
        model = piano.model.PIANO(make_adata(), memory_mode='SparseCPU', num_workers=num_workers,
                                  categorical_covariate_keys=['batch'], n_hidden=16, n_layers=1, n_latent=N_LATENT,
                                  compile_model=False, deterministic=True, random_seed=0)
        model.train(max_epochs=2, batch_size=64, accelerator='gpu')
        latents.append(model.get_latent_representation())
    np.testing.assert_array_equal(latents[0], latents[1])


@GPU
def test_auto_inference_in_a_gpu_memory_mode_does_not_warn(monkeypatch):
    # 'auto' asks for no particular number, so reading in GPU memory with no workers is no change to warn about
    use_cpus(monkeypatch, 64)
    model = trained_model('SparseCPU', num_workers='auto', accelerator='gpu')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        get_inference(model, 'latent', None, memory_mode='SparseGPU')
    assert num_workers_warnings(record) == []


@GPU
def test_auto_inference_after_load_weights_reads_with_workers_for_the_gpu(monkeypatch, tmp_path):
    # load_weights moves the model to the GPU, so 'auto' picks the GPU's workers for its inference ('SparseCPU' with
    # 16 CPUs: 2), which give the same latents as no workers
    trained = trained_model('SparseCPU', num_workers=0)
    torch.save(trained.module.state_dict(), tmp_path / 'weights.pt')
    use_cpus(monkeypatch, 16)
    latents = []
    for num_workers in ('auto', 0):
        model = make_model('SparseCPU', num_workers=num_workers)
        model.load_weights(tmp_path / 'weights.pt')
        assert model.device.type == 'cuda'
        latents.append(get_inference(model, 'latent', None))
    np.testing.assert_array_equal(latents[0], latents[1])


def test_auto_is_taken_in_any_case():
    # As accelerator and memory_mode; the setting stores 'auto'
    assert make_model(num_workers='AUTO').settings['num_workers'] == 'auto'


# The three training plans, each with its own loaders: PIANO, scVI mode, and exact scVI mode
PLAN_MODELS = {
    'piano': lambda **kwargs: piano.model.PIANO(make_adata(), categorical_covariate_keys=['batch'], **kwargs),
    'scvi': lambda **kwargs: piano.model.SCVI(make_adata(), batch_key='batch', **kwargs),
    'exact_scvi': lambda **kwargs: piano.model.SCVI(make_adata(), batch_key='batch', exact=True, **kwargs),
}
SMALL_PLAN_SETTINGS = {'memory_mode': 'SparseCPU', 'n_hidden': 16, 'n_layers': 1, 'n_latent': N_LATENT,
                       'compile_model': False, 'random_seed': 0}


@pytest.mark.parametrize('plan', list(PLAN_MODELS))
def test_each_plan_trains_with_the_workers_auto_picks(plan, devices, capsys, monkeypatch):
    # On the CPU 'auto' picks none, so the rule is replaced by one that picks 2, to run each plan's loaders with
    # workers end to end
    turn_notes_on(monkeypatch)
    monkeypatch.setattr(devices, 'auto_num_workers', lambda memory_mode, device: 2)
    model = PLAN_MODELS[plan](num_workers='auto', **SMALL_PLAN_SETTINGS)
    assert '(num_workers=2)' in training_note(capsys, model, accelerator='cpu')
    assert model.get_latent_representation().shape == (N_CELLS, N_LATENT)


@pytest.mark.parametrize('plan', list(PLAN_MODELS))
def test_deterministic_training_is_the_same_with_any_number_of_workers(plan):
    # With deterministic=True the same seed trains on the same batches in the same order with or without workers. On
    # one CPU thread training is otherwise bit-identical, so the latents are compared exactly
    latents = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for num_workers in (0, 2):
            model = PLAN_MODELS[plan](num_workers=num_workers, deterministic=True, **SMALL_PLAN_SETTINGS)
            model.train(max_epochs=3, batch_size=64, accelerator='cpu')
            latents.append(model.get_latent_representation())
    finally:
        torch.set_num_threads(threads)
    np.testing.assert_array_equal(latents[0], latents[1])


@pytest.mark.parametrize('plan, deterministic, persistent', [
    ('piano', False, True), ('scvi', False, True), ('piano', True, False), ('scvi', True, False),
    # Exact scVI mode starts its workers each epoch, as scvi-tools does
    ('exact_scvi', False, False),
])
def test_workers_are_kept_across_epochs_only_without_deterministic(plan, deterministic, persistent, monkeypatch):
    # Kept workers save starting them each epoch, which is the default for speed; deterministic=True starts them anew,
    # so that the batch order does not depend on the number of workers
    training_plans = importlib.import_module('piano.core.training_plans')
    loaders = []

    def recording_loader(*args, **kwargs):
        loaders.append(kwargs)
        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(training_plans, 'DataLoader', recording_loader)
    model = PLAN_MODELS[plan](num_workers=2, deterministic=deterministic, **SMALL_PLAN_SETTINGS)
    model.train(max_epochs=2, batch_size=64, accelerator='cpu')
    assert loaders and all(kwargs['persistent_workers'] is persistent for kwargs in loaders)
