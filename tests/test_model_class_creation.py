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

# Tests of what creating a model of piano.model.SCVI or piano.model.PIANO does and checks: the AnnDatas it takes, the
# process-wide torch settings it leaves alone until train(), the C++ compiler check and the GPU memory mode's fallback
# without a GPU. Small explicit settings, so each model builds in well under a second on the CPU.

import inspect
import os
import resource
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano
import piano.model
from piano import Composer
# The fixtures of the compiler tests: no CUDA GPU, and no C++ compiler for torch to find
from test_compile_model import no_cpp_compiler, no_gpu  # noqa: F401 (pytest fixtures)

N_CELLS = 200
N_GENES = 30
SEED = 3
SMALL_NETWORK = {'n_hidden': 16, 'n_latent': 4, 'n_layers': 1}
SMALL_TRAINING = {'max_epochs': 1, 'batch_size': 64, 'accelerator': 'cpu'}
CLASS_NAMES = ['SCVI', 'PIANO']
NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


# deterministic=True sets torch's process-wide determinism flags: every test puts them back (tests/conftest.py)
pytestmark = pytest.mark.usefixtures('restore_determinism_flags')


@pytest.fixture(autouse=True)
def restore_piano_seed():
    """Put piano.settings.seed back after each test, since the tests set it."""
    seed = piano.settings.seed
    yield
    piano.settings.seed = seed


def make_adata(n_cells=N_CELLS, seed=0):
    """Return a small AnnData with Poisson counts in X and a batch column."""
    rng = np.random.default_rng(seed)
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)),
                       obs=pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))},
                                        index=[f'cell_{seed}_{i}' for i in range(n_cells)]))
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(class_name, adata=None, **kwargs):
    """Return a small, uncompiled model of the class, built on adata or on make_adata()."""
    piano.settings.seed = SEED
    kwargs = {'batch_key': 'batch', 'compile_model': False, **SMALL_NETWORK, **kwargs}
    return getattr(piano.model, class_name)(make_adata() if adata is None else adata, **kwargs)


# ---------------------------------------------------------------------------
# The AnnDatas: one AnnData, or a non-empty list or tuple of them
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('empty', [[], ()], ids=['list', 'tuple'])
def test_model_class_with_no_anndata_raises_value_error(class_name, empty):
    # A ValueError naming the fix, from the check the model classes share with the Composer
    with pytest.raises(ValueError, match='adata is empty: pass an AnnData or a non-empty list'):
        make_model(class_name, empty)


@pytest.mark.parametrize('empty', [[], ()], ids=['list', 'tuple'])
def test_composer_with_no_anndata_raises_value_error(tmp_path, empty):
    # The Composer and the model classes share one check
    with pytest.raises(ValueError, match='adata is empty: pass an AnnData or a non-empty list'):
        Composer(empty, memory_mode='CPU', outdir=str(tmp_path))


@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode', ['backed', 'CPU'])
def test_model_class_with_a_file_path_raises_type_error(class_name, memory_mode, tmp_path):
    # An entry that is not an AnnData is a TypeError naming how to read the file (it named the Composer before), also
    # in backed mode, which reads counts from the file
    with pytest.raises(TypeError, match='piano takes AnnData objects: read the file first'):
        make_model(class_name, [make_adata(), str(tmp_path / 'adata.h5ad')], memory_mode=memory_mode)


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_model_class_takes_a_tuple_of_anndatas(class_name):
    # Coverage (passes before the change): a tuple works as a list; the cells of both are the training cells
    model = make_model(class_name, (make_adata(), make_adata(n_cells=50, seed=1)))

    assert model.get_latent_representation().shape == (N_CELLS + 50, SMALL_NETWORK['n_latent'])


def test_settings_the_constructors_do_not_take_are_the_composers_defaults():
    # The model classes build with the Composer's defaults for the settings their constructors do not take: the table
    # they read them from (private) matches the Composer's signature
    from piano.model._base import UNEXPOSED_SETTING_DEFAULTS
    defaults = {name: parameter.default for name, parameter in inspect.signature(Composer).parameters.items()}

    assert {name: defaults[name] for name in UNEXPOSED_SETTING_DEFAULTS} == UNEXPOSED_SETTING_DEFAULTS


# ---------------------------------------------------------------------------
# torch's process-wide determinism flags: set by train(), not by creation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_creation_leaves_torch_determinism_flags_alone(class_name, monkeypatch):
    # Only train() sets them, as documented for deterministic ("process-wide"); a Composer sets them at creation.
    # train() may set CUBLAS_WORKSPACE_CONFIG; monkeypatch puts the caller's value back afterwards
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False

    model = make_model(class_name, deterministic=True)
    model.get_latent_representation()

    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.deterministic
    model.train(**SMALL_TRAINING)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_creation_with_deterministic_false_leaves_the_flags_on(class_name):
    # Creation leaves the caller's flags as they are, also with deterministic=False
    torch.use_deterministic_algorithms(True)

    make_model(class_name, deterministic=False)

    assert torch.are_deterministic_algorithms_enabled()


@NEEDS_GPU
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_first_gpu_train_in_a_fresh_process_sets_the_flags_before_cuda_starts(class_name, tmp_path):
    # torch reads CUBLAS_WORKSPACE_CONFIG once, at the first GPU matrix product in the process, and this test session
    # sets it at startup (conftest.py), so train in a separate process without it, as a user's script would start.
    # train() sets the flags (and the variable) before anything starts CUDA, so it does not warn that CUDA is already in
    # use
    path = tmp_path / 'adata.h5ad'
    make_adata().write_h5ad(path)
    script = textwrap.dedent(f"""
        import warnings
        import anndata, torch
        import piano.model
        model = piano.model.{class_name}(anndata.read_h5ad({str(path)!r}), batch_key='batch', compile_model=False,
                                         n_hidden=16, n_latent=4, n_layers=1, deterministic=True)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            model.train(max_epochs=1, batch_size=64, accelerator='gpu')
        print('CUDA warnings:', sum('CUDA is already in use' in str(warning.message) for warning in record))
        print('flags:', torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic)
    """)
    env = {key: value for key, value in os.environ.items() if key != 'CUBLAS_WORKSPACE_CONFIG'}
    env['PYTHONPATH'] = str(Path(piano.__file__).parents[1])
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env, cwd=tmp_path,
                            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))

    assert result.returncode == 0, result.stderr[-2000:]
    assert 'CUDA warnings: 0' in result.stdout, result.stdout
    assert 'flags: True True' in result.stdout, result.stdout


# ---------------------------------------------------------------------------
# Compiling on the CPU needs a C++ compiler: the model class raises at creation, as the Composer does
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_missing_cpp_compiler_raises_at_creation(class_name, no_gpu, no_cpp_compiler):
    # Coverage (passes before the change)
    with pytest.raises(RuntimeError, match=r'C\+\+ compiler.*compile_model=False'):
        make_model(class_name, compile_model=True)


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_missing_cpp_compiler_without_compilation_builds(class_name, no_gpu, no_cpp_compiler):
    # Coverage (passes before the change): compile_model=False needs no C++ compiler, to build or to train
    model = make_model(class_name, compile_model=False)

    assert model.get_latent_representation().shape == (N_CELLS, SMALL_NETWORK['n_latent'])
    model.train(**SMALL_TRAINING)
    assert model.is_trained


# ---------------------------------------------------------------------------
# A GPU memory mode without a GPU falls back to its CPU memory mode at creation, before num_workers is checked against
# it (num_workers > 0 is refused in GPU memory modes)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode, fallback', [('GPU', 'CPU'), ('SparseGPU', 'SparseCPU')])
def test_gpu_memory_mode_without_gpu_falls_back_before_the_num_workers_rule(class_name, no_gpu, memory_mode, fallback):
    # Coverage (passes before the change): one warning naming the memory mode to pass, and no ValueError for num_workers
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        model = make_model(class_name, memory_mode=memory_mode, num_workers=2)

    fallback_warnings = [str(warning.message) for warning in record if 'needs a CUDA GPU' in str(warning.message)]
    assert len(fallback_warnings) == 1
    assert f"memory_mode='{fallback}'" in fallback_warnings[0]
    assert model.get_latent_representation().shape == (N_CELLS, SMALL_NETWORK['n_latent'])


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_default_memory_mode_without_gpu_does_not_warn(class_name, no_gpu):
    # Coverage (passes before the change): memory_mode=None picks the CPU memory mode on a machine without a GPU, so
    # there is nothing to fall back from
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        make_model(class_name, num_workers=2)

    assert not [warning for warning in record if 'needs a CUDA GPU' in str(warning.message)]


# ---------------------------------------------------------------------------
# memory_mode: checked at creation, in any case
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode', ['disk', 'sparse_cpu'])
def test_unknown_memory_mode_raises_at_creation(class_name, memory_mode):
    # Earlier piano versions accepted it until the data were prepared: "Only GPU, SparseGPU, SparseCPU, CPU, and
    # backed modes are supported"
    with pytest.raises(ValueError, match=f"memory_mode must be one of .* not '{memory_mode}'"):
        make_model(class_name, memory_mode=memory_mode)


@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('memory_mode, canonical', [('cpu', 'CPU'), ('Cpu', 'CPU'), ('sparsecpu', 'SparseCPU'),
                                                    ('SPARSECPU', 'SparseCPU')])
def test_memory_mode_in_any_case_is_accepted(class_name, memory_mode, canonical):
    # Earlier piano versions accepted 'cpu' at creation and failed when the data were prepared
    model = make_model(class_name, memory_mode=memory_mode)
    assert model.settings['memory_mode'] == canonical

    # Training and inference work, and inference also takes a memory mode in any case
    model.train(**SMALL_TRAINING)
    latent = model.get_latent_representation(memory_mode=memory_mode.lower())
    assert latent.shape == (N_CELLS, SMALL_NETWORK['n_latent'])
    if class_name == 'PIANO':
        assert model.get_counterfactual(memory_mode=memory_mode.upper()).shape == (N_CELLS, N_GENES)
