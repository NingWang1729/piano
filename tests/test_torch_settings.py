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

import dataclasses
import importlib
import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

import piano.model
from settings_helpers import turn_notes_on

# piano.core.torch_settings is imported inside each test (the torch_settings fixture), so a missing module fails each
# test that needs it, and the model-class tests at the end pass or fail for their own reasons

DETERMINISTIC_NOTE = "Note: deterministic=True sets the environment variable CUBLAS_WORKSPACE_CONFIG=':4096:8'"


@pytest.fixture
def torch_settings():
    """The module under test, imported here so that its absence fails only the tests that use it."""
    return importlib.import_module('piano.core.torch_settings')


# ---------------------------------------------------------------------------
# matmul_precision and scvi_tools_backend_settings: set inside the with block, the caller's settings restored on exit
# ---------------------------------------------------------------------------
@pytest.fixture
def restore_torch_settings():
    """Restore the process-wide torch settings these tests change, for later tests."""
    precision = torch.get_float32_matmul_precision()
    algorithms = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.set_float32_matmul_precision(precision)
    torch.use_deterministic_algorithms(algorithms[0], warn_only=algorithms[1])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn


@pytest.mark.parametrize('caller, inside', [('highest', 'high'), ('high', 'highest')])
def test_matmul_precision_sets_and_restores(caller, inside, torch_settings, restore_torch_settings):
    torch.set_float32_matmul_precision(caller)
    with torch_settings.matmul_precision(inside):
        assert torch.get_float32_matmul_precision() == inside
    assert torch.get_float32_matmul_precision() == caller


def test_matmul_precision_restores_on_an_exception(torch_settings, restore_torch_settings):
    torch.set_float32_matmul_precision('highest')
    with pytest.raises(KeyError):
        with torch_settings.matmul_precision('high'):
            raise KeyError('inside')
    assert torch.get_float32_matmul_precision() == 'highest'


def test_scvi_tools_backend_settings_sets_and_restores(torch_settings, restore_torch_settings):
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, False
    torch.use_deterministic_algorithms(True, warn_only=True)
    with pytest.raises(KeyError):
        with torch_settings.scvi_tools_backend_settings():
            # scvi-tools' settings: cuDNN deterministic and benchmarking, no deterministic algorithms
            assert (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) == (True, True)
            assert not torch.are_deterministic_algorithms_enabled()
            raise KeyError('inside')
    assert (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) == (False, False)
    assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()


# ---------------------------------------------------------------------------
# set_deterministic: torch's determinism flags and CUBLAS_WORKSPACE_CONFIG, process-wide
# ---------------------------------------------------------------------------
@pytest.fixture
def restore_determinism_flags(monkeypatch):
    """
    Restore torch's process-wide determinism flags and CUBLAS_WORKSPACE_CONFIG after the test. The variable is set
    through monkeypatch first, so that monkeypatch's undo restores it (or removes it) even if the test deletes it and
    the code under test sets it again.
    """
    cudnn_deterministic, cudnn_benchmark = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8'))
    yield monkeypatch
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_deterministic, cudnn_benchmark
    torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)


def settings_in_effect(torch_settings, set_cublas_workspace_config):
    """The DeterminismSettings that torch's flags and the environment now hold."""
    return torch_settings.DeterminismSettings(
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        set_cublas_workspace_config=set_cublas_workspace_config,
    )


def test_set_deterministic_true_sets_flags_and_variable(restore_determinism_flags, torch_settings):
    """
    Without CUBLAS_WORKSPACE_CONFIG, flag True sets it to ':4096:8' and turns on the flags, and its record says so and
    that it set the variable.
    """
    monkeypatch = restore_determinism_flags
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    torch.backends.cudnn.benchmark = True

    applied = torch_settings.set_deterministic(True)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    assert torch.are_deterministic_algorithms_enabled()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert applied == settings_in_effect(torch_settings, set_cublas_workspace_config=True)


def test_set_deterministic_prints_and_warns_nothing(restore_determinism_flags, capsys, torch_settings):
    """
    train() prints the note and gives the CUDA warning; set_deterministic only returns what it applied.
    """
    monkeypatch = restore_determinism_flags
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        torch_settings.set_deterministic(True)
    assert capsys.readouterr().out == ''


def test_set_deterministic_true_keeps_users_variable(restore_determinism_flags, torch_settings):
    """A CUBLAS_WORKSPACE_CONFIG the user set is kept, and the record says set_deterministic did not set it."""
    monkeypatch = restore_determinism_flags
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':16:8')

    applied = torch_settings.set_deterministic(True)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':16:8'
    assert torch.backends.cudnn.deterministic is True
    assert torch.are_deterministic_algorithms_enabled()
    assert applied == settings_in_effect(torch_settings, set_cublas_workspace_config=False)


def test_set_deterministic_false_turns_flags_off(restore_determinism_flags, torch_settings):
    """
    Flag False turns off what an earlier deterministic run turned on and leaves cudnn.benchmark and the variable alone,
    and its record says so.
    """
    monkeypatch = restore_determinism_flags
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(True)

    applied = torch_settings.set_deterministic(False)
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True
    assert not torch.are_deterministic_algorithms_enabled()
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    assert applied == settings_in_effect(torch_settings, set_cublas_workspace_config=False)


def test_set_deterministic_record_is_frozen(restore_determinism_flags, torch_settings):
    """The record is what was applied: it cannot be changed afterwards."""
    applied = torch_settings.set_deterministic(True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        applied.cudnn_benchmark = True


# ---------------------------------------------------------------------------
# The model classes' train() on top of set_deterministic: its note (when notes are on) and its warning
# ---------------------------------------------------------------------------
def make_adata():
    """200 cells, 30 genes of Poisson counts and a two-value batch column."""
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], 200))}, index=[str(i) for i in range(200)])
    adata = ad.AnnData(X=rng.poisson(1.0, size=(200, 30)).astype(np.float32), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(30)]
    return adata


def train_deterministic_model():
    """Train a small PIANO model with deterministic=True for one epoch on the CPU."""
    model = piano.model.PIANO(make_adata(), categorical_covariate_keys=['batch'], memory_mode='CPU',
                              compile_model=False, n_hidden=16, n_layers=1, n_latent=4, deterministic=True)
    model.train(max_epochs=1, batch_size=64, accelerator='cpu')


def test_train_prints_deterministic_note_when_it_sets_the_variable(restore_determinism_flags, capsys):
    monkeypatch = restore_determinism_flags
    turn_notes_on(monkeypatch)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    # Earlier tests may have started CUDA on a GPU machine, which would add the CUDA-in-use warning; check only the note
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    train_deterministic_model()
    assert capsys.readouterr().out.count(DETERMINISTIC_NOTE) == 1


def test_train_prints_no_note_for_the_users_variable(restore_determinism_flags, capsys):
    monkeypatch = restore_determinism_flags
    turn_notes_on(monkeypatch)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    train_deterministic_model()
    assert DETERMINISTIC_NOTE not in capsys.readouterr().out


def test_train_warns_when_cuda_is_already_in_use(restore_determinism_flags):
    """Setting the variable after CUDA started may be too late, so train() warns (notes on or off)."""
    monkeypatch = restore_determinism_flags
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    # A real GPU needs its generators initialized before training saves their random state.
    if torch.cuda.is_available():
        torch.cuda.init()
    else:
        monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    with pytest.warns(UserWarning, match='CUDA is already in use'):
        train_deterministic_model()
