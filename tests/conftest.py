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

import os

import pytest
import torch

# Deterministic GPU training needs CUBLAS_WORKSPACE_CONFIG, which torch reads only once, at the first GPU matrix product in
# the process. A Composer with deterministic=True (the default) sets it, which is enough in a fresh process such as a
# user's script, but in this test session earlier tests may already have used the GPU. Set it for the whole session, before
# any test runs; tests/test_determinism.py checks the Composer's own setting in a separate process
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


@pytest.fixture
def restore_determinism_flags(monkeypatch):
    """
    Restore torch's determinism flags and CUBLAS_WORKSPACE_CONFIG after the test.

    deterministic=True sets the flags and may set the variable. The variable is set through monkeypatch first, so that
    monkeypatch's undo restores it even if the test deletes it and the code under test sets it again. The fixture yields
    monkeypatch.
    """
    cudnn_deterministic, cudnn_benchmark = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8'))
    yield monkeypatch
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_deterministic, cudnn_benchmark
    torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
