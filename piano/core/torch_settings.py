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

torch's precision and determinism settings, all process-wide: context managers that change some of them inside a with
block and restore the caller's settings on exit, also on an exception (other threads of the process see them inside
the block too), and set_deterministic, which sets the determinism flags for the rest of the process and reports whether
it set CUBLAS_WORKSPACE_CONFIG. Nothing here prints or warns, so each caller keeps its own messages.
"""

import os
from contextlib import contextmanager

import torch


@contextmanager
def matmul_precision(precision):
    """
    Set torch's float32 matmul precision to precision inside the with block, and restore the caller's setting on exit,
    also on an exception. The setting is process-wide, so other threads of the process see it too inside the block.
    """
    caller_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(caller_precision)


@contextmanager
def scvi_tools_backend_settings():
    """
    Exact scVI mode: inside the with block, torch's cuDNN and determinism settings are those scvi-tools trains with
    (cudnn.deterministic and cudnn.benchmark on, no torch.use_deterministic_algorithms), whatever deterministic is;
    the caller's settings are restored on exit. They are process-wide, so other threads see them during the block.
    """
    caller_settings = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
                       torch.are_deterministic_algorithms_enabled(),
                       torch.is_deterministic_algorithms_warn_only_enabled())
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, True
    torch.use_deterministic_algorithms(False)
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = caller_settings[:2]
        torch.use_deterministic_algorithms(caller_settings[2], warn_only=caller_settings[3])


def set_deterministic(flag) -> bool:
    """Set torch's process-wide determinism flags. Return True only when this call sets CUBLAS_WORKSPACE_CONFIG."""
    if not flag:
        # These settings are process-wide, so turn off what an earlier deterministic run turned on; cudnn.benchmark
        # is left as it is
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)
        return False

    # Deterministic cuBLAS matrix products need a fixed workspace size, set by an environment variable
    # (https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility); without it, deterministic training on a
    # GPU fails at the first matrix product. Set it unless the user chose a value. torch reads it only once, at the
    # first GPU matrix product in the process (checked with torch 2.7.1), so this works before any GPU work, as in a
    # usual script, and is too late if the process already ran GPU matrix products
    sets_variable = 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    if sets_variable:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return sets_variable
