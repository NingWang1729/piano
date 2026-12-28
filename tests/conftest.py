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
# the process. train() with deterministic=True sets it, which is enough in a fresh process such as a user's script, but
# in this test session earlier tests may already have used the GPU. Set it for the whole session, before any test runs;
# tests/test_determinism.py checks piano's own setting in a separate process
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


@pytest.fixture
def compiled_distribution_defaults(monkeypatch):
    """Use the distribution validation setting that torch.compile selects on its first call."""
    # Importing Pyro later can turn validation back on. Its checks break a full graph.
    # Restore the caller's setting after each test, even if compilation fails.
    monkeypatch.setattr(torch.distributions.Distribution, '_validate_args', False)
    # A different batch shape from an earlier test can make Dynamo retry with symbolic shapes.
    # Each test checks a single model and requires its own full graph.
    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()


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


def run_invalid_args(args):
    import contextlib
    import io
    import runpy
    import subprocess
    import sys
    from unittest.mock import patch

    stderr = io.StringIO()
    threads = torch.get_num_threads()
    try:
        with patch.object(sys, 'argv', ['piano', *args]), contextlib.redirect_stderr(stderr):
            with pytest.raises(SystemExit) as exit_info:
                runpy.run_module('piano.__main__', run_name='__main__')
    finally:
        if threads != torch.get_num_threads():
            torch.set_num_threads(threads)
    return subprocess.CompletedProcess(args, exit_info.value.code, stderr=stderr.getvalue())


@pytest.fixture(scope='session')
def reject_cli():
    """One isolated CPU interpreter for argument errors. Keep startup and environment tests separate."""
    yield from cli_worker(True, run_invalid_args)


@pytest.fixture(scope='session')
def reject_gpu_cli():
    yield from cli_worker(False, run_invalid_args)


def run_recording(args, output_only):
    """Exercise parsing and preprocessing, stopping at the public train call or before the first update."""
    import functools
    import runpy
    import sys
    import piano.model
    from piano.core.trainer import Trainer

    class Recorded(Exception):
        pass

    result = {}
    threads = torch.get_num_threads()

    def record_train(train):
        @functools.wraps(train)
        def record(self, **kwargs):
            for name in ('show_minibatch_progress', 'enable_progress_bar', 'early_stopping_monitor'):
                result[name] = kwargs.get(name, 'not passed')
            raise Recorded
        return record

    def record_input(init):
        def record(self, adata, *args, **kwargs):
            result['n_genes'] = (adata[0] if isinstance(adata, (list, tuple)) else adata).n_vars
            init(self, adata, *args, **kwargs)
        return record

    def record_settings(self, *args, **kwargs):
        for group in self.run.config.as_dict().values():
            result.update(group)
        raise Recorded

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, 'argv', ['piano', *args])
            for cls in (piano.model.SCVI, piano.model.PIANO):
                if output_only:
                    patch.setattr(cls, 'train', record_train(cls.train))
                else:
                    patch.setattr(cls, '__init__', record_input(cls.__init__))
            patch.setattr(Trainer, 'fit', record_settings)
            with pytest.raises(Recorded):
                runpy.run_module('piano.__main__', run_name='__main__')
    finally:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
    return result


@pytest.fixture(scope='session')
def training_settings():
    yield from cli_worker(True, run_recording, False)


@pytest.fixture(scope='session')
def record_train():
    yield from cli_worker(True, run_recording, True)


def cli_worker(hide_cuda, operation, *options):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
        def run(entry_point, args):
            assert entry_point == 'piano'
            return pool.submit(operation, args, *options).result(timeout=600)

        with pytest.MonkeyPatch.context() as env:
            if hide_cuda:
                env.setenv('CUDA_VISIBLE_DEVICES', '')
            pool.submit(os.getpid).result(timeout=600)
        yield run
