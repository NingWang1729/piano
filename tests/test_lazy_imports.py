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
import subprocess
import sys
import textwrap

import pytest

# Repository root, so the subprocesses import this checkout of piano
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Slow or optional dependencies that must only load when a function needing them is used (triton: SparseGPU only)
HEAVY_MODULES = ['umap', 'pynndescent', 'faiss', 'scib_metrics', 'jax', 'triton']

# Names that piano.utils loads lazily, with the submodule that defines each
LAZY_NAMES = {
    'faiss_knn': 'piano.utils.umap',
    'faiss_knn_to_umap_graph': 'piano.utils.umap',
    'pca_init': 'piano.utils.umap',
    'optimize_embedding': 'piano.utils.umap',
    'faiss_umap': 'piano.utils.umap',
    'FAISS_KNN': 'piano.utils.knn',
    'SparseTritonMatrix': 'piano.utils.triton_sparse',
}


def run_python(code):
    """Run code in a fresh interpreter (so sys.modules starts empty) and return its stdout."""
    result = subprocess.run(
        [sys.executable, '-c', textwrap.dedent(code)],
        cwd=REPO_ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
        capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def loaded_heavy_modules(import_statement):
    """Return the heavy modules present in sys.modules after running import_statement."""
    stdout = run_python(f'''
        import json
        import sys
        {import_statement}
        print(json.dumps([m for m in {HEAVY_MODULES!r} if m in sys.modules]))
    ''')
    return json.loads(stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Importing piano does not load the slow optional dependencies
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('import_statement', [
    'import piano', 'from piano import *', 'from piano.model import PIANO', 'import piano.utils',
])
def test_import_piano_skips_heavy_modules(import_statement):
    assert loaded_heavy_modules(import_statement) == []


# ---------------------------------------------------------------------------
# The root exposes namespaces. Utilities live in piano.utils.
# ---------------------------------------------------------------------------
def test_public_exports():
    import piano

    assert set(piano.__all__) == {'settings', 'model', 'nn', 'data', 'pp', 'tl', 'pl', 'utils'}
    datasets = {'AnnDataset', 'SparseGPUAnnDataset', 'SparseCPUAnnDataset', 'BackedAnnDataset',
                'ConcatAnnDataset', 'TensorBatchSampler'}
    assert set(piano.data.__all__) == {'DataSource', *datasets}
    assert isinstance(piano.data.DataSource, type)
    for name in datasets:
        assert hasattr(piano.data, name)
        assert not hasattr(piano.utils, name)
        assert not hasattr(piano, name)
    for name in ('TrainingData', 'make_dataset', 'make_loader'):
        assert not hasattr(piano.data, name)
    utilities = {
        'encode_categorical_covariates', 'encode_continuous_covariates',
        'read_gene_set_genes', 'time_code', *LAZY_NAMES,
    }
    assert utilities <= set(piano.utils.__all__)
    assert 'highly_variable_genes' not in piano.utils.__all__
    assert callable(piano.pp.highly_variable_genes)
    assert callable(piano.pp.neighbors)
    assert callable(piano.tl.umap)
    assert callable(piano.pl.umap)
    assert callable(piano.pl.plot_umaps)
    assert not hasattr(piano.utils, 'plot_umaps')
    for name in utilities:
        assert not hasattr(piano, name), name


def test_lazy_names_resolve():
    stdout = run_python(f'''
        import importlib
        import piano
        from piano.utils import *
        for name, module in {LAZY_NAMES!r}.items():
            expected = getattr(importlib.import_module(module), name)
            assert getattr(piano.utils, name) is expected, name
            assert globals()[name] is expected, name
        print('ok')
    ''')
    assert stdout.strip().splitlines()[-1] == 'ok'


def test_model_classes_resolve_after_import_piano_without_heavy_modules():
    # piano.model.SCVI works after a plain `import piano`, and loads neither scvi-tools nor the heavy modules
    stdout = run_python(f'''
        import json
        import sys
        import piano
        assert piano.model.SCVI.__name__ == 'SCVI'
        print(json.dumps([m for m in {[*HEAVY_MODULES, 'scvi', 'lightning']!r} if m in sys.modules]))
    ''')
    assert json.loads(stdout.strip().splitlines()[-1]) == []


def test_unknown_attribute_raises():
    stdout = run_python('''
        import piano
        try:
            piano.not_a_piano_function
        except AttributeError as error:
            print(error)
    ''')
    assert "module 'piano' has no attribute 'not_a_piano_function'" in stdout


# ---------------------------------------------------------------------------
# The command line interface loads scib_metrics (and JAX) only when benchmarking
# ---------------------------------------------------------------------------
def test_cli_import_skips_scib_metrics():
    # Importing the module defines main() and its imports without running the pipeline
    loaded = loaded_heavy_modules('import piano.__main__')
    assert 'scib_metrics' not in loaded
    assert 'jax' not in loaded


def test_cli_without_scib_metrics_fails_at_startup():
    # With --scib_benchmarking, a missing scib_metrics must fail before anything else runs (previously it failed
    # after training). The arguments hold only scib_benchmarking, so reading any other argument first would raise
    # an AttributeError instead
    stdout = run_python('''
        import argparse
        import sys
        sys.modules['scib_metrics'] = None  # Makes `import scib_metrics` raise ImportError, as if it were not installed
        from piano.__main__ import main
        try:
            main(argparse.Namespace(scib_benchmarking=True))
        except Exception as error:
            print(type(error).__name__)
    ''')
    assert stdout.strip().splitlines()[-1] in ('ImportError', 'ModuleNotFoundError')


# ---------------------------------------------------------------------------
# The Composer is gone: piano.model.PIANO and SCVI replace it
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('module', ['piano', 'piano.utils'])
def test_composer_is_no_longer_a_name_of_piano(module):
    with pytest.raises(AttributeError):
        getattr(importlib.import_module(module), 'Composer')


def test_composer_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('piano.utils.composer')
