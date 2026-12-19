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

# Tests of the example script run_piano_integration.py, which users copy and edit: it uses only piano's public API
# (import piano, then names from piano.__all__ and piano.model.__all__), importing it runs nothing, and it runs end to
# end in both modes, writing the model, checkpoints, latents, and plots (and with --counterfactual in PIANO mode the
# counterfactual counts) into --outdir. The end-to-end runs use a copy of the script with its size keywords shrunk, in a
# subprocess on the CPU; each takes tens of seconds, most of it importing scanpy, UMAP, and numba. Files go to
# pytest's tmp_path.

import ast
import collections
import json
import os
import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano
import piano.model

# Repository root: the subprocesses run there, so they import this checkout of piano
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, 'run_piano_integration.py')
# CUDA hidden, so every run trains on the CPU (memory_mode=None then picks 'CPU')
CPU_ENV = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
# Two files of 100 cells each, with the same barcodes, so the latents' obs names must be made unique; 60 genes, enough
# for seurat_v3's trend fit, and two batches of about 50 cells per file for the 15 neighbors of the UMAP
N_CELLS = 100
N_GENES = 60
N_FILES = 2
LATENT_SIZE = 4
# The script's size keywords, shrunk for tiny data, and compiling off (no C++ compiler needed)
TINY_SETTINGS = {'n_top_genes': 20, 'n_hidden': 8, 'n_layers': 1, 'latent_size': LATENT_SIZE, 'batch_size': 32,
                 'compile_model': False}
# Each shrunk keyword, by the call it belongs to: (called name, keyword) -> number of such calls. A renamed or moved
# keyword fails the run instead of quietly training the script's full-size defaults
EXPECTED_KEYWORDS = collections.Counter({
    ('piano.highly_variable_genes', 'n_top_genes'): 1,
    **{(model_class, keyword): 1 for model_class in ('piano.model.PIANO', 'piano.model.SCVI')
       for keyword in ('n_hidden', 'n_layers', 'latent_size', 'compile_model')},
    ('model.train', 'batch_size'): 2,
})
# The names that could reach piano's private parts around an attribute chain
FORBIDDEN_NAMES = {'getattr', 'vars', 'importlib', '__import__', 'exec', 'eval', 'globals', 'locals'}
MODEL_CLASSES = {'piano': piano.model.PIANO, 'scvi': piano.model.SCVI}
OBSM_KEYS = {'piano': 'X_PIANO', 'scvi': 'X_scVI'}
# The covariates of each mode's run. In PIANO mode the batch is a categorical covariate like any other, and the UMAP
# labels are left out, so they default to the covariates; in scVI mode the batch is scVI's batch, and the labels given;
# the PIANO run also writes the counterfactual counts (--counterfactual, PIANO mode only)
PIANO_ARGS = ['--categorical_covariate_keys', 'batch', 'cell_type', '--hvg_batch_key', 'batch']
MODE_ARGS = {
    'piano': [*PIANO_ARGS, '--counterfactual'],
    'scvi': ['--batch_key', 'batch', '--categorical_covariate_keys', 'cell_type', '--umap_labels', 'batch'],
}
# The model settings these arguments must reach, by the settings view's names (PIANO has no batch_key setting)
EXPECTED_SETTINGS = {
    'piano': {'categorical_covariate_keys': ('batch', 'cell_type')},
    'scvi': {'batch_key': 'batch', 'categorical_covariate_keys': ('cell_type',)},
}
EXPECTED_FIGURES = {'piano': ['X_umap__batch.png', 'X_umap__cell_type.png'], 'scvi': ['X_umap__batch.png']}


# ---------------------------------------------------------------------------
# Helpers: tiny data and runs of the script
# ---------------------------------------------------------------------------
def write_adatas(directory):
    """Write N_FILES seeded files of Poisson counts with 'batch' and 'cell_type' columns; return their paths."""
    rng = np.random.default_rng(0)
    gene_means = rng.gamma(shape=1.0, scale=1.0, size=N_GENES)
    paths = []
    for index in range(N_FILES):
        counts = rng.poisson(gene_means, size=(N_CELLS, N_GENES)).astype(np.float32)
        obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS)),
                            'cell_type': pd.Categorical(rng.choice(['x', 'y', 'z'], N_CELLS))},
                           index=[f'cell_{i}' for i in range(N_CELLS)])
        adata = ad.AnnData(X=csr_matrix(counts), obs=obs)
        adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
        path = str(directory / f'adata_{index}.h5ad')
        adata.write_h5ad(path)
        paths.append(path)
    return paths


def shrunk_keywords(tree):
    """Count the targeted keywords of tree by (called name, keyword)."""
    return collections.Counter((ast.unparse(node.func), keyword.arg) for node in ast.walk(tree)
                               if isinstance(node, ast.Call) for keyword in node.keywords
                               if keyword.arg in TINY_SETTINGS)


class ShrinkKeywords(ast.NodeTransformer):
    """Replaces the values of the size keywords with tiny ones, leaving every other keyword and call as written."""

    def __init__(self, sizes):
        self.sizes = sizes

    def visit_Call(self, node):
        self.generic_visit(node)
        for keyword in node.keywords:
            if keyword.arg in self.sizes:
                keyword.value = ast.Constant(self.sizes[keyword.arg])
        return node


def write_tiny_script(directory):
    """
    Write the script with TINY_SETTINGS to directory and return its path; the test fails unless each keyword is in the
    calls EXPECTED_KEYWORDS names.
    """
    with open(SCRIPT) as file:
        tree = ast.parse(file.read())
    assert shrunk_keywords(tree) == EXPECTED_KEYWORDS
    tree = ShrinkKeywords(TINY_SETTINGS).visit(tree)
    ast.fix_missing_locations(tree)
    path = directory / 'tiny_run_piano_integration.py'
    path.write_text(ast.unparse(tree))
    return str(path)


def run_script(script, args, timeout=900):
    """Run script with args in a fresh interpreter at the repository root, on the CPU; return the finished process."""
    code = f"import runpy, sys; sys.argv = {['run_piano_integration.py', *args]!r}; " \
           f"runpy.run_path({script!r}, run_name='__main__')"
    return subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout,
                          env=CPU_ENV)


@pytest.fixture(scope='module')
def data_paths(tmp_path_factory):
    return write_adatas(tmp_path_factory.mktemp('data'))


@pytest.fixture(scope='module', params=list(MODEL_CLASSES))
def script_run(request, tmp_path_factory, data_paths):
    """One end-to-end run of the shrunk script per mode, shared by the tests: (mode, finished process, outdir)."""
    mode = request.param
    directory = tmp_path_factory.mktemp(mode)
    outdir = directory / 'outdir'
    args = ['--adata_train_list', *data_paths, '--outdir', str(outdir), '--mode', mode, '--max_epochs', '1',
            *MODE_ARGS[mode]]
    return mode, run_script(write_tiny_script(directory), args), outdir


def finished_outdir(script_run):
    """The outdir of a run that finished without error."""
    _, result, outdir = script_run
    assert result.returncode == 0, result.stderr[-3000:]
    return outdir


# ---------------------------------------------------------------------------
# Public API only: an allowlist of what the script may reach in piano
# ---------------------------------------------------------------------------
def script_tree():
    with open(SCRIPT) as file:
        return ast.parse(file.read())


def attribute_chain(node):
    """Return the names of an attribute chain read from the name piano (piano.a.b: ['a', 'b']), else None."""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    return names[::-1] if isinstance(node, ast.Name) and node.id == 'piano' else None


def test_script_imports_piano_only_as_a_bare_import():
    imports = [node for node in ast.walk(script_tree()) if isinstance(node, (ast.Import, ast.ImportFrom))]
    piano_imports = [ast.unparse(node) for node in imports if isinstance(node, ast.Import)
                     and any(alias.name.split('.')[0] == 'piano' for alias in node.names)]
    from_piano = [ast.unparse(node) for node in imports if isinstance(node, ast.ImportFrom)
                  and (node.module or '').split('.')[0] == 'piano']

    assert piano_imports == ['import piano']
    assert from_piano == []


def test_script_reaches_only_public_piano_names():
    # Every chain from the name piano starts with a name of piano.__all__, after piano.model with one of
    # piano.model.__all__, and no name starts with '_'; piano is used only as the start of such chains
    tree = script_tree()
    chains = [attribute_chain(node) for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
    attribute_bases = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    bare_uses = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Name) and node.id == 'piano' and id(node) not in attribute_bases]

    chains = [chain for chain in chains if chain]
    assert chains, 'the script uses no piano names'
    for chain in chains:
        assert chain[0] in piano.__all__, chain
        if chain[0] == 'model' and len(chain) > 1:
            assert chain[1] in piano.model.__all__, chain
        assert not any(name.startswith('_') for name in chain), chain
    assert bare_uses == []


def binds_piano(node):
    """Return True if node binds the name piano: an assignment, argument, definition or import as piano."""
    if isinstance(node, ast.Name):
        return node.id == 'piano' and not isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.arg):
        return node.arg == 'piano'
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name == 'piano'
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any(alias.asname == 'piano' for alias in node.names)
    return False


def imported_modules(tree):
    """Return the top-level names of the modules tree imports."""
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split('.')[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or '').split('.')[0])
    return modules


def test_script_has_no_dynamic_lookups_and_keeps_the_name_piano():
    # getattr, vars, importlib, exec and the like could reach private names that the chains above do not show; the
    # name piano is never bound to anything but the package (`import piano` itself binds it without an alias)
    tree = script_tree()
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

    assert not names & FORBIDDEN_NAMES
    assert not imported_modules(tree) & FORBIDDEN_NAMES
    assert 'sys.modules' not in ast.unparse(tree)
    assert [ast.unparse(node) for node in ast.walk(tree) if binds_piano(node)] == []


# ---------------------------------------------------------------------------
# Importing the script runs nothing
# ---------------------------------------------------------------------------
def test_importing_the_script_changes_no_state_and_trains_nothing():
    # A fresh interpreter takes the process-wide state after piano's own import, then runs the script under another
    # name than '__main__'; any model created would be recorded
    code = f'''
        import json, runpy
        import numpy as np
        import scanpy as sc
        import torch
        import piano, piano.model

        created = []
        for model_class in (piano.model.PIANO, piano.model.SCVI):
            model_class.__init__ = lambda self, *args, **kwargs: created.append(type(self).__name__)

        def state():
            # numpy's and torch's print options as they print, scanpy's functions and jobs, torch's matmul precision
            numbers = [1.23456789, 1e-8]
            return [str(np.array(numbers)), str(torch.tensor(numbers)), repr(sc.pp.neighbors), repr(sc.tl.umap),
                    sc.settings.n_jobs, torch.get_float32_matmul_precision(), piano.settings.seed]

        before = state()
        namespace = runpy.run_path({SCRIPT!r}, run_name='not_main')
        has_main = callable(namespace.get('main'))
        print(json.dumps({{'same': state() == before, 'created': created, 'has_main': has_main}}))
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True,
                            text=True, timeout=600, env=CPU_ENV)

    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '{"same": true, "created": [], "has_main": true}'


# ---------------------------------------------------------------------------
# Usage errors, before any training
# ---------------------------------------------------------------------------
def test_without_covariates_or_umap_labels_is_a_usage_error(tmp_path):
    # Nothing to color the UMAPs by: argparse's usage error naming --umap_labels, before the (missing) file is read
    args = ['--adata_train_list', str(tmp_path / 'missing.h5ad'), '--outdir', str(tmp_path / 'out')]
    result = run_script(SCRIPT, args, timeout=600)

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert '--umap_labels' in result.stderr
    assert '--batch_key in scVI mode' in result.stderr
    assert not (tmp_path / 'out').exists()


def test_batch_key_in_piano_mode_is_a_usage_error(tmp_path):
    # PIANO treats every categorical covariate alike, so it has no batch of its own: --batch_key is scVI's batch only,
    # and the error names --categorical_covariate_keys, before the (missing) file is read
    args = ['--adata_train_list', str(tmp_path / 'missing.h5ad'), '--outdir', str(tmp_path / 'out'), '--batch_key',
            'batch']
    result = run_script(SCRIPT, args, timeout=600)

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert '--batch_key' in result.stderr
    assert '--categorical_covariate_keys' in result.stderr
    assert not (tmp_path / 'out').exists()


def test_batch_key_also_a_covariate_in_scvi_mode_is_a_usage_error(tmp_path):
    # scVI takes its batch apart from the covariates: listing it in both is a usage error, before the file is read
    args = ['--adata_train_list', str(tmp_path / 'missing.h5ad'), '--outdir', str(tmp_path / 'out'), '--mode', 'scvi',
            '--batch_key', 'batch', '--categorical_covariate_keys', 'batch', 'donor']
    result = run_script(SCRIPT, args, timeout=600)

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert '--batch_key batch' in result.stderr
    assert '--categorical_covariate_keys' in result.stderr
    assert not (tmp_path / 'out').exists()


def test_counterfactual_in_scvi_mode_is_a_usage_error(tmp_path):
    # The counterfactual counts are PIANO's: the error comes before the (missing) file is read
    args = ['--adata_train_list', str(tmp_path / 'missing.h5ad'), '--outdir', str(tmp_path / 'out'), '--mode', 'scvi',
            '--batch_key', 'batch', '--counterfactual']
    result = run_script(SCRIPT, args, timeout=600)

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'usage:' in result.stderr
    assert '--counterfactual needs --mode piano' in result.stderr
    assert not (tmp_path / 'out').exists()


def test_a_flag_the_script_does_not_take_is_a_usage_error(tmp_path):
    # Settings beyond the nine flags are keywords to edit in the script; python -m piano takes them as flags
    args = ['--adata_train_list', str(tmp_path / 'missing.h5ad'), '--outdir', str(tmp_path / 'out'),
            '--categorical_covariate_keys', 'batch', '--adata_valid', str(tmp_path / 'valid.h5ad')]
    result = run_script(SCRIPT, args, timeout=600)

    assert result.returncode == 2, result.stderr[-2000:]
    assert 'unrecognized arguments: --adata_valid' in result.stderr
    assert not (tmp_path / 'out').exists()


def test_help_offers_gene_selection_batches_apart_from_the_covariates():
    # The script, not the model, selects the genes, within the batches of their own flag: no covariate is singled out
    # for it. argparse wraps the help text
    result = run_script(SCRIPT, ['--help'], timeout=600)
    help_text = ' '.join(result.stdout.split())

    assert result.returncode == 0, result.stderr[-2000:]
    assert '--hvg_batch_key' in help_text
    assert 'list the batch first' not in help_text


def test_label_column_missing_from_a_file_stops_before_training(tmp_path, data_paths):
    # The error names the file and the column, once although it is in two flags, and nothing is trained or written,
    # not even the output folder
    result = run_script(SCRIPT, ['--adata_train_list', *data_paths, '--outdir', str(tmp_path / 'out'),
                                 '--categorical_covariate_keys', 'batch', 'donor', '--umap_labels', 'donor'],
                        timeout=600)

    assert result.returncode == 1
    assert 'ValueError' in result.stderr
    assert f'{data_paths[0]} lacks obs columns donor:' in result.stderr, result.stderr[-2000:]
    assert 'Epoch' not in result.stdout
    assert not (tmp_path / 'out').exists()


def test_hvg_batch_column_missing_from_a_file_stops_before_training(tmp_path, data_paths):
    # Checked with the other obs columns: the error names the file and the column, and nothing is trained or written
    result = run_script(SCRIPT, ['--adata_train_list', *data_paths, '--outdir', str(tmp_path / 'out'),
                                 '--categorical_covariate_keys', 'batch', '--hvg_batch_key', 'donor'], timeout=600)

    assert result.returncode == 1, result.stderr[-2000:]
    assert f'{data_paths[0]} lacks obs columns donor:' in result.stderr, result.stderr[-2000:]
    assert 'Epoch' not in result.stdout
    assert not (tmp_path / 'out').exists()


# ---------------------------------------------------------------------------
# The default UMAP labels and the gene selection's batches, without training
# ---------------------------------------------------------------------------
def default_umap_labels(arg_lists):
    """Return the script's default UMAP labels for each argument list."""
    # One fresh interpreter loads the script under another name than '__main__' (so main() does not run) and parses
    # each argument list; the files are never read
    code = f'''
        import json, runpy, sys
        namespace = runpy.run_path({SCRIPT!r}, run_name='not_main')
        labels = []
        for args in {arg_lists!r}:
            sys.argv = ['run_piano_integration.py', '--adata_train_list', 'missing.h5ad', '--outdir', 'out', *args]
            labels.append(namespace['parse_args']().umap_labels)
        print(json.dumps(labels))
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True,
                            text=True, timeout=600, env=CPU_ENV)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def gene_selection_batch_keys(data_paths, arg_lists):
    """Return the batch_key the script passes to piano.highly_variable_genes for each argument list."""
    # One fresh interpreter runs the script's main() on the tiny files with piano.highly_variable_genes replaced by a
    # stand-in that records its batch_key and stops the run, so nothing is selected, trained or written
    code = f'''
        import json, runpy, sys
        import piano

        class Stop(Exception):
            pass

        def record(adatas, **kwargs):
            batch_keys.append(kwargs.get('batch_key'))
            raise Stop

        batch_keys = []
        piano.highly_variable_genes = record
        namespace = runpy.run_path({SCRIPT!r}, run_name='not_main')
        for args in {arg_lists!r}:
            sys.argv = ['run_piano_integration.py', '--adata_train_list', *{data_paths!r}, '--outdir', 'out', *args]
            try:
                namespace['main']()
            except Stop:
                pass
        print(json.dumps(batch_keys))
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True,
                            text=True, timeout=600, env=CPU_ENV)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_umap_labels_default_to_the_batch_then_the_covariates():
    # PIANO mode has no batch of its own, so its labels are the covariates
    labels = default_umap_labels([
        ['--categorical_covariate_keys', 'batch', 'donor'],
        ['--mode', 'scvi', '--batch_key', 'batch', '--categorical_covariate_keys', 'donor'],
        ['--mode', 'scvi', '--categorical_covariate_keys', 'donor'],
    ])

    assert labels == [['batch', 'donor'], ['batch', 'donor'], ['donor']]


def test_hvg_batch_key_reaches_gene_selection_in_both_modes(data_paths):
    # Its own column, whatever the covariates and scVI's batch are
    batch_keys = gene_selection_batch_keys(data_paths, [
        ['--categorical_covariate_keys', 'batch', 'cell_type', '--hvg_batch_key', 'cell_type'],
        ['--mode', 'scvi', '--batch_key', 'batch', '--categorical_covariate_keys', 'cell_type', '--hvg_batch_key',
         'cell_type'],
    ])

    assert batch_keys == ['cell_type', 'cell_type']


def test_genes_rank_across_all_cells_by_default(data_paths):
    # Without --hvg_batch_key, neither the first covariate nor scVI's batch groups the gene selection
    batch_keys = gene_selection_batch_keys(data_paths, [
        ['--categorical_covariate_keys', 'batch', 'cell_type'],
        ['--mode', 'scvi', '--batch_key', 'batch', '--categorical_covariate_keys', 'cell_type'],
    ])

    assert batch_keys == [None, None]


# ---------------------------------------------------------------------------
# End to end, in both modes
# ---------------------------------------------------------------------------
def test_script_saves_a_model_that_loads_with_the_modes_class(script_run):
    mode = script_run[0]
    model = MODEL_CLASSES[mode].load(str(finished_outdir(script_run) / 'model'), accelerator='cpu')

    assert type(model) is MODEL_CLASSES[mode]
    assert model.is_trained
    assert len(model.var_names) == TINY_SETTINGS['n_top_genes']
    assert {key: model.settings[key] for key in EXPECTED_SETTINGS[mode]} == EXPECTED_SETTINGS[mode]


def test_script_writes_the_checkpoints(script_run):
    assert (finished_outdir(script_run) / 'checkpoints' / 'model_last.pt').is_file()


def test_latents_hold_every_cell_with_its_labels(script_run):
    # All cells of both files, in order, with unique names (the files share barcodes), their obs columns, the latents
    # and the UMAP; no counts
    mode = script_run[0]
    latents = ad.read_h5ad(finished_outdir(script_run) / 'latents.h5ad')

    assert latents.n_obs == N_FILES * N_CELLS
    assert latents.obs_names.is_unique
    assert {'batch', 'cell_type'} <= set(latents.obs)
    assert latents.obsm[OBSM_KEYS[mode]].shape == (N_FILES * N_CELLS, LATENT_SIZE)
    assert latents.obsm['X_umap'].shape == (N_FILES * N_CELLS, 2)
    assert latents.n_vars == 0


def test_script_plots_each_label(script_run):
    # Without --umap_labels (PIANO mode's run), the plots are colored by the categorical covariates
    mode = script_run[0]
    figures = finished_outdir(script_run) / 'figures'

    assert sorted(path.name for path in figures.iterdir()) == EXPECTED_FIGURES[mode]


def test_counterfactual_writes_every_cells_marginal_counts(script_run):
    # PIANO mode with --counterfactual: every training cell, in the order and with the names of latents.h5ad, by the
    # model's genes, with the batch-corrected counts (covariates='marginal') in one layer; no file in scVI mode
    mode = script_run[0]
    outdir = finished_outdir(script_run)
    path = outdir / 'counterfactuals.h5ad'

    assert path.is_file() == (mode == 'piano')
    if mode == 'piano':
        counterfactuals = ad.read_h5ad(path)
        latents = ad.read_h5ad(outdir / 'latents.h5ad')
        model = piano.model.PIANO.load(str(outdir / 'model'), accelerator='cpu')
        assert counterfactuals.shape == (N_FILES * N_CELLS, TINY_SETTINGS['n_top_genes'])
        assert list(counterfactuals.obs_names) == list(latents.obs_names)
        assert {'batch', 'cell_type'} <= set(counterfactuals.obs)
        assert list(counterfactuals.var_names) == list(model.var_names)
        assert set(counterfactuals.layers) == {'marginal'}
        assert np.all(counterfactuals.layers['marginal'] >= 0)


def test_without_counterfactual_piano_mode_computes_no_counterfactuals(tmp_path, data_paths):
    # The default: a fresh interpreter runs the shrunk script in PIANO mode with get_counterfactuals replaced by a
    # stand-in that stops the run, so the script finishes only if it never asks for counterfactual counts
    outdir = tmp_path / 'outdir'
    args = ['run_piano_integration.py', '--adata_train_list', *data_paths, '--outdir', str(outdir), '--max_epochs', '1',
            *PIANO_ARGS]
    code = f'''
        import runpy, sys
        import piano.model

        def stop(*args, **kwargs):
            raise RuntimeError('get_counterfactuals was called')

        piano.model.PIANO.get_counterfactuals = stop
        sys.argv = {args!r}
        runpy.run_path({write_tiny_script(tmp_path)!r}, run_name='__main__')
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True,
                            text=True, timeout=900, env=CPU_ENV)

    assert result.returncode == 0, result.stderr[-3000:]
    assert (outdir / 'latents.h5ad').is_file()
    assert not (outdir / 'counterfactuals.h5ad').exists()
