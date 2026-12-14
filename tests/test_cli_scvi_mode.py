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

import json
import os
import re
import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from piano.core.config import PIANO_DEFAULTS, SCVI_DEFAULTS, scvi_max_epochs
from piano.model import SCVI
from piano.utils.preprocessing import DEFAULT_N_TOP_GENES
# scVI mode's defaults and epoch rule as piano.core.config holds them (it does before and after scvi_mode moved)

N_CELLS = 200
N_GENES = 30
# Repository root, so the subprocesses import this checkout of piano and find run_piano_integration.py
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Both command-line scripts, as commands and as code that runs them in an interpreter where piano is patched
CLI_ENTRY_POINTS = {
    'piano': [sys.executable, '-m', 'piano'],
    'run_piano_integration': [sys.executable, os.path.join(REPO_ROOT, 'run_piano_integration.py')],
}
RUN_ENTRY_POINTS = {
    'piano': "runpy.run_module('piano.__main__', run_name='__main__')",
    'run_piano_integration': f"runpy.run_path({os.path.join(REPO_ROOT, 'run_piano_integration.py')!r}, run_name='__main__')",
}
# CUDA hidden, so every run uses the CPU
CPU_ENV = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
# Settings that take their mode's default when not given on the command line
MODE_DEFAULT_SETTINGS = ['n_hidden', 'n_layers', 'latent_size', 'adversarial', 'batch_size', 'lr', 'weight_decay',
                         'max_kld_weight', 'n_annealing_epochs', 'early_stopping', 'min_delta', 'patience',
                         'matmul_precision']


# ---------------------------------------------------------------------------
# Helpers: small counts with a batch column, the scripts' arguments, and runs of the scripts
# ---------------------------------------------------------------------------
def write_adata(tmp_path, n_genes=N_GENES, seed=0):
    """Poisson counts with gene-specific means (so genes differ in variability) and a batch column, written to tmp_path."""
    rng = np.random.default_rng(seed)
    gene_means = rng.gamma(shape=1.0, scale=1.0, size=n_genes)
    counts = rng.poisson(gene_means, size=(N_CELLS, n_genes)).astype(np.float32)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(counts), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(n_genes)]
    path = str(tmp_path / 'adata.h5ad')
    adata.write_h5ad(path)
    return path


def cli_args(tmp_path, adata_path, *extra, batch_key='batch'):
    """
    Data, output and batch arguments (no --batch_key for batch_key=None); in scVI mode the batch column is the scVI batch,
    so it is not a categorical covariate.
    """
    batch_args = [] if batch_key is None else ['--batch_key', batch_key]
    return ['--adata_train_list', adata_path, '--adata_valid', adata_path, '--outdir', str(tmp_path / 'outdir'),
            *batch_args, '--umap_labels', 'batch', *extra]


def run_cli(entry_point, args, env=CPU_ENV):
    """Run a script with these arguments (on the CPU by default); return the finished process (exit code, output)."""
    return subprocess.run(CLI_ENTRY_POINTS[entry_point] + args, cwd=REPO_ROOT, capture_output=True, text=True,
                          timeout=600, env=env)


def without_rapids_env(tmp_path):
    """
    CPU_ENV in which rapids_singlecell cannot be imported, as in an installation without it: the scripts then use
    scanpy's neighbors and UMAP. (With rapids_singlecell installed, they use its GPU neighbors even without a GPU.)
    """
    stub_dir = tmp_path / 'no_rapids'
    stub_dir.mkdir()
    (stub_dir / 'rapids_singlecell.py').write_text("raise ImportError('rapids_singlecell is hidden by the test')\n")
    return {**CPU_ENV, 'PYTHONPATH': os.pathsep.join(filter(None, [str(stub_dir), CPU_ENV.get('PYTHONPATH')]))}


def training_settings(entry_point, args):
    """
    Return every setting the script trains with, and its number of genes.

    The settings come as {name: value} under the settings' names, after the script filled in its mode's defaults. A
    fresh interpreter records the genes of the AnnDatas the script builds its model class on. It also wraps the training
    loop, which reads the call's settings, prints them as JSON to the real stdout and stops the script, so nothing is
    trained.
    """
    code = f'''
        import json, runpy, sys
        import piano.model
        from piano.core.trainer import Trainer

        class TrainingStarted(Exception):
            pass

        n_genes = []

        def record_genes(init):
            def init_recording_genes(self, adata, *args, **kwargs):
                n_genes.append((adata[0] if isinstance(adata, (list, tuple)) else adata).n_vars)
                init(self, adata, *args, **kwargs)
            return init_recording_genes

        def record_settings(self, *args, **kwargs):
            groups = self.run.config.as_dict().values()
            settings = {{name: value for group in groups for name, value in group.items()}}
            settings['n_genes'] = n_genes[-1]
            print(json.dumps(settings), file=sys.__stdout__, flush=True)
            raise TrainingStarted

        for model_class in (piano.model.SCVI, piano.model.PIANO):
            model_class.__init__ = record_genes(model_class.__init__)
        Trainer.fit = record_settings
        sys.argv = {['entry_point', *args]!r}
        try:
            {RUN_ENTRY_POINTS[entry_point]}
        except TrainingStarted:
            pass
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=CPU_ENV)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Defaults: settings not given on the command line take the mode's defaults. Where compiling is left at its default
# (on), the model checks for a C++ compiler before training, as on any CPU run that compiles
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_scvi_mode_takes_scvi_defaults(tmp_path, entry_point):
    # No training flags: the CLI's PIANO-mode values must not replace scVI mode's defaults
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scvi', '--memory_mode', 'CPU', '--n_top_genes', '-1')
    settings = training_settings(entry_point, args)
    assert (settings['mode'], settings['exact'], settings['batch_key']) == ('scvi', False, 'batch')
    assert {key: settings[key] for key in MODE_DEFAULT_SETTINGS} == {key: SCVI_DEFAULTS[key] for key in MODE_DEFAULT_SETTINGS}
    # The network in numbers: 3 hidden layers of 256 units and 32 latent dimensions (previously 4 x 512 and 10)
    assert (settings['n_hidden'], settings['n_layers'], settings['latent_size']) == (256, 3, 32)
    assert settings['max_epochs'] == scvi_max_epochs(N_CELLS)
    assert settings['compile_model'] is True


def test_exact_scvi_mode_takes_exact_defaults(tmp_path):
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scvi', '--exact', 'True', '--memory_mode', 'CPU',
                    '--n_top_genes', '-1')
    settings = training_settings('piano', args)
    assert (settings['mode'], settings['exact']) == ('scvi', True)
    assert (settings['compile_model'], settings['matmul_precision']) == (False, 'highest')
    # scVI mode's network (previously 4 x 512 and 10 latent dimensions)
    assert (settings['n_hidden'], settings['n_layers'], settings['latent_size']) == (256, 3, 32)


def test_given_settings_override_scvi_defaults(tmp_path):
    # --mode in another case, which the CLI accepts
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scVI', '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--lr', '0.01', '--max_epochs', '7', '--latent_size', '6', '--early_stopping', 'True')
    settings = training_settings('piano', args)
    assert settings['mode'] == 'scvi'
    assert (settings['lr'], settings['max_epochs'], settings['latent_size'], settings['early_stopping']) == (0.01, 7, 6, True)


# Coverage only (passes before scVI mode existed in the CLI): PIANO mode keeps PIANO's defaults now that the CLI leaves
# them to the model class
@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_piano_mode_keeps_piano_defaults(tmp_path, entry_point):
    # batch_size is set, since PIANO's default (512, with drop_last) is larger than these 200 cells
    args = cli_args(tmp_path, write_adata(tmp_path), '--memory_mode', 'CPU', '--n_top_genes', '-1',
                    '--categorical_covariate_keys', 'batch', '--batch_size', '64')
    settings = training_settings(entry_point, args)
    expected = {key: PIANO_DEFAULTS[key] for key in MODE_DEFAULT_SETTINGS if key != 'batch_size'}
    assert {key: settings[key] for key in expected} == expected
    assert settings['max_epochs'] == PIANO_DEFAULTS['max_epochs']
    assert (settings['mode'], settings['compile_model'], settings['batch_key']) == ('piano', True, None)


def test_scvi_mode_selects_the_clis_default_number_of_hvgs(tmp_path):
    # Without --n_top_genes the CLI selects its default number of HVGs in scVI mode too, as in PIANO mode (unlike
    # piano.model.SCVI, which keeps all genes): more genes than that number, so all genes would be more
    adata_path = write_adata(tmp_path, n_genes=DEFAULT_N_TOP_GENES + 100)
    settings = training_settings('piano', cli_args(tmp_path, adata_path, '--mode', 'scvi', '--memory_mode', 'CPU'))
    assert settings['n_genes'] == DEFAULT_N_TOP_GENES


# ---------------------------------------------------------------------------
# Errors when the arguments are parsed, before any data is read (the data path does not exist)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
@pytest.mark.parametrize('extra, batch_key, expected_error', [
    (['--exact', 'True'], 'batch', r"needs mode='scvi'"),
    (['--mode', 'scvi', '--plot_counterfactual'], 'batch', r'--plot_counterfactual is not available in scVI mode'),
    # Benchmarking scores batch correction, in either mode
    (['--scib_benchmarking'], None, r'--scib_benchmarking needs --batch_key'),
    (['--mode', 'scvi', '--scib_benchmarking'], None, r'--scib_benchmarking needs --batch_key'),
], ids=['exact_without_scvi_mode', 'scvi_mode_with_plot_counterfactual', 'benchmarking_without_batch_key',
        'scvi_mode_benchmarking_without_batch_key'])
def test_incompatible_mode_arguments_fail_before_loading(tmp_path, entry_point, extra, batch_key, expected_error):
    missing = str(tmp_path / 'missing.h5ad')
    result = run_cli(entry_point, cli_args(tmp_path, missing, *extra, batch_key=batch_key))
    assert result.returncode == 2, result.stderr[-2000:]
    assert re.search(expected_error, result.stderr), result.stderr[-2000:]


@pytest.mark.parametrize('extra, expected_error', [
    (['--mode', 'foo'], r"argument --mode: invalid choice: 'foo'"),
    (['--exact', 'yes'], r"argument --exact: invalid choice: 'yes'"),
], ids=['unknown_mode', 'exact_not_true_or_false'])
def test_invalid_mode_and_exact_values_fail_when_parsed(tmp_path, extra, expected_error):
    result = run_cli('piano', cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), *extra))
    assert result.returncode == 2, result.stderr[-2000:]
    assert re.search(expected_error, result.stderr), result.stderr[-2000:]


def test_exact_mode_refuses_compiling_from_the_command_line(tmp_path):
    # Checks the model makes at creation reach the command line, here exact mode's refusal to compile
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scvi', '--exact', 'True', '--compile_model', 'True',
                    '--memory_mode', 'CPU', '--n_top_genes', '-1')
    result = run_cli('piano', args)
    assert result.returncode != 0
    assert re.search(r'ValueError: exact=True trains uncompiled', result.stderr), result.stderr[-2000:]


# ---------------------------------------------------------------------------
# End to end: both scripts run in scVI mode and in exact scVI mode, with small settings
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('entry_point, exact',
                         [('piano', 'False'), ('piano', 'True'), ('run_piano_integration', 'True')],
                         ids=['piano-scvi_mode', 'piano-exact_scvi_mode', 'run_piano_integration-exact_scvi_mode'])
def test_scvi_mode_end_to_end(tmp_path, entry_point, exact):
    # The CPU memory mode, as the scripts use it (with data loading workers); compiling is left to the mode's default,
    # off in exact mode, and passed as False otherwise so no C++ compiler is needed
    compile_args = [] if exact == 'True' else ['--compile_model', 'False']
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scvi', '--exact', exact, '--memory_mode', 'CPU',
                    '--n_top_genes', '-1', '--n_hidden', '16', '--n_layers', '1', '--latent_size', '4',
                    '--batch_size', '64', '--max_epochs', '2', *compile_args)
    result = run_cli(entry_point, args, env=without_rapids_env(tmp_path))
    assert result.returncode == 0, result.stderr[-3000:]
    # The outputs of PIANO mode, at the same paths: the saved model and the UMAP of the latent representation
    run_dir = tmp_path / 'outdir/piano/piano_v0.0'
    model = SCVI.load(str(run_dir / 'model'), accelerator='cpu')
    assert model.settings['exact'] == (exact == 'True')
    assert len(model.history['train_loss']) == 2
    assert (run_dir / 'figures/X__Original__PIANO__UMAP__batch.png').exists()


@pytest.mark.parametrize('entry_point, exact',
                         [('piano', 'False'), ('piano', 'True'), ('run_piano_integration', 'True')],
                         ids=['piano-scvi_mode', 'piano-exact_scvi_mode', 'run_piano_integration-exact_scvi_mode'])
def test_scvi_mode_without_batch_key_end_to_end(tmp_path, entry_point, exact):
    # Without --batch_key all cells are one batch, in scVI and exact scVI mode; genes are selected across all cells
    compile_args = [] if exact == 'True' else ['--compile_model', 'False']
    args = cli_args(tmp_path, write_adata(tmp_path), '--mode', 'scvi', '--exact', exact, '--memory_mode', 'CPU',
                    '--n_hidden', '16', '--n_layers', '1', '--latent_size', '4', '--batch_size', '64',
                    '--max_epochs', '2', '--n_top_genes', '20', *compile_args, batch_key=None)
    result = run_cli(entry_point, args, env=without_rapids_env(tmp_path))
    assert result.returncode == 0, result.stderr[-3000:]
    run_dir = tmp_path / 'outdir/piano/piano_v0.0'
    model = SCVI.load(str(run_dir / 'model'), accelerator='cpu')
    assert (model.settings['exact'], model.settings['batch_key']) == (exact == 'True', None)
    assert model.module.n_batch == 1 and len(model.var_names) == 20
    assert len(model.history['train_loss']) == 2
    assert (run_dir / 'figures/X__Original__PIANO__UMAP__batch.png').exists()
