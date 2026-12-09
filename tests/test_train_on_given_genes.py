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
import subprocess
import sys
import textwrap
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from piano import Composer
from test_cli_scvi_mode import CLI_ENTRY_POINTS, CPU_ENV, REPO_ROOT, RUN_ENTRY_POINTS, cli_args, run_cli, without_rapids_env, write_adata

N_CELLS = 200
N_GENES = 60
SMALL_MODEL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 8}  # Fast to train; the genes are what is tested
REMOVED_ERROR = 'removed from the Composer in piano 0.3.0'
SAME_GENES_ERROR = 'subset every AnnData to the same genes in the same order'
MASK_WARNING = "var['highly_variable'] column with False values"


# ---------------------------------------------------------------------------
# Helpers: counts with a batch column, a small Composer in either mode, and the warnings raised at the Composer call
# ---------------------------------------------------------------------------
def make_adata(seed=0, n_genes=N_GENES, n_cells=N_CELLS):
    rng = np.random.default_rng(seed)
    mu = 10 ** rng.uniform(-1.5, 1, n_genes) * rng.uniform(0.5, 2.0, (n_cells, n_genes))
    counts = rng.negative_binomial(2, 2 / (2 + mu)).astype(np.float32)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))}, index=[f'cell_{seed}_{i}' for i in range(n_cells)])
    return ad.AnnData(X=csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f'gene_{i}' for i in range(n_genes)]))


# The mode arguments of each mode tested: in scVI mode the batch column is batch_key, in PIANO mode a categorical covariate
MODE_ARGUMENTS = {
    'piano': {'categorical_covariate_keys': ['batch']},
    'scvi': {'mode': 'scvi', 'batch_key': 'batch'},
    'exact_scvi': {'mode': 'scvi', 'batch_key': 'batch', 'exact': True},
}


def make_composer(adata, outdir, mode='piano', memory_mode='CPU', **kwargs):
    # outdir=tmp_path keeps the checkpoints out of the repo
    return Composer(adata, memory_mode=memory_mode, compile_model=False, max_epochs=1, batch_size=64, deterministic=False,
                    outdir=str(outdir), **MODE_ARGUMENTS[mode], **SMALL_MODEL, **kwargs)


def warnings_at_call(record):
    # The warnings that point at this file's Composer(...) call (stacklevel), leaving out those of other libraries
    return [warning for warning in record if warning.filename == __file__]


def create_recording_warnings(*args, **kwargs):
    # The Composer and the warnings its creation pointed at this file
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        pianist = make_composer(*args, **kwargs)
    return pianist, warnings_at_call(record)


def write_backed(adata, tmp_path, name='adata.h5ad'):
    # Backed mode reads from disk; the .h5ad goes to tmp_path
    adata.write_h5ad(tmp_path / name)
    return ad.read_h5ad(tmp_path / name, backed='r')


# ---------------------------------------------------------------------------
# Every mode trains on every gene given
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('memory_mode', ['CPU', 'backed'])
@pytest.mark.parametrize('mode', ['piano', 'scvi', 'exact_scvi'])
def test_default_uses_all_genes(mode, memory_mode, tmp_path):
    # More genes than piano 0.2's default 4096 HVGs in PIANO mode, which it used to select (scVI mode, also exact,
    # already kept all genes: coverage there); few cells keep it fast
    adata = make_adata(n_genes=4200, n_cells=100)
    if memory_mode == 'backed':
        adata = write_backed(adata, tmp_path)
    pianist = make_composer(adata, tmp_path, mode, memory_mode)
    pianist.initialize_features()
    assert list(pianist.var_names) == list(adata.var_names)
    assert pianist.input_size == 4200


@pytest.mark.parametrize('mode', ['piano', 'scvi', 'exact_scvi'])
def test_default_trains_end_to_end_on_all_genes(mode, tmp_path):
    # One CPU epoch; the in-memory AnnData has exactly the training genes, so its counts are shared, without a warning
    # (piano 0.2 warned in scVI mode, and copied the 4096-HVG selection in PIANO mode)
    adata = make_adata()
    pianist, at_call = create_recording_warnings(adata, tmp_path, mode)
    assert at_call == []
    pianist.run_pipeline()
    assert list(pianist.var_names) == list(adata.var_names)
    assert np.shares_memory(pianist.adata[0].X.data, adata.X.data)
    assert pianist.get_latent_representation().shape == (N_CELLS, SMALL_MODEL['latent_size'])


@pytest.mark.parametrize('memory_mode', ['CPU', 'backed'])
@pytest.mark.parametrize('mode', ['piano', 'scvi'])
@pytest.mark.parametrize('second_genes', ['reordered', 'extra_gene', 'missing_gene'])
def test_training_adatas_with_different_genes_raise_at_creation(second_genes, mode, memory_mode, tmp_path):
    # Previously the first AnnData's genes were used: other orders were read in that order, extra genes were left out
    # silently, and a missing gene raised only when the genes were selected
    first, second = make_adata(0), make_adata(1, n_genes=N_GENES + 1)
    genes = {
        'reordered': first.var_names[::-1],
        'extra_gene': second.var_names,
        'missing_gene': first.var_names[1:],
    }[second_genes]
    second = second[:, genes].copy()
    if memory_mode == 'backed':
        first, second = write_backed(first, tmp_path, 'first.h5ad'), write_backed(second, tmp_path, 'second.h5ad')
    with pytest.raises(ValueError, match=f'adata 1 .*{SAME_GENES_ERROR}'):
        make_composer([first, second], tmp_path, mode, memory_mode)


def test_query_with_extra_genes_still_accepted(tmp_path):
    # Coverage (unchanged): a query needs only contain the model's genes, in any order; extra genes are left out
    query = make_adata(n_genes=N_GENES + 5)
    pianist = make_composer(query[:, :N_GENES].copy(), tmp_path)
    pianist.run_pipeline()
    query = query[:, query.var_names[::-1]].copy()
    np.testing.assert_allclose(pianist.get_latent_representation(query), pianist.get_latent_representation(), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# A highly_variable mask the Composer does not apply
# ---------------------------------------------------------------------------
def with_mask(adata, mask):
    adata.var['highly_variable'] = mask
    return adata


def mask_warnings(at_call):
    return [str(warning.message) for warning in at_call if MASK_WARNING in str(warning.message)]


@pytest.mark.parametrize('memory_mode', ['CPU', 'backed'])
@pytest.mark.parametrize('masked', [[0, 1], [1]], ids=['both', 'second'])
def test_unapplied_hvg_mask_warns_once(masked, memory_mode, tmp_path):
    # A boolean var['highly_variable'] with at least one False warns, naming the AnnDatas that have one (the first has an
    # all-True mask when not masked); previously the default selected genes itself, so no mask was left unapplied
    adatas = [with_mask(make_adata(seed), np.arange(N_GENES) < 20 if seed in masked else np.ones(N_GENES, dtype=bool))
              for seed in (0, 1)]
    if memory_mode == 'backed':
        adatas = [write_backed(adata, tmp_path, f'{index}.h5ad') for index, adata in enumerate(adatas)]
    pianist, at_call = create_recording_warnings(adatas, tmp_path, memory_mode=memory_mode)
    masks = mask_warnings(at_call)
    assert len(masks) == 1, [str(warning.message) for warning in at_call]
    which = 'Training AnnDatas [0, 1] have' if masked == [0, 1] else 'Training AnnData 1 has'
    assert masks[0].startswith(f"{which} a boolean var['highly_variable'] column with False values")
    assert f'all {N_GENES} genes' in masks[0] and "adata[:, adata.var['highly_variable']]" in masks[0]
    pianist.initialize_features()
    assert len(pianist.var_names) == N_GENES


@pytest.mark.parametrize('mask', [
    np.ones(N_GENES, dtype=bool),
    pd.array(np.ones(N_GENES, dtype=bool), dtype='boolean'),
    np.where(np.arange(N_GENES) < 20, 'yes', 'no'),
    np.where(np.arange(N_GENES) < 20, 1, 0),
    None,
], ids=['all_true', 'all_true_nullable', 'strings', 'integers', 'no_column'])
def test_no_mask_warning_without_a_boolean_column_with_false(mask, tmp_path):
    # Coverage: an all-True mask is already applied, and a column of another dtype is not read as a mask
    adata = make_adata() if mask is None else with_mask(make_adata(), mask)
    _, at_call = create_recording_warnings(adata, tmp_path)
    assert mask_warnings(at_call) == []


# ---------------------------------------------------------------------------
# The command-line scripts select genes themselves and pass none of the gene arguments
# ---------------------------------------------------------------------------
def model_class_arguments(entry_point, args):
    """
    Return the names of the keyword arguments the script passes to the model class it builds.

    A fresh interpreter replaces the constructors of piano.model.SCVI and PIANO with a function that prints the names as
    JSON to the real stdout and stops the script.
    """
    code = f'''
        import json, runpy, sys
        import piano.model

        class ModelCreated(Exception):
            pass

        def record_arguments(self, *args, **kwargs):
            print(json.dumps(sorted(kwargs)), file=sys.__stdout__, flush=True)
            raise ModelCreated

        piano.model.SCVI.__init__ = record_arguments
        piano.model.PIANO.__init__ = record_arguments
        sys.argv = {['entry_point', *args]!r}
        try:
            {RUN_ENTRY_POINTS[entry_point]}
        except ModelCreated:
            pass
    '''
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True, text=True,
                            timeout=600, env=CPU_ENV)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_cli_passes_no_gene_arguments(tmp_path, entry_point):
    # Previously the scripts passed n_top_genes=-1 and hvg_batch_key
    arguments = model_class_arguments(entry_point, cli_args(tmp_path, write_adata(tmp_path), '--memory_mode', 'CPU'))
    assert not {'n_top_genes', 'geneset_path', 'hvg_batch_key', 'flavor'} & set(arguments)


def test_cli_end_to_end_selects_genes_before_the_composer(tmp_path):
    # Coverage: one PIANO-mode run with HVGs selected by the script, which gives the Composer no removed argument
    args = cli_args(tmp_path, write_adata(tmp_path), '--memory_mode', 'CPU', '--n_top_genes', '20',
                    '--categorical_covariate_keys', 'batch', '--compile_model', 'False', '--n_hidden', '16',
                    '--n_layers', '1', '--latent_size', '4', '--batch_size', '64', '--max_epochs', '1')
    result = run_cli('piano', args, env=without_rapids_env(tmp_path))
    assert result.returncode == 0, result.stderr[-3000:]
    assert REMOVED_ERROR not in result.stderr
    pianist = Composer.load(str(tmp_path / 'outdir/piano/piano_v0.0/pianist.pkl'))
    assert len(pianist.var_names) == 20
