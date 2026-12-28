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
import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pytest

from piano.model import PIANO
from piano.pp import highly_variable_genes
from piano.utils.preprocessing import DEFAULT_N_TOP_GENES
from test_cli_scvi_mode import CLI_ENTRY_POINTS, CPU_ENV, REPO_ROOT, RUN_ENTRY_POINTS, cli_args, run_cli, write_adata

N_GENES = 60
# 40 of the 60 genes, scrambled (not in the AnnData's order): enough genes to fit the mean-variance trend within the set
GENE_SET = [f'gene_{i}' for i in np.random.default_rng(1).permutation(N_GENES)[:40]]


# ---------------------------------------------------------------------------
# Helpers: the genes of the AnnDatas a script passes to its model class, and the expected genes
# ---------------------------------------------------------------------------
def run_until_model(entry_point, args):
    """
    Run a script until it creates its model, in a fresh interpreter where piano.model.PIANO and piano.model.SCVI are
    replaced by a function that prints, as JSON, the var_names of each training AnnData passed to it and the
    gene names of the script's validation AnnData (adata_valid in the caller's frame), and stops the script,
    so no model is created or trained. Return the finished process.
    """
    code = f'''
        import json, runpy, sys
        import piano.model

        class ModelCalled(Exception):
            pass

        def record_genes(adata, *args, **kwargs):
            adatas = adata if isinstance(adata, list) else [adata]
            adata_valid = sys._getframe(1).f_locals['adata_valid']
            print(json.dumps({{
                'train': [list(map(str, adata.var_names)) for adata in adatas],
                'valid': list(map(str, adata_valid.var_names)),
            }}))
            raise ModelCalled

        piano.model.PIANO = piano.model.SCVI = record_genes
        sys.argv = {['entry_point', *args]!r}
        try:
            {RUN_ENTRY_POINTS[entry_point]}
        except ModelCalled:
            pass
    '''
    return subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=REPO_ROOT, capture_output=True, text=True,
                          timeout=600, env=CPU_ENV)


def genes_given_to_model(entry_point, args):
    """
    The var_names of each training AnnData the script passes to its model class, the gene names of its
    validation AnnData then, and what the script printed before (see run_until_model).
    """
    result = run_until_model(entry_point, args)
    assert result.returncode == 0, result.stderr[-3000:]
    lines = result.stdout.strip().splitlines()
    recorded = json.loads(lines[-1])
    return recorded['train'], recorded['valid'], '\n'.join(lines[:-1])


def write_gene_set(tmp_path, genes):
    # One gene per line with no header, as python -m piano reads it; written to tmp_path
    path = tmp_path / 'gene_set.csv'
    path.write_text(''.join(f'{gene}\n' for gene in genes))
    return str(path)


def hvgs(adata_path, n_top_genes, genes=None):
    # The highly variable genes of the file (batches from its 'batch' column), in its gene order
    hvg = highly_variable_genes(ad.read_h5ad(adata_path), n_top_genes=n_top_genes, batch_key='batch', inplace=False, genes=genes)
    return list(hvg.index[hvg['highly_variable'].to_numpy()])


def in_adata_order(var_names, genes):
    return [gene for gene in var_names if gene in set(genes)]


def several_files_args(tmp_path, train_paths, valid_path, *extra):
    """python -m piano's arguments for several training files and a separate validation file, on the CPU."""
    return ['--adata_train_list', *train_paths, '--adata_valid', valid_path, '--outdir', str(tmp_path / 'outdir'),
            '--batch_key', 'batch', '--umap_labels', 'batch', '--memory_mode', 'CPU', *extra]


def write_with_genes_shuffled(tmp_path, name, seed):
    """Counts as write_adata's (from seed), with the genes in a random order, written to tmp_path / name."""
    directory = tmp_path / name
    directory.mkdir()
    adata = ad.read_h5ad(write_adata(directory, n_genes=N_GENES, seed=seed))
    path = str(directory / 'shuffled.h5ad')
    adata[:, np.random.default_rng(seed).permutation(N_GENES)].copy().write_h5ad(path)
    return path


# ---------------------------------------------------------------------------
# Coverage (these pass before python -m piano selected genes through _get_cli_genes): each --n_top_genes /
# --geneset_path rule gives the model the same genes as before, with the same messages
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_default_selects_default_number_of_hvgs(tmp_path, entry_point):
    # More genes than the default number of HVGs, so the default selects some of them
    adata_path = write_adata(tmp_path, n_genes=DEFAULT_N_TOP_GENES + 100)
    genes, _, printed = genes_given_to_model(entry_point, cli_args(tmp_path, adata_path, '--memory_mode', 'CPU'))
    assert genes == [hvgs(adata_path, DEFAULT_N_TOP_GENES)]
    assert 'Finding highly variables genes across all training data!' in printed
    assert 'genes used (and set as highly_variable)' not in printed


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_minus_one_keeps_all_genes(tmp_path, entry_point):
    adata_path = write_adata(tmp_path, n_genes=N_GENES)
    genes, _, printed = genes_given_to_model(entry_point, cli_args(tmp_path, adata_path, '--memory_mode', 'CPU', '--n_top_genes', '-1'))
    assert genes == [[f'gene_{i}' for i in range(N_GENES)]]
    assert 'Using all genes!' in printed
    assert 'genes used (and set as highly_variable)' not in printed


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_gene_set_without_n_top_genes_keeps_whole_set(tmp_path, entry_point):
    adata_path = write_adata(tmp_path, n_genes=N_GENES)
    args = cli_args(tmp_path, adata_path, '--memory_mode', 'CPU', '--geneset_path', write_gene_set(tmp_path, GENE_SET))
    genes, _, printed = genes_given_to_model(entry_point, args)
    assert genes == [in_adata_order(ad.read_h5ad(adata_path).var_names, GENE_SET)]
    assert f'The {len(GENE_SET)} genes used (and set as highly_variable) are' in printed


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_gene_set_with_n_top_genes_selects_hvgs_within_set(tmp_path, entry_point):
    adata_path = write_adata(tmp_path, n_genes=N_GENES)
    args = cli_args(tmp_path, adata_path, '--memory_mode', 'CPU', '--geneset_path', write_gene_set(tmp_path, GENE_SET),
                    '--n_top_genes', '10')
    genes, _, printed = genes_given_to_model(entry_point, args)
    expected = hvgs(adata_path, 10, genes=GENE_SET)
    assert len(expected) == 10
    assert genes == [expected]
    assert 'Finding 10 highly variable genes within the gene set' in printed and 'The 10 genes used' in printed


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_gene_set_matched_by_name_in_files_with_other_gene_orders(tmp_path, entry_point):
    # A second training file and a separate validation file with their genes in other orders than the first file's:
    # training follows the first file, while PIANO aligns the separate query during inference.
    first_path = write_adata(tmp_path, n_genes=N_GENES)
    second_path = write_with_genes_shuffled(tmp_path, 'second', seed=1)
    valid_path = write_with_genes_shuffled(tmp_path, 'valid', seed=2)
    args = several_files_args(tmp_path, [first_path, second_path], valid_path, '--geneset_path',
                              write_gene_set(tmp_path, GENE_SET))
    genes, valid_genes, _ = genes_given_to_model(entry_point, args)
    assert genes == [in_adata_order(ad.read_h5ad(first_path).var_names, GENE_SET)] * 2
    assert valid_genes == list(ad.read_h5ad(valid_path).var_names)


def test_separate_query_keeps_extra_genes_until_inference(tmp_path):
    first = write_adata(tmp_path, n_genes=N_GENES - 1)
    valid = write_with_genes_shuffled(tmp_path, 'valid', seed=2)
    args = several_files_args(tmp_path, [first], valid, '--n_top_genes', '-1')
    _, valid_genes, _ = genes_given_to_model('piano', args)
    assert valid_genes == list(ad.read_h5ad(valid).var_names)


def test_partial_validation_matches_manual_alignment(tmp_path):
    train = write_with_genes_shuffled(tmp_path, 'train', seed=1)
    valid = write_adata(tmp_path, n_genes=N_GENES - 1)
    query = ad.read_h5ad(valid)
    query.var_names = ['extra', *query.var_names[1:]]
    query.obs['batch'] = 'unseen'
    query.write_h5ad(valid)
    args = several_files_args(tmp_path, [train], valid, '--n_top_genes', '-1', '--max_epochs', '1',
                              '--batch_size', '64', '--compile_model', 'False', '--save_adata', '--plot_unintegrated',
                              '--n_pcs_pca', '8')
    result = run_cli('piano', args)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count('Model gene coverage in the query is 58 of 60') == 1
    folder = tmp_path / 'outdir/piano/piano_v0.0'
    model = PIANO.load(str(folder / 'model'), accelerator='cpu')
    saved = ad.read_h5ad(folder / 'integration_results/adata_integrated.h5ad')
    shared = model.var_names.intersection(query.var_names, sort=False)
    assert saved.var_names.equals(shared)
    np.testing.assert_array_equal(saved.X.toarray(), query[:, shared].X.toarray())
    aligned = query.to_df().reindex(columns=model.var_names, fill_value=0)
    reference = model.get_latent_representation(ad.AnnData(aligned))
    np.testing.assert_allclose(saved.obsm['X__Original__PIANO'], reference, atol=1e-5, rtol=1e-5)


def test_disjoint_validation_fails_before_training(tmp_path):
    train = write_with_genes_shuffled(tmp_path, 'train', seed=1)
    valid = write_adata(tmp_path)
    query = ad.read_h5ad(valid)
    query.var_names = 'other_' + query.var_names
    query.write_h5ad(valid)
    result = run_until_model('piano', several_files_args(tmp_path, [train], valid, '--n_top_genes', '-1'))
    assert result.returncode != 0
    assert 'no genes in common' in result.stderr
    assert 'Training PIANO model' not in result.stdout


@pytest.mark.parametrize('options', [('--mode', 'scvi'), ('--plot_counterfactual',)])
def test_missing_validation_gene_fails_before_training(tmp_path, options):
    train = write_with_genes_shuffled(tmp_path, 'train', seed=1)
    valid = write_adata(tmp_path, n_genes=N_GENES - 1)
    args = several_files_args(tmp_path, [train], valid, '--n_top_genes', '-1', *options)
    result = run_until_model('piano', args)
    assert result.returncode != 0
    assert 'missing' in result.stderr and f'gene_{N_GENES - 1}' in result.stderr
    assert 'Training PIANO model' not in result.stdout


@pytest.mark.parametrize('entry_point', CLI_ENTRY_POINTS)
def test_training_file_without_selected_genes_raises_after_gene_selection(tmp_path, entry_point):
    # All genes of the first file (-1), 10 of which the second file lacks: a ValueError naming the file and the fix,
    # before the validation data are loaded (without the check, anndata's KeyError when the files are subset, after
    # the plots)
    first_path = write_adata(tmp_path, n_genes=N_GENES)
    (tmp_path / 'second').mkdir()
    second_path = write_adata(tmp_path / 'second', n_genes=N_GENES - 10, seed=1)
    result = run_until_model(entry_point, several_files_args(tmp_path, [first_path, second_path], first_path,
                                                                '--n_top_genes', '-1'))
    assert result.returncode != 0
    assert f'Training file 1 lacks 10 of the {N_GENES} selected genes' in result.stderr
    assert 'or a --geneset_path of genes present in every file' in result.stderr
    assert 'Loading validation data' not in result.stdout


def test_gene_set_warning_points_at_the_command_line_script(tmp_path):
    # A gene of the set missing from the data: the warning points at the script's line (piano/__main__.py), not into
    # piano's gene set helpers. One entry point: the other script is not in the piano package
    adata_path = write_adata(tmp_path, n_genes=N_GENES)
    args = cli_args(tmp_path, adata_path, '--memory_mode', 'CPU', '--geneset_path',
                    write_gene_set(tmp_path, [*GENE_SET, 'not_a_gene']))
    result = run_until_model('piano', args)
    assert result.returncode == 0, result.stderr[-3000:]
    warning_lines = [line for line in result.stderr.splitlines() if "are not in the data's var_names" in line]
    assert len(warning_lines) == 1
    assert warning_lines[0].startswith(os.path.join(REPO_ROOT, 'piano', '__main__.py') + ':')
