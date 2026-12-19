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
import resource
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy.sparse import csr_matrix

import piano
from piano.utils import highly_variable_genes

N_CELLS = 900
N_GENES = 300
N_TOP_GENES = 60
BATCHES = ['a', 'b', 'c']
STAT_COLUMNS = ['means', 'variances', 'variances_norm', 'highly_variable_rank', 'highly_variable_nbatches']


# ---------------------------------------------------------------------------
# Helper: negative binomial counts with gene means spanning several orders of magnitude,
# batch-specific scaling, genes expressed in only one batch, and one all-zero gene
# ---------------------------------------------------------------------------
def make_adata(sparse=True, seed=0):
    rng = np.random.default_rng(seed)
    batch = rng.choice(BATCHES, N_CELLS)
    gene_means = 10 ** rng.uniform(-2, 1.5, N_GENES)
    batch_scale = {b: rng.uniform(0.5, 2.0, N_GENES) for b in BATCHES}
    mu = gene_means * np.stack([batch_scale[b] for b in batch])
    dispersion = 2.0
    counts = rng.negative_binomial(dispersion, dispersion / (dispersion + mu)).astype(np.float32)
    counts[batch != 'a', :5] = 0  # Expressed only in batch a (zero variance in b and c)
    counts[:, 5] = 0  # Not expressed anywhere
    obs = pd.DataFrame({'batch': pd.Categorical(batch)}, index=[f'cell_{i}' for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(counts) if sparse else counts, obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def scanpy_hvgs(adata, batch_key):
    return sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=N_TOP_GENES,
                                       batch_key=batch_key, inplace=False).set_index(adata.var_names)


def assert_matches_scanpy(piano_df, scanpy_df, batch_key):
    assert piano_df['highly_variable'].sum() == N_TOP_GENES
    np.testing.assert_array_equal(piano_df['highly_variable'].to_numpy(), scanpy_df['highly_variable'].to_numpy())
    columns = STAT_COLUMNS if batch_key is not None else [c for c in STAT_COLUMNS if c != 'highly_variable_nbatches']
    for column in columns:
        np.testing.assert_allclose(piano_df[column].to_numpy(dtype=np.float64), scanpy_df[column].to_numpy(dtype=np.float64),
                                   rtol=1e-6, atol=1e-10, equal_nan=True, err_msg=column)


@pytest.mark.parametrize('sparse', [True, False], ids=['sparse', 'dense'])
@pytest.mark.parametrize('batch_key', ['batch', None], ids=['batch_key', 'no_batch_key'])
def test_one_adata_matches_scanpy(sparse, batch_key):
    adata = make_adata(sparse=sparse)
    piano_df = highly_variable_genes(adata, n_top_genes=N_TOP_GENES, batch_key=batch_key, inplace=False)
    assert_matches_scanpy(piano_df, scanpy_hvgs(adata, batch_key), batch_key)


@pytest.mark.parametrize('split', ['by_batch', 'mixed'])
@pytest.mark.parametrize('batch_key', ['batch', None], ids=['batch_key', 'no_batch_key'])
def test_multiple_adatas_match_scanpy_on_concatenation(split, batch_key):
    # Split one AnnData into parts: one part per batch, or uneven parts that each hold cells from several batches
    adata = make_adata()
    if split == 'by_batch':
        parts = [adata[adata.obs['batch'] == b].copy() for b in BATCHES]
    else:
        parts = [adata[start:stop].copy() for start, stop in [(0, 100), (100, 550), (550, N_CELLS)]]
    piano_df = highly_variable_genes(parts, n_top_genes=N_TOP_GENES, batch_key=batch_key, inplace=False)
    assert_matches_scanpy(piano_df, scanpy_hvgs(ad.concat(parts), batch_key), batch_key)


def test_inplace_writes_same_hvgs_to_every_adata():
    parts = [make_adata(seed=1)[:400].copy(), make_adata(seed=1)[400:].copy()]
    expected = highly_variable_genes(parts, n_top_genes=N_TOP_GENES, batch_key='batch', inplace=False)
    assert highly_variable_genes(parts, n_top_genes=N_TOP_GENES, batch_key='batch', inplace=True) is None
    for part in parts:
        assert part.uns['hvg'] == {'flavor': 'seurat_v3'}
        np.testing.assert_array_equal(part.var['highly_variable'].to_numpy(), expected['highly_variable'].to_numpy())
        for column in STAT_COLUMNS:
            np.testing.assert_array_equal(part.var[column].to_numpy(), expected[column].to_numpy())


@pytest.mark.parametrize('backed', [False, True], ids=['in_memory', 'backed'])
@pytest.mark.parametrize('second_genes', ['reordered', 'subset'])
def test_adatas_with_different_var_names_raise(second_genes, backed, tmp_path):
    # Statistics are combined by gene position: previously reordered genes silently gave wrong means and HVGs
    adata = make_adata()
    parts = [adata[:400].copy(), adata[400:, ::-1].copy() if second_genes == 'reordered' else adata[400:, :-1].copy()]
    if backed:
        for index, part in enumerate(parts):
            part.write_h5ad(tmp_path / f'part_{index}.h5ad')
        parts = [ad.read_h5ad(tmp_path / f'part_{index}.h5ad', backed='r') for index in range(len(parts))]
    with pytest.raises(ValueError, match='adata 1 has different var_names'):
        highly_variable_genes(parts, n_top_genes=N_TOP_GENES, inplace=False)


@pytest.mark.parametrize('dtype', ['category', 'object'])
def test_missing_batch_labels_raise(dtype):
    # Previously failed while sorting the labels with "TypeError: '<' not supported between instances of 'float' and 'str'"
    parts = [make_adata()[:400].copy(), make_adata()[400:].copy()]
    parts[1].obs['batch'] = parts[1].obs['batch'].astype(dtype)
    parts[1].obs.loc[parts[1].obs_names[:3], 'batch'] = np.nan
    with pytest.raises(ValueError, match=r"adata 1\.obs\['batch'\] has 3 missing \(NaN\) batch labels"):
        highly_variable_genes(parts, n_top_genes=N_TOP_GENES, batch_key='batch', inplace=False)


def run_hvgs_in_subprocess(adata, batch_key, backed, tmp_path):
    # Run in a separate process without core dumps, since skmisc's loess crashes the process (segmentation fault) on too few genes
    path = tmp_path / 'adata.h5ad'
    adata.write_h5ad(path)
    script = (
        f"import anndata, piano; "
        f"piano.utils.highly_variable_genes(anndata.read_h5ad({str(path)!r}, backed={'r' if backed else None!r}), "
        f"n_top_genes={N_TOP_GENES}, batch_key={batch_key!r}, inplace=False)"
    )
    env = {**os.environ, 'PYTHONPATH': str(Path(piano.__file__).parents[1])}
    return subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env,
                          preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))


def make_one_cell_batch():
    adata = make_adata()
    adata.obs['batch'] = adata.obs['batch'].cat.add_categories('single')
    adata.obs.loc[adata.obs_names[0], 'batch'] = 'single'
    return adata


def make_constant_batch():
    # Three identical cells: every gene has zero variance in their batch
    adata = make_adata()
    adata.obs['batch'] = adata.obs['batch'].cat.add_categories('constant')
    adata.obs.loc[adata.obs_names[:3], 'batch'] = 'constant'
    counts = adata.X.toarray()
    counts[1:3] = counts[0]
    adata.X = csr_matrix(counts)
    return adata


@pytest.mark.parametrize('make_data, batch_key, backed, message', [
    (make_one_cell_batch, 'batch', False, "Batch 'single' of batch_key 'batch' has only 1 cell"),
    (make_constant_batch, 'batch', False, "Only 0 genes have nonzero variance in batch 'constant' of batch_key 'batch'"),
    (make_constant_batch, 'batch', True, "Only 0 genes have nonzero variance in batch 'constant' of batch_key 'batch'"),
    (lambda: make_adata()[:1].copy(), None, False, 'A sample variance needs at least 2 cells, but only 1 were found'),
], ids=['one_cell_batch', 'constant_batch', 'constant_batch_backed', 'one_cell_without_batch_key'])
def test_batches_that_cannot_be_fitted_raise(make_data, batch_key, message, backed, tmp_path):
    # Previously loess got empty arrays and the process crashed with a segmentation fault (exit code -11)
    result = run_hvgs_in_subprocess(make_data(), batch_key, backed, tmp_path)
    assert result.returncode == 1, f'exit code {result.returncode}: {result.stderr[-500:]}'
    assert 'ValueError: ' + message in result.stderr


# ---------------------------------------------------------------------------
# genes=: rank only a given subset of genes (in memory, and backed in chunks)
# ---------------------------------------------------------------------------
def make_gene_subset(n_genes=150, seed=1):
    # A scrambled list of genes (not in the AnnData's order), including the genes expressed in only one batch and the
    # all-zero gene (gene_0 to gene_5)
    rng = np.random.default_rng(seed)
    genes = [f'gene_{i}' for i in range(6)] + [f'gene_{i}' for i in rng.choice(np.arange(6, N_GENES), n_genes - 6, replace=False)]
    return list(rng.permutation(genes))


@pytest.mark.parametrize('storage', ['sparse', 'dense', 'backed'])
@pytest.mark.parametrize('batch_key', ['batch', None], ids=['batch_key', 'no_batch_key'])
def test_genes_rank_only_those_genes(storage, batch_key, tmp_path):
    adata = make_adata(sparse=storage != 'dense')
    genes = make_gene_subset()
    gene_set = set(genes)
    in_adata_order = [gene for gene in adata.var_names if gene in gene_set]

    # Ranking only the given genes is the same as ranking an AnnData that holds only those genes
    expected = highly_variable_genes(adata[:, in_adata_order].copy(), n_top_genes=N_TOP_GENES, batch_key=batch_key, inplace=False)
    if storage == 'backed':
        adata.write_h5ad(tmp_path / 'adata.h5ad')  # Backed mode reads from disk; written to tmp_path
        adata = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')
    # A small chunk_size reads the backed counts in several chunks
    result = highly_variable_genes(adata, genes=genes, n_top_genes=N_TOP_GENES, batch_key=batch_key, inplace=False, chunk_size=100)

    # The genes are returned in the AnnData's order, not the order they were given in
    assert list(result.index) == in_adata_order
    assert list(result.columns) == list(expected.columns)
    np.testing.assert_array_equal(result['highly_variable'].to_numpy(), expected['highly_variable'].to_numpy())
    columns = STAT_COLUMNS if batch_key is not None else [c for c in STAT_COLUMNS if c != 'highly_variable_nbatches']
    for column in columns:
        np.testing.assert_allclose(result[column].to_numpy(dtype=np.float64), expected[column].to_numpy(dtype=np.float64),
                                   rtol=1e-6, atol=1e-10, equal_nan=True, err_msg=column)


def test_genes_across_several_adatas():
    # With several AnnDatas, the given genes are ranked across all of them
    adata = make_adata()
    parts = [adata[:400].copy(), adata[400:].copy()]
    genes = make_gene_subset()
    gene_set = set(genes)
    in_adata_order = [gene for gene in adata.var_names if gene in gene_set]
    expected = highly_variable_genes([part[:, in_adata_order].copy() for part in parts], n_top_genes=N_TOP_GENES, batch_key='batch', inplace=False)
    result = highly_variable_genes(parts, genes=genes, n_top_genes=N_TOP_GENES, batch_key='batch', inplace=False)
    assert list(result.index) == in_adata_order
    np.testing.assert_array_equal(result['highly_variable'].to_numpy(), expected['highly_variable'].to_numpy())


def test_genes_not_in_var_names_raise():
    # A gene that is not in the data cannot be ranked
    with pytest.raises(ValueError, match='not_a_gene'):
        highly_variable_genes(make_adata(), genes=['gene_1', 'not_a_gene', 'gene_2'], n_top_genes=N_TOP_GENES, inplace=False)


# ---------------------------------------------------------------------------
# scanpy's API: keyword-only arguments, flavors, layer, check_values, outputs and the checks of the arguments
# ---------------------------------------------------------------------------
FLAVORS = ['seurat_v3', 'seurat_v3_paper']


def scanpy_result(adata, flavor, batch_key, layer=None, subset=False):
    return sc.pp.highly_variable_genes(adata.copy(), flavor=flavor, n_top_genes=N_TOP_GENES, batch_key=batch_key,
                                       layer=layer, subset=subset, inplace=False)


def assert_frames_match(piano_df, scanpy_df):
    # Same columns in the same order, same genes, same dtypes, and values equal up to floating-point rounding
    pd.testing.assert_frame_equal(piano_df, scanpy_df, check_exact=False, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize('subset', [False, True], ids=['all_genes', 'subset'])
@pytest.mark.parametrize('batch_key', ['batch', None], ids=['batch_key', 'no_batch_key'])
@pytest.mark.parametrize('flavor', FLAVORS)
def test_returned_dataframe_matches_scanpy(flavor, batch_key, subset):
    adata = make_adata()
    piano_df = highly_variable_genes(adata, flavor=flavor, n_top_genes=N_TOP_GENES, batch_key=batch_key, subset=subset,
                                     inplace=False)
    assert_frames_match(piano_df, scanpy_result(adata, flavor, batch_key, subset=subset))
    assert adata.n_vars == N_GENES and 'highly_variable' not in adata.var  # inplace=False leaves the AnnData unchanged


@pytest.mark.parametrize('subset', [False, True], ids=['all_genes', 'subset'])
@pytest.mark.parametrize('batch_key', ['batch', None], ids=['batch_key', 'no_batch_key'])
@pytest.mark.parametrize('flavor', FLAVORS)
def test_inplace_annotates_like_scanpy(flavor, batch_key, subset):
    piano_adata, scanpy_adata = make_adata(), make_adata()
    assert highly_variable_genes(piano_adata, flavor=flavor, n_top_genes=N_TOP_GENES, batch_key=batch_key,
                                 subset=subset) is None
    sc.pp.highly_variable_genes(scanpy_adata, flavor=flavor, n_top_genes=N_TOP_GENES, batch_key=batch_key, subset=subset)
    assert piano_adata.shape == scanpy_adata.shape
    assert piano_adata.uns['hvg'] == scanpy_adata.uns['hvg'] == {'flavor': flavor}
    assert_frames_match(piano_adata.var, scanpy_adata.var)


def add_counts_layer(adata):
    # The counts move to a layer; X holds log-normalized values, which must not be used
    adata.layers['counts'] = adata.X.copy()
    adata.X = adata.X.log1p() * 0.7
    return adata


@pytest.mark.parametrize('container', [list, tuple])
def test_several_adatas_with_layer_match_scanpy_on_concatenation(container):
    # A list or a tuple of AnnDatas: previously a tuple was taken as a single AnnData
    adata = add_counts_layer(make_adata())
    parts = container([adata[start:stop].copy() for start, stop in [(0, 100), (100, 550), (550, N_CELLS)]])
    piano_df = highly_variable_genes(parts, layer='counts', flavor='seurat_v3_paper', n_top_genes=N_TOP_GENES,
                                     batch_key='batch', inplace=False)
    assert_frames_match(piano_df, scanpy_result(ad.concat(list(parts)), 'seurat_v3_paper', 'batch', layer='counts'))


@pytest.mark.parametrize('batch_key', ['batch', None], ids=['batch_key', 'no_batch_key'])
def test_backed_layer_matches_in_memory(batch_key, tmp_path):
    # A backed AnnData's layer is read into memory (anndata does not read layers in chunks)
    adata = add_counts_layer(make_adata())
    expected = highly_variable_genes(adata, layer='counts', n_top_genes=N_TOP_GENES, batch_key=batch_key, inplace=False)
    adata.write_h5ad(tmp_path / 'adata.h5ad')
    backed = ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # The layer holds counts, so no non-integer warning from X
        result = highly_variable_genes(backed, layer='counts', n_top_genes=N_TOP_GENES, batch_key=batch_key,
                                       inplace=False, chunk_size=100)
    assert_frames_match(result, expected)


def test_flavor_in_any_case():
    adata = make_adata()
    expected = highly_variable_genes(adata, flavor='seurat_v3_paper', n_top_genes=N_TOP_GENES, batch_key='batch',
                                     inplace=False)
    result = highly_variable_genes(adata, flavor='Seurat_V3_Paper', n_top_genes=N_TOP_GENES, batch_key='batch',
                                   inplace=False)
    pd.testing.assert_frame_equal(result, expected)
    highly_variable_genes(adata, flavor='SEURAT_V3', n_top_genes=N_TOP_GENES)
    assert adata.uns['hvg'] == {'flavor': 'seurat_v3'}  # The canonical name is stored, as scanpy stores it


def make_two_parts():
    adata = make_adata()
    return [adata[:400].copy(), adata[400:].copy()]


def without_layer(parts):
    parts[0].layers['counts'] = parts[0].X.copy()  # Only the second AnnData lacks the layer
    return dict(layer='counts')


def without_batch_key(parts):
    parts[0].obs['donor'] = 'd0'  # Only the second AnnData lacks the batch column
    return dict(batch_key='donor')


@pytest.mark.parametrize('make_kwargs, error, message', [
    (without_layer, ValueError, r"adata 1 has no layer 'counts'"),
    (without_batch_key, ValueError, r"adata 1\.obs has no column 'donor'"),
    (lambda parts: dict(flavor='seurat'), NotImplementedError, r'scanpy\.pp\.highly_variable_genes'),
    (lambda parts: dict(flavor='cell_ranger'), NotImplementedError, r'scanpy\.pp\.highly_variable_genes'),
    (lambda parts: dict(flavor='not_a_flavor'), ValueError, r"'seurat_v3' or 'seurat_v3_paper'"),
    (lambda parts: dict(n_top_genes=0), ValueError, 'n_top_genes must be a positive integer'),
    (lambda parts: dict(n_top_genes=-5), ValueError, 'n_top_genes must be a positive integer'),
    (lambda parts: dict(n_top_genes=2.5), ValueError, 'n_top_genes must be a positive integer'),
    (lambda parts: dict(n_top_genes=True), ValueError, 'n_top_genes must be a positive integer'),
    (lambda parts: dict(n_top_genes=None), ValueError, 'n_top_genes must be a positive integer'),
], ids=['missing_layer', 'missing_batch_key', 'seurat', 'cell_ranger', 'unknown_flavor', 'zero_genes', 'negative_genes',
        'float_genes', 'bool_genes', 'none_genes'])
def test_invalid_arguments_raise_and_leave_adatas_unchanged(make_kwargs, error, message):
    # Previously a missing batch_key raised a bare KeyError, and layer, flavor and n_top_genes were not checked
    parts = make_two_parts()
    kwargs = {'n_top_genes': N_TOP_GENES, **make_kwargs(parts)}
    with pytest.raises(error, match=message):
        highly_variable_genes(parts, **kwargs)
    assert all('highly_variable' not in part.var and 'hvg' not in part.uns for part in parts)


@pytest.mark.parametrize('adata', [[], 'adata.h5ad', [None]], ids=['empty_list', 'path', 'list_of_none'])
def test_adata_that_is_not_anndatas_raises(adata):
    # Previously failed later with an AttributeError or IndexError
    with pytest.raises(ValueError, match='adata must be an AnnData or a non-empty list or tuple of AnnDatas'):
        highly_variable_genes(adata, n_top_genes=N_TOP_GENES)


def test_arguments_after_adata_are_keyword_only():
    with pytest.raises(TypeError):
        highly_variable_genes(make_adata(), N_TOP_GENES)


def non_integer_warnings(record):
    return [warning for warning in record if issubclass(warning.category, UserWarning) and 'non-integer' in str(warning.message)]


@pytest.mark.parametrize('storage', ['in_memory', 'backed'])
@pytest.mark.parametrize('check_values, scale, dtype, n_expected', [
    (True, 1.5, np.float32, 1), (False, 1.5, np.float32, 0), (True, 1.0, np.float32, 0), (True, 1.0, np.uint16, 0),
], ids=['non_integers', 'non_integers_unchecked', 'integers', 'uint16'])
def test_check_values_warns_once_on_non_integer_counts(check_values, scale, dtype, n_expected, storage, tmp_path):
    # Non-integers only in the second AnnData, read in several chunks when backed: still a single warning
    parts = make_two_parts()
    for part in parts:
        part.X = part.X.astype(dtype)
    if scale != 1:
        parts[1].X = parts[1].X * scale
    if storage == 'backed':
        for index, part in enumerate(parts):
            part.write_h5ad(tmp_path / f'part_{index}.h5ad')
        parts = [ad.read_h5ad(tmp_path / f'part_{index}.h5ad', backed='r') for index in range(len(parts))]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        highly_variable_genes(parts, n_top_genes=N_TOP_GENES, check_values=check_values, inplace=False, chunk_size=100)
    found = non_integer_warnings(record)
    assert len(found) == n_expected
    assert all(warning.filename == __file__ for warning in found)  # The warning points at the caller's line


@pytest.mark.parametrize('batch_key', ['batch', None], ids=['batch_key', 'no_batch_key'])
def test_genes_inplace_annotates_every_adata(batch_key):
    # The given genes get their statistics; the other genes are not highly variable and get NaN statistics (0 batches)
    parts = make_two_parts()
    genes = make_gene_subset()
    expected = highly_variable_genes(parts, genes=genes, n_top_genes=N_TOP_GENES, batch_key=batch_key, inplace=False)
    assert highly_variable_genes(parts, genes=genes, n_top_genes=N_TOP_GENES, batch_key=batch_key) is None
    outside = ~parts[0].var_names.isin(genes)
    for part in parts:
        assert part.uns['hvg'] == {'flavor': 'seurat_v3'}
        assert part.n_vars == N_GENES
        pd.testing.assert_frame_equal(part.var.loc[expected.index], expected.drop(columns='gene_name'),
                                      check_names=False, check_like=True)
        assert not part.var['highly_variable'][outside].any()
        assert part.var.loc[outside, ['means', 'variances', 'variances_norm', 'highly_variable_rank']].isna().all().all()
        if batch_key is not None:
            assert (part.var.loc[outside, 'highly_variable_nbatches'] == 0).all()


def test_genes_inplace_with_duplicate_gene_names():
    # Genes are matched by position, so a duplicated gene name works with inplace as with inplace=False
    adata = make_adata()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)  # anndata warns about the non-unique var_names
        adata.var_names = list(adata.var_names[:-1]) + ['gene_7']
    genes = [gene for gene in make_gene_subset() if gene != 'gene_299'] + ['gene_7']  # gene_299 was renamed
    expected = highly_variable_genes(adata, genes=genes, n_top_genes=N_TOP_GENES, inplace=False)
    highly_variable_genes(adata, genes=genes, n_top_genes=N_TOP_GENES)
    inside = adata.var_names.isin(genes)
    np.testing.assert_array_equal(adata.var['highly_variable'].to_numpy()[inside], expected['highly_variable'].to_numpy())
    np.testing.assert_array_equal(adata.var['means'].to_numpy()[inside], expected['means'].to_numpy())


@pytest.mark.parametrize('inplace', [True, False], ids=['inplace', 'returned'])
def test_genes_subset_keeps_the_highly_variable_genes(inplace):
    adata = make_adata()
    genes = make_gene_subset()
    expected = highly_variable_genes(adata, genes=genes, n_top_genes=N_TOP_GENES, batch_key='batch', inplace=False)
    hvgs = expected.index[expected['highly_variable'].to_numpy()]
    result = highly_variable_genes(adata, genes=genes, n_top_genes=N_TOP_GENES, batch_key='batch', subset=True,
                                   inplace=inplace)
    kept = adata.var_names if inplace else result.index
    assert list(kept) == list(hvgs)  # The highly variable genes, in var_names order


def write_backed(adata, tmp_path):
    # Backed AnnDatas read their counts from a file, written to tmp_path
    adata.write_h5ad(tmp_path / 'adata.h5ad')
    return ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r')


@pytest.mark.parametrize('genes', [None, make_gene_subset()], ids=['all_genes', 'genes'])
def test_backed_inplace_annotates_var(genes, tmp_path):
    # Previously backed AnnDatas needed inplace=False; the annotations live in memory and are not written to the file
    in_memory = make_adata()
    backed = write_backed(in_memory, tmp_path)
    highly_variable_genes(in_memory, genes=genes, n_top_genes=N_TOP_GENES, batch_key='batch')
    assert highly_variable_genes(backed, genes=genes, n_top_genes=N_TOP_GENES, batch_key='batch', chunk_size=100) is None
    assert backed.uns['hvg'] == {'flavor': 'seurat_v3'}
    np.testing.assert_array_equal(backed.var['highly_variable'].to_numpy(), in_memory.var['highly_variable'].to_numpy())
    for column in ['means', 'variances', 'variances_norm']:
        np.testing.assert_allclose(backed.var[column].to_numpy(), in_memory.var[column].to_numpy(), rtol=1e-10,
                                   equal_nan=True, err_msg=column)
    assert 'highly_variable' not in ad.read_h5ad(tmp_path / 'adata.h5ad', backed='r').var


def test_backed_subset_in_place_raises(tmp_path):
    backed = write_backed(make_adata(), tmp_path)
    # The message suggests the gene-subset view, which the model classes read in backed mode
    with pytest.raises(ValueError, match=r"adata\[:, adata\.var\['highly_variable'\]\], "
                                         r"a view the model classes read in backed mode"):
        highly_variable_genes(backed, n_top_genes=N_TOP_GENES, subset=True)
    assert backed.n_vars == N_GENES and 'highly_variable' not in backed.var


def test_backed_subset_returns_the_highly_variable_genes(tmp_path):
    # Without inplace, subset only filters the returned DataFrame, so backed AnnDatas allow it
    adata = make_adata()
    expected = highly_variable_genes(adata, n_top_genes=N_TOP_GENES, inplace=False)
    result = highly_variable_genes(write_backed(adata, tmp_path), n_top_genes=N_TOP_GENES, subset=True, inplace=False)
    assert list(result.index) == list(expected.index[expected['highly_variable'].to_numpy()])


def forbid_reading_backed_view_x(monkeypatch):
    # anndata loads a backed view's whole X into memory when it is read: reading it now fails the test
    x_property = ad.AnnData.X

    def x_unless_backed_view(adata):
        if adata.isbacked and adata.is_view:
            raise AssertionError("The X of a backed view was read")
        return x_property.fget(adata)

    monkeypatch.setattr(ad.AnnData, 'X', property(x_unless_backed_view, x_property.fset, x_property.fdel))


@pytest.mark.parametrize('ranked_genes', [None, make_gene_subset()[:100]], ids=['all_view_genes', 'genes'])
def test_backed_gene_subset_view_matches_in_memory(ranked_genes, tmp_path, monkeypatch):
    # A backed view of some genes (scrambled) is read from its file in chunks; before, anndata loaded the view's whole X
    # into memory for every chunk
    adata = make_adata()
    view_genes = make_gene_subset()
    expected = highly_variable_genes(adata[:, view_genes].copy(), genes=ranked_genes, n_top_genes=N_TOP_GENES,
                                     batch_key='batch', inplace=False)
    view = write_backed(adata, tmp_path)[:, view_genes]
    forbid_reading_backed_view_x(monkeypatch)
    result = highly_variable_genes(view, genes=ranked_genes, n_top_genes=N_TOP_GENES, batch_key='batch', inplace=False,
                                   chunk_size=100)
    assert_frames_match(result, expected)


def test_backed_view_that_selects_cells_raises(tmp_path):
    # Its cells could not be read by their position in the file; raised before any counts are read
    view = write_backed(make_adata(), tmp_path)[:N_CELLS // 2]
    with pytest.raises(ValueError, match='drops, reorders or renames the cells'):
        highly_variable_genes(view, n_top_genes=N_TOP_GENES, inplace=False)


def record_opened_files(monkeypatch):
    # The AnnDatas highly_variable_genes opens with anndata.read_h5ad (the backed view's file), recorded in a list
    import piano.utils.preprocessing as preprocessing
    opened = []
    read_h5ad = preprocessing.ad.read_h5ad

    def recording_read_h5ad(*args, **kwargs):
        opened.append(read_h5ad(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(preprocessing.ad, 'read_h5ad', recording_read_h5ad)
    return opened


def test_backed_view_file_is_closed_after_success_and_error(tmp_path, monkeypatch):
    # The file a backed view's counts are read from is opened once and closed when they are read, also when selection
    # fails; previously it was not opened (the view's whole X was loaded), then not closed
    adata = make_adata(sparse=False)
    adata.X[:, :30] = 0  # A view of these genes has none with nonzero variance
    backed = write_backed(adata, tmp_path)
    opened = record_opened_files(monkeypatch)

    with pytest.raises(ValueError, match='nonzero variance'):
        highly_variable_genes(backed[:, :30], n_top_genes=10, inplace=False)
    assert len(opened) == 1
    assert not opened[0].file.is_open

    highly_variable_genes(backed[:, 30:], n_top_genes=N_TOP_GENES, inplace=False)
    assert len(opened) == 2
    assert not opened[1].file.is_open


def test_streaming_hvg_indices_is_removed():
    # piano.utils.highly_variable_genes reads backed AnnDatas in chunks with Seurat v3, so the log-normalized
    # streaming_hvg_indices (which selected different genes) was removed
    assert not hasattr(piano, 'streaming_hvg_indices')
    assert not hasattr(piano.utils, 'streaming_hvg_indices')
    assert not hasattr(piano.utils.data, 'streaming_hvg_indices')
    assert 'streaming_hvg_indices' not in piano.__all__ and 'streaming_hvg_indices' not in piano.utils.__all__
