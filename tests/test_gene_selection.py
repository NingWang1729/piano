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


import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano import Composer
from piano.utils.composer import PIANO_DEFAULTS
from piano.utils.scvi_mode import EXACT_SCVI_DEFAULTS, SCVI_DEFAULTS

N_CELLS = 200
N_GENES = 60
SMALL_MODEL = {'n_hidden': 16, 'n_layers': 1, 'latent_size': 8}  # Fast to train; the genes are what is tested
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
IN_MEMORY_MODES = ['CPU', 'SparseCPU', pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU)]
# The Composer's gene selection arguments until piano 0.2, removed in 0.3.0 (written out rather than imported, so the
# tests run on versions that still had them)
REMOVED_GENE_ARGUMENTS = ('n_top_genes', 'geneset_path', 'hvg_batch_key', 'flavor')
REMOVED_ERROR = 'removed from the Composer in piano 0.3.0'


# ---------------------------------------------------------------------------
# Helpers: negative binomial counts with a batch covariate, and a small Composer in either mode
# ---------------------------------------------------------------------------
def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    mu = 10 ** rng.uniform(-1.5, 1, N_GENES) * rng.uniform(0.5, 2.0, (N_CELLS, N_GENES))
    counts = rng.negative_binomial(2, 2 / (2 + mu)).astype(np.float32)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))}, index=[f'cell_{seed}_{i}' for i in range(N_CELLS)])
    return ad.AnnData(X=csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f'gene_{i}' for i in range(N_GENES)]))


def make_composer(adata, outdir, memory_mode='CPU', mode='piano', **kwargs):
    # In scVI mode the batch column is batch_key, in PIANO mode a categorical covariate; outdir=tmp_path keeps the
    # Composer's checkpoints out of the repo
    batch = {'mode': 'scvi', 'batch_key': 'batch'} if mode == 'scvi' else {'categorical_covariate_keys': ['batch']}
    return Composer(
        adata, memory_mode=memory_mode, compile_model=False, max_epochs=1, batch_size=64, early_stopping=False,
        deterministic=False, outdir=str(outdir), **batch, **SMALL_MODEL, **kwargs,
    )


def make_data(memory_mode, tmp_path, seed=0):
    # Backed mode needs an AnnData read from disk; the .h5ad goes to tmp_path, not next to any data
    adata = make_adata(seed)
    if memory_mode != 'backed':
        return adata
    path = tmp_path / 'adata.h5ad'
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed='r')


def write_gene_set(tmp_path, genes, name='gene_set.csv'):
    # One gene per line with no header, as the CLIs' gene-set files; written to tmp_path
    path = tmp_path / name
    path.write_text(''.join(f'{gene}\n' for gene in genes))
    return str(path)


# ---------------------------------------------------------------------------
# The removed gene arguments raise a ValueError when the Composer is created, naming them and how to select genes
# ---------------------------------------------------------------------------
def assert_names_the_fix(message):
    # The two ways to give the Composer selected genes
    assert "piano.highly_variable_genes(adatas, n_top_genes=4096, batch_key='batch', subset=True)" in message
    assert 'adata = adata[:, genes].copy()' in message and 'piano.read_gene_set_genes' in message


@pytest.mark.parametrize('mode', ['piano', 'scvi'])
@pytest.mark.parametrize('name, value', [
    ('n_top_genes', 4096), ('n_top_genes', -1), ('geneset_path', 'gene_set.csv'), ('hvg_batch_key', 'batch'),
    ('flavor', 'seurat_v3'), *[(name, None) for name in REMOVED_GENE_ARGUMENTS],
])
def test_removed_gene_argument_raises_at_creation(name, value, mode, tmp_path):
    # Previously each selected genes (or, for flavor, was accepted without effect); None, their old default, raises too
    with pytest.raises(ValueError) as error:
        make_composer(make_adata(), tmp_path, mode=mode, **{name: value})
    message = str(error.value)
    assert message.startswith(f'{name} was {REMOVED_ERROR}: it trains on all genes of the AnnDatas it is given')
    assert message.endswith('then create the Composer without it')
    assert_names_the_fix(message)


@pytest.mark.parametrize('kwargs, named', [
    ({'n_top_genes': 10, 'hvg_batch_key': None}, 'n_top_genes and hvg_batch_key were'),
    ({'flavor': None, 'geneset_path': 'gene_set.csv', 'hvg_batch_key': 'batch', 'n_top_genes': None},
     'n_top_genes, geneset_path, hvg_batch_key and flavor were'),
], ids=['two', 'all_four'])
def test_several_removed_gene_arguments_raise_one_error_naming_all(kwargs, named, tmp_path):
    with pytest.raises(ValueError) as error:
        make_composer(make_adata(), tmp_path, **kwargs)
    message = str(error.value)
    assert message.startswith(f'{named} {REMOVED_ERROR}')
    assert message.endswith('then create the Composer without them')
    assert_names_the_fix(message)


def test_removed_gene_argument_raises_before_the_data_are_checked():
    # The first check at creation: here no AnnData is given at all, which would otherwise raise its own error
    with pytest.raises(ValueError, match=f'^n_top_genes was {REMOVED_ERROR}'):
        Composer(None, n_top_genes=4096)


def test_mode_defaults_hold_no_removed_gene_argument():
    # Guard: no mode fills in a removed argument (scVI mode's defaults held n_top_genes=-1)
    for defaults in (PIANO_DEFAULTS, SCVI_DEFAULTS, EXACT_SCVI_DEFAULTS):
        assert not set(REMOVED_GENE_ARGUMENTS) & set(defaults)


def test_composer_keeps_no_removed_gene_argument(tmp_path):
    # Neither the Composer nor the arguments it keeps (and pickles, _init_params) hold them any more
    pianist = make_composer(make_adata(), tmp_path)
    assert not set(REMOVED_GENE_ARGUMENTS) & set(pianist._init_params)
    assert not any(hasattr(pianist, name) for name in (*REMOVED_GENE_ARGUMENTS, 'gene_set_genes'))


# ---------------------------------------------------------------------------
# Composers saved by piano 0.2, which kept the gene arguments, still load and embed queries
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('gene_selection', ['hvgs', 'gene_set'])
def test_composer_with_piano_0_2_gene_attributes_loads_and_embeds(gene_selection, tmp_path):
    # Coverage (0.2 Composers had these attributes): a trained Composer given the gene attributes and arguments piano 0.2
    # kept, as a 0.2 pickle holds them, is saved and loaded through Composer.load (with its unpickling allowlist); the
    # attributes are not read any more
    adata = make_adata()
    pianist = make_composer(adata, tmp_path)
    pianist.run_pipeline()
    gene_set = gene_selection == 'gene_set'
    old_arguments = {
        'flavor': 'seurat_v3',
        'n_top_genes': None if gene_set else 4096,
        'hvg_batch_key': 'batch',
        'geneset_path': write_gene_set(tmp_path, adata.var_names) if gene_set else None,
    }
    for name, value in old_arguments.items():
        setattr(pianist, name, value)
    pianist.gene_set_genes = adata.var_names.copy() if gene_set else None
    pianist._init_params = {**pianist._init_params, **old_arguments}
    pianist.save(tmp_path / 'pianist.pkl')

    loaded = Composer.load(tmp_path / 'pianist.pkl', device='cpu')
    assert loaded.n_top_genes == old_arguments['n_top_genes']
    np.testing.assert_allclose(loaded.get_latent_representation(make_adata()), pianist.get_latent_representation(adata),
                               rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Training AnnDatas in memory share their counts (copy_adata=False, the default), without a warning (documented
# instead); the Composer trains on all their genes, so nothing is subset
# ---------------------------------------------------------------------------
# Backed mode reads the counts from disk and never copies them: test_backed_adata_shares_nothing checks it does not warn
SHARED_COUNTS_WARNING = 'copy_adata=True'  # The sharing warning, removed, said how to get a full copy


def add_other_fields(adata):
    # Fields the Composer never reads, which its own AnnData drops (the counts may be large, and so may these)
    adata.layers['counts'] = adata.X.copy()
    adata.obsm['X_pca'] = np.zeros((adata.n_obs, 2), dtype=np.float32)
    adata.obsp['distances'] = csr_matrix((adata.n_obs, adata.n_obs), dtype=np.float32)
    adata.varm['PCs'] = np.zeros((adata.n_vars, 2), dtype=np.float32)
    adata.uns['note'] = 'not used by the Composer'
    return adata


def shares_counts(adata, other):
    # True if the two AnnDatas' count matrices share memory (the test data are CSR, so compare their values)
    return np.shares_memory(adata.X.data, other.X.data)


def shared_counts_warnings(record):
    return [str(warning.message) for warning in record if SHARED_COUNTS_WARNING in str(warning.message)]


def create_and_initialize(adata, tmp_path, memory_mode, **kwargs):
    # Return the Composer after initialize_features, with the sharing warnings raised at creation and at initialize_features
    with warnings.catch_warnings(record=True) as at_creation:
        warnings.simplefilter('always')
        pianist = make_composer(adata, tmp_path, memory_mode, **kwargs)
    with warnings.catch_warnings(record=True) as at_initialization:
        warnings.simplefilter('always')
        pianist.initialize_features()
    return pianist, shared_counts_warnings(at_creation), shared_counts_warnings(at_initialization)


def assert_only_counts_and_annotations(adata):
    # The Composer's own AnnData keeps only X, obs and var
    assert len(adata.layers) == 0
    assert len(adata.obsm) == 0
    assert len(adata.obsp) == 0
    assert len(adata.varm) == 0
    assert len(adata.uns) == 0


@pytest.mark.parametrize('memory_mode', IN_MEMORY_MODES)
def test_adata_shares_its_counts(memory_mode, tmp_path):
    # Previously the counts were copied, an extra copy of all training counts for the Composer's lifetime. By default
    # the Composer trains on all genes, so they are shared, with no warning (a warning used to say so at creation)
    adata = add_other_fields(make_adata())
    original = adata.copy()
    pianist, at_creation, at_initialization = create_and_initialize(adata, tmp_path, memory_mode)
    assert at_creation == [] and at_initialization == []

    # The counts are shared; obs and var are the Composer's own, and the other fields are dropped
    assert shares_counts(pianist.adata[0], adata)
    assert_only_counts_and_annotations(pianist.adata[0])
    adata.obs['batch'] = pd.Categorical(['a'] * N_CELLS)
    adata.var['note'] = 'added by the caller'
    assert pianist.adata[0].obs['batch'].equals(original.obs['batch'])
    assert 'note' not in pianist.adata[0].var

    # Training leaves the caller's counts and other fields unchanged
    pianist.prepare_data()
    pianist.prepare_model(**pianist.model_kwargs)
    pianist.train()
    assert (adata.X != original.X).nnz == 0
    assert (adata.layers['counts'] != original.layers['counts']).nnz == 0
    assert adata.uns['note'] == original.uns['note']
    assert pianist.get_latent_representation().shape == (N_CELLS, SMALL_MODEL['latent_size'])


@pytest.mark.parametrize('memory_mode', IN_MEMORY_MODES)
def test_copy_adata_shares_nothing(memory_mode, tmp_path):
    # copy_adata=True asks for a full copy, as all training AnnDatas were copied before (previously not an argument)
    adata = add_other_fields(make_adata())
    pianist, at_creation, at_initialization = create_and_initialize(adata, tmp_path, memory_mode, copy_adata=True)

    assert at_creation == [] and at_initialization == []
    assert not shares_counts(pianist.adata[0], adata)
    assert_only_counts_and_annotations(pianist.adata[0])
    np.testing.assert_array_equal(pianist.adata[0].X.toarray(), adata.X.toarray())

    # An in-place edit to the caller's counts does not reach the Composer
    adata.X.data[:] = 0
    assert pianist.adata[0].X.sum() > 0


@pytest.mark.parametrize('memory_mode', IN_MEMORY_MODES)
def test_view_is_copied(memory_mode, tmp_path):
    # Coverage (unchanged behaviour): a view re-slices its parent on every read, so it is still copied
    parent = make_adata()
    view = parent[:N_CELLS // 2]
    pianist, at_creation, at_initialization = create_and_initialize(view, tmp_path, memory_mode)

    assert at_creation == [] and at_initialization == []
    assert not pianist.adata[0].is_view
    assert not shares_counts(pianist.adata[0], parent)  # A weak check: slicing the rows of a CSR matrix already copies its values
    np.testing.assert_array_equal(pianist.adata[0].X.toarray(), view.X.toarray())


def test_backed_adata_shares_nothing(tmp_path):
    # Coverage (unchanged behaviour): a backed AnnData with all its genes selected meets the other conditions for sharing,
    # but backed mode reads the counts from disk, so there is nothing to share and no warning
    adata = make_data('backed', tmp_path)
    pianist, at_creation, at_initialization = create_and_initialize(adata, tmp_path, 'backed')

    assert at_creation == [] and at_initialization == []
    assert pianist.adata[0] is adata


@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
def test_shared_counts_give_the_same_latents_as_a_copy(memory_mode, tmp_path):
    # Sharing the counts changes no numbers: the same seed gives the same latents as a full copy. CPU only, where
    # training with deterministic=False is still reproducible
    latents = []
    for copy_adata in (False, True):
        pianist = make_composer(make_adata(), tmp_path / str(copy_adata), memory_mode, copy_adata=copy_adata, random_seed=0)
        pianist.run_pipeline()
        latents.append(pianist.get_latent_representation())
    np.testing.assert_array_equal(latents[0], latents[1])


def test_editing_callers_obs_after_training_leaves_training_data_unchanged(tmp_path):
    # Coverage guard: SparseCPU datasets read sparse continuous covariates from obs on every batch, so the Composer
    # keeps its own obs even when the counts are shared (keeping the caller's AnnData would change this counterfactual)
    rng = np.random.default_rng(0)
    adata = make_adata()
    adata.obs['drug'] = rng.choice(['A', 'B'], N_CELLS)
    adata.obs['dose'] = rng.uniform(size=N_CELLS)
    pianist = make_composer(adata, tmp_path, 'SparseCPU', sparse_continuous_covariate_keys=[('drug', 'dose')])
    pianist.run_pipeline()

    before = pianist.get_counterfactual()  # Expected counts (mc_samples=0), so the same for the same inputs
    adata.obs['dose'] *= 100
    np.testing.assert_array_equal(pianist.get_counterfactual(), before)


# ---------------------------------------------------------------------------
# Gene selection helpers of the command-line scripts, also for users who select genes before creating the Composer
# ---------------------------------------------------------------------------
def test_read_gene_set_genes(tmp_path):
    # Coverage of the public helper both CLIs use, also to subset AnnDatas to a gene set before creating the Composer
    import piano
    import piano.utils
    from piano import read_gene_set_genes
    assert 'read_gene_set_genes' in piano.__all__ and 'read_gene_set_genes' in piano.utils.__all__

    # Numeric gene IDs are read as strings, so they match string var_names; a repeated gene is used once
    var_names = pd.Index(['1', '2', '3', '10', '20'])
    genes = read_gene_set_genes(var_names, write_gene_set(tmp_path, ['20', '2', '20', '10']))
    assert isinstance(genes, pd.Index)
    assert list(genes) == ['2', '10', '20']  # In var_names order, not the file's or sorted order


@pytest.mark.parametrize('n_top_genes, n_gene_set_genes, expected', [
    (4096, None, True), (1, None, True), (0, None, False), (-1, None, False),  # Without a gene set: > 0 selects HVGs
    (10, 30, True), (29, 30, True), (None, 30, False), (0, 30, False), (-1, 30, False), (30, 30, False), (31, 30, False),
])
def test_uses_hvg_selection(n_top_genes, n_gene_set_genes, expected):
    # Coverage of the rule of both CLIs (_get_cli_genes): with a gene set, only 0 < n_top_genes < its size ranks HVGs
    from piano.utils.preprocessing import _uses_hvg_selection
    assert _uses_hvg_selection(n_top_genes, n_gene_set_genes) is expected
