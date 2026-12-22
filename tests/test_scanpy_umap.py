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


import subprocess
import sys
import textwrap

import anndata as ad
import numpy as np
import pytest
import scanpy as sc
import scipy.sparse.csgraph
import scipy.sparse.linalg

import piano
from piano.utils import scanpy_umap as scanpy_umap_module
from piano.utils.scanpy_umap import ARPACK_MAX_ENTRIES, eigensolver

from test_cli_scvi_mode import CPU_ENV, REPO_ROOT, cli_args, write_adata


def latent_adata(n_clusters, cells_per_cluster, n_dims=10, separation=0.0, seed=0):
    """Cells in n_clusters Gaussian clusters, with their neighbour graph as the command line builds it."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=separation, size=(n_clusters, n_dims))
    latent = np.concatenate([center + rng.normal(size=(cells_per_cluster, n_dims)) for center in centers])
    adata = ad.AnnData(obs={'cell': np.arange(len(latent)).astype(str)})
    adata.obsm['X_latent'] = latent.astype(np.float32)
    piano.pp.neighbors(adata, n_neighbors=15, use_rep='X_latent', random_state=0)
    return adata


def test_neighbors_uses_the_requested_representation():
    adata = ad.AnnData(np.zeros((60, 2)))
    adata.obsm['X_latent'] = np.random.default_rng(0).normal(size=(60, 4))
    expected = adata.copy()
    sc.pp.neighbors(expected, n_neighbors=7, use_rep='X_latent')
    piano.pp.neighbors(adata, n_neighbors=7, use_rep='X_latent')
    for key in ('distances', 'connectivities'):
        assert (adata.obsp[key] != expected.obsp[key]).nnz == 0


def n_connected_components(adata):
    return scipy.sparse.csgraph.connected_components(adata.obsp['connectivities'])[0]


# ---------------------------------------------------------------------------
# umap-learn uses ARPACK (eigsh) below 2M cells per connected component, whose n x sqrt(n) Lanczos vectors overflow its
# 32-bit indices from ~1.66M cells: a segmentation fault. piano's copy uses lobpcg there instead
# (fails before this change: piano.utils.scanpy_umap did not exist)
# ---------------------------------------------------------------------------
def first_overflowing_size(dim):
    """The fewest vertices for which eigsh's Lanczos vectors pass ARPACK's 32-bit indices."""
    n = 1
    while n * max(2 * (dim + 1) + 1, int(np.sqrt(n))) <= ARPACK_MAX_ENTRIES:
        n = n * 2 if n < 1_000_000 else n + 1_000
    # Refine to the exact size
    while (n - 1) * max(2 * (dim + 1) + 1, int(np.sqrt(n - 1))) > ARPACK_MAX_ENTRIES:
        n -= 1
    return n


@pytest.mark.parametrize('dim', [2, 3])
def test_eigensolver_uses_lobpcg_where_arpack_would_overflow(dim):
    overflow = first_overflowing_size(dim)
    assert 1_600_000 < overflow < 1_700_000
    assert eigensolver(overflow - 1, dim) == 'eigsh'
    assert eigensolver(overflow, dim) == 'lobpcg'
    # The AIT33 training set of the CodeOcean capsule: one connected component that crashed sc.tl.umap
    assert eigensolver(1_851_543, dim) == 'lobpcg'
    # umap-learn's own choices stay: eigsh for small graphs, lobpcg from 2M
    assert eigensolver(10_000, dim) == 'eigsh'
    assert eigensolver(1_500_000, dim) == 'eigsh'
    assert eigensolver(2_000_000, dim) == 'lobpcg'


def test_spectral_start_uses_lobpcg_for_components_above_the_bound(monkeypatch):
    """
    With the bound lowered to a few thousand entries, a small connected graph takes the lobpcg path: eigsh is never
    called, and the UMAP is finite.
    """
    adata = latent_adata(n_clusters=1, cells_per_cluster=1_000)
    assert n_connected_components(adata) == 1

    def no_eigsh(*args, **kwargs):
        raise AssertionError('eigsh called for a component above the ARPACK bound')

    monkeypatch.setattr(scanpy_umap_module, 'ARPACK_MAX_ENTRIES', 10_000)
    monkeypatch.setattr(scipy.sparse.linalg, 'eigsh', no_eigsh)
    piano.tl.umap(adata, random_state=0, maxiter=20)
    assert np.isfinite(adata.obsm['X_umap']).all()


# ---------------------------------------------------------------------------
# Below the bound nothing changes: for the same random_state, piano's copy gives exactly sc.tl.umap's UMAP, with one
# connected component or several, and leaves the neighbour graph as it is
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('n_clusters, separation, expected_components', [
    (1, 0.0, 1),     # One connected component: the spectral embedding of the whole graph
    (3, 100.0, 3),   # A few components (at most 2 x dim): placed on the axes, then embedded one by one
    (6, 100.0, 6),   # Many components (more than 2 x dim): placed by a spectral embedding of their centroids
])
@pytest.mark.parametrize('random_state', [0, 1])
def test_scanpy_umap_equals_sc_tl_umap(n_clusters, separation, expected_components, random_state):
    adata = latent_adata(n_clusters, cells_per_cluster=300, separation=separation)
    assert n_connected_components(adata) == expected_components

    expected, result = adata.copy(), adata.copy()
    sc.tl.umap(expected, random_state=random_state)
    piano.tl.umap(result, random_state=random_state)

    np.testing.assert_array_equal(result.obsm['X_umap'], expected.obsm['X_umap'])
    assert result.uns['umap'] == expected.uns['umap']
    # The graph is not pruned in place (sc.tl.umap's .tocoo() shares its values with .obsp['connectivities'])
    assert (result.obsp['connectivities'] != adata.obsp['connectivities']).nnz == 0


def test_scanpy_umap_equals_sc_tl_umap_above_10000_cells():
    """Above 10,000 cells umap-learn's default is 200 epochs (500 below); here 20 epochs, as maxiter, to keep it short."""
    adata = latent_adata(n_clusters=1, cells_per_cluster=10_500, n_dims=5)
    expected, result = adata.copy(), adata.copy()
    sc.tl.umap(expected, random_state=0, maxiter=20)
    piano.tl.umap(result, random_state=0, maxiter=20)
    np.testing.assert_array_equal(result.obsm['X_umap'], expected.obsm['X_umap'])

def run_isolated_cli(code, args=()):
    """Keep the CLI's process-wide settings and backend stubs local to this run."""
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code), *args], cwd=REPO_ROOT, env=CPU_ENV,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr

def test_cli_embedding_backend_selection():
    run_isolated_cli("""
        import sys
        from unittest.mock import Mock, patch
        import pytest
        import scanpy as sc
        from piano import pp, tl
        from piano.__main__ import embedding_backend

        original = sc.pp.neighbors
        pm = Mock()
        sys.modules['piu_mosso'] = pm
        assert embedding_backend('scanpy') == (pp.neighbors, tl.umap)
        assert embedding_backend('auto') == (pm.pp.neighbors, pm.tl.umap)
        assert sc.pp.neighbors is original

        with patch('torch.cuda.is_available', return_value=True):
            sys.modules['faiss'] = Mock(spec=[])
            sys.modules['cupy'] = Mock(__spec__=Mock())
            neighbors, umap = embedding_backend('auto')
            assert neighbors is pm.pp.neighbors
            umap('data')
            pm.tl.umap.assert_called_once_with('data', use_gpu=True)

        sys.modules['piu_mosso'] = None
        assert embedding_backend('auto') == (pp.neighbors, tl.umap)
        with pytest.raises(ImportError, match='embedding'):
            embedding_backend('piu_mosso')
        with patch('builtins.__import__', side_effect=ModuleNotFoundError(name='faiss')):
            with pytest.raises(ModuleNotFoundError) as error:
                embedding_backend('auto')
            assert error.value.name == 'faiss'
    """)

@pytest.mark.parametrize('backend', ['cpu', 'piu_mosso', 'scanpy'])
def test_cli_embedding_backends(tmp_path, backend):
    """Coverage of all four plots. The input counts and CLI output stay in tmp_path."""
    args = cli_args(tmp_path, write_adata(tmp_path), '--plot_unintegrated', '--plot_counterfactual',
                    '--n_top_genes', '-1', '--n_pcs_pca', '5', '--random_seed', '23', '--memory_mode', 'CPU')
    if backend == 'scanpy':
        args += ['--embedding_backend', 'scanpy']
    run_isolated_cli("""
        import runpy
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock

        import numpy as np
        from anndata import read_h5ad

        import piano.model

        backend = sys.argv.pop(1)
        piano.model.PIANO = Mock()
        model = piano.model.PIANO.return_value
        counts = read_h5ad(sys.argv[2])
        model.get_latent_representation.side_effect = [np.full((counts.n_obs, 3), i) for i in (1, 2)]
        model.get_counterfactuals.return_value = np.random.default_rng(0).random(counts.shape)

        plots = []

        def neighbors(adata, *, use_rep, n_neighbors, random_state):
            assert n_neighbors == 15 and random_state == 23
            assert use_rep + '__UMAP' == expected[len(plots)][0]
            adata.uns['neighbors'] = use_rep
            adata.obsp['distances'] = adata.obsp['connectivities'] = np.eye(adata.n_obs)

        def umap(adata, *, random_state):
            assert random_state == 23
            adata.uns['umap'] = {}
            adata.obsm['X_umap'] = adata.obsm[adata.uns['neighbors']][:, :2].copy()

        def plot(adata, *, umap_key, umap_labels, outdir):
            assert umap_labels == ['batch']
            assert 'X_umap' not in adata.obsm
            assert 'neighbors' not in adata.uns and 'umap' not in adata.uns
            assert 'distances' not in adata.obsp and 'connectivities' not in adata.obsp
            rep = umap_key.removesuffix('__UMAP')
            np.testing.assert_array_equal(adata.obsm[umap_key], adata.obsm[rep][:, :2])
            plots.append((umap_key, adata.obsm[rep].shape[1]))

        piano.pl.plot_umaps = plot
        sys.modules['piu_mosso'] = None
        if backend == 'piu_mosso':
            sys.modules['piu_mosso'] = SimpleNamespace(pp=SimpleNamespace(neighbors=neighbors),
                                                      tl=SimpleNamespace(umap=umap))
            piano.pp.neighbors = piano.tl.umap = Mock(side_effect=AssertionError('CPU backend'))
        else:
            if backend == 'scanpy':
                sys.modules['piu_mosso'] = Mock()
            piano.pp.neighbors = neighbors
            piano.tl.umap = umap

        expected = [('X__Original__PCA__UMAP', 5), ('X__Original__PIANO__UMAP', 3),
                    ('X__Counterfactual__PIANO__UMAP', 3), ('X__Counterfactual__PCA__UMAP', 5)]
        runpy.run_module('piano.__main__', run_name='__main__')
        assert plots == expected
    """, [backend, *args])

def test_cli_small_embedding():
    run_isolated_cli("""
        from unittest.mock import Mock
        import anndata as ad
        import numpy as np
        from piano.__main__ import store_embedding_umap

        adata = ad.AnnData(np.ones((10, 2)))
        adata.obsm['latent'] = np.ones((10, 3))
        adata.obsm['X_umap'] = np.ones((10, 2))
        adata.uns['umap'] = adata.uns['neighbors'] = {}
        adata.obsp['distances'] = adata.obsp['connectivities'] = np.eye(10)
        neighbors = Mock()
        store_embedding_umap(adata, 'latent', neighbors, Mock(), 0)
        neighbors.assert_called_once_with(adata, n_neighbors=6, use_rep='latent', random_state=0)
    """)
