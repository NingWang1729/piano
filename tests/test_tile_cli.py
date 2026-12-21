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

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from test_cli_scvi_mode import run_cli, write_adata

from piano import pp

anntile = pytest.importorskip('anntile')

@pytest.fixture
def inputs(tmp_path):
    h5ad = write_adata(tmp_path, n_genes=128)
    tile = tmp_path / 'counts.anntile'
    anntile.write(ad.read_h5ad(h5ad), tile)
    return h5ad, str(tile)

@pytest.mark.parametrize('mode', ['cpu', 'backed'])
def test_tile_hvgs(inputs, mode, monkeypatch, tmp_path):
    original = ad.read_h5ad(inputs[0])
    tile = anntile.open(inputs[1], mode=mode)[1:, ::-1]
    other = original[:50, ::-1].copy()
    options = dict(batch_key='batch', n_top_genes=24, genes=other.var_names[:96], inplace=False)
    selected = original[1:, ::-1].copy()
    direct = pp.highly_variable_genes([selected, other], **options)
    # Compare every statistic at identical chunk boundaries. Rounding near tied means can change LOESS fits.
    selected.write_h5ad(tmp_path / 'selected.h5ad')
    backed = ad.read_h5ad(tmp_path / 'selected.h5ad', backed='r')
    try:
        expected = pp.highly_variable_genes([backed, other], chunk_size=33, **options)
    finally:
        backed.file.close()
    sizes = []
    read = type(tile.X).read

    def bounded_read(matrix, cells=None, genes=None):
        sizes.append(len(cells))
        assert len(cells) <= 33
        assert len(genes) == 96
        return read(matrix, cells, genes)

    monkeypatch.setattr(type(tile.X), 'read', bounded_read)
    actual = pp.highly_variable_genes([tile, other], chunk_size=33, **options)
    assert sum(sizes) >= tile.n_obs
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_series_equal(actual.highly_variable, direct.highly_variable)
    with pytest.raises(ValueError, match='subset'):
        pp.highly_variable_genes(tile, subset=True)

def test_hvg_metadata_checked_before_annotating(inputs):
    original = ad.read_h5ad(inputs[0])
    tile = anntile.open(inputs[1])
    del tile.uns
    before = original.var.copy()
    with pytest.raises(ValueError, match='inplace=False'):
        pp.highly_variable_genes([original, tile], n_top_genes=24)
    pd.testing.assert_frame_equal(original.var, before)
    assert 'hvg' not in original.uns
    result = pp.highly_variable_genes(tile, n_top_genes=24, inplace=False)
    assert result.highly_variable.sum() == 24

def test_mixed_cli(inputs, tmp_path):
    from test_scanpy_umap import run_isolated_cli
    from piano.utils.io import read_adata

    h5ad, tile = inputs
    assert read_adata(tile).isbacked
    run_isolated_cli("""
        import runpy
        import anndata as ad
        import numpy as np
        from piano.model import PIANO

        init = PIANO.__init__
        infer = PIANO.get_latent_representation
        queries = []

        def check_training(model, sources, **kwargs):
            first, second = sources
            assert first.isbacked and first.is_view and first.n_vars == 32
            assert isinstance(second, ad.AnnData)
            assert first.var_names.equals(second.var_names)
            init(model, sources, **kwargs)

        def check_query(model, query):
            assert query.isbacked and query.is_view and query.n_vars == 32
            queries.append(query)
            query.obsm['X_umap'] = np.zeros((query.n_obs, 2))
            query.uns['neighbors'] = {'original': True}
            return infer(model, query)

        PIANO.__init__ = check_training
        PIANO.get_latent_representation = check_query
        runpy.run_module('piano.__main__', run_name='__main__')
        query, = queries
        assert query.uns['neighbors'] == {'original': True}
        assert not query.obsm['X_umap'].any()
    """, ['--adata_train_list', tile, h5ad, '--batch_key', 'batch', '--outdir', str(tmp_path),
          '--umap_labels', 'batch', '--n_top_genes', '32', '--max_epochs', '1', '--batch_size', '64',
          '--compile_model', 'False'])
    assert next((tmp_path / 'piano/piano_v0.0/figures').rglob('*.png')).stat().st_size

def test_train_only(inputs, tmp_path):
    result = run_cli('piano', ['--adata_train_list', inputs[1], '--memory_mode', 'backed', '--train_only', '--adata_valid', 'absent.h5ad', '--n_top_genes', '-1',
                               '--outdir', str(tmp_path), '--max_epochs', '1', '--batch_size', '64',
                               '--compile_model', 'False', '--embedding_backend', 'piu_mosso'])
    assert result.returncode == 0, result.stdout + result.stderr
    assert any((tmp_path / 'piano/piano_v0.0/model').iterdir())
    assert 'Sample latent representation' not in result.stdout
    assert '--train_only ignores --adata_valid, --embedding_backend' in result.stderr

def test_tile_outputs(inputs, tmp_path):
    h5ad, _ = inputs
    original = ad.read_h5ad(h5ad)[::-2, ::-1].copy()
    tile = str(tmp_path / 'query.anntile')
    anntile.write(original, tile)
    result = run_cli('piano', ['--adata_train_list', h5ad, '--adata_valid', tile, '--batch_key', 'batch',
                               '--outdir', str(tmp_path), '--umap_labels', 'batch', '--n_top_genes', '32',
                               '--max_epochs', '1', '--batch_size', '64', '--compile_model', 'False',
                               '--n_pcs_pca', '8', '--plot_unintegrated', '--plot_counterfactual', '--save_adata'])
    assert result.returncode == 0, result.stdout + result.stderr
    saved = ad.read_h5ad(tmp_path / 'piano/piano_v0.0/integration_results/adata_integrated.h5ad')
    assert saved.shape == (100, 32)
    assert saved.obs_names.equals(original.obs_names)
    np.testing.assert_array_equal(saved.X.toarray(), original[:, saved.var_names].X.toarray())
    for prefix in ('Original', 'Counterfactual'):
        for method in ('PIANO', 'PCA'):
            assert saved.obsm[f'X__{prefix}__{method}__UMAP'].shape == (100, 2)

def test_train_only_rejects_export(tmp_path):
    result = run_cli('piano', ['--adata_train_list', 'absent.h5ad', '--outdir', str(tmp_path),
                               '--train_only', '--save_adata'])
    assert result.returncode == 2
    assert '--train_only cannot be combined' in result.stderr
