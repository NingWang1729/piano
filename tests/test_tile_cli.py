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
import pandas as pd
import pytest
from test_cli_scvi_mode import write_adata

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
