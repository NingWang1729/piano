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
import pytest
from test_mixed_sources import make_store

import piano.core.trainer
from piano.model import PIANO, SCVI
from piano.utils.data import batch_on_device

def make_model(data, model_type=PIANO, **options):
    return model_type(data, batch_key='batch', continuous_covariate_keys=['dose'], num_workers=0,
                      n_hidden=8, n_layers=1, n_latent=4, compile_model=False, random_seed=0, **options)

@pytest.fixture
def batches(monkeypatch):
    rows = []
    minibatches = piano.core.trainer.minibatches

    def record(loader, label, output):
        for batch in minibatches(loader, label, output):
            # Snapshot each batch before the loader reuses its buffer.
            rows.append(batch_on_device(batch, 'cpu').numpy().copy())
            yield batch

    monkeypatch.setattr(piano.core.trainer, 'minibatches', record)
    return rows

def training_sources(stores, kind, tmp_path):
    if kind == 'anndata':
        return ad.concat(stores)

    # Write temporary tiles in file order to keep global positions comparable with AnnData.
    anntile = pytest.importorskip('anntile')
    sources = stores.copy()
    for i in range(1 if kind == 'mixed' else 2):
        path = tmp_path / f'{i}.anntile'
        anntile.write(stores[i], path, cell_order='file')
        sources[i] = anntile.open(path)
    return sources

@pytest.mark.parametrize('kind', ['anndata', 'mixed', 'tiles'])
@pytest.mark.parametrize('drop_last', [False, True])
def test_fixed_global_order(kind, drop_last, tmp_path, batches):
    stores = [make_store(39, 1, ['a', 'b']), make_store(35, 2, ['b', 'c'])]
    reference = ad.concat(stores)
    codes = reference.obs['batch'].map({'a': 0, 'b': 1, 'c': 2}).to_numpy(dtype=int)
    rows = np.column_stack((reference.X.toarray(), np.eye(3)[codes], reference.obs['dose'])).astype(np.float32)
    order = np.random.default_rng(5).permutation(len(rows))
    expected = rows[order][:64] if drop_last else rows[order]

    model = make_model(training_sources(stores, kind, tmp_path))
    model.train(max_epochs=2, batch_size=32, accelerator='cpu', shuffle=True, cell_order=order, drop_last=drop_last)
    assert [len(batch) for batch in batches] == ([32, 32] if drop_last else [32, 32, 10]) * 2
    np.testing.assert_array_equal(np.vstack(batches), np.vstack([expected, expected]))

    batches.clear()
    model.train(max_epochs=1, batch_size=32, accelerator='cpu', shuffle=False, drop_last=False)
    np.testing.assert_array_equal(np.vstack(batches), rows)

@pytest.mark.parametrize('order', [
    np.arange(39), np.arange(41), np.arange(40).reshape(2, 20), np.arange(40, dtype=float),
    np.zeros(40, dtype=bool), np.arange(40) - 1, np.arange(40) + 1, np.arange(40) % 39,
])
def test_invalid_cell_order(order):
    model = make_model(make_store(40, 1, ['a', 'b']))
    with pytest.raises(ValueError, match='cell_order'):
        model.train(max_epochs=1, batch_size=16, accelerator='cpu', cell_order=order)

@pytest.mark.parametrize('model_type, options', [
    (SCVI, {}),
    (PIANO, {'stratify_column': 'batch', 'samples_per_class': 16}),
])
def test_incompatible_sampling(model_type, options):
    model = make_model(make_store(40, 1, ['a', 'b']), model_type, **options)
    with pytest.raises(ValueError, match='cell_order'):
        model.train(max_epochs=1, batch_size=16, accelerator='cpu', cell_order=np.arange(40))
