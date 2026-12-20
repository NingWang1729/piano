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

import numpy as np
import pytest
from test_mixed_sources import make_store

import piano.core.trainer
from piano.model import PIANO, SCVI

anntile = pytest.importorskip('anntile')

@pytest.fixture
def stores(tmp_path):
    # Write temporary stores in file order so the expected rows come directly from AnnData.
    originals = [make_store(39, 1, ['a', 'b']), make_store(35, 2, ['b', 'c'])]
    tiles = []
    for i, original in enumerate(originals):
        path = tmp_path / f'{i}.anntile'
        anntile.write(original, path, cell_order='file')
        tiles.append(anntile.open(path))
    return originals, tiles

@pytest.fixture
def used_loaders(monkeypatch):
    loaders = []
    start = anntile.AnnTileLoader.__iter__

    def record(loader):
        loaders.append(loader)
        return start(loader)

    monkeypatch.setattr(anntile.AnnTileLoader, '__iter__', record)
    return loaders

def make_model(model_type, sources, **options):
    return model_type(sources, batch_key='batch', continuous_covariate_keys=['dose'], n_hidden=8, n_layers=1,
                      n_latent=4, num_workers=0, compile_model=False, random_seed=0, **options)

@pytest.fixture
def batches(monkeypatch):
    batches = []
    minibatches = piano.core.trainer.minibatches

    def record(loader, label, output):
        for batch in minibatches(loader, label, output):
            # The loader may reuse the buffer on the next step.
            batches.append(batch.clone().cpu().numpy())
            yield batch

    monkeypatch.setattr(piano.core.trainer, 'minibatches', record)
    return batches

def expected_rows(originals):
    expected = []
    for original in originals:
        codes = original.obs['batch'].map({'a': 0, 'b': 1, 'c': 2}).to_numpy(dtype=int)
        expected.append(np.column_stack((original.X.toarray(), np.eye(3)[codes], original.obs['dose'])))
    return np.vstack(expected).astype(np.float32)

def test_training_defaults(stores, used_loaders, batches):
    originals, tiles = stores
    model = make_model(PIANO, tiles)
    model.train(max_epochs=1, accelerator='cpu', batch_size=32)
    assert used_loaders
    assert all(loader.shuffle and loader.drop_last for loader in used_loaders)
    assert [len(batch) for batch in batches] == [32, 32]
    # Each dose identifies one original cell even after shuffling and dropping the tail.
    expected = expected_rows(originals)
    by_dose = {row[-1]: row for row in expected}
    actual = np.vstack(batches)
    assert len(np.unique(actual[:, -1])) == 64
    np.testing.assert_array_equal(actual, np.vstack([by_dose[dose] for dose in actual[:, -1]]))

@pytest.mark.parametrize('memory_mode', [None, 'backed'])
def test_joined_batches(stores, used_loaders, batches, memory_mode):
    originals, tiles = stores
    if memory_mode == 'backed':
        tiles = [tile[:, ::-1] for tile in tiles]
        originals = [store[:, ::-1].copy() for store in originals]
    model = make_model(PIANO, tiles, memory_mode=memory_mode)
    model.train(max_epochs=1, accelerator='cpu', batch_size=32, shuffle=False, drop_last=False)
    assert used_loaders
    for loader in used_loaders.copy():
        assert loader.output == 'joined'
        with pytest.raises(RuntimeError, match='closed'):
            iter(loader)

    assert [len(batch) for batch in batches] == [32, 32, 10]
    np.testing.assert_array_equal(np.vstack(batches), expected_rows(originals))

def test_reload_with_supplied_store_and_query_view(stores, tmp_path):
    originals, tiles = stores
    model = make_model(PIANO, tiles[0])
    model.train(max_epochs=1, accelerator='cpu', batch_size=32)
    expected = model.get_latent_representation(originals[0], memory_mode='CPU', batch_size=32)
    # Keep the saved weights next to the temporary store and reopen the store independently.
    path = tmp_path / 'model'
    model.save(path, save_anndata=False)
    supplied = anntile.open(tmp_path / '0.anntile')
    loaded = PIANO.load(path, adata=supplied, accelerator='cpu')
    np.testing.assert_allclose(loaded.get_latent_representation(batch_size=32), expected, rtol=1e-5, atol=1e-6)
    order = np.array([38, 3, 26, 0, 32])
    view = supplied[order, ::-1]
    rows = [4, 1, 4, 0]
    actual = loaded.get_latent_representation(view, indices=rows, batch_size=32)
    np.testing.assert_allclose(actual, expected[order[rows]], rtol=1e-5, atol=1e-6)

@pytest.mark.parametrize('case', ['split', 'batch_size', 'mixed'])
def test_indexed_fallback(stores, used_loaders, capsys, recwarn, case):
    originals, tiles = stores
    if case == 'mixed':
        tiles[1] = originals[1]
    # SCVI defaults to a validation split. PIANO uses all cells.
    model = make_model(SCVI if case == 'split' else PIANO, tiles[0] if case == 'split' else tiles)
    model.train(max_epochs=1, accelerator='cpu', batch_size=24 if case == 'batch_size' else 32, drop_last=False)
    assert not used_loaders
    out, err = capsys.readouterr()
    messages = [out, err, *(str(w.message) for w in recwarn)]
    lines = [line.lower().replace(' ', '_') for message in messages for line in message.splitlines()]
    assert any('indexed' in line and case in line for line in lines)
