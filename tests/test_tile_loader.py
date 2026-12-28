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

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_count_storage import training_config
from test_mixed_sources import make_store

import piano.core.trainer
from piano.core.inference import prediction_batches
from piano.core.loaders import tile_loader
from piano.core.panels import resolve_gene_availability
from piano.core.training_data import TrainingData, encode_covariates
from piano.model import PIANO, SCVI
from piano.utils.covariates import encode_categorical_covariates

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

def test_training_defaults(stores, batches):
    originals, tiles = stores
    model = make_model(PIANO, tiles)
    model.train(max_epochs=1, accelerator='cpu', batch_size=32)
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

def test_mixed_panel_batches_preserve_order_across_block_and_indexed_reads(stores):
    originals, tiles = stores
    # The second view keeps only cells from batch c and two genes in reverse order.
    sources = [tiles[0], tiles[1][1::2, [9, 1]]]
    panels = resolve_gene_availability(sources, 'batch', 'auto')
    config = training_config(sources, 'backed', parameterization='mu-theta', gene_availability=panels,
                             continuous_covariate_keys=['dose'], batch_size=32, num_workers=0, shuffle=False,
                             drop_last=False)
    encodings = encode_covariates(sources, config, encode_categorical_covariates)
    data = TrainingData(sources, None, False, 'backed')
    parts = data.datasets(config, encodings)
    device = torch.device('cpu')
    run = SimpleNamespace(config=config, datasets=parts, device=device)
    expected = expected_rows([originals[0], originals[1][1::2]])
    absent = np.flatnonzero(~originals[0].var_names.isin(['9', '1']))
    expected[originals[0].n_obs:, absent] = 0

    with ExitStack() as resources:
        with pytest.warns(UserWarning, match='indexed reads for source 1'):
            loader = tile_loader(run, resources)
        np.testing.assert_array_equal(torch.cat([batch.clone() for batch in loader]).numpy(), expected)
    with prediction_batches(parts, 32, 'backed', config, device, 'auto', expected.shape[1]) as reader:
        np.testing.assert_array_equal(reader.map_batches(lambda batch: batch.numpy()), expected)
    rows = np.array([42, 0, 42, 39])
    with prediction_batches(parts, 32, 'backed', config, device, 'auto', expected.shape[1], rows) as reader:
        np.testing.assert_array_equal(reader.map_batches(lambda batch: batch.numpy()), expected[rows])

def test_latent_query_reads_only_the_genes_in_a_tile_view(stores):
    originals, tiles = stores
    model = make_model(PIANO, originals[0], memory_mode='CPU')
    # The source also stores the omitted genes. Their counts must stay hidden.
    reference = originals[1].copy()
    counts = reference.X.toarray()
    counts[:, ~reference.var_names.isin(['9', '1'])] = 0
    reference.X = counts
    expected = model.get_latent_representation(reference, batch_size=16)
    with pytest.warns(UserWarning, match='2 of 12'):
        actual = model.get_latent_representation(tiles[1][:, [9, 1]], memory_mode='backed', batch_size=16)
    np.testing.assert_array_equal(actual, expected)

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

@pytest.fixture
def scheduled_blocks(monkeypatch):
    consumed = []
    read = anntile.AnnTileDataset.iter_blocks

    def record(dataset, block_ids, *, blocks_per_read, output):
        assert output == 'joined'
        blocks = read(dataset, block_ids, blocks_per_read=blocks_per_read, output=output)
        for block_id, block in zip(block_ids, blocks, strict=True):
            consumed.append((dataset.cell_block, int(block_id), block[:, -1].cpu().tolist()))
            yield block

    monkeypatch.setattr(anntile.AnnTileDataset, 'iter_blocks', record)
    return consumed

@pytest.mark.parametrize('case', ['split', 'file', 'given'])
def test_indexed_fallback(stores, tmp_path, used_loaders, scheduled_blocks, capsys, recwarn, case):
    originals, tiles = stores
    if case == 'given':
        # Write a user permutation separately so it cannot be mistaken for a writer shuffle.
        path = tmp_path / 'given.anntile'
        anntile.write(originals[0], path, cell_order=np.arange(39)[::-1])
        tiles[0] = anntile.open(path)
    # SCVI defaults to a validation split. PIANO uses all cells.
    model = make_model(SCVI if case == 'split' else PIANO, tiles[0])
    model.train(max_epochs=1, accelerator='cpu', batch_size=32, drop_last=False)
    assert not used_loaders
    assert not scheduled_blocks
    out, err = capsys.readouterr()
    messages = [out, err, *(str(w.message) for w in recwarn)]
    notices = [line.lower() for message in messages for line in message.splitlines() if 'indexed' in line.lower()]
    assert notices
    if case == 'split':
        assert any('split' in line for line in notices)

@pytest.fixture
def mixed_sources(tmp_path):
    # Temporary stores have unequal block sizes and short tails on both sides of AnnData.
    originals = [make_store(39, 1, ['a', 'b']), make_store(25, 2, ['b', 'c']), make_store(35, 3, ['c', 'a'])]
    sources = originals.copy()
    for i, width in [(0, 16), (2, 32)]:
        path = tmp_path / f'{i}.anntile'
        anntile.write(originals[i], path, cell_block=width, cell_order='shuffle', seed=i, gene_order=['9', '1'])
        sources[i] = anntile.open(path)
        assert sources[i].obs_names.equals(originals[i].obs_names)
    return sources, expected_rows(originals)

def train_mixed(sources, batches, **options):
    batches.clear()
    model = make_model(PIANO, sources)
    model.train(max_epochs=2, accelerator='cpu', batch_size=24, **options)
    return np.vstack(batches).reshape(2, -1, batches[0].shape[1])

@pytest.mark.parametrize('shuffle', [True, False])
def test_mixed_epochs(mixed_sources, scheduled_blocks, batches, shuffle):
    sources, expected = mixed_sources
    epochs = train_mixed(sources, batches, shuffle=shuffle, drop_last=False)
    assert [len(batch) for batch in batches] == [24, 24, 24, 24, 3] * 2
    blocks = [(16, 0), (16, 1), (16, 2), (32, 0), (32, 1)]
    for i, rows in enumerate(epochs):
        if shuffle:
            observed = scheduled_blocks[i * 5:(i + 1) * 5]
            assert sorted((width, index) for width, index, _ in observed) == blocks
            positions = {dose: j for j, dose in enumerate(rows[:, -1])}
            for _, _, doses in observed:
                block = [positions[dose] for dose in doses]
                assert np.all(np.diff(block) % len(rows) == 1)
            individual = np.isin(rows[:, -1], expected[39:64, -1])
            assert np.count_nonzero(individual & ~np.roll(individual, 1)) > 1
            # Dose identifies each cell independently of the physical order.
            np.testing.assert_array_equal(rows[rows[:, -1].argsort()], expected[expected[:, -1].argsort()])
        else:
            assert not scheduled_blocks
            np.testing.assert_array_equal(rows, expected)
    if shuffle:
        assert not np.array_equal(epochs[0], epochs[1])
        np.testing.assert_array_equal(train_mixed(sources, batches, shuffle=True, drop_last=False), epochs)

def test_mixed_drop_last(mixed_sources, scheduled_blocks, batches):
    sources, expected = mixed_sources
    epochs = train_mixed(sources, batches, drop_last=True)
    assert scheduled_blocks
    assert [len(batch) for batch in batches] == [24] * 8
    by_dose = {row[-1]: row for row in expected}
    for rows in epochs:
        assert len(np.unique(rows[:, -1])) == 96
        np.testing.assert_array_equal(rows, np.vstack([by_dose[dose] for dose in rows[:, -1]]))

def test_inference_delegates_to_source_loader(tmp_path, monkeypatch):
    data = make_store(77, 1, ['a', 'b'])
    anntile.write(data[:, ::-1].copy(), tmp_path / 'query', cell_order='shuffle')
    source = anntile.open(tmp_path / 'query', mode='backed')
    model = make_model(PIANO, data, memory_mode='CPU')
    expected = model.get_latent_representation(data, batch_size=32)
    counts = model.get_counterfactuals(data, covariates=None, batch_size=32)
    mapped = []
    original = anntile.AnnTileLoader.map_batches

    def record(loader, predict, **kwargs):
        mapped.append(loader)
        return original(loader, predict, **kwargs)

    monkeypatch.setattr(anntile.AnnTileLoader, 'map_batches', record)
    read = source.X.read
    selected = []

    def record_read(cells, genes):
        selected.extend(cells)
        return read(cells, genes)

    monkeypatch.setattr(source.X, 'read', record_read)
    rows = [76, 2, 76, 0]
    actual = model.get_latent_representation(source, rows, batch_size=32, memory_mode='backed')
    assert selected == rows
    model.get_latent_representation(source, batch_size=32, memory_mode='backed')
    reconstructed = model.get_counterfactuals(source, covariates=None, batch_size=32, memory_mode='backed')
    np.testing.assert_allclose(actual, expected[rows], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(reconstructed, counts, rtol=1e-5, atol=1e-6)
    assert len(mapped) == 2
    for loader in mapped:
        with pytest.raises(RuntimeError, match='closed'):
            iter(loader)
    observed = []
    predict = model.module.get_batch_latent_representation

    def record_batch(batch, **kwargs):
        observed.append(batch[:, :data.n_vars].cpu().numpy().copy())
        return predict(batch, **kwargs)

    monkeypatch.setattr(model.module, 'get_batch_latent_representation', record_batch)
    for size, draws in [(32, 2), (13, 0)]:
        observed.clear()
        model.get_latent_representation(source, batch_size=size, mc_samples=draws, memory_mode='backed',
                                        traversal='logical' if draws else 'auto')
        assert [len(batch) for batch in observed] == [size] * (len(data) // size) + [len(data) % size]
        np.testing.assert_array_equal(np.vstack(observed), data.X.toarray())
    assert len(mapped) == 2

@pytest.mark.parametrize('options', [dict(shuffle=True, seed=42), dict(drop_last=True)])
def test_etude_respects_external_loader(tmp_path, options):
    data = make_store(77, 1, ['a', 'b'])
    anntile.write(data, tmp_path / 'query')
    module = make_model(PIANO, data, memory_mode='CPU').module
    with anntile.AnnTileLoader(tmp_path / 'query', batch_size=32, device='cpu', mode='backed',
                               output='joined', **options) as loader:
        expected = module.get_latent_representation(iter(loader))
        loader.set_epoch(0)
        np.testing.assert_array_equal(module.get_latent_representation(loader), expected)

def test_map_training_stores(tmp_path, monkeypatch):
    originals = [make_store(39, 1, ['a', 'b']), make_store(35, 2, ['b', 'c'])]
    first, second = tmp_path / 'first', tmp_path / 'second'
    anntile.write(originals[0], first, cell_order='shuffle')
    anntile.write(originals[1][:, ::-1].copy(), second, cell_order='shuffle')
    tiles = [anntile.open(first), anntile.open(second)[:, ::-1]]
    model = make_model(PIANO, tiles, memory_mode='CPU')
    reference = make_model(PIANO, originals, memory_mode='CPU')
    reference.module.load_state_dict(model.module.state_dict())
    calls = []
    original = anntile.AnnTileLoader.map_batches

    def record(loader, predict, **kwargs):
        calls.append(loader)
        return original(loader, predict, **kwargs)

    monkeypatch.setattr(anntile.AnnTileLoader, 'map_batches', record)
    np.testing.assert_allclose(model.get_latent_representation(batch_size=32),
                               reference.get_latent_representation(batch_size=32), rtol=1e-5, atol=1e-6)
    rows = [73, 38, 39, 0, 39]
    actual = model.get_latent_representation(indices=rows, batch_size=32)
    expected = reference.get_latent_representation(indices=rows, batch_size=32)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(model.get_counterfactuals(batch_size=32), reference.get_counterfactuals(batch_size=32),
                               rtol=1e-5, atol=1e-6)
    assert len(calls) == 2
    model.get_latent_representation(batch_size=32, mc_samples=2)
    np.testing.assert_allclose(model.get_latent_representation(batch_size=13),
                               reference.get_latent_representation(batch_size=13), rtol=1e-5, atol=1e-6)
    mixed = make_model(PIANO, [tiles[0], originals[1]], memory_mode='CPU')
    mixed.get_latent_representation(batch_size=32)
    assert len(calls) == 4

def test_auto_traversal_for_draws_and_mixed_sources(stores, monkeypatch):
    import torch

    originals, tiles = stores
    calls = []
    original = anntile.AnnTileLoader.map_batches

    def record(loader, predict, **kwargs):
        calls.append(loader)
        return original(loader, predict, **kwargs)

    monkeypatch.setattr(anntile.AnnTileLoader, 'map_batches', record)
    for sources in (tiles, [originals[0], tiles[1]], [tiles[0], originals[1]]):
        model = make_model(PIANO, sources, memory_mode='CPU')
        for method in (model.get_latent_representation, model.get_counterfactuals):
            calls.clear()
            torch.manual_seed(11)
            first = method(batch_size=32, mc_samples=2)
            torch.manual_seed(11)
            np.testing.assert_array_equal(first, method(batch_size=32, mc_samples=2))
            torch.manual_seed(12)
            assert not np.array_equal(first, method(batch_size=32, mc_samples=2))
            logical = method(batch_size=32, traversal='Logical')
            assert len(calls) == 3
            np.testing.assert_allclose(logical, method(batch_size=32, traversal='AUTO'), rtol=1e-5, atol=1e-6)
            with pytest.raises(ValueError, match='traversal.*unknown'):
                method(traversal='unknown')

def test_selected_batches_follow_store_preference(tmp_path, monkeypatch):
    data = make_store(155, 5, ['a', 'b'])
    anntile.write(data, tmp_path / 'query', cell_order='shuffle', seed=9)
    source = anntile.open(tmp_path / 'query', mode='backed')
    model = make_model(PIANO, data, memory_mode='CPU')
    read = source.X.read
    seen = []

    def record(cells, genes):
        seen.extend(cells)
        return read(cells, genes)

    monkeypatch.setattr(source.X, 'read', record)
    rows = np.r_[np.arange(120)[::-1], 2, 2, 150]
    for traversal in ('auto', 'logical'):
        seen.clear()
        y = model.get_latent_representation(source, rows, batch_size=32, traversal=traversal)
        np.testing.assert_allclose(y, model.get_latent_representation(data, rows, batch_size=32), atol=1e-6)
        np.testing.assert_array_equal(np.sort(seen), np.sort(rows))
        if traversal == 'logical':
            np.testing.assert_array_equal(seen, rows)
        else:
            assert not np.array_equal(seen, rows)
            order = source.X.preferred_read_order(rows)
            np.testing.assert_array_equal(seen, rows[order])
            control = model.get_latent_representation(source, rows[order], batch_size=32, traversal="logical")
            np.testing.assert_array_equal(y[order], control)

    mask = np.arange(len(data)) % 2 == 0
    actual = model.get_latent_representation(source, mask, batch_size=32)
    np.testing.assert_allclose(actual, model.get_latent_representation(data, mask, batch_size=32), atol=1e-6)
    monkeypatch.setattr(source.X, "preferred_read_order", lambda selected: np.zeros(len(selected), dtype=int))
    with pytest.raises(ValueError, match="permutation"):
        model.get_latent_representation(source, rows, batch_size=32)

def test_counterfactual_selected_reads(tmp_path, monkeypatch):
    data = make_store(155, 5, ['a', 'b'])
    anntile.write(data, tmp_path / 'query', cell_order='shuffle', seed=9)
    source = anntile.open(tmp_path / 'query', mode='backed')
    model = make_model(PIANO, data, memory_mode='CPU')
    mask = np.arange(len(data)) % 2 == 0
    read = source.X.read
    seen = []

    def record(cells, genes):
        seen.extend(cells)
        return read(cells, genes)

    monkeypatch.setattr(source.X, 'read', record)
    actual = model.get_counterfactuals(source, indices=mask, batch_size=32)
    np.testing.assert_array_equal(np.sort(seen), np.flatnonzero(mask))
    expected = model.get_counterfactuals(data)[mask]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    draws = model.get_counterfactuals(source, indices=[3, 3], mc_samples=1)
    assert not np.array_equal(draws[0], draws[1])

@pytest.mark.parametrize('drop_last', [False, True])
def test_pooled_shuffled_stores(tmp_path, used_loaders, batches, drop_last):
    originals = [make_store(75, 1, ['a', 'b']), make_store(57, 2, ['b', 'c'])]
    tiles = []
    for i, data in enumerate(originals):
        path = tmp_path / str(i)
        anntile.write(data, path, cell_order='shuffle', seed=i)
        tiles.append(anntile.open(path, mode='backed'))
    model = make_model(PIANO, tiles, memory_mode='CPU')
    model.train(max_epochs=2, accelerator='cpu', batch_size=64, drop_last=drop_last)
    assert len(used_loaders) == 2
    expected = expected_rows(originals)
    by_dose = {row[-1]: row for row in expected}
    size = 128 if drop_last else len(expected)
    epochs = np.vstack(batches).reshape(2, size, -1)
    for epoch in epochs:
        assert len(np.unique(epoch[:, -1])) == size
        np.testing.assert_array_equal(epoch, np.vstack([by_dose[dose] for dose in epoch[:, -1]]))
    assert not np.array_equal(epochs[0], epochs[1])
    if drop_last:
        assert set(epochs[0, :, -1]) != set(epochs[1, :, -1])

@pytest.mark.parametrize('mode', ['CPU', 'SparseCPU'])
def test_mixed_compact_transfer(mode, tmp_path, monkeypatch, batches):
    import torch
    from piano.core import multi_source
    from piano.utils.data import StoredBatch, batch_on_device

    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    originals = [make_store(65, 1, ['a', 'b']), make_store(67, 2, ['b', 'c'])]
    originals[0].X[0, 0] = 65535
    path = tmp_path / 'shuffled'
    anntile.write(originals[1], path, cell_order='shuffle', seed=9)
    sent = []

    def record(batch, device):
        if isinstance(batch, StoredBatch):
            assert batch.counts.dtype == torch.int16
            sent.append(len(batch.counts))
        return batch_on_device(batch, device)

    monkeypatch.setattr(multi_source, 'batch_on_device', record, raising=False)
    sources = [originals[0], anntile.open(path, mode='backed')]
    model = make_model(PIANO, sources, memory_mode=mode)
    model.train(max_epochs=1, accelerator='gpu', drop_last=False, batch_size=64)
    assert sum(sent) == len(originals[0])
    actual = np.vstack(batches)
    expected = expected_rows(originals)
    np.testing.assert_array_equal(actual[actual[:, -1].argsort()], expected[expected[:, -1].argsort()])
