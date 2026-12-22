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

import pytest
import torch
from torch.utils.data import DataLoader

from piano.core.loaders import make_loader

CPU = dict(memory_mode='CPU', device='cpu', num_workers=0)

@pytest.mark.parametrize('drop_last, expected', [(False, [0, 1, 4]), (True, [0, 1])])
def test_epoch_size_counts_only_the_stratified_cells_delivered(drop_last, expected):
    cells = torch.arange(5)
    cells.class_indices = [torch.tensor([0, 1, 2, 3]), torch.tensor([4])]
    loader, n_cells = make_loader(cells, batch_size=2, samples_per_class=2, drop_last=drop_last, **CPU)
    assert n_cells == len(expected)
    assert torch.cat(list(loader)).tolist() == expected

@pytest.mark.parametrize('shuffle', [True, False])
def test_exact_subset_matches_torch_batch_order_across_epochs(shuffle):
    cells = torch.arange(8)
    cells.memory_mode = 'CPU'
    indices = [5, 1, 7, 3, 0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        reference = DataLoader(cells[indices], batch_size=2, shuffle=shuffle)
        expected = [batch.tolist() for _ in range(2) for batch in reference]
        state = torch.get_rng_state()

        torch.manual_seed(11)
        loader, n_cells = make_loader(cells, indices=indices, batch_size=2, shuffle=shuffle, exact=True, **CPU)
        assert n_cells == len(indices)
        assert [batch.tolist() for _ in range(2) for batch in loader] == expected
        assert torch.equal(torch.get_rng_state(), state)

@pytest.mark.parametrize('workers', [0, 1])
def test_multi_source_shuffle_matches_one_dataset(workers):
    from piano.utils.data import AnnDataset
    import anndata as ad
    import numpy as np

    counts = np.arange(51, dtype=np.float32).reshape(17, 3)
    parts = [AnnDataset(ad.AnnData(X=x), memory_mode='CPU') for x in (counts[:6], counts[6:])]
    reference = torch.from_numpy(counts)

    def sample(data):
        torch.manual_seed(10)
        loader, n = make_loader(data, batch_size=4, memory_mode='CPU', device='cpu', num_workers=workers,
                                shuffle=True, drop_last=False)
        batches = [batch.tolist() for _ in range(2) for batch in loader]
        return n, batches, torch.get_rng_state().tolist()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10)
        expected = []
        for _ in range(2):
            torch.empty((), dtype=torch.int64).random_()  # DataLoader iterator seed
            expected.extend(batch.tolist() for batch in reference[torch.randperm(17)].split(4))
        state = torch.get_rng_state().tolist()
        assert sample(parts) == (17, expected, state)
