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

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from piano.utils.data import SubsetAnnDataset, TensorBatchSampler, loader_dataset

def sampler_device(memory_mode):
    """Return the device where the dataset expects its indices."""
    return 'cuda' if memory_mode in ('GPU', 'SparseGPU') and torch.cuda.is_available() else 'cpu'

def make_loader(dataset, *, batch_size, memory_mode, device, num_workers, indices=None, shuffle=False,
                drop_last=False, samples_per_class=None, generator=None, worker_init_fn=None, exact=False,
                persistent_workers=False, pin_memory=False):
    """Return a loader with the number of cells it delivers in one pass, including any partial batch.

    The dataset reads an entire batch of indices in one call. The loader therefore does no batching itself.
    Exact scVI uses torch's global generator for the loader seed and RandomSampler seed in every epoch.
    """
    index_device = sampler_device(memory_mode)
    if indices is not None:
        dataset = SubsetAnnDataset(dataset, indices, device=index_device)
    if exact:
        if samples_per_class is not None or generator is not None or persistent_workers:
            raise ValueError("Exact scVI requires unstratified batches, the global generator and fresh workers")
        order = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
        sampler = BatchSampler(order, batch_size=batch_size, drop_last=drop_last)
        n_cells = len(dataset)
    else:
        sampler = TensorBatchSampler(dataset, batch_size=batch_size, device=index_device, shuffle=shuffle,
                                     drop_last=drop_last, samples_per_class=samples_per_class)
        n_cells = sampler.total_samples
    loader = DataLoader(loader_dataset(dataset, memory_mode, device), batch_size=None, sampler=sampler,
                        num_workers=num_workers, worker_init_fn=worker_init_fn, generator=generator,
                        persistent_workers=persistent_workers, pin_memory=pin_memory)
    return loader, len(sampler) * batch_size if drop_last else n_cells

@dataclass(frozen=True)
class PredictionBatches:
    """Explicitly delegate placement for a model call. External Etude loaders always use iteration order."""

    map_batches: Callable

def map_ordered(dataloader, predict, *, n_cells=None):
    """Copy each prediction before advancing. Grow only for iterators with unknown output size."""
    result = None
    used = 0
    for batch in dataloader:
        values = predict(batch)
        end = used + len(values)
        if result is None:
            capacity = end if n_cells is None else n_cells
            result = np.empty((capacity, *values.shape[1:]), dtype=values.dtype)
        elif end > len(result):
            # An iterator of unknown length may outgrow the buffer. Doubling capacity
            # avoids copying all prior predictions on every batch.
            result.resize((max(end, 2 * len(result)), *result.shape[1:]))
        result[used:end] = values
        used = end
    if result is None:
        raise ValueError("dataloader yielded 0 batches. Supply a dataloader that yields at least one batch.")
    if used != len(result):
        result.resize((used, *result.shape[1:]))
    return result
