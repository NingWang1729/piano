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

from piano._warnings import warn
from piano.core.multi_source import MultiSourceLoader
from piano.core.training_data import parts_with_indexed_sources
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

def _tile_sources(parts, shuffle, tile_type):
    """Ask AnnTile which inputs can be read as blocks in the requested order."""
    stores, widths = {}, set()
    for i, part in enumerate(parts):
        if not hasattr(part, 'source'):
            continue
        source = part.source
        if not isinstance(source, tile_type) or not hasattr(source, 'block_size'):
            warn(f'Using indexed reads for source {i} because it does not provide AnnTile block reads')
            continue
        # A block preserves adjacency. Ask the store whether that adjacency is
        # compatible with shuffled sampling or with the requested public row order.
        width = source.block_size(shuffle=shuffle)
        if width is None:
            order = 'random cell sampling' if shuffle else 'source order'
            warn(f'Using indexed reads for source {i} because its blocks cannot preserve {order}')
            continue
        if not np.array_equal(part.columns, np.arange(source.n_vars)):
            # The block reader bypasses the indexed column lookup. Give it the same
            # gene order through a view so both readers feed identical model columns.
            source = source[:, part.columns]
        stores[i] = source
        widths.add(width)
    return stores, widths

# Draw a nonnegative signed 32-bit seed when the user leaves the shuffle order unseeded.
_SHUFFLE_SEED_LIMIT = 2**31

def tile_loader(run, resources):
    """Build the joined loader for compatible whole stores, or leave sampling to PIANO."""
    parts = parts_with_indexed_sources(run.dataset)
    if not parts:
        return None
    try:
        from anntile import AnnTile, AnnTileDataset, AnnTileLoader
    except ModuleNotFoundError as error:
        if error.name != 'anntile':
            raise
        warn('Using indexed reads because AnnTileLoader is unavailable')
        return None

    data, training = run.config.data, run.config.training
    if data.samples_per_class is not None or data.num_workers not in (0, 'auto'):
        warn('Using indexed reads because stratified sampling or explicit workers require individual cells')
        return None
    stores, widths = _tile_sources(parts, data.shuffle, AnnTile)
    if not stores:
        return None
    mode = data.memory_mode.removeprefix('Sparse').lower()
    seed = training.random_seed if data.shuffle else None
    if data.shuffle and seed is None:
        seed = torch.randint(_SHUFFLE_SEED_LIMIT, ()).item()

    # A single native loader needs a common block width that divides the batch.
    # For shuffled multi-store runs, let PIANO interleave blocks across stores.
    if (len(stores) == len(parts) and len(widths) == 1 and not training.batch_size % next(iter(widths))
            and (len(parts) == 1 or not data.shuffle)):
        covariates = [part.aug_data for part in parts] if parts[0].aug_data.shape[1] else None
        loader = AnnTileLoader(
            list(stores.values()), batch_size=training.batch_size, mode=mode, device=run.device,
            covariates=covariates, output='joined', shuffle=data.shuffle, drop_last=data.drop_last, seed=seed,
        )
        return resources.enter_context(loader)

    tiles = {}
    for i, store in stores.items():
        cov = parts[i].aug_data
        dataset = AnnTileDataset(store, mode=mode, device=run.device, covariates=cov if cov.shape[1] else None)
        tiles[i] = resources.enter_context(dataset)
    loader = MultiSourceLoader(parts, tiles, run, seed)
    # ExitStack unwinds in reverse order. Stop outstanding reads before closing
    # the datasets that own their buffers.
    resources.callback(loader.close)
    return loader

@dataclass(frozen=True)
class PredictionBatches:
    """Explicitly delegate placement for a model call. External Etude loaders always use iteration order."""

    map_batches: Callable

def map_ordered(dataloader, predict, *, n_cells=None, out=None, order=None):
    """Copy each prediction before advancing. Grow only for iterators with unknown output size."""
    result = out
    used = 0
    for batch in dataloader:
        values = predict(batch)
        end = used + len(values)
        if out is not None and (end > len(out) or values.shape[1:] != out.shape[1:] or values.dtype != out.dtype):
            raise ValueError("prediction does not fit its destination")
        if result is None:
            capacity = end if n_cells is None else n_cells
            result = np.empty((capacity, *values.shape[1:]), dtype=values.dtype)
        elif end > len(result):
            # An iterator of unknown length may outgrow the buffer. Doubling capacity
            # avoids copying all prior predictions on every batch.
            result.resize((max(end, 2 * len(result)), *result.shape[1:]))
        # A repeated observation still occupies a separate slot for each request.
        # order maps read positions back to request slots. For example, reading
        # the last request first means the first prediction goes to the last slot.
        destination = slice(used, end) if order is None else order[used:end]
        result[destination] = values
        used = end
    if result is None:
        raise ValueError("dataloader yielded 0 batches. Supply a dataloader that yields at least one batch.")
    if out is not None and used != len(out):
        raise ValueError("loader did not fill its destination")
    if used != len(result):
        result.resize((used, *result.shape[1:]))
    return result
