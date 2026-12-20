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

from contextlib import ExitStack, closing

import numpy as np
import torch

from piano.utils.data import count_batches

# The sampler defines one cell order across inputs without joining their count matrices.
# The loader groups requests by source for I/O, then restores the sampled order within each batch.
# A tile reader advances in block order of first use, even when a batch uses only part of a block.
class MultiSourceSampler:
    """Shuffle cells and physical blocks together, with one short unit per incomplete store."""

    def __init__(self, sizes, widths):
        self.size = sum(sizes)
        units = []
        for size, width in zip(sizes, widths, strict=True):
            # Round up to include the last block, then count only its real cells.
            # Ordinary inputs use width one, so each cell can shuffle independently.
            lengths = np.full((size + width - 1) // width, width, dtype=np.int64)
            if size % width:
                lengths[-1] = size % width
            units.append(lengths)
        self.lengths = np.concatenate(units)
        # Subtract each length from its cumulative end to get the first global row of that unit.
        self.starts = self.lengths.cumsum() - self.lengths

    def order(self, rng, start):
        """Return global cell indices, rotating by a uniform cell offset before dropping the remainder."""
        units = rng.permutation(len(self.lengths))
        sizes = self.lengths[units]
        # Translate each unit's new positions back to consecutive rows in the original source.
        # A block that starts at row 8 and lands at position 3 adds 5 to every
        # position it occupies. Repeating this shift preserves order inside the block.
        offsets = self.starts[units] - (sizes.cumsum() - sizes)
        rows = np.arange(self.size) + np.repeat(offsets, sizes)
        return np.roll(rows, -start)

def _scheduled_batches(dataset, positions, rows, batch_size):
    """Yield a tile source's contribution to each batch that uses it, in planned order."""
    # positions lists slots in the combined epoch. rows lists the corresponding
    # cells within this store. For batch size 4 and block width 4, positions [3, 4]
    # and rows [6, 7] use the same block in two different minibatches.
    width = dataset.cell_block
    ids = rows // width
    # A rotation can split the first block across the beginning and end of the epoch.
    _, first = np.unique(ids, return_index=True)
    # unique returns IDs in numeric order. Sort their first positions instead
    # so next(reads) always delivers the next unseen block in the shuffled order.
    schedule = ids[np.sort(first)]
    batches = positions // batch_size
    # Each piece must fit one minibatch and one block and use consecutive rows.
    # diff marks the row before a break, so adding one gives the next slice start.
    cuts = np.flatnonzero((np.diff(batches) != 0) | (np.diff(ids) != 0) | (np.diff(rows) != 1)) + 1
    # Group roughly one batch of blocks per read. Even a batch smaller than one
    # block needs a full decode. Closing the generator releases pending reads on early exit.
    reads = dataset.iter_blocks(schedule, blocks_per_read=max(1, batch_size // width))
    with closing(reads):
        pieces = []
        held = {}
        start = 0
        for stop in np.append(cuts, len(rows)):
            block_id = ids[start]
            # A batch boundary can split a block. Reuse the saved decode on the next
            # visit so the reader stays aligned with the first-use schedule.
            if block_id not in held:
                counts, covariates = next(reads)
                block = counts if covariates is None else torch.hstack((counts, covariates))
                held[block_id] = block, len(block)
            block, remaining = held.pop(block_id)
            offset = rows[start] % width
            size = stop - start
            pieces.append(block[offset:offset + size])
            # Track the count still unused, not a cursor. Rotation can request a suffix
            # first and return to the prefix at the end of the epoch.
            if remaining > size:
                held[block_id] = block, remaining - size
            # Only yield when this source has supplied its last piece for the batch.
            # The caller skips this reader entirely for batches that omit the source.
            if stop == len(rows) or batches[stop] != batches[start]:
                yield pieces[0] if len(pieces) == 1 else torch.cat(pieces)
                pieces = []
            start = stop

class MultiSourceLoader:
    """Assemble one minibatch at a time using each source's own reader."""

    def __init__(self, parts, tiles, run, seed):
        self.parts = parts
        self.tiles = tiles
        self.device = run.device
        self.batch_size = run.config.training.batch_size
        self.drop_last = run.config.data.drop_last
        self.rng = None if seed is None else np.random.default_rng(seed)
        sizes = [len(part) for part in parts]
        widths = [tiles[i].cell_block if i in tiles else 1 for i in range(len(parts))]
        self.sampler = MultiSourceSampler(sizes, widths)
        self.boundaries = np.cumsum([0, *sizes])
        self._epoch = None

    def __len__(self):
        return count_batches(self.sampler.size, self.batch_size, self.drop_last)

    def close(self):
        """Release outstanding reads before their datasets close, including on early exit."""
        if self._epoch is not None:
            self._epoch.close()

    def __iter__(self):
        self.close()
        size = self.sampler.size
        if self.rng is None:
            order = np.arange(size)
        else:
            # Every cell has the same chance of landing in a dropped tail, regardless of unit size.
            order = self.sampler.order(self.rng, self.rng.integers(size))
        self._epoch = self._batches(order[:len(self) * self.batch_size])
        return self._epoch

    def _batches(self, order):
        # Each boundary is an exclusive end. A row exactly at that end
        # belongs to the next nonempty source.
        sources = np.searchsorted(self.boundaries[1:], order, side='right')
        # Readers belong to one epoch. Closing a partially consumed iterator also
        # closes its readers before the next shuffle starts a different schedule.
        with ExitStack() as epoch:
            readers = {}
            for i, tile in self.tiles.items():
                # Keep the global slots to identify batch boundaries. Subtract this
                # source's first global row to address cells within its own store.
                positions = np.flatnonzero(sources == i)
                rows = order[positions] - self.boundaries[i]
                batches = _scheduled_batches(tile, positions, rows, self.batch_size)
                readers[i] = epoch.enter_context(closing(batches))
            for start in range(0, len(order), self.batch_size):
                batch = slice(start, start + self.batch_size)
                yield self._batch(order[batch], sources[batch], readers)

    def _batch(self, order, sources, readers):
        """Restore global positions after fetching each source's rows together."""
        pieces, positions = [], []
        for i in np.unique(sources):
            where = np.flatnonzero(sources == i)
            if i in readers:
                piece = next(readers[i])
            else:
                part = self.parts[i]
                rows = torch.as_tensor(order[where] - self.boundaries[i], device=part.aug_data.device)
                piece = part[rows]
            pieces.append(piece.to(self.device))
            positions.append(where)
        if len(pieces) == 1:
            return pieces[0]
        # Grouping B, A, A by source gives positions [1, 2, 0]. Sorting
        # the positions returns the indices that undo the grouping for every column.
        restore = torch.as_tensor(np.argsort(np.concatenate(positions)), device=self.device)
        return torch.cat(pieces)[restore]
