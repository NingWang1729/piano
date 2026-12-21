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

from bisect import bisect_left, bisect_right
from contextlib import ExitStack, closing

import numpy as np
import torch

from piano.utils.data import batch_on_device, count_batches, sends_stored_counts

def source_rows(positions, boundaries):
    """Group global positions by source, keeping the destination of each requested occurrence."""
    # Source ends are exclusive. Group by source while keeping each destination
    # slot, including separate slots for repeated requests for the same cell.
    sources = np.searchsorted(boundaries[1:], positions, side='right')
    for i in np.unique(sources):
        where = np.flatnonzero(sources == i)
        yield i, where, positions[where] - boundaries[i]

# The sampler defines one cell order across inputs without joining their count matrices.
# The loader groups requests by source for I/O, then restores the sampled order within each batch.
# A tile reader advances in block order of first use, even when a batch uses only part of a block.
class MultiSourceSampler:
    """Keep one permutation entry per sampling unit. Expand only the current batch to cell indices."""

    def __init__(self, sizes, widths, rng, start, limit):
        self.start, self.limit = start, limit
        self.widths = np.asarray(widths, dtype=np.int64)
        self.rows = np.cumsum([0, *sizes], dtype=np.int64)
        self.shuffled = rng is not None
        if not self.shuffled:
            return
        # Each ordinary cell is one unit. A tile contributes one unit per block, rounding up
        # to include its short final block. rows counts cells and offsets counts units, both
        # in input order. Only the unit IDs are shuffled.
        counts = (np.asarray(sizes) + self.widths - 1) // self.widths
        self.offsets = np.cumsum([0, *counts], dtype=np.int64)
        n = self.offsets[-1]
        self.units = np.arange(n, dtype=np.int32 if n <= np.iinfo(np.int32).max else np.int64)
        rng.shuffle(self.units)
        # Cumulative cell boundaries locate a batch even when units have unequal widths.
        # Unit IDs count blocks, but the final edge counts cells. A schedule can
        # fit in 32-bit unit IDs while its cumulative cell count needs 64 bits.
        edge_dtype = np.int32 if self.rows[-1] <= np.iinfo(np.int32).max else np.int64
        self.edges = np.ones(n + 1, dtype=edge_dtype)
        self.edges[0] = 0
        # Fill the lengths in shuffled order, then turn them into boundaries in place.
        # For example, lengths [4, 1, 2] give edges [0, 4, 5, 7]. Position 5 starts unit
        # number three in this shuffle, even if it came from the first source.
        lengths = self.edges[1:]
        for i, width in enumerate(widths):
            if width > 1:
                lo, hi = self.offsets[i:i + 2]
                lengths[(self.units >= lo) & (self.units < hi)] = min(width, sizes[i])
                if sizes[i] % width:
                    lengths[self.units == hi - 1] = sizes[i] % width
        self.edges.cumsum(dtype=edge_dtype, out=self.edges)

    def batch(self, start, stop):
        """Translate positions in the rotated epoch to global cell indices."""
        # Without shuffling, positions already refer to rows in input order. Otherwise
        # undo the rotation, find the shuffled unit containing each position, then look
        # up its source by the original unit ID. Add the within-unit offset last.
        if not self.shuffled:
            return np.arange(start, stop)
        positions = (np.arange(start, stop) + self.start) % self.rows[-1]
        # Match the search keys to the edges so NumPy never widens the whole epoch for one batch.
        positions = positions.astype(self.edges.dtype, copy=False)
        index = np.searchsorted(self.edges, positions, side='right') - 1
        units = self.units[index]
        sources = np.searchsorted(self.offsets, units, side='right') - 1
        first = self.rows[sources] + (units - self.offsets[sources]) * self.widths[sources]
        return first + (positions - self.edges[index])

    def blocks(self, source):
        """Return local block IDs in first-use order, omitting any dropped whole blocks."""
        if not self.shuffled:
            cells = max(0, min(self.limit, self.rows[source + 1]) - self.rows[source])
            width = self.widths[source]
            return np.arange((cells + width - 1) // width)
        # The epoch covers [start, start + limit) in a circular list of cells. Include the
        # block containing start, but exclude a block beginning exactly at the stop position.
        # If the interval wraps, schedule the tail first and then the head.
        lo, hi = self.offsets[source:source + 2]
        first = bisect_right(self.edges, self.start) - 1
        stop = self.start + self.limit
        # Read a split starting unit only once even if its prefix ends the epoch.
        if stop > self.rows[-1]:
            end = min(first, bisect_left(self.edges, stop - self.rows[-1]))
            segments = (self.units[first:], self.units[:end])
        else:
            segments = (self.units[first:bisect_left(self.edges, stop)],)
        return np.concatenate([ids[(ids >= lo) & (ids < hi)] for ids in segments]) - int(lo)

def _block_rows(reader, held, width, rows):
    """Keep split blocks until both sides of a minibatch or epoch boundary have been consumed."""
    # rows are local to this source and already in minibatch order. Split at a new block
    # or a gap within one block. With width 4, [6, 7, 4, 5] needs two slices of block 1
    # because rotation put the end of that block before its beginning.
    ids = rows // width
    cuts = np.flatnonzero((np.diff(ids) != 0) | (np.diff(rows) != 1)) + 1
    pieces = []
    start = 0
    for stop in np.append(cuts, len(rows)):
        block_id = ids[start]
        # blocks() schedules each block once, in first-use order. Advancing the reader
        # for a block we already hold would consume the next block instead.
        if block_id not in held:
            block = next(reader)
            held[block_id] = block, len(block)
        block, remaining = held.pop(block_id)
        offset = rows[start] % width
        size = stop - start
        pieces.append(block[offset:offset + size])
        # Count actual rows, including in a short final block. Keep the whole block so
        # the next slice can start anywhere. The epoch discards any dropped rows.
        if remaining > size:
            held[block_id] = block, remaining - size
        start = stop
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

class MultiSourceLoader:
    """Assemble one minibatch at a time using each source's own reader."""

    def __init__(self, parts, tiles, run, seed):
        self.parts = parts
        self.tiles = tiles
        self.device = run.device
        self.compact = sends_stored_counts(run.config.data.memory_mode, run.device)
        self.batch_size = run.config.training.batch_size
        self.drop_last = run.config.data.drop_last
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.sizes = [len(part) for part in parts]
        self.widths = [tiles[i].cell_block if i in tiles else 1 for i in range(len(parts))]
        self.boundaries = np.cumsum([0, *self.sizes])
        self._epoch = None

    def __len__(self):
        return count_batches(self.boundaries[-1], self.batch_size, self.drop_last)

    def close(self):
        """Release outstanding reads before their datasets close, including on early exit."""
        if self._epoch is not None:
            self._epoch.close()

    def __iter__(self):
        self.close()
        self._epoch = self._batches()
        return self._epoch

    def _batches(self):
        # Apply drop_last once across all inputs. A short block from one store
        # can share a minibatch with cells from the next sampling unit.
        size = self.boundaries[-1]
        limit = min(size, len(self) * self.batch_size)
        # Rotate before dropping so every cell has the same chance of omission.
        start = 0 if self.rng is None else self.rng.integers(size)
        sampler = MultiSourceSampler(self.sizes, self.widths, self.rng, start, limit)
        # Readers belong to one epoch. Closing a partially consumed iterator also
        # closes its readers before the next shuffle starts a different schedule.
        with ExitStack() as epoch:
            readers = {}
            for i, tile in self.tiles.items():
                # Read roughly a minibatch of whole blocks at a time, at least one.
                # Each reader has a separate cache because block IDs are local to a store.
                width = max(1, self.batch_size // tile.cell_block)
                blocks = tile.iter_blocks(sampler.blocks(i), blocks_per_read=width, output='joined')
                readers[i] = epoch.enter_context(closing(blocks)), {}
            for start in range(0, limit, self.batch_size):
                order = sampler.batch(start, min(start + self.batch_size, limit))
                yield self._batch(order, readers)

    def _batch(self, order, readers):
        """Restore global positions after fetching each source's rows together."""
        result = None
        for i, where, local in source_rows(order, self.boundaries):
            if i in readers:
                reader, held = readers[i]
                piece = _block_rows(reader, held, self.widths[i], local)
            else:
                part = self.parts[i]
                rows = torch.from_numpy(local).to(part.aug_data.device, non_blocking=True)
                # Keep counts compact during transfer. The device conversion below
                # restores unsigned values before joining them with floating-point covariates.
                piece = part.stored_batch(rows) if self.compact else part[rows]
            piece = batch_on_device(piece, self.device)
            if len(where) == len(order):
                return piece
            if result is None:
                result = piece.new_empty((len(order), piece.shape[1]))
            # The source groups partition the batch slots. Writing each group at its
            # original positions fills every row once without a second batch for sorting.
            result.index_copy_(0, torch.from_numpy(where).to(self.device, non_blocking=True), piece)
        return result
