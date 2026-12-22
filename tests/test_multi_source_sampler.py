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

from piano.core.multi_source import MultiSourceSampler

def test_every_cell_can_land_in_the_remainder():
    # Three cells, two blocks of four plus a tail, then one short block.
    omitted = np.zeros(15, dtype=int)
    for start in range(15):
        sampler = MultiSourceSampler([3, 10, 2], [1, 4, 8], np.random.default_rng(0), start, 15)
        order = sampler.batch(0, 15)
        np.testing.assert_array_equal(np.sort(order), np.arange(15))
        omitted[order[12:]] += 1

    np.testing.assert_array_equal(omitted, np.full(15, 3))

def test_shuffle_mixes_individual_cells_with_whole_blocks():
    rng = np.random.default_rng(1)
    first_cells = set()
    interleaved = False
    for _ in range(12):
        sampler = MultiSourceSampler([3, 10, 2], [1, 4, 8], rng, 0, 15)
        order = sampler.batch(0, 15)
        first_cells.add(order[0])
        positions = np.argsort(order)
        for block in ([3, 4, 5, 6], [7, 8, 9, 10], [11, 12], [13, 14]):
            np.testing.assert_array_equal(np.diff(positions[block]), np.ones(len(block) - 1))
        interleaved |= np.count_nonzero((order < 3) & (np.roll(order, 1) >= 3)) > 1

    assert interleaved
    assert len(first_cells) > 1

@pytest.mark.parametrize('limit', [5, 12, 19])
def test_batches_match_expanded_reference(limit):
    # A cell source between two tile stores, including a tail and a block bigger than the minibatch.
    sizes, widths = [10, 5, 4], [4, 1, 8]
    units = [range(4), range(4, 8), range(8, 10), *[[i] for i in range(10, 15)], range(15, 19)]
    rng, reference = np.random.default_rng(8), np.random.default_rng(8)
    for start in range(19):
        order = reference.permutation(len(units))
        rows = np.concatenate([units[i] for i in order])
        expected = np.roll(rows, -start)[:limit]
        sampler = MultiSourceSampler(sizes, widths, rng, start, limit)
        actual = np.concatenate([sampler.batch(i, min(i + 3, limit)) for i in range(0, limit, 3)])
        np.testing.assert_array_equal(actual, expected)
        # Only the retained blocks, once each, in first-use order.
        ids = list(dict.fromkeys(expected[expected < 10] // 4))
        np.testing.assert_array_equal(sampler.blocks(0), ids)
        np.testing.assert_array_equal(sampler.blocks(2), [0] if np.any(expected >= 15) else [])

@pytest.mark.parametrize('size', [2**31 - 1, 2**31, 2**31 + 1])
def test_large_row_offsets_with_few_units(size):
    # Exercise the signed 32-bit boundary without allocating billions of rows.
    sampler = MultiSourceSampler([size], [2**30], np.random.default_rng(7), size - 1, size)
    assert sampler.edges[-1] == size
    assert sampler.edges.itemsize == (4 if size < 2**31 else 8)
    last = int(sampler.units[-1])
    expected = min(size, (last + 1) * 2**30) - 1
    assert sampler.batch(0, 1)[0] == expected
    np.testing.assert_array_equal(sampler.blocks(0), np.roll(sampler.units, 1))

def test_single_short_block_with_large_width():
    sampler = MultiSourceSampler([3], [2**31], np.random.default_rng(1), 0, 3)
    np.testing.assert_array_equal(sampler.batch(0, 3), [0, 1, 2])
