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

from piano.core.multi_source import MultiSourceSampler

def test_every_cell_can_land_in_the_remainder():
    # Three cells, two blocks of four plus a tail, then one short block.
    sampler = MultiSourceSampler([3, 10, 2], [1, 4, 8])
    omitted = np.zeros(15, dtype=int)
    for start in range(15):
        order = sampler.order(np.random.default_rng(0), start)
        np.testing.assert_array_equal(np.sort(order), np.arange(15))
        omitted[order[12:]] += 1

    np.testing.assert_array_equal(omitted, np.full(15, 3))

def test_shuffle_mixes_individual_cells_with_whole_blocks():
    sampler = MultiSourceSampler([3, 10, 2], [1, 4, 8])
    rng = np.random.default_rng(1)
    first_cells = set()
    interleaved = False
    for _ in range(12):
        order = sampler.order(rng, 0)
        first_cells.add(order[0])
        positions = np.argsort(order)
        for block in ([3, 4, 5, 6], [7, 8, 9, 10], [11, 12], [13, 14]):
            np.testing.assert_array_equal(np.diff(positions[block]), np.ones(len(block) - 1))
        interleaved |= np.count_nonzero((order < 3) & (np.roll(order, 1) >= 3)) > 1

    assert interleaved
    assert len(first_cells) > 1
