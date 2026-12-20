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

Data source metadata and PyTorch datasets.
"""

from typing import Protocol

import pandas as pd

from piano.utils.data import (
    AnnDataset, BackedAnnDataset, ConcatAnnDataset, SparseCPUAnnDataset, SparseGPUAnnDataset, TensorBatchSampler,
)

__all__ = [
    'DataSource', 'AnnDataset', 'BackedAnnDataset', 'ConcatAnnDataset', 'SparseCPUAnnDataset',
    'SparseGPUAnnDataset', 'TensorBatchSampler',
]

class DataSource(Protocol):
    """Metadata shared by AnnData and indexed count sources such as an open AnnTile.

    An indexed source also supplies X.shape and X.read(cells, genes). The reader returns sparse uint16
    counts in the requested order, including repeated positions. Positions are local to the supplied view.
    Keep the source open and its metadata unchanged for the lifetime of the model.
    """

    @property
    def obs(self) -> pd.DataFrame: ...

    @property
    def var(self) -> pd.DataFrame: ...

    @property
    def var_names(self) -> pd.Index: ...

    @property
    def n_obs(self) -> int: ...

    @property
    def n_vars(self) -> int: ...
