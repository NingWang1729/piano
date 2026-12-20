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

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from piano.core.config import build_config
from piano.core.training_data import encode_covariates, make_dataset
from piano.utils.covariates import encode_categorical_covariates
from settings_helpers import config_arguments


class IndexedCounts:
    """Record reads in the coordinates of a view whose cells and genes have already been reordered."""
    shape = (4, 3)
    dtype = np.dtype('uint16')

    def __init__(self):
        self.reads = []

    def read(self, cells, genes):
        self.reads.append((list(cells), list(genes)))
        counts = np.array([[5, 9, 0], [7, 8, 4], [0, 6, 65535], [3, 2, 1]], dtype=self.dtype)
        return csr_matrix(counts[cells, :][:, genes])


def indexed_view():
    obs = pd.DataFrame({'batch': ['b', 'a', 'a', 'b'], 'age': [10, 20, 30, 40]}, index=['c5', 'c1', 'c4', 'c2'])
    var = pd.DataFrame(index=['g3', 'extra', 'g1'])
    return SimpleNamespace(X=IndexedCounts(), obs=obs, var=var, obs_names=obs.index, var_names=var.index,
                           n_obs=len(obs), n_vars=len(var), shape=(len(obs), len(var)), is_view=True)


def backed_dataset(view, genes, stratify_column=None):
    settings = config_arguments(memory_mode='backed', categorical_covariate_keys=['batch'],
                                continuous_covariate_keys=['age'])
    config = build_config(view.n_obs, **settings)[0]
    training = ad.AnnData(obs=view.obs.copy(), var=pd.DataFrame(index=genes))
    encodings = encode_covariates([training], config, encode_categorical_covariates)
    return make_dataset(view, 'backed', config, encodings, stratify_column)


def test_indexed_batch_reads_only_requested_cells_and_training_genes():
    view = indexed_view()
    dataset = backed_dataset(view, ['g1', 'g3'], 'batch')
    assert len(dataset) == 4
    assert view.X.reads == []

    batch = dataset[torch.tensor([2, 0, 2])]
    assert view.X.reads == [([2, 0, 2], [2, 0])]
    # Training genes, one-hot batch (a, b), age
    expected = torch.tensor([[65535, 0, 1, 0, 30], [0, 5, 0, 1, 10], [65535, 0, 1, 0, 30]], dtype=torch.float32)
    torch.testing.assert_close(batch, expected, rtol=0, atol=0)


def test_indexed_query_missing_training_gene_fails_before_reading_counts():
    view = indexed_view()
    with pytest.raises(ValueError):
        backed_dataset(view, ['g1', 'missing'])
    assert view.X.reads == []
