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

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

from piano.core.loaders import make_loader

N_CELLS = (6, 5)  # Two datasets, so global index 6 is the first cell of the second dataset
N_GENES = 7
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
MEMORY_MODES = ['CPU', 'SparseCPU', pytest.param('GPU', marks=GPU), pytest.param('SparseGPU', marks=GPU)]


def make_adata(n_cells, seed):
    rng = np.random.default_rng(seed)
    X = rng.poisson(2.0, size=(n_cells, N_GENES)).astype(np.float32)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells), categories=['a', 'b'])},
                       index=[f'cell_{seed}_{i}' for i in range(n_cells)])
    adata = ad.AnnData(X=X, obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata

@pytest.mark.parametrize('memory_mode', MEMORY_MODES)
@pytest.mark.parametrize('indices', [[2], [6], [10], [7, 1, 10, 3, 7]])
def test_requested_rows_keep_their_order(memory_mode, indices):
    from piano.core.training_data import make_dataset
    from piano.core.config import build_config
    from piano.core.training_data import encode_covariates
    from piano.utils.covariates import encode_categorical_covariates
    from settings_helpers import config_arguments

    adatas = [make_adata(n, seed) for seed, n in enumerate(N_CELLS)]
    config, _ = build_config(sum(N_CELLS), **config_arguments(memory_mode=memory_mode, categorical_covariate_keys=['batch']))
    encodings = encode_covariates(adatas, config, encode_categorical_covariates)
    parts = [make_dataset(a, memory_mode, config, encodings, None) for a in adatas]
    loader, n = make_loader(parts, indices=indices, batch_size=3, memory_mode=memory_mode,
                            device='cuda' if 'GPU' in memory_mode else 'cpu', num_workers=0)
    assert n == len(indices)
    batch = torch.cat(list(loader))
    expected = np.vstack([np.column_stack((a.X, np.eye(2)[a.obs['batch'].cat.codes])) for a in adatas])
    np.testing.assert_array_equal(batch.cpu().numpy(), expected[indices])
