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


# Tests of what creating a model of piano.model.SCVI or piano.model.PIANO checks: the AnnDatas it takes. Small explicit
# settings, so each model builds in well under a second on the CPU.

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano
import piano.model
from piano import Composer

N_CELLS = 200
N_GENES = 30
SEED = 3
SMALL_NETWORK = {'n_hidden': 16, 'n_latent': 4, 'n_layers': 1}
CLASS_NAMES = ['SCVI', 'PIANO']


@pytest.fixture(autouse=True)
def restore_piano_seed():
    """Put piano.settings.seed back after each test, since the tests set it."""
    seed = piano.settings.seed
    yield
    piano.settings.seed = seed


def make_adata(n_cells=N_CELLS, seed=0):
    """Return a small AnnData with Poisson counts in X and a batch column."""
    rng = np.random.default_rng(seed)
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)),
                       obs=pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], n_cells))},
                                        index=[f'cell_{seed}_{i}' for i in range(n_cells)]))
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def make_model(class_name, adata=None, **kwargs):
    """Return a small, uncompiled model of the class, built on adata or on make_adata()."""
    piano.settings.seed = SEED
    kwargs = {'batch_key': 'batch', 'compile_model': False, **SMALL_NETWORK, **kwargs}
    return getattr(piano.model, class_name)(make_adata() if adata is None else adata, **kwargs)


# ---------------------------------------------------------------------------
# The AnnDatas: one AnnData, or a non-empty list or tuple of them
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('class_name', CLASS_NAMES)
@pytest.mark.parametrize('empty', [[], ()], ids=['list', 'tuple'])
def test_model_class_with_no_anndata_raises_value_error(class_name, empty):
    # A ValueError naming the fix, from the check the model classes share with the Composer
    with pytest.raises(ValueError, match='adata is empty: pass an AnnData or a non-empty list'):
        make_model(class_name, empty)


@pytest.mark.parametrize('empty', [[], ()], ids=['list', 'tuple'])
def test_composer_with_no_anndata_raises_value_error(tmp_path, empty):
    # The Composer and the model classes share one check
    with pytest.raises(ValueError, match='adata is empty: pass an AnnData or a non-empty list'):
        Composer(empty, memory_mode='CPU', outdir=str(tmp_path))


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_model_class_with_a_file_path_raises_type_error(class_name, tmp_path):
    # An entry that is not an AnnData is a TypeError naming how to read the file (it named the Composer before)
    with pytest.raises(TypeError, match='piano takes AnnData objects: read the file first'):
        make_model(class_name, [make_adata(), str(tmp_path / 'adata.h5ad')])


@pytest.mark.parametrize('class_name', CLASS_NAMES)
def test_model_class_takes_a_tuple_of_anndatas(class_name):
    # Coverage (passes before the change): a tuple works as a list; the cells of both are the training cells
    model = make_model(class_name, (make_adata(), make_adata(n_cells=50, seed=1)))

    assert model.get_latent_representation().shape == (N_CELLS + 50, SMALL_NETWORK['n_latent'])
