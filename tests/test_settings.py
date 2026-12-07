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

import os
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import piano
import piano.model

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_CELLS = 100
N_GENES = 20


@pytest.fixture(autouse=True)
def restore_piano_seed():
    """Put piano.settings.seed back after each test, since the tests set it."""
    seed = piano.settings.seed
    yield
    piano.settings.seed = seed


def test_seed_defaults_to_zero():
    # In a new process, since other tests in this session set the seed
    result = subprocess.run([sys.executable, '-c', 'import piano; print(repr(piano.settings.seed))'], cwd=REPO_ROOT,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '0'


def test_seed_can_be_set():
    piano.settings.seed = 5
    assert piano.settings.seed == 5


@pytest.mark.parametrize('seed', [0, 2**32 - 1, np.int64(7)])
def test_seed_limits_and_numpy_integers_are_stored_as_int(seed):
    piano.settings.seed = seed
    assert piano.settings.seed == seed and type(piano.settings.seed) is int


def test_misspelled_setting_raises():
    with pytest.raises(AttributeError):
        piano.settings.sed = 1


@pytest.mark.parametrize('seed', [-1, 2**32, 1.5, '5', None, True])
def test_seed_outside_0_to_2_32_minus_1_or_not_int_raises(seed):
    # The model classes seed numpy's generator with it, which takes integers from 0 to 2**32 - 1; the old value stays
    piano.settings.seed = 5
    with pytest.raises(ValueError, match='piano.settings.seed'):
        piano.settings.seed = seed
    assert piano.settings.seed == 5


def make_adata():
    """Poisson counts with a batch column."""
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b'], N_CELLS))},
                       index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


def test_seed_is_read_at_each_construction():
    # Seeds 5, 7 and 5 again: the first and last models start from the same weights, the middle one from others. The
    # weights are drawn at construction, so the latents before training show them
    adata = make_adata()
    latents = []
    for seed in (5, 7, 5):
        piano.settings.seed = seed
        model = piano.model.SCVI(adata, batch_key='batch', n_layers=1, n_hidden=16, n_latent=4, compile_model=False)
        latents.append(model.get_latent_representation())
    assert np.array_equal(latents[0], latents[2])
    assert not np.array_equal(latents[0], latents[1])
