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

# Tests of get_latent_representation(mc_samples=...) in the model classes: 0 (default) lets give_mean decide (the
# posterior mean, or one draw), a positive number averages that many posterior draws with give_mean=False, as
# PIANO's get_counterfactual does; the values are checked in both methods.

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

import piano.model

N_CELLS = 64
N_GENES = 12
SMALL = {'n_hidden': 8, 'n_layers': 1, 'n_latent': 4, 'memory_mode': 'CPU', 'compile_model': False, 'random_seed': 0}
CLASSES = {'SCVI': piano.model.SCVI, 'PIANO': piano.model.PIANO}


def make_adata(seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': np.resize(['a', 'b'], N_CELLS)}, index=[str(i) for i in range(N_CELLS)])
    adata = ad.AnnData(X=csr_matrix(rng.poisson(1.0, size=(N_CELLS, N_GENES)).astype(np.float32)), obs=obs)
    adata.var_names = [f'gene_{i}' for i in range(N_GENES)]
    return adata


@pytest.fixture(scope='module', params=list(CLASSES))
def model(request):
    # End to end: a model trained for one epoch on the CPU
    model = CLASSES[request.param](make_adata(), batch_key='batch', **SMALL)
    model.train(max_epochs=1, batch_size=16, accelerator='cpu')
    return model


def seeded_latent(model, seed=5, **kwargs):
    """The latents with torch's global generator seeded first, so the draws are the same in each call."""
    torch.manual_seed(seed)
    return model.get_latent_representation(**kwargs)


def test_explicit_zero_samples_give_the_posterior_mean(model):
    mean = model.get_latent_representation()
    np.testing.assert_array_equal(model.get_latent_representation(mc_samples=0), mean)
    np.testing.assert_array_equal(seeded_latent(model, give_mean=True, mc_samples=0), mean)


def test_one_draw_without_mc_samples_is_one_sample(model):
    # give_mean=False alone stays one draw: the same draw as mc_samples=1 from the same generator state
    one_draw = seeded_latent(model, give_mean=False)
    np.testing.assert_array_equal(seeded_latent(model, give_mean=False, mc_samples=1), one_draw)
    assert not np.array_equal(one_draw, model.get_latent_representation())


def test_more_draws_average_toward_the_posterior_mean(model):
    mean = model.get_latent_representation()
    errors = {n: np.abs(seeded_latent(model, give_mean=False, mc_samples=n) - mean).mean() for n in (1, 10, 400)}

    assert errors[400] < errors[10] < errors[1]
    assert not np.array_equal(seeded_latent(model, give_mean=False, mc_samples=10),
                              seeded_latent(model, give_mean=False, mc_samples=1))


def test_draws_follow_torchs_global_generator(model):
    first = seeded_latent(model, seed=1, give_mean=False, mc_samples=3)
    np.testing.assert_array_equal(seeded_latent(model, seed=1, give_mean=False, mc_samples=3), first)
    assert not np.array_equal(seeded_latent(model, seed=2, give_mean=False, mc_samples=3), first)


def test_mc_samples_is_after_give_mean_as_in_scvi_tools(model):
    # Positional calls bind the same parameters as scvi-tools': adata, indices, give_mean, mc_samples, batch_size
    by_keyword = seeded_latent(model, give_mean=False, mc_samples=3)
    torch.manual_seed(5)
    np.testing.assert_array_equal(model.get_latent_representation(None, None, False, 3), by_keyword)


def test_mean_with_draws_raises(model):
    with pytest.raises(ValueError, match='give_mean=True asks for .* mc_samples=5'):
        model.get_latent_representation(mc_samples=5)


@pytest.mark.parametrize('mc_samples', [-1, True, 2.0, 1.5, '3', None])
def test_bad_mc_samples_raise_in_latents(model, mc_samples):
    with pytest.raises(ValueError, match='mc_samples must be 0'):
        model.get_latent_representation(give_mean=False, mc_samples=mc_samples)


@pytest.mark.parametrize('mc_samples', [-1, True, 2.0])
def test_bad_mc_samples_raise_in_counterfactuals(model, mc_samples):
    if not isinstance(model, piano.model.PIANO):
        pytest.skip('piano.model.SCVI has no get_counterfactual')
    with pytest.raises(ValueError, match='mc_samples must be 0'):
        model.get_counterfactual(mc_samples=mc_samples)


def test_numpy_integers_are_numbers_of_draws(model):
    np.testing.assert_array_equal(seeded_latent(model, give_mean=False, mc_samples=np.int64(3)),
                                  seeded_latent(model, give_mean=False, mc_samples=3))
