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

def test_one_sample_draws_from_the_posterior(model):
    draw = seeded_latent(model, mc_samples=1)
    assert not np.array_equal(draw, model.get_latent_representation())

def test_more_draws_average_toward_the_posterior_mean(model):
    mean = model.get_latent_representation()
    errors = {n: np.abs(seeded_latent(model, mc_samples=n) - mean).mean() for n in (1, 10, 400)}

    assert errors[400] < errors[10] < errors[1]
    assert not np.array_equal(seeded_latent(model, mc_samples=10),
                              seeded_latent(model, mc_samples=1))

def test_draws_follow_torchs_global_generator(model):
    first = seeded_latent(model, seed=1, mc_samples=3)
    np.testing.assert_array_equal(seeded_latent(model, seed=1, mc_samples=3), first)
    assert not np.array_equal(seeded_latent(model, seed=2, mc_samples=3), first)

def test_old_sampling_arguments_cannot_silently_change_the_number_of_draws(model):
    with pytest.raises(TypeError, match='give_mean'):
        model.get_latent_representation(give_mean=False)
    with pytest.raises(TypeError, match='positional'):
        model.get_latent_representation(None, None, 3)

@pytest.mark.parametrize('mc_samples', [-1, True, 2.0, 1.5, '3', None])
def test_bad_mc_samples_raise_in_latents(model, mc_samples):
    with pytest.raises(ValueError, match='mc_samples must be 0'):
        model.get_latent_representation(mc_samples=mc_samples)

@pytest.mark.parametrize('mc_samples', [-1, True, 2.0])
def test_bad_mc_samples_raise_in_counterfactuals(model, mc_samples):
    if not isinstance(model, piano.model.PIANO):
        pytest.skip('piano.model.SCVI has no get_counterfactuals')
    with pytest.raises(ValueError, match='mc_samples must be 0'):
        model.get_counterfactuals(mc_samples=mc_samples)

def test_numpy_integers_are_numbers_of_draws(model):
    np.testing.assert_array_equal(seeded_latent(model, mc_samples=np.int64(3)),
                                  seeded_latent(model, mc_samples=3))

def test_latent_selection_reads_only_requested_rows(model, monkeypatch):
    expected = model.get_latent_representation()
    predict = model.module.get_batch_latent_representation
    sizes = []

    def record(x, **kwargs):
        sizes.append(len(x))
        return predict(x, **kwargs)

    monkeypatch.setattr(model.module, 'get_batch_latent_representation', record)
    for indices in ([8, 2, -1], ['8', '2', '63'], np.isin(np.arange(64), [2, 8, 63])):
        rows = [2, 8, 63] if isinstance(indices, np.ndarray) else [8, 2, 63]
        actual = model.get_latent_representation(indices=indices)
        np.testing.assert_allclose(actual, expected[rows], atol=1e-6)
    repeat = seeded_latent(model, indices=[8, 8], mc_samples=1)
    assert not np.array_equal(repeat[0], repeat[1])
    assert model.get_latent_representation(indices=[]).shape == (0, expected.shape[1])
    assert sizes == [3, 3, 3, 2]
    np.testing.assert_allclose(model.get_latent_representation(indices=3), expected[3], atol=1e-6)
    with pytest.raises(TypeError):
        model.get_latent_representation(indices=[True, 2])
    with pytest.raises(ValueError, match='mask'):
        model.get_latent_representation(indices=[True])
    with pytest.raises(KeyError):
        model.get_latent_representation(indices=['missing'])

def test_observation_names_across_sources():
    first, second = make_adata(), make_adata(2)
    second.obs_names = ['new', *second.obs_names[1:]]
    model = piano.model.PIANO([first, second], **SMALL)
    with pytest.raises(ValueError, match='ambiguous'):
        model.get_latent_representation(indices=['1'])
    by_name = model.get_latent_representation(indices=['new', '0', 'new'])
    np.testing.assert_array_equal(by_name, model.get_latent_representation(indices=[64, 0, 64]))

@pytest.mark.parametrize('value', [False, np.bool_(True), np.array(False)])
def test_scalar_boolean_is_not_a_mask(model, value):
    with pytest.raises(TypeError, match='boolean'):
        model.get_latent_representation(make_adata()[:1].copy(), indices=value)

def test_explicit_query_prepares_only_selected_rows(model, monkeypatch):
    from piano.core import inference

    query = make_adata(seed=2)
    expected = model.get_latent_representation(query)
    prepare = inference.make_dataset
    sizes = []

    def record(data, *args, **kwargs):
        sizes.append(len(data))
        return prepare(data, *args, **kwargs)

    monkeypatch.setattr(inference, 'make_dataset', record)
    actual = model.get_latent_representation(query, indices=['8', '2', '8'])
    np.testing.assert_allclose(actual, expected[[8, 2, 8]], atol=1e-6)
    assert model.get_latent_representation(query, indices=[]).shape == (0, expected.shape[1])
    assert sizes == [3]
