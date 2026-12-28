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
import torch

import piano.model
from piano.nn import EtudeKsiPsi, EtudeMuTheta
from test_piano_model_class import SMALL_TRAINING, make_adata, make_model

def normalized_output(layers, values, epsilon):
    """Apply the ordinary hidden layers with per-cell standardization just before each batch normalization."""
    for layer in layers:
        if isinstance(layer, torch.nn.BatchNorm1d):
            centered = values - values.mean(dim=1, keepdim=True)
            values = centered / torch.sqrt(centered.square().mean(dim=1, keepdim=True) + epsilon)
        values = layer(values)
    return values

@pytest.mark.parametrize('parameterization', ['ksi-psi', 'mu-theta'])
@pytest.mark.parametrize('training', [True, False])
def test_layer_norm_before_each_hidden_batch_normalization(parameterization, training):
    # Large enough to distinguish the given epsilon from the default, even in training.
    epsilon = 0.02
    settings = dict(parameterization=parameterization, n_layers=2, dropout_rate=0.0, batchnorm_eps=epsilon,
                    random_seed=7)
    ordinary = make_model(**settings).module.train(training)
    normalized = make_model(layer_norm=True, **settings).module.train(training)
    assert sum(p.numel() for p in ordinary.parameters()) == sum(p.numel() for p in normalized.parameters())

    generator = torch.Generator().manual_seed(13)
    for original, actual in [(ordinary.encoder_layers, normalized.encoder_layers),
                             (ordinary.decoder_layers, normalized.decoder_layers)]:
        values = torch.randn((8, original[0].in_features), generator=generator)
        expected = normalized_output(original, values, epsilon)
        torch.testing.assert_close(actual(values), expected)
    latent = torch.randn((8, ordinary.latent_size), generator=generator)
    assert torch.equal(ordinary.batch_classifier(latent), normalized.batch_classifier(latent))

def test_layer_norm_defaults_to_off():
    ordinary = make_model(random_seed=7)
    disabled = make_model(layer_norm=False, random_seed=7)
    assert ordinary.settings['layer_norm'] is False
    assert not any(isinstance(layer, torch.nn.LayerNorm) for layer in ordinary.module.modules())
    ordinary.train(**SMALL_TRAINING)
    disabled.train(**SMALL_TRAINING)
    np.testing.assert_array_equal(ordinary.get_latent_representation(), disabled.get_latent_representation())

def test_layer_norm_round_trip_and_weights_mismatch(tmp_path):
    # Keep the model and the standalone weights in the test's temporary directory.
    model = make_model(layer_norm=True)
    model.train(**SMALL_TRAINING)
    model.save(tmp_path / 'model')
    loaded = piano.model.PIANO.load(tmp_path / 'model', adata=make_adata(), accelerator='cpu')
    assert loaded.settings['layer_norm'] is True
    np.testing.assert_array_equal(model.get_latent_representation(), loaded.get_latent_representation())

    torch.save(model.module.state_dict(), tmp_path / 'weights.pt')
    with pytest.raises(ValueError, match='weights'):
        make_model().load_weights(tmp_path / 'weights.pt', accelerator='cpu')

@pytest.mark.parametrize('value', ['False', None, 1])
def test_layer_norm_requires_a_boolean(value):
    with pytest.raises(ValueError, match='layer_norm'):
        make_model(layer_norm=value)

def test_layer_norm_rejects_one_hidden_unit():
    with pytest.raises(ValueError, match='n_hidden') as error:
        make_model(n_hidden=1, layer_norm=True)
    assert 'layer_norm' in str(error.value)

@pytest.mark.parametrize('network', [EtudeKsiPsi, EtudeMuTheta])
def test_network_rejects_layer_norm_with_one_hidden_unit(network):
    # Reject the invalid width before initializing any random weights.
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match='n_hidden'):
        network(n_hidden=1, layer_norm=True)
    assert torch.equal(torch.random.get_rng_state(), before)

def test_layer_norm_rejects_one_hidden_unit_before_reading_data(reject_cli, tmp_path):
    from test_cli_scvi_mode import cli_args

    args = cli_args(tmp_path, str(tmp_path / 'missing.h5ad'), '--layer_norm', 'True', '--n_hidden', '1')
    result = reject_cli('piano', args)
    assert result.returncode == 2
    assert '--n_hidden' in result.stderr and '--layer_norm' in result.stderr

@pytest.mark.parametrize('width, enabled', [(1, False), (2, True)])
def test_layer_norm_minimum_width(width, enabled):
    model = make_model(n_hidden=width, layer_norm=enabled)
    assert model.settings['n_hidden'] == width

def test_scvi_has_no_layer_norm_option():
    with pytest.raises(TypeError, match='layer_norm'):
        piano.model.SCVI(make_adata(), layer_norm=True)
