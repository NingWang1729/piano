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
import pytest
import torch

from piano.model import PIANO
from test_cli_scvi_mode import cli_args, write_adata
from test_decoder_dropout import make_adata

BOUNDS = (0.25, 1.0)
NETWORK = dict(batch_key='batch', n_hidden=8, n_layers=1, latent_size=3, num_workers=0,
               compile_model=False, random_seed=9)

@pytest.mark.parametrize('bounds', [0.25, (1,), (0.1, 0.5, 1), (False, 1), (0, 1), (0.5, 0.2),
                                    (0.1, 1.1), (np.nan, 1), (0.1, np.inf), (0.1, '1')])
def test_invalid_thinning_bounds(bounds):
    with pytest.raises(ValueError, match='count_thinning'):
        PIANO(make_adata(), count_thinning=bounds, **NETWORK)

def reference_losses(network, batch, encoder_counts):
    """Reproduce the forward computation before augmentation with separately specified encoder counts."""
    counts, covariates, categorical, _ = network._parse_unmasked_batch(batch)
    library = counts.sum(dim=1, keepdim=True)
    posterior = network.posterior(encoder_counts)
    latent = posterior.rsample()
    proportions, logits = network._decode_latent(latent, covariates)
    parameters = network._nb_parameters(proportions, library, covariates)
    divergence = network._kld_loss(latent, posterior)
    reconstruction = network._nll_loss(*parameters, counts, logits)
    adversary = network._adversarial_loss(latent, categorical, reconstruction)
    return {'nll': reconstruction, 'kld': divergence, 'adv': adversary}

@pytest.mark.parametrize('parameterization', ['mu-theta', 'ksi-psi'])
@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
@pytest.mark.parametrize('bounds', [None, BOUNDS])
@pytest.mark.parametrize('rate', [0.0, 0.2])
@pytest.mark.parametrize('training', [True, False])
def test_only_encoder_inputs_are_augmented(training, parameterization, distribution, bounds, rate):
    adata = make_adata(n_cells=16)
    counts = torch.from_numpy(adata.X.toarray())
    batch = torch.cat((counts, torch.eye(2).repeat(8, 1)), dim=1)
    original = batch.clone()
    settings = dict(**NETWORK, parameterization=parameterization, distribution=distribution, memory_mode='CPU')
    options = {} if bounds is None else {'count_thinning': bounds}
    if rate:
        options['input_dropout_rate'] = rate
    network = PIANO(adata, **options, **settings).module.train(training)
    reference = PIANO(adata, **settings).module.train(training)

    # Compare losses and the random stream exactly on the same seeded processor.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        inputs = counts
        if bounds is not None:
            probabilities = torch.empty_like(counts).uniform_(*bounds)
            inputs = torch.binomial(counts, probabilities)
        if rate:
            inputs = torch.where(torch.rand(counts.shape) < rate, 0., inputs)
        expected = reference_losses(reference, batch, inputs)
        state = torch.random.get_rng_state()
        torch.random.default_generator.manual_seed(31)
        actual = network.training_step(batch, kld_weight=0.4, adv_weight=0.5)
        assert torch.equal(torch.random.get_rng_state(), state)
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name
    assert torch.equal(batch, original)

    # Direct forward never augments counts, even while hidden layers are in training mode.
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        expected = reference_losses(reference, batch, counts)
        state = torch.random.get_rng_state()
        torch.random.default_generator.manual_seed(31)
        actual = network(batch)
        assert torch.equal(torch.random.get_rng_state(), state)
        for name in expected:
            assert torch.equal(actual[name], expected[name]), name
        network.eval()
        reference.eval()
        np.testing.assert_array_equal(network.get_batch_counterfactuals(batch),
                                      reference.get_batch_counterfactuals(batch))

@pytest.mark.parametrize('bounds', [None, BOUNDS])
@pytest.mark.parametrize('rate', [0.0, 0.2])
def test_compiled_augmentation(compiled_distribution_defaults, bounds, rate):
    adata = make_adata(n_cells=16)
    counts = torch.from_numpy(adata.X.toarray())
    batch = torch.cat((counts, torch.eye(2).repeat(8, 1)), dim=1)
    model = PIANO(adata, count_thinning=bounds, input_dropout_rate=rate, memory_mode='CPU', **NETWORK).module
    compiled = torch.compile(model.training_step, backend='eager', fullgraph=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        expected = model.training_step(batch, kld_weight=0.4, adv_weight=0.5)
        state = torch.random.get_rng_state()
        torch.random.default_generator.manual_seed(31)
        actual = compiled(batch, kld_weight=0.4, adv_weight=0.5)
        assert torch.equal(torch.random.get_rng_state(), state)
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name

@pytest.mark.parametrize('memory_mode', ['CPU', 'SparseCPU'])
def test_thinning_requires_integer_training_layer(memory_mode):
    adata = make_adata()
    adata.layers['fractional'] = adata.X / 2
    with pytest.raises(ValueError, match='count_thinning'):
        PIANO(adata, layer='fractional', memory_mode=memory_mode, count_thinning=BOUNDS, **NETWORK)

def test_backed_fractional_counts_raise_when_read(tmp_path):
    # Keep the temporary backed file separate from user data.
    adata = make_adata(n_cells=64)
    adata.X = adata.X / 2
    path = tmp_path / 'fractional.h5ad'
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed='r')
    try:
        model = PIANO(backed, memory_mode='backed', count_thinning=BOUNDS, **NETWORK)
        with pytest.raises(ValueError, match='count_thinning'):
            model.train(max_epochs=1, batch_size=16, accelerator='cpu')
    finally:
        backed.file.close()

def test_train_and_reload_with_thinning(tmp_path):
    # Save the model only in the test directory.
    adata = make_adata(n_cells=64)
    model = PIANO(adata, memory_mode='CPU', count_thinning=(0.5, 0.5), **NETWORK)
    model.train(max_epochs=1, batch_size=16, accelerator='cpu')
    path = tmp_path / 'model'
    model.save(path)
    loaded = PIANO.load(path, adata=adata, accelerator='cpu')
    assert loaded.settings['count_thinning'] == (0.5, 0.5)
    np.testing.assert_array_equal(loaded.get_latent_representation(), model.get_latent_representation())

def test_command_line_thinning(training_settings, tmp_path):
    # The command line reads a temporary file and stops before training.
    args = cli_args(tmp_path, write_adata(tmp_path), '--n_top_genes', '-1', '--memory_mode', 'CPU',
                    '--batch_size', '64', '--count_thinning', '0.25', '1')
    assert tuple(training_settings('piano', args)['count_thinning']) == BOUNDS

@pytest.mark.parametrize('mode, low', [('scvi', '0.25'), ('piano', '0')])
def test_command_line_rejects_invalid_thinning_before_reading(reject_cli, tmp_path, mode, low):
    args = cli_args(tmp_path, 'missing.h5ad', '--mode', mode, '--count_thinning', low, '1')
    result = reject_cli('piano', args)
    assert result.returncode == 2
    message = result.stderr.split('error:')[-1]
    assert '--count_thinning' in message and 'unrecognized' not in message
