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

import json
import math

import numpy as np
import pytest
import torch

from piano.model import PIANO
from piano.nn import EtudeMuTheta
from test_cli_scvi_mode import cli_args
from test_gene_availability import panel
from test_panel_network import BATCH, PANELS, SETTINGS, network

# Labels 1 and 2 share a panel. Label 4 measures only the shared gene, so nothing can hide a gene from it.
TABLE = ((True, True, True), (True, True, False), (True, True, False), (True, False, True), (True, False, False))

@pytest.mark.parametrize('rate', [None, False, -0.1, 1, np.nan, np.inf, '0.1'])
def test_invalid_panel_dropout_rate(rate):
    with pytest.raises(ValueError, match='panel_dropout_rate'):
        PIANO(panel(['a', 'b'], ['x', 'y']), batch_key='platform', gene_availability={'x': ['a'], 'y': ['b']},
              panel_dropout_rate=rate)

@pytest.mark.parametrize('panels', [None, 'auto'])
def test_panel_dropout_needs_distinct_panels(panels):
    with pytest.raises(ValueError, match='panel_dropout_rate'):
        PIANO(panel(['a', 'b'], ['x', 'y']), batch_key='platform', gene_availability=panels, panel_dropout_rate=0.5)

def expected_counts(labels, measured):
    """Reproduce the two random draws with hand-picked eligible panels in first-appearance order."""
    candidates = torch.tensor([[1, 3, 4], [3, 4, 4], [3, 4, 4], [1, 4, 4], [4, 4, 4]])
    sizes = torch.tensor([3, 2, 2, 2, 1])
    drop = torch.rand(len(labels)) < 0.5
    rank = (torch.rand(len(labels)) * sizes[labels]).long()
    shown = torch.tensor(TABLE)[candidates[labels, rank]]
    return measured.masked_fill(drop[:, None] & ~shown, 0)

@pytest.mark.parametrize('bounds', [None, (0.25, 1.)])
@pytest.mark.parametrize('rate', [0., 0.1])
def test_only_encoder_counts_follow_hiding_panels(bounds, rate):
    class RecordingNetwork(EtudeMuTheta):
        def posterior(self, x):
            self.seen = x.detach().clone()
            return super().posterior(x)

    labels = torch.arange(len(TABLE)).repeat(32)
    counts = torch.full((len(labels), 3), 6.)
    batch = torch.cat((counts, torch.eye(len(TABLE))[labels]), dim=1)
    available = torch.tensor(TABLE)[labels]
    measured = counts * available
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        settings = SETTINGS | dict(n_total_covariate_dims=len(TABLE), n_categorical_covariate_dims=len(TABLE))
        model = RecordingNetwork(**settings, gene_availability=TABLE, panel_dropout_rate=0.5,
                                 count_thinning=bounds, input_dropout_rate=rate)
        model.decoder_recon.weight.zero_()
        model.decoder_recon.bias.zero_()
        model.b_theta.zero_()
        torch.random.default_generator.manual_seed(42)
        inputs = measured
        if bounds is not None:
            inputs = torch.binomial(measured, torch.empty_like(measured).uniform_(*bounds))
        if rate:
            inputs = inputs.masked_fill(torch.rand_like(inputs) < rate, 0)
        expected = expected_counts(labels, inputs)
        for training in (True, False, True):
            model.train(training)
            model(batch)
            assert torch.equal(model.seen, measured)
            torch.random.default_generator.manual_seed(42)
            losses = model.training_step(batch, kld_weight=0.4, adv_weight=0.5)
            assert torch.equal(model.seen, expected)
        assert torch.equal(batch[:, :3], counts)
        # Uniform decoder with inverse dispersion one gives a geometric likelihood on all measured genes.
        per_gene = 7 * math.log(7) - 6 * math.log(6)
        assert losses['nll'].item() == pytest.approx(available.sum().item() * per_gene, rel=1e-6)

def original_panel_losses(model):
    """Reproduce the masked forward pass before the panel dropout option."""
    counts, covariates, _, available = model._parse_masked_batch(BATCH)
    posterior = model.posterior(counts)
    latent = posterior.rsample()
    losses = model._masked_decoder_losses(counts, covariates, available, latent, posterior)
    losses['kld'] = model._kld_loss(latent, posterior)
    losses['adv'] = model._adversarial_loss(latent, covariates, losses['nll'])
    return losses

def test_disabled_panel_dropout_skips_lookup_tables():
    model = network(gene_availability=PANELS)
    buffers = dict(model.named_buffers())
    assert 'hiding_panels' not in buffers
    assert 'hiding_panel_counts' not in buffers

def test_no_draws_when_disabled_or_evaluating():
    for rate in (0., 0.5):
        reference = network(gene_availability=PANELS)
        candidate = network(gene_availability=PANELS, panel_dropout_rate=rate)
        if rate:
            candidate.eval()
            reference.eval()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            expected = original_panel_losses(reference)
            state = torch.random.get_rng_state()
            torch.random.default_generator.manual_seed(5)
            actual = candidate(BATCH)
            assert torch.equal(torch.random.get_rng_state(), state)
            for name in expected:
                assert torch.equal(actual[name], expected[name])

@pytest.mark.parametrize('bounds', [None, (0.25, 1.)])
@pytest.mark.parametrize('rate', [0., 0.1])
def test_compiled_panel_dropout(compiled_distribution_defaults, bounds, rate):
    model = network(gene_availability=PANELS, panel_dropout_rate=0.5, count_thinning=bounds, input_dropout_rate=rate)
    compiled = torch.compile(model.training_step, backend='eager', fullgraph=True)
    with torch.random.fork_rng(devices=[]):
        losses = compiled(BATCH, 0.4, 0.5)
    assert all(torch.isfinite(loss) for loss in losses.values())

def test_train_and_reload_panel_dropout(tmp_path):
    data = panel(['a', 'b', 'c'], ['x', 'y'] * 16)
    model = PIANO(data, batch_key='platform', gene_availability={'x': ['a', 'b'], 'y': ['b', 'c']},
                  panel_dropout_rate=0.5, n_hidden=8, n_layers=1, random_seed=9, compile_model=False,
                  memory_mode='CPU', num_workers=0)
    model.train(max_epochs=1, batch_size=8, accelerator='cpu')
    # Keep model files in the temporary test directory.
    model.save(tmp_path / 'model')
    loaded = PIANO.load(tmp_path / 'model', adata=data, accelerator='cpu')
    assert loaded.settings['panel_dropout_rate'] == 0.5
    np.testing.assert_array_equal(model.get_latent_representation(), loaded.get_latent_representation())
    np.testing.assert_array_equal(model.get_counterfactuals(), loaded.get_counterfactuals())

@pytest.mark.parametrize('rate, message', [('1', '--panel_dropout_rate must be'),
                                           ('0.5', '--panel_dropout_rate needs --gene_availability')])
def test_cli_panel_dropout_errors(reject_cli, tmp_path, rate, message):
    args = cli_args(tmp_path, 'unused.h5ad', '--panel_dropout_rate', rate)
    result = reject_cli('piano', args)
    assert result.returncode == 2
    assert message in result.stderr

def test_cli_panel_dropout(training_settings, tmp_path):
    # Write the source and panel files in the test directory.
    source, mapping = tmp_path / 'source.h5ad', tmp_path / 'panels.json'
    panel(['a', 'b', 'c'], ['x', 'y'] * 16).write_h5ad(source)
    mapping.write_text(json.dumps({'x': ['a', 'b'], 'y': ['b', 'c']}))
    args = cli_args(tmp_path, str(source), '--gene_availability', str(mapping), '--panel_dropout_rate', '0.5',
                    '--train_only', '--batch_size', '8', '--memory_mode', 'CPU', batch_key='platform')
    assert training_settings('piano', args)['panel_dropout_rate'] == 0.5

def test_existing_positional_network_arguments_keep_their_meaning():
    network = EtudeMuTheta(3, 8, 1, 2, 2, 2, 0., 0., 1e-5, 0.1, 1e-5, 'nb', False, None, 0., True,
                           ((True, True, False), (False, True, True)))
    assert any(isinstance(layer, torch.nn.LayerNorm) for layer in network.modules())
    assert network.gene_availability.shape == (2, 3)
    assert network.panel_dropout_rate == 0
