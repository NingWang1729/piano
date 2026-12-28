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

import math

import numpy as np
import pytest
import torch

from piano.nn import EtudeKsiPsi, EtudeMuTheta
from test_count_thinning import reference_losses

PANELS = ((True, True, False), (True, False, True))
# Place conspicuous counts in unavailable columns to detect leaks into the encoder, library, or loss.
BATCH = torch.tensor([[2., 4., 777., 1., 0.], [6., 888., 4., 0., 1.]])
MASKED = torch.tensor([[2., 4., 0., 1., 0.], [6., 0., 4., 0., 1.]])
SETTINGS = dict(input_size=3, n_hidden=8, latent_size=2, n_layers=1, n_categorical_covariate_dims=2,
                n_total_covariate_dims=2)

def network(**options):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        return EtudeMuTheta(**SETTINGS, **options)

def uniform_decoder(panels=PANELS):
    """Equal probabilities on measured genes and inverse dispersion one give a geometric likelihood."""
    model = network(gene_availability=panels)
    with torch.no_grad():
        model.decoder_recon.weight.zero_()
        model.decoder_recon.bias.zero_()
        model.b_theta.zero_()
    return model

def original_nll(mu, logtheta, x, zi_dropout_logits=None):
    """EtudeMuTheta._nll_loss_nb before extracting the per-gene log probability for masking."""
    logtheta = torch.clamp(logtheta, -20, 20)
    theta = torch.clamp(torch.exp(logtheta), min=1e-8, max=1e8)
    logits = torch.log(mu) - logtheta
    return -torch.distributions.NegativeBinomial(total_count=theta, logits=logits, validate_args=False).log_prob(x).sum()

@pytest.mark.parametrize('table', [None, ((True,) * 3,) * 2])
def test_matched_panel_losses_keep_the_original_calculation(table):
    # Reproduce the forward pass before gene masking, including the random draws.
    reference = network()
    reference._nll_loss = original_nll
    model = network(**({} if table is None else {'gene_availability': table}))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        expected = reference_losses(reference, MASKED, MASKED[:, :3])
        state = torch.random.get_rng_state()
        torch.random.default_generator.manual_seed(17)
        actual = model(MASKED)
        assert torch.equal(torch.random.get_rng_state(), state)
    for name, loss in expected.items():
        assert torch.equal(actual[name], loss)

def test_batch_mask_distinguishes_measured_zeros_from_unmeasured_genes():
    batch = BATCH.clone()
    batch[0, 0] = 0
    counts, _, _, measured_gene_mask = network(gene_availability=PANELS)._parse_batch(batch)
    assert torch.equal(measured_gene_mask, torch.tensor(PANELS))
    assert counts[0, 0] == counts[0, 2] == 0
    assert network()._parse_batch(batch)[3] is None

def test_joint_likelihood_uses_only_measured_genes():
    # Two measured genes per cell, means 6/2 and 10/2. The geometric probability of k is m^k / (1+m)^(k+1).
    model = uniform_decoder()
    expected = 8 * math.log(4) - 6 * math.log(3) + 12 * math.log(6) - 10 * math.log(5)
    assert model(BATCH)['nll'].item() == pytest.approx(expected, rel=1e-6)
    # A measured zero contributes a probability term even though it adds no counts.
    batch = BATCH.clone()
    batch[0, 0] = 0
    expected = 6 * math.log(3) - 4 * math.log(2) + 12 * math.log(6) - 10 * math.log(5)
    assert model(batch)['nll'].item() == pytest.approx(expected, rel=1e-6)

def test_unavailable_genes_have_zero_reconstruction_gradient():
    model = uniform_decoder()
    loss = model(BATCH[:1].repeat(2, 1))['nll']
    loss.backward()
    assert torch.isfinite(model.decoder_recon.bias.grad).all()
    assert model.decoder_recon.bias.grad[0] != 0.
    assert model.decoder_recon.bias.grad[2] == 0.
    assert model.b_theta.grad[0, 2] == 0.

def test_mask_precedes_augmentation_and_all_encoder_calls():
    model = network(gene_availability=PANELS, count_thinning=(0.25, 1.), input_dropout_rate=0.2)
    original = BATCH.clone()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2)
        expected = model.training_step(MASKED, kld_weight=0.4, adv_weight=0.5)
        torch.random.default_generator.manual_seed(2)
        actual = model.training_step(BATCH, kld_weight=0.4, adv_weight=0.5)
    for name in expected:
        assert torch.equal(actual[name], expected[name])
    model.eval()
    with torch.no_grad():
        np.testing.assert_array_equal(model.get_batch_latent_representation(BATCH), model.posterior(MASKED[:, :3]).loc)
        np.testing.assert_array_equal(model.get_batch_counterfactuals(BATCH), model.get_batch_counterfactuals(MASKED))
    assert torch.equal(original, BATCH)

@pytest.mark.parametrize('target, expected', [
    (None, [[3, 3, 0], [5, 0, 5]]),
    ([0., 1.], [[2, 0, 2], [5, 0, 5]]),
    ([0.5, 0.5], [[3, 3, 3], [5, 5, 5]]),
])
def test_panel_predictions_use_the_source_target_overlap(target, expected):
    model = uniform_decoder().eval()
    args = () if target is None else (torch.zeros(2), torch.tensor(target))
    with torch.no_grad():
        predicted = model.get_batch_counterfactuals(BATCH, *args)
    np.testing.assert_allclose(predicted, expected, rtol=1e-6)

def test_counterfactual_scales_each_posterior_draw_before_averaging():
    model = network(gene_availability=PANELS).eval()
    target = torch.tensor([0., 1.])
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        posterior = model.posterior(MASKED[:, :3])
        torch.random.default_generator.manual_seed(3)
        draws = posterior.sample([5])
        expected = []
        for latent in draws:
            # On the first panel only gene zero overlaps the target. Its observed count sets the scale.
            decoded = model.decoder_layers(torch.cat([latent, target.expand(2, -1)], dim=1))
            logits = model.decoder_recon(decoded)[0]
            expected.append(2 * torch.exp(logits[2] - logits[0]))
        torch.random.default_generator.manual_seed(3)
        predicted = model.get_batch_counterfactuals(BATCH, torch.zeros(2), target, mc_samples=5)
    np.testing.assert_allclose(predicted[0], [2., 0., torch.stack(expected).mean().item()], rtol=1e-6)

def test_disjoint_counterfactual_is_undefined():
    model = uniform_decoder(((True, True, False), (False, False, True))).eval()
    with torch.no_grad(), pytest.raises(RuntimeError, match='shared'):
        model.get_batch_counterfactuals(BATCH, torch.zeros(2), torch.tensor([0., 1.]))

def test_zero_observed_total_is_distinct_from_zero_decoded_mass():
    model = uniform_decoder().eval()
    batch = BATCH.clone()
    batch[0, 0] = 0
    target = torch.tensor([0., 1.])
    with torch.no_grad():
        predicted = model.get_batch_counterfactuals(batch, torch.zeros(2), target)
        np.testing.assert_array_equal(predicted[0], [0., 0., 0.])
        # Force the shared gene's probability to underflow on the target panel.
        model.decoder_recon.bias[0] = -1000
        with pytest.raises(RuntimeError, match='shared'):
            model.get_batch_counterfactuals(BATCH, torch.zeros(2), target)

def test_extreme_shared_scale_cannot_return_infinite_counts():
    model = uniform_decoder().eval()
    batch = BATCH.clone()
    batch[0, 0] = 1000
    with torch.no_grad():
        # Positive shared mass, but the inferred target count 1000 * exp(85) exceeds the float32 limit.
        model.decoder_recon.bias[0] = -85
        with pytest.raises(RuntimeError, match='shared'):
            model.get_batch_counterfactuals(batch, torch.zeros(2), torch.tensor([0., 1.]))

def test_count_only_latent_batch_keeps_every_gene():
    model = network(gene_availability=PANELS).eval()
    counts = BATCH[:, :3]
    with torch.no_grad():
        np.testing.assert_array_equal(model.get_batch_latent_representation(counts), model.posterior(counts).loc)

@pytest.mark.parametrize('labels', [[0., 0.], [0.5, 0.5], [1., 1.], [1.]])
def test_augmented_training_batch_requires_one_source_panel(labels):
    model = uniform_decoder().eval()
    invalid = torch.cat([BATCH[:, :3], torch.tensor(labels).expand(len(BATCH), -1)], dim=1)
    with torch.no_grad(), pytest.raises(ValueError, match='panel'):
        model.get_batch_latent_representation(invalid)

def test_invalid_source_cannot_be_replaced_by_a_counterfactual():
    model = uniform_decoder().eval()
    invalid = BATCH.clone()
    invalid[0, 3:] = 0
    with torch.no_grad(), pytest.raises(ValueError, match='panel'):
        model.get_batch_counterfactuals(invalid, torch.zeros(2), torch.tensor([0., 1.]))

@pytest.mark.parametrize('bad_table', [(), ((True, False),), ((True, True, True), (False, False, False)),
                                       ((True, True, False),) * 2, ((True, True, True),) * 3, ((1, 1, 0), (1, 0, 1))])
def test_invalid_gene_availability(bad_table):
    with pytest.raises(ValueError, match='gene_availability'):
        network(gene_availability=bad_table)

@pytest.mark.parametrize('network_class, distribution', [(EtudeKsiPsi, 'nb'), (EtudeMuTheta, 'zinb')])
def test_mismatched_panels_require_the_mean_and_inverse_dispersion(network_class, distribution):
    with pytest.raises(NotImplementedError, match='gene_availability'):
        network_class(**SETTINGS, gene_availability=PANELS, distribution=distribution)

def test_weights_cannot_replace_another_gene_table():
    model = network(gene_availability=PANELS)
    other = uniform_decoder(PANELS[::-1])
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match='gene_availability'):
        model.load_state_dict(other.state_dict())
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
