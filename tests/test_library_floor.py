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

COUNTS = torch.tensor([[0., 0.], [1., 0.], [3., 7.], [99., 100.], [100., 100.], [101., 100.]])

def uniform_decoder(distribution):
    """Equal proportions, unit library exponent, zero log odds, and a half-open zero-inflation gate."""
    model = EtudeKsiPsi(input_size=2, n_hidden=8, n_layers=1, latent_size=2, adversarial=False,
                        distribution=distribution)
    with torch.no_grad():
        model.decoder_recon.weight.zero_()
        model.decoder_recon.bias.zero_()
        model.b_mu.zero_()
        model.b_psi.zero_()
        if model.decoder_dropouts is not None:
            model.decoder_dropouts.weight.zero_()
            model.decoder_dropouts.bias.zero_()
    return model

def expected_loss(means, distribution):
    """Independent log probability for the negative binomial with equal mean and total count."""
    counts = COUNTS.double()
    log_prob = (torch.lgamma(counts + means) - torch.lgamma(means) - torch.lgamma(counts + 1)
                - (counts + means) * math.log(2))
    if distribution == 'zinb':
        log_prob = torch.where(counts == 0, torch.logaddexp(log_prob, torch.zeros_like(log_prob)), log_prob)
        log_prob -= math.log(2)
    return -log_prob.sum().item()

@pytest.mark.parametrize('distribution', ['nb', 'zinb'])
def test_library_floor_in_loss_and_decoding(distribution):
    model = uniform_decoder(distribution)
    totals = [1, 1, 10, 199, 200, 201]
    means = torch.tensor(totals, dtype=torch.float64)[:, None] / 2
    loss = model(COUNTS)['nll']
    assert loss.item() == pytest.approx(expected_loss(means, distribution), abs=1e-3)
    loss.backward()
    assert torch.isfinite(model.w_mu_lib.grad).all()
    model.eval()
    with torch.no_grad():
        predicted = model.get_batch_counterfactuals(COUNTS)
    expected = means.expand(-1, 2).numpy() * (0.5 if distribution == 'zinb' else 1.)
    np.testing.assert_allclose(predicted, expected, rtol=1e-6)

def test_mu_theta_still_uses_observed_totals():
    model = EtudeMuTheta(input_size=2, n_hidden=8, n_layers=1, adversarial=False)
    means = model._nb_mu(torch.full_like(COUNTS, 0.5), COUNTS.sum(1, keepdim=True))
    torch.testing.assert_close(means.sum(1), COUNTS.sum(1))

# Exact losses on the central processing unit from 1766da48 for cells with totals 200 and 201.
@pytest.mark.parametrize('distribution, expected', [
    ('nb', 14.283782958984375),
    ('zinb', 17.056371688842773),
])
def test_loss_at_and_above_previous_floor(distribution, expected):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = uniform_decoder(distribution)
        assert model(COUNTS[-2:])['nll'].item() == expected
