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

import copy
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

from piano.models import EtudeSCVI

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_CELLS = 64
N_GENES = 30
ARCH = {'n_hidden': 16, 'latent_size': 4}

# Float tolerance: the same model computed with a different order of operations
TOLERANCE = {'rtol': 1e-5, 'atol': 1e-5}

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')

# (n_batch, n_cats_per_cov, n_layers): one hidden layer (scVI's default), three (a deeper network), an extra categorical
# covariate, and a single batch or a single-category covariate (which scVI leaves out of the decoder, as they carry no
# information)
CONFIGS = [(3, (), 1), (3, (), 3), (3, (5,), 3), (1, (), 2), (3, (1, 5), 2)]

# Likelihoods, each with the Poisson rate of its test counts: ZINB's sparse counts have many zeros and many positive
# counts, so both of its cases (zero and positive count) are exercised
DISTRIBUTIONS = ['nb', 'zinb']
COUNT_RATE = {'nb': 3.0, 'zinb': 0.7}


# ---------------------------------------------------------------------------
# Helpers: scVI's own VAE and EtudeSCVI with the same weights, and one minibatch in both input formats
#
# scvi-tools is only a reference here (PIANO's optional scvi-tools extra); tests that need it skip without it
# ---------------------------------------------------------------------------
def scvi_vae(n_batch, n_cats_per_cov, n_layers, dropout_rate=0.1, distribution='nb', n_continuous_cov=0,
             dispersion='gene-batch'):
    vae_module = pytest.importorskip('scvi.module')
    return vae_module.VAE(
        N_GENES, n_batch=n_batch, n_labels=1, n_cats_per_cov=list(n_cats_per_cov) or None, n_layers=n_layers,
        n_hidden=ARCH['n_hidden'], n_latent=ARCH['latent_size'], dropout_rate=dropout_rate, gene_likelihood=distribution,
        dispersion=dispersion, n_continuous_cov=n_continuous_cov,
    )


def matched_pair(n_batch, n_cats_per_cov, n_layers, dropout_rate=0.1, distribution='nb', n_continuous_cov=0,
                 dispersion='gene-batch'):
    """scVI's VAE and an EtudeSCVI that loaded its weights."""
    torch.manual_seed(0)
    reference = scvi_vae(n_batch, n_cats_per_cov, n_layers, dropout_rate, distribution, n_continuous_cov, dispersion)
    model = EtudeSCVI(
        N_GENES, n_batch, n_cats_per_cov, n_layers=n_layers, dropout_rate=dropout_rate, distribution=distribution,
        n_continuous_cov=n_continuous_cov, dispersion=dispersion, **ARCH,
    )
    model.load_scvi_state_dict(reference.state_dict())
    return reference, model


def make_batch(n_batch, n_cats_per_cov, device='cpu', seed=1, rate=3.0):
    """scVI's tensors dict and EtudeSCVI's inputs (counts, batch one-hot, decoder covariates) for the same cells."""
    g = torch.Generator().manual_seed(seed)
    x = torch.poisson(torch.full((N_CELLS, N_GENES), rate), generator=g)
    batch = torch.randint(0, n_batch, (N_CELLS, 1), generator=g)
    cats = [torch.randint(0, n, (N_CELLS, 1), generator=g) for n in n_cats_per_cov]
    tensors = {'X': x, 'batch': batch, 'labels': torch.zeros(N_CELLS, 1, dtype=torch.long)}
    if cats:
        tensors['extra_categorical_covs'] = torch.cat(cats, dim=1)

    # One-hot covariates in scVI's decoder order: batch, then each categorical covariate; single categories left out
    batch_one_hot = F.one_hot(batch.squeeze(-1), n_batch).float()
    one_hots = [F.one_hot(c.squeeze(-1), n).float() for c, n in zip([batch, *cats], [n_batch, *n_cats_per_cov]) if n > 1]
    covariates = torch.cat(one_hots, dim=1) if one_hots else torch.zeros(N_CELLS, 0)
    tensors = {k: v.to(device) for k, v in tensors.items()}
    return tensors, x.to(device), batch_one_hot.to(device), covariates.to(device)


def train_step(model, loss_fn):
    """One Adam step with scVI's optimizer settings, from a fixed RNG state (the latent draw); returns the loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, eps=0.01, weight_decay=1e-6)
    torch.manual_seed(2)
    model.train()
    loss = loss_fn()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()


def assert_matches_scvi_weights(model, reference):
    converted = EtudeSCVI.state_dict_from_scvi(reference.state_dict(), model.distribution, model.dispersion)
    state = model.state_dict()
    assert state.keys() == converted.keys()
    different = [k for k in state if not torch.allclose(state[k].float(), converted[k].float(), **TOLERANCE)]
    assert not different, f'tensors differ: {different}'


# ---------------------------------------------------------------------------
# Same model as scvi-tools 1.4.2's VAE: with scVI's weights, EtudeSCVI computes the same results
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_loads_scvi_weights(n_batch, n_cats_per_cov, n_layers, distribution):
    # Every weight of EtudeSCVI has a counterpart in scVI's VAE with the same shape (strict loading)
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, distribution=distribution)
    assert_matches_scvi_weights(model, reference)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_keeps_only_used_weights(n_batch, n_cats_per_cov, n_layers, distribution):
    # scVI's library encoder and its dispersion head are unused with these settings, and its dropout head with NB;
    # EtudeSCVI has none of them
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, distribution=distribution)
    assert sum(p.numel() for p in model.parameters()) < sum(p.numel() for p in reference.parameters())


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_posterior_matches_scvi(n_batch, n_cats_per_cov, n_layers, distribution):
    # scVI's latent representation is the posterior mean, in eval mode
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, distribution=distribution)
    tensors, x, _, _ = make_batch(n_batch, n_cats_per_cov, rate=COUNT_RATE[distribution])
    reference.eval(), model.eval()
    with torch.no_grad():
        expected = reference._regular_inference(x, tensors['batch'])['qz']
        posterior = model.posterior(x)
    assert torch.allclose(posterior.loc, expected.loc, **TOLERANCE)
    assert torch.allclose(posterior.scale, expected.scale, **TOLERANCE)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_loss_terms_match_scvi(n_batch, n_cats_per_cov, n_layers, distribution):
    # Per-cell reconstruction loss and KL divergence (which scVI's ELBO metrics and early stopping average), and the
    # loss; in eval mode the latent draw is the only random step, the same standard normal draw for both
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, distribution=distribution)
    tensors, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov, rate=COUNT_RATE[distribution])
    if distribution == 'zinb':
        assert 0.3 < (x == 0).float().mean() < 0.7  # Both ZINB cases: zero and positive counts
    kl_weight = torch.tensor(0.5)
    reference.eval(), model.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        expected = reference(tensors, loss_kwargs={'kl_weight': kl_weight})[2]
        torch.manual_seed(3)
        terms = model.loss_terms(x, batch_one_hot, covariates, kl_weight)
    assert torch.allclose(terms['reconstruction'], expected.reconstruction_loss['reconstruction_loss'], **TOLERANCE)
    assert torch.allclose(terms['kl'], expected.kl_local['kl_divergence_z'], **TOLERANCE)
    assert torch.allclose(terms['loss'], expected.loss, **TOLERANCE)


def assert_training_step_matches_scvi(n_batch, n_cats_per_cov, n_layers, device, distribution, dispersion='gene-batch'):
    # Without dropout, a training step's only random step is the latent draw, so both models see the same numbers
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, dropout_rate=0.0, distribution=distribution,
                                    dispersion=dispersion)
    reference, model = reference.to(device), model.to(device)
    tensors, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov, device, rate=COUNT_RATE[distribution])
    kl_weight = torch.tensor(5 / 400, device=device)  # scVI's KL weight in epoch 5 of its 400-epoch warmup

    reference_loss = train_step(reference, lambda: reference(tensors, loss_kwargs={'kl_weight': kl_weight})[2].loss)
    loss = train_step(model, lambda: model.loss_terms(x, batch_one_hot, covariates, kl_weight)['loss'])
    assert torch.allclose(loss, reference_loss, **TOLERANCE)
    assert_matches_scvi_weights(model, reference)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_training_step_matches_scvi(n_batch, n_cats_per_cov, n_layers, distribution):
    assert_training_step_matches_scvi(n_batch, n_cats_per_cov, n_layers, 'cpu', distribution)


@GPU
@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_training_step_matches_scvi_on_gpu(n_batch, n_cats_per_cov, n_layers, distribution):
    assert_training_step_matches_scvi(n_batch, n_cats_per_cov, n_layers, 'cuda', distribution)


# ---------------------------------------------------------------------------
# dispersion='gene': one inverse dispersion per gene, shared by all batches (scvi-tools' SCVI default)
# ---------------------------------------------------------------------------
# (n_batch, n_cats_per_cov, n_layers): several batches with a categorical covariate, and a single batch
GENE_DISPERSION_CONFIGS = [(3, (5,), 2), (1, (), 1)]


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', GENE_DISPERSION_CONFIGS)
def test_loss_terms_match_scvi_with_gene_dispersion(n_batch, n_cats_per_cov, n_layers, distribution):
    # In eval mode, with the same latent draw, the same per-cell losses as scvi-tools' VAE with dispersion='gene'
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, distribution=distribution, dispersion='gene')
    tensors, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov, rate=COUNT_RATE[distribution])
    kl_weight = torch.tensor(0.5)
    reference.eval(), model.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        expected = reference(tensors, loss_kwargs={'kl_weight': kl_weight})[2]
        torch.manual_seed(3)
        terms = model.loss_terms(x, batch_one_hot, covariates, kl_weight)
    assert torch.allclose(terms['reconstruction'], expected.reconstruction_loss['reconstruction_loss'], **TOLERANCE)
    assert torch.allclose(terms['loss'], expected.loss, **TOLERANCE)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', GENE_DISPERSION_CONFIGS)
def test_training_step_matches_scvi_with_gene_dispersion(n_batch, n_cats_per_cov, n_layers, distribution):
    assert_training_step_matches_scvi(n_batch, n_cats_per_cov, n_layers, 'cpu', distribution, dispersion='gene')


def test_gene_dispersion_has_one_parameter_per_gene():
    # A standard normal draw per gene, whatever the number of batches; the default keeps one per gene and batch
    torch.manual_seed(0)
    model = EtudeSCVI(2000, 50, dispersion='gene', **ARCH)
    assert model.dispersion == 'gene' and EtudeSCVI(N_GENES, 3, **ARCH).dispersion == 'gene-batch'
    log_theta = model.state_dict()['log_dispersion']
    assert log_theta.shape == (2000,)
    assert abs(log_theta.mean().item()) < 0.05 and abs(log_theta.std().item() - 1) < 0.05


@pytest.mark.parametrize('dispersion, shape', [('gene-batch', (N_GENES, 3)), ('gene', (N_GENES,))])
def test_state_dict_from_scvi_maps_both_dispersions(dispersion, shape):
    # scvi-tools' log inverse dispersion becomes log_dispersion, of its own shape, and loads strictly
    reference = scvi_vae(3, (5,), 2, dispersion=dispersion)
    converted = EtudeSCVI.state_dict_from_scvi(reference.state_dict(), dispersion=dispersion)
    assert tuple(converted['log_dispersion'].shape) == shape
    model = EtudeSCVI(N_GENES, 3, (5,), n_layers=2, dispersion=dispersion, **ARCH)
    model.load_scvi_state_dict(reference.state_dict())
    assert torch.equal(model.log_dispersion, reference.state_dict()['px_r'])


@pytest.mark.parametrize('scvi_dispersion, dispersion', [('gene', 'gene-batch'), ('gene-batch', 'gene')])
def test_state_dict_from_scvi_refuses_the_other_dispersion(scvi_dispersion, dispersion):
    # A VAE of the other dispersion raises, naming the dispersion, also through a model of that dispersion
    reference = scvi_vae(3, (), 1, dispersion=scvi_dispersion)
    with pytest.raises(ValueError, match='dispersion'):
        EtudeSCVI.state_dict_from_scvi(reference.state_dict(), dispersion=dispersion)
    with pytest.raises(ValueError, match='dispersion'):
        EtudeSCVI(N_GENES, 3, dispersion=dispersion, **ARCH).load_scvi_state_dict(reference.state_dict())


@pytest.mark.parametrize('dispersion, error', [('gene-cell', NotImplementedError), ('gene-label', NotImplementedError),
                                                ('per-gene', ValueError), ('Gene', ValueError)])
def test_invalid_dispersion_raises(dispersion, error):
    # scvi-tools' other dispersions could exist later, so NotImplementedError; anything else is a ValueError. The model
    # takes the canonical lowercase spelling only (the Composer accepts any case)
    with pytest.raises(error, match='dispersion'):
        EtudeSCVI(N_GENES, 3, dispersion=dispersion, **ARCH)
    with pytest.raises(error, match='dispersion'):
        EtudeSCVI.state_dict_from_scvi({}, dispersion=dispersion)


def test_model_pickled_before_dispersion_existed_has_one_per_gene_and_batch():
    # A model pickled before the setting existed reads the class default, which was its only dispersion
    model = EtudeSCVI(N_GENES, 3, **ARCH)
    del model.dispersion
    assert model.dispersion == 'gene-batch'


# ---------------------------------------------------------------------------
# Continuous covariates, as scvi-tools: raw values appended to the latent at the decoder's input only (not to the
# encoder, nor to the deeper decoder layers, which get only the categorical one-hots)
# ---------------------------------------------------------------------------
# (n_batch, n_cats_per_cov, n_layers, n_continuous_cov): one covariate (as gene.counts) with one or several layers, and
# two covariates with a categorical covariate besides the batch
CONTINUOUS_CONFIGS = [(3, (), 1, 1), (3, (), 3, 1), (3, (5,), 2, 2)]


def continuous_covariates(x, n_continuous_cov, seed=4):
    """
    Continuous covariates of the cells of counts x: first the number of genes expressed per cell (as gene.counts, raw
    values in the tens, which scvi-tools does not rescale), then standard normal values. Shape (N, K).
    """
    g = torch.Generator().manual_seed(seed)
    genes_expressed = (x > 0).sum(dim=1, keepdim=True).float()  # Shape (N, 1)
    others = torch.randn(x.shape[0], n_continuous_cov - 1, generator=g)  # Shape (N, K - 1)
    return torch.cat([genes_expressed, others], dim=1)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', CONTINUOUS_CONFIGS)
def test_loads_scvi_weights_with_continuous_covariates(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution):
    # The decoder's first layer is wider by the number of continuous covariates, as scvi-tools'
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, distribution=distribution,
                                    n_continuous_cov=n_continuous_cov)
    assert model.n_continuous_cov == n_continuous_cov
    assert_matches_scvi_weights(model, reference)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', CONTINUOUS_CONFIGS)
def test_loss_terms_match_scvi_with_continuous_covariates(n_batch, n_cats_per_cov, n_layers, n_continuous_cov,
                                                          distribution):
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, distribution=distribution,
                                    n_continuous_cov=n_continuous_cov)
    tensors, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov, rate=COUNT_RATE[distribution])
    continuous = continuous_covariates(x, n_continuous_cov)
    tensors['extra_continuous_covs'] = continuous
    kl_weight = torch.tensor(0.5)
    reference.eval(), model.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        expected = reference(tensors, loss_kwargs={'kl_weight': kl_weight})[2]
        torch.manual_seed(3)
        terms = model.loss_terms(x, batch_one_hot, covariates, kl_weight, continuous_covariates=continuous)
        # The covariates matter: other values give another reconstruction loss
        torch.manual_seed(3)
        shifted = model.loss_terms(x, batch_one_hot, covariates, kl_weight, continuous_covariates=continuous + 1.0)
    assert torch.allclose(terms['reconstruction'], expected.reconstruction_loss['reconstruction_loss'], **TOLERANCE)
    assert torch.allclose(terms['kl'], expected.kl_local['kl_divergence_z'], **TOLERANCE)
    assert torch.allclose(terms['loss'], expected.loss, **TOLERANCE)
    assert not torch.allclose(shifted['reconstruction'], terms['reconstruction'], **TOLERANCE)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', CONTINUOUS_CONFIGS)
def test_training_step_matches_scvi_with_continuous_covariates(n_batch, n_cats_per_cov, n_layers, n_continuous_cov,
                                                               distribution):
    # One Adam step without dropout from the same weights: the same loss and the same updated weights
    reference, model = matched_pair(n_batch, n_cats_per_cov, n_layers, dropout_rate=0.0, distribution=distribution,
                                    n_continuous_cov=n_continuous_cov)
    tensors, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov, rate=COUNT_RATE[distribution])
    continuous = continuous_covariates(x, n_continuous_cov)
    tensors['extra_continuous_covs'] = continuous
    kl_weight = torch.tensor(5 / 400)

    reference_loss = train_step(reference, lambda: reference(tensors, loss_kwargs={'kl_weight': kl_weight})[2].loss)
    loss = train_step(model, lambda: model.loss_terms(x, batch_one_hot, covariates, kl_weight,
                                                      continuous_covariates=continuous)['loss'])
    assert torch.allclose(loss, reference_loss, **TOLERANCE)
    assert_matches_scvi_weights(model, reference)


def test_continuous_covariates_do_not_change_the_posterior():
    # The encoder does not see them (scvi-tools' encode_covariates=False): the same latents with or without
    torch.manual_seed(0)
    with_covariates = EtudeSCVI(N_GENES, 3, (), n_layers=2, n_continuous_cov=1, **ARCH)
    without = EtudeSCVI(N_GENES, 3, (), n_layers=2, **ARCH)
    without.load_state_dict({k: v for k, v in with_covariates.state_dict().items() if not k.startswith('decoder')},
                            strict=False)
    _, x, _, _ = make_batch(3, ())
    with_covariates.eval(), without.eval()
    with torch.no_grad():
        assert torch.equal(with_covariates.posterior(x).loc, without.posterior(x).loc)


# ---------------------------------------------------------------------------
# Likelihood: NB (default) or ZINB, which adds only a dropout head
# ---------------------------------------------------------------------------
def test_invalid_distribution_raises():
    # Another likelihood could exist later, so NotImplementedError, as the Composer raises; also when loading weights
    with pytest.raises(NotImplementedError, match='distribution'):
        EtudeSCVI(N_GENES, 3, distribution='poisson', **ARCH)
    with pytest.raises(NotImplementedError, match='distribution'):
        EtudeSCVI.state_dict_from_scvi({}, distribution='ZINB')


def test_zinb_adds_only_a_dropout_head():
    # NB is the default and has no dropout head; ZINB adds one linear layer from the decoder's hidden units to the genes,
    # named decoder_dropouts as Etude's ZINB head
    nb_state = EtudeSCVI(N_GENES, 3, (5,), n_layers=2, **ARCH).state_dict()
    zinb_state = EtudeSCVI(N_GENES, 3, (5,), n_layers=2, distribution='zinb', **ARCH).state_dict()
    assert nb_state.keys() == EtudeSCVI(N_GENES, 3, (5,), n_layers=2, distribution='nb', **ARCH).state_dict().keys()
    added = {k: tuple(v.shape) for k, v in zinb_state.items() if k not in nb_state}
    assert set(nb_state) < set(zinb_state)
    assert added == {'decoder_dropouts.weight': (N_GENES, ARCH['n_hidden']), 'decoder_dropouts.bias': (N_GENES,)}


def test_scvi_zinb_dropout_head_converts_to_decoder_dropouts():
    # scvi-tools' ZINB dropout head becomes decoder_dropouts, and the converted state_dict loads strictly
    reference = scvi_vae(3, (5,), 2, distribution='zinb')
    converted = EtudeSCVI.state_dict_from_scvi(reference.state_dict(), distribution='zinb')
    assert torch.equal(converted['decoder_dropouts.weight'], reference.state_dict()['decoder.px_dropout_decoder.weight'])
    model = EtudeSCVI(N_GENES, 3, (5,), n_layers=2, distribution='zinb', **ARCH)
    model.load_state_dict(converted, strict=True)


def test_zinb_log_likelihood_matches_formula():
    # log(pi + (1 - pi) * NB(0)) for zero counts and log(1 - pi) + log NB(x) for positive counts, pi = sigmoid(logit),
    # computed directly in float64 (log NB from the model's NB formula, which the scvi-tools comparisons check); also
    # for large logits of both signs
    model = EtudeSCVI(N_GENES, 1, distribution='zinb', **ARCH)
    g = torch.Generator().manual_seed(0)
    x = torch.poisson(torch.full((N_CELLS, N_GENES), 0.7), generator=g)
    mu = torch.exp(torch.randn(N_CELLS, N_GENES, generator=g))
    theta = torch.exp(torch.randn(N_CELLS, N_GENES, generator=g))
    logits = torch.randn(N_CELLS, N_GENES, generator=g) * 3
    logits[0, :] = 30.0
    logits[1, :] = -30.0

    # 1 - pi as sigmoid(-logit): computed as 1 - sigmoid(logit), it would lose its digits to cancellation for large logits
    x64, mu64, theta64 = x.double(), mu.double(), theta.double()
    pi, one_minus_pi = torch.sigmoid(logits.double()), torch.sigmoid(-logits.double())
    nb = model._nb_log_likelihood(x64, mu64, theta64)
    nb_zero = theta64 * (torch.log(theta64 + 1e-8) - torch.log(theta64 + mu64 + 1e-8))
    expected = torch.where(x64 == 0, torch.log(pi + one_minus_pi * torch.exp(nb_zero)), torch.log(one_minus_pi) + nb)
    loglik = model._zinb_log_likelihood(x, mu, theta, logits)
    assert torch.allclose(loglik.double(), expected, **TOLERANCE)


# ---------------------------------------------------------------------------
# Same initialization as scVI: the log inverse dispersion starts from a standard normal draw
# ---------------------------------------------------------------------------
def test_dispersion_starts_standard_normal():
    torch.manual_seed(0)
    model = EtudeSCVI(2000, 50, **ARCH)
    log_theta = model.state_dict()[[k for k in model.state_dict() if 'dispersion' in k][0]]
    assert log_theta.shape == (2000, 50)
    assert abs(log_theta.mean().item()) < 0.02 and abs(log_theta.std().item() - 1) < 0.02


# ---------------------------------------------------------------------------
# PIANO's augmented matrix: [counts | one-hot batch | one-hot of each other categorical covariate], as Composer builds it
# ---------------------------------------------------------------------------
def augmented_matrix(n_batch, n_cats_per_cov, seed=1):
    """The augmented matrix of make_batch's cells, with a column for every category (also of single-category covariates)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.poisson(torch.full((N_CELLS, N_GENES), 3.0), generator=g)
    batch = torch.randint(0, n_batch, (N_CELLS, 1), generator=g)
    cats = [torch.randint(0, n, (N_CELLS, 1), generator=g) for n in n_cats_per_cov]
    one_hots = [F.one_hot(c.squeeze(-1), n).float() for c, n in zip([batch, *cats], [n_batch, *n_cats_per_cov])]
    return torch.cat([x, *one_hots], dim=1)


@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_training_step_reads_augmented_matrix(n_batch, n_cats_per_cov, n_layers):
    # The same loss as loss_terms on the separate inputs, with per-batch sums of the per-cell terms for epoch averages
    torch.manual_seed(0)
    model = EtudeSCVI(N_GENES, n_batch, n_cats_per_cov, n_layers=n_layers, **ARCH)
    _, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov)
    kl_weight = torch.tensor(0.5)
    model.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        expected = model.loss_terms(x, batch_one_hot, covariates, kl_weight)
        torch.manual_seed(3)
        losses = model.training_step(augmented_matrix(n_batch, n_cats_per_cov), kl_weight, adv_weight=None)
    assert torch.equal(losses['loss'], expected['loss'])
    assert torch.equal(losses['reconstruction'], expected['reconstruction'].sum())
    assert torch.equal(losses['kl'], expected['kl'].sum())


@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', CONTINUOUS_CONFIGS)
def test_training_step_reads_continuous_covariates_from_augmented_matrix(n_batch, n_cats_per_cov, n_layers,
                                                                         n_continuous_cov):
    # Composer appends one column per continuous covariate after the categorical blocks
    torch.manual_seed(0)
    model = EtudeSCVI(N_GENES, n_batch, n_cats_per_cov, n_layers=n_layers, n_continuous_cov=n_continuous_cov, **ARCH)
    _, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov)
    continuous = continuous_covariates(x, n_continuous_cov)
    x_aug = torch.cat([augmented_matrix(n_batch, n_cats_per_cov), continuous], dim=1)
    kl_weight = torch.tensor(0.5)
    model.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        expected = model.loss_terms(x, batch_one_hot, covariates, kl_weight, continuous_covariates=continuous)
        torch.manual_seed(3)
        losses = model.training_step(x_aug, kl_weight)
    assert torch.equal(losses['loss'], expected['loss'])
    assert torch.equal(losses['reconstruction'], expected['reconstruction'].sum())


@pytest.mark.parametrize('dispersion', ['gene-batch', 'gene'])
@pytest.mark.parametrize('exact', [False, True])
def test_training_step_without_batch_column_is_one_batch(dispersion, exact):
    # Without the batch block (batch_key=None) the model reads every cell as in its one batch: the same losses as the
    # same weights given an all-ones batch column, with a categorical and a continuous covariate after it
    torch.manual_seed(0)
    kwargs = {'n_layers': 2, 'n_continuous_cov': 1, 'dispersion': dispersion, 'exact': exact, **ARCH}
    with_column = EtudeSCVI(N_GENES, 1, (5,), **kwargs)
    without_column = EtudeSCVI(N_GENES, 1, (5,), has_batch_column=False, **kwargs)
    without_column.load_state_dict(with_column.state_dict())
    x_aug = augmented_matrix(1, (5,))
    x_aug = torch.cat([x_aug, continuous_covariates(x_aug[:, :N_GENES], 1)], dim=1)
    batch_column = x_aug[:, N_GENES:N_GENES + 1]
    assert torch.equal(batch_column, torch.ones_like(batch_column))
    kl_weight = torch.tensor(0.5)
    with_column.eval()
    without_column.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        expected = with_column.training_step(x_aug, kl_weight)
        torch.manual_seed(3)
        losses = without_column.training_step(torch.cat([x_aug[:, :N_GENES], x_aug[:, N_GENES + 1:]], dim=1), kl_weight)
    assert all(torch.equal(losses[key], expected[key]) for key in ('loss', 'reconstruction', 'kl'))


def test_one_batch_inverse_dispersion_matches_the_one_hot_matmul():
    # With one batch, labeled cells take the only column of inverse dispersions and unlabeled cells (an all-zero row)
    # exp(0) = 1, as the one-hot matmul gives, in fast and exact mode
    torch.manual_seed(0)
    batch_one_hot = torch.ones(N_CELLS, 1)
    batch_one_hot[::3] = 0  # Unlabeled cells
    for exact in (False, True):
        model = EtudeSCVI(N_GENES, 1, exact=exact, **ARCH)
        nb_mu = torch.rand(N_CELLS, N_GENES)
        theta = model._inverse_dispersion(batch_one_hot, nb_mu)
        assert torch.equal(theta, torch.exp(batch_one_hot @ model.log_dispersion.T))


def test_no_batch_column_needs_one_batch():
    with pytest.raises(ValueError, match='n_batch=1'):
        EtudeSCVI(N_GENES, 3, has_batch_column=False, **ARCH)


@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers', CONFIGS)
def test_latent_representation_is_posterior_mean(n_batch, n_cats_per_cov, n_layers):
    torch.manual_seed(0)
    model = EtudeSCVI(N_GENES, n_batch, n_cats_per_cov, n_layers=n_layers, **ARCH)
    model.to(model.device)  # As the Composer does: batches go to model.device, the GPU when one is available
    x_aug = augmented_matrix(n_batch, n_cats_per_cov)
    batches = list(x_aug.split(16))  # Any iterable of augmented batches, as Composer's DataLoader
    model.train()
    latent = model.get_latent_representation(batches)
    assert model.training  # Restored after inference in eval mode
    model.eval()
    with torch.no_grad():
        expected = model.posterior(x_aug[:, :N_GENES].to(model.device)).loc.cpu()
    assert latent.shape == (N_CELLS, ARCH['latent_size'])
    assert torch.allclose(torch.from_numpy(latent), expected, **TOLERANCE)  # Minibatches vs all cells at once

    # mc_samples averages that many posterior draws, which differ from the mean
    sampled = model.get_latent_representation(batches, mc_samples=3)
    assert sampled.shape == latent.shape and not (sampled == latent).all()


# ---------------------------------------------------------------------------
# Fast compiled training: the KL in closed form, so the training step compiles into one graph
# ---------------------------------------------------------------------------
def test_kl_matches_torch_distributions():
    g = torch.Generator().manual_seed(0)
    mu = torch.randn(N_CELLS, ARCH['latent_size'], generator=g) * 2
    sigma = torch.exp(torch.randn(N_CELLS, ARCH['latent_size'], generator=g))
    expected = kl_divergence(Normal(mu, sigma), Normal(0.0, 1.0)).sum(dim=-1)
    kl = EtudeSCVI._kl_to_standard_normal(Normal(mu, sigma))
    assert kl.shape == (N_CELLS,)
    assert torch.allclose(kl, expected, **TOLERANCE)


@pytest.mark.parametrize('dispersion', ['gene-batch', 'gene'])
@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_training_step_compiles_into_one_graph(distribution, dispersion):
    # A fresh interpreter, as on the first training step: torch.distributions memoizes its KL lookup after an eager call,
    # which would hide a graph break from that lookup in this process
    code = '\n'.join([
        'import torch',
        'import torch.nn.functional as F',
        'from piano.models import EtudeSCVI',
        'torch.manual_seed(0)',
        f'model = EtudeSCVI(30, 3, n_hidden=16, latent_size=4, distribution={distribution!r}, dispersion={dispersion!r})',
        'x = torch.poisson(torch.full((64, 30), 3.0))',
        'x_aug = torch.cat([x, F.one_hot(torch.randint(0, 3, (64,)), 3).float()], dim=1)',
        'explanation = torch._dynamo.explain(model.training_step)(x_aug, torch.tensor(0.5))',
        'print(explanation.graph_count, explanation.graph_break_count)',
    ])
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ['1', '0']  # One graph, no graph breaks


# ---------------------------------------------------------------------------
# exact=True: bit for bit as scvi-tools 1.4.2's VAE, from the same seed (initial weights) and the same random state
# (training step); EXACT_CONFIGS adds continuous covariates (the last number) to CONFIGS' settings
# ---------------------------------------------------------------------------
EXACT_CONFIGS = [(3, (), 1, 0), (3, (5,), 2, 0), (1, (), 2, 0), (3, (1, 5), 2, 2)]


def exact_model(n_batch, n_cats_per_cov, n_layers, distribution, n_continuous_cov, dropout_rate=0.1,
                dispersion='gene-batch'):
    return EtudeSCVI(
        N_GENES, n_batch, n_cats_per_cov, n_layers=n_layers, dropout_rate=dropout_rate, distribution=distribution,
        n_continuous_cov=n_continuous_cov, exact=True, dispersion=dispersion, **ARCH,
    )


def assert_equals_scvi_weights(model, reference):
    """Every tensor of the model bit-identical to scvi-tools' (converted to the model's names)."""
    converted = EtudeSCVI.state_dict_from_scvi(reference.state_dict(), model.distribution, model.dispersion)
    state = model.state_dict()
    assert state.keys() == converted.keys()
    different = [k for k in state if not torch.equal(state[k], converted[k])]
    assert not different, f'tensors differ: {different}'


def assert_exact_initial_weights_equal_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution,
                                            dispersion='gene-batch'):
    # The same seed gives the same initial weights, and leaves torch's generator in the same state (training goes on
    # drawing from it), although EtudeSCVI keeps none of scvi-tools' unused layers
    torch.manual_seed(0)
    reference = scvi_vae(n_batch, n_cats_per_cov, n_layers, distribution=distribution, n_continuous_cov=n_continuous_cov,
                         dispersion=dispersion)
    reference_next_draw = torch.rand(8)
    torch.manual_seed(0)
    model = exact_model(n_batch, n_cats_per_cov, n_layers, distribution, n_continuous_cov, dispersion=dispersion)
    assert_equals_scvi_weights(model, reference)
    assert torch.equal(torch.rand(8), reference_next_draw)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', EXACT_CONFIGS)
def test_exact_initial_weights_equal_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution):
    assert_exact_initial_weights_equal_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', EXACT_CONFIGS)
def test_exact_initial_weights_equal_scvi_with_gene_dispersion(n_batch, n_cats_per_cov, n_layers, n_continuous_cov,
                                                               distribution):
    assert_exact_initial_weights_equal_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution,
                                            dispersion='gene')


def assert_exact_training_step_equals_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution, device,
                                           dispersion='gene-batch'):
    # Training mode with dropout: the same dropout masks and latent draw from the same random state, so the same loss
    # terms, and after an Adam step the same weights, bit for bit
    torch.manual_seed(0)
    reference = scvi_vae(n_batch, n_cats_per_cov, n_layers, distribution=distribution, n_continuous_cov=n_continuous_cov,
                         dispersion=dispersion)
    model = exact_model(n_batch, n_cats_per_cov, n_layers, distribution, n_continuous_cov, dispersion=dispersion)
    model.load_scvi_state_dict(reference.state_dict())
    reference, model = reference.to(device), model.to(device)
    tensors, x, batch_one_hot, covariates = make_batch(n_batch, n_cats_per_cov, device, rate=COUNT_RATE[distribution])
    continuous = continuous_covariates(x.cpu(), n_continuous_cov).to(device) if n_continuous_cov else None
    if continuous is not None:
        tensors['extra_continuous_covs'] = continuous
    kl_weight = torch.tensor(5 / 400, device=device)  # scVI's KL weight in epoch 5 of its 400-epoch warm-up

    outputs = {}
    def reference_loss():
        outputs['reference'] = reference(tensors, loss_kwargs={'kl_weight': kl_weight})[2]
        return outputs['reference'].loss
    def model_loss():
        outputs['model'] = model.loss_terms(x, batch_one_hot, covariates, kl_weight, continuous_covariates=continuous)
        return outputs['model']['loss']
    reference_loss_value = train_step(reference, reference_loss)
    loss = train_step(model, model_loss)

    assert torch.equal(loss, reference_loss_value)
    assert torch.equal(outputs['model']['reconstruction'], outputs['reference'].reconstruction_loss['reconstruction_loss'])
    assert torch.equal(outputs['model']['kl'], outputs['reference'].kl_local['kl_divergence_z'])
    # Every gradient (in the model's names), then the weights after the Adam step
    reference_gradients = EtudeSCVI.state_dict_from_scvi(
        {name: p.grad for name, p in reference.named_parameters() if p.grad is not None}, model.distribution,
        model.dispersion)
    gradients = {name: p.grad for name, p in model.named_parameters()}
    assert gradients.keys() == reference_gradients.keys()
    different = [name for name in gradients if not torch.equal(gradients[name], reference_gradients[name])]
    assert not different, f'gradients differ: {different}'
    assert_equals_scvi_weights(model, reference)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', EXACT_CONFIGS)
def test_exact_training_step_equals_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution):
    assert_exact_training_step_equals_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution, 'cpu')


@GPU
@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', EXACT_CONFIGS)
def test_exact_training_step_equals_scvi_on_gpu(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution):
    assert_exact_training_step_equals_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution, 'cuda')


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', EXACT_CONFIGS)
def test_exact_training_step_equals_scvi_with_gene_dispersion(n_batch, n_cats_per_cov, n_layers, n_continuous_cov,
                                                              distribution):
    assert_exact_training_step_equals_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution, 'cpu',
                                           dispersion='gene')


@GPU
@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
@pytest.mark.parametrize('n_batch, n_cats_per_cov, n_layers, n_continuous_cov', EXACT_CONFIGS)
def test_exact_training_step_equals_scvi_with_gene_dispersion_on_gpu(n_batch, n_cats_per_cov, n_layers, n_continuous_cov,
                                                                     distribution):
    assert_exact_training_step_equals_scvi(n_batch, n_cats_per_cov, n_layers, n_continuous_cov, distribution, 'cuda',
                                           dispersion='gene')


def test_exact_is_kept_with_the_model():
    # The flag is part of the model, so a pickled or copied model computes the same way
    model = EtudeSCVI(N_GENES, 3, exact=True, **ARCH)
    assert model.exact and not EtudeSCVI(N_GENES, 3, **ARCH).exact
    assert copy.deepcopy(model).exact
    # A model pickled before the flag existed reads the class default: not exact
    del model.exact
    assert model.exact is False


# ---------------------------------------------------------------------------
# Without scvi-tools: EtudeSCVI trains and does not import scvi-tools
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('dispersion', ['gene-batch', 'gene'])
@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_trains_a_few_steps(distribution, dispersion):
    torch.manual_seed(0)
    model = EtudeSCVI(N_GENES, 3, (5,), n_layers=3, distribution=distribution, dispersion=dispersion, **ARCH)
    _, x, batch_one_hot, covariates = make_batch(3, (5,), rate=COUNT_RATE[distribution])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, eps=0.01, weight_decay=1e-6)
    losses = []
    for _ in range(20):
        loss = model.loss_terms(x, batch_one_hot, covariates, torch.tensor(0.0))['loss']
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses))) and losses[-1] < losses[0]


def test_does_not_import_scvi_tools():
    # A fresh interpreter, run from the repository root so it imports this checkout of piano
    code = 'import sys, piano.models; print("scvi" in sys.modules)'
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'False'
