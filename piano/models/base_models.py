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

from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import NegativeBinomial, Normal
from torch.distributions.kl import _kl_normal_normal

from piano.models.base_modules import ModuleDevice, grad_reverse
from piano.utils.data import batch_on_device


def _zinb_log_prob(total_count, logits, gate_logits, x):
    """
    Elementwise log-likelihood of counts x under a zero-inflated negative binomial with dropout (gate) logits.

    Copies pyro 1.9.2's ZeroInflatedDistribution.log_prob (gate_logits branch) op for op, on top of torch's
    NegativeBinomial.log_prob, so it gives pyro's ZeroInflatedNegativeBinomial values and gradients (bit-identical in
    eager mode). It replaces building pyro's distribution on every forward, which broke the torch.compile graph.
    """
    # log((1 - gate) * P_NB(x)) - log(gate), with gate = sigmoid(gate_logits), as -gate_logits = log((1 - gate) / gate)
    nb_log_prob = NegativeBinomial(total_count=total_count, logits=logits, validate_args=False).log_prob(x)
    log_prob_minus_log_gate = -gate_logits + nb_log_prob

    # log(gate) = log(sigmoid(gate_logits))
    log_gate = -F.softplus(-gate_logits)

    # Zeros: log(gate + (1 - gate) * P_NB(0)) = softplus(above) + log(gate); non-zeros: log((1 - gate) * P_NB(x))
    zero_log_prob = F.softplus(log_prob_minus_log_gate) + log_gate
    return torch.where(x == 0, zero_log_prob, log_prob_minus_log_gate + log_gate)  # Shape (N, G)


class Etude(ModuleDevice, nn.Module):
    def __init__(
        self,

        # Model architecture
        input_size: int = 4096,  # Must be Python int
        n_hidden: int = 256,  # Must be Python int
        n_layers: int = 3,  # Must be Python int
        latent_size: int = 32,  # Must be Python int
        n_total_covariate_dims: int = 0,  # Must be Python int
        n_categorical_covariate_dims: int = 0,  # Must be Python int

        # Model hyperparameters
        dropout_rate: float = 0.1,         # Encoder layers only (the adversary has no dropout)
        decoder_dropout_rate: float | None = 0.0,  # Decoder layers; None: same as dropout_rate
        batchnorm_eps: float = 1e-5,       # Torch default is 1e-5
        batchnorm_momentum: float = 1e-1,  # Torch default is 1e-1
        epsilon: float = 1e-5,             # Torch default is 1e-5

        # Training mode
        distribution: Literal['nb', 'zinb'] = 'nb',
        adversarial: bool = True,
    ):
        super().__init__()

        # Save architecture (Must be Python ints)
        self.input_size = int(input_size)
        self.n_hidden = int(n_hidden)
        self.n_layers = int(n_layers)
        self.latent_size = int(latent_size)
        self.n_total_covariate_dims = int(n_total_covariate_dims)
        self.n_categorical_covariate_dims = int(n_categorical_covariate_dims)

        # Save hyperparameters
        self.dropout_rate = dropout_rate
        self.decoder_dropout_rate = dropout_rate if decoder_dropout_rate is None else decoder_dropout_rate
        self.bn_eps = batchnorm_eps
        self.bn_moment = batchnorm_momentum
        self.epsilon = epsilon

        # Encoder layers
        layers = []
        layers.append(nn.Linear(self.input_size, self.n_hidden))
        layers.append(nn.BatchNorm1d(self.n_hidden, eps=self.bn_eps, momentum=self.bn_moment))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(p=self.dropout_rate))
        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(self.n_hidden, self.n_hidden))
            layers.append(nn.BatchNorm1d(self.n_hidden, eps=self.bn_eps, momentum=self.bn_moment))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.dropout_rate))
        self.encoder_layers = nn.Sequential(*layers)
        self.encoder_mean = nn.Linear(self.n_hidden, self.latent_size)
        self.encoder_log_var = nn.Linear(self.n_hidden, self.latent_size)

        # Decoder layers
        layers = []
        layers.append(nn.Linear(self.latent_size + self.n_total_covariate_dims, self.n_hidden))
        layers.append(nn.BatchNorm1d(self.n_hidden, eps=self.bn_eps, momentum=self.bn_moment))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(p=self.decoder_dropout_rate))
        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(self.n_hidden, self.n_hidden))
            layers.append(nn.BatchNorm1d(self.n_hidden, eps=self.bn_eps, momentum=self.bn_moment))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.decoder_dropout_rate))
        self.decoder_layers = nn.Sequential(*layers)
        self.decoder_recon = nn.Linear(self.n_hidden, self.input_size)
        self.decoder_recon_act = nn.Softmax(dim=-1)

        # Initialize GLM weights
        self.b_mu = nn.Parameter(torch.ones(1, self.input_size))  # Shape (1, G)
        self.w_mu_gene = nn.Parameter(torch.ones(self.input_size))  # Shape (G)
        self.w_mu_lib = nn.Parameter(torch.ones(1, self.input_size))  # Shape (1, G)
        self.w_mu_cov = nn.Parameter(torch.zeros(self.n_total_covariate_dims, self.input_size))  # Shape (B, G)
        self.b_psi = nn.Parameter(torch.ones(1, self.input_size))  # Shape (1, G)
        self.w_psi = nn.Parameter(torch.zeros(self.n_total_covariate_dims, self.input_size))  # Shape (B, G)

        # Numerical stability
        self.max_logit = 20
        self.min_logit = -20
        self.max_mu_clip = 2e4
        self.max_ksi_clip = 1e8
        self.min_clip = 1e-8
        self.min_library_size = 2e2

        # Initialize distribution
        match distribution:
            case 'nb':
                self._decode_latent = self._decode_latent_nb
                self.decoder_dropouts = None
                self._nll_loss = self._nll_loss_nb
            case 'zinb':
                self._decode_latent = self._decode_latent_zinb
                self.decoder_dropouts = nn.Linear(self.n_hidden, self.input_size)
                self._nll_loss = self._nll_loss_zinb
            case _:
                raise NotImplementedError('ERROR: Only NB and ZINB distributions are currently supported')

        # Initialize adversarial training mode
        self.adversarial = adversarial
        if self.adversarial:
            self.forward = self._forward_adv
            self.batch_classifier = nn.Sequential(
                nn.Linear(self.latent_size, self.n_hidden),
                nn.ReLU(),
                nn.Linear(self.n_hidden, self.n_categorical_covariate_dims),
            )
        else:
            self.forward = self._forward_no_adv
            self.batch_classifier = None

    def _parse_augmented_matrix(self, x_aug):
        # Extract gene data and covariates from [X_genes; X_covariates]
        x_raw = x_aug[:, :self.input_size]
        covariates_matrix = x_aug[:, self.input_size:] #.contiguous()
        categorical_covariates_matrix = x_aug[:, self.input_size:self.input_size + self.n_categorical_covariate_dims] #.contiguous()

        # Save library size for to scale decoder softmax output for reconstruction
        library = torch.sum(x_raw, dim=1, keepdim=True)  # Shape (N, 1)

        return x_raw, covariates_matrix, categorical_covariates_matrix, library

    def _prepare_encoder_input(self, x_raw):
        # Log1p transformation for stability
        return torch.log1p(x_raw)  # Shape (N, G)

    def _encode_latent(self, x):
        # Run inference
        x_encoded = self.encoder_layers(x)  # Shape (N, H)

        # Latent posterior distribution q(z | x)
        posterior_mu = self.encoder_mean(x_encoded)
        posterior_log_var = self.encoder_log_var(x_encoded)
        posterior_sigma = torch.clamp(
            torch.exp(0.5 * posterior_log_var), min=self.epsilon
        )  # Shape (N, Z)

        # Construct posterior distribution
        posterior_dist = Normal(posterior_mu, posterior_sigma)

        return posterior_dist

    def _decode_latent_nb(self, posterior_latent, covariates_matrix):
        x_decoded = torch.cat([posterior_latent, covariates_matrix], dim=1)  # Shape (N, Z + B)
        x_decoded = self.decoder_layers(x_decoded)  # Shape (N, H)
        x_bar = self.decoder_recon(x_decoded)  # Shape (N, G)
        x_bar = self.decoder_recon_act(x_bar)  # Shape (N, G)
        zi_dropout_logits = None

        return x_bar, zi_dropout_logits

    def _decode_latent_zinb(self, posterior_latent, covariates_matrix, min_logit: int = -20, max_logit: int = 20):
        x_decoded = torch.cat([posterior_latent, covariates_matrix], dim=1)  # Shape (N, Z + B)
        x_decoded = self.decoder_layers(x_decoded)  # Shape (N, H)
        x_bar = self.decoder_recon(x_decoded)  # Shape (N, G)
        x_bar = self.decoder_recon_act(x_bar)  # Shape (N, G)
        zi_dropout_logits = torch.clamp(self.decoder_dropouts(x_decoded), min_logit, max_logit)

        return x_bar, zi_dropout_logits

    def _nb_mu(self, x_bar, library, covariates_matrix):
        return torch.clamp(
            torch.exp(
                torch.clamp(
                    (
                        self.b_mu  # Shape (1, G)
                        + torch.log(torch.clamp(x_bar, min=self.min_clip)) * self.w_mu_gene  # Shape (N, G) * (G)
                        + torch.log(torch.clamp(library, min=self.min_library_size)) * self.w_mu_lib  # Shape (N, 1) @ (1, G)
                        + covariates_matrix @ self.w_mu_cov  # Shape (N, B) @ (B, G)
                    ),
                    min=self.min_logit,  # Numerical stability
                    max=self.max_logit,  # Numerical stability
                )
            ),
            min=self.min_clip,  # Numerical stability
            max=self.max_mu_clip,  # Numerical stability
        )  # Shape (N, G)

    def _nb_psi(self, covariates_matrix):
        return torch.clamp(
            (
                self.b_psi  # Shape (1, G)
                + covariates_matrix @ self.w_psi  # Shape (N, B) @ (B, G)
            ),
            min=self.min_logit,  # Numerical stability
            max=self.max_logit,  # Numerical stability
        )  # Shape (N, G)

    def _nb_ksi(self, nb_mu, nb_psi):
        return torch.clamp(
            nb_mu * torch.exp(-nb_psi),
            min=self.min_clip,  # Numerical stability
            max=self.max_ksi_clip,  # Numerical stability
        )  # Shape (N, G)

    def _expected_counts(self, nb_mu, zi_dropout_logits):
        """
        Expected counts of the (ZI)NB: the NB mean for NB, and for ZINB the NB mean times one minus the dropout (gate)
        probability, as pyro's ZeroInflatedNegativeBinomial.mean. sigmoid(-logits) is 1 - sigmoid(logits).
        """
        if zi_dropout_logits is None:
            return nb_mu  # Shape (N, G)
        return nb_mu * torch.sigmoid(-zi_dropout_logits)  # Shape (N, G)

    def _kld_loss(self, posterior_latent, posterior_dist):
        prior_dist = Normal(torch.zeros_like(posterior_latent), torch.ones_like(posterior_latent))
        return _kl_normal_normal(posterior_dist, prior_dist).sum()  # Shape (N, Z)

    def _nll_loss_nb(self, nb_ksi, nb_psi, x, zi_dropout_logits=None):
        return -NegativeBinomial(
            total_count=nb_ksi,  # Rate/overdispersion
            logits=nb_psi,  # Log-odds
            validate_args=False,
        ).log_prob(x).sum()

    def _nll_loss_zinb(self, nb_ksi, nb_psi, x, zi_dropout_logits=None):
        # nb_ksi: rate/overdispersion, nb_psi: log-odds
        return -_zinb_log_prob(nb_ksi, nb_psi, zi_dropout_logits, x).sum()

    def _adv_loss(self, posterior_latent, categorical_covariates_matrix):
        z_adv = grad_reverse(posterior_latent)
        batch_logits = self.batch_classifier(z_adv)
        return F.binary_cross_entropy_with_logits(batch_logits, categorical_covariates_matrix, reduction='sum')

    def _forward_adv(self, x_aug):
        # Parse augmented matrix
        x_raw, covariates_matrix, categorical_covariates_matrix, library = self._parse_augmented_matrix(x_aug)
        x_log_padded = self._prepare_encoder_input(x_raw)
        # Encode data to isotropic Gaussian latent space
        posterior_dist = self._encode_latent(x_log_padded)  # Normal(posterior_mu, posterior_sigma)
        # Reparameterization trick
        posterior_latent = posterior_dist.rsample()  # Shape (N, Z)
        # Run generative model
        x_bar, zi_dropout_logits = self._decode_latent(posterior_latent, covariates_matrix)
        # Parameterize (ZI)NB
        nb_mu = self._nb_mu(x_bar, library, covariates_matrix)
        nb_psi = self._nb_psi(covariates_matrix)
        nb_ksi = self._nb_ksi(nb_mu, nb_psi)
        # Calculate losses
        kld_loss = self._kld_loss(posterior_latent, posterior_dist)
        nll_loss = self._nll_loss(nb_ksi, nb_psi, x_raw, zi_dropout_logits)
        adv_loss = self._adv_loss(posterior_latent, categorical_covariates_matrix)

        return {'nll': nll_loss, 'kld': kld_loss, 'adv': adv_loss}

    def _forward_no_adv(self, x_aug):
        # Parse augmented matrix
        x_raw, covariates_matrix, categorical_covariates_matrix, library = self._parse_augmented_matrix(x_aug)
        x_log_padded = self._prepare_encoder_input(x_raw)
        # Encode data to isotropic Gaussian latent space
        posterior_dist = self._encode_latent(x_log_padded)  # Normal(posterior_mu, posterior_sigma)
        # Reparameterization trick
        posterior_latent = posterior_dist.rsample()  # Shape (N, Z)
        # Run generative model
        x_bar, zi_dropout_logits = self._decode_latent(posterior_latent, covariates_matrix)
        # Parameterize (ZI)NB
        nb_mu = self._nb_mu(x_bar, library, covariates_matrix)
        nb_psi = self._nb_psi(covariates_matrix)
        nb_ksi = self._nb_ksi(nb_mu, nb_psi)
        # Calculate losses
        kld_loss = self._kld_loss(posterior_latent, posterior_dist)
        nll_loss = self._nll_loss(nb_ksi, nb_psi, x_raw, zi_dropout_logits)

        return {'nll': nll_loss, 'kld': kld_loss, 'adv': torch.zeros_like(nll_loss)}

    def training_step(self, batch, kld_weight, adv_weight):
        losses_dict = self.forward(batch)
        nll_loss, kld_loss, adv_loss = losses_dict['nll'], losses_dict['kld'], losses_dict['adv']
        elbo_loss = (nll_loss + kld_loss * kld_weight)
        total_loss = elbo_loss + adv_loss * adv_weight
        ref_loss = nll_loss + kld_loss + adv_loss

        return {'total': total_loss, 'elbo': elbo_loss, 'nll': nll_loss, 'kld': kld_loss, 'adv': adv_loss, 'ref': ref_loss}

    @staticmethod
    def _posterior_latents(posterior_dist, mc_samples):
        """
        Latents to use from each cell's posterior: its mean if mc_samples is 0, else mc_samples random draws.

        The mean is deterministic and keeps each cell's neighbours; a draw moves each cell by about its posterior standard
        deviation, so neighbourhoods change from call to call. Shape (1 or mc_samples, N, Z).
        """
        if mc_samples == 0:
            return posterior_dist.loc.unsqueeze(0)
        return posterior_dist.sample([mc_samples])

    def get_batch_latent_representation(self, x_aug, mc_samples=0):
        # Parse augmented matrix
        x_raw, covariates_matrix, categorical_covariates_matrix, library = self._parse_augmented_matrix(x_aug)
        x_log_padded = self._prepare_encoder_input(x_raw)
        # Encode data to isotropic Gaussian latent space
        posterior_dist = self._encode_latent(x_log_padded)  # Normal(posterior_mu, posterior_sigma)
        # The posterior mean (mc_samples=0), or the average of mc_samples draws (one draw for mc_samples=1)
        posterior_latent = torch.mean(self._posterior_latents(posterior_dist, mc_samples), dim=0)  # Shape (N, Z)

        # Return latent space
        return posterior_latent.cpu().numpy()

    def get_latent_representation(self, dataloader, mc_samples=0):
        previously_training = self.training
        self.eval()

        # Sample latent space representations
        latent_space_representations_list = []
        with torch.no_grad():
            for batch in dataloader:
                batch = batch_on_device(batch, self.device)  # Copies; widens counts sent as stored (on a GPU)
                posterior_latent = self.get_batch_latent_representation(
                    batch,
                    mc_samples=mc_samples,
                )
                latent_space_representations_list.append(posterior_latent)
        latent_space_representations = np.vstack(latent_space_representations_list)

        if previously_training:
            self.train()
        return latent_space_representations

    def get_batch_counterfactuals(self, x_aug, mask_matrix=None, counterfactuals_matrix=None, mc_samples=0):
        """
        This function applies a mask, which is multiplied with the original covariates to select which original values to keep.
        The counterfactual covariates matrix is added to the masked original covariates to produce the final covariates matrix.
        Covariate keys not specified in the covariates_dict are not updated, in which case the original covariate values are used.
            I.e., covariates_used = original_covariates * mask + counterfactual_covariates * (1 - mask)
            Note: the current implementation sets counterfactual_covariates that are NOT changed to 0s, so multiplying by (1 - mask) is a no-op.
            The counterfactuals passed in will only have non-zeros in the columns that are masked out, so it can be directly added without masking.
        """
        assert not ((mask_matrix is None) ^ (counterfactuals_matrix is None)), f"mask_matrix and covariates_matrix must be both None, or both not None, not {mask_matrix} and {counterfactuals_matrix}, respectively"

        # Parse augmented matrix
        x_raw, original_covariates_matrix, original_categorical_covariates_matrix, library = self._parse_augmented_matrix(x_aug)
        x_log_padded = self._prepare_encoder_input(x_raw)

        if mask_matrix is None:
            covariates_matrix = original_covariates_matrix   # Get reconstruction by default 
        else:
            covariates_matrix = original_covariates_matrix * mask_matrix + counterfactuals_matrix

        # Encode data to isotropic Gaussian latent space
        posterior_dist = self._encode_latent(x_log_padded)  # Normal(posterior_mu, posterior_sigma)
        # Decode the posterior mean (mc_samples=0), or average the expected counts decoded from mc_samples draws
        expected_counts_list = []
        for posterior_latent in self._posterior_latents(posterior_dist, mc_samples):
            x_bar, zi_dropout_logits = self._decode_latent(posterior_latent, covariates_matrix)
            nb_mu = self._nb_mu(x_bar, library, covariates_matrix)
            expected_counts_list.append(self._expected_counts(nb_mu, zi_dropout_logits))  # ZINB gate applied per draw
        expected_counts = torch.mean(torch.stack(expected_counts_list), dim=0)  # Shape (N, G)

        return expected_counts.cpu().numpy()

    def get_counterfactuals(self, dataloader, mask=None, counterfactuals=None, mc_samples=0):
        """
        This function applies a mask, which is multiplied with the original covariates to select which original values to keep.
        The counterfactual covariates matrix is added to the masked original covariates to produce the final covariates matrix.
        Covariate keys not specified in the covariates_dict are not updated, in which case the original covariate values are used.
            I.e., covariates_used = original_covariates * mask + counterfactual_covariates * (1 - mask)
            Note: the current implementation sets counterfactual_covariates that are NOT changed to 0s, so multiplying by (1 - mask) is a no-op.
            The counterfactuals passed in will only have non-zeros in the columns that are masked out, so it can be directly added without masking.
        """
        assert not ((mask is None) ^ (counterfactuals is None)), f"mask and counterfactuals must be both None, or both not None, not {mask} and {counterfactuals}, respectively"
        previously_training = self.training
        self.eval()

        # Sample latent space representations
        counterfactuals_list = []
        with torch.no_grad():
            if counterfactuals is not None:
                mask = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
                counterfactuals = torch.as_tensor(counterfactuals, dtype=torch.float32, device=self.device)
            for batch in dataloader:
                batch = batch_on_device(batch, self.device)  # Copies; widens counts sent as stored (on a GPU)
                if counterfactuals is not None:
                    mask_matrix = mask.unsqueeze(0).expand(batch.shape[0], -1)
                    counterfactuals_matrix = counterfactuals.unsqueeze(0).expand(batch.shape[0], -1)
                else:
                    mask_matrix = None
                    counterfactuals_matrix = None
                counterfactuals_list.append(self.get_batch_counterfactuals(batch, mask_matrix=mask_matrix, counterfactuals_matrix=counterfactuals_matrix, mc_samples=mc_samples))
        counterfactual_counts = np.vstack(counterfactuals_list)

        if previously_training:
            self.train()

        return counterfactual_counts

class EtudeMuTheta(Etude):
    def __init__(
        self,

        # Model architecture
        input_size: int = 4096,  # Must be Python int
        n_hidden: int = 256,  # Must be Python int
        n_layers: int = 3,  # Must be Python int
        latent_size: int = 32,  # Must be Python int
        n_total_covariate_dims: int = 0,  # Must be Python int
        n_categorical_covariate_dims: int = 0,  # Must be Python int

        # Model hyperparameters
        dropout_rate: float = 0.1,         # Encoder layers only (the adversary has no dropout)
        decoder_dropout_rate: float | None = 0.0,  # Decoder layers; None: same as dropout_rate
        batchnorm_eps: float = 1e-5,       # Torch default is 1e-5
        batchnorm_momentum: float = 1e-1,  # Torch default is 1e-1
        epsilon: float = 1e-5,             # Torch default is 1e-5

        # Training mode
        distribution: Literal['nb', 'zinb'] = 'nb',
        adversarial: bool = True,
    ):
        super().__init__(
            input_size=input_size,
            n_hidden=n_hidden,
            n_layers=n_layers,
            latent_size=latent_size,
            n_total_covariate_dims=n_total_covariate_dims,
            n_categorical_covariate_dims=n_categorical_covariate_dims,
            dropout_rate=dropout_rate,
            decoder_dropout_rate=decoder_dropout_rate,
            batchnorm_eps=batchnorm_eps,
            batchnorm_momentum=batchnorm_momentum,
            epsilon=epsilon,
            distribution=distribution,
            adversarial=adversarial,
        )

        # Initialize (and override) GLM weights
        self.b_theta = nn.Parameter(torch.ones(1, self.input_size))  # Shape (1, G)
        self.w_theta = nn.Parameter(torch.zeros(self.n_total_covariate_dims, self.input_size))  # Shape (B, G)
        for p in [self.b_mu, self.w_mu_gene, self.w_mu_lib, self.w_mu_cov, self.b_psi, self.w_psi]:
            p.requires_grad_(False)

    def _nb_mu(self, x_bar, library, covariates_matrix=None):
        return torch.clamp(
            library * x_bar,
            min=self.min_clip,  # Numerical stability
        )  # Shape (N, G)

    def _nb_logtheta(self, covariates_matrix):
        return (
                self.b_theta  # Shape (1, G)
                + covariates_matrix @ self.w_theta  # Shape (N, B) @ (B, G)
            )  # Shape (N, G)

    def _nll_loss_nb(self, mu, logtheta, x, zi_dropout_logits=None):
        logtheta = torch.clamp(logtheta, self.min_logit, self.max_logit)  # Shape (N, G)
        theta = torch.clamp(torch.exp(logtheta), min=self.min_clip, max=self.max_ksi_clip)  # Shape (N, G)
        logits = torch.log(mu) - logtheta
        return -NegativeBinomial(
            total_count=theta,  # Rate/overdispersion
            logits=logits,  # Log-odds
            validate_args=False,
        ).log_prob(x).sum()

    def _nll_loss_zinb(self, mu, logtheta, x, zi_dropout_logits=None):
        logtheta = torch.clamp(logtheta, self.min_logit, self.max_logit)  # Shape (N, G)
        theta = torch.clamp(torch.exp(logtheta), min=self.min_clip, max=self.max_ksi_clip)  # Shape (N, G)
        logits = torch.log(mu) - logtheta
        # theta: rate/overdispersion, logits: log-odds
        return -_zinb_log_prob(theta, logits, zi_dropout_logits, x).sum()

    def _forward_adv(self, x_aug):
        # Parse augmented matrix
        x_raw, covariates_matrix, categorical_covariates_matrix, library = self._parse_augmented_matrix(x_aug)
        x_log_padded = self._prepare_encoder_input(x_raw)
        # Encode data to isotropic Gaussian latent space
        posterior_dist = self._encode_latent(x_log_padded)  # Normal(posterior_mu, posterior_sigma)
        # Reparameterization trick
        posterior_latent = posterior_dist.rsample()  # Shape (N, Z)
        # Run generative model
        x_bar, zi_dropout_logits = self._decode_latent(posterior_latent, covariates_matrix)
        # Parameterize (ZI)NB
        nb_mu = self._nb_mu(x_bar, library)
        nb_logtheta = self._nb_logtheta(covariates_matrix)
        # Calculate losses
        kld_loss = self._kld_loss(posterior_latent, posterior_dist)
        nll_loss = self._nll_loss(nb_mu, nb_logtheta, x_raw, zi_dropout_logits)
        adv_loss = self._adv_loss(posterior_latent, categorical_covariates_matrix)

        return {'nll': nll_loss, 'kld': kld_loss, 'adv': adv_loss}

    def _forward_no_adv(self, x_aug):
        # Parse augmented matrix
        x_raw, covariates_matrix, categorical_covariates_matrix, library = self._parse_augmented_matrix(x_aug)
        x_log_padded = self._prepare_encoder_input(x_raw)
        # Encode data to isotropic Gaussian latent space
        posterior_dist = self._encode_latent(x_log_padded)  # Normal(posterior_mu, posterior_sigma)
        # Reparameterization trick
        posterior_latent = posterior_dist.rsample()  # Shape (N, Z)
        # Run generative model
        x_bar, zi_dropout_logits = self._decode_latent(posterior_latent, covariates_matrix)
        # Parameterize (ZI)NB
        nb_mu = self._nb_mu(x_bar, library)
        nb_logtheta = self._nb_logtheta(covariates_matrix)
        # Calculate losses
        kld_loss = self._kld_loss(posterior_latent, posterior_dist)
        nll_loss = self._nll_loss(nb_mu, nb_logtheta, x_raw, zi_dropout_logits)

        return {'nll': nll_loss, 'kld': kld_loss, 'adv': torch.zeros_like(nll_loss)}

    def get_batch_counterfactuals(self, x_aug, mask_matrix=None, counterfactuals_matrix=None, mc_samples=0):
        assert not ((mask_matrix is None) ^ (counterfactuals_matrix is None)), f"mask_matrix and covariates_matrix must be both None, or both not None, not {mask_matrix} and {counterfactuals_matrix}, respectively"

        # Parse augmented matrix
        x_raw, original_covariates_matrix, original_categorical_covariates_matrix, library = self._parse_augmented_matrix(x_aug)
        x_log_padded = self._prepare_encoder_input(x_raw)

        if mask_matrix is None:
            covariates_matrix = original_covariates_matrix   # Get reconstruction by default 
        else:
            covariates_matrix = original_covariates_matrix * mask_matrix + counterfactuals_matrix

        # Encode data to isotropic Gaussian latent space
        posterior_dist = self._encode_latent(x_log_padded)  # Normal(posterior_mu, posterior_sigma)
        # Decode the posterior mean (mc_samples=0), or average the expected counts decoded from mc_samples draws
        expected_counts_list = []
        for posterior_latent in self._posterior_latents(posterior_dist, mc_samples):
            x_bar, zi_dropout_logits = self._decode_latent(posterior_latent, covariates_matrix)
            nb_mu = self._nb_mu(x_bar, library)
            expected_counts_list.append(self._expected_counts(nb_mu, zi_dropout_logits))  # ZINB gate applied per draw
        expected_counts = torch.mean(torch.stack(expected_counts_list), dim=0)  # Shape (N, G)

        return expected_counts.cpu().numpy()
