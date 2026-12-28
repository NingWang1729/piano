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

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import NegativeBinomial, Normal
from torch.distributions.kl import _kl_normal_normal

from piano.core.config import validate_layer_norm_width
from . import _inference
from ._base import Etude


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


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -grad_output, None

def grad_reverse(x):
    return GradReverse.apply(x)

class _PianoMixin:
    """Encoder, decoder, and training step shared by the two PIANO parameterizations."""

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
        count_thinning: tuple[float, float] | None = None,
        input_dropout_rate: float = 0.0,
        layer_norm: bool = False,
        gene_availability: tuple[tuple[bool, ...], ...] | None = None,
        panel_dropout_rate: float = 0.0,
    ):
        super().__init__()

        # Save architecture (Must be Python ints)
        self.input_size = int(input_size)
        self.n_hidden = int(n_hidden)
        self.n_layers = int(n_layers)
        self.latent_size = int(latent_size)
        self.n_total_covariate_dims = int(n_total_covariate_dims)
        self.n_categorical_covariate_dims = int(n_categorical_covariate_dims)
        self.register_buffer('gene_availability', self._build_gene_availability(gene_availability, distribution))

        # Save hyperparameters
        self.dropout_rate = dropout_rate
        self.count_thinning = count_thinning
        self.input_dropout_rate = input_dropout_rate
        self.panel_dropout_rate = panel_dropout_rate
        self.decoder_dropout_rate = dropout_rate if decoder_dropout_rate is None else decoder_dropout_rate
        self.bn_eps = batchnorm_eps
        self.bn_moment = batchnorm_momentum
        self.epsilon = epsilon

        # Encoder layers
        layers = []
        normalization = self._build_normalization(layer_norm)
        layers.append(nn.Linear(self.input_size, self.n_hidden))
        layers.append(normalization)
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(p=self.dropout_rate))
        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(self.n_hidden, self.n_hidden))
            layers.append(self._build_normalization(layer_norm))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.dropout_rate))
        self.encoder_layers = nn.Sequential(*layers)
        self.encoder_mean = nn.Linear(self.n_hidden, self.latent_size)
        self.encoder_log_var = nn.Linear(self.n_hidden, self.latent_size)

        # Decoder layers
        layers = []
        layers.append(nn.Linear(self.latent_size + self.n_total_covariate_dims, self.n_hidden))
        layers.append(self._build_normalization(layer_norm))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(p=self.decoder_dropout_rate))
        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(self.n_hidden, self.n_hidden))
            layers.append(self._build_normalization(layer_norm))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.decoder_dropout_rate))
        self.decoder_layers = nn.Sequential(*layers)
        self.decoder_recon = nn.Linear(self.n_hidden, self.input_size)
        self.decoder_recon_act = nn.Softmax(dim=-1)

        self._init_glm()

        # Numerical stability
        self.max_logit = 20
        self.min_logit = -20
        self.max_mu_clip = 2e4
        self.max_ksi_clip = 1e8
        self.min_clip = 1e-8
        self.min_library_size = 1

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

        # Select the loss here so the compiled forward pass has no adversarial branch.
        self.adversarial = adversarial
        if self.adversarial:
            self._adversarial_loss = self._classifier_loss
            self.batch_classifier = nn.Sequential(
                nn.Linear(self.latent_size, self.n_hidden),
                nn.ReLU(),
                nn.Linear(self.n_hidden, self.n_categorical_covariate_dims),
            )
        else:
            self._adversarial_loss = self._zero_adversarial_loss
            self.batch_classifier = None

        self._augmentations = self._build_augmentations()
        # Select both operations once so the compiled training step has no branch.
        # None means every batch measures every gene. Otherwise the same mask excludes
        # unmeasured genes from the encoder input and the decoder likelihood.
        if self.gene_availability is None:
            self._parse_batch = self._parse_unmasked_batch
            self._reconstruction_losses = self._unmasked_decoder_losses
        else:
            self._parse_batch = self._parse_masked_batch
            self._reconstruction_losses = self._masked_decoder_losses

    def _build_gene_availability(self, panels, distribution):
        """Build a mask with one Boolean row per label of the first categorical covariate."""
        if panels is None:
            return None
        if not isinstance(self, EtudeMuTheta) or distribution != 'nb':
            raise NotImplementedError("gene_availability requires EtudeMuTheta with distribution='nb'")

        # The first categorical covariate is the batch. Its one-hot columns come first in
        # the covariate matrix, so the active column selects the corresponding mask row.
        # Other covariates can follow, so these widths only bound the number of batches.
        max_panels = min(self.n_categorical_covariate_dims, self.n_total_covariate_dims)
        if not isinstance(panels, tuple) or not 1 <= len(panels) <= max_panels:
            raise ValueError('gene_availability must have one row per panel in the first categorical covariate')
        # Columns follow the union of genes in model order. True means the batch
        # measured this gene, even if every cell in the batch has a count of zero.
        for row in panels:
            if not isinstance(row, tuple) or len(row) != self.input_size or not all(isinstance(v, bool) for v in row):
                raise ValueError(f'Each row of gene_availability must contain {self.input_size} Boolean values')

        # Check coverage down each column and across each row. Every gene needs a
        # batch that measures it, and every batch needs genes to normalize over.
        table = torch.tensor(panels, dtype=torch.bool)
        if not table.any(dim=0).all() or not table.any(dim=1).all():
            raise ValueError('Each gene and panel in gene_availability must have at least one measurement')

        # An all-True table is equivalent to omitting panels. Returning None selects
        # the unmasked decoder and avoids building a mask for every minibatch.
        return None if table.all() else table

    def _init_panel_dropout(self):
        """Store indices of distinct panels that hide at least one measured gene for each source label."""
        panel_mask = self.gene_availability
        if panel_mask is None:
            raise ValueError(f"panel_dropout_rate={self.panel_dropout_rate} needs distinct panels in gene_availability")
        # Deduplicate by gene membership in first-seen order so repeated batches
        # neither bias the draw nor change the order of choices for a fixed seed.
        first = {}
        for index, row in enumerate(panel_mask):
            first.setdefault(tuple(row.tolist()), index)
        representatives = torch.tensor(list(first.values()), device=panel_mask.device)
        # Count hidden genes per label and panel without building a labels by panels by genes tensor.
        hides = panel_mask.float() @ (~panel_mask[representatives]).float().T > 0
        # Sort the padding to the right. A source without eligible panels draws its own row.
        padded = torch.where(hides, representatives, len(panel_mask)).sort(dim=1).values
        own = torch.arange(len(panel_mask), device=panel_mask.device)
        choices = torch.where(padded == len(panel_mask), own[:, None], padded)
        self.register_buffer('hiding_panels', choices, persistent=False)
        self.register_buffer('hiding_panel_counts', hides.sum(dim=1).clamp_min(1), persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Prevent a checkpoint from changing which genes a panel measures, even with equal tensor shapes."""
        saved = state_dict.get(prefix + 'gene_availability')
        expected = self.gene_availability
        if saved is not None or expected is not None:
            if (expected is None or not isinstance(saved, torch.Tensor) or saved.dtype != torch.bool
                    or not torch.equal(saved.cpu(), expected.cpu())):
                raise ValueError('The saved gene_availability differs from this network. Use the original panels.')
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _build_normalization(self, layer_norm):
        """Build the normalization for one encoder or decoder hidden layer."""
        validate_layer_norm_width(self.n_hidden, layer_norm)  # Centering a single hidden unit always gives zero.
        batch_norm = nn.BatchNorm1d(self.n_hidden, eps=self.bn_eps, momentum=self.bn_moment)
        if not layer_norm:
            return batch_norm
        # Nesting changes the batch normalization weight names so load_weights detects a different architecture.
        return nn.Sequential(nn.LayerNorm(self.n_hidden, eps=self.bn_eps, elementwise_affine=False), batch_norm)

    def _init_glm(self):
        self.b_mu = nn.Parameter(torch.ones(1, self.input_size))  # Shape (1, G)
        self.w_mu_gene = nn.Parameter(torch.ones(self.input_size))  # Shape (G)
        self.w_mu_lib = nn.Parameter(torch.ones(1, self.input_size))  # Shape (1, G)
        self.w_mu_cov = nn.Parameter(torch.zeros(self.n_total_covariate_dims, self.input_size))  # Shape (B, G)
        self.b_psi = nn.Parameter(torch.ones(1, self.input_size))  # Shape (1, G)
        self.w_psi = nn.Parameter(torch.zeros(self.n_total_covariate_dims, self.input_size))  # Shape (B, G)

    def _parse_unmasked_batch(self, x_aug):
        """All genes are measured, so the decoder needs no mask."""
        counts = x_aug[:, :self.input_size]
        covariates = x_aug[:, self.input_size:]
        categorical = covariates[:, :self.n_categorical_covariate_dims]
        return counts, covariates, categorical, None

    def _validate_source_panels(self, x_aug):
        """Check source labels before prediction, including before counterfactual replacements."""
        labels = x_aug[:, self.input_size:self.input_size + self.gene_availability.shape[0]]
        if labels.shape[1] != self.gene_availability.shape[0]:
            raise ValueError('Include the original panel label for each cell')
        valid = ((labels == 0) | (labels == 1)).all(dim=1) & (labels.sum(dim=1) == 1)
        if not valid.all():
            raise ValueError('Each cell must have exactly one source panel')

    def _parse_masked_batch(self, x_aug):
        """Return a Boolean mask with True for each gene measured in each cell, including measured zeros."""
        covariates = x_aug[:, self.input_size:]
        categorical = covariates[:, :self.n_categorical_covariate_dims]
        labels = categorical[:, :self.gene_availability.shape[0]]
        measured_gene_mask = self.gene_availability[labels.argmax(dim=1)]
        counts = x_aug[:, :self.input_size].masked_fill(~measured_gene_mask, 0)
        return counts, covariates, categorical, measured_gene_mask

    def get_batch_latent_representation(self, x_aug, mc_samples=0):
        """Use all aligned query counts and mask placeholders in the stored training data."""
        # Explicit latent queries contain only model gene columns. Training batches append
        # covariates, including the original source label needed to mask padded counts.
        if self.gene_availability is not None and x_aug.shape[1] != self.input_size:
            self._validate_source_panels(x_aug)
            x_aug, _, _, _ = self._parse_masked_batch(x_aug)
        return super().get_batch_latent_representation(x_aug, mc_samples)

    def posterior(self, x):
        """
        Encode raw counts as a diagonal Gaussian in latent space.

        Overriding this method changes training, latent inference, and counterfactual prediction.
        """
        x_encoded = self.encoder_layers(torch.log1p(x))  # Shape (N, H)

        # Latent posterior distribution q(z | x)
        posterior_mu = self.encoder_mean(x_encoded)
        posterior_log_var = self.encoder_log_var(x_encoded)
        posterior_sigma = torch.clamp(
            torch.exp(0.5 * posterior_log_var), min=self.epsilon
        )  # Shape (N, Z)

        return Normal(posterior_mu, posterior_sigma)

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

    def _classifier_loss(self, posterior_latent, categorical_covariates_matrix, nll_loss):
        z_adv = grad_reverse(posterior_latent)
        batch_logits = self.batch_classifier(z_adv)
        return F.binary_cross_entropy_with_logits(batch_logits, categorical_covariates_matrix, reduction='sum')

    @staticmethod
    def _zero_adversarial_loss(posterior_latent, categorical_covariates_matrix, nll_loss):
        """Match the reconstruction loss's shape, dtype, and device when there is no classifier."""
        return torch.zeros_like(nll_loss)

    def _build_augmentations(self):
        """Select the encoder transformations once, in the order used during training."""
        augmentations = []
        if self.count_thinning is not None:
            augmentations.append(self._thin_counts)
        if self.input_dropout_rate:
            augmentations.append(self._drop_inputs)
        if self.panel_dropout_rate > 0:
            self._init_panel_dropout()
            augmentations.append(self._drop_panels)
        return tuple(augmentations)

    def _augment_counts(self, counts, covariates):
        for augment in self._augmentations:
            counts = augment(counts, covariates)
        return counts

    def _thin_counts(self, counts, covariates):
        """Thin integer counts independently for each cell and gene before encoding."""
        probabilities = torch.empty_like(counts).uniform_(*self.count_thinning)
        return torch.binomial(counts, probabilities)

    def _drop_inputs(self, counts, covariates):
        """Hide inputs without rescaling the surviving counts."""
        return counts.masked_fill(torch.rand_like(counts) < self.input_dropout_rate, 0)

    def _drop_panels(self, counts, covariates):
        """For each selected cell, keep only counts measured by a uniform draw from its hiding panels."""
        source = covariates[:, :self.gene_availability.shape[0]].argmax(dim=1)
        size = self.hiding_panel_counts[source]
        drop = torch.rand(len(counts), device=counts.device) < self.panel_dropout_rate
        # Multiplying a uniform draw by the number of choices can round up to that number.
        rank = (torch.rand(len(counts), device=counts.device) * size).long().clamp(max=size - 1)
        shown = self.gene_availability[self.hiding_panels[source, rank]]
        return counts.masked_fill(drop[:, None] & ~shown, 0)

    def _unmasked_decoder_losses(self, counts, covariates, measured_gene_mask, latent, posterior_dist):
        """Reconstruct all genes using each cell's total count."""
        library = counts.sum(dim=1, keepdim=True)
        x_bar, dropout_logits = self._decode_latent(latent, covariates)
        parameters = self._nb_parameters(x_bar, library, covariates)
        return {'nll': self._nll_loss(*parameters, counts, dropout_logits)}

    def forward(self, x_aug):
        """Compute losses without input augmentation, regardless of training mode.

        In both training and evaluation, pass validated batches with one source label per cell.
        Setup and prediction check labels outside the compiled path.
        """
        counts, covariates, categorical, measured_gene_mask = self._parse_batch(x_aug)
        return self._losses(counts, covariates, categorical, measured_gene_mask, encoder_counts=counts)

    def _losses(self, counts, covariates, categorical, measured_gene_mask, encoder_counts):
        """Encode the supplied inputs and reconstruct the original measured counts."""
        posterior_dist = self.posterior(encoder_counts)
        latent = posterior_dist.rsample()

        losses = self._reconstruction_losses(counts, covariates, measured_gene_mask, latent, posterior_dist)
        losses['kld'] = self._kld_loss(latent, posterior_dist)
        losses['adv'] = self._adversarial_loss(latent, categorical, losses['nll'])
        return losses

    def training_step(self, batch, kld_weight, adv_weight):
        """Apply configured input augmentation to the encoder only, regardless of module mode."""
        counts, covariates, categorical, measured_gene_mask = self._parse_batch(batch)
        encoder_counts = self._augment_counts(counts, covariates)
        losses_dict = self._losses(counts, covariates, categorical, measured_gene_mask, encoder_counts)
        nll_loss, kld_loss, adv_loss = losses_dict['nll'], losses_dict['kld'], losses_dict['adv']
        elbo_loss = (nll_loss + kld_loss * kld_weight)
        total_loss = elbo_loss + adv_loss * adv_weight
        ref_loss = nll_loss + kld_loss + adv_loss

        return {'total': total_loss, 'elbo': elbo_loss, 'nll': nll_loss, 'kld': kld_loss, 'adv': adv_loss, 'ref': ref_loss}

    def get_batch_counterfactuals(self, x_aug, mask_matrix=None, counterfactuals_matrix=None, mc_samples=0):
        """Decode expected counts using the original covariates or their masked replacements."""
        assert not ((mask_matrix is None) ^ (counterfactuals_matrix is None)), f"mask_matrix and covariates_matrix must be both None, or both not None, not {mask_matrix} and {counterfactuals_matrix}, respectively"

        if self.gene_availability is None:
            x_raw, original_covariates_matrix, _, _ = self._parse_unmasked_batch(x_aug)
            library = x_raw.sum(dim=1, keepdim=True)
        else:
            self._validate_source_panels(x_aug)
            x_raw, original_covariates_matrix, _, source_mask = self._parse_masked_batch(x_aug)

        if mask_matrix is None:
            covariates_matrix = original_covariates_matrix
        else:
            covariates_matrix = original_covariates_matrix * mask_matrix + counterfactuals_matrix

        posterior_dist = self.posterior(x_raw)
        latents = _inference.posterior_latents(posterior_dist, mc_samples)
        if self.gene_availability is not None:
            return self._masked_predictions(x_raw, source_mask, covariates_matrix, latents)

        # Decode the posterior mean (mc_samples=0), or average the expected counts decoded from mc_samples draws
        expected_counts_list = []
        for posterior_latent in latents:
            x_bar, zi_dropout_logits = self._decode_latent(posterior_latent, covariates_matrix)
            nb_mu = self._nb_mu(x_bar, library, covariates_matrix)
            expected_counts_list.append(self._expected_counts(nb_mu, zi_dropout_logits))  # ZINB gate applied per draw
        expected_counts = torch.mean(torch.stack(expected_counts_list), dim=0)  # Shape (N, G)

        return expected_counts.cpu().numpy()

    def get_counterfactuals(self, dataloader, mask=None, counterfactuals=None, mc_samples=0):
        """
        Reconstruct each cell or replace selected covariates before decoding.

        The mask and replacement values broadcast across cells. A retained covariate has mask 1 and value 0.
        A replaced covariate has mask 0 and its requested value.
        """
        assert not ((mask is None) ^ (counterfactuals is None)), f"mask and counterfactuals must be both None, or both not None, not {mask} and {counterfactuals}, respectively"
        with _inference.evaluation(self):
            if counterfactuals is not None:
                mask = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
                counterfactuals = torch.as_tensor(counterfactuals, dtype=torch.float32, device=self.device)
            return _inference.predict_in_batches(dataloader, self.device, self.get_batch_counterfactuals,
                                                 mask_matrix=mask, counterfactuals_matrix=counterfactuals,
                                                 mc_samples=mc_samples)

class EtudeKsiPsi(_PianoMixin, Etude):
    """PIANO with the ksi-psi parameterization of the negative binomial distribution."""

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

    def _nll_loss_nb(self, nb_ksi, nb_psi, x, zi_dropout_logits=None):
        return -NegativeBinomial(
            total_count=nb_ksi,  # Rate/overdispersion
            logits=nb_psi,  # Log-odds
            validate_args=False,
        ).log_prob(x).sum()

    def _nll_loss_zinb(self, nb_ksi, nb_psi, x, zi_dropout_logits=None):
        # nb_ksi: rate/overdispersion, nb_psi: log-odds
        return -_zinb_log_prob(nb_ksi, nb_psi, zi_dropout_logits, x).sum()

    def _nb_parameters(self, x_bar, library, covariates_matrix):
        """Return ksi and psi for the negative binomial loss."""
        nb_mu = self._nb_mu(x_bar, library, covariates_matrix)
        nb_psi = self._nb_psi(covariates_matrix)
        return self._nb_ksi(nb_mu, nb_psi), nb_psi

class EtudeMuTheta(_PianoMixin, Etude):
    """PIANO with the mean and inverse dispersion parameterization."""

    def _init_glm(self):
        # Keep the six frozen parameters and their order so existing state dictionaries still load.
        super()._init_glm()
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

    def _masked_decoder_shares(self, latent, covariates, measured_gene_mask):
        """Normalize over the genes measured on the requested panel."""
        decoded = self.decoder_layers(torch.cat([latent, covariates], dim=1))
        logits = self.decoder_recon(decoded)
        return self.decoder_recon_act(logits.masked_fill(~measured_gene_mask, -torch.inf))

    def _masked_decoder_losses(self, counts, covariates, measured_gene_mask, latent, posterior_dist):
        """Keep all measured genes, including measured zeros, in the reconstruction likelihood."""
        shares = self._masked_decoder_shares(latent, covariates, measured_gene_mask)
        library = counts.sum(dim=1, keepdim=True)
        mu, logtheta = self._nb_parameters(shares, library, covariates)
        log_prob = self._nb_log_prob(mu, logtheta, counts)
        return {'nll': -log_prob.masked_fill(~measured_gene_mask, 0).sum()}

    def _masked_predictions(self, counts, source_mask, covariates, latents):
        """Scale each draw to the observed total on genes shared by source and target panels."""
        # A mixture of labels supplies their union. The marginal supplies every gene.
        labels = covariates[:, :self.gene_availability.shape[0]]
        target_mask = (labels > 0).float() @ self.gene_availability.float() > 0
        shared = source_mask & target_mask
        total = counts.masked_fill(~shared, 0).sum(dim=1, keepdim=True, dtype=torch.float64)
        # Small shared mass can make a prediction large enough to overflow a float32 sum across draws.
        predictions = torch.zeros_like(counts, dtype=torch.float64)
        for latent in latents:
            shares = self._masked_decoder_shares(latent, covariates, target_mask).double()
            mass = shares.masked_fill(~shared, 0).sum(dim=1, keepdim=True)
            if not (torch.isfinite(mass) & (mass > 0)).all():
                raise RuntimeError('Choose a panel with positive decoded mass on genes shared with each source panel')
            predictions.add_(total * shares / mass)
        mean = (predictions / len(latents)).to(counts.dtype)
        if not torch.isfinite(mean).all():
            raise RuntimeError('Predicted counts overflowed. Choose a target with more mass on shared genes.')
        return mean.cpu().numpy()

    def _nb_log_prob(self, mu, logtheta, x):
        logtheta = torch.clamp(logtheta, self.min_logit, self.max_logit)  # Shape (N, G)
        theta = torch.clamp(torch.exp(logtheta), min=self.min_clip, max=self.max_ksi_clip)  # Shape (N, G)
        logits = torch.log(mu) - logtheta
        return NegativeBinomial(
            total_count=theta,  # Rate/overdispersion
            logits=logits,  # Log-odds
            validate_args=False,
        ).log_prob(x)

    def _nll_loss_nb(self, mu, logtheta, x, zi_dropout_logits=None):
        return -self._nb_log_prob(mu, logtheta, x).sum()

    def _nll_loss_zinb(self, mu, logtheta, x, zi_dropout_logits=None):
        logtheta = torch.clamp(logtheta, self.min_logit, self.max_logit)  # Shape (N, G)
        theta = torch.clamp(torch.exp(logtheta), min=self.min_clip, max=self.max_ksi_clip)  # Shape (N, G)
        logits = torch.log(mu) - logtheta
        # theta: rate/overdispersion, logits: log-odds
        return -_zinb_log_prob(theta, logits, zi_dropout_logits, x).sum()

    def _nb_parameters(self, x_bar, library, covariates_matrix):
        """Return mu and log theta for the negative binomial loss."""
        return self._nb_mu(x_bar, library), self._nb_logtheta(covariates_matrix)
