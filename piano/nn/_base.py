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

from abc import ABC, abstractmethod

from torch import nn

from . import _inference


class Etude(nn.Module, ABC):
    """A PIANO or scVI network. Each input row starts with input_size counts followed by encoded covariates."""

    @property
    def device(self):
        """The device of the module's parameters (all on one device), e.g. torch.device('cuda', 0)."""
        return next(self.parameters()).device

    @device.setter
    def device(self, value):
        raise AttributeError("A model's device is the device of its weights: move it with model.to(device)")

    @abstractmethod
    def posterior(self, x):
        """Return the latent distribution for a batch of raw gene counts."""

    def get_batch_latent_representation(self, x_aug, mc_samples=0):
        """Return each cell's posterior mean or the average of mc_samples draws."""
        posterior = self.posterior(x_aug[:, :self.input_size])
        latents = _inference.posterior_latents(posterior, mc_samples)
        return latents.mean(dim=0).cpu().numpy()

    def get_latent_representation(self, dataloader, mc_samples=0):
        """Return a NumPy array with one latent vector per cell in loader order."""
        with _inference.evaluation(self):
            return _inference.predict_in_batches(dataloader, self.device, self.get_batch_latent_representation,
                                                 exact=getattr(self, 'exact', False), mc_samples=mc_samples)

    def get_counterfactuals(self, dataloader, mask=None, counterfactuals=None, mc_samples=0):
        """Return expected counts in loader order. Networks without counterfactual support raise NotImplementedError."""
        raise NotImplementedError(f"{type(self).__name__} does not support counterfactual inference.")
