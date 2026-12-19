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

from contextlib import contextmanager

import numpy as np
import torch

from piano.utils.data import batch_on_device


def posterior_latents(posterior_dist, mc_samples):
    """Return the posterior mean or random draws with shape (1 or mc_samples, cells, latent dimensions)."""
    if mc_samples == 0:
        return posterior_dist.loc.unsqueeze(0)
    return posterior_dist.sample([mc_samples])

def batch_latents(posterior_dist, mc_samples):
    """Return one row per cell, averaging over draws in latent space."""
    return torch.mean(posterior_latents(posterior_dist, mc_samples), dim=0).cpu().numpy()

@contextmanager
def evaluation(network):
    """Run inference without gradients. As before, a failed call leaves the network in evaluation mode."""
    previously_training = network.training
    network.eval()
    with torch.no_grad():
        yield
    if previously_training:
        network.train()

def collect_batches(dataloader, device, predict, **kwargs):
    """Stack predictions in loader order, moving each augmented batch to the network's device."""
    rows = []
    for batch in dataloader:
        batch = batch_on_device(batch, device)
        rows.append(predict(batch, **kwargs))
    return np.vstack(rows)

def latent_representation(network, dataloader, mc_samples):
    """Collect each batch's latent representation under the network's evaluation settings."""
    with evaluation(network):
        return collect_batches(dataloader, network.device, network.get_batch_latent_representation,
                               mc_samples=mc_samples)
