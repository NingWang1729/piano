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
from operator import length_hint

import numpy as np
import torch

from piano.utils.data import batch_on_device


def posterior_latents(posterior_dist, mc_samples):
    """Return the posterior mean or random draws with shape (1 or mc_samples, cells, latent dimensions)."""
    if mc_samples == 0:
        return posterior_dist.loc.unsqueeze(0)
    return posterior_dist.sample([mc_samples])

@contextmanager
def evaluation(network):
    """Run inference without gradients. As before, a failed call leaves the network in evaluation mode."""
    previously_training = network.training
    network.eval()
    with torch.no_grad():
        yield
    if previously_training:
        network.train()

def predict_in_batches(dataloader, device, predict, *, exact=False, **kwargs):
    """Let a loader place independent predictions or fill one array in iteration order."""
    def predict_batch(batch):
        return predict(batch_on_device(batch, device), **kwargs)

    # A storage-aware reader can regroup independent cells and put predictions back in
    # request order. Regrouping would change which random draws each cell receives.
    mapper = getattr(dataloader, 'map_batches', None)
    if callable(mapper) and not kwargs.get('mc_samples') and not exact:
        return mapper(predict_batch)

    # Model loaders cover the dataset once. External iterators may omit a size or sample more rows.
    result = None
    used = 0
    for batch in dataloader:
        values = predict_batch(batch)
        end = used + len(values)
        if result is None:
            # Infer the trailing dimensions from the first prediction. The dataset size is
            # only a hint because a sampler can repeat cells or omit the last batch.
            capacity = max(end, length_hint(getattr(dataloader, 'dataset', ())))
            result = np.empty((capacity, *values.shape[1:]), dtype=values.dtype)
        elif end > len(result):
            # An iterator of unknown length may outgrow the buffer. Doubling capacity
            # avoids copying all prior predictions on every batch.
            result.resize((max(end, 2 * len(result)), *result.shape[1:]))
        result[used:end] = values
        used = end
    if result is None:
        raise ValueError("dataloader yielded 0 batches. Supply a dataloader that yields at least one batch.")
    return result if used == len(result) else result[:used]
