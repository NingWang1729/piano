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
import torch

from piano._warnings import warn

# Composer settings in scVI mode (Composer(mode='scvi')) when not passed: those of scvi.model.SCVI and its train() in
# scvi-tools 1.4.2, except the architecture (PIANO mode's), the batch size and the matmul precision (larger and faster,
# with equivalent results). max_epochs is scvi_max_epochs(number of cells). The Composer trains on every gene it is
# given in both modes, as scVI does
SCVI_DEFAULTS = {
    # PIANO mode's network: 3 hidden layers of 256 units and 32 latent dimensions, larger than scvi-tools' default of
    # 1 x 128 with 10, which is rarely used as is; for larger datasets such as whole-brain integrations, 4 x 512 is
    # recommended
    'n_hidden': 256,
    'n_layers': 3,
    'latent_size': 32,
    'adversarial': False,
    'batch_size': 512,  # scvi-tools: 128
    'lr': 1e-3,
    'weight_decay': 1e-6,
    'max_kld_weight': 1.0,
    'n_annealing_epochs': 400,
    'drop_last': False,
    'early_stopping': False,
    'min_delta': 0.0,
    'patience': 45,
    'matmul_precision': 'high',  # TF32 on Ampere and newer GPUs; scvi-tools trains in FP32
    # scvi-tools' batch normalization constants, and its var_eps, added to the posterior variance
    'batchnorm_eps': 1e-3,
    'batchnorm_momentum': 0.01,
    'epsilon': 1e-4,
}

# Exact scVI mode (Composer(mode='scvi', exact=True)), bit-identical to scvi-tools: its defaults are SCVI_DEFAULTS but for
# the matmul precision, FP32 as in scvi-tools (compile_model defaults to False there too, see Composer)
EXACT_SCVI_DEFAULTS = {**SCVI_DEFAULTS, 'matmul_precision': 'highest'}

# Cells per minibatch of scvi-tools' get_latent_representation (scvi.settings.batch_size), which exact scVI mode uses
SCVI_INFERENCE_BATCH_SIZE = 128

# The fraction of the cells scVI's default split (train_size=None) trains on; it keeps the rest for validation
SCVI_TRAIN_FRACTION = 0.9

# Adam's epsilon in scVI's optimizer; large next to PyTorch's 1e-8, it damps updates of parameters with small gradients
SCVI_ADAM_EPS = 0.01


def scvi_max_epochs(n_cells, epochs_cap=400, decay_at_n_cells=20_000):
    """
    scVI's default number of epochs: epochs_cap up to decay_at_n_cells cells, then fewer in proportion to the number
    of cells (rounded), at least 1, so that larger datasets train for a similar number of steps. Warns if it is 1.
    """
    max_epochs = max(min(round(decay_at_n_cells / n_cells * epochs_cap), epochs_cap), 1)
    if max_epochs == 1:
        warn(f"The default number of epochs is 1 for {n_cells} cells: pass max_epochs to train for longer")
    return max_epochs


def scvi_split_sizes(n_cells, train_size, batch_size, drop_last):
    """
    Numbers of training and validation cells of scVI's split, as scvi-tools 1.4.2 splits them. train_size=None is the
    default split: SCVI_TRAIN_FRACTION of the cells (rounded up) train and the others validate, and without drop_last a
    last training batch of 1 or 2 cells, too small for batch normalisation, moves to the validation set (or, if there
    is none, is left out). A number in (0, 1] (a float, as the Composer stores it) trains on ceil(train_size * n_cells)
    cells, in float arithmetic as scvi-tools (0.07 * 100 cells gives 8), and moves no batch, 0.9 included: scvi-tools
    moves it only for None.
    """
    if train_size is not None:
        n_train = math.ceil(train_size * n_cells)
        return n_train, n_cells - n_train
    n_train = math.ceil(SCVI_TRAIN_FRACTION * n_cells)
    n_validation = n_cells - n_train
    n_last_batch = n_train % batch_size
    if not drop_last and 0 < n_last_batch < 3:
        n_train -= n_last_batch
        if n_validation > 0:
            n_validation += n_last_batch
    return n_train, n_validation


def scvi_split(n_cells, train_size, batch_size, drop_last, random_seed):
    """
    Training and validation cell indices: a random permutation of the cells (numpy RandomState with random_seed,
    None for unseeded), whose first cells validate and the next train, in scvi_split_sizes' numbers.
    """
    n_train, n_validation = scvi_split_sizes(n_cells, train_size, batch_size, drop_last)
    order = np.random.RandomState(seed=random_seed).permutation(n_cells)
    return order[n_validation:n_validation + n_train], order[:n_validation]


def scvi_kl_weight(epoch, n_annealing_epochs, min_kl_weight, max_kl_weight):
    """
    scVI's KL weight in an epoch: linear in the epoch index from min_kl_weight (epoch 0) towards max_kl_weight over
    n_annealing_epochs epochs, constant within an epoch, then max_kl_weight. With 400 annealing epochs (the default), a
    200-epoch run ends near half of max_kl_weight.
    """
    if epoch >= n_annealing_epochs:
        return max_kl_weight
    # In scvi-tools' order of operations, so the float rounding is the same: the fraction of the warm-up done first
    return (max_kl_weight - min_kl_weight) * (epoch / n_annealing_epochs) + min_kl_weight


# scvi-tools logs the KL weight once every this many training steps (its history's kl_weight entry)
KL_WEIGHT_LOG_INTERVAL = 10


def scvi_logged_kl_weights(n_epochs, n_steps_per_epoch, training):
    """
    Return the KL weights scvi-tools logs in a training call, as (epoch of the call, weight) pairs in order.

    scvi-tools logs the weight once every KL_WEIGHT_LOG_INTERVAL steps of the call. The weight is constant within an
    epoch, so each epoch that holds a logged step gives one pair.

    :param n_epochs: The epochs of the call.
    :param n_steps_per_epoch: The training steps of each epoch.
    :param training: The call's TrainingConfig.
    """
    # The epochs of the steps scvi-tools logs at (counted from 0: the 10th, 20th, ... step), each once, in order
    log_steps = range(KL_WEIGHT_LOG_INTERVAL - 1, n_epochs * n_steps_per_epoch, KL_WEIGHT_LOG_INTERVAL)
    epochs = dict.fromkeys(step // n_steps_per_epoch for step in log_steps)
    return [(epoch, scvi_kl_weight(epoch, training.n_annealing_epochs, training.min_kld_weight,
                                   training.max_kld_weight))
            for epoch in epochs]


class ScviEpochMetrics:
    """
    One epoch's metrics of a set of cells ('train' or 'validation'), computed as scvi-tools 1.4.2 does, so they match
    its model.history_ to the bit: per metric, float32 sums over the minibatches, in minibatch order, divided at the end
    by a float32 count. add() takes each minibatch's losses from EtudeSCVI.training_step ('loss', the mean loss, and
    the per-batch sums 'reconstruction' and 'kl'); compute() returns the epoch's values as Python floats (float32 values).
    """

    def __init__(self, device):
        # The counts are float32, as scvi-tools': exact up to 2**24 cells
        def zero(dtype=torch.float32):
            return torch.zeros((), dtype=dtype, device=device)
        self.reconstruction, self.n_reconstruction = zero(), zero()
        self.kl, self.n_kl = zero(), zero()
        # The global KL term of scvi-tools' loss is 0 in this model, but it enters the ELBO, so it is summed too
        self.kl_global, self.n_batches = zero(), zero()
        # The mean loss weighted by the batch size; its count is an integer
        self.loss, self.n_loss = zero(), zero(torch.int64)

    def add(self, losses, n_cells):
        """Add a minibatch of n_cells cells (a Python int)."""
        self.reconstruction += losses['reconstruction']
        self.n_reconstruction += n_cells
        self.kl += losses['kl']
        self.n_kl += n_cells
        # 0 * loss, not a constant: a loss that is not finite makes the global KL term (and so the ELBO) NaN, as in scvi-tools
        self.kl_global += 0 * losses['loss']
        self.n_batches += 1
        self.loss += losses['loss'] * n_cells
        self.n_loss += n_cells

    def compute(self, name, n_cells):
        """
        The epoch's metrics, named as scvi-tools' (e.g. 'elbo_train' for name='train'): the mean reconstruction loss and
        KL divergence per cell, their sum plus the global KL term over n_cells (the cells of the set) as the ELBO, and the
        loss averaged over cells. Python floats.
        """
        reconstruction = self.reconstruction / self.n_reconstruction
        kl = self.kl / self.n_kl
        kl_global = self.kl_global / self.n_batches
        # max(n_cells, 1): scvi-tools' guard against an empty set
        elbo = torch.add(torch.add(reconstruction, kl), torch.mul(1 / max(n_cells, 1), kl_global))
        loss = self.loss / self.n_loss
        metrics = {
            f'{name}_loss': loss, f'elbo_{name}': elbo, f'reconstruction_loss_{name}': reconstruction,
            f'kl_local_{name}': kl, f'kl_global_{name}': kl_global,
        }
        return {key: value.item() for key, value in metrics.items()}


class ScviEarlyStopping:
    """
    scvi-tools' early stopping on the validation ELBO (Lightning's, minimising): an epoch improves when its ELBO plus
    min_delta is below the best so far, compared in float32 as scvi-tools does; training stops after patience epochs in a
    row without improvement, or at once on an ELBO that is not finite.
    """

    def __init__(self, min_delta, patience):
        self.min_delta = min_delta
        self.patience = patience
        # On the CPU, as scvi-tools keeps it; the float32 comparison gives the same result on any device
        self.best = torch.tensor(math.inf, dtype=torch.float32)
        self.n_epochs_no_improvement = 0
        self.last_elbo_is_finite = True

    def record(self, validation_elbo):
        """Record an epoch's validation ELBO (a Python float holding a float32 value)."""
        current = torch.tensor(validation_elbo, dtype=torch.float32)
        self.last_elbo_is_finite = bool(torch.isfinite(current))
        if not self.last_elbo_is_finite:
            return
        if torch.lt(current + self.min_delta, self.best):
            self.best, self.n_epochs_no_improvement = current, 0
        else:
            self.n_epochs_no_improvement += 1

    def should_stop_early(self):
        """Whether training stops after the epochs recorded so far."""
        return not self.last_elbo_is_finite or self.n_epochs_no_improvement >= self.patience
