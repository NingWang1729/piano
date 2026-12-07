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

import warnings

import numpy as np
import pandas as pd

from piano.model._base import _ComposerModel
from piano.utils.data import count_batches
from piano.utils.scvi_mode import scvi_kl_weight, scvi_max_epochs

# scvi-tools logs the KL weight once every this many training steps (its history's kl_weight entry)
KL_WEIGHT_LOG_STEPS = 10


class SCVI(_ComposerModel):
    """
    scvi-tools' SCVI model (scvi.model.SCVI) trained by PIANO, with setup_anndata's arguments in the constructor:

        piano.settings.seed = 0
        model = piano.model.SCVI(adata, layer='counts', batch_key='batch', categorical_covariate_keys=['donor'])
        model.train(max_epochs=100, early_stopping=True)
        adata.obsm['X_scVI'] = model.get_latent_representation()

    The defaults are scvi-tools' (ZINB likelihood, one inverse dispersion per gene, minibatches of 128 cells, FP32
    matrix products, lr 1e-3, its number of epochs, KL warm-up over 400 epochs, no early stopping) except the network:
    3 hidden layers of 256 units and 32 latent dimensions. For larger datasets such as whole-brain integrations,
    n_layers=4, n_hidden=512 is recommended. scvi-tools' own model is n_layers=1, n_hidden=128, n_latent=10; with
    exact=True as well, training is bit-identical to scvi-tools'.

    The model is built at construction, its initial weights drawn from random_seed, or piano.settings.seed when
    random_seed is None (an explicit random_seed wins); the seed is read at each construction, and training randomness
    is fixed then too. Python's, numpy's and torch's CPU random generators, and the CUDA ones once CUDA is in use, are
    left as they were (before CUDA starts, torch keeps the model's CUDA seed for when it does). Nothing is written into
    the AnnData and no files are written (see train's checkpoint_dir).

    :param adata: An AnnData with raw counts, or a list of AnnDatas with the same genes (PIANO extension; exact=True
        needs one).
    :param layer: The layer holding the raw counts; None: X.
    :param batch_key: The batch column of obs; None: all cells in one batch.
    :param labels_key: Accepted for scvi-tools scripts; it has no effect here (warns).
    :param size_factor_key: Only None (NotImplementedError otherwise).
    :param categorical_covariate_keys: Other categorical covariates (obs columns).
    :param continuous_covariate_keys: Continuous covariates (obs columns, raw values).
    :param n_hidden: Units per hidden layer.
    :param n_latent: Latent dimensions.
    :param n_layers: Hidden layers of the encoder and decoder.
    :param dropout_rate: Dropout of the encoder layers.
    :param dispersion: 'gene' (one inverse dispersion per gene) or 'gene-batch' (per gene and batch); scvi-tools'
        'gene-label' and 'gene-cell' raise NotImplementedError.
    :param gene_likelihood: 'zinb' or 'nb'; 'poisson' and 'normal' raise NotImplementedError.
    :param use_observed_lib_size: Only True. latent_distribution: only 'normal'.
    :param exact: Train bit-identically to scvi-tools 1.4.2 (slower: uncompiled, FP32); see README, "Exact scVI mode".
    :param memory_mode: Where the training data are held ('GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'); None picks
        'GPU' when training on a GPU and 'CPU' on the CPU.
    :param num_workers: DataLoader workers (CPU memory modes only: with memory_mode=None on a machine with a CUDA GPU,
        num_workers > 0 raises a ValueError at construction; pass memory_mode='CPU').
    :param compile_model: Compile the training step with torch.compile; None: compiles unless exact.
    :param matmul_precision: 'highest' (FP32, as scvi-tools) or 'high' (TF32 on Ampere and newer GPUs, faster).
    :param deterministic: Use torch's deterministic algorithms (process-wide); no effect on exact training.
    :param random_seed: The seed of this model; None: piano.settings.seed.
    """
    _mode = 'scvi'
    _early_stopping_monitors = ('elbo_validation',)
    # scVI's split of the cells into training and validation cells, by train()'s train_size
    _has_validation_split = True
    _saved_attributes = (*_ComposerModel._saved_attributes, '_kl_weight_rows')

    def __init__(self, adata, *, layer=None, batch_key=None, labels_key=None, size_factor_key=None,
                 categorical_covariate_keys=None, continuous_covariate_keys=None,
                 n_hidden=256, n_latent=32, n_layers=3, dropout_rate=0.1, dispersion='gene', gene_likelihood='zinb',
                 use_observed_lib_size=True, latent_distribution='normal',
                 exact=False, memory_mode=None, num_workers=0, compile_model=None, matmul_precision='highest',
                 deterministic=False, random_seed=None):
        # First, so that locals() holds only the arguments
        init_args = self._get_init_args(locals())
        self._check_unsupported_model_options(size_factor_key, use_observed_lib_size, latent_distribution,
                                              gene_likelihood)
        if labels_key is not None:
            # stacklevel=2 points the warning at the user's SCVI(...)
            warnings.warn(f"labels_key={labels_key!r} has no effect: piano's SCVI has no label-dependent dispersion",
                          UserWarning, stacklevel=2)
        super().__init__(
            adata, memory_mode, random_seed, init_args, layer=layer, batch_key=batch_key,
            categorical_covariate_keys=categorical_covariate_keys, continuous_covariate_keys=continuous_covariate_keys,
            n_hidden=n_hidden, latent_size=n_latent, n_layers=n_layers, dropout_rate=dropout_rate,
            dispersion=dispersion,
            distribution=gene_likelihood, exact=exact, num_workers=num_workers, compile_model=compile_model,
            matmul_precision=matmul_precision, deterministic=deterministic,
        )
        # The rows of history's kl_weight entry over all train() calls: (epoch, KL weight)
        self._kl_weight_rows = []

    @staticmethod
    def _check_unsupported_model_options(size_factor_key, use_observed_lib_size, latent_distribution, gene_likelihood):
        """
        Raise NotImplementedError for scvi-tools' model options that piano does not have, ValueError for unknown ones.
        """
        if size_factor_key is not None:
            raise NotImplementedError("size_factor_key is not supported yet: the library size is each cell's total "
                                      "count")
        if not use_observed_lib_size:
            raise NotImplementedError("use_observed_lib_size=False is not supported yet: leave it True")
        if latent_distribution == 'ln':
            raise NotImplementedError("latent_distribution='ln' is not supported yet: use 'normal'")
        if latent_distribution != 'normal':
            raise ValueError(f"latent_distribution must be 'normal', not {latent_distribution!r}")
        if gene_likelihood in ('poisson', 'normal'):
            raise NotImplementedError(f"gene_likelihood={gene_likelihood!r} is not supported yet: use 'zinb' or 'nb'")
        if gene_likelihood not in ('zinb', 'nb'):
            raise ValueError(f"gene_likelihood must be 'zinb' or 'nb', not {gene_likelihood!r}")

    def _set_adata(self, adata):
        """
        Set adata as the base class does; train()'s default max_epochs then follows scvi-tools' heuristic for adata's
        cells, as for a model built on them.
        """
        super()._set_adata(adata)
        if adata is not None:
            adatas = adata if isinstance(adata, (list, tuple)) else [adata]
            self._default_training_settings['max_epochs'] = scvi_max_epochs(sum(one.n_obs for one in adatas))

    def _record_history(self):
        """Append the last train()'s epochs to history, and its logged KL weights to the kl_weight entry."""
        n_previous_epochs = 0 if self._history is None else len(self._history['train_loss'])
        super()._record_history()
        self._kl_weight_rows.extend((n_previous_epochs + epoch, weight)
                                    for epoch, weight in self._get_logged_kl_weights())

    @property
    def history(self):
        """
        Each epoch's metrics over all train() calls, as scvi-tools' history: a dict of one-column DataFrames (float64)
        indexed by epoch, named as the metric, with scvi-tools' kl_weight entry (the KL weight every 10 training steps,
        float32 values, indexed by epoch; after several calls its index is not promised to match scvi-tools'); None
        before training.
        """
        history = super().history
        if history is None or not self._kl_weight_rows:
            return history
        epochs, weights = zip(*self._kl_weight_rows)
        history['kl_weight'] = pd.DataFrame({'kl_weight': np.asarray(weights, dtype=np.float32).astype(np.float64)},
                                            index=pd.Index(epochs, name='epoch'))
        return history

    def _get_logged_kl_weights(self):
        """
        The KL weights scvi-tools logs in a train() call, every KL_WEIGHT_LOG_STEPS-th training step of the call that
        just ended: (epoch of the call, weight), one per epoch holding such a step (the weight is constant within an
        epoch), in order.
        """
        composer = self._composer
        n_epochs = len(composer.history['train_loss'])
        n_steps_per_epoch = count_batches(len(composer.train_indices), composer.batch_size, composer.drop_last)
        # The epochs of the steps scvi-tools logs at (counted from 0: the 10th, 20th, ... step), each once, in order
        log_steps = range(KL_WEIGHT_LOG_STEPS - 1, n_epochs * n_steps_per_epoch, KL_WEIGHT_LOG_STEPS)
        epochs = dict.fromkeys(step // n_steps_per_epoch for step in log_steps)
        return [(epoch, scvi_kl_weight(epoch, composer.n_annealing_epochs, composer.min_kld_weight,
                                       composer.max_kld_weight))
                for epoch in epochs]
