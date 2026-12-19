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

import numpy as np
import pandas as pd

from piano._warnings import warn
from piano.core.config import validate_bool
from piano.core.defaults import (
    SCVI_DEFAULTS, SCVI_DISTRIBUTION, SCVI_PYTHON_DISPERSION, SCVI_PYTHON_MATMUL_PRECISION,
)
from piano.core.scvi_mode import scvi_logged_kl_weights, scvi_max_epochs
from piano.model._arguments import (
    get_init_args, settings_from_constructor_arguments, validate_constructor_arguments,
    with_canonical_covariate_keys,
)
from piano.model._base import _VAEModel
from piano.utils.data import count_batches

# The constructor arguments of scvi-tools' that only select options piano does not have, checked and left out of the
# settings
SCVI_TOOLS_ONLY_ARGUMENTS = ('labels_key', 'size_factor_key', 'use_observed_lib_size', 'latent_distribution')


class SCVI(_VAEModel):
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

    Settings take piano's names, as the settings view and saves show them; scvi-tools' names n_latent and
    gene_likelihood (and train()'s max_kl_weight, min_kl_weight, n_epochs_kl_warmup, early_stopping_patience and
    early_stopping_min_delta) are accepted as aliases. Both names of one setting raise a TypeError.

    The model is built at construction, its initial weights drawn from random_seed, or piano.settings.seed when
    random_seed is None (an explicit random_seed wins); the seed is read at each construction, and training randomness
    is fixed then too. Python's, numpy's and torch's CPU random generators, and the CUDA ones once CUDA is in use, are
    left as they were (before CUDA starts, torch keeps the model's CUDA seed for when it does). Nothing is written into
    the AnnData and no files are written (see train's checkpoint_dir).

    A cell whose value of batch_key or of a categorical covariate is 'Unknown' (this exact string, case-sensitive) has
    no label for that covariate: the covariate is all zeros for it. A missing value (NaN, None, pd.NA) is encoded the
    same way, with a warning. At inference, labels not seen in training are encoded as zeros too, with a warning.
    exact=True refuses both 'Unknown' and missing values: scvi-tools treats them differently.

    :param adata: An AnnData with raw counts, or a list of AnnDatas with the same genes (PIANO extension; exact=True
        needs one).
        Wrap the input in piano.data.TrainingData to supply dataset and loader factories.
    :param layer: The layer holding the raw counts; None: X.
    :param batch_key: The batch column of obs; None: all cells in one batch.
    :param labels_key: Accepted for scvi-tools scripts; it has no effect here (warns).
    :param size_factor_key: Only None (NotImplementedError otherwise).
    :param categorical_covariate_keys: Other categorical covariates, a list (or list-like) of obs columns, each listed
        once. 'Unknown' and missing values: no label, see above.
    :param continuous_covariate_keys: Continuous covariates (raw values), a list (or list-like) of obs columns, each
        listed once and none also a categorical covariate or batch_key.
    :param n_hidden: Units per hidden layer.
    :param latent_size: Latent dimensions (alias n_latent); None: 32.
    :param n_layers: Hidden layers of the encoder and decoder.
    :param dropout_rate: Dropout of the encoder layers, a number in [0, 1).
    :param batchnorm_eps: PIANO extension: the batch normalization layers' eps, added to the variance, a number above 0;
        None (default): scvi-tools' 1e-3.
    :param batchnorm_momentum: PIANO extension: the weight of each new minibatch in the batch normalization layers'
        running statistics, a number in [0, 1]; None (default): scvi-tools' 0.01. 0 freezes the running statistics.
        torch's cumulative average (torch's momentum=None) is not available.
    :param epsilon: PIANO extension: added to the latent posterior's variance for numerical stability, a number above 0;
        None (default): scvi-tools' var_eps, 1e-4. piano.model.PIANO instead uses its epsilon as the floor of the
        posterior's standard deviation (default 1e-5). With exact=True, values other than these three defaults train,
        but no longer match scvi-tools.
    :param dispersion: 'gene' (one inverse dispersion per gene) or 'gene-batch' (per gene and batch); scvi-tools'
        'gene-label' and 'gene-cell' raise NotImplementedError.
    :param distribution: The count distribution, 'zinb' or 'nb' in any case (alias gene_likelihood); None: 'zinb'.
        'poisson' and 'normal' raise NotImplementedError.
    :param use_observed_lib_size: Only True. latent_distribution: only 'normal'.
    :param exact: Train bit-identically to scvi-tools 1.4.2 (slower: uncompiled, FP32); see
        docs/scvi_tools_migration.md, "Exact mode".
    :param copy_adata: False (default): training shares the counts of adata in memory, so they must not change while
        the model trains; True: the model copies them (more memory). With memory_mode='backed' it has no effect, with a
        warning.
    :param memory_mode: Where the training data are held ('GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'); None picks
        'GPU' when training on a GPU and 'CPU' on the CPU.
    :param num_workers: DataLoader worker processes. 'auto' (default) picks them for each run from the training device,
        the memory mode, and the CPUs the process may use: none on the CPU, and on a GPU some only in 'SparseCPU' with
        many CPUs and in 'backed' (see docs/usage.md). A number is used as given, in the CPU memory modes only: with
        memory_mode=None on a machine with a CUDA GPU, num_workers > 0 raises a ValueError at construction; pass
        memory_mode='CPU'.
    :param compile_model: Compile the training step with torch.compile; None: compiles unless exact.
    :param matmul_precision: 'highest' (FP32, as scvi-tools) or 'high' (TF32 on Ampere and newer GPUs, faster).
    :param deterministic: Use torch's deterministic algorithms. train() sets torch's flags, process-wide, in every
        mode. It has no effect on exact training, which always uses scvi-tools' own settings. Off by default:
        deterministic algorithms can make training slightly slower, mostly on a GPU without compiling.
    :param random_seed: The seed of this model; None: piano.settings.seed.
    :param n_latent: scvi-tools' name of latent_size.
    :param gene_likelihood: scvi-tools' name of distribution.
    """
    _mode = 'scvi'
    _early_stopping_monitor = 'elbo_validation'
    # scVI's split of the cells into training and validation cells, by train()'s train_size
    _has_validation_split = True
    _saved_attributes = {**_VAEModel._saved_attributes, 'kl_weight_history_rows': '_kl_weight_history_rows'}
    # The class's defaults of the constructor settings that have an alias (their arguments default to None)
    _setting_defaults = {'latent_size': SCVI_DEFAULTS['latent_size'], 'distribution': SCVI_DISTRIBUTION}
    # PIANO's settings, which SCVI takes no argument for
    _settings_not_taken = (
        'adversarial', 'parameterization', 'decoder_dropout_rate', 'sparse_continuous_covariate_keys',
        'stratify_column', 'samples_per_class', 'min_adv_weight', 'max_adv_weight', 'n_adv_annealing_epochs',
    )

    def __init__(self, adata, *, layer=None, batch_key=None, labels_key=None, size_factor_key=None,
                 categorical_covariate_keys=None, continuous_covariate_keys=None,
                 n_hidden=SCVI_DEFAULTS['n_hidden'], latent_size=None, n_layers=SCVI_DEFAULTS['n_layers'],
                 dropout_rate=0.1, batchnorm_eps=None,
                 batchnorm_momentum=None, epsilon=None, dispersion=SCVI_PYTHON_DISPERSION, distribution=None,
                 use_observed_lib_size=True, latent_distribution='normal',
                 exact=False, copy_adata=False, memory_mode=None, num_workers='auto', compile_model=None,
                 matmul_precision=SCVI_PYTHON_MATMUL_PRECISION, deterministic=False, random_seed=None,
                 n_latent=None, gene_likelihood=None):
        # First, so that locals() holds only the arguments
        init_args = get_init_args(locals())
        # Every value first, before any rule or warning reads one
        validate_constructor_arguments(init_args)
        self._check_unsupported_model_options(size_factor_key, use_observed_lib_size, latent_distribution)
        if labels_key is not None:
            warn(f"labels_key={labels_key!r} has no effect: piano's SCVI has no label-dependent dispersion")
        # Every argument but scvi-tools' options checked above, which have no setting
        arguments = with_canonical_covariate_keys(init_args)
        model_settings = settings_from_constructor_arguments(
            {name: value for name, value in arguments.items() if name not in SCVI_TOOLS_ONLY_ARGUMENTS},
            self._setting_defaults)
        super().__init__(adata, init_args, model_settings)
        # The KL weights that scvi-tools logs into history's kl_weight entry, over all train() calls: (epoch, weight)
        # pairs, one for each epoch that holds a logged training step (scvi-tools logs the weight once every 10 steps,
        # scvi_logged_kl_weights). The history property builds the kl_weight DataFrame from these rows, and a save keeps
        # them under the saved-state key 'kl_weight_history_rows', so a loaded model's history still has the entry.
        self._kl_weight_history_rows = []

    @staticmethod
    def _check_unsupported_model_options(size_factor_key, use_observed_lib_size, latent_distribution):
        """
        Raise NotImplementedError for scvi-tools' model options that piano does not have, ValueError for unknown ones.
        """
        if size_factor_key is not None:
            raise NotImplementedError("size_factor_key is not supported yet: the library size is each cell's total "
                                      "count")
        validate_bool('use_observed_lib_size', use_observed_lib_size)
        if not use_observed_lib_size:
            raise NotImplementedError("use_observed_lib_size=False is not supported yet: leave it True")
        if latent_distribution == 'ln':
            raise NotImplementedError("latent_distribution='ln' is not supported yet: use 'normal'")
        if latent_distribution != 'normal':
            raise ValueError(f"latent_distribution must be 'normal', not {latent_distribution!r}")

    @staticmethod
    def _default_max_epochs(n_cells):
        """Return train()'s default max_epochs for n_cells training cells, by scvi-tools' heuristic."""
        return scvi_max_epochs(n_cells)

    def _record_history(self, result):
        """
        Append the last train() call's epochs to history, and the KL weights scvi-tools logs to the kl_weight entry.

        :param result: The call's TrainingResult.
        """
        n_previous_epochs = 0 if self._history is None else len(self._history['train_loss'])
        super()._record_history(result)
        config = self._model_state.config
        n_steps_per_epoch = count_batches(len(result.train_indices), config.training.batch_size, config.data.drop_last)
        logged = scvi_logged_kl_weights(len(result.history['train_loss']), n_steps_per_epoch, config.training)
        self._kl_weight_history_rows.extend((n_previous_epochs + epoch, weight) for epoch, weight in logged)

    @property
    def history(self):
        """
        Each epoch's metrics over all train() calls, as scvi-tools' history: a dict of one-column DataFrames (float64)
        indexed by epoch, named as the metric, with scvi-tools' kl_weight entry (the KL weight every 10 training steps,
        float32 values, indexed by epoch; after several calls its index is not promised to match scvi-tools'); None
        before training.
        """
        history = super().history
        if history is None or not self._kl_weight_history_rows:
            return history
        epochs, weights = zip(*self._kl_weight_history_rows)
        history['kl_weight'] = pd.DataFrame({'kl_weight': np.asarray(weights, dtype=np.float32).astype(np.float64)},
                                            index=pd.Index(epochs, name='epoch'))
        return history

