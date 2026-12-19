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

from piano._warnings import warn
from piano.core.config import EARLY_STOPPING_MONITORS, check_covariate_kinds, validate_integer
from piano.core.defaults import PIANO_DEFAULTS, PIANO_DISTRIBUTION, SHUFFLE
from piano.core.inference import (
    canonical_counterfactual_covariates, check_counterfactual_covariates, check_mc_samples,
    counterfactual_mask_and_values, inference_memory_mode, inference_settings, validate_counterfactual_query,
)
from piano.model._arguments import (
    PLAN_KWARGS_SETTINGS, get_init_args, settings_from_constructor_arguments, validate_constructor_arguments,
    with_canonical_covariate_keys,
)
from piano.model._base import _VAEModel

# The adversary's schedule in train()'s plan_kwargs, by field name. scvi-tools has no adversary, so these have no
# scvi-tools aliases
ADVERSARY_PLAN_KWARGS_SETTINGS = ('min_adv_weight', 'max_adv_weight', 'n_adv_annealing_epochs')


def _check_constructor_keywords(keywords):
    """
    Raise a TypeError for the first keyword PIANO's constructor does not take.

    For a setting of the adversary's schedule, the message names the same train(plan_kwargs=...) key. For None, it says
    to leave the setting out, since plan_kwargs takes no None.
    """
    if not keywords:
        return
    name, value = next(iter(keywords.items()))
    if name not in ADVERSARY_PLAN_KWARGS_SETTINGS:
        raise TypeError(f"piano.model.PIANO got an unexpected keyword argument {name!r}")
    if value is None:
        fix = f"leave it out for PIANO's default, or give a number as train(plan_kwargs={{{name!r}: ...}})"
    else:
        fix = f"pass train(plan_kwargs={{{name!r}: {value!r}}}) instead"
    raise TypeError(f"{name} is a training setting, which the constructor does not take: {fix}")


class PIANO(_VAEModel):
    """
    PIANO's own model in the API of piano.model.SCVI (scvi-tools' model classes), with setup_anndata's arguments in the
    constructor. Scripts written for piano.model.SCVI that use the keys both classes share run with this class by
    changing its name; scVI-only arguments (labels_key, size_factor_key, use_observed_lib_size, latent_distribution,
    exact, dispersion, and train's train_size other than None and early_stopping_monitor='elbo_validation') are not
    accepted:

        piano.settings.seed = 0
        model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch', 'donor'])
        model.train()
        adata.obsm['X_PIANO'] = model.get_latent_representation()

    The defaults are PIANO's: an adversary that keeps the categorical covariates
    out of the latent space, NB likelihood in the ksi-psi parameterization, a network of 3 hidden layers of 256 units
    and 32 latent dimensions, TF32 matrix products and, in train(), PIANO's training (minibatches of 512 cells, 50
    epochs, its learning rate and KL schedule, no early stopping). For larger datasets such as whole-brain integrations,
    n_layers=4, n_hidden=512 is recommended.

    batch_key, accepted for scripts written for scVI, becomes the first categorical covariate, before
    categorical_covariate_keys; PIANO treats every categorical covariate alike (each goes to the decoder, and the
    adversary predicts each). Seeding, side effects and the shared PIANO extensions (memory_mode, num_workers,
    compile_model, matmul_precision, deterministic, random_seed) are as in piano.model.SCVI: nothing is written into the
    AnnData and no files are written. history is None: PIANO's training keeps no per-epoch metrics.

    A cell whose value of batch_key or of a categorical covariate is 'Unknown' (this exact string, case-sensitive) has
    no label for that covariate: the covariate is all zeros for it. A missing value (NaN, None, pd.NA) is encoded the
    same way, with a warning. At inference, labels not seen in training are encoded as zeros too, with a warning.

    :param adata: An AnnData with raw counts, or a list of AnnDatas with the same genes.
        Wrap the input in piano.data.TrainingData to supply dataset and loader factories.
    :param layer: The layer holding the raw counts; None: X.
    :param batch_key: Accepted for scripts written for scVI: the batch column of obs, which becomes the first
        categorical covariate; None: none. Also listed in categorical_covariate_keys, it is used once, first, with a
        warning.
    :param categorical_covariate_keys: Other categorical covariates, a list (or list-like) of obs columns, each listed
        once. 'Unknown' and missing values: no label, see above.
    :param continuous_covariate_keys: Continuous covariates, a list (or list-like) of obs columns, each listed once
        and none also a categorical covariate or batch_key.
    :param sparse_continuous_covariate_keys: Sparse continuous covariates, (category column, value column) pairs, each
        listed once and no value column also a categorical covariate or batch_key; need memory_mode='SparseCPU'.
    :param n_hidden: Units per hidden layer.
    :param latent_size: Latent dimensions (alias n_latent); None: 32.
    :param n_layers: Hidden layers of the encoder and decoder.
    :param dropout_rate: Dropout of the encoder layers, a number in [0, 1).
    :param decoder_dropout_rate: Dropout of the decoder's hidden layers, a number in [0, 1); 0.0 (default) has none.
    :param batchnorm_eps: The batch normalization layers' eps, added to the variance, a number above 0; None (default):
        1e-5, torch's default.
    :param batchnorm_momentum: The weight of each new minibatch in the batch normalization layers' running statistics,
        a number in [0, 1]; None (default): 0.1, torch's default. 0 freezes the running statistics. torch's cumulative
        average (torch's momentum=None) is not available.
    :param epsilon: The floor of the latent posterior's standard deviation, a number above 0; None (default): 1e-5.
        piano.model.SCVI instead adds its epsilon to the posterior variance (default 1e-4, scvi-tools' var_eps).
    :param distribution: The count distribution, 'nb' or 'zinb' in any case (alias gene_likelihood); None: 'nb'.
        'poisson' and 'normal' raise NotImplementedError.
    :param parameterization: 'ksi-psi' or 'mu-theta', the parameterization of the likelihood.
    :param adversarial: Train the adversary on the categorical covariates (without batch_key or
        categorical_covariate_keys it has nothing to predict, so it is turned off, with a warning). The adversary's
        weight and warm-up are training settings, given in train(plan_kwargs=...).
    :param stratify_column: The obs column of the classes for stratified sampling; needs samples_per_class.
    :param samples_per_class: Cells drawn per class of stratify_column in each epoch; None: no stratified sampling.
        It needs train(shuffle=True): with shuffle=False train() raises a ValueError.
    :param dispersion: scVI's inverse dispersion setting, which PIANO's model does not have: any value but None raises a
        ValueError (use piano.model.SCVI).
    :param copy_adata: As in piano.model.SCVI: False (default) shares the counts of adata, True copies them; with
        memory_mode='backed' it has no effect, with a warning.
    :param memory_mode: Where the training data are held ('GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'); None picks
        'GPU' when training on a GPU and 'CPU' on the CPU.
    :param num_workers: DataLoader worker processes; 'auto' (default) picks them for each run, as in piano.model.SCVI.
        A number is used as given, in the CPU memory modes only.
    :param compile_model: Compile the training step with torch.compile; None: compiles.
    :param matmul_precision: 'high' (TF32 on Ampere and newer GPUs, faster) or 'highest' (FP32).
    :param deterministic: Use torch's deterministic algorithms. train() sets torch's flags, process-wide. Off by
        default: deterministic algorithms can make training slightly slower, mostly on a GPU without compiling.
    :param random_seed: The seed of this model; None: piano.settings.seed.
    :param n_latent: scvi-tools' name of latent_size.
    :param gene_likelihood: scvi-tools' name of distribution.
    :param other_keywords: Any other keyword raises a TypeError. For the adversary's schedule (min_adv_weight,
        max_adv_weight, n_adv_annealing_epochs), the message names the train(plan_kwargs=...) key to use.
    """
    _mode = 'piano'
    _plan_kwargs_settings = (*PLAN_KWARGS_SETTINGS, *ADVERSARY_PLAN_KWARGS_SETTINGS)
    _DEFAULT_BATCH_SIZE = PIANO_DEFAULTS['batch_size']
    # By default PIANO's early stopping monitors the unweighted sum of its reconstruction, KL and adversary losses on
    # the training cells; there are no validation cells
    _early_stopping_monitor = 'unweighted_loss_train'
    # The class's defaults of the constructor settings that have an alias (their arguments default to None)
    _setting_defaults = {'latent_size': PIANO_DEFAULTS['latent_size'], 'distribution': PIANO_DISTRIBUTION}
    # scVI's settings, which PIANO takes no argument for (dispersion only None, train_size only None), and the settings'
    # batch_key, which is scVI mode's: PIANO holds its batch_key as the first categorical covariate key
    _settings_not_taken = ('exact', 'dispersion', 'train_size', 'batch_key')

    def __init__(self, adata, *, layer=None, batch_key=None, categorical_covariate_keys=None,
                 continuous_covariate_keys=None, sparse_continuous_covariate_keys=None,
                 n_hidden=PIANO_DEFAULTS['n_hidden'], latent_size=None, n_layers=PIANO_DEFAULTS['n_layers'],
                 dropout_rate=0.1, decoder_dropout_rate=0.0,
                 batchnorm_eps=None, batchnorm_momentum=None, epsilon=None,
                 distribution=None, parameterization='ksi-psi', adversarial=PIANO_DEFAULTS['adversarial'],
                 stratify_column=None, samples_per_class=None, dispersion=None, copy_adata=False, memory_mode=None,
                 num_workers='auto', compile_model=None, matmul_precision=PIANO_DEFAULTS['matmul_precision'],
                 deterministic=False, random_seed=None, n_latent=None, gene_likelihood=None, **other_keywords):
        # First, so that locals() holds only the arguments; other_keywords are only refused, never recorded
        init_args = get_init_args(locals())
        del init_args['other_keywords']
        _check_constructor_keywords(other_keywords)
        # Every value first, before any rule or warning reads one
        validate_constructor_arguments(init_args)
        if dispersion is not None:
            raise ValueError(f"dispersion={dispersion!r} is scVI's inverse dispersion setting, which PIANO's model "
                             "does not have: leave it out, or use piano.model.SCVI")
        arguments = with_canonical_covariate_keys(init_args)
        # Before batch_key joins the categorical covariates, so that an error names it as typed
        check_covariate_kinds(batch_key, arguments['categorical_covariate_keys'],
                              arguments['continuous_covariate_keys'], arguments['sparse_continuous_covariate_keys'])
        categorical_keys = self._covariate_keys_with_batch_key_first(batch_key, arguments['categorical_covariate_keys'])
        if adversarial and not categorical_keys:
            # Warned here, naming PIANO's arguments; the settings, built with adversarial=False, then have nothing to
            # note
            warn("adversarial=True has no effect without categorical covariates, so adversarial training is turned "
                 "off: give batch_key or categorical_covariate_keys, or pass adversarial=False")
            adversarial = False
        # Every argument as a setting, but batch_key (in the categorical covariates, first) and dispersion (None)
        arguments = {name: value for name, value in arguments.items() if name not in ('batch_key', 'dispersion')}
        model_settings = {**settings_from_constructor_arguments(arguments, self._setting_defaults),
                          'categorical_covariate_keys': categorical_keys, 'adversarial': adversarial}
        super().__init__(adata, init_args, model_settings)

    @staticmethod
    def _covariate_keys_with_batch_key_first(batch_key, categorical_covariate_keys):
        """
        Return the categorical covariate keys, with batch_key first.

        The other keys follow in their order, without batch_key. If batch_key is also among them, a warning says it is
        used once. The settings' own batch_key is for scVI mode only.
        """
        keys = list(categorical_covariate_keys or [])
        if batch_key is None:
            return keys or None
        if batch_key in keys:
            warn(f"batch_key {batch_key!r} is also in categorical_covariate_keys: it is used once, as the first "
                 "categorical covariate")
        return [batch_key] + [key for key in keys if key != batch_key]

    @staticmethod
    def _default_max_epochs(n_cells):
        """Return train()'s default max_epochs, which for PIANO is the same for any number of cells."""
        return PIANO_DEFAULTS['max_epochs']

    def train(self, max_epochs=None, accelerator='auto', devices='auto', train_size=None, validation_size=None,
              shuffle_set_split=True, load_sparse_tensor=False, batch_size=_DEFAULT_BATCH_SIZE,
              early_stopping=PIANO_DEFAULTS['early_stopping'], datasplitter_kwargs=None, plan_config=None,
              plan_kwargs=None, datamodule=None, trainer_config=None,
              checkpoint_dir=None, checkpoint_epochs=None, show_minibatch_progress=False, shuffle=SHUFFLE, drop_last=None,
              patience=None, min_delta=None, **trainer_kwargs):
        """
        Train the model, as piano.model.SCVI.train, which documents the arguments: accelerator and devices (and the
        rule that accelerator='cpu' never uses a GPU memory mode), checkpoint_dir and checkpoint_epochs, the training
        output (a line per epoch with PIANO's losses and weights; enable_progress_bar and show_minibatch_progress), the
        arguments that raise NotImplementedError, and second calls, which train on.
        Every argument is checked before training starts. The differences are PIANO's:

        :param max_epochs: None: PIANO's 50 epochs.
        :param batch_size: Cells per training minibatch (PIANO's 512); PIANO drops the last incomplete minibatch of an
            epoch, so an epoch with fewer cells than batch_size raises a ValueError: lower batch_size, or pass
            drop_last=False.
        :param drop_last: None (default) and True drop an epoch's last incomplete minibatch; False keeps it.
        :param early_stopping: Stop early when the training loss that early_stopping_monitor names has not improved by
            min_delta for patience epochs (PIANO's 1.0 and 5 by default).
            min_delta is in the monitored loss's units, so set it for the loss chosen.
        :param trainer_kwargs: As in piano.model.SCVI.train, with early_stopping_monitor naming one of PIANO's epoch
            losses on the training cells (no cells are held out, so scvi-tools' validation metrics are not available).
            The names follow scvi-tools' history keys where the quantity is the same; each epoch line shows the loss
            under its label in brackets: 'train_loss' (Total: reconstruction + KL weight x KL + adversary weight x
            adversary loss, the loss trained on), 'reconstruction_loss_train' (Nll), 'kl_local_train' (Kld, the
            unweighted KL divergence), 'weighted_elbo_train' (Elbo: reconstruction + KL weight x KL, not scvi-tools'
            unweighted ELBO) and 'unweighted_loss_train' (Ref: reconstruction + KL + adversary loss, the default).
            Exact names only; others raise a ValueError. The monitored loss also picks the final
            weights, with or without early stopping: the epoch with its lowest value. Losses that rise with the KL
            warm-up ('train_loss', 'weighted_elbo_train') tend to pick early epochs.
        :param plan_kwargs: lr, weight_decay, the KL weight (min_kld_weight, max_kld_weight, warmed up over
            n_annealing_epochs epochs; or scvi-tools' aliases min_kl_weight, max_kl_weight and n_epochs_kl_warmup) and
            the adversary's weight (min_adv_weight, max_adv_weight, warmed up over n_adv_annealing_epochs epochs),
            PIANO's by default. The adversary's weight is 0.5 throughout by default, and warms up
            over 200 epochs when min_adv_weight is below max_adv_weight. Other keys raise NotImplementedError.
        :param train_size: Only None: all cells train, none are held out for validation, so train_indices and
            validation_indices stay None.
        """
        # Restated for its docstring and PIANO's default batch size only: every argument goes on to the base class's
        # train(). First, so that locals() holds only the arguments (__class__ is there, as train calls super())
        arguments = {name: value for name, value in locals().items()
                     if name not in ('self', 'trainer_kwargs', '__class__')}
        super().train(**arguments, **trainer_kwargs)

    def _check_early_stopping_monitor(self, early_stopping_monitor):
        """Raise a ValueError unless early_stopping_monitor names a training loss PIANO's early stopping can monitor."""
        if not isinstance(early_stopping_monitor, str) or early_stopping_monitor not in EARLY_STOPPING_MONITORS:
            raise ValueError(f"early_stopping_monitor={early_stopping_monitor!r} is not one of PIANO's training "
                             f"losses: use one of {', '.join(map(repr, EARLY_STOPPING_MONITORS))}")

    def _early_stopping_metric(self, early_stopping_monitor):
        """Return the training plan's name (LOSS_KEYS) of the loss early_stopping_monitor names."""
        return EARLY_STOPPING_MONITORS[early_stopping_monitor]

    def get_counterfactuals(self, adata=None, covariates='marginal', batch_size=4096, mc_samples=0, memory_mode=None):
        """
        Return each cell's expected counts, decoded with other covariate values.

        The counts are a cells x genes array, decoded from each cell's latent representation. They are the NB mean,
        times one minus the dropout probability for gene_likelihood='zinb'. This also works before training, from the
        initial weights, without a warning.

        :param adata: None: the training cells (several AnnDatas concatenated in the order given); else an AnnData with
            the model's genes and covariate columns.
        :param covariates: 'marginal' (default) averages each categorical covariate over its labels and keeps each
            cell's continuous covariates, which gives batch-corrected counts. None keeps each cell's own covariates,
            which gives the reconstruction. A dict {covariate: value} replaces the covariates it names for every cell
            and keeps the others.
            A categorical covariate takes one label, several labels (a list, tuple, numpy array, pandas Series or other
            iterable, each weighted 1/k for k labels) or 'marginal' (each of its n labels weighted 1/n). Labels match
            the training labels as strings, so 1, 1.0 or True match '1', '1.0' or 'True'. The unlabeled value 'Unknown'
            sets the covariate to zeros, as for unlabeled training cells. A missing value (NaN, None, pd.NA) is not a
            label and raises.
            A continuous covariate takes one value, which replaces each cell's own.
            A sparse continuous covariate takes a dict {category: value}, e.g. {'A': 0.05, 'B': 0.5}, and sets its other
            categories to 0; an empty dict or None sets all of them to 0. Query cells whose category was not seen in
            training must have that covariate replaced this way.
        :param batch_size: Cells per minibatch, an integer of at least 1; None: the mode's default (4096), as in
            get_latent_representation.
        :param mc_samples: 0: decode each cell's posterior mean; a positive number averages that many draws from each
            cell's posterior (from torch's global generator, so they differ from call to call).
        :param memory_mode: Where this call reads its cells from, as in get_latent_representation; None (default): the
            model's memory mode.
        """
        validate_integer('batch_size', batch_size, 1, allow_none=True)
        if adata is None:
            self._check_has_adata('get the counterfactuals of its cells',
                                  'pass adata, or load the model with load(dir_path, adata=...)')
        config, encodings = self._call_config(), self._model_state.encodings
        # Each categorical covariate's labels as a list, read once: a generator would be used up by the first check
        covariates = canonical_counterfactual_covariates(covariates, config)
        # The arguments first, before any data are read, so typos fail fast; the decoder needs the covariates the model
        # was trained with. The memory mode after them, as its GPU fallback warns
        check_counterfactual_covariates(covariates, config)
        check_mc_samples(mc_samples)
        memory_mode = inference_memory_mode(memory_mode, config)
        self._check_memory_mode_reads_sparse_covariates(memory_mode)
        if adata is not None:
            validate_counterfactual_query(adata, covariates, memory_mode, config, encodings)

        loader = self._inference_loader(adata, batch_size, memory_mode, config)
        # covariates=None decodes the cells' own covariates (a reconstruction): no mask and values
        mask, values = None, None
        if covariates is not None:
            mask, values = counterfactual_mask_and_values(covariates, encodings)
        with inference_settings(config):
            return self.module.get_counterfactuals(loader, mask=mask, counterfactuals=values, mc_samples=mc_samples)

    def get_normalized_expression(self, *args, **kwargs):
        """Not available: PIANO's counterpart is get_counterfactuals (NotImplementedError)."""
        raise NotImplementedError("get_normalized_expression is not available in piano.model.PIANO: use "
                                  "get_counterfactuals(covariates='marginal') for batch-corrected expected counts, or a "
                                  "dict of covariate values for other counterfactuals")
