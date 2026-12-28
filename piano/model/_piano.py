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
from piano.core.adata_checks import checked_adata_list
from piano.core.panels import resolve_gene_availability
from piano.core.config import EARLY_STOPPING_MONITORS, check_covariate_kinds, validate_integer
from piano.core.defaults import PIANO_DEFAULTS, PIANO_DISTRIBUTION
from piano.core.counterfactuals import (
    canonical_counterfactual_covariates, check_counterfactual_covariates, counterfactual_mask_and_values,
    validate_counterfactual_query,
)
from piano.core.inference import check_mc_samples, inference_memory_mode, inference_settings, wrap_scalar_index
from piano.model._arguments import PLAN_KWARGS_SETTINGS, get_init_args, resolve_constructor_settings
from piano.model._base import _BaseModel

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


class PIANO(_BaseModel):
    """
    PIANO's own model in the API of piano.model.SCVI (scvi-tools' model classes), with setup_anndata's arguments in the
    constructor. Scripts written for piano.model.SCVI that use the keys both classes share run with this class by
    changing its name. PIANO does not accept exact, dispersion, a training fraction, or a validation monitor.

        piano.settings.seed = 0
        model = piano.model.PIANO(adata, layer='counts', categorical_covariate_keys=['batch', 'donor'])
        model.train()
        adata.obsm['X_PIANO'] = model.get_latent_representation()

    The defaults are PIANO's: an adversary that keeps the categorical covariates
    out of the latent space, a negative binomial likelihood with mean and inverse dispersion, 3 hidden layers of 256 units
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
    same way, with a warning. With gene_availability, training and counterfactual prediction require a known
    source batch for each cell. Explicit latent queries ignore batch labels and covariates.

    :param adata: An AnnData or an open AnnTile with raw counts, or a list with matching genes unless
        gene_availability specifies panels.
        Open AnnTile datasets use X directly. Leave layer and sparse_continuous_covariate_keys unset.
    :param layer: The layer holding the raw counts; None: X.
    :param gene_availability: With batch_key, use 'auto' for each dataset's gene names or map each batch label to
        its measured genes. Training uses the union in first-seen order. Explicit latent queries ignore batch labels,
        so replace unmeasured entries in a padded query with zeros. Only measured training genes contribute to the
        reconstruction loss. Requires mu-theta and negative binomial counts. None assumes matching genes.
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
    :param panel_dropout_rate: Probability in [0, 1) of restricting a cell's encoder inputs during training
        to genes shared with another panel after thinning and input dropout. The panel is chosen uniformly from
        distinct panels hiding at least one measured gene. Cells without a choice keep their inputs. Positive rates
        require distinct panels in gene_availability. Reconstruction targets and inference are unchanged.
    :param input_dropout_rate: Probability in [0, 1) of independently zeroing each gene in each cell after optional
        thinning during training. Retained counts are unchanged. The default of 0.0 disables input dropout.
    :param count_thinning: Optional pair of retention probabilities (0 < minimum <= maximum <= 1). During training,
        draw a uniform probability for each gene in each cell and thin its integer count by binomial sampling.
        Only the encoder sees the thinned counts. None (default) disables thinning.
    :param layer_norm: Apply layer normalization without a learned scale or shift before batch normalization
        in every encoder and decoder hidden layer. Requires n_hidden of at least 2. Off by default.
    :param batchnorm_eps: Positive number added to the variance in batch normalization and, when enabled, layer
        normalization. None uses the torch default of 1e-5.
    :param batchnorm_momentum: The weight of each new minibatch in the batch normalization layers' running statistics,
        a number in [0, 1]; None (default): 0.1, torch's default. 0 freezes the running statistics. torch's cumulative
        average (torch's momentum=None) is not available.
    :param epsilon: The floor of the latent posterior's standard deviation, a number above 0; None (default): 1e-5.
        piano.model.SCVI instead adds its epsilon to the posterior variance (default 1e-4, scvi-tools' var_eps).
    :param distribution: The count distribution, 'nb' or 'zinb' in any case (alias gene_likelihood); None: 'nb'.
        'poisson' and 'normal' raise NotImplementedError.
    :param parameterization: 'mu-theta' (default) uses the library size times the decoder proportions for the
        negative binomial mean. 'ksi-psi' fits a generalized linear model for the mean.
    :param adversarial: Train the adversary on the categorical covariates (without batch_key or
        categorical_covariate_keys it has nothing to predict, so it is turned off, with a warning). The adversary's
        weight and warm-up are training settings, given in train(plan_kwargs=...).
    :param stratify_column: The obs column of the classes for stratified sampling; needs samples_per_class.
    :param samples_per_class: Cells drawn per class of stratify_column in each epoch; None: no stratified sampling.
        It needs train(shuffle=True): with shuffle=False train() raises a ValueError.
    :param dispersion: scVI's inverse dispersion setting, which PIANO's model does not have: any value but None raises a
        ValueError (use piano.model.SCVI).
    :param copy_adata: True copies in-memory AnnData counts. False (default) shares them. Backed and
        indexed counts stay shared in either case. Keep shared data unchanged while using the model.
    :param memory_mode: Where AnnData counts are held ('GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed'); None picks
        'GPU' when training on a GPU and 'CPU' on the CPU. Indexed reads fetch counts lazily in every mode.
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
    # By default PIANO's early stopping monitors the unweighted sum of its reconstruction, KL and adversary losses on
    # the training cells; there are no validation cells
    _early_stopping_monitor = 'unweighted_loss_train'
    # The class's defaults of the constructor settings that have an alias (their arguments default to None)
    _setting_defaults = {'latent_size': PIANO_DEFAULTS['latent_size'], 'distribution': PIANO_DISTRIBUTION}
    # scVI's settings, which PIANO takes no argument for (dispersion only None, train_size only None), and the settings'
    # batch_key, which is scVI mode's: PIANO holds its batch_key as the first categorical covariate key
    _settings_not_taken = ('exact', 'dispersion', 'train_size', 'batch_key')

    def __init__(self, adata, *, layer=None, batch_key=None, gene_availability=None, categorical_covariate_keys=None,
                 continuous_covariate_keys=None, sparse_continuous_covariate_keys=None,
                 n_hidden=PIANO_DEFAULTS['n_hidden'], latent_size=None, n_layers=PIANO_DEFAULTS['n_layers'],
                 dropout_rate=0.1, decoder_dropout_rate=0.0, count_thinning=None, input_dropout_rate=0.0,
                 panel_dropout_rate=0.0, layer_norm=False, batchnorm_eps=None, batchnorm_momentum=None, epsilon=None,
                 distribution=None, parameterization='mu-theta', adversarial=PIANO_DEFAULTS['adversarial'],
                 stratify_column=None, samples_per_class=None, dispersion=None, copy_adata=False, memory_mode=None,
                 num_workers='auto', compile_model=None, matmul_precision=PIANO_DEFAULTS['matmul_precision'],
                 deterministic=False, random_seed=None, n_latent=None, gene_likelihood=None, **other_keywords):
        # First, so that locals() holds only the arguments; other_keywords are only refused, never recorded
        init_args = get_init_args(locals())
        del init_args['other_keywords']
        _check_constructor_keywords(other_keywords)
        settings = resolve_constructor_settings(init_args, self._setting_defaults, exclude=('batch_key', 'dispersion'))
        if gene_availability is not None:
            settings['gene_availability'] = resolve_gene_availability(checked_adata_list(adata), batch_key,
                                                                      gene_availability)
        if dispersion is not None:
            raise ValueError(f"dispersion={dispersion!r} is scVI's inverse dispersion setting, which PIANO's model "
                             "does not have: leave it out, or use piano.model.SCVI")
        # Before batch_key joins the categorical covariates, so that an error names it as typed
        check_covariate_kinds(batch_key, settings['categorical_covariate_keys'],
                              settings['continuous_covariate_keys'], settings['sparse_continuous_covariate_keys'])
        settings['categorical_covariate_keys'] = self._covariate_keys_with_batch_key_first(
            batch_key, settings['categorical_covariate_keys'])
        if adversarial and not settings['categorical_covariate_keys']:
            # Disable it here so configuration does not warn a second time.
            warn("adversarial=True has no effect without categorical covariates, so adversarial training is turned "
                 "off: give batch_key or categorical_covariate_keys, or pass adversarial=False")
            settings['adversarial'] = False
        super().__init__(adata, init_args, settings)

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

    def _check_early_stopping_monitor(self, early_stopping_monitor):
        """Raise a ValueError unless early_stopping_monitor names a training loss PIANO's early stopping can monitor."""
        if not isinstance(early_stopping_monitor, str) or early_stopping_monitor not in EARLY_STOPPING_MONITORS:
            raise ValueError(f"early_stopping_monitor={early_stopping_monitor!r} is not one of PIANO's training "
                             f"losses: use one of {', '.join(map(repr, EARLY_STOPPING_MONITORS))}")

    def _early_stopping_metric(self, early_stopping_monitor):
        """Return the training plan's name (LOSS_KEYS) of the loss early_stopping_monitor names."""
        return EARLY_STOPPING_MONITORS[early_stopping_monitor]

    def get_counterfactuals(self, adata=None, covariates='marginal', *, indices=None, mc_samples=0, batch_size=None,
                            memory_mode=None, traversal='auto'):
        """
        Return each cell's expected counts, decoded with other covariate values.

        The counts are a cells x genes array, decoded from each cell's latent representation. They are the NB mean,
        times one minus the dropout probability for gene_likelihood='zinb'. This also works before training, from the
        initial weights, without a warning.

        :param adata: None: the training cells (several AnnDatas concatenated in the order given); else an AnnData with
            the model's genes and covariate columns. With gene_availability each source batch needs its measured
            genes. Predictions cover the target panel and scale to the observed count on overlapping genes.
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
        :param indices: All cells by default. Select positions, unique observation names, or a boolean mask.
            The query must contain the required columns. Only selected cells are checked for invalid
            covariate values. Omit indices to check all cells.
            Repeated cells receive independent draws. A scalar position or name returns one vector.
        :param batch_size: Cells per minibatch, an integer of at least 1; None: the mode's default (4096), as in
            get_latent_representation.
        :param mc_samples: 0: decode each cell's posterior mean; a positive number averages that many draws from each
            cell's posterior (from torch's global generator, so they differ from call to call).
        :param traversal: 'auto' allows physical block reads. Use 'logical' to draw samples in input order.
            Results always follow input order, but changing traversal can change seeded samples.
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
        if config.model.gene_availability is not None and isinstance(covariates, dict):
            if 'Unknown' in covariates.get(config.categorical_covariate_keys[0], ()):
                raise ValueError("gene_availability requires a known target batch. Replace 'Unknown' with its label.")
        check_mc_samples(mc_samples)
        memory_mode = inference_memory_mode(memory_mode, config)
        self._check_memory_mode_reads_sparse_covariates(memory_mode)
        indices, scalar = wrap_scalar_index(indices)
        rows = self._prediction_rows(adata, indices, memory_mode)
        if adata is not None:
            validate_counterfactual_query(adata, covariates, memory_mode, config, encodings, rows)

        # covariates=None decodes the cells' own covariates (a reconstruction): no mask and values
        mask, values = None, None
        if covariates is not None:
            mask, values = counterfactual_mask_and_values(covariates, encodings)
        batches = self._inference_loader(adata, batch_size, memory_mode, config, traversal,
                                         len(encodings.var_names), rows)
        with batches as loader, inference_settings(config):
            counts = self.module.get_counterfactuals(loader, mask=mask, counterfactuals=values, mc_samples=mc_samples)
        return counts[0] if scalar else counts
