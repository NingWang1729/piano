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

The settings object: every setting of a model, held and checked in one place.

Four frozen groups (ModelConfig, DataConfig, TrainingConfig, OutputConfig) make one frozen Config. Field names are
piano's setting names, which the model classes take (with scvi-tools' names as aliases) and their settings view shows.
Each check of a setting value alone (no AnnData) lives here, in three places:

- each group's __post_init__: the rules of its own fields, their canonical spelling (any-case names) and builtin
  values (numpy scalars become int, float or bool; covariate key lists become tuples; outdir a str);
- Config.__post_init__: the rules across groups, scVI mode's and exact scVI mode's included; it stores train_size as a
  float and checkpoint_epochs as a tuple of ints;
- build_config: creation only, filling in the mode's defaults (DEFAULTS_BY_IMPLEMENTATION) and returning the creation
  notes (warnings that must fire once, at creation, not at every change).

Every Config(...) and Config.replace(...) runs the first two, so a value set at creation or changed later is checked by
the same code, with the same messages. Checks that need the AnnDatas (columns, cell counts) are not here.
"""

import dataclasses
import functools
import math
import numbers
import os
import warnings
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from piano._warnings import warn
from piano.core.defaults import (
    DEFAULTS_BY_IMPLEMENTATION, EXACT_SCVI_DEFAULTS, MAX_ADV_WEIGHT, MIN_ADV_WEIGHT, PIANO_DEFAULTS, SCVI_DEFAULTS,
)
from piano.core.scvi_mode import SCVI_TRAIN_FRACTION, scvi_max_epochs

# Modes a model trains in (mode=..., any case): PIANO's model, or scVI's
MODES = ('piano', 'scvi')
# Memory modes, in their canonical spelling (memory_mode=..., any case)
MEMORY_MODES = ('GPU', 'SparseGPU', 'CPU', 'SparseCPU', 'backed')
MEMORY_MODE_BY_NAME = {mode.lower(): mode for mode in MEMORY_MODES}
# Float32 matmul precisions piano accepts (torch.set_float32_matmul_precision): 'highest' is full FP32, 'high' allows
# TF32 on Ampere and newer GPUs. 'medium' (bf16, which changes results also on the CPU) is not offered
MATMUL_PRECISIONS = ('highest', 'high')
# Largest seed numpy's legacy generator (and scvi.settings.seed) accepts; the model classes seed it with this value
MAX_SEED = 2**32 - 1
# PIANO mode's NB parameterizations
PARAMETERIZATIONS = ('ksi-psi', 'mu-theta')
# The count distributions (likelihoods) of the models, and scvi-tools' others, which piano could have later
DISTRIBUTIONS = ('nb', 'zinb')
SCVI_ONLY_DISTRIBUTIONS = ('poisson', 'normal')
# scVI mode's inverse dispersions, and scvi-tools' others, which scVI mode could have later
DISPERSIONS = ('gene-batch', 'gene')
SCVI_ONLY_DISPERSIONS = ('gene-label', 'gene-cell')
# The losses of PIANO mode's training epochs, which early stopping can monitor (PIANO's early_stopping_monitor)
LOSS_KEYS = ('total', 'elbo', 'nll', 'kld', 'adv', 'ref')
# The losses the model classes' PIANO early stopping can monitor, by early_stopping_monitor's name, mapped to the
# training plan's loss (LOSS_KEYS). scvi-tools' history names where the quantity is the same: the loss trained on, the
# reconstruction loss and the unweighted KL divergence. PIANO's own names for the KL-weighted ELBO without the adversary
# and the unweighted sum of the reconstruction, KL and adversary losses. The adversary's loss is left out: its lowest
# epoch is the one whose latent predicts the covariates best, the least integrated
EARLY_STOPPING_MONITORS = {
    'train_loss': 'total', 'reconstruction_loss_train': 'nll', 'kl_local_train': 'kld',
    'weighted_elbo_train': 'elbo', 'unweighted_loss_train': 'ref',
}

# Settings unavailable in scVI mode must keep their field defaults below.
SCVI_MODE_FIXED_SETTINGS = ('min_adv_weight', 'max_adv_weight', 'decoder_dropout_rate', 'count_thinning',
                            'input_dropout_rate', 'layer_norm', 'gene_availability', 'panel_dropout_rate')

# The settings that make up the model kwargs (Config.model_kwargs), the network's constructor settings
MODEL_KWARGS_SETTINGS = (
    'n_hidden', 'n_layers', 'latent_size', 'adversarial', 'dropout_rate', 'decoder_dropout_rate', 'batchnorm_eps',
    'batchnorm_momentum', 'epsilon', 'distribution', 'count_thinning', 'input_dropout_rate', 'layer_norm',
    'panel_dropout_rate',
)


# ---------------------------------------------------------------------------
# Value rules, each raising with the message piano gives for it
# ---------------------------------------------------------------------------
def canonical_mode(mode):
    """Return the canonical (lowercase) spelling of mode given in any case ('scVI' gives 'scvi'), raising for others."""
    if not isinstance(mode, str) or mode.lower() not in MODES:
        raise ValueError(f"mode must be 'piano' or 'scvi' (in any case), not {mode!r}")
    return mode.lower()

def canonical_traversal(traversal):
    """Normalize the inference traversal shared by latent and counterfactual predictions."""
    if not isinstance(traversal, str) or traversal.lower() not in ('auto', 'logical'):
        raise ValueError(f"traversal must be 'auto' or 'logical' (in any case), got {traversal!r}")
    return traversal.lower()

def canonical_memory_mode(memory_mode):
    """
    Return the canonical spelling of a memory mode given in any case ('cpu' gives 'CPU'), which the rest of the code
    compares against. An unknown memory mode raises here, as it would otherwise only fail when the data is prepared.
    """
    if not isinstance(memory_mode, str) or memory_mode.lower() not in MEMORY_MODE_BY_NAME:
        raise ValueError(f"memory_mode must be one of {MEMORY_MODES} (in any case), not {memory_mode!r}")
    return MEMORY_MODE_BY_NAME[memory_mode.lower()]


def canonical_dispersion(dispersion):
    """
    Return the canonical (lowercase) spelling of a dispersion given in any case ('Gene' gives 'gene').

    scvi-tools' other dispersions raise NotImplementedError, and any other value a ValueError.
    """
    if isinstance(dispersion, str) and dispersion.lower() in SCVI_ONLY_DISPERSIONS:
        raise NotImplementedError(f"dispersion={dispersion.lower()!r} is not supported yet: use one of {DISPERSIONS}")
    if not isinstance(dispersion, str) or dispersion.lower() not in DISPERSIONS:
        raise ValueError(f'dispersion must be one of {DISPERSIONS} (in any case), not {dispersion!r}')
    return dispersion.lower()


def canonical_parameterization(parameterization):
    """
    Return the canonical (lowercase) spelling of a parameterization given in any case ('Mu-Theta' gives 'mu-theta').
    A parameterization without a model raises here, rather than training a different model than requested.
    """
    if not isinstance(parameterization, str) or parameterization.lower() not in PARAMETERIZATIONS:
        raise ValueError(f"parameterization must be one of {PARAMETERIZATIONS} (in any case), not {parameterization!r}")
    return parameterization.lower()


def canonical_distribution(name, value):
    """
    Return the canonical (lowercase) spelling of a count distribution given in any case ('NB' gives 'nb').

    scvi-tools' other likelihoods ('poisson', 'normal') raise NotImplementedError, and any other value a ValueError.
    Both errors show name (the argument as typed) and the distributions piano has.
    """
    if isinstance(value, str) and value.lower() in SCVI_ONLY_DISTRIBUTIONS:
        raise NotImplementedError(f"{name}={value!r} is not supported yet: use 'nb' or 'zinb'")
    if not isinstance(value, str) or value.lower() not in DISTRIBUTIONS:
        raise ValueError(f"{name} must be 'nb' or 'zinb' (in any case), not {value!r}")
    return value.lower()


def canonical_matmul_precision(matmul_precision):
    """Return the canonical (lowercase) spelling of a float32 matmul precision given in any case ('HIGH' gives 'high')."""
    if not isinstance(matmul_precision, str) or matmul_precision.lower() not in MATMUL_PRECISIONS:
        raise ValueError(f"matmul_precision must be one of {MATMUL_PRECISIONS} (in any case), not {matmul_precision!r}")
    return matmul_precision.lower()


def check_early_stopping_metric(metric):
    """
    Raise a RuntimeError unless metric is one of the training plan's losses (LOSS_KEYS), which its early stopping reads.

    The model classes translate early_stopping_monitor into this name, so an unknown one is a bug in piano; it raises
    when the training plan is built, rather than after a whole epoch.
    """
    if metric not in LOSS_KEYS:
        raise RuntimeError(f"The training plan's early stopping metric must be one of {LOSS_KEYS}, not {metric!r}: "
                           "this is a bug in piano, please report it")


def check_exact_needs_scvi_mode(mode, exact):
    """Raise for exact=True outside scVI mode (mode in canonical spelling); also used by python -m piano."""
    if exact and mode != 'scvi':
        raise ValueError("exact=True reproduces scvi-tools' training, so it needs mode='scvi': set mode='scvi', or "
                         "leave exact=False")


def check_layer_fits_memory_mode(layer, memory_mode):
    """Raise if memory_mode cannot read counts from layer: backed mode reads them from X on disk."""
    if layer is not None and memory_mode == 'backed':
        raise ValueError(
            f"layer={layer!r} cannot be used with memory_mode='backed': backed mode reads counts from X on disk: "
            "write the counts layer to X, or use an in-memory memory mode"
        )


def check_sparse_covariates_fit_memory_mode(sparse_continuous_covariate_keys, memory_mode):
    """
    Raise an error if sparse continuous covariates are used in a memory mode other than SparseCPU.

    The model counts them toward its covariate size in every memory mode, but only SparseCPU datasets supply them, so
    other modes would fail at the first batch with a shape error ("mat1 and mat2 shapes cannot be multiplied").
    """
    if sparse_continuous_covariate_keys and memory_mode != 'SparseCPU':
        raise ValueError(
            f"sparse_continuous_covariate_keys is only supported in SparseCPU memory mode, not in {memory_mode} mode: "
            "use memory_mode='SparseCPU', or leave sparse_continuous_covariate_keys empty"
        )


def validate_column_name(name, value):
    """Raise a ValueError naming name unless value is the name of an obs column (a str), or None for none."""
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be the name of an obs column (a str) or None, not {value!r}")


def _check_layer_name(layer):
    """Raise unless layer is the name of a layer (a str), or None for X."""
    if layer is not None and not isinstance(layer, str):
        raise ValueError(
            f"layer must be the name of the layer that holds the raw counts (a str), or None to use X, not {layer!r}"
        )


def _check_num_workers(num_workers, memory_mode):
    """
    Raise an error for a number of DataLoader worker processes above 0 in a GPU memory mode ('auto' uses none there).

    GPU and SparseGPU datasets hold CUDA tensors, which forked worker processes cannot use. memory_mode is the mode
    actually used, after any fallback to a CPU memory mode on a machine without a CUDA GPU.
    """
    # 'auto' asks for no workers in a GPU memory mode (piano.core.devices.auto_num_workers)
    if memory_mode in ('GPU', 'SparseGPU') and num_workers != 'auto' and num_workers > 0:
        raise ValueError(
            f"num_workers must be 0 in memory_mode='{memory_mode}' (the data is held on the GPU and worker processes "
            f"cannot use CUDA), not {num_workers}: use num_workers=0 or 'auto', or memory_mode='CPU', 'SparseCPU' or "
            f"'backed'"
        )


def is_integer(value):
    """Return True if value is an integer (Python's or numpy's), not a bool (which Python counts as an integer)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def is_number(value):
    """
    Return True if value is a real number: an int, a float, or a numpy integer or floating scalar.

    Bools (also numpy's) are no numbers here, although Python counts True as 1. Other number types, such as
    fractions.Fraction, are refused too, as a saved model could not hold them.
    """
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def validate_number(name, value, *, above=None, at_least=None, below=None, at_most=None, allow_none=False):
    """
    Raise a ValueError naming name unless value is a finite number within the bounds given.

    above and at_least are lower bounds that value must exceed or reach, and below and at_most upper bounds it must
    stay under or reach at most. numpy's numbers and ints are taken. With allow_none, None is taken too, as the
    setting's default. One message, which states the bounds, serves every value refused, so it always names the fix.
    """
    if value is None and allow_none:
        return
    # NaN and the infinities are numbers but not finite ones; the bounds are compared only for a finite number
    fits = is_number(value) and math.isfinite(value) and (
        (above is None or value > above) and (at_least is None or value >= at_least)
        and (below is None or value < below) and (at_most is None or value <= at_most))
    if not fits:
        raise ValueError(f"{name} must be {_shown_bounds(above, at_least, below, at_most)}, not {value!r}")


def canonical_count_thinning(name, value):
    """Return immutable bounds for the per-gene retention probabilities, or None to disable thinning."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be a pair (minimum, maximum) or None, got {value!r}")
    low, high = value
    validate_number(f"{name} minimum", low, above=0, at_most=1)
    validate_number(f"{name} maximum", high, above=0, at_most=1)
    if low > high:
        raise ValueError(f"{name} requires minimum <= maximum, got {value!r}")
    return float(low), float(high)

def _shown_bounds(above, at_least, below, at_most):
    """
    Return the text of validate_number's bounds in a message, such as 'a number in [0, 1)' (an interval is finite),
    'a finite number above 0', 'a finite number of at least 0' or, without bounds, 'a finite number'.
    """
    has_lower = at_least is not None or above is not None
    has_upper = below is not None or at_most is not None
    if has_lower and has_upper:
        lower = f'[{at_least}' if at_least is not None else f'({above}'
        upper = f'{below})' if below is not None else f'{at_most}]'
        return f'a number in {lower}, {upper}'

    # One bound or none
    if at_least is not None:
        return f'a finite number of at least {at_least}'
    if above is not None:
        return f'a finite number above {above}'
    if below is not None:
        return f'a finite number below {below}'
    if at_most is not None:
        return f'a finite number of at most {at_most}'
    return 'a finite number'


def _shown_integer(value):
    """Return the text of the integer value in a message, with the largest seed written as 2**32 - 1."""
    return '2**32 - 1' if value == MAX_SEED else str(value)


def _is_auto_in_any_case(value):
    """
    Return True if value is the str 'auto' in any case, as num_workers takes it before it is stored as 'auto'
    (piano.core.devices.is_auto checks the stored spelling; devices imports this module, so it cannot be used here).
    """
    return isinstance(value, str) and value.lower() == 'auto'


def validate_num_workers(name, value):
    """
    Raise a ValueError naming name unless value is 'auto' (in any case) or a number of DataLoader workers (an integer
    of at least 0).
    """
    if _is_auto_in_any_case(value):
        return
    if not is_integer(value):
        raise ValueError(f"{name} must be an integer or 'auto', not {value!r}")
    validate_integer(name, value, minimum=0)


def canonical_num_workers(name, value):
    """Return the num_workers setting as stored: 'auto' for 'auto' in any case, else the number of workers."""
    return 'auto' if _is_auto_in_any_case(value) else value


def validate_integer(name, value, minimum, maximum=None, allow_none=False):
    """
    Raise a ValueError naming name unless value is an integer from minimum up to maximum (None: no maximum).

    numpy's integers are taken. Floats are refused, even whole ones, as are bools. With allow_none, None is taken too,
    as the setting's default.
    """
    if value is None and allow_none:
        return
    if maximum is not None and not (is_integer(value) and minimum <= value <= maximum):
        raise ValueError(f"{name} must be an integer from {minimum} to {_shown_integer(maximum)}, not {value!r}")
    if not is_integer(value):
        raise ValueError(f"{name} must be an integer, not {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {value!r}")


def _check_checkpoint_epochs(checkpoint_epochs, max_epochs):
    """
    Raise a ValueError unless checkpoint_epochs is None or a list (or tuple) of distinct integers from 1 to max_epochs:
    the numbers of trained epochs after which to save the weights.
    """
    if checkpoint_epochs is None:
        return
    # Messages show the epochs as the list the model classes take; a Config stores them as a tuple
    shown = list(checkpoint_epochs) if isinstance(checkpoint_epochs, tuple) else checkpoint_epochs
    if not isinstance(checkpoint_epochs, (list, tuple)) or len(checkpoint_epochs) == 0:
        raise ValueError(
            f"checkpoint_epochs must be a non-empty list of epoch numbers (e.g. [50, 100]) or None, not {shown!r}"
        )
    for epoch in checkpoint_epochs:
        # True or False is no epoch number
        if not is_integer(epoch):
            raise ValueError(f"checkpoint_epochs must hold integers, not {epoch!r} in {shown!r}")
        if not 1 <= epoch <= max_epochs:
            raise ValueError(
                f"checkpoint_epochs must be from 1 to max_epochs={max_epochs} (numbers of trained epochs), not {epoch} "
                f"in {shown!r}"
            )
    if len(set(checkpoint_epochs)) != len(checkpoint_epochs):
        raise ValueError(f"checkpoint_epochs must not repeat an epoch: {shown!r}")


def validate_bool(name, value, allow_none=False):
    """
    Raise a ValueError naming name unless value is True or False.

    numpy's bools are taken. Other values are refused, such as the str 'False', which would count as true, or 0 and 1.
    With allow_none, None is taken too, as the setting's default.
    """
    if value is None and allow_none:
        return
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, not {value!r}")

def validate_layer_norm_width(n_hidden, layer_norm, *, prefix=''):
    """Reject layer normalization when centering would erase every cell's signal."""
    if layer_norm and n_hidden == 1:
        raise ValueError(f"{prefix}layer_norm requires {prefix}n_hidden of at least 2. "
                         "With only one hidden unit, every cell normalizes to zero.")

def _check_checkpoint_epochs_have_outdir(outdir, checkpoint_epochs):
    """Raise if checkpoint_epochs, which saves weight files, is set while outdir=None, which writes no files."""
    if outdir is None and checkpoint_epochs is not None:
        raise ValueError(
            "checkpoint_epochs saves weights to files, but outdir=None writes none: give an outdir, or set "
            "checkpoint_epochs=None"
        )


def _check_exact_random_seed(random_seed):
    """Raise a ValueError for random_seed=None, since exact scVI mode reproduces a seeded scvi-tools run."""
    # A directly constructed Config can keep None. Exact scVI needs a seed for the split and CUDA generator.
    if random_seed is None:
        raise ValueError("exact=True reproduces a seeded scvi-tools run, so it needs a random_seed: give an integer "
                         "from 0 to 2**32 - 1")


def _check_scvi_train_size(train_size):
    """Raise for a train_size scVI mode cannot take: anything but None or a number above 0 and at most 1."""
    if train_size is None:
        return
    # Unlike scvi-tools, reject True as a fraction. NaN also fails the range check.
    if not (is_number(train_size) and 0 < train_size <= 1):
        raise ValueError(
            f"train_size must be None (scVI's default split, {SCVI_TRAIN_FRACTION:.0%} of the cells for training) "
            f"or a number above 0 and at most 1, not {train_size!r}"
        )


def _check_piano_train_size(train_size):
    """Raise for any train_size but None: PIANO mode trains on all cells."""
    if train_size is not None:
        raise ValueError(
            f"train_size is for mode='scvi': PIANO mode trains on all cells and holds none out for validation, so "
            f"it cannot take train_size={train_size!r}: leave train_size as None or set mode='scvi'"
        )


def _check_scvi_fixed_settings(group):
    """Raise for a setting of SCVI_MODE_FIXED_SETTINGS in group (a settings group) that is not at its field default."""
    for group_field in dataclasses.fields(group):
        if group_field.name in SCVI_MODE_FIXED_SETTINGS and getattr(group, group_field.name) != group_field.default:
            raise ValueError(
                f"{group_field.name} has no meaning in scVI mode, which uses scVI's own values: leave it at its default"
            )


def _check_listed_once(name, keys, kind):
    """
    Raise a ValueError naming the first key that keys lists more than once; name is the setting or argument as typed.

    Each covariate enters the model once, so a repetition is refused rather than resolved silently. kind names what a
    key is ('column', or a sparse covariate's pair) in the message.
    """
    seen = set()
    for key in keys:
        if key in seen:
            raise ValueError(f"{name} lists {key!r} more than once: list each {kind} once")
        seen.add(key)


def canonical_covariate_keys(name, keys):
    """
    Return the covariate keys as a tuple of builtin str, and () for None.

    keys is a list, tuple, pandas Index or one-dimensional numpy array of column names. A bare str raises a ValueError
    that names the list it should be, since it would be read as one column per character. Keys that are not str raise
    too, and so does a key listed twice. The messages name name (the setting or argument as typed).
    """
    if keys is None:
        return ()
    if isinstance(keys, str):
        raise ValueError(f"{name} must be a list of column names, such as [{keys!r}], not the str {keys!r}")
    is_list_like = isinstance(keys, (list, tuple, pd.Index)) or (isinstance(keys, np.ndarray) and keys.ndim == 1)
    if not is_list_like:
        raise ValueError(f"{name} must be a list of column names (str), not {keys!r}")
    for key in keys:
        if not isinstance(key, str):
            raise ValueError(f"{name} must hold column names (str), not {key!r}")
    # numpy's str elements become builtin str
    keys = tuple(str(key) for key in keys)
    _check_listed_once(name, keys, 'column')
    return keys


def canonical_sparse_covariate_pairs(name, pairs):
    """
    Return the sparse continuous covariate keys as a tuple of (category column, value column) tuples, and () for None.

    pairs is a list or tuple of pairs, each a list or tuple of two column names (str). Other values, and a pair listed
    twice, raise a ValueError naming the setting name.
    """
    if pairs is None:
        return ()
    message = (f"{name} must be a list of (category column, value column) pairs, such as [('cell_type', 'score')], "
               f"not {pairs!r}")
    if not isinstance(pairs, (list, tuple)):
        raise ValueError(message)
    for pair in pairs:
        is_pair = isinstance(pair, (list, tuple)) and len(pair) == 2
        if not is_pair or not all(isinstance(key, str) for key in pair):
            raise ValueError(message)
    pairs = tuple((str(category), str(value)) for category, value in pairs)
    _check_listed_once(name, pairs, '(category column, value column) pair')
    return pairs


def check_covariate_kinds(batch_key, categorical_keys, continuous_keys, sparse_pairs, flag_prefix=''):
    """
    Raise a ValueError naming the first column given both as a categorical covariate and as a continuous one.

    The categorical columns are batch_key (None: none) and categorical_keys; the continuous ones are continuous_keys and
    the value columns of sparse_pairs. A pair's category column only says which covariate its value belongs to, so it
    may also be a categorical covariate. The message names the settings with flag_prefix ('--' for flags).
    """
    # Each continuous column with the setting that first lists it
    continuous = {}
    for key in continuous_keys:
        continuous.setdefault(key, 'continuous_covariate_keys')
    for _, value_column in sparse_pairs:
        continuous.setdefault(value_column, "sparse_continuous_covariate_keys (as a pair's value column)")

    categorical = [] if batch_key is None else [('batch_key', batch_key)]
    categorical += [('categorical_covariate_keys', key) for key in categorical_keys]
    for name, column in categorical:
        if column in continuous:
            raise ValueError(f"{flag_prefix}{name} and {flag_prefix}{continuous[column]} both name {column!r}: list it "
                             "as one kind of covariate only, categorical or continuous")


def canonical_output_folder(name, folder):
    """
    Return the folder for training files as a str, with a leading '~' expanded to the home folder, and None for None.

    folder is a str or an os.PathLike, such as a pathlib.Path; None writes no files. The empty str and other values
    raise a ValueError naming name.
    """
    if folder is None:
        return None
    if not isinstance(folder, (str, os.PathLike)):
        raise ValueError(f"{name} must be a folder (a str or a path) or None, not {folder!r}")
    folder = os.fspath(folder)
    if folder == '':
        raise ValueError(f"{name} must be a folder or None, not '': give a folder for the files, or None to write none")
    return os.path.expanduser(folder)


# ---------------------------------------------------------------------------
# The value rules of each group's settings, by field name. Each rule takes the name its message shows and the value,
# and raises for a value the setting cannot take. A group checks its own values first, before any rule that reads them
# (_validate_values); the model classes check the arguments a user types against the same rules, under the typed names
# (validate_setting)
# ---------------------------------------------------------------------------
MODEL_VALUE_RULES = {
    'exact': validate_bool,
    'layer_norm': validate_bool,
    # The network's size: None selects the mode's default at creation
    'n_hidden': functools.partial(validate_integer, minimum=1, allow_none=True),
    'n_layers': functools.partial(validate_integer, minimum=1, allow_none=True),
    'latent_size': functools.partial(validate_integer, minimum=1, allow_none=True),
    # Dropout probabilities: 1 would drop every unit
    'dropout_rate': functools.partial(validate_number, at_least=0, below=1),
    'decoder_dropout_rate': functools.partial(validate_number, at_least=0, below=1),
    'input_dropout_rate': functools.partial(validate_number, at_least=0, below=1),
    'panel_dropout_rate': functools.partial(validate_number, at_least=0, below=1),
    # None selects the mode's numerical constants at creation. Batch normalization's
    # term added to the variance, and epsilon (the floor of PIANO's posterior standard deviation, added to scVI's
    # posterior variance): 0 could divide by zero
    'batchnorm_eps': functools.partial(validate_number, above=0, allow_none=True),
    'epsilon': functools.partial(validate_number, above=0, allow_none=True),
    # The share of each minibatch in batch normalization's running statistics: torch takes any float (None, a
    # cumulative average, is not offered), but only [0, 1] mixes the old and new statistics
    'batchnorm_momentum': functools.partial(validate_number, at_least=0, at_most=1, allow_none=True),
    # None selects the mode's default at creation
    'adversarial': functools.partial(validate_bool, allow_none=True),
}
DATA_VALUE_RULES = {
    'batch_key': validate_column_name,
    'copy_adata': validate_bool, 'shuffle': validate_bool, 'drop_last': validate_bool,
    # 'auto': the number for the training device and memory mode (piano.core.devices.auto_num_workers)
    'num_workers': validate_num_workers,
    # None: no stratified sampling
    'samples_per_class': functools.partial(validate_integer, minimum=1, allow_none=True),
}
TRAINING_VALUE_RULES = {
    'max_epochs': functools.partial(validate_integer, minimum=1),
    'batch_size': functools.partial(validate_integer, minimum=1),
    # 0: no warm-up, the maximum weight from the start. The adversary's is None in scVI mode, which has no adversary
    'n_annealing_epochs': functools.partial(validate_integer, minimum=0),
    'n_adv_annealing_epochs': functools.partial(validate_integer, minimum=0, allow_none=True),
    'patience': functools.partial(validate_integer, minimum=0),
    'lr': functools.partial(validate_number, above=0),
    'weight_decay': functools.partial(validate_number, at_least=0),
    'min_kld_weight': functools.partial(validate_number, at_least=0),
    'max_kld_weight': functools.partial(validate_number, at_least=0),
    'min_adv_weight': functools.partial(validate_number, at_least=0),
    'max_adv_weight': functools.partial(validate_number, at_least=0),
    'min_delta': functools.partial(validate_number, at_least=0),
    # A seed numpy's legacy generator and scvi-tools take; None until the model classes resolve it
    'random_seed': functools.partial(validate_integer, minimum=0, maximum=MAX_SEED, allow_none=True),
    'early_stopping': validate_bool,
    # None: the mode's default (compile_model) or False (deterministic)
    'compile_model': functools.partial(validate_bool, allow_none=True),
    'deterministic': functools.partial(validate_bool, allow_none=True),
}
OUTPUT_VALUE_RULES = {
    'print_epoch_lines': validate_bool, 'show_minibatch_progress': validate_bool, 'print_notes': validate_bool,
}
# The rules that also give a setting's canonical value, which the group stores (_store_canonical_group_values)
MODEL_CANONICAL_RULES = {'distribution': canonical_distribution, 'count_thinning': canonical_count_thinning}
DATA_CANONICAL_RULES = {
    'num_workers': canonical_num_workers,
    'categorical_covariate_keys': canonical_covariate_keys, 'continuous_covariate_keys': canonical_covariate_keys,
    'sparse_continuous_covariate_keys': canonical_sparse_covariate_pairs,
}
OUTPUT_CANONICAL_RULES = {'outdir': canonical_output_folder}
# The settings whose rule is validate_number, which hold a float
NUMBER_SETTINGS = tuple(name for rules in (MODEL_VALUE_RULES, TRAINING_VALUE_RULES) for name, rule in rules.items()
                        if getattr(rule, 'func', None) is validate_number)
VALUE_RULES = {
    **MODEL_VALUE_RULES, **MODEL_CANONICAL_RULES, **DATA_VALUE_RULES, **DATA_CANONICAL_RULES, **TRAINING_VALUE_RULES,
    **OUTPUT_VALUE_RULES, **OUTPUT_CANONICAL_RULES,
}


def validate_setting(setting, value, shown_name):
    """
    Raise if value breaks the value rule of the setting (VALUE_RULES), naming the setting shown_name.

    shown_name is the name the user typed, such as a model class's argument. A setting without a value rule passes.
    """
    if setting in VALUE_RULES:
        VALUE_RULES[setting](shown_name, value)


# The weights that warm up from a minimum to a maximum, as the settings (minimum, maximum)
WARMED_UP_WEIGHTS = (('min_kld_weight', 'max_kld_weight'), ('min_adv_weight', 'max_adv_weight'))


def falling_weight_texts(training, settings, shown_weight):
    """
    Return the warning texts for the warmed-up weights of training that settings set to fall over their warm-up.

    settings are the settings that a call (build_config, Config.replace, train()) sets: it warns only about the weights
    it sets. A weight falls when its minimum is above its maximum, which is taken but rarely meant.
    shown_weight(setting, value) is how a text shows each setting, by the name the caller takes it under.
    """
    texts = []
    for minimum, maximum in WARMED_UP_WEIGHTS:
        low, high = getattr(training, minimum), getattr(training, maximum)
        if (minimum in settings or maximum in settings) and low > high:
            texts.append(f"{shown_weight(minimum, low)} is above {shown_weight(maximum, high)}: the weight falls from "
                         "the first to the second over its warm-up; give a minimum at most the maximum for a weight "
                         "that rises or stays the same")
    return texts


def shown_weight(setting, value, marked, mark, shown_names=MappingProxyType({})):
    """
    Return 'name=value' for a weight setting in falling_weight_texts, followed by ' (mark)' if setting is in marked.

    The name is shown_names' for the setting, or the setting's own. marked are the settings the call did not give, such
    as those left at their defaults.
    """
    name = shown_names.get(setting, setting)
    return f"{name}={value!r}{f' ({mark})' if setting in marked else ''}"


def _validate_values(group, rules):
    """Raise for the first field of the settings group whose value breaks its rule in rules, naming the field."""
    for name, rule in rules.items():
        rule(name, getattr(group, name))


def _store_canonical_group_values(group, canonical_rules):
    """
    Set each field of the frozen settings group named in canonical_rules to the canonical value its rule gives.

    A rule raises, naming the field, for a value the setting cannot take.
    """
    for name, canonical in canonical_rules.items():
        object.__setattr__(group, name, canonical(name, getattr(group, name)))


# ---------------------------------------------------------------------------
# Builtin values: what a group stores, so saved settings hold plain Python values
# ---------------------------------------------------------------------------
def _as_builtin(name, value):
    """
    Return value with numpy scalars as Python's (np.int64(3) gives 3, np.float32 a float, np.bool_ a bool).

    The number setting name (NUMBER_SETTINGS) holds a float, also when given an int.
    """
    if name in NUMBER_SETTINGS and value is not None:
        return float(value)
    return value.item() if isinstance(value, np.generic) else value


def _store_builtins(group):
    """
    Set each field of the frozen group to its builtin value (_as_builtin).

    object.__setattr__ is the documented way for a frozen dataclass to set its own fields in __post_init__.
    """
    for group_field in dataclasses.fields(group):
        object.__setattr__(group, group_field.name, _as_builtin(group_field.name, getattr(group, group_field.name)))


# ---------------------------------------------------------------------------
# The settings groups and the Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """The network's settings, and the mode and implementation (exact) they are built for."""
    mode: str
    exact: bool
    n_hidden: int
    n_layers: int
    latent_size: int
    adversarial: bool
    dropout_rate: float
    distribution: str
    parameterization: str
    dispersion: str
    # The network's numerical constants, each mode's own by default (PIANO_DEFAULTS, SCVI_DEFAULTS): the batch
    # normalization's eps and momentum, and epsilon, which PIANO's network uses as the floor of the posterior's standard
    # deviation and scVI's adds to the posterior variance
    batchnorm_eps: float
    batchnorm_momentum: float
    epsilon: float
    # Fixed in scVI mode (SCVI_MODE_FIXED_SETTINGS): scVI mode requires their defaults
    decoder_dropout_rate: float = 0.0
    count_thinning: tuple[float, float] | None = None
    input_dropout_rate: float = 0.0
    panel_dropout_rate: float = 0.0
    layer_norm: bool = False
    gene_availability: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, 'mode', canonical_mode(self.mode))
        _validate_values(self, MODEL_VALUE_RULES)
        _store_canonical_group_values(self, MODEL_CANONICAL_RULES)
        check_exact_needs_scvi_mode(self.mode, self.exact)
        # The mode's rules first, as they name the mode: a value another mode takes gets the mode's message
        if self.mode == 'piano':
            self._check_piano_settings()
        else:
            self._check_scvi_settings()
        object.__setattr__(self, 'parameterization', canonical_parameterization(self.parameterization))
        object.__setattr__(self, 'dispersion', canonical_dispersion(self.dispersion))
        _store_builtins(self)

    def _check_piano_settings(self):
        """Validate the hidden width and require the default dispersion in PIANO mode."""
        validate_layer_norm_width(self.n_hidden, self.layer_norm)
        if self.panel_dropout_rate and self.gene_availability is None:
            raise ValueError(f"panel_dropout_rate={self.panel_dropout_rate} requires gene_availability. "
                             "Specify panels or set panel_dropout_rate=0.")
        if self.gene_availability is not None:
            if str(self.parameterization).lower() != 'mu-theta' or self.distribution != 'nb':
                raise ValueError("gene_availability requires parameterization='mu-theta' and distribution='nb'")
        # Compared as text in any case, so scVI mode's other dispersions get this error too, not scVI mode's
        if str(self.dispersion).lower() != 'gene-batch':
            raise ValueError(
                "dispersion is for mode='scvi'; PIANO's model has its own inverse dispersion: leave dispersion at its "
                "default ('gene-batch') or set mode='scvi'"
            )

    def _check_scvi_settings(self):
        """Raise for the network settings that have no meaning in scVI's model."""
        if self.adversarial:
            raise ValueError("scVI mode has no adversarial training: leave adversarial as None or set it to False")
        if str(self.parameterization).lower() != 'ksi-psi':
            raise ValueError(
                "parameterization chooses PIANO's NB parameterization; scVI mode uses scVI's: leave parameterization at its default"
            )
        _check_scvi_fixed_settings(self)


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    """How the training data are read: the counts, the covariates, the memory mode and the sampling of minibatches."""
    layer: str | None
    copy_adata: bool
    # scVI mode's batch column; the categorical covariates as given, without it (see Config.categorical_covariate_keys)
    batch_key: str | None
    categorical_covariate_keys: tuple
    continuous_covariate_keys: tuple
    # Pairs (category column, value column)
    sparse_continuous_covariate_keys: tuple
    memory_mode: str
    # A number of DataLoader workers, or 'auto'
    num_workers: int | str
    stratify_column: str | None
    samples_per_class: int | None
    shuffle: bool
    drop_last: bool

    def __post_init__(self):
        object.__setattr__(self, 'memory_mode', canonical_memory_mode(self.memory_mode))
        _validate_values(self, DATA_VALUE_RULES)
        # The covariate keys as tuples (None, no covariates, as an empty one) before anything reads them
        _store_canonical_group_values(self, DATA_CANONICAL_RULES)
        _check_layer_name(self.layer)
        check_layer_fits_memory_mode(self.layer, self.memory_mode)
        _check_num_workers(self.num_workers, self.memory_mode)
        _store_builtins(self)


@dataclass(frozen=True, kw_only=True)
class TrainingConfig:
    """How the network is trained: epochs, minibatches, optimizer, schedules, early stopping, precision and seeding."""
    max_epochs: int
    batch_size: int
    # scVI's training fraction, or None; checked by Config, which knows the mode
    train_size: float | None
    lr: float
    weight_decay: float
    min_kld_weight: float
    max_kld_weight: float
    n_annealing_epochs: int
    # None in scVI mode, which has no adversary; checked by Config, which knows the mode
    n_adv_annealing_epochs: int | None
    early_stopping: bool
    patience: int
    min_delta: float
    compile_model: bool
    matmul_precision: str
    deterministic: bool
    random_seed: int | None
    # Fixed in scVI mode (SCVI_MODE_FIXED_SETTINGS): scVI mode requires their defaults
    min_adv_weight: float = MIN_ADV_WEIGHT
    max_adv_weight: float = MAX_ADV_WEIGHT
    # The model classes' early stopping monitor (their public name), which in PIANO mode also picks the best epoch. The
    # model classes check it and translate it into the Trainer's early_stopping_metric
    early_stopping_monitor: str | None = None

    def __post_init__(self):
        _validate_values(self, TRAINING_VALUE_RULES)
        # None means not requested, the same as False, and is stored as False
        if self.deterministic is None:
            object.__setattr__(self, 'deterministic', False)
        object.__setattr__(self, 'matmul_precision', canonical_matmul_precision(self.matmul_precision))
        _store_builtins(self)


@dataclass(frozen=True, kw_only=True)
class OutputConfig:
    """
    Hold what training writes and how a training call shows its progress.

    outdir is the folder of the training files; None writes no files.
    """
    outdir: str | None
    # Numbers of trained epochs, as a tuple of ints; checked by Config against max_epochs
    checkpoint_epochs: tuple | None
    # Each epoch's line on the call's stream, "Epoch n/N: <losses>, Time: <seconds> s" with n counted from 1
    print_epoch_lines: bool = True
    # A progress bar over each epoch's minibatches, on stderr
    show_minibatch_progress: bool = True
    # Notes are informational messages piano prints on stdout, such as the settings a training call uses, duplicate
    # count entries being summed or counts being stored as float32. They are not warnings, which are always shown. This
    # setting prints piano's notes while training (settings, compilation, files saved, early stopping) and the
    # datasets' notes on the stored counts
    print_notes: bool = True

    def __post_init__(self):
        _validate_values(self, OUTPUT_VALUE_RULES)
        _store_canonical_group_values(self, OUTPUT_CANONICAL_RULES)
        _store_builtins(self)


# Each setting belongs to exactly one group of Config.
GROUPS = {'model': ModelConfig, 'data': DataConfig, 'training': TrainingConfig, 'output': OutputConfig}
_GROUP_BY_SETTING = {field.name: group for group, cls in GROUPS.items() for field in dataclasses.fields(cls)}


@dataclass(frozen=True)
class Config:
    """
    Hold every setting of a model, in four groups.

    replace() changes settings and returns a new, checked Config. as_dict() and from_dict() give and take plain values,
    e.g. for a JSON file.
    """
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    output: OutputConfig

    def __post_init__(self):
        # The mode's rules first, as they name the mode, then exact scVI mode's, then those that hold in every mode
        if self.model.mode == 'scvi':
            self._check_scvi_settings()
        else:
            _check_piano_train_size(self.training.train_size)
        if self.model.exact:
            self._check_exact_settings()
        self._check_stratified_sampling()
        self._check_covariate_kinds()
        check_sparse_covariates_fit_memory_mode(self.data.sparse_continuous_covariate_keys, self.data.memory_mode)
        _check_checkpoint_epochs(self.output.checkpoint_epochs, self.training.max_epochs)
        _check_checkpoint_epochs_have_outdir(self.output.outdir, self.output.checkpoint_epochs)
        self._store_canonical_values()

    def _check_covariate_kinds(self):
        """Raise for a column given both as a categorical and as a continuous covariate (check_covariate_kinds)."""
        data = self.data
        # batch_key is the batch, a categorical covariate, only in scVI mode; in PIANO mode it has no effect (noted at
        # creation), as PIANO's own batch is among the categorical covariates
        batch_key = data.batch_key if self.model.mode == 'scvi' else None
        check_covariate_kinds(batch_key, data.categorical_covariate_keys, data.continuous_covariate_keys,
                              data.sparse_continuous_covariate_keys)

    def _check_scvi_settings(self):
        """
        Raise for settings that cannot apply in scVI mode: ValueError for those without a meaning in scVI's model or
        training, NotImplementedError for those scVI mode could support later. The network's own are ModelConfig's.
        """
        data = self.data
        # batch_key=None (one batch for all cells) is never a column name, so it is never listed twice
        if data.batch_key is not None and data.batch_key in data.categorical_covariate_keys:
            raise ValueError(
                f"batch_key '{data.batch_key}' is also in categorical_covariate_keys: in scVI mode it is the batch, so "
                "list only the other categorical covariates there"
            )
        if self.training.n_adv_annealing_epochs is not None:
            raise ValueError(
                "scVI mode has no adversary, so no adversary warm-up: leave n_adv_annealing_epochs as None"
            )
        _check_scvi_train_size(self.training.train_size)
        if data.sparse_continuous_covariate_keys:
            raise NotImplementedError("scVI mode does not support sparse_continuous_covariate_keys yet: leave it as None")
        if data.stratify_column is not None or data.samples_per_class is not None:
            raise NotImplementedError("scVI mode does not support stratified sampling yet: leave stratify_column and samples_per_class as None")
        _check_scvi_fixed_settings(self.training)

    def _check_exact_settings(self):
        """Raise for settings that exact scVI mode cannot honor (it reproduces a seeded, uncompiled scvi-tools run)."""
        training = self.training
        if training.compile_model:
            raise ValueError("exact=True trains uncompiled, as compiled training is not bit-identical to scvi-tools': "
                             "pass compile_model=False or leave it as None")
        if training.matmul_precision == 'high':
            raise ValueError("exact=True trains with FP32 matmuls, as scvi-tools does (TF32 changes the results): pass "
                             "matmul_precision='highest' or leave it as None")
        _check_exact_random_seed(training.random_seed)
        if not self.data.shuffle:
            raise ValueError("exact=True shuffles the training cells as scvi-tools does: leave shuffle=True")

    def _check_stratified_sampling(self):
        """Raise for samples_per_class without stratify_column: stratified sampling needs class labels."""
        if self.data.samples_per_class is not None and self.data.stratify_column is None:
            raise ValueError("samples_per_class requires stratify_column; set stratify_column or leave samples_per_class as None")

    def _store_canonical_values(self):
        """
        Store the checked train_size as a float and checkpoint_epochs as a tuple of ints, in new groups (their
        checks need the mode and max_epochs, which their own groups do not hold, so they are converted here).
        """
        train_size = self.training.train_size
        if train_size is not None and type(train_size) is not float:
            # The float keeps the split's arithmetic that of scvi-tools (np.float32(0.8) trains on 161 of 200 cells)
            object.__setattr__(self, 'training', dataclasses.replace(self.training, train_size=float(train_size)))
        checkpoint_epochs = self.output.checkpoint_epochs
        if checkpoint_epochs is not None:
            as_ints = tuple(int(epoch) for epoch in checkpoint_epochs)
            if checkpoint_epochs != as_ints or type(checkpoint_epochs) is not tuple:
                object.__setattr__(self, 'output', dataclasses.replace(self.output, checkpoint_epochs=as_ints))

    @property
    def categorical_covariate_keys(self):
        """The categorical covariates the network sees, in order: in scVI mode the batch first (if any)."""
        keys = self.data.categorical_covariate_keys
        return (self.data.batch_key, *keys) if self.has_batch_column else keys

    @property
    def has_batch_column(self):
        """Whether the first categorical covariate is scVI mode's batch (PIANO mode has no batch block)."""
        return self.model.mode == 'scvi' and self.data.batch_key is not None

    @property
    def model_kwargs(self):
        """The network's constructor settings (MODEL_KWARGS_SETTINGS), read-only."""
        return MappingProxyType({name: getattr(self.model, name) for name in MODEL_KWARGS_SETTINGS})

    def replace(self, **changes):
        """
        A new Config with the settings named by changes (any field of any group) changed, checked as at creation.
        Raises TypeError for an unknown name; a check that raises leaves this Config as it was (it is frozen).

        Once every check has passed, it warns for a weight that changes sets to fall over its warm-up (a minimum above
        its maximum; falling_weight_texts), marking the one it leaves unchanged.
        """
        config = self.replace_quietly(**changes)
        unchanged = {setting for pair in WARMED_UP_WEIGHTS for setting in pair if setting not in changes}
        for text in falling_weight_texts(config.training, changes,
                                         functools.partial(shown_weight, marked=unchanged, mark='unchanged')):
            warn(text)
        return config

    def replace_quietly(self, **changes):
        """
        A new Config as replace() gives, without its warning about falling weights.

        For a caller that warns once its own later checks have passed, such as train(), so that it warns once.
        """
        changes_by_group = _group_settings(changes, 'Config.replace')
        # Groups without changes are shared: they are frozen and already checked
        return Config(**{
            group: dataclasses.replace(getattr(self, group), **group_changes) if group_changes else getattr(self, group)
            for group, group_changes in changes_by_group.items()
        })

    def as_dict(self):
        """The settings as plain values, {group: {name: value}} (tuples stay tuples; JSON writes them as lists)."""
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(values):
        """The Config of as_dict()'s values (lists, e.g. read from JSON, are stored as tuples again)."""
        return Config(**{group: cls(**values[group]) for group, cls in GROUPS.items()})


def _group_settings(arguments, caller):
    """Group flat settings by their owner, reporting the first unknown name at the calling interface."""
    grouped = {group: {} for group in GROUPS}
    for name, value in arguments.items():
        if name not in _GROUP_BY_SETTING:
            raise TypeError(f"{caller}() got an unexpected setting {name!r}")
        grouped[_GROUP_BY_SETTING[name]][name] = value
    return grouped


# ---------------------------------------------------------------------------
# Creation: the mode's defaults and the creation notes
# ---------------------------------------------------------------------------
def implementation_name(model_config):
    """'piano-<parameterization>' in PIANO mode; 'scvi' or 'scvi-exact' in scVI mode."""
    if model_config.mode == 'piano':
        return f'piano-{model_config.parameterization}'
    return 'scvi-exact' if model_config.exact else 'scvi'


def _scvi_default_max_epochs(n_cells):
    """scVI's default number of epochs for n_cells cells (scvi_max_epochs), and its warning (for 1 epoch) as notes."""
    with warnings.catch_warnings(record=True) as record:
        # Recorded whatever the caller's filters, so that it is returned as a note rather than raised or dropped
        warnings.simplefilter('always')
        max_epochs = scvi_max_epochs(n_cells)
    return max_epochs, tuple(str(warning.message) for warning in record)


def _with_defaults(settings, defaults):
    """Fill explicit None values, leaving missing arguments for the group's constructor to report."""
    return {name: defaults.get(name) if value is None else value for name, value in settings.items()}


def build_config(n_cells, **arguments):
    """
    Return the Config of a new model and its creation notes, as (Config, tuple of warning texts).

    arguments are every setting by its field name, and n_cells is the number of training cells.

    Settings left as None take the implementation's defaults (DEFAULTS_BY_IMPLEMENTATION); in scVI mode max_epochs comes
    from n_cells (scvi_max_epochs). adversarial is turned off without categorical covariates, where it has no effect.
    The notes are the warnings that must be given once, at creation (the caller warns them after its AnnData checks):
    batch_key unused in PIANO mode, scVI's 1-epoch default, adversarial turned off, stratify_column without
    samples_per_class, and a weight that falls over its warm-up (falling_weight_texts). A name that no settings group
    holds raises a TypeError, as in Config.replace.
    """
    groups = _group_settings(arguments, 'build_config')
    # Network defaults depend only on the mode. ModelConfig validates the mode and implementation.
    mode = groups['model'].get('mode')
    network_defaults = SCVI_DEFAULTS if isinstance(mode, str) and mode.lower() == 'scvi' else PIANO_DEFAULTS
    model = ModelConfig(**_with_defaults(groups['model'], network_defaults))
    defaults = DEFAULTS_BY_IMPLEMENTATION[implementation_name(model)]
    data = _with_defaults(groups['data'], defaults)
    training = _with_defaults(groups['training'], defaults)
    output = groups['output']

    notes = []
    if model.mode == 'piano' and data['batch_key'] is not None:
        notes.append("batch_key has no effect in mode='piano', which treats every categorical covariate alike: list the "
                     "batch in categorical_covariate_keys (batch_key is for mode='scvi')")
    if model.mode == 'scvi' and training['max_epochs'] is None:
        training['max_epochs'], epoch_notes = _scvi_default_max_epochs(n_cells)
        notes.extend(epoch_notes)
    # The keys as their tuple, as DataConfig holds them: a pandas Index or numpy array has no truth value
    categorical_keys = canonical_covariate_keys('categorical_covariate_keys', data['categorical_covariate_keys'])
    has_categorical_covariates = len(categorical_keys) > 0 or (model.mode == 'scvi' and data['batch_key'] is not None)
    if model.adversarial and not has_categorical_covariates:
        notes.append("adversarial=True has no effect without categorical_covariate_keys, so adversarial training is "
                     "turned off")
        model = dataclasses.replace(model, adversarial=False)

    config = Config(model=model, data=DataConfig(**data), training=TrainingConfig(**training),
                    output=OutputConfig(**output))
    if config.data.stratify_column is not None and config.data.samples_per_class is None:
        notes.append(f"stratify_column '{config.data.stratify_column}' is set but samples_per_class is None, so training "
                     "uses all cells without stratification")
    # The weights not given, or given as None, took the mode's defaults or their fields' defaults
    defaulted = {name for pair in WARMED_UP_WEIGHTS for name in pair if arguments.get(name) is None}
    notes.extend(falling_weight_texts(config.training, arguments,
                                      functools.partial(shown_weight, marked=defaulted, mark='the default')))
    return config, tuple(notes)


def warn_creation_notes(notes):
    """Warn each creation note of build_config (warn points it at the user's line that led to the creation)."""
    for note in notes:
        warn(note)
