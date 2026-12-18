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

The plumbing shared by the model classes of piano.model.

_VAEModel holds a model's state (its settings, encodings, network and training results) and its training data. It maps
scvi-tools' train(), get_latent_representation(), save() and load() onto the units of piano.core.
"""

import dataclasses
import functools
import numbers
import os
import sys
import types

import anndata as ad
import numpy as np
import pandas as pd
import torch

from piano import __version__
from piano._settings import _prints_notes, settings
from piano._warnings import warn
from piano.model import _files
from piano.core.adata_checks import (
    checked_adata_list, check_adatas_for_trained_model, check_same_genes_as_model, check_settings_fit_cells,
    check_training_adatas, check_training_labels,
)
from piano.core.config import (
    DATA_CANONICAL_RULES, DEFAULTS_BY_IMPLEMENTATION, GROUPS, WARMED_UP_WEIGHTS, Config, build_config,
    canonical_memory_mode, falling_weight_texts, implementation_name, shown_weight, validate_bool, validate_integer,
    validate_setting, warn_creation_notes,
)
from piano.core.devices import (
    MEMORY_MODE_FALLBACK_WARNING, available_memory_mode, canonical_accelerator, check_cpp_compiler,
    check_cuda_device_exists, cpu_fallback, default_device, has_cpu_fallback, is_auto, load_device,
    memory_mode_for_device, train_device, warn_cpu_without_gpu,
)
from piano.core.inference import (
    check_mc_samples, inference_batch_size, inference_loader, inference_memory_mode, latent_representation,
    query_dataset, validate_latent_query,
)
from piano.core.model_factory import build_network, model_implementation
from piano.core.model_state import ModelState, read_weights_only, validate_saved_state, write_state_file
from piano.core.random_state import cuda_devices_to_restore, keep_global_random_state
from piano.core.trainer import Trainer, TrainingRun, loader_seeding, reseed_for_training, set_determinism_flags
from piano.core.training_data import TrainingData, encode_covariates

# The model classes take each setting by its field name; scvi-tools' names stay accepted as aliases, {alias: field
# name}, in the constructors, in train()'s plan_kwargs and as train()'s trainer keywords
CONSTRUCTOR_ALIASES = {'n_latent': 'latent_size', 'gene_likelihood': 'distribution'}
PLAN_KWARGS_ALIASES = {
    'max_kl_weight': 'max_kld_weight', 'min_kl_weight': 'min_kld_weight', 'n_epochs_kl_warmup': 'n_annealing_epochs',
}
TRAINER_KWARGS_ALIASES = {'early_stopping_patience': 'patience', 'early_stopping_min_delta': 'min_delta'}
# The keywords train() takes outside its signature, which it gathers in **trainer_kwargs as scvi-tools does for its
# trainer: the output switch, the early stopping monitor and the aliases of patience and min_delta
TRAINER_KEYWORDS = ('enable_progress_bar', 'early_stopping_monitor', *TRAINER_KWARGS_ALIASES)
# The settings train()'s plan_kwargs take, by field name (PIANO adds its adversary's)
PLAN_KWARGS_SETTINGS = ('lr', 'weight_decay', 'max_kld_weight', 'min_kld_weight', 'n_annealing_epochs')
# The settings with a value (not None) that a model class's constructor does not take, at their defaults:
# the model classes build with these unless a subclass gives its own (e.g. PIANO's parameterization). Settings left
# out are None (the mode's default, or none) or keep their field's default (e.g. decoder_dropout_rate)
UNEXPOSED_SETTING_DEFAULTS = {
    'exact': False, 'parameterization': 'ksi-psi', 'dispersion': 'gene-batch', 'shuffle': True, 'min_kld_weight': 0.0,
}
# The setting that no model class takes an argument for, which the settings views leave out: the mode is the class
SETTINGS_NO_CLASS_TAKES = ('mode',)
# train()'s own arguments that set an output setting, by the setting each sets
TRAIN_ARGUMENT_SETTINGS = {'checkpoint_dir': 'outdir'}
# Warning of load() on the CPU for a model built with a GPU memory mode, filled in with that memory mode and its CPU
# fallback
LOAD_ON_CPU_MEMORY_MODE_WARNING = (
    "This model was built with memory_mode='{memory_mode}', which holds the data on a GPU, but it is loaded on the "
    "CPU: it now uses memory_mode='{fallback_memory_mode}'. To keep memory_mode='{memory_mode}', load it on a machine "
    "with a CUDA GPU, without accelerator='cpu'. A save of this model keeps memory_mode='{fallback_memory_mode}'."
)
# The same switch when load_weights(accelerator='cpu') moves a model to the CPU, filled in as the one above
LOAD_WEIGHTS_ON_CPU_MEMORY_MODE_WARNING = (
    "This model was built with memory_mode='{memory_mode}', which holds the data on a GPU, but load_weights() moved "
    "it to the CPU: it now uses memory_mode='{fallback_memory_mode}'. To keep memory_mode='{memory_mode}', call "
    "load_weights() without accelerator='cpu'. A save of this model keeps memory_mode='{fallback_memory_mode}'."
)
# The fix that the errors for a save in an earlier format or with other settings give, since no other piano version
# loads these saves
RETRAIN_FIX = "Train the model again with this version and save it"
# What rebuilding a model from a state file's saved state may raise when the state does not fit this version (e.g.
# AttributeError for a list where a tensor belongs); load() turns each into one ValueError
SAVED_STATE_ERRORS = (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError)


def _check_one_name_per_setting(given, aliases):
    """
    Raise a TypeError for a setting of given ({name: value}) given by both its field name and its alias in aliases
    ({alias: field name}), naming the fix.
    """
    for alias, name in aliases.items():
        if alias in given and name in given:
            raise TypeError(f"pass {name} or its alias {alias}, not both")


def _by_field_name(given, aliases):
    """
    Return the given settings {name: value} by field name, each alias in aliases ({alias: field name}) renamed.

    :raises TypeError: for a setting given by both its field name and its alias, naming the fix.
    """
    _check_one_name_per_setting(given, aliases)
    return {aliases.get(name, name): value for name, value in given.items()}


def _given_constructor_arguments(arguments):
    """
    Return the constructor arguments {name: value} that were given.

    latent_size, distribution and their aliases n_latent and gene_likelihood are None when not given, so None is not a
    name given; every other argument counts as given.
    """
    # Only the network settings with an alias default to None, the mark of an argument not given
    names_with_aliases = (*CONSTRUCTOR_ALIASES, *CONSTRUCTOR_ALIASES.values())
    return {name: value for name, value in arguments.items() if not (name in names_with_aliases and value is None)}


def _settings_from_constructor_arguments(arguments, defaults):
    """
    Return the constructor arguments {name: value} as settings, by field name.

    A setting given by neither name (_given_constructor_arguments) takes its default from defaults.

    :raises TypeError: for a setting given by both names.
    """
    return {**defaults, **_by_field_name(_given_constructor_arguments(arguments), CONSTRUCTOR_ALIASES)}


def _validate_constructor_arguments(arguments):
    """
    Raise for the first constructor argument whose value its setting cannot take.

    arguments are the constructor's arguments by name. A setting given by both its field name and its alias raises the
    TypeError of _check_one_name_per_setting first, whatever its values, so both names of a setting are treated alike.
    Other errors name the argument as the user typed it (latent_size or n_latent). Arguments without a setting, or
    whose setting has no value rule, pass.
    """
    given = _given_constructor_arguments(arguments)
    _check_one_name_per_setting(given, CONSTRUCTOR_ALIASES)
    for name, value in given.items():
        validate_setting(CONSTRUCTOR_ALIASES.get(name, name), value, name)


def _with_canonical_covariate_keys(arguments):
    """
    Return the constructor arguments with each covariate key argument as the tuple of its keys.

    The arguments have been validated. A pandas Index or numpy array of keys thus becomes a tuple before anything reads
    its truth value, and None an empty tuple. Other arguments are kept.
    """
    return {name: DATA_CANONICAL_RULES[name](name, value) if name in DATA_CANONICAL_RULES else value
            for name, value in arguments.items()}


def _warn_minimum_weights_above_maximum(training, plan_kwargs, aliases):
    """
    Warn for each warmed-up weight that a train() call's plan_kwargs set to fall over its warm-up
    (falling_weight_texts).

    training holds the call's settings, and aliases are plan_kwargs' aliases, {alias: field name}. The warning names a
    weight plan_kwargs gives by the key typed (its field name or its alias), and one left at its default by its field
    name, marked as the default.
    """
    # {setting: the key typed}; plan_kwargs is None or a dict (train() has checked it)
    typed = {aliases.get(key, key): key for key in ({} if plan_kwargs is None else plan_kwargs)}
    defaulted = {setting for pair in WARMED_UP_WEIGHTS for setting in pair if setting not in typed}
    shown = functools.partial(shown_weight, marked=defaulted, mark='the default', shown_names=typed)
    for text in falling_weight_texts(training, typed, shown):
        warn(text)


def _settings_for_build_config(model_settings):
    """
    Return a value for every setting build_config needs, for a model built with model_settings.

    A setting takes its value from model_settings first, then from UNEXPOSED_SETTING_DEFAULTS. A setting found in
    neither is None. Settings whose field has a default keep that default.
    """
    # build_config reads some settings by name, and every field without a default needs a value
    names = [field.name for group in GROUPS.values() for field in dataclasses.fields(group)
             if field.default is dataclasses.MISSING]
    return {**dict.fromkeys(names), **UNEXPOSED_SETTING_DEFAULTS, **model_settings}


def _optional_training_defaults(model_config, max_epochs, plan_kwargs_settings):
    """
    Return train()'s defaults for the settings it takes only optionally.

    These are max_epochs, the settings of plan_kwargs and those of the trainer keywords, and the loader's shuffle and
    drop_last. Each call starts from these defaults, so settings given to one call never carry into the next.
    max_epochs is the value given, the class's default for the training cells. The other settings take the defaults of
    the model's mode, as a model built with model_config gets them. A setting without a mode default takes the default
    of its field.

    :param plan_kwargs_settings: The settings the class's plan_kwargs take, by field name.
    """
    # Merged by name over the groups; no two groups share a field name, so no group's default overrides another's
    field_defaults = {field.name: field.default for group in GROUPS.values() for field in dataclasses.fields(group)
                      if field.default is not dataclasses.MISSING}
    mode_defaults = {**field_defaults, **UNEXPOSED_SETTING_DEFAULTS,
                     **DEFAULTS_BY_IMPLEMENTATION[implementation_name(model_config)]}
    names = (*plan_kwargs_settings, *TRAINER_KWARGS_ALIASES.values(), 'shuffle', 'drop_last')
    return {'max_epochs': max_epochs, **{name: mode_defaults[name] for name in names}}


def _is_default(value, default):
    """
    Return True if value is the default value of an argument.

    Defaults are None, a bool or a number. A value matches if it is the same object, or if both are numbers and equal
    (so 1 matches True). Other types, such as arrays, are never compared with ==.
    """
    return value is default or (isinstance(value, numbers.Number) and isinstance(default, numbers.Number)
                                and value == default)


def _check_known_keys(dict_name, given, keys_taken):
    """
    Raise NotImplementedError for the first key of given, the keys of a dict train() takes, that is not in keys_taken.

    dict_name names the dict in the message, which also lists keys_taken, so the reader sees at once what to pass
    instead. The wording is neutral on purpose: an unknown key may be an scvi-tools option piano does not take yet, a
    typo, or a key of another tool, and piano keeps no list of scvi-tools' keys that would tell these apart.
    """
    for key in given:
        if key not in keys_taken:
            taken = f"the keys it takes are {', '.join(keys_taken)}" if keys_taken else "it takes no keys"
            raise NotImplementedError(f"{dict_name} {key!r} is not a key piano's model classes take: {taken}")


def _check_known_trainer_keywords(trainer_kwargs):
    """
    Raise NotImplementedError for the first keyword of trainer_kwargs that is not in TRAINER_KEYWORDS.

    trainer_kwargs holds train()'s keywords outside its signature. The message lists TRAINER_KEYWORDS and also names
    patience and min_delta: these are arguments in the signature, so they are never in trainer_kwargs, but a reader who
    misspells one should find it in the message. The wording is neutral, as in _check_known_keys.
    """
    for key in trainer_kwargs:
        if key not in TRAINER_KEYWORDS:
            raise NotImplementedError(
                f"train() keyword {key!r} is not one piano's model classes take: besides the arguments in its "
                f"signature, such as {' and '.join(TRAINER_KWARGS_ALIASES.values())}, train() takes "
                f"{', '.join(TRAINER_KEYWORDS)}"
            )


def _check_dict_or_none(name, value, fix):
    """
    Raise a ValueError naming name and fix unless value is None or a dict.

    Only None means not given: another value that is no dict (False, 0, '', a string of keys) raises rather than passing
    as no keys or being read one character per key.
    """
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"{name} must be None or a dict, not {value!r}: {fix}")


def _check_datasplitter_kwargs(datasplitter_kwargs):
    """
    Raise unless datasplitter_kwargs is None or a dict without keys, since piano's own data splitter takes none.

    A value that is no dict raises a ValueError, and a dict with a key raises NotImplementedError, as unknown
    plan_kwargs keys do.
    """
    _check_dict_or_none('datasplitter_kwargs', datasplitter_kwargs, "leave it out")
    if datasplitter_kwargs is not None:
        _check_known_keys('datasplitter_kwargs', datasplitter_kwargs, ())


def _check_plan_kwargs_is_dict(plan_kwargs):
    """Raise a ValueError unless plan_kwargs is None or a dict."""
    _check_dict_or_none('plan_kwargs', plan_kwargs, "give a dict such as {'lr': 1e-3}")


def _check_unsupported_arguments_at_default(arguments):
    """
    Raise NotImplementedError if a scvi-tools argument that piano does not support yet differs from its default.

    arguments maps each argument's name to its (value, default). The error names the first one that differs.
    """
    for name, (value, default) in arguments.items():
        if not _is_default(value, default):
            raise NotImplementedError(f"{name} is not supported by piano's model classes yet: leave it at {default!r}")


def _check_arguments_not_none(arguments):
    """
    Raise a ValueError naming the first of train()'s arguments that is None.

    These arguments take no None: leaving one out gives its default.
    """
    for name, value in arguments.items():
        if value is None:
            raise ValueError(f"{name}=None is not a value: give a value, or leave {name} out for its default")


def _model_class_output():
    """
    Return the output settings of a model-class call: print_notes, read from the notes switch.

    The switch is private and off by default, so the model classes stay quiet; the command line (python -m piano) turns
    it on to print piano's notes. It is read at each call, so a call follows the switch as it is then. train() also
    gives print_epoch_lines and show_minibatch_progress, from its arguments.
    """
    return {'print_notes': _prints_notes()}


def _chooses_device(accelerator, devices):
    """
    Return True if an accelerator and a devices argument choose a device, as do load()'s accelerator and device.

    Both left at 'auto' choose none.
    """
    return not (is_auto(accelerator) and is_auto(devices))


def _devices_for_load_device(device):
    """
    Return the devices argument of train() that means what load()'s device argument means.

    load() takes 'auto' or a GPU index such as 0 or '0', and train() 'auto' or a list of one such as [0], kept here as
    a tuple. 'auto' comes back as 'auto'.
    """
    return device if is_auto(device) else (int(device),)


def _check_mean_without_draws(give_mean, mc_samples):
    """Raise a ValueError if give_mean=True, the posterior mean, comes with mc_samples > 0, an average of draws."""
    if give_mean and mc_samples > 0:
        raise ValueError(f"give_mean=True asks for each cell's posterior mean, but mc_samples={mc_samples} asks for "
                         "the average of draws: pass give_mean=False with mc_samples, or leave mc_samples=0")


def _number_of_draws(give_mean, mc_samples):
    """
    Return the number of posterior draws a latent representation averages: 0 for the posterior mean.

    mc_samples above 0 is that number. Else give_mean=True gives the mean and give_mean=False one draw.
    """
    if mc_samples > 0:
        return mc_samples
    return 0 if give_mean else 1


def _reseed_run(training):
    """
    Reseed the global random generators for a training run and return the loaders' seeding.

    train() has already set torch's determinism flags.

    :returns: The loaders' (worker_init_fn, generator).
    """
    reseed_for_training(training)
    return loader_seeding(training)


def _check_holds_state_file(path, saved_version):
    """
    Raise a ValueError if the state file path is missing, as in a folder of an earlier save format.

    The message names the version that saved the folder, saved_version.
    """
    # Named by the current save format only, so the message changes only when the format does
    if not os.path.isfile(path):
        folder, name = os.path.split(path)
        raise ValueError(f"{folder} holds no {name}: it was saved by piano {saved_version}, in a save format that this "
                         f"version ({__version__}) cannot load. {RETRAIN_FIX}")


def _model_state_from_saved_state(values):
    """
    Return the ModelState of the saved state read from a state file, its network on the CPU.

    The settings are read by their field names and checked again, as at creation.

    :raises ValueError, TypeError, KeyError, AttributeError, IndexError or RuntimeError: for values that do not fit
        this version.
    """
    if not isinstance(values, dict):
        raise TypeError(f"the file holds a {type(values).__name__}, not a save's values")
    return ModelState.from_saved_state(Config.from_dict(values['config']), values)


def _check_weights_fit_network(weights, network, path):
    """
    Raise a ValueError unless weights, read from the file path, hold a tensor for each of network's tensors, of the same
    shape, and no others.

    torch's load_state_dict copies the tensors that fit before it raises, so this check runs first and a refused file
    changes no weight.
    """
    fix = "build the model with the settings and genes of the run that wrote the weights, then load them"
    if not isinstance(weights, dict) or not all(isinstance(value, torch.Tensor) for value in weights.values()):
        raise ValueError(f"{path} holds a {type(weights).__name__} that is not a network's weights (tensors by name): "
                         "give a weights file that training or torch.save(model.module.state_dict(), path) wrote")
    expected = network.state_dict()
    missing, extra = sorted(set(expected) - set(weights)), sorted(set(weights) - set(expected))
    if missing or extra:
        raise ValueError(f"{path} does not hold this model's weights (missing: {missing[:5]}, not in this model: "
                         f"{extra[:5]}): {fix}")
    for name, tensor in expected.items():
        if weights[name].shape != tensor.shape:
            raise ValueError(f"{path} does not fit this model: its {name} has shape {tuple(weights[name].shape)}, this "
                             f"model's {tuple(tensor.shape)}: {fix}")


class _VAEModel:
    """
    Provide the scvi-tools-style API that piano.model's SCVI and PIANO share.

    The model is built at construction around a variational autoencoder of the subclass's mode (_mode). It holds its
    state in a ModelState and its training data in a TrainingData. Subclasses give the constructor's settings. The
    shared settings (memory_mode, random_seed) and the mapping of train()'s arguments are here.
    """
    # The mode of the subclass
    _mode = None
    # train()'s default batch size, also the batch size an untrained model's settings hold
    _DEFAULT_BATCH_SIZE = 128
    # The subclass's default early_stopping_monitor, which each train() call starts from (scvi-tools' name of its
    # metric where it has one)
    _early_stopping_monitor = None
    # Whether the mode splits the cells into training and validation cells, so that train() takes a train_size other
    # than None (checked with the settings)
    _has_validation_split = False
    # The settings train()'s plan_kwargs takes, by field name, and their aliases, {alias: field name}
    _plan_kwargs_settings = PLAN_KWARGS_SETTINGS
    _plan_kwargs_aliases = PLAN_KWARGS_ALIASES
    # The settings the class takes no argument for, by field name, which its settings view leaves out. A setting that
    # becomes an argument must leave this list (and SETTINGS_NO_CLASS_TAKES)
    _settings_not_taken = ()
    # The model class's own attributes that save() keeps in the state file, by their key there; subclasses add theirs
    _saved_attributes = {'history': '_history', 'requested_memory_mode': '_requested_memory_mode'}

    def __init__(self, adata, init_args, model_settings):
        """
        Build the model on adata, with its genes, covariates and initial weights.

        The weights are drawn from the setting random_seed, or from piano.settings.seed if it is None. The constructor
        writes nothing into adata and no files, and copies no data to a GPU. The model stays on the CPU until train() or
        load_weights() moves it. Python's, numpy's and torch's CPU random generators, and the CUDA ones once CUDA is in
        use, are left as they were. So are torch's determinism flags, which train() sets.

        :param init_args: The subclass's constructor arguments, which save() records.
        :param model_settings: The settings these arguments give, under the settings' names, memory_mode and random_seed
            included.
        """
        adatas = checked_adata_list(adata)
        self._adata = adata
        self._init_args = init_args
        # Each epoch's metrics over all train() calls, {name: [value per epoch]}; None before training
        self._history = None
        # The (accelerator, devices) the user last chose, in load(), load_weights(), or a train() call that succeeded,
        # under train()'s argument names; None if never chosen
        self._chosen_accelerator_devices = None
        # The requested memory mode (piano.core.devices): None asks for the device's default; train() turns it into the
        # device memory mode (memory_mode_for_device)
        requested_memory_mode = model_settings['memory_mode']
        self._requested_memory_mode = (None if requested_memory_mode is None
                                       else canonical_memory_mode(requested_memory_mode))
        config, notes = self._creation_config(adatas, model_settings)

        # The checks of creation, in order: compiling on the CPU needs a C++ compiler (without a GPU
        # training runs on the CPU), then the AnnDatas; the notes are warned once the AnnDatas passed
        if config.training.compile_model and default_device() == 'cpu':
            check_cpp_compiler()
        row = model_implementation(config.model)
        check_training_adatas(adatas, config, row.adata_checks)
        warn_creation_notes(notes)
        self._warn_copy_adata_without_effect(config)

        # The AnnDatas training reads, then the covariate encodings of their categories, numbered as the implementation
        # numbers them (exact scVI mode: as scvi-tools does, in pandas' category order)
        self._training_data = self._build_training_data(adatas, config)
        encodings = encode_covariates(self._training_data.adatas, config, row.encode_categorical)
        # Built on the CPU from a fork of torch's CPU generator seeded with the random seed; the caller's generators
        # are restored also for a seed of None, which draws from the caller's generator
        with keep_global_random_state(cuda_devices_to_restore(uses_cuda=False)):
            network, build_rng_state = build_network(config, encodings, config.training.random_seed)
        self._model_state = ModelState(config, encodings, network, build_rng_state)
        self._training_defaults = _optional_training_defaults(config.model, config.training.max_epochs,
                                                              self._plan_kwargs_settings)

    @staticmethod
    def _warn_copy_adata_without_effect(config):
        """Warn if copy_adata=True has no effect: backed mode reads the counts from the file and copies none."""
        if config.data.copy_adata and config.data.memory_mode == 'backed':
            warn("copy_adata=True has no effect with memory_mode='backed', which reads the counts from the file: leave "
                 "copy_adata=False, or use an in-memory memory mode")

    def _creation_config(self, adatas, model_settings):
        """
        Return the settings to build the model with, and the creation notes to warn.

        The settings are model_settings plus the class's mode, the training memory mode to build in (see
        piano.core.devices), the seed and train()'s default batch size. They write no files and use the model classes'
        output settings, which print no notes, so latents before training print none.
        """
        # The requested memory mode, or for None the device memory mode (piano.core.devices) of this machine's default
        # device ('GPU' with a CUDA GPU, else 'CPU'), so that building without a GPU does not warn about a GPU memory
        # mode the user did not ask for. A GPU memory mode asked for without a GPU falls back to its CPU one with a
        # warning, before the settings are checked (num_workers is checked against the training memory mode)
        memory_mode = available_memory_mode(
            self._requested_memory_mode or memory_mode_for_device(None, 'auto', default_device()),
            MEMORY_MODE_FALLBACK_WARNING,
        )
        random_seed = settings.seed if model_settings['random_seed'] is None else model_settings['random_seed']
        # train()'s default batch size: construction does not check it against the cells (train() does), and an
        # untrained model's settings hold it
        n_cells = sum(one.n_obs for one in adatas)
        return build_config(n_cells, **_settings_for_build_config({
            **model_settings, 'mode': self._mode, 'memory_mode': memory_mode, 'random_seed': random_seed,
            'batch_size': self._DEFAULT_BATCH_SIZE, 'early_stopping_monitor': self._early_stopping_monitor,
            'outdir': None, **_model_class_output(),
        }))

    @staticmethod
    def _build_training_data(adatas, config):
        """
        Return the TrainingData of adatas, which are already checked.

        It holds the AnnDatas that training reads, with the counts moved into X. This preparation happens once, here.
        Its training memory mode (see piano.core.devices) is config's memory_mode setting.
        """
        data_config = config.data
        data = TrainingData(adatas)
        data.prepare_adatas(data_config.layer, data_config.copy_adata, data_config.memory_mode)
        data.set_training_memory_mode(data_config.memory_mode)
        return data

    @staticmethod
    def _get_init_args(arguments):
        """
        The constructor arguments that save() records, from the subclass constructor's locals() on entry: all but adata,
        as passed (defaults included), not as resolved.
        """
        # __class__ is in a method's locals() when it calls super()
        return {name: value for name, value in arguments.items() if name not in ('self', 'adata', '__class__')}

    def train(self, max_epochs=None, accelerator='auto', devices='auto', train_size=None, validation_size=None,
              shuffle_set_split=True, load_sparse_tensor=False, batch_size=_DEFAULT_BATCH_SIZE, early_stopping=False,
              datasplitter_kwargs=None, plan_config=None, plan_kwargs=None, datamodule=None, trainer_config=None,
              checkpoint_dir=None, checkpoint_epochs=None, show_minibatch_progress=False, shuffle=True, drop_last=None,
              patience=None, min_delta=None, **trainer_kwargs):
        """
        Train the model, as scvi-tools' train(). Every argument is checked before training starts.

        :param max_epochs: None: the class's default number of epochs for these cells (SCVI: scvi-tools' heuristic, 400
            up to 20,000 cells, then fewer in proportion, counting all cells).
        :param accelerator: 'auto' (a CUDA GPU if there is one, else the CPU with a warning), 'gpu' or 'cuda' (a
            ValueError without a CUDA GPU) or 'cpu', in any case. On the CPU, no GPU memory mode is used:
            memory_mode=None picks 'CPU', and an explicit 'GPU' or 'SparseGPU' with accelerator='cpu' raises a
            ValueError. A device chosen with accelerator or devices sticks: later calls that leave both at 'auto' train
            with the same accelerator and devices. Without a choice, each call trains on the default device, as in
            scvi-tools. A call that raises keeps the earlier choice. A device chosen in load() or load_weights() sticks
            in the same way.
        :param devices: 'auto' or 1 (one device, as in scvi-tools: the current GPU), or [i] for GPU i. Several devices
            (an integer above 1, -1, a longer list) raise NotImplementedError; 0 and other values a ValueError.
        :param batch_size: Cells per training minibatch; one that leaves an epoch without minibatches raises a
            ValueError.
        :param early_stopping: Stop early, after patience epochs without an improvement of at least min_delta (SCVI: of
            the validation ELBO, patience 45 and min_delta 0.0 by default; early_stopping_monitor may only be
            'elbo_validation').
        :param train_size: SCVI: None (default: scvi-tools' default split, 90% of the cells for training, with a last
            training minibatch of 1 or 2 cells moved to the validation cells) or a number in (0, 1]: ceil(train_size *
            cells) training cells, the others validate, and no minibatch moves, as scvi-tools with an explicit
            train_size. Booleans and other values raise a ValueError, as do a last training minibatch of 1 cell and,
            with early_stopping or checkpoint_epochs, a split without validation cells. Each call splits by its own
            argument, so a loaded model's train() splits by this call's train_size, not the saved one. PIANO: only None.
        :param plan_kwargs: lr, weight_decay, max_kld_weight, min_kld_weight and n_annealing_epochs (the KL weight
            warmed up from min_kld_weight to max_kld_weight over n_annealing_epochs epochs), or scvi-tools' aliases
            max_kl_weight, min_kl_weight and n_epochs_kl_warmup; both names of one setting raise a TypeError, other
            keys NotImplementedError. None (default) gives none; another value that is no dict raises a ValueError.
        :param checkpoint_dir: PIANO extension: a folder for the weights of the last epoch (model_last.pt), the final
            model (model_checkpoint.pt), the genes (var_names.csv) and those of checkpoint_epochs (model_epochs=N.pt and
            model_best.pt). None (default): no files at all. A leading '~' is the home folder, and '' raises a
            ValueError. load_weights() reads each of these weights files back into a model built with the same settings
            on the same genes.
        :param checkpoint_epochs: PIANO extension: numbers of trained epochs after which to save the weights; needs
            checkpoint_dir.
        :param show_minibatch_progress: PIANO extension: True shows a progress bar over each epoch's minibatches, on
            stderr, labeled "Epoch n/N" as the epoch lines; False (default) shows none. True with
            enable_progress_bar=False raises a ValueError, as does a value that is not a bool.
        :param shuffle: PIANO extension: True (default) draws each epoch's training cells in a new random order; False
            keeps their order. exact=True needs True, as scvi-tools shuffles. shuffle=False and PIANO's stratified
            sampling (samples_per_class) are mutually exclusive: together they raise a ValueError, since every epoch
            would draw the same first cells of each class.
        :param drop_last: PIANO extension: True drops an epoch's last incomplete training minibatch; None (default) is
            the class's default (SCVI: False, as scvi-tools). With True, the default split moves no minibatch to the
            validation cells. exact=True matches scvi-tools' defaults only with drop_last at None (False). A last
            minibatch of 1 cell, which batch normalization cannot train on, raises a ValueError before training.
        :param patience: Epochs without improvement before early stopping stops (also scvi-tools' trainer keyword
            early_stopping_patience, its alias); None (default) by either name: the class's default.
        :param min_delta: The smallest change that counts as an improvement for early stopping (also scvi-tools'
            trainer keyword early_stopping_min_delta, its alias); None (default) by either name: the class's default.
        :param trainer_kwargs: enable_progress_bar (default True: training output, one line per epoch on stdout, e.g.
            "Epoch 3/400: Loss: ..., Reconstruction: ..., KL: ..., KLD weight: ..., Time: 0.4 s"; False: no training
            output at all; other values, None included, raise a ValueError), early_stopping_monitor, and the aliases
            early_stopping_patience and early_stopping_min_delta (with patience or min_delta as well, a TypeError);
            others raise NotImplementedError. scvi-tools' train_size, validation_size, shuffle_set_split,
            load_sparse_tensor, plan_config, datamodule and trainer_config raise NotImplementedError unless left at
            their defaults (train_size: see above); datasplitter_kwargs takes None (its default) or {}.

        Each call trains the model for more epochs, starting from the current weights (also those load_weights() gave
        it), which carry over, but with a fresh optimizer (its Adam or AdamW state reset) and the KL warm-up restarted
        from epoch 0 of that call, as scvi-tools' train() does; a second call's epochs are appended to history. It
        reuses the first call's training data, so it trains in that call's training memory mode (see
        piano.core.devices). With memory_mode=None or a GPU memory mode, later calls must train on the first call's
        kind of device; another device of it is fine. Training randomness comes from the model's seed of construction,
        so changing piano.settings.seed or building other models afterwards does not change it. Python's, numpy's and
        torch's CPU random generators, and the CUDA ones once CUDA is in use, are left as they were. train() sets
        torch's determinism flags from deterministic, for the rest of the process. Every call starts from that seed's
        random state again (unlike scvi-tools, whose second call goes on drawing from its generators), so a second call
        is not bit-identical to scvi-tools' even with exact=True.
        On a loaded model, train() trains it for more epochs, starting from its saved weights, on the AnnData given to
        load() (or the saved one; without either, train() raises a ValueError; so do labels of a categorical covariate
        it was not trained on). A save holds no training data, so the first train() after load() may use any
        accelerator, which later calls must then keep. A save keeps no choice, but a device chosen in load() or
        load_weights() sticks.
        Each epoch's line shows "Epoch n/N", n counted from 1 within this call and N = max_epochs (lines that end before
        N mean early stopping), the epoch's losses (SCVI: the training loss, its reconstruction and KL parts, and the
        validation ELBO on epochs that score it, i.e. with early_stopping or checkpoint_epochs; PIANO: the total, ELBO,
        reconstruction (Nll), KL (Kld), adversary (Adv) and unweighted (Ref) losses), the KL weight (PIANO: and the
        adversary weight) and the epoch's wall-clock time in seconds, which includes compilation in the first epoch and
        validation. Lines are flushed as they are written; no other training notes are shown.
        """
        # In its canonical spelling, which the device rules compare ('AUTO' chooses no device)
        accelerator = canonical_accelerator(accelerator)
        self._check_has_adata('train', 'load it with load(dir_path, adata=...)')
        # A mode without a validation split takes only None; a mode with one checks train_size with the settings
        unsupported = {} if self._has_validation_split else {'train_size': (train_size, None)}
        _check_unsupported_arguments_at_default({
            **unsupported, 'validation_size': (validation_size, None), 'shuffle_set_split': (shuffle_set_split, True),
            'load_sparse_tensor': (load_sparse_tensor, False), 'plan_config': (plan_config, None),
            'datamodule': (datamodule, None), 'trainer_config': (trainer_config, None),
        })
        _check_datasplitter_kwargs(datasplitter_kwargs)
        _check_plan_kwargs_is_dict(plan_kwargs)
        show_training_output = trainer_kwargs.pop('enable_progress_bar', True)
        validate_bool('enable_progress_bar', show_training_output)
        validate_bool('show_minibatch_progress', show_minibatch_progress)
        self._check_loader_arguments(shuffle, drop_last)
        self._check_shuffle_fits_sampling(shuffle)
        self._check_progress_settings_agree(show_minibatch_progress, show_training_output)
        # None is the class's default by either name (patience or early_stopping_patience, min_delta or
        # early_stopping_min_delta), so it is not a setting given, nor a second name for the both-names check
        early_stopping_settings = {name: value for name, value in (('patience', patience), ('min_delta', min_delta))
                                   if value is not None}
        trainer_kwargs = {key: value for key, value in trainer_kwargs.items()
                          if not (key in TRAINER_KWARGS_ALIASES and value is None)}
        changes = self._settings_from_train_arguments(max_epochs, batch_size, early_stopping, train_size, shuffle,
                                                      drop_last, plan_kwargs, early_stopping_settings, trainer_kwargs)
        # None is no value for these (a plan_kwargs key given as None raised above)
        _check_arguments_not_none({'batch_size': batch_size, 'early_stopping': early_stopping})
        self._validate_train_arguments(max_epochs, batch_size, early_stopping, plan_kwargs, early_stopping_settings,
                                       trainer_kwargs, checkpoint_dir)
        self._check_checkpoint_epochs_have_dir(checkpoint_dir, checkpoint_epochs)
        # A call that chooses no device trains on the last one chosen, if any
        chooses_device = _chooses_device(accelerator, devices)
        if not chooses_device and self._chosen_accelerator_devices is not None:
            accelerator, devices = self._chosen_accelerator_devices
        # The device, resolved without its warning, which comes once every check has passed; the default GPU stays
        # 'cuda', resolved only when the network moves there, after the determinism flags
        device = train_device(accelerator, devices)
        device_memory_mode = memory_mode_for_device(self._requested_memory_mode, accelerator, device)
        self._check_device_memory_mode_matches_training(device_memory_mode)
        # Cheap, and needed after load(), whose AnnData may hold labels the model was not trained on. The
        # implementation's extra checks run on one AnnData at a time (exact scVI mode: a label in every cell)
        state = self._model_state
        label_checks = model_implementation(state.config.model).adata_checks
        check_training_labels(self._training_data.adatas, state.config, state.encodings, label_checks)

        # This call's settings, with its output settings
        config = self._train_call_config(changes, device_memory_mode, checkpoint_dir, checkpoint_epochs,
                                         show_training_output, show_minibatch_progress)
        self._check_training_data_fit(config)
        self._check_training_device(device, config)

        # Every check has passed, so the call changes things only from here on: the warnings ('auto' without a GPU, a
        # minimum weight above its maximum), then torch's determinism flags, in every mode (also exact scVI mode, whose
        # training never reseeds and runs under scvi-tools' own flags), before any GPU matrix product:
        # deterministic=True sets CUBLAS_WORKSPACE_CONFIG, which torch reads only at the first GPU matrix product of the
        # process
        warn_cpu_without_gpu(accelerator)
        _warn_minimum_weights_above_maximum(config.training, plan_kwargs, self._plan_kwargs_aliases)
        set_determinism_flags(config.training, config.output)

        # The network moves to the training device (and stays there); the data are built once, in the training memory
        # mode, and kept for later calls. Training reseeds the global generators from the model's seed; the caller's
        # random state is restored afterwards
        state.network.to(device)
        self._training_data.set_training_memory_mode(device_memory_mode)
        with keep_global_random_state(cuda_devices_to_restore(uses_cuda=torch.device(device).type == 'cuda')):
            result = self._train_network(config)
        state.keep_training_result(config, result)
        self._record_history(result)
        # A list of devices is kept as a tuple, so that the caller changing its list later changes nothing here
        if chooses_device:
            self._chosen_accelerator_devices = (accelerator, tuple(devices) if isinstance(devices, list) else devices)

    @staticmethod
    def _check_loader_arguments(shuffle, drop_last):
        """Raise a ValueError unless shuffle is a bool and drop_last is a bool or None (the mode's default)."""
        validate_bool('shuffle', shuffle)
        validate_bool('drop_last', drop_last, allow_none=True)

    def _check_shuffle_fits_sampling(self, shuffle):
        """Raise a ValueError if shuffle=False comes with stratified sampling, which then repeats the same cells."""
        samples_per_class = self._model_state.config.data.samples_per_class
        if not shuffle and samples_per_class is not None:
            raise ValueError(f"shuffle=False with samples_per_class={samples_per_class} would train every epoch on the "
                             "same first cells of each class: leave shuffle=True, or build the model without "
                             "samples_per_class")

    def _validate_train_arguments(self, max_epochs, batch_size, early_stopping, plan_kwargs, early_stopping_settings,
                                  trainer_kwargs, checkpoint_dir):
        """
        Raise for the first of train()'s arguments whose value its setting cannot take.

        The error names the argument as the user typed it, by its field name or its alias, such as a plan_kwargs key
        (n_epochs_kl_warmup) or a trainer keyword (early_stopping_patience). max_epochs=None, the class's default, is
        not checked here, nor are patience and min_delta left as None (early_stopping_settings holds those given).
        """
        # (name as typed, setting, value) of each argument that sets a setting
        arguments = [('batch_size', 'batch_size', batch_size), ('early_stopping', 'early_stopping', early_stopping),
                     ('checkpoint_dir', TRAIN_ARGUMENT_SETTINGS['checkpoint_dir'], checkpoint_dir)]
        if max_epochs is not None:
            arguments.append(('max_epochs', 'max_epochs', max_epochs))
        arguments += [(key, self._plan_kwargs_aliases.get(key, key), value)
                      for key, value in ({} if plan_kwargs is None else plan_kwargs).items()]
        arguments += [(name, name, value) for name, value in early_stopping_settings.items()]
        arguments += [(key, TRAINER_KWARGS_ALIASES[key], value) for key, value in trainer_kwargs.items()
                      if key in TRAINER_KWARGS_ALIASES]
        for name, setting, value in arguments:
            validate_setting(setting, value, name)

    def _train_call_config(self, changes, memory_mode, checkpoint_dir, checkpoint_epochs, show_training_output,
                           show_minibatch_progress):
        """
        Return the settings of one train() call.

        They are the model's settings with the call's changes, its files and output settings, and the call's device
        memory mode as the training memory mode (see piano.core.devices). They are checked as at creation, all changes
        at once, so no half-changed settings are checked.
        """
        # Quietly: train() warns about falling weights itself, once every check of the call has passed
        return self._model_state.config.replace_quietly(
            **changes, memory_mode=memory_mode, outdir=checkpoint_dir, checkpoint_epochs=checkpoint_epochs,
            **_model_class_output(), print_epoch_lines=show_training_output,
            show_minibatch_progress=show_minibatch_progress,
        )

    def _settings_from_train_arguments(self, max_epochs, batch_size, early_stopping, train_size, shuffle, drop_last,
                                       plan_kwargs, early_stopping_settings, trainer_kwargs):
        """
        Return the training settings of a train() call, by name.

        They are train()'s arguments mapped to settings, plus the defaults of the settings train() takes only optionally
        and was not given.
        """
        changes = {
            **self._training_defaults, 'early_stopping_monitor': self._early_stopping_monitor,
            'batch_size': batch_size, 'early_stopping': early_stopping, 'shuffle': shuffle,
            **self._get_plan_settings(plan_kwargs),
            **_by_field_name({**early_stopping_settings, **self._get_trainer_settings(trainer_kwargs)},
                             TRAINER_KWARGS_ALIASES),
        }
        # None: the mode's default, from the optional training defaults
        if max_epochs is not None:
            changes['max_epochs'] = max_epochs
        if drop_last is not None:
            changes['drop_last'] = drop_last
        # Every call, None included, so each call splits by its own train_size
        if self._has_validation_split:
            changes['train_size'] = train_size
        return changes

    def _check_training_data_fit(self, config):
        """
        Raise if the training AnnDatas cannot be trained on with config.

        The checks cover config's training memory mode (see piano.core.devices), then the settings' fit to the cells,
        for example an epoch without minibatches.
        """
        data = self._training_data
        data.check_memory_mode(config.data.memory_mode)
        # Classes are counted only for stratified sampling, the only reader of their sizes
        sizes = None if config.data.samples_per_class is None else data.class_sizes(config.data.stratify_column)
        check_settings_fit_cells(config, data.n_cells, sizes)

    def _check_training_device(self, device, config):
        """
        Raise if device is a CUDA device this machine lacks, or if CPU training must compile without a C++ compiler.

        The compiler check is the one creation makes without a GPU. It runs on every call that trains on the CPU with
        compile_model, wherever the network is.
        """
        check_cuda_device_exists(device)
        if config.training.compile_model and torch.device(device).type == 'cpu':
            check_cpp_compiler()

    def _train_network(self, config):
        """Train the network with config on the training data, and return the TrainingResult."""
        state, row = self._model_state, model_implementation(config.model)
        run = TrainingRun(
            network=state.network, dataset=self._training_data.dataset(config, state.encodings),
            var_names=pd.Index(state.encodings.var_names), config=config, stream=sys.stdout,
            build_rng_state=state.build_rng_state,
            reseed=lambda: _reseed_run(config.training),
        )
        metric = self._early_stopping_metric(config.training.early_stopping_monitor)
        return Trainer(run, row.plan, metric).fit()

    def _early_stopping_metric(self, early_stopping_monitor):
        """
        Return the training plan's name of the metric early_stopping_monitor names.

        This is 'ref', the plans' default, which scVI mode takes: its early stopping monitors the validation ELBO.
        PIANO names one of its training losses.
        """
        return 'ref'

    def _check_device_memory_mode_matches_training(self, device_memory_mode):
        """
        Raise if the training data were built in another memory mode than this call's device needs.

        device_memory_mode is the device memory mode of this call (see piano.core.devices). The training memory mode is
        the one an earlier train() call built the training data in. The training data are built once and reused. Another
        device alone is fine, since training moves each batch to it.
        """
        # The kept dataset's training memory mode, not the settings', which change only when a train() call succeeds
        training_memory_mode = self._training_data.training_memory_mode
        if self._training_data.has_dataset() and device_memory_mode != training_memory_mode:
            raise ValueError(
                f"An earlier train() call built the training data in memory_mode={training_memory_mode!r}, which later "
                f"calls reuse, so this call's device cannot train in memory_mode={device_memory_mode!r}: train on the "
                "same accelerator as the first train() call, or build a new model"
            )

    def _record_history(self, result):
        """
        Append the epochs of the train() call that just ended to the model's history.

        result.history restarts at every call. As in scvi-tools, later calls add rows to the first call's metrics only,
        and metrics that first appear in a later call (for example, early stopping's validation metrics) are dropped. A
        mode that keeps no per-epoch metrics leaves history None, as PIANO does.
        """
        if result.history is None:
            return
        if self._history is None:
            self._history = {name: list(values) for name, values in result.history.items()}
            return
        for name, values in self._history.items():
            values.extend(result.history.get(name, []))

    def _get_plan_settings(self, plan_kwargs):
        """
        Return the settings that plan_kwargs set, by field name.

        :raises NotImplementedError: for keys the class's plan_kwargs does not take, and for a key given as None.
        :raises TypeError: for a setting given by both its field name and its alias.
        """
        # None: no keys (train() has refused other values that are no dict)
        if plan_kwargs is None:
            return {}
        _check_known_keys('plan_kwargs', plan_kwargs, (*self._plan_kwargs_settings, *self._plan_kwargs_aliases))
        for key, value in plan_kwargs.items():
            # scvi-tools takes None for some keys (e.g. n_epochs_kl_warmup), which have no setting here
            if value is None:
                raise NotImplementedError(f"plan_kwargs {key!r}=None is not supported yet: give a number")
        return _by_field_name(plan_kwargs, self._plan_kwargs_aliases)

    def _get_trainer_settings(self, trainer_kwargs):
        """
        Return trainer_kwargs' settings, aliases not yet renamed (the caller renames them with _by_field_name).

        :raises NotImplementedError: for keywords other than TRAINER_KEYWORDS.
        :raises ValueError or NotImplementedError: for an early_stopping_monitor the class cannot monitor.
        """
        # enable_progress_bar is taken too, but train() pops it before this check
        _check_known_trainer_keywords(trainer_kwargs)
        if 'early_stopping_monitor' in trainer_kwargs:
            self._check_early_stopping_monitor(trainer_kwargs['early_stopping_monitor'])
        return dict(trainer_kwargs)

    def _check_early_stopping_monitor(self, early_stopping_monitor):
        """
        Raise NotImplementedError unless early_stopping_monitor is the class's default, the one metric it monitors.

        PIANO overrides this with its training losses.
        """
        if early_stopping_monitor != self._early_stopping_monitor:
            raise NotImplementedError(f"early_stopping_monitor={early_stopping_monitor!r} is not supported: early "
                                      f"stopping monitors {self._early_stopping_monitor!r}")

    @staticmethod
    def _check_progress_settings_agree(show_minibatch_progress, show_training_output):
        """
        Raise if the minibatch progress bar is asked for while enable_progress_bar (show_training_output) turns off all
        training output: both are explicit requests (the bar is off by default), and one cannot be honored without
        dropping the other.
        """
        if show_minibatch_progress and not show_training_output:
            raise ValueError("show_minibatch_progress=True shows a progress bar, but enable_progress_bar=False turns "
                             "off all training output: leave enable_progress_bar at True to see the bar, or "
                             "show_minibatch_progress at False for no output")

    @staticmethod
    def _check_checkpoint_epochs_have_dir(checkpoint_dir, checkpoint_epochs):
        """Raise if checkpoint_epochs is given without checkpoint_dir, as no files are written without it."""
        if checkpoint_epochs is not None and checkpoint_dir is None:
            raise ValueError("checkpoint_epochs saves weights to files, which need a folder: give checkpoint_dir, or "
                             "leave checkpoint_epochs=None")

    def get_latent_representation(self, adata=None, indices=None, give_mean=True, mc_samples=0, batch_size=None,
                                  return_dist=False, dataloader=None, memory_mode=None):
        """
        Return the latent representation of the training cells or of adata, a float32 array with one row per cell.

        adata=None gives the training cells, several AnnDatas concatenated in the order given. A query adata needs the
        model's genes and covariate columns. This works before training too, from the initial weights, without a warning
        (scvi-tools refuses an untrained model).

        :param indices: Rows to return, in the order given (into the concatenated rows for several AnnDatas).
        :param give_mean: True: each cell's posterior mean; False: draws from each cell's posterior (from torch's global
            generator), which differ from call to call: one draw, or the average of mc_samples draws.
        :param mc_samples: 0 (default): give_mean decides. A positive number averages that many draws from each cell's
            posterior, as PIANO's get_counterfactual does (not scvi-tools' mc_samples, which estimates the mean of a
            log-normal latent); it needs give_mean=False, else a ValueError. The draws of a minibatch are held at once,
            about mc_samples x batch_size x n_latent x 4 bytes, so lower batch_size for many draws.
        :param batch_size: Cells per minibatch, an integer of at least 1; None: the mode's default (SCVI: 128 with
            exact=True, as scvi-tools, else 4096).
        :param return_dist: Only False (the posterior's parameters are not returned yet).
        :param dataloader: Only None.
        :param memory_mode: Where this call reads its cells from (see piano.core.devices), case-insensitive; None
            (default): the model's memory mode. Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and
            'SparseCPU' with a warning, as at construction. 'backed' needs a backed adata (or backed training AnnDatas
            for adata=None), and a model with sparse continuous covariates reads only in 'SparseCPU'. A PIANO
            extension.
        """
        validate_integer('batch_size', batch_size, 1, allow_none=True)
        validate_bool('give_mean', give_mean)
        validate_bool('return_dist', return_dist)
        if return_dist:
            raise NotImplementedError("return_dist=True is not supported yet: leave return_dist=False")
        check_mc_samples(mc_samples)
        _check_mean_without_draws(give_mean, mc_samples)
        if dataloader is not None:
            raise NotImplementedError("dataloader is not supported: pass adata (and indices) instead")
        if adata is None:
            self._check_has_adata('get the latent representation of its cells',
                                  'pass adata, or load the model with load(dir_path, adata=...)')
        config, encodings = self._call_config(), self._model_state.encodings
        memory_mode = inference_memory_mode(memory_mode, config)
        self._check_memory_mode_reads_sparse_covariates(memory_mode)
        if adata is not None:
            validate_latent_query(adata, memory_mode, config, encodings)
        loader = self._inference_loader(adata, inference_batch_size(batch_size, config), memory_mode)
        n_draws = _number_of_draws(give_mean, mc_samples)
        latent = latent_representation(self._model_state.network, loader, config, n_draws)
        # All cells go through the model and indices select rows afterwards (possible optimization: embed only those)
        return latent if indices is None else latent[np.asarray(indices)]

    def _check_memory_mode_reads_sparse_covariates(self, memory_mode):
        """
        Raise a ValueError if the model has sparse continuous covariates and an inference call's memory_mode cannot read
        them.

        Only 'SparseCPU' datasets supply sparse continuous covariates. A trained model's covariates are fixed, so the
        fix is the memory mode.
        """
        if self._model_state.config.data.sparse_continuous_covariate_keys and memory_mode != 'SparseCPU':
            raise ValueError(f"memory_mode={memory_mode!r} cannot read this model's sparse continuous covariates, "
                             "which only memory_mode='SparseCPU' reads: pass memory_mode='SparseCPU' or None")

    def _call_config(self):
        """Return the model's settings with this call's output settings, print_notes read from the notes switch now."""
        return self._model_state.config.replace(**_model_class_output())

    def _inference_loader(self, adata, batch_size, memory_mode):
        """
        Return the loader for latents and counterfactuals.

        The loader reads in memory_mode, the call's inference memory mode, which the caller has resolved with
        inference_memory_mode, so it is never None (see piano.core.devices). With adata, it reads that query, which the
        caller has checked. With adata=None, it reads the training cells, reusing the kept training dataset when the
        training memory mode is the same.
        """
        config, encodings = self._call_config(), self._model_state.encodings
        if adata is None:
            dataset = self._training_data.inference_dataset(memory_mode, config, encodings)
        else:
            dataset = query_dataset(adata, memory_mode, config, encodings)
        # A numpy integer becomes a Python int: torch's split refuses a numpy integer
        return inference_loader(dataset, int(batch_size), memory_mode, config.data.num_workers,
                                self._model_state.network.device)

    def load_weights(self, path, accelerator='auto', device='auto'):
        """
        Replace the model's weights with those of the weights file path, for inference and further training.

        The file is a weights file that training writes (model_checkpoint.pt, model_best.pt, model_last.pt or
        model_epochs=N.pt in checkpoint_dir), or one written by torch.save(model.module.state_dict(), path). It must
        come from a model with the same settings and genes: its tensor names and shapes must equal this model's, and if
        a var_names.csv lies next to it, its genes must equal var_names. The file holds neither the categories of the
        covariates nor the settings that hold no tensor (the dropout rates, the batch normalization constants and
        epsilon), so these cannot be checked and must be those this model was built with. A file that does not fit
        raises a ValueError before any weight changes, as do a missing or unreadable file and one holding other objects
        than tensors (it is read with torch.load(weights_only=True)).

        Only the weights are loaded. A later train() starts from them as a second train() call starts from the current
        weights: its optimizer state, KL and adversary warm-ups and random state start again, so it fine-tunes the
        loaded weights rather than resuming the run that wrote them. Afterwards is_trained is True, while best_epoch,
        train_indices and validation_indices are None, since no train() call of this model gave these weights; history
        is unchanged.

        The model moves to the device that accelerator and device name, as in load(), so that inference runs there.
        Moving it to a GPU starts CUDA, as load() does.

        :param accelerator: 'auto' (a CUDA GPU if there is one, else the CPU with a warning), 'gpu' or 'cuda' (a
            ValueError without a CUDA GPU) or 'cpu', in any case. With 'cpu', a model built with memory_mode 'GPU' or
            'SparseGPU' switches to 'CPU' or 'SparseCPU', with a warning, as in load().
        :param device: 'auto' (the current GPU), or a GPU index such as 0. A device chosen with accelerator or device
            sticks: later train() and load_weights() calls that leave both at 'auto' use it. With both at 'auto', a
            device chosen earlier in train(), load(), or load_weights() is kept.
        :raises ValueError: Also raised when the device's memory mode cannot use the training data that an earlier
            train() call built, for example accelerator='cpu' after training in a GPU memory mode. Nothing changes
            before it is raised.
        """
        accelerator = canonical_accelerator(accelerator)
        path = os.fspath(path)
        # Check the device first, as load() does, so a request this machine cannot run raises before the file is read
        # (the result is unused). Then, as in train(), a call that chooses no device uses the last one chosen, which is
        # held in train()'s (accelerator, devices) form
        load_device(accelerator, device)
        devices = _devices_for_load_device(device)
        chooses_device = _chooses_device(accelerator, devices)
        if not chooses_device and self._chosen_accelerator_devices is not None:
            accelerator, devices = self._chosen_accelerator_devices
        # The default GPU stays 'cuda', resolved only when the network moves there
        target_device = train_device(accelerator, devices)
        self._check_load_weights_device_fits_training_data(accelerator, target_device)
        self._check_weights_path_is_no_folder(path)
        # read_weights_only's errors name the file and their own fix
        weights = read_weights_only(path)
        network = self._model_state.network
        # The genes first: a file of a run on other genes would also fail the shapes, with a less clear fix
        self._check_genes_file_matches(os.path.join(os.path.dirname(path), 'var_names.csv'), path)
        _check_weights_fit_network(weights, network, path)

        # Every check has passed, so changes start here. The network moves first, so a failed move (e.g. out of GPU
        # memory) leaves the weights as they were
        network.to(target_device)
        network.load_state_dict(weights, strict=True)
        self._model_state.keep_loaded_weights()
        # Only accelerator='cpu' needs it: with 'auto' on a machine without a GPU, the constructor already fell back
        if accelerator == 'cpu':
            self._fall_back_requested_memory_mode_on_cpu(target_device, LOAD_WEIGHTS_ON_CPU_MEMORY_MODE_WARNING)
        if chooses_device:
            self._chosen_accelerator_devices = (accelerator, devices)
        warn_cpu_without_gpu(accelerator)

    def _check_load_weights_device_fits_training_data(self, accelerator, device):
        """
        Raise a ValueError if load_weights() would put the model on a device whose memory mode cannot use the training
        data an earlier train() call built and kept.

        accelerator and device are the call's, after an earlier choice was applied. The memory mode is the one train()
        would then use: the requested one, after the CPU fallback that accelerator='cpu' makes.
        """
        if self._training_data is None:  # A loaded model without an AnnData has no training data
            return
        requested = self._requested_memory_mode
        if accelerator == 'cpu' and has_cpu_fallback(requested):
            requested = cpu_fallback(requested)
        self._check_device_memory_mode_matches_training(memory_mode_for_device(requested, accelerator, device))

    def _check_weights_path_is_no_folder(self, path):
        """Raise a ValueError if path is a folder, such as one that save() wrote, naming load() for those."""
        if os.path.isdir(path):
            raise ValueError(f"{path} is a folder, not a weights file: give a weights file such as checkpoint_dir's "
                             f"model_checkpoint.pt; for a folder that save() wrote, use "
                             f"piano.model.{type(self).__name__}.load(dir_path)")

    def _check_genes_file_matches(self, genes_path, weights_path):
        """
        Raise a ValueError if the genes file genes_path that training wrote next to the weights file weights_path lists
        other genes than var_names.

        A missing genes file passes.
        """
        if not os.path.isfile(genes_path):
            return
        # As written by training (one gene per line, no header); every gene name stays as written, so genes named 'NA',
        # 'None' or '1' are not read as missing values or numbers, and an empty name is not skipped as a blank line
        genes = pd.read_csv(genes_path, header=None, dtype=str, keep_default_na=False,
                            skip_blank_lines=False).iloc[:, 0].tolist()
        if genes != self.var_names.tolist():
            raise ValueError(f"{genes_path}, beside {weights_path}, lists other genes than this model's ({len(genes)} "
                             f"genes, the model has {len(self.var_names)}, or another order): build the model on the "
                             "genes of the run that wrote the weights, in its order, then load them")

    def _check_has_adata(self, action, fix):
        """Raise a ValueError naming fix if the model has no AnnData (loaded without one), which action needs."""
        if self._adata is None:
            raise ValueError(f"This model has no AnnData to {action}: it was loaded without adata, and its save holds "
                             f"none: {fix}")

    def save(self, dir_path, prefix=None, overwrite=False, save_anndata=False):
        """
        Save the model to the folder dir_path, as scvi-tools' save(), for load(): its class, constructor arguments,
        weights, history and training state, and with save_anndata=True its AnnData. Missing parent folders are created,
        and files that this save did not write before are never changed or removed.

        :param prefix: Put before each file name (no path separators), so several models can be saved in one folder;
            load() needs the same.
        :param overwrite: True replaces an earlier save in dir_path (with this prefix) in place: its files are removed
            (its info file first, so a save replaced halfway is not loadable), a saved AnnData included, before the new
            ones are written. False (default): if dir_path holds a file this save would write, the model is saved to a
            new folder beside it instead, dir_path_<YYYYmmdd_HHMMSS>, with a warning naming it (scvi-tools raises).
            With True too, if a file this save would write is in dir_path but not the earlier save's.
        :param save_anndata: Also save the model's AnnData (one, not a list), which load() then uses without adata.
        :return: The absolute path of the folder the model was saved to: dir_path, or the new folder beside it.
        :raises ValueError: if the model holds a value that load() could not read back, such as a pandas Timestamp among
            a sparse continuous covariate's categories. Nothing is written then.
        """
        validate_bool('overwrite', overwrite)
        validate_bool('save_anndata', save_anndata)
        prefix = prefix or ''
        _files.check_prefix(prefix)
        if save_anndata:
            self._check_can_save_anndata()
        # Checked before the folder is touched, so a model that load() could not read leaves an earlier save in place
        values = self._saved_state()
        validate_saved_state(values)
        names = _files.get_save_file_names(prefix, save_anndata)
        dir_path = _files.prepare_save_folder(dir_path, prefix, names, overwrite)

        write_state_file(_files.get_save_path(dir_path, prefix, 'state'), values)
        if save_anndata:
            self._adata.write_h5ad(_files.get_save_path(dir_path, prefix, 'adata'))
        # Last, so that a folder holding it holds a whole save
        _files.write_info(dir_path, prefix, self._get_save_info(names))
        return dir_path

    def _check_can_save_anndata(self):
        """Raise if save_anndata=True cannot save the model's AnnData: it has none, or a list of them."""
        if self._adata is None:
            raise ValueError("This model has no AnnData to save (it was loaded without one): pass save_anndata=False")
        if isinstance(self._adata, (list, tuple)):
            raise NotImplementedError("save_anndata=True saves one AnnData, but this model has several: save them "
                                      "yourself (e.g. write_h5ad) and pass save_anndata=False")

    def _saved_state(self):
        """
        Return the model's saved state: the dict a save's state file holds, as plain Python values and tensors.

        The settings are under their field names (Config.as_dict), then come the model's state and the class's own
        saved attributes.
        """
        return {
            'config': self._model_state.config.as_dict(), **self._model_state.as_saved_state(),
            **{key: getattr(self, name) for key, name in self._saved_attributes.items()},
        }

    def _get_save_info(self, names):
        """
        Return what a save's info file holds.

        It holds the piano version, the class name, its constructor arguments (for the record) and the names of the
        files the save writes.
        """
        return {
            'piano_version': __version__, 'class': type(self).__name__, 'init_args': _files.as_record(self._init_args),
            'files': names,
        }

    @classmethod
    def load(cls, dir_path, adata=None, accelerator='auto', device='auto', prefix=None):
        """
        Load a model saved by save() to dir_path, as scvi-tools' load(). Folders saved by scvi-tools are not supported
        yet (NotImplementedError). A folder of another class raises a ValueError naming it. The model's state is read
        with torch.load(weights_only=True), which reads only plain values and tensors, and its settings are checked
        again as at creation. A state file that is missing (as in an earlier save format), unreadable or does not fit
        this version raises a ValueError naming the file and the fix. Only load folders you trust.

        :param adata: The model's AnnData (or list of AnnDatas): the model's genes in the same order (else a ValueError
            naming the difference; reorder or subset them first), with the layer and obs columns it reads. Nothing is
            written into it. Labels of a categorical covariate the model was not trained on are fine for latents, but
            train() raises a ValueError for them. None: the saved AnnData if the folder holds one (read backed for a
            model in memory_mode 'backed'), else none: then train() and get_latent_representation() without adata raise
            a ValueError.
        :param accelerator: 'auto' (a CUDA GPU if there is one, else the CPU with a warning), 'gpu' or 'cuda' (a
            ValueError without a CUDA GPU) or 'cpu', in any case. A model trained on a GPU loads on the CPU. Loaded on
            the CPU, with 'cpu' or without a CUDA GPU, a model built with memory_mode 'GPU' or 'SparseGPU' switches to
            'CPU' or 'SparseCPU', with a warning. A later save keeps the CPU memory mode. To train in GPU memory again,
            build a new model (it starts from new weights).
        :param device: 'auto' (the current GPU), or a GPU index such as 0. The model is loaded to this device; train()
            may still choose another. A device chosen with accelerator or device sticks: later train() calls that leave
            accelerator and devices at 'auto' train on it, and later load_weights() calls that leave both at 'auto'
            keep it. With both at 'auto', train() uses its default device.
        :param prefix: The prefix given to save().
        """
        accelerator = canonical_accelerator(accelerator)
        dir_path, prefix = os.fspath(dir_path), prefix or ''
        _files.check_prefix(prefix)
        _files.check_holds_save(dir_path, prefix)
        info = _files.read_info(dir_path, prefix)
        cls._check_saved_class(info['class'], dir_path)
        device_argument = device
        device = load_device(accelerator, device)
        # A device chosen here sticks for later train() calls, as one chosen in train(), under train()'s argument names
        chosen_accelerator_devices = None
        if _chooses_device(accelerator, device_argument):
            chosen_accelerator_devices = (accelerator, _devices_for_load_device(device_argument))

        # The model is restored from the save, not built by its constructor: the network is built again from the saved
        # settings and takes the saved weights
        model = cls.__new__(cls)
        model._init_args = info['init_args']
        # Set from the AnnData given or saved (_set_adata); a model without one cannot train
        model._training_data, model._training_defaults = None, None
        model._chosen_accelerator_devices = chosen_accelerator_devices
        model._restore_saved_state(_files.get_save_path(dir_path, prefix, 'state'), info['piano_version'])
        # The tensors were read to the CPU, so a model saved with its network on a GPU loads without one
        model._model_state.network.to(device).eval()
        model._use_cpu_memory_mode_without_gpu()
        model._fall_back_requested_memory_mode_on_cpu(device, LOAD_ON_CPU_MEMORY_MODE_WARNING)
        if adata is None and _files.holds_saved_anndata(info, prefix):
            adata = model._read_saved_adata(dir_path, prefix)
        model._set_adata(adata)
        # Once the model has loaded
        warn_cpu_without_gpu(accelerator)
        return model

    def _restore_saved_state(self, path, saved_version):
        """
        Set the model's saved state (its ModelState and its saved attributes) from the state file path.

        :param saved_version: The piano version that saved the folder, named in the errors.
        :raises ValueError: for a state file that is missing, unreadable or does not fit this version.
        """
        _check_holds_state_file(path, saved_version)
        # read_weights_only's errors name the file and their own fix; the version is added here, where it is known
        try:
            values = read_weights_only(path)
        except ValueError as err:
            raise ValueError(f"The model saved by piano {saved_version} cannot be loaded: {err}") from err
        # Only rebuilding the model from its saved state may fail here: any failure means the file does not fit this
        # version
        try:
            model_state = _model_state_from_saved_state(values)
            attributes = {name: values[key] for key, name in self._saved_attributes.items()}
        except SAVED_STATE_ERRORS as err:
            raise ValueError(f"{path} was saved by piano {saved_version}, and this version ({__version__}) cannot load "
                             f"it ({type(err).__name__}: {err}). {RETRAIN_FIX}") from err
        self._model_state = model_state
        for name, value in attributes.items():
            setattr(self, name, value)

    def _use_cpu_memory_mode_without_gpu(self):
        """
        Use the CPU fallback of a GPU memory_mode setting when this machine has no CUDA GPU.

        The setting is the training memory mode the model was saved with (see piano.core.devices). The change is silent:
        train() picks the device memory mode for its accelerator, as after construction, so the fallback is not the
        user's concern.
        """
        memory_mode = self._model_state.config.data.memory_mode
        if not torch.cuda.is_available() and has_cpu_fallback(memory_mode):
            self._model_state.config = self._model_state.config.replace(memory_mode=cpu_fallback(memory_mode))

    def _fall_back_requested_memory_mode_on_cpu(self, device, warning):
        """
        Switch a requested GPU memory mode to its CPU fallback, with the warning given, when load() or load_weights()
        puts the model on the CPU.

        The device is the CPU with load(accelerator='cpu') or load_weights(accelerator='cpu'), which later train() calls
        keep, or without a CUDA GPU. A GPU memory mode cannot hold the data there, and train(accelerator='cpu') would
        raise for it with a fix (the constructor's memory_mode) that a loaded model cannot take. After
        load_weights(accelerator='cpu'), the switch spares the user that error on the next train() call.

        :param warning: The warning's text, with {memory_mode} and {fallback_memory_mode} to fill in.
        """
        requested = self._requested_memory_mode
        if torch.device(device).type == 'cpu' and has_cpu_fallback(requested):
            self._requested_memory_mode = cpu_fallback(requested)
            warn(warning.format(memory_mode=requested, fallback_memory_mode=self._requested_memory_mode))

    @classmethod
    def _check_saved_class(cls, saved_class, dir_path):
        """Raise a ValueError if the folder dir_path holds a model of another class, naming the class to load it."""
        if saved_class != cls.__name__:
            raise ValueError(f"{dir_path} holds a piano.model.{saved_class} model, not a piano.model.{cls.__name__}: "
                             f"load it with piano.model.{saved_class}.load")

    def _read_saved_adata(self, dir_path, prefix):
        """The AnnData of the save with prefix in dir_path, read backed for a model in memory_mode 'backed'."""
        path = _files.get_save_path(dir_path, prefix, 'adata')
        return ad.read_h5ad(path, backed='r' if self._model_state.config.data.memory_mode == 'backed' else None)

    def _set_adata(self, adata):
        """
        Set adata as the model's AnnData and as its training data.

        adata is an AnnData, a list of them, or None. Its genes must be the model's, in the same order, and it must pass
        the checks for a trained model. Nothing is written into it. train()'s default max_epochs then follows the
        class's default for adata's cells, as for a model built on them.
        """
        self._adata = adata
        if adata is None:
            return
        adatas = checked_adata_list(adata)
        config, var_names = self._model_state.config, pd.Index(self._model_state.encodings.var_names)
        for index, one_adata in enumerate(adatas):
            check_same_genes_as_model(one_adata, var_names, index)
        check_adatas_for_trained_model(adatas, config, var_names)
        self._training_data = self._build_training_data(adatas, config)
        n_cells = sum(one.n_obs for one in adatas)
        self._training_defaults = _optional_training_defaults(config.model, self._default_max_epochs(n_cells),
                                                              self._plan_kwargs_settings)

    @staticmethod
    def _default_max_epochs(n_cells):
        """Return train()'s default max_epochs for n_cells training cells."""
        raise NotImplementedError

    @property
    def adata(self):
        """The AnnData (or list of AnnDatas) the model was built with, as given."""
        return self._adata

    @property
    def settings(self):
        """
        The model's settings by their field names in piano's settings object, read-only, as saves store them.

        The view is a flat mapping such as {'latent_size': 32, 'distribution': 'nb', 'max_epochs': 50, 'lr': 0.0002,
        ...}. Arguments that scvi-tools names otherwise show under their field names: n_latent as latent_size,
        gene_likelihood as distribution, plan_kwargs' max_kl_weight, min_kl_weight and n_epochs_kl_warmup as
        max_kld_weight, min_kld_weight and n_annealing_epochs, and early_stopping_patience and early_stopping_min_delta
        as patience and min_delta. Only the settings the class takes are shown, and no output settings such as
        checkpoint_dir. PIANO holds its batch_key as the first categorical covariate key: its view shows the batch first
        in categorical_covariate_keys and has no batch_key entry. The values are as resolved (e.g. random_seed=None
        shows the seed used, memory_mode=None the memory mode). The training settings are those of the last train()
        call, or before training train()'s defaults. Writing raises a TypeError; dict(model.settings) gives a copy.
        """
        return types.MappingProxyType(self._settings_view())

    def _settings_view(self):
        """Return the model's settings that the class takes, by their field names, in a new dict."""
        values = self._model_state.config.as_dict()
        return {name: value for group in GROUPS if group != 'output' for name, value in values[group].items()
                if name not in SETTINGS_NO_CLASS_TAKES and name not in self._settings_not_taken}

    @property
    def var_names(self):
        """
        The model's genes (those it was built with), in their order, as a query must hold them: a new pandas Index at
        each read.
        """
        return pd.Index(self._model_state.encodings.var_names)

    @property
    def module(self):
        """
        The model's torch network (a torch.nn.Module, scvi-tools' name), on the model's device: the live network that
        train() trains and inference uses, not a copy. Its state_dict() can be saved with torch.save. It may be left in
        training mode: call its eval() before using it directly for inference.
        """
        return self._model_state.network

    @property
    def best_epoch(self):
        """
        The best epoch of the last train() call that finished, counted from 1 within that call; None before training.

        PIANO's final weights are this epoch's, the one with the lowest monitored training loss
        (early_stopping_monitor). SCVI keeps the last epoch's weights; its best epoch, the one with the lowest
        validation ELBO, is the epoch saved to model_best.pt, and is scored only with checkpoint_epochs (None without).
        SCVI's is None also when no epoch's validation ELBO was finite. Saves keep it.
        """
        return self._model_state.best_epoch

    @property
    def is_trained(self):
        """Return True if the model holds trained weights, from train(), load_weights() or load() of a trained model."""
        return self._model_state.is_trained

    @property
    def device(self):
        """The device of the model's weights (the CPU until train(), load(), or load_weights() moves them)."""
        return self._model_state.network.device

    @property
    def train_indices(self):
        """Rows of the training cells of the last train() (None before training)."""
        return self._model_state.train_indices

    @property
    def validation_indices(self):
        """Rows of the validation cells of the last train() (None before training)."""
        return self._model_state.validation_indices

    @property
    def history(self):
        """
        Each epoch's metrics over all train() calls, as scvi-tools' history: a dict of one-column DataFrames (float64)
        indexed by epoch (counted on over later calls), named as the metric; None before training, and always for
        piano.model.PIANO, whose training keeps no per-epoch metrics.
        """
        if self._history is None:
            return None
        return {name: pd.DataFrame({name: np.asarray(values, dtype=np.float64)},
                                   index=pd.Index(range(len(values)), name='epoch'))
                for name, values in self._history.items()}
