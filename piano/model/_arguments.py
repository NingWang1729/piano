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

Translate the arguments shared by PIANO and SCVI into configuration fields.

Validate values under the names the caller used. Keep the original constructor
arguments for save() and resolve aliases separately for the model configuration.
"""

import dataclasses
import functools
import numbers

from piano._warnings import warn
from piano.core.config import (
    DATA_CANONICAL_RULES, GROUPS, WARMED_UP_WEIGHTS, falling_weight_texts, implementation_name,
    shown_weight, validate_bool, validate_setting,
)
from piano.core.defaults import DEFAULTS_BY_IMPLEMENTATION, MAX_ADV_WEIGHT, MIN_ADV_WEIGHT, MIN_KLD_WEIGHT, SHUFFLE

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
    'exact': False, 'parameterization': 'ksi-psi', 'dispersion': 'gene-batch', 'shuffle': SHUFFLE,
    'min_kld_weight': MIN_KLD_WEIGHT,
}

def get_init_args(arguments):
    """
    Return the original constructor arguments for save(), including defaults and excluding adata.
    """
    # __class__ is in a method's locals() when it calls super()
    return {name: value for name, value in arguments.items() if name not in ('self', 'adata', '__class__')}

def _check_one_name_per_setting(given, aliases):
    """
    Raise a TypeError for a setting of given ({name: value}) given by both its field name and its alias in aliases
    ({alias: field name}), naming the fix.
    """
    for alias, name in aliases.items():
        if alias in given and name in given:
            raise TypeError(f"pass {name} or its alias {alias}, not both")

def by_field_name(given, aliases):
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

def settings_from_constructor_arguments(arguments, defaults):
    """
    Return the constructor arguments {name: value} as settings, by field name.

    A setting given by neither name (_given_constructor_arguments) takes its default from defaults.

    :raises TypeError: for a setting given by both names.
    """
    return {**defaults, **by_field_name(_given_constructor_arguments(arguments), CONSTRUCTOR_ALIASES)}

def validate_constructor_arguments(arguments):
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

def with_canonical_covariate_keys(arguments):
    """
    Return the constructor arguments with each covariate key argument as the tuple of its keys.

    The arguments have been validated. A pandas Index or numpy array of keys thus becomes a tuple before anything reads
    its truth value, and None an empty tuple. Other arguments are kept.
    """
    return {name: DATA_CANONICAL_RULES[name](name, value) if name in DATA_CANONICAL_RULES else value
            for name, value in arguments.items()}

def warn_minimum_weights_above_maximum(training, plan_kwargs):
    """
    Warn about falling weights after all training checks pass. Use the argument names
    the caller supplied and mark values that came from defaults.
    """
    keys = () if plan_kwargs is None else plan_kwargs
    typed = {PLAN_KWARGS_ALIASES.get(key, key): key for key in keys}
    defaulted = {setting for pair in WARMED_UP_WEIGHTS for setting in pair if setting not in typed}
    shown = functools.partial(shown_weight, marked=defaulted, mark='the default', shown_names=typed)
    for text in falling_weight_texts(training, typed, shown):
        warn(text)

def settings_for_build_config(model_settings):
    """
    Return a value for every setting build_config needs, for a model built with model_settings.

    A setting takes its value from model_settings first, then from UNEXPOSED_SETTING_DEFAULTS. A setting found in
    neither is None. Settings whose field has a default keep that default.
    """
    # build_config reads some settings by name, and every field without a default needs a value
    names = [field.name for group in GROUPS.values() for field in dataclasses.fields(group)
             if field.default is dataclasses.MISSING]
    return {**dict.fromkeys(names), **UNEXPOSED_SETTING_DEFAULTS, **model_settings}

def optional_training_defaults(model_config, max_epochs, plan_kwargs_settings):
    """
    Return train()'s defaults for the settings it takes only optionally.

    These are max_epochs, the settings of plan_kwargs and those of the trainer keywords, and drop_last.
    Each call starts from these defaults, so settings given to one call never carry into the next.
    max_epochs follows the number of cells for SCVI, including when attaching data after load().
    """
    mode_defaults = DEFAULTS_BY_IMPLEMENTATION[implementation_name(model_config)]
    defaults = {
        'min_kld_weight': MIN_KLD_WEIGHT, 'min_adv_weight': MIN_ADV_WEIGHT, 'max_adv_weight': MAX_ADV_WEIGHT,
        **mode_defaults,
    }
    names = (*plan_kwargs_settings, *TRAINER_KWARGS_ALIASES.values(), 'drop_last')
    return {'max_epochs': max_epochs, **{name: defaults[name] for name in names}}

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

def validate_known_trainer_keywords(trainer_kwargs):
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

def validate_datasplitter_kwargs(datasplitter_kwargs):
    """
    Raise unless datasplitter_kwargs is None or a dict without keys, since piano's own data splitter takes none.

    A value that is no dict raises a ValueError, and a dict with a key raises NotImplementedError, as unknown
    plan_kwargs keys do.
    """
    _check_dict_or_none('datasplitter_kwargs', datasplitter_kwargs, "leave it out")
    if datasplitter_kwargs is not None:
        _check_known_keys('datasplitter_kwargs', datasplitter_kwargs, ())

def validate_plan_kwargs_is_dict(plan_kwargs):
    """Raise a ValueError unless plan_kwargs is None or a dict."""
    _check_dict_or_none('plan_kwargs', plan_kwargs, "give a dict such as {'lr': 1e-3}")

def validate_unsupported_arguments_at_default(arguments):
    """
    Raise NotImplementedError if a scvi-tools argument that piano does not support yet differs from its default.

    arguments maps each argument's name to its (value, default). The error names the first one that differs.
    """
    for name, (value, default) in arguments.items():
        if not _is_default(value, default):
            raise NotImplementedError(f"{name} is not supported by piano's model classes yet: leave it at {default!r}")

def validate_arguments_not_none(arguments):
    """
    Raise a ValueError naming the first of train()'s arguments that is None.

    These arguments take no None: leaving one out gives its default.
    """
    for name, value in arguments.items():
        if value is None:
            raise ValueError(f"{name}=None is not a value: give a value, or leave {name} out for its default")

def plan_settings(plan_kwargs, settings):
    """
    Return the settings that plan_kwargs set, by field name.

    :raises NotImplementedError: for keys the class's plan_kwargs does not take, and for a key given as None.
    :raises TypeError: for a setting given by both its field name and its alias.
    """
    # None: no keys (train() has refused other values that are no dict)
    if plan_kwargs is None:
        return {}
    _check_known_keys('plan_kwargs', plan_kwargs, (*settings, *PLAN_KWARGS_ALIASES))
    for key, value in plan_kwargs.items():
        # scvi-tools takes None for some keys (e.g. n_epochs_kl_warmup), which have no setting here
        if value is None:
            raise NotImplementedError(f"plan_kwargs {key!r}=None is not supported yet: give a number")
    return by_field_name(plan_kwargs, PLAN_KWARGS_ALIASES)

def validate_loader_arguments(shuffle, drop_last):
    """Raise a ValueError unless shuffle is a bool and drop_last is a bool or None (the mode's default)."""
    validate_bool('shuffle', shuffle)
    validate_bool('drop_last', drop_last, allow_none=True)

def validate_progress_settings_agree(show_minibatch_progress, show_training_output):
    """
    Raise if the minibatch progress bar is asked for while enable_progress_bar (show_training_output) turns off all
    training output: both are explicit requests (the bar is off by default), and one cannot be honored without
    dropping the other.
    """
    if show_minibatch_progress and not show_training_output:
        raise ValueError("show_minibatch_progress=True shows a progress bar, but enable_progress_bar=False turns "
                         "off all training output: leave enable_progress_bar at True to see the bar, or "
                         "show_minibatch_progress at False for no output")

def validate_checkpoint_epochs_have_dir(checkpoint_dir, checkpoint_epochs):
    """Raise if checkpoint_epochs is given without checkpoint_dir, as no files are written without it."""
    if checkpoint_epochs is not None and checkpoint_dir is None:
        raise ValueError("checkpoint_epochs saves weights to files, which need a folder: give checkpoint_dir, or "
                         "leave checkpoint_epochs=None")

def validate_train_arguments(max_epochs, batch_size, early_stopping, plan_kwargs, early_stopping_settings,
                              trainer_kwargs, checkpoint_dir):
    """
    Raise for the first of train()'s arguments whose value its setting cannot take.

    The error names the argument as the user typed it, by its field name or its alias, such as a plan_kwargs key
    (n_epochs_kl_warmup) or a trainer keyword (early_stopping_patience). max_epochs=None, the class's default, is
    not checked here, nor are patience and min_delta left as None (early_stopping_settings holds those given).
    """
    # (name as typed, setting, value) of each argument that sets a setting
    arguments = [('batch_size', 'batch_size', batch_size), ('early_stopping', 'early_stopping', early_stopping),
                 ('checkpoint_dir', 'outdir', checkpoint_dir)]
    if max_epochs is not None:
        arguments.append(('max_epochs', 'max_epochs', max_epochs))
    arguments += [(key, PLAN_KWARGS_ALIASES.get(key, key), value)
                  for key, value in ({} if plan_kwargs is None else plan_kwargs).items()]
    arguments += [(name, name, value) for name, value in early_stopping_settings.items()]
    arguments += [(key, TRAINER_KWARGS_ALIASES[key], value) for key, value in trainer_kwargs.items()
                  if key in TRAINER_KWARGS_ALIASES]
    for name, setting, value in arguments:
        validate_setting(setting, value, name)
