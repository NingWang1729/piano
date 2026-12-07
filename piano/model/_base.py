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

The plumbing shared by the model classes of piano.model: each wraps a Composer of its mode, built at construction, and
maps scvi-tools' train() and get_latent_representation() arguments onto it.
"""

import contextlib
import inspect
import io
import numbers
import os
import random
import re
import sys
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import torch

from piano import __version__
from piano._settings import settings
from piano.model import _files
from piano.utils.composer import CPU_FALLBACK_MEMORY_MODES, LOAD_MEMORY_MODE_FALLBACK_WARNING, Composer

# scvi-tools' training plan keywords (train(plan_kwargs=...)) that the model classes take, and the Composer setting
# each sets
PLAN_KWARGS_SETTINGS = {
    'lr': 'lr', 'weight_decay': 'weight_decay', 'n_epochs_kl_warmup': 'n_annealing_epochs',
    'max_kl_weight': 'max_kld_weight', 'min_kl_weight': 'min_kld_weight',
}
# scvi-tools' trainer keywords (train(**trainer_kwargs)) that set a Composer setting
TRAINER_KWARGS_SETTINGS = {'early_stopping_patience': 'patience', 'early_stopping_min_delta': 'min_delta'}
# The Composer's training settings that train() sets on every call, from its arguments or the defaults at construction
TRAINING_SETTINGS = (
    'max_epochs', 'batch_size', 'lr', 'weight_decay', 'min_kld_weight', 'max_kld_weight', 'n_annealing_epochs',
    'early_stopping', 'patience', 'min_delta',
)
# The Composer's private output settings that the model classes set on their Composer to control training output (the
# folder training files go to, and the minibatch progress bar), with the values the model classes give it when they
# build or load it (training files go in checkpoint_dir itself; no bar, as train()'s default show_minibatch_progress,
# which train() sets each call). The Composer class holds the defaults, which a saved Composer pickle keeps, so that
# Composer.load on it gives a plain Composer. The file of the epoch lines is set only during train()
# (_write_epoch_lines_to)
MODEL_CLASS_OUTPUT_SETTINGS = {'_checkpoint_subfolder': None, '_show_progress_bar': False}
# The batch size the model classes build their Composer with, a placeholder: the constructor takes no batch size. Right
# after creation the constructor replaces it with the class's default train() batch size (unchecked, so construction
# works on fewer cells), which an untrained save's pickle keeps, and train() always sets its own, which
# configure_training checks then. It must be 1: the Composer's creation check that an epoch has minibatches divides the
# cell count by it (0 would divide by zero, and a negative size would make the check meaningless), and 1, the smallest
# valid size, gives any non-empty dataset a minibatch, so the check always passes
PLACEHOLDER_BATCH_SIZE = 1


@contextlib.contextmanager
def _discard_composer_prints():
    """
    Discard what is printed to stdout inside the with block: the Composer's progress notes, which the model classes keep
    quiet (their epoch lines go to the stdout of the train() call, taken before this block; see _write_epoch_lines_to).
    Warnings are not printed, so they still show.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@contextlib.contextmanager
def _write_epoch_lines_to(composer, file):
    """
    Have composer write the model classes' line of each epoch to file (None: no lines) inside the with block. On exit,
    also on an exception, the setting is removed from the instance, so the Composer class's default (None) shows again
    and a file never reaches a pickle or save().
    """
    composer._epoch_line_file = file
    try:
        yield
    finally:
        composer.__dict__.pop('_epoch_line_file', None)


@contextlib.contextmanager
def _keep_global_random_state(cuda_devices=()):
    """
    Restore the global random generators on exit as they were on entry: Python's random, numpy's legacy generator,
    torch's CPU generator and those of cuda_devices. The Composer reseeds them (every CUDA device's too) from the
    model's seed when it is created and when training starts, which must not reach the caller.
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(cuda_devices)):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _cuda_devices_to_restore(uses_cuda):
    """
    Every CUDA device, if the call uses CUDA or CUDA is initialized already; else none, so that CUDA is not initialized
    just to read its generators (the Composer's seeding of CUDA is then queued by torch for when CUDA starts).
    """
    return range(torch.cuda.device_count()) if uses_cuda or torch.cuda.is_initialized() else ()


# The Composer's warning for latents of an untrained model, which the model classes leave out: their latents before
# training are documented
UNTRAINED_MODEL_WARNING = "This Composer's model was neither trained nor loaded"


@contextlib.contextmanager
def _quiet_inference():
    """
    Run the Composer's inference (latents, counterfactuals) without its printed notes and without its untrained-model
    warning (UNTRAINED_MODEL_WARNING); other warnings still show.
    """
    with _discard_composer_prints(), warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=UNTRAINED_MODEL_WARNING)
        yield


def _set_model_class_output_settings(composer):
    """Set the model classes' output settings (MODEL_CLASS_OUTPUT_SETTINGS) on composer."""
    for name, value in MODEL_CLASS_OUTPUT_SETTINGS.items():
        setattr(composer, name, value)


@contextlib.contextmanager
def _use_composer_default_output_settings(composer):
    """
    Give composer the Composer class's defaults of the model classes' output settings (MODEL_CLASS_OUTPUT_SETTINGS)
    inside the with block, and its own values back on exit, also on an exception.
    """
    own_values = {name: composer.__dict__.pop(name) for name in MODEL_CLASS_OUTPUT_SETTINGS
                  if name in composer.__dict__}
    try:
        yield
    finally:
        composer.__dict__.update(own_values)


def _is_accepted(value, accepted_values):
    """
    Return True if value is one of accepted_values (None, bools or numbers): by identity, or equal as numbers, so that
    other types (e.g. arrays) are never compared with ==.
    """
    return any(value is accepted or (isinstance(value, numbers.Number) and isinstance(accepted, numbers.Number)
                                     and value == accepted) for accepted in accepted_values)


def _is_integer(value):
    """Return True for an integer that is not a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _get_gpu_index(devices):
    """
    Return the GPU index that devices names ([i]), or None for one device of the accelerator's choosing ('auto' or 1, a
    number of devices as in scvi-tools). Several devices (an integer above 1, -1 for all, or a longer list) raise
    NotImplementedError; other values, 0 among them, a ValueError.
    """
    if (isinstance(devices, str) and devices == 'auto') or (_is_integer(devices) and devices == 1):
        return None
    asks_for_several = _is_integer(devices) and (devices > 1 or devices == -1)
    lists_several = isinstance(devices, (list, tuple)) and len(devices) > 1
    if asks_for_several or lists_several:
        raise NotImplementedError(f"devices={devices!r} asks for several devices: training on one device only is "
                                  "supported yet: use devices='auto', 1 or a list of one GPU index such as [0]")
    if isinstance(devices, (list, tuple)) and len(devices) == 1 and _is_integer(devices[0]) and devices[0] >= 0:
        return int(devices[0])
    raise ValueError(f"devices must be 'auto', 1 (a number of devices, as in scvi-tools) or a list of one GPU index "
                     f"such as [0], not {devices!r}")


def _get_load_gpu_index(device):
    """
    Return the GPU index that load()'s device names (a non-negative int, or a str of digits, as in scvi-tools), or None
    for 'auto'; other values raise a ValueError.
    """
    if isinstance(device, str) and device == 'auto':
        return None
    if isinstance(device, str) and device.isdigit():
        return int(device)
    if _is_integer(device) and device >= 0:
        return int(device)
    raise ValueError(f"device must be 'auto' or a GPU index such as 0, not {device!r}")


def _get_device(accelerator, gpu_index, argument, value, index_format, cpu_values):
    """
    Return the device ('cpu' or 'cuda:<index>') for accelerator and gpu_index (None: the current GPU), which the
    argument (train()'s devices or load()'s device) named with value; index_format writes a GPU index as that argument
    takes it (e.g. '[{}]' for devices), and cpu_values are its values for the CPU (e.g. "devices='auto' or 1").
    """
    if _get_device_type(accelerator) == 'cpu':
        if gpu_index is not None:
            raise ValueError(f"{argument}={value!r} names a GPU, but the accelerator is the CPU: use {cpu_values}")
        return 'cpu'
    if gpu_index is None:
        return f'cuda:{torch.cuda.current_device()}'
    gpu_count = torch.cuda.device_count()
    if gpu_index >= gpu_count:
        # Name the valid indices: just the first on a one-GPU machine, else the range
        first, last = index_format.format(0), index_format.format(gpu_count - 1)
        valid = first if gpu_count == 1 else f'{first} to {last}'
        raise ValueError(f"{argument}={value!r} names GPU {gpu_index}, but this machine has {gpu_count} CUDA "
                         f"GPU{'s' if gpu_count > 1 else ''}: use {argument}={valid}, or {argument}='auto'")
    return f'cuda:{gpu_index}'


def _get_device_type(accelerator):
    """
    Return the device type ('cuda' or 'cpu') for accelerator: 'auto' takes a CUDA GPU if there is one, else the CPU with
    a warning; 'gpu' or 'cuda' without a CUDA GPU raise a ValueError; scvi-tools' other accelerators
    NotImplementedError.
    """
    if accelerator in ('gpu', 'cuda'):
        if not torch.cuda.is_available():
            raise ValueError(f"accelerator={accelerator!r} needs a CUDA GPU, but none is available: use "
                             "accelerator='cpu' (or 'auto')")
        return 'cuda'
    if accelerator == 'cpu':
        return 'cpu'
    if accelerator == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        # stacklevel=4 points the warning at the user's train() or load(): user -> train/load -> _get_device -> this
        warnings.warn("No CUDA GPU is available: using the CPU, which is much slower to train on. Pass "
                      "accelerator='cpu' to use the CPU without this warning", UserWarning, stacklevel=4)
        return 'cpu'
    if isinstance(accelerator, str):
        raise NotImplementedError(f"accelerator={accelerator!r} is not supported yet: use 'auto', 'gpu' or 'cpu'")
    raise ValueError(f"accelerator must be 'auto', 'gpu', 'cuda' or 'cpu', not {accelerator!r}")


class _ComposerModel:
    """
    Base of the model classes: a Composer of the subclass's mode (_mode), built at construction with its model, and the
    scvi-tools-style train(), get_latent_representation() and properties around it. Subclasses give the constructor's
    model keywords; the shared ones (memory_mode, random_seed) and the train() mapping are here.
    """
    # The Composer mode of the subclass
    _mode = None
    # The early_stopping_monitor values the subclass's early stopping can honor (scvi-tools' default first)
    _early_stopping_monitors = ()
    # Whether the mode splits the cells into training and validation cells, so that train() takes a train_size other
    # than None (the Composer's train_size, checked by it)
    _has_validation_split = False
    # The model class's own attributes (those of the Composer are in its pickle) that save() keeps; subclasses add
    # theirs
    _saved_attributes = ('_history', '_memory_mode', '_default_training_settings')

    def __init__(self, adata, memory_mode, random_seed, init_args, **composer_kwargs):
        """
        Build the Composer (no files: outdir=None), fix the genes and covariates and build the model, its weights drawn
        from random_seed, or piano.settings.seed if None. Nothing is written into adata and no data are copied to a
        GPU: the model stays on the CPU until train() moves it. Python's, numpy's and torch's CPU random generators, and
        the CUDA ones once CUDA is in use, are left as they were. init_args are the subclass's constructor arguments
        (_get_init_args), which save() records.
        """
        self._adata = adata
        self._init_args = init_args
        # Each epoch's metrics over all train() calls, {name: [value per epoch]}; None before training
        self._history = None
        # None until train() picks the CPU or GPU memory mode for the accelerator
        self._memory_mode = None if memory_mode is None else Composer._canonical_memory_mode(memory_mode)
        with _discard_composer_prints(), _keep_global_random_state(_cuda_devices_to_restore(uses_cuda=False)):
            self._composer = Composer(
                adata, mode=self._mode, memory_mode=self._memory_mode or self._default_memory_mode(),
                random_seed=settings.seed if random_seed is None else random_seed, outdir=None,
                # A placeholder, so the creation check that an epoch has batches always passes: the batch size is
                # train()'s argument, which configure_training checks then (the constructor has no batch_size to fix)
                batch_size=PLACEHOLDER_BATCH_SIZE, **composer_kwargs,
            )
            # Replace the placeholder with the class's default train() batch size, so that a saved untrained model's
            # Composer pickle trains with it. Set after creation, so the creation checks still see the placeholder
            # (construction works on fewer cells than the default); scVI mode's training/validation split is drawn
            # only when training starts, with train()'s batch size
            self._composer.batch_size = self._get_train_default('batch_size')
            # Settings train() takes when not given (batch_size, here the class default, is always given); max_epochs
            # is the mode's default for these cells (scVI's heuristic counts all cells, as scvi-tools)
            self._default_training_settings = {name: getattr(self._composer, name) for name in TRAINING_SETTINGS}
            _set_model_class_output_settings(self._composer)
            # The model is built and kept on the CPU until train(); set directly, as configure_training(device='cpu')
            # would also check the CPU compiler for a device that may not train
            self._composer.device = 'cpu'
            self._composer.initialize_features()
            self._composer.prepare_model()

    @staticmethod
    def _get_init_args(arguments):
        """
        The constructor arguments that save() records, from the subclass constructor's locals() on entry: all but adata,
        as passed (defaults included), not as resolved.
        """
        # __class__ is in a method's locals() when it calls super()
        return {name: value for name, value in arguments.items() if name not in ('self', 'adata', '__class__')}

    @staticmethod
    def _default_memory_mode():
        """The memory mode the Composer is built with when none is given: 'GPU' with a CUDA GPU, else 'CPU'."""
        return 'GPU' if torch.cuda.is_available() else 'CPU'

    @classmethod
    def _get_train_default(cls, name):
        """The default of train()'s argument name in this class."""
        return inspect.signature(cls.train).parameters[name].default

    def train(self, max_epochs=None, accelerator='auto', devices='auto', train_size=None, validation_size=None,
              shuffle_set_split=True, load_sparse_tensor=False, batch_size=128, early_stopping=False,
              datasplitter_kwargs=None, plan_config=None, plan_kwargs=None, datamodule=None, trainer_config=None,
              checkpoint_dir=None, checkpoint_epochs=None, show_minibatch_progress=False, **trainer_kwargs):
        """
        Train the model, as scvi-tools' train(). Every argument is checked before training starts.

        :param max_epochs: None: the class's default number of epochs for these cells (SCVI: scvi-tools' heuristic, 400
            up to 20,000 cells, then fewer in proportion, counting all cells).
        :param accelerator: 'auto' (a CUDA GPU if there is one, else the CPU with a warning), 'gpu' or 'cuda' (a
            ValueError without a CUDA GPU) or 'cpu'. On the CPU, no GPU memory mode is used: memory_mode=None picks
            'CPU', and an explicit 'GPU' or 'SparseGPU' with accelerator='cpu' raises a ValueError.
        :param devices: 'auto' or 1 (one device, as in scvi-tools: the current GPU), or [i] for GPU i. Several devices
            (an integer above 1, -1, a longer list) raise NotImplementedError; 0 and other values a ValueError.
        :param batch_size: Cells per training minibatch; one that leaves an epoch without minibatches raises a
            ValueError.
        :param early_stopping: Stop early, with early_stopping_patience and early_stopping_min_delta as trainer keywords
            (SCVI: on the validation ELBO, patience 45 and min_delta 0.0 by default; early_stopping_monitor may only be
            'elbo_validation').
        :param train_size: SCVI: None (default: scvi-tools' default split, 90% of the cells for training, with a last
            training minibatch of 1 or 2 cells moved to the validation cells) or a number in (0, 1]: ceil(train_size *
            cells) training cells, the others validate, and no minibatch moves, as scvi-tools with an explicit
            train_size. Booleans and other values raise a ValueError, as do a last training minibatch of 1 cell and,
            with early_stopping or checkpoint_epochs, a split without validation cells. Each call splits by its own
            argument, so a loaded model's train() splits by this call's train_size, not the saved one. PIANO: only None.
        :param plan_kwargs: lr, weight_decay, n_epochs_kl_warmup, max_kl_weight and min_kl_weight; other keys raise
            NotImplementedError.
        :param checkpoint_dir: PIANO extension: a folder for the weights of the last epoch (model_last.pt), the final
            model (model_checkpoint.pt), the genes (var_names.csv) and those of checkpoint_epochs (model_epochs=N.pt and
            model_best.pt). None (default): no files at all.
        :param checkpoint_epochs: PIANO extension: numbers of trained epochs after which to save the weights; needs
            checkpoint_dir.
        :param show_minibatch_progress: PIANO extension: True shows a progress bar over each epoch's minibatches, on
            stderr, labeled "Epoch n/N" as the epoch lines; False (default) shows none. True with
            enable_progress_bar=False raises a ValueError, as does a value that is not a bool.
        :param trainer_kwargs: enable_progress_bar (default True: training output, one line per epoch on stdout, e.g.
            "Epoch 3/400: Loss: ..., Reconstruction: ..., KL: ..., KLD weight: ..., Time: 0.4 s"; False: no training
            output at all) and the early stopping keywords above; others raise NotImplementedError. scvi-tools'
            train_size, validation_size, shuffle_set_split, load_sparse_tensor, datasplitter_kwargs, plan_config,
            datamodule and trainer_config raise NotImplementedError unless left at their defaults (train_size: see
            above).

        Each call trains the model for more epochs, starting from the current weights, which carry over, but with a
        fresh optimizer (its Adam or AdamW state reset) and the KL warm-up restarted from epoch 0 of that call, as
        scvi-tools' train() does; a second call's epochs are appended to history. It reuses the first call's training
        data, so it trains in that call's memory mode: with memory_mode=None or a GPU memory mode, that means the first
        call's accelerator (another device of it is fine). Training randomness comes from the model's seed of
        construction, so changing piano.settings.seed or building other models afterwards does not change it. Python's,
        numpy's and torch's CPU random generators, and the CUDA ones once CUDA is in use, are left as they were. Every
        call starts from that seed's random state again (unlike scvi-tools, whose second call goes on drawing from its
        generators), so a second call is not bit-identical to scvi-tools' even with exact=True.
        On a loaded model, train() trains it for more epochs, starting from its saved weights, on the AnnData given to
        load() (or the saved one; without either, train() raises a ValueError; so do labels of a categorical covariate
        it was not trained on). A save holds no training data, so the first train() after load() may use any
        accelerator, which later calls must then keep.
        Each epoch's line shows "Epoch n/N", n counted from 1 within this call and N = max_epochs (lines that end before
        N mean early stopping), the epoch's losses (SCVI: the training loss, its reconstruction and KL parts, and the
        validation ELBO on epochs that score it, i.e. with early_stopping or checkpoint_epochs; PIANO: the Composer's
        total, ELBO, reconstruction (Nll), KL (Kld), adversary (Adv) and unweighted (Ref) losses), the KL weight (PIANO:
        and the adversary weight) and the epoch's wall-clock time in seconds, which includes compilation in the first
        epoch and validation. Lines are flushed as they are written; the Composer's other notes are not shown.
        """
        self._check_has_adata('train', 'load it with load(dir_path, adata=...)')
        # A mode without a validation split takes only None; a mode with one checks train_size in configure_training
        unsupported = {} if self._has_validation_split else {'train_size': (train_size, (None,))}
        self._check_unsupported_train_arguments({
            **unsupported, 'validation_size': (validation_size, (None,)),
            'shuffle_set_split': (shuffle_set_split, (True,)), 'load_sparse_tensor': (load_sparse_tensor, (False,)),
            'datasplitter_kwargs': (datasplitter_kwargs, (None,)), 'plan_config': (plan_config, (None,)),
            'datamodule': (datamodule, (None,)), 'trainer_config': (trainer_config, (None,)),
        })
        show_training_output = trainer_kwargs.pop('enable_progress_bar', True)
        self._check_is_bool('show_minibatch_progress', show_minibatch_progress)
        self._check_progress_settings_agree(show_minibatch_progress, show_training_output)
        training_settings = {
            **self._default_training_settings, 'batch_size': batch_size, 'early_stopping': early_stopping,
            **self._get_plan_settings(plan_kwargs), **self._get_trainer_settings(trainer_kwargs),
        }
        if max_epochs is not None:
            training_settings['max_epochs'] = max_epochs
        # Every call, None included, so each call splits by its own train_size
        if self._has_validation_split:
            training_settings['train_size'] = train_size
        self._check_checkpoint_epochs_have_dir(checkpoint_dir, checkpoint_epochs)
        device = _get_device(accelerator, _get_gpu_index(devices), 'devices', devices, '[{}]', "devices='auto' or 1")
        memory_mode = self._get_training_memory_mode(accelerator, device)
        self._check_training_memory_mode_unchanged(memory_mode)
        # Cheap, and needed after load(), whose AnnData may hold labels the model was not trained on
        self._composer._check_training_labels()

        # The Composer re-runs its creation checks on these settings and raises before changing anything
        self._composer.configure_training(
            **training_settings, device=device, memory_mode=memory_mode, outdir=checkpoint_dir,
            checkpoint_epochs=checkpoint_epochs,
        )
        self._composer._show_progress_bar = show_minibatch_progress
        # The caller's stdout, taken before _discard_composer_prints replaces it, so the lines reach Jupyter or a log
        epoch_line_file = sys.stdout if show_training_output else None
        cuda_devices = _cuda_devices_to_restore(uses_cuda=torch.device(device).type == 'cuda')
        with (_write_epoch_lines_to(self._composer, epoch_line_file), _discard_composer_prints(),
              _keep_global_random_state(cuda_devices)):
            if not self._composer.prepared_data:
                self._composer.prepare_data()
            self._composer.train()
        self._record_history()

    def _check_training_memory_mode_unchanged(self, memory_mode):
        """
        Raise if an earlier train() built the training data in another memory mode than this call's accelerator needs
        (the data are built once and reused; another device alone is fine, as training moves each batch to it).
        """
        composer = self._composer
        if composer._has_training_dataset() and memory_mode != composer.memory_mode:
            raise ValueError(
                f"An earlier train() call built the training data in memory_mode={composer.memory_mode!r}, which later "
                f"calls reuse, so this call cannot train in memory_mode={memory_mode!r}: train on the same accelerator "
                "as the first train() call, or build a new model"
            )

    def _record_history(self):
        """
        Append the epochs of the train() call that just ended (the Composer's history, which restarts at every call) to
        the model's history, as scvi-tools appends later calls' epochs: the metrics are those of the first call, so a
        later call adds rows to them only, and metrics first appearing in a later call (e.g. the validation metrics of
        early stopping) are dropped, as in scvi-tools. A mode whose training keeps no per-epoch metrics (PIANO mode: the
        Composer's history stays None) leaves history None.
        """
        if self._composer.history is None:
            return
        if self._history is None:
            self._history = {name: list(values) for name, values in self._composer.history.items()}
            return
        for name, values in self._history.items():
            values.extend(self._composer.history.get(name, []))

    @staticmethod
    def _check_unsupported_train_arguments(arguments):
        """Raise NotImplementedError naming the first argument (name: (value, accepted values)) with another value."""
        for name, (value, accepted_values) in arguments.items():
            if not _is_accepted(value, accepted_values):
                accepted = ' or '.join(repr(accepted) for accepted in accepted_values)
                raise NotImplementedError(f"{name} is not supported by piano's model classes yet: leave it at "
                                          f"{accepted}")

    @staticmethod
    def _get_plan_settings(plan_kwargs):
        """
        The Composer settings that plan_kwargs set (PLAN_KWARGS_SETTINGS), raising NotImplementedError for other keys.
        """
        plan_kwargs = plan_kwargs or {}
        for key, value in plan_kwargs.items():
            if key not in PLAN_KWARGS_SETTINGS:
                raise NotImplementedError(f"plan_kwargs {key!r} is not supported yet: the supported keys are "
                                          f"{', '.join(PLAN_KWARGS_SETTINGS)}")
            # scvi-tools takes None for some keys (e.g. n_epochs_kl_warmup), which the Composer has no setting for
            if value is None:
                raise NotImplementedError(f"plan_kwargs {key!r}=None is not supported yet: give a number")
        return {PLAN_KWARGS_SETTINGS[key]: value for key, value in plan_kwargs.items()}

    def _get_trainer_settings(self, trainer_kwargs):
        """
        The Composer settings that trainer_kwargs set (TRAINER_KWARGS_SETTINGS), raising NotImplementedError for other
        keys and for an early_stopping_monitor the mode's early stopping cannot honor.
        """
        for key, value in trainer_kwargs.items():
            if key == 'early_stopping_monitor':
                if value not in self._early_stopping_monitors:
                    raise NotImplementedError(f"early_stopping_monitor={value!r} is not supported: early stopping "
                                              f"monitors {self._early_stopping_monitors[0]!r}")
            elif key not in TRAINER_KWARGS_SETTINGS:
                raise NotImplementedError(f"The trainer keyword {key!r} is not supported yet: the supported ones are "
                                          "enable_progress_bar, early_stopping_monitor, "
                                          f"{', '.join(TRAINER_KWARGS_SETTINGS)}")
        return {TRAINER_KWARGS_SETTINGS[key]: value for key, value in trainer_kwargs.items()
                if key in TRAINER_KWARGS_SETTINGS}

    @staticmethod
    def _check_is_bool(name, value):
        """Raise if the argument name is not a bool (e.g. the string 'False', which would count as true)."""
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be True or False, not {value!r}")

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

    def _get_training_memory_mode(self, accelerator, device):
        """
        The memory mode to train in on device: the one given at construction, or None's default ('GPU' on a GPU, 'CPU'
        on the CPU). On the CPU a GPU memory mode raises with accelerator='cpu'; with 'auto' it fell back to the CPU one
        (with a warning) when the Composer was built.
        """
        if torch.device(device).type == 'cuda':
            return self._memory_mode or 'GPU'
        if self._memory_mode is None:
            return 'CPU'
        if self._memory_mode in CPU_FALLBACK_MEMORY_MODES:
            fallback = CPU_FALLBACK_MEMORY_MODES[self._memory_mode]
            if accelerator == 'cpu':
                raise ValueError(f"memory_mode={self._memory_mode!r} holds the data on a GPU, but accelerator='cpu': "
                                 f"pass memory_mode={fallback!r} (or None) to the constructor, or train on a GPU")
            return fallback
        return self._memory_mode

    def get_latent_representation(self, adata=None, indices=None, give_mean=True, batch_size=None, return_dist=False,
                                  dataloader=None):
        """
        Latent representation (a float32 array, one row per cell) of the training cells (adata=None; several AnnDatas
        concatenated in the order given) or of adata, which needs the model's genes and covariate columns. Works before
        training too, from the initial weights, without a warning (scvi-tools refuses an untrained model).

        :param indices: Rows to return, in the order given (into the concatenated rows for several AnnDatas).
        :param give_mean: True: each cell's posterior mean; False: one draw from each cell's posterior (from torch's
            global generator), which differs from call to call.
        :param batch_size: Cells per minibatch; None: the Composer's default (SCVI: 128 with exact=True, as scvi-tools,
            else 4096).
        :param return_dist: Only False (the posterior's parameters are not returned yet).
        :param dataloader: Only None.
        """
        if return_dist:
            raise NotImplementedError("return_dist=True is not supported yet: leave return_dist=False")
        if dataloader is not None:
            raise NotImplementedError("dataloader is not supported: pass adata (and indices) instead")
        if adata is None:
            self._check_has_adata('get the latent representation of its cells',
                                  'pass adata, or load the model with load(dir_path, adata=...)')
        with _quiet_inference():
            latent = self._composer.get_latent_representation(adata, batch_size=batch_size,
                                                              mc_samples=0 if give_mean else 1)
        # All cells go through the model and indices select rows afterwards (possible optimization: embed only those)
        return latent if indices is None else latent[np.asarray(indices)]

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
        """
        prefix = prefix or ''
        _files.check_prefix(prefix)
        if save_anndata:
            self._check_can_save_anndata()
        dir_path = os.path.abspath(os.fspath(dir_path))
        _files.check_is_not_a_file(dir_path)
        names = _files.get_save_file_names(prefix, save_anndata)
        earlier_names = _files.get_saved_file_names(dir_path, prefix)
        replaced_names = earlier_names if overwrite else []
        blocking_names = _files.get_blocking_file_names(dir_path, names, replaced_names)
        if blocking_names:
            # overwrite=True would save in place only if every blocking file is an earlier save's
            overwrite_would_replace = (not overwrite and
                                       not _files.get_blocking_file_names(dir_path, names, earlier_names))
            hint = ("Pass overwrite=True to replace the earlier save" if overwrite_would_replace else
                    "overwrite=True replaces only files that an earlier save there wrote")
            existing, dir_path = dir_path, _files.make_folder_beside(dir_path)
            # stacklevel=2 points the warning at the user's save()
            warnings.warn(f"{existing} already holds {', '.join(blocking_names)}: the model was saved to {dir_path} "
                          f"instead, leaving those files unchanged. {hint}", UserWarning, stacklevel=2)
        else:
            os.makedirs(dir_path, exist_ok=True)
            _files.remove_saved_files(dir_path, replaced_names)

        # The pickle holds the Composer's default output settings, so Composer.load on it gives a plain Composer
        with _discard_composer_prints(), _use_composer_default_output_settings(self._composer):
            self._composer.save(_files.get_save_path(dir_path, prefix, 'composer'))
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

    def _get_save_info(self, names):
        """
        What a save's info file holds: the piano version, the class name, its constructor arguments (for the record),
        its saved attributes and the names of the files the save writes.
        """
        return {
            'piano_version': __version__, 'class': type(self).__name__, 'init_args': _files.as_record(self._init_args),
            'attributes': {name: getattr(self, name) for name in self._saved_attributes}, 'files': names,
        }

    @classmethod
    def load(cls, dir_path, adata=None, accelerator='auto', device='auto', prefix=None):
        """
        Load a model saved by save() to dir_path, as scvi-tools' load(). Folders saved by scvi-tools are not supported
        yet (NotImplementedError), and a folder of another class raises a ValueError naming it. The model is unpickled
        (Composer.load): only load folders you trust, as unpickling a file can run code.

        :param adata: The model's AnnData (or list of AnnDatas): the model's genes in the same order (else a ValueError
            naming the difference; reorder or subset them first), with the layer and obs columns it reads. Nothing is
            written into it. Labels of a categorical covariate the model was not trained on are fine for latents, but
            train() raises a ValueError for them. None: the saved AnnData if the folder holds one (read backed for a
            model in memory_mode 'backed'), else none: then train() and get_latent_representation() without adata raise
            a ValueError.
        :param accelerator: 'auto' (a CUDA GPU if there is one, else the CPU with a warning), 'gpu' or 'cuda' (a
            ValueError without a CUDA GPU) or 'cpu'. A model trained on a GPU loads on the CPU.
        :param device: 'auto' (the current GPU), or a GPU index such as 0. The model is loaded to this device; train()
            may still choose another.
        :param prefix: The prefix given to save().
        """
        dir_path, prefix = os.fspath(dir_path), prefix or ''
        _files.check_prefix(prefix)
        _files.check_holds_save(dir_path, prefix)
        info = _files.read_info(dir_path, prefix)
        cls._check_saved_class(info['class'], dir_path)
        cls._check_saved_attributes(info['attributes'], dir_path)
        device = _get_device(accelerator, _get_load_gpu_index(device), 'device', device, '{}', "device='auto'")

        # The model is restored from the save, not built again: no constructor, no new weights
        model = cls.__new__(cls)
        model._init_args = info['init_args']
        for name in cls._saved_attributes:
            setattr(model, name, info['attributes'][name])
        with _discard_composer_prints(), warnings.catch_warnings():
            # train() picks the memory mode for the accelerator, as after construction, so the Composer's note that its
            # GPU memory mode falls back to the CPU one is not the user's concern
            warnings.filterwarnings('ignore', message=re.escape(LOAD_MEMORY_MODE_FALLBACK_WARNING.partition('{')[0]))
            model._composer = Composer.load(_files.get_save_path(dir_path, prefix, 'composer'), device=device)
        _set_model_class_output_settings(model._composer)
        if adata is None and _files.saved_anndata(info, prefix):
            adata = model._read_saved_adata(dir_path, prefix)
        model._set_adata(adata)
        return model

    @classmethod
    def _check_saved_class(cls, saved_class, dir_path):
        """Raise a ValueError if the folder dir_path holds a model of another class, naming the class to load it."""
        if saved_class != cls.__name__:
            raise ValueError(f"{dir_path} holds a piano.model.{saved_class} model, not a piano.model.{cls.__name__}: "
                             f"load it with piano.model.{saved_class}.load")

    @classmethod
    def _check_saved_attributes(cls, saved_attributes, dir_path):
        """Raise a ValueError if the save in dir_path lacks an attribute this class restores (_saved_attributes)."""
        missing = [name for name in cls._saved_attributes if name not in saved_attributes]
        if missing:
            raise ValueError(f"The save in {dir_path} lacks {', '.join(missing)}, which this version of piano "
                             "restores: it was written by another version; save the model again with this one")

    def _read_saved_adata(self, dir_path, prefix):
        """The AnnData of the save with prefix in dir_path, read backed for a model in memory_mode 'backed'."""
        path = _files.get_save_path(dir_path, prefix, 'adata')
        return ad.read_h5ad(path, backed='r' if self._composer.memory_mode == 'backed' else None)

    def _set_adata(self, adata):
        """
        Set adata (an AnnData, a list of them, or None) as the model's AnnData and its Composer's training data, after
        checking its genes (the same, in the same order) and the Composer's checks for a trained model
        (_check_training_adatas_for_trained_model); nothing is written into it.
        """
        self._adata = adata
        if adata is None:
            return
        adatas = list(adata) if isinstance(adata, (list, tuple)) else [adata]
        for index, one_adata in enumerate(adatas):
            self._check_same_genes(one_adata, index)
        self._composer._check_training_adatas_for_trained_model(adatas)
        self._composer._set_training_adatas(adatas, self._composer.layer)

    def _check_same_genes(self, adata, index):
        """
        Raise a ValueError unless adata (the index-th) has the model's genes in the same order, naming the difference.
        """
        genes = self._composer.var_names
        if adata.var_names.equals(genes):
            return
        missing = genes[~genes.isin(adata.var_names)]
        extra = adata.var_names[~adata.var_names.isin(genes)]
        if len(missing) > 0:
            raise ValueError(f"adata {index} lacks {len(missing)} of the model's {len(genes)} genes, e.g. "
                             f"{list(missing[:5])}: load needs the genes the model was trained on, in the same order")
        if len(extra) > 0:
            raise ValueError(f"adata {index} has {len(extra)} genes the model was not trained on, e.g. "
                             f"{list(extra[:5])}: subset it to the model's genes, in the model's order, first")
        raise ValueError(f"adata {index} has the model's genes in another order (or some twice): reorder them to the "
                         "model's order first")

    @property
    def adata(self):
        """The AnnData (or list of AnnDatas) the model was built with, as given."""
        return self._adata

    @property
    def is_trained(self):
        """Whether train() has run."""
        return self._composer.trained_model

    @property
    def device(self):
        """The device of the model's weights (the CPU until train() moves them)."""
        return Composer._canonicalize_device(self._composer.device)

    @property
    def train_indices(self):
        """Rows of the training cells of the last train() (None before training)."""
        return getattr(self._composer, 'train_indices', None)

    @property
    def validation_indices(self):
        """Rows of the validation cells of the last train() (None before training)."""
        return getattr(self._composer, 'validation_indices', None)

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
