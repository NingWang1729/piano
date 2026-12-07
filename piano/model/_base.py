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
import random
import warnings

import numpy as np
import pandas as pd
import torch

from piano._settings import settings
from piano.utils.composer import CPU_FALLBACK_MEMORY_MODES, Composer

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


@contextlib.contextmanager
def _discard_composer_prints():
    """
    Discard what is printed to stdout inside the with block: the Composer's progress notes, which the model classes keep
    quiet (training still shows a progress bar per epoch, on stderr). Warnings are not printed, so they still show.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield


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
        # stacklevel=4 points the warning at the user's train(): user -> train -> _get_training_device -> this
        warnings.warn("No CUDA GPU is available: training on the CPU, which is much slower. Pass accelerator='cpu' to "
                      "train on the CPU without this warning", UserWarning, stacklevel=4)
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

    def __init__(self, adata, memory_mode, random_seed, **composer_kwargs):
        """
        Build the Composer (no files: outdir=None), fix the genes and covariates and build the model, its weights drawn
        from random_seed, or piano.settings.seed if None. Nothing is written into adata and no data are copied to a
        GPU: the model stays on the CPU until train() moves it. Python's, numpy's and torch's CPU random generators, and
        the CUDA ones once CUDA is in use, are left as they were.
        """
        self._adata = adata
        # Each epoch's metrics over all train() calls, {name: [value per epoch]}; None before training
        self._history = None
        # None until train() picks the CPU or GPU memory mode for the accelerator
        self._memory_mode = None if memory_mode is None else Composer._canonical_memory_mode(memory_mode)
        with _discard_composer_prints(), _keep_global_random_state(_cuda_devices_to_restore(uses_cuda=False)):
            self._composer = Composer(
                adata, mode=self._mode, memory_mode=self._memory_mode or self._default_memory_mode(),
                random_seed=settings.seed if random_seed is None else random_seed, outdir=None,
                # The creation checks use train()'s default batch size; train(batch_size=...) checks its own
                batch_size=self._get_train_default('batch_size'), **composer_kwargs,
            )
            # Settings train() takes when not given; max_epochs is the mode's default for these cells (scVI's heuristic
            # counts all cells, as scvi-tools)
            self._default_training_settings = {name: getattr(self._composer, name) for name in TRAINING_SETTINGS}
            # Training files go in checkpoint_dir itself
            self._composer._checkpoint_subfolder = None
            # The model is built and kept on the CPU until train(); set directly, as configure_training(device='cpu')
            # would also check the CPU compiler for a device that may not train
            self._composer.device = 'cpu'
            self._composer.initialize_features()
            self._composer.prepare_model()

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
              checkpoint_dir=None, checkpoint_epochs=None, **trainer_kwargs):
        """
        Train the model, as scvi-tools' train(). Every argument is checked before training starts.

        :param max_epochs: None: the class's default number of epochs for these cells (SCVI: scvi-tools' heuristic, 400
            up to 20,000 cells, then fewer in proportion, counting all cells).
        :param accelerator: 'auto' (a CUDA GPU if there is one, else the CPU with a warning), 'gpu' or 'cuda' (a
            ValueError without a CUDA GPU) or 'cpu'. On the CPU, no GPU memory mode is used: memory_mode=None picks
            'CPU', and an explicit 'GPU' or 'SparseGPU' with accelerator='cpu' raises a ValueError.
        :param devices: 'auto' or 1 (one device, as in scvi-tools: the current GPU), or [i] for GPU i. Several devices
            (an integer above 1, -1, a longer list) raise NotImplementedError; 0 and other values a ValueError.
        :param batch_size: Cells per training minibatch.
        :param early_stopping: Stop early, with early_stopping_patience and early_stopping_min_delta as trainer keywords
            (SCVI: on the validation ELBO, patience 45 and min_delta 0.0 by default; early_stopping_monitor may only be
            'elbo_validation').
        :param plan_kwargs: lr, weight_decay, n_epochs_kl_warmup, max_kl_weight and min_kl_weight; other keys raise
            NotImplementedError.
        :param checkpoint_dir: PIANO extension: a folder for the weights of the last epoch (model_last.pt), the final
            model (model_checkpoint.pt), the genes (var_names.csv) and those of checkpoint_epochs (model_epochs=N.pt and
            model_best.pt). None (default): no files at all.
        :param checkpoint_epochs: PIANO extension: numbers of trained epochs after which to save the weights; needs
            checkpoint_dir.
        :param trainer_kwargs: enable_progress_bar (default True: a progress bar per epoch, on stderr) and the early
            stopping keywords above; others raise NotImplementedError. scvi-tools' train_size, validation_size,
            shuffle_set_split, load_sparse_tensor, datasplitter_kwargs, plan_config, datamodule and trainer_config raise
            NotImplementedError unless left at their defaults (train_size may also be 0.9; SCVI: scVI's 90/10 split of
            shuffled cells).

        Each call trains on from the current weights, which carry over, but starts a fresh optimizer (its Adam or AdamW
        state reset) and restarts the KL warm-up from epoch 0 of that call, as scvi-tools' train() does; a second call's
        epochs are appended to history. It reuses the first call's training data, so it trains in
        that call's memory mode: with memory_mode=None or a GPU memory mode, that means the first call's accelerator
        (another device of it is fine). Training randomness comes from the model's seed of
        construction, so changing piano.settings.seed or building other models afterwards does not change it. Python's,
        numpy's and torch's CPU random generators, and the CUDA ones once CUDA is in use, are left as they were. Every
        call starts from that seed's random state again (unlike scvi-tools, whose second call goes on drawing from its
        generators), so a second call is not bit-identical to scvi-tools' even with exact=True.
        """
        self._check_unsupported_train_arguments({
            'train_size': (train_size, (None, 0.9)), 'validation_size': (validation_size, (None,)),
            'shuffle_set_split': (shuffle_set_split, (True,)), 'load_sparse_tensor': (load_sparse_tensor, (False,)),
            'datasplitter_kwargs': (datasplitter_kwargs, (None,)), 'plan_config': (plan_config, (None,)),
            'datamodule': (datamodule, (None,)), 'trainer_config': (trainer_config, (None,)),
        })
        show_progress_bar = trainer_kwargs.pop('enable_progress_bar', True)
        training_settings = {
            **self._default_training_settings, 'batch_size': batch_size, 'early_stopping': early_stopping,
            **self._get_plan_settings(plan_kwargs), **self._get_trainer_settings(trainer_kwargs),
        }
        if max_epochs is not None:
            training_settings['max_epochs'] = max_epochs
        self._check_checkpoint_epochs_have_dir(checkpoint_dir, checkpoint_epochs)
        device = self._get_training_device(accelerator, devices)
        memory_mode = self._get_training_memory_mode(accelerator, device)
        self._check_training_memory_mode_unchanged(memory_mode)

        # The Composer re-runs its creation checks on these settings and raises before changing anything
        self._composer.configure_training(
            **training_settings, device=device, memory_mode=memory_mode, outdir=checkpoint_dir,
            checkpoint_epochs=checkpoint_epochs,
        )
        self._composer._show_progress_bar = bool(show_progress_bar)
        cuda_devices = _cuda_devices_to_restore(uses_cuda=torch.device(device).type == 'cuda')
        with _discard_composer_prints(), _keep_global_random_state(cuda_devices):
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
        early stopping) are dropped, as in scvi-tools.
        """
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
    def _check_checkpoint_epochs_have_dir(checkpoint_dir, checkpoint_epochs):
        """Raise if checkpoint_epochs is given without checkpoint_dir, as no files are written without it."""
        if checkpoint_epochs is not None and checkpoint_dir is None:
            raise ValueError("checkpoint_epochs saves weights to files, which need a folder: give checkpoint_dir, or "
                             "leave checkpoint_epochs=None")

    @staticmethod
    def _get_training_device(accelerator, devices):
        """The device to train on ('cpu' or 'cuda:<index>') for accelerator and devices (see train)."""
        gpu_index = _get_gpu_index(devices)
        if _get_device_type(accelerator) == 'cpu':
            if gpu_index is not None:
                raise ValueError(f"devices={devices!r} names a GPU, but training runs on the CPU: use devices='auto' "
                                 "or 1")
            return 'cpu'
        if gpu_index is None:
            return f'cuda:{torch.cuda.current_device()}'
        gpu_count = torch.cuda.device_count()
        if gpu_index >= gpu_count:
            # Name the valid indices: just [0] on a one-GPU machine, else the range [0] to [N - 1]
            valid = '[0]' if gpu_count == 1 else f'[0] to [{gpu_count - 1}]'
            raise ValueError(f"devices={devices!r} names GPU {gpu_index}, but this machine has {gpu_count} CUDA "
                             f"GPU{'s' if gpu_count > 1 else ''}: use devices={valid}, or devices='auto'")
        return f'cuda:{gpu_index}'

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
        with _discard_composer_prints(), warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=UNTRAINED_MODEL_WARNING)
            latent = self._composer.get_latent_representation(adata, batch_size=batch_size,
                                                              mc_samples=0 if give_mean else 1)
        # All cells go through the model and indices select rows afterwards (possible optimization: embed only those)
        return latent if indices is None else latent[np.asarray(indices)]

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
        indexed by epoch (counted on over later calls), named as the metric; None before training.
        """
        if self._history is None:
            return None
        return {name: pd.DataFrame({name: np.asarray(values, dtype=np.float64)},
                                   index=pd.Index(range(len(values)), name='epoch'))
                for name, values in self._history.items()}
