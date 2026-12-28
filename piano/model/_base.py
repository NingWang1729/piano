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

The shared model lifecycle for PIANO and SCVI.

_BaseModel holds a model's state (its settings, encodings, network and training results) and its training data. It maps
scvi-tools' train(), get_latent_representation(), save() and load() onto the units of piano.core.
"""

import os
import sys
import types

import numpy as np
import pandas as pd
import torch

from piano import __version__
from piano._settings import _prints_notes, settings
from piano._warnings import warn
from piano.model import _arguments, _files
from piano.core.adata_checks import (
    check_adatas_for_trained_model, check_query_adata, check_same_genes_as_model, check_settings_fit_cells,
    check_training_adatas, check_training_labels, checked_adata_list, is_indexed_source, latent_query_gene_mask,
)
from piano.core.config import (
    GROUPS, build_config, canonical_memory_mode, canonical_traversal, validate_bool, validate_integer,
    warn_creation_notes,
)
from piano.core.defaults import SCVI_DEFAULTS, SHUFFLE
from piano.core.devices import (
    MEMORY_MODE_FALLBACK_WARNING, available_memory_mode, canonical_accelerator, check_cpp_compiler,
    check_cuda_device_exists, cpu_fallback, default_device, has_cpu_fallback, is_auto, load_device,
    memory_mode_for_device, train_device, warn_cpu_without_gpu,
)
from piano.core.inference import (
    check_mc_samples, prediction_batches, inference_memory_mode, inference_settings,
    cell_positions, wrap_scalar_index, query_dataset,
)
from piano.core.model_factory import build_network, model_implementation
from piano.core.model_state import ModelState, validate_saved_state
from piano.core.random_state import cuda_devices_to_restore, keep_global_random_state
from piano.core.trainer import Trainer, TrainingRun, set_determinism_flags
from piano.core.training_data import TrainingData, encode_covariates

# The setting that no model class takes an argument for, which the settings views leave out: the mode is the class
SETTINGS_NO_CLASS_TAKES = ('mode',)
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
# What rebuilding a model from a state file's saved state may raise when the state does not fit this version (e.g.
# AttributeError for a list where a tensor belongs); load() turns each into one ValueError
SAVED_STATE_ERRORS = (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError)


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
        if name == 'gene_availability' and not torch.equal(tensor.cpu(), weights[name].cpu()):
            raise ValueError(f"{path} has a different gene_availability table. Use the original batch panels.")
        if weights[name].shape != tensor.shape:
            raise ValueError(f"{path} does not fit this model: its {name} has shape {tuple(weights[name].shape)}, this "
                             f"model's {tuple(tensor.shape)}: {fix}")


class _BaseModel:
    """
    Provide the scvi-tools-style API that piano.model's SCVI and PIANO share.

    The model is built at construction around a variational autoencoder of the subclass's mode (_mode). It holds its
    state in a ModelState and its training data in a TrainingData. Subclasses give the constructor's settings. The
    shared settings (memory_mode, random_seed) and the mapping of train()'s arguments are here.
    """
    # The mode of the subclass
    _mode = None
    # The subclass's default early_stopping_monitor, which each train() call starts from (scvi-tools' name of its
    # metric where it has one)
    _early_stopping_monitor = None
    # Whether the mode splits the cells into training and validation cells, so that train() takes a train_size other
    # than None (checked with the settings)
    _has_validation_split = False
    # Settings this model accepts in train(plan_kwargs=...), by field name
    _plan_kwargs_settings = _arguments.PLAN_KWARGS_SETTINGS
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
        self._init_args = _files.as_record(init_args)

        # The checks of creation, in order: compiling on the CPU needs a C++ compiler (without a GPU
        # training runs on the CPU), then the AnnDatas; the notes are warned once the AnnDatas passed
        if config.training.compile_model and default_device() == 'cpu':
            check_cpp_compiler()
        row = model_implementation(config.model)
        check_training_adatas(adatas, config, row.adata_checks)
        warn_creation_notes(notes)
        self._warn_copy_adata_without_effect(config, adatas)

        # The AnnDatas training reads, then the covariate encodings of their categories, numbered as the implementation
        # numbers them (exact scVI mode: as scvi-tools does, in pandas' category order)
        self._training_data = TrainingData(adatas, config.data.layer, config.data.copy_adata,
                                           config.data.memory_mode)
        encodings = encode_covariates(self._training_data.adatas, config, row.encode_categorical)
        # Built on the CPU from a fork of torch's CPU generator seeded with the random seed; the caller's generators
        # are restored also for a seed of None, which draws from the caller's generator
        with keep_global_random_state(cuda_devices_to_restore(uses_cuda=False)):
            network, build_rng_state = build_network(config, encodings, config.training.random_seed)
        self._model_state = ModelState(config, encodings, network, build_rng_state)
        self._training_defaults = _arguments.optional_training_defaults(
            config.model, config.training.max_epochs, self._plan_kwargs_settings,
        )

    @staticmethod
    def _warn_copy_adata_without_effect(config, adatas):
        """Explain which sources remain shared when a copy is requested."""
        if not config.data.copy_adata:
            return
        if any(is_indexed_source(a) for a in adatas):
            warn("copy_adata=True only copies in-memory AnnData counts. Counts from indexed sources stay shared. "
                 "Leave the sources unchanged while using the model.")
        elif config.data.memory_mode == 'backed':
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
        return build_config(n_cells, **_arguments.settings_for_build_config({
            **model_settings, 'mode': self._mode, 'memory_mode': memory_mode, 'random_seed': random_seed,
            'early_stopping_monitor': self._early_stopping_monitor,
            'outdir': None, **_model_class_output(),
        }))

    def train(self, max_epochs=None, *, accelerator='auto', devices='auto', train_size=None, batch_size='auto',
              early_stopping=SCVI_DEFAULTS['early_stopping'], plan_kwargs=None,
              checkpoint_dir=None, checkpoint_epochs=None, show_minibatch_progress=False, shuffle=SHUFFLE, drop_last=None,
              cell_order=None,
              patience=None, min_delta=None, early_stopping_monitor='auto', early_stopping_patience=None,
              early_stopping_min_delta=None, enable_progress_bar=True):
        """
        Train the model, as scvi-tools' train(). Every argument is checked before training starts.

        :param max_epochs: None uses 50 epochs for PIANO. SCVI follows scvi-tools with 400 epochs up to 20,000
            cells, then fewer in proportion, counting all cells.
        :param accelerator: 'auto' (a CUDA GPU if there is one, else the CPU with a warning), 'gpu' or 'cuda' (a
            ValueError without a CUDA GPU) or 'cpu', in any case. On the CPU, no GPU memory mode is used:
            memory_mode=None picks 'CPU', and an explicit 'GPU' or 'SparseGPU' with accelerator='cpu' raises a
            ValueError. A device chosen with accelerator or devices sticks: later calls that leave both at 'auto' train
            with the same accelerator and devices. Without a choice, each call trains on the default device, as in
            scvi-tools. A call that raises keeps the earlier choice. A device chosen in load() or load_weights() sticks
            in the same way.
        :param devices: 'auto' or 1 (one device, as in scvi-tools: the current GPU), or [i] for GPU i. Several devices
            (an integer above 1, -1, a longer list) raise NotImplementedError; 0 and other values a ValueError.
        :param batch_size: Cells per training minibatch. 'auto' uses 512 for PIANO and SCVI, or 128 for
            SCVI with exact=True. Pass an integer of at least 2 to override this for one call. None is invalid.
            If dropping the last incomplete minibatch would leave no training batches, lower batch_size or
            pass drop_last=False.
        :param early_stopping: Stop after patience epochs without an improvement of at least min_delta.
            SCVI monitors validation ELBO with patience 45 and min_delta 0.0 by default. PIANO monitors a
            training loss with patience 5 and min_delta 1.0 by default. See early_stopping_monitor below.
        :param train_size: SCVI: None (default: scvi-tools' default split, 90% of the cells for training, with a last
            training minibatch of 1 or 2 cells moved to the validation cells) or a number in (0, 1]: ceil(train_size *
            cells) training cells, the others validate, and no minibatch moves, as scvi-tools with an explicit
            train_size. Booleans and other values raise a ValueError, as do a last training minibatch of 1 cell and,
            with early_stopping or checkpoint_epochs, a split without validation cells. Each call splits by its own
            argument, so a loaded model's train() splits by this call's train_size, not the saved one. PIANO: only None.
        :param plan_kwargs: lr, weight_decay, max_kld_weight, min_kld_weight and n_annealing_epochs (the KL weight
            warmed up from min_kld_weight to max_kld_weight over n_annealing_epochs epochs), or scvi-tools' aliases
            max_kl_weight, min_kl_weight and n_epochs_kl_warmup; both names of one setting raise a TypeError, other
            keys raise NotImplementedError. PIANO also accepts min_adv_weight, max_adv_weight, and
            n_adv_annealing_epochs. The adversary weight defaults to 0.5 throughout. When min_adv_weight is
            below max_adv_weight the default warm-up is 200 epochs. Pass a dict or None (default).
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
        :param cell_order: For PIANO without stratified sampling, a fixed permutation of all training cells.
            Positions start at zero across the inputs in sequence. This overrides shuffle for this call only.
            Each epoch repeats the order before applying drop_last. AnnTile uses indexed reads.
        :param drop_last: PIANO extension: True drops an epoch's last incomplete training minibatch; None (default) is
            the class default (PIANO True, SCVI False). With True, the default split moves no minibatch to the
            validation cells. exact=True matches scvi-tools' defaults only with drop_last at None (False). A last
            minibatch of 1 cell, which batch normalization cannot train on, raises a ValueError before training.
        :param patience: Epochs without improvement before early stopping stops (also scvi-tools' trainer keyword
            early_stopping_patience, its alias); None (default) by either name: the class's default.
        :param min_delta: The smallest change that counts as an improvement for early stopping (also scvi-tools'
            trainer keyword early_stopping_min_delta, its alias); None (default) by either name: the class's default.
        :param enable_progress_bar: True prints one line per epoch. False silences training output.
        :param early_stopping_patience: Alias for patience. Supply only one name.
        :param early_stopping_min_delta: Alias for min_delta. Supply only one name.
        :param early_stopping_monitor: 'auto' uses the model's default on each call. None is invalid.

        SCVI monitors only 'elbo_validation'. PIANO uses all cells for training.
        Its monitor also selects the final weights from the epoch with the lowest loss, even without early
        stopping. Choose min_delta in the units of the selected loss. The available PIANO monitors are:

        - 'unweighted_loss_train' (Ref, default) sums reconstruction, KL, and adversary losses without weights.
        - 'train_loss' (Total) is the loss optimized during training.
        - 'reconstruction_loss_train' (Nll) is the reconstruction loss.
        - 'kl_local_train' (Kld) is the unweighted KL divergence.
        - 'weighted_elbo_train' (Elbo) sums the reconstruction loss and weighted KL divergence.

        The total and weighted ELBO losses can rise during KL warm-up and select early epochs.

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
        accelerator = canonical_accelerator(accelerator)
        self._check_has_adata('train', 'load it with load(dir_path, adata=...)')
        if train_size is not None and not self._has_validation_split:
            raise NotImplementedError("PIANO trains on all cells. Leave train_size at None.")

        _arguments.validate_plan_kwargs_is_dict(plan_kwargs)
        validate_bool('enable_progress_bar', enable_progress_bar)
        validate_bool('show_minibatch_progress', show_minibatch_progress)
        _arguments.validate_loader_arguments(shuffle, drop_last)
        if cell_order is not None:
            cell_order = self._training_permutation(cell_order)
            shuffle = False
        self._check_shuffle_fits_sampling(shuffle)
        _arguments.validate_progress_settings_agree(show_minibatch_progress, enable_progress_bar)

        if plan_kwargs is None:
            plan_kwargs = {}
        _arguments.validate_plan_keys(plan_kwargs, self._plan_kwargs_settings)
        if is_auto(early_stopping_monitor):
            early_stopping_monitor = self._early_stopping_monitor
        else:
            self._check_early_stopping_monitor(early_stopping_monitor)

        if is_auto(batch_size):
            batch_size = self._training_defaults['batch_size']
        settings = _arguments.resolve_training_settings(
            batch_size=batch_size, early_stopping=early_stopping, checkpoint_dir=checkpoint_dir,
            max_epochs=max_epochs, **plan_kwargs, patience=patience, min_delta=min_delta,
            early_stopping_patience=early_stopping_patience, early_stopping_min_delta=early_stopping_min_delta,
        )
        _arguments.validate_checkpoint_epochs_have_dir(checkpoint_dir, checkpoint_epochs)

        changes = {
            **self._training_defaults, **settings, 'early_stopping_monitor': early_stopping_monitor,
            'shuffle': shuffle, 'checkpoint_epochs': checkpoint_epochs,
            'print_epoch_lines': enable_progress_bar, 'show_minibatch_progress': show_minibatch_progress,
        }
        if drop_last is not None:
            changes['drop_last'] = drop_last
        # None restores the default split even if a previous call specified a training fraction.
        if self._has_validation_split:
            changes['train_size'] = train_size

        # Remember explicit choices only after success. An automatic call reuses the last choice.
        choice = (accelerator, devices) if _chooses_device(accelerator, devices) else None
        if choice is None and self._chosen_accelerator_devices is not None:
            accelerator, devices = self._chosen_accelerator_devices
        device = train_device(accelerator, devices)
        config = self._prepare_training(changes, accelerator, device)

        result = self._run_training(config, accelerator, device, plan_kwargs, cell_order)
        self._record_training_result(config, result, choice)

    def _training_permutation(self, cell_order):
        """Return global training indices suitable for the indexed loader."""
        if self._has_validation_split or self._model_state.config.data.samples_per_class is not None:
            raise ValueError("cell_order requires PIANO without stratified sampling")
        size = self._training_data.n_cells
        try:
            rows = np.asarray(cell_order)
        except (ValueError, TypeError) as error:
            raise ValueError("cell_order must be a one-dimensional integer permutation") from error
        if rows.shape != (size,) or rows.dtype.kind not in 'iu' or np.any(rows < 0) or np.any(rows >= size):
            raise ValueError(f"cell_order must contain all {size} integer positions from 0 to {size - 1}")
        # There are exactly size entries, all in range. A duplicate must leave
        # some position unseen, so a boolean mask suffices without sorting.
        seen = np.zeros(size, dtype=bool)
        seen[rows] = True
        if not seen.all():
            raise ValueError("cell_order must contain every training position exactly once")
        return rows.astype(np.int64)

    def _check_shuffle_fits_sampling(self, shuffle):
        """Raise a ValueError if shuffle=False comes with stratified sampling, which then repeats the same cells."""
        samples_per_class = self._model_state.config.data.samples_per_class
        if not shuffle and samples_per_class is not None:
            raise ValueError(f"shuffle=False with samples_per_class={samples_per_class} would train every epoch on the "
                             "same first cells of each class: leave shuffle=True, or build the model without "
                             "samples_per_class")

    def _prepare_training(self, changes, accelerator, device):
        """Check the complete configuration, training data, and device before any runtime changes."""
        memory_mode = memory_mode_for_device(self._requested_memory_mode, accelerator, device)
        self._check_device_memory_mode_matches_training(memory_mode)

        # Data attached after load() can contain labels outside the saved encodings.
        state = self._model_state
        label_checks = model_implementation(state.config.model).adata_checks
        check_training_labels(self._training_data.adatas, state.config, state.encodings, label_checks)

        # Defer warnings until all checks pass.
        config = state.config.replace_quietly(**changes, memory_mode=memory_mode, **_model_class_output())
        self._check_training_data_fit(config)
        self._check_training_device(device, config)
        return config

    def _run_training(self, config, accelerator, device, plan_kwargs, cell_order):
        """Train on the selected device and restore the caller's random state even if training fails."""
        warn_cpu_without_gpu(accelerator)
        _arguments.warn_minimum_weights_above_maximum(config.training, plan_kwargs)
        # The first GPU matrix product reads CUBLAS_WORKSPACE_CONFIG.
        set_determinism_flags(config.training, config.output)
        self._model_state.network.to(device)
        self._training_data.set_training_memory_mode(config.data.memory_mode)
        with keep_global_random_state(cuda_devices_to_restore(uses_cuda=torch.device(device).type == 'cuda')):
            return self._train_network(config, cell_order)

    def _record_training_result(self, config, result, choice):
        """Keep the completed run's settings, history, and any explicit device choice."""
        self._model_state.keep_training_result(config, result)
        self._record_history(result)
        if choice is not None:
            accelerator, devices = choice
            # Keep a copy in case the caller later changes the list.
            self._chosen_accelerator_devices = (accelerator, tuple(devices) if isinstance(devices, list) else devices)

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

    def _train_network(self, config, cell_order):
        """Train the network with config on the training data, and return the TrainingResult."""
        state, row = self._model_state, model_implementation(config.model)
        run = TrainingRun(
            network=state.network, datasets=self._training_data.datasets(config, state.encodings),
            var_names=pd.Index(state.encodings.var_names), config=config, stream=sys.stdout,
            build_rng_state=state.build_rng_state, cell_order=cell_order,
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
        if self._training_data.cached_datasets is not None and device_memory_mode != training_memory_mode:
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

    def _check_early_stopping_monitor(self, early_stopping_monitor):
        """
        Raise NotImplementedError unless early_stopping_monitor is the class's default, the one metric it monitors.

        PIANO overrides this with its training losses.
        """
        if early_stopping_monitor != self._early_stopping_monitor:
            raise NotImplementedError(f"early_stopping_monitor={early_stopping_monitor!r} is not supported: early "
                                      f"stopping monitors {self._early_stopping_monitor!r}")

    def get_latent_representation(self, adata=None, indices=None, *, mc_samples=0, batch_size=None,
                                  memory_mode=None, traversal='auto'):
        """
        Return a float32 array with one row per selected cell. A scalar position or name returns a vector.

        With adata=None, training cells follow input order across sources. A query needs the count layer.
        PIANO ignores query covariates and batch labels and requires at least one shared gene. It aligns genes
        by name and warns once if it fills missing genes with zeros or ignores extra genes. SCVI requires all
        training genes. Before training the encoder uses its initial weights.

        :param traversal: 'auto' lets compatible stores read physical blocks. 'logical' processes input rows in
            order. Both restore input order. Changing traversal can reassign seeded draws. Exact SCVI stays logical.
        :param indices: Select by positions, unambiguous observation names, or a boolean mask in input order.
            Only selected cells are embedded. Repeated rows receive independent Monte Carlo draws.
        :param mc_samples: Return each cell's posterior mean by default (0). Use 1 for a single draw or a larger
            integer to average that many draws from torch's global generator. A minibatch holds all draws at once,
            about mc_samples x batch_size x n_latent x 4 bytes, so lower batch_size for many draws.
        :param batch_size: Cells per minibatch, an integer of at least 1; None: the mode's default (SCVI: 128 with
            exact=True, as scvi-tools, else 4096).
        :param memory_mode: Where this call reads its cells from (see piano.core.devices), case-insensitive; None
            (default): the model's memory mode. Without a CUDA GPU, 'GPU' and 'SparseGPU' fall back to 'CPU' and
            'SparseCPU' with a warning, as at construction. 'backed' needs a backed adata (or backed training AnnDatas
            for adata=None). Training cells with sparse continuous covariates require SparseCPU.
        """
        validate_integer('batch_size', batch_size, 1, allow_none=True)
        check_mc_samples(mc_samples)
        if adata is None:
            self._check_has_adata('get the latent representation of its cells',
                                  'pass adata, or load the model with load(dir_path, adata=...)')
        config, encodings = self._call_config(), self._model_state.encodings
        memory_mode = inference_memory_mode(memory_mode, config)
        indices, scalar = wrap_scalar_index(indices)
        rows = self._prediction_rows(adata, indices, memory_mode)
        gene_presence_mask = None
        if adata is None:
            self._check_memory_mode_reads_sparse_covariates(memory_mode)
        else:
            # The encoder reads counts only. Resolve a query's genes even for an empty row selection.
            config = config.replace_quietly(batch_key=None, categorical_covariate_keys=(),
                                            continuous_covariate_keys=(), sparse_continuous_covariate_keys=())
            genes = pd.Index(encodings.var_names)
            if config.model.mode == 'piano':
                gene_presence_mask = latent_query_gene_mask(adata, genes, memory_mode, config.data.layer)
            else:
                check_query_adata(adata, config, genes, memory_mode, rows)
        batches = self._inference_loader(adata, batch_size, memory_mode, config, traversal,
                                         config.model.latent_size, rows, gene_presence_mask=gene_presence_mask)
        with batches as loader, inference_settings(config):
            latent = self.module.get_latent_representation(loader, mc_samples=mc_samples)
        return latent[0] if scalar else latent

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

    def _prediction_rows(self, adata, indices, memory_mode):
        """Resolve the request once so decoder checks and the loader see the same cells."""
        if indices is None:
            return None
        return cell_positions(self._training_data.adatas if adata is None else [adata], indices, memory_mode)

    def _inference_loader(self, adata, batch_size, memory_mode, config, traversal, width, rows, *,
                          gene_presence_mask=None):
        """Read a validated query or reuse the training dataset when its memory mode matches."""
        traversal = canonical_traversal(traversal)
        # Exact scVI matches scvi-tools' 128 cells per batch because the batch size can change floating-point results.
        if batch_size is None:
            batch_size = model_implementation(config.model).inference_batch_size
        encodings = self._model_state.encodings
        data = self._training_data
        if rows is not None and not len(rows):
            return prediction_batches(None, int(batch_size), memory_mode, config, self.device, traversal, width, rows)
        if adata is None:
            if rows is None:
                datasets = data.inference_datasets(memory_mode, config, encodings)
            else:
                datasets, rows = data.selected_datasets(rows, memory_mode, config, encodings)
        else:
            datasets = [query_dataset(adata, memory_mode, config, encodings, rows,
                                      gene_presence_mask=gene_presence_mask)]
            if rows is not None:
                # The query dataset already contains the selected cells. Use its local
                # positions so a request like [8, 2, 8] becomes three distinct slots [0, 1, 2].
                rows = np.arange(len(rows))
        return prediction_batches(datasets, int(batch_size), memory_mode, config, self.device, traversal, width, rows)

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
        weights = _files.read_checkpoint(path, type(self).__name__, self._model_state.encodings.var_names)
        network = self._model_state.network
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

    def _check_has_adata(self, action, fix):
        """Raise a ValueError naming fix if the model has no AnnData (loaded without one), which action needs."""
        if self._adata is None:
            raise ValueError(f"This model has no AnnData to {action}: it was loaded without adata, and its save holds "
                             f"none: {fix}")

    def save(self, dir_path, prefix=None, overwrite=False, save_anndata=False):
        """
        Save the model to the folder dir_path, as scvi-tools' save(), for load(): its class, constructor arguments,
        weights, history, and training state, and with save_anndata=True its AnnData. Missing parent folders are created,
        and files that this save did not write before are never changed or removed.
        The saved arguments reflect the values at construction, even if you later edit an input list or array.

        :param prefix: Put before each file name (no path separators), so several models can be saved in one folder;
            load() needs the same.
        :param overwrite: True replaces an earlier save in dir_path (with this prefix) in place: its files are removed
            (its info file first, so a save replaced halfway is not loadable), a saved AnnData included, before the new
            ones are written. False (default): if dir_path holds a file this save would write, the model is saved to a
            new folder beside it instead, dir_path_<YYYYmmdd_HHMMSS>, with a warning naming it (scvi-tools raises).
            With True too, if a file this save would write is in dir_path but not the earlier save's.
        :param save_anndata: Include one AnnData in the save. For indexed sources, leave this False and supply
            the open source again when calling load().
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
        return _files.write_model(
            dir_path, prefix, overwrite, state=values, adata=self._adata if save_anndata else None,
            model_name=type(self).__name__, init_args=self._init_args,
        )

    def _check_can_save_anndata(self):
        """Raise if save_anndata=True cannot save the model's AnnData: it has none, or a list of them."""
        if self._adata is None:
            raise ValueError("This model has no AnnData to save (it was loaded without one): pass save_anndata=False")
        if is_indexed_source(self._adata):
            raise NotImplementedError("Indexed sources cannot be saved as H5AD. Pass save_anndata=False and "
                                      "supply the source with adata= when loading the model")
        if isinstance(self._adata, (list, tuple)):
            raise NotImplementedError("save_anndata=True saves one AnnData, but this model has several: save them "
                                      "yourself (e.g. write_h5ad) and pass save_anndata=False")

    def _saved_state(self):
        """Combine the model state with the attributes saved by this model class."""
        return {
            **self._model_state.as_saved_state(),
            **{key: getattr(self, name) for key, name in self._saved_attributes.items()},
        }

    @classmethod
    def load(cls, dir_path, adata=None, accelerator='auto', device='auto', prefix=None):
        """
        Load a model saved by save() to dir_path, as scvi-tools' load(). Folders saved by scvi-tools are not supported
        yet (NotImplementedError). A folder of another class raises a ValueError naming it. The model's state is read
        with torch.load(weights_only=True), which reads only plain values and tensors, and its settings are checked
        again as at creation. A state file that is missing (as in an earlier save format), unreadable or does not fit
        this version raises a ValueError naming the file and the fix. Only load folders you trust.

        :param adata: Supply the model's genes in the same order, with the layer and obs columns it reads. For a
            model with gene_availability, each source needs known batch labels and the genes measured in those
            batches, in any order. Nothing is written into it. Other categorical covariates may have new labels
            for latents, but train() raises a ValueError for them. With None, load the saved AnnData if present
            (read backed for a model in memory_mode 'backed'). Without data, train() and get_latent_representation()
            without adata raise a ValueError.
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
        if adata is None:
            adata = _files.read_saved_adata(dir_path, prefix, info, model._model_state.config.data.memory_mode)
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
        values = _files.read_saved_state(path, saved_version)
        # Only rebuilding the model from its saved state may fail here: any failure means the file does not fit this
        # version
        try:
            model_state = ModelState.from_saved_state(values)
            attributes = {name: values[key] for key, name in self._saved_attributes.items()}
        except SAVED_STATE_ERRORS as err:
            raise ValueError(f"{path} was saved by piano {saved_version}, and this version ({__version__}) cannot load "
                             f"it ({type(err).__name__}: {err}). {_files.RETRAIN_FIX}") from err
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

    def _set_adata(self, adata):
        """
        Set adata as the model's AnnData and as its training data.

        adata is an AnnData, a list of them, or None. Require the saved gene order unless the model uses panels.
        Each source must pass the checks for a trained model. Nothing is written into it. The default number of
        training epochs then follows the class's default for adata's cells, as for a model built on them.
        """
        if adata is None:
            self._adata = None
            return
        adatas = checked_adata_list(adata)
        self._adata = adata
        config, var_names = self._model_state.config, pd.Index(self._model_state.encodings.var_names)
        if config.model.gene_availability is None:
            for index, one_adata in enumerate(adatas):
                check_same_genes_as_model(one_adata, var_names, index)
        check_adatas_for_trained_model(adatas, config, var_names)
        self._training_data = TrainingData(adatas, config.data.layer, config.data.copy_adata,
                                           config.data.memory_mode)
        n_cells = self._training_data.n_cells
        self._training_defaults = _arguments.optional_training_defaults(
            config.model, self._default_max_epochs(n_cells), self._plan_kwargs_settings,
        )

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
        """Return a fresh pandas Index of the model's genes in network order."""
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
