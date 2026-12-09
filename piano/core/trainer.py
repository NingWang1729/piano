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

The training loop: one Trainer for every mode. It runs one training call (TrainingRun): the epoch and minibatch loops,
the compiled training step, the epoch lines and the checkpoint files (piano.core.training_output, with the call's output
settings). Everything that differs between modes (split, loaders, optimizer, weights, epoch sums, validation, best
epoch, early stopping, final weights) is asked of the training plan (piano.core.training_plans), whose hooks the Trainer
calls in a fixed order (TrainingPlan documents it).

Exact scVI training is bit-identical to scvi-tools' only if its random draws and float operations come in the same
order, so the Trainer itself draws no random numbers and does nothing between the plan's calls that touches a random
generator or reorders a float operation: the draws happen where the plan and the training step make them.
"""

import time
from dataclasses import dataclass
from typing import Callable, TextIO

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.cuda import nvtx

from piano._warnings import warn
from piano.core.config import Config
from piano.core.devices import TORCH_COMPILE_MODES
from piano.core.random_state import loader_generator, seed_everything, seed_worker
from piano.core.torch_settings import matmul_precision, set_deterministic
from piano.core.training_output import CheckpointFiles, epoch_label, minibatches, note, write_epoch_line


@dataclass(frozen=True)
class TrainingRun:
    """
    What one training call trains, and how: the input of Trainer and of its plan. The network and the dataset are
    prepared by the caller (a front end), so training itself builds neither.
    """
    # The network to train, on the device training runs on, and the training dataset (all training cells)
    network: nn.Module
    dataset: object
    # The genes of the network's input, written next to the final weights (var_names.csv)
    var_names: pd.Index
    # The settings of this call, its output settings (config.output) included: the front end's own, or those a model
    # class gives the call
    config: Config
    # Where the epoch lines go (a runtime argument, not a setting)
    stream: TextIO
    # torch's CPU generator state right after building the network (a numpy uint8 array), or None before a network
    # exists; exact scVI training starts from it
    build_rng_state: np.ndarray | None
    # Called with no arguments to reseed the global random generators from the settings and return the loaders'
    # (worker_init_fn, generator). The Composer's set_determinism also sets torch's determinism flags and prints its
    # cuBLAS note. The model classes set those flags in train() instead. The fast plans call it right before building
    # their loaders, and exact scVI training never does
    reseed: Callable[[], object]
    # Called with the plan's TrainingSetup once the loaders exist, so the front end can keep the training loader
    on_setup: Callable[[object], None]

    @property
    def device(self):
        """The device training runs on: the network's."""
        return self.network.device


@dataclass(frozen=True)
class TrainingResult:
    """What a training call leaves for the front end to keep, besides the trained network itself."""
    # The best epoch as a number of epochs trained (1-based), or None when the plan keeps none
    best_epoch: int | None
    # Each epoch's metrics {name: [value per epoch]} (scVI mode), or None when the plan keeps none
    history: dict | None
    # The cells training and validation used (scVI mode's split), or None without a split
    train_indices: np.ndarray | None
    validation_indices: np.ndarray | None
    # The total number of cells in the call's training data (AnnData's n_obs), which scVI's split divides into
    # training and validation cells, or None without a split. Every split index is a cell from 0 to n_obs - 1.
    # The plan sets it where it makes the split, because the indices alone do not give it: cells can be in neither set
    # (see ModelState.n_obs). A save sizes and unpacks the split's bit masks with it, and
    # ModelState.keep_training_result raises if an index lies outside it.
    n_obs: int | None
    # The folder of the training files, or None when the call wrote none (outdir=None)
    checkpoint_path: str | None


def reseed_for_training(training):
    """
    Reseed the global random generators with training.random_seed, unless it is None.

    A training call does this before it builds its loaders.
    """
    if training.random_seed is not None:
        seed_everything(training.random_seed)


def loader_seeding(training):
    """
    Return the (worker_init_fn, generator) pair of the training loaders.

    With training.deterministic, both are seeded from training.random_seed. Without it, both are None.
    """
    if not training.deterministic:
        return None, None
    return seed_worker, loader_generator(training.random_seed)


def set_determinism_flags(training, output):
    """
    Set torch's process-wide determinism flags from training.deterministic.

    If this sets CUBLAS_WORKSPACE_CONFIG, a note says so (through output). If CUDA has already started, a warning says
    that setting the variable may come too late.
    """
    # set_deterministic sets CUBLAS_WORKSPACE_CONFIG only if the user had not; torch reads it at the first GPU matrix
    # product in the process, so warn if CUDA already started (it may be too late)
    if set_deterministic(training.deterministic).set_cublas_workspace_config:
        note(output, "Note: deterministic=True sets the environment variable CUBLAS_WORKSPACE_CONFIG=':4096:8', which "
                     "deterministic GPU training needs (set it yourself to choose another value)")
        if torch.cuda.is_initialized():
            warn("CUDA is already in use in this process: if it already ran GPU matrix products, deterministic GPU "
                 "training fails; set CUBLAS_WORKSPACE_CONFIG=':4096:8' before starting Python, or use "
                 "deterministic=False")


def prepared_train_step(run, training_metric, dynamic):
    """
    The training step of one minibatch, ready for the epoch loop: the network's losses, a backward pass of the loss
    named training_metric and one optimizer step; returns the losses, detached. Compiled with torch.compile (the
    device's mode of TORCH_COMPILE_MODES; dynamic as torch.compile takes it) when the settings ask for compilation,
    plain otherwise. Notes which.
    """
    nvtx.range_push("Compile train step")

    def train_step(model, optimizer, batch, kld_weight, adv_weight, training_metric=training_metric):
        # Forward pass
        losses_dict = model.training_step(batch, kld_weight, adv_weight)
        total_ = losses_dict[training_metric]

        # Backward pass
        optimizer.zero_grad(set_to_none=True)  # Should already be default but make explicit
        total_.backward()
        optimizer.step()

        metrics = {k: v.detach() for k, v in losses_dict.items()}  # Detaches from compute graph
        return metrics

    output = run.config.output
    if run.config.training.compile_model:
        mode = TORCH_COMPILE_MODES[run.device.type]
        compiled_train_step = torch.compile(train_step, mode=mode, dynamic=dynamic)
        note(output, f"Compiling the training step (torch.compile mode '{mode}'), in the first epoch")
    else:
        compiled_train_step = train_step
        note(output, 'Compilation turned off (compile_model=False)')

    nvtx.range_pop()  # "Compile train step"

    return compiled_train_step


class Trainer:
    """
    Runs one training call: the epoch and minibatch loops, the compiled step, the epoch lines and the checkpoint files.
    Everything that differs between modes is asked of the plan, one instance of plan_class per call, which holds what
    lives across epochs (best weights, early stopping, history).
    """

    def __init__(self, run, plan_class, early_stopping_metric):
        self.run = run
        self.plan = plan_class(run, early_stopping_metric)
        self.checkpoints = CheckpointFiles(run.config.output)

    def fit(self):
        """
        Train run.network for up to max_epochs epochs, inside the settings' matmul precision and the plan's
        training_context; return the TrainingResult. The network ends with the plan's final weights.
        """
        nvtx.range_push("Train model")
        with matmul_precision(self.run.config.training.matmul_precision), self.plan.training_context():
            setup = self._start()
            n_epochs_trained = self._train_epochs(setup)
            self._finish(n_epochs_trained)
        nvtx.range_pop()  # "Train model"
        return TrainingResult(
            best_epoch=self.plan.best_epoch, history=self.plan.history, train_indices=self.plan.train_indices,
            validation_indices=self.plan.validation_indices, n_obs=self.plan.n_obs,
            checkpoint_path=self.checkpoints.folder,
        )

    def _start(self):
        """Set up the plan (loaders, optimizer, its note), then make the files' folder and save the initial weights."""
        setup = self.plan.setup()
        self.run.on_setup(setup)
        self.checkpoints.make_folder()
        self.checkpoints.save_initial(self.run.network)
        return setup

    def _train_epochs(self, setup):
        """The epoch loop, until max_epochs or until the plan asks to stop; returns the number of epochs trained."""
        run, plan, checkpoints = self.run, self.plan, self.checkpoints
        output, max_epochs = run.config.output, run.config.training.max_epochs
        train_step = prepared_train_step(run, plan.step_metric, plan.compile_dynamic)
        for epoch_idx in range(max_epochs):
            nvtx.range_push(f"Train epoch {epoch_idx}")
            epoch_start = time.perf_counter()
            plan.start_epoch(epoch_idx)
            sums = plan.new_epoch_sums()
            label = epoch_label(epoch_idx, max_epochs, output)
            # Each minibatch's range holds the loading of its batch (a range of its own) and its step, so a profile
            # tells loading from compute; the loop opens the ranges of the minibatch after the last, closed after it
            nvtx.range_push("Train mini-batch 0")
            nvtx.range_push("Load mini-batch")
            for batch_idx, batch in enumerate(minibatches(setup.train_loader, label, output)):
                batch = batch.to(device=run.device, non_blocking=True)  # For non-GPU memory modes
                nvtx.range_pop()  # "Load mini-batch"
                kld_weight, adv_weight = plan.step_weights(epoch_idx, batch_idx)
                losses = train_step(run.network, setup.optimizer, batch, kld_weight=kld_weight, adv_weight=adv_weight)
                sums.add(losses, batch.shape[0])
                nvtx.range_pop()  # "Train mini-batch {batch_idx}"
                nvtx.range_push(f"Train mini-batch {batch_idx + 1}")
                nvtx.range_push("Load mini-batch")
            nvtx.range_pop()  # "Load mini-batch"
            nvtx.range_pop()  # "Train mini-batch {batch_idx + 1}"
            # The epoch's means first: scVI mode raises on a loss that is not finite before saving the epoch's weights
            metrics = plan.epoch_metrics(epoch_idx, sums)
            # A flag only so that each mode's printed lines keep their order: scVI mode notes the checkpoint before
            # its epoch line, PIANO mode after it; saving draws no random numbers, so training is the same either way
            if plan.checkpoint_before_epoch_end:
                checkpoints.save_epoch(epoch_idx, run.network)
            summary = plan.end_epoch(epoch_idx, metrics)
            write_epoch_line(output, run.stream, epoch_idx, max_epochs, epoch_start,
                             composer_text=summary.composer_text, model_class_text=summary.model_class_text)
            if not plan.checkpoint_before_epoch_end:
                checkpoints.save_epoch(epoch_idx, run.network)
            plan.track_best(epoch_idx, summary)
            plan.record_epoch_for_early_stopping(summary)
            nvtx.range_pop()  # "Train epoch {epoch_idx}"
            if plan.should_stop_early():
                break
        return epoch_idx + 1

    def _finish(self, n_epochs_trained):
        """
        Save the last epoch's weights, warn about checkpoint epochs not reached, save the plan's final weights and give
        them to the network, then save the best epoch's weights, in this order in every mode.
        """
        run, plan, checkpoints = self.run, self.plan, self.checkpoints
        last_epoch_idx = n_epochs_trained - 1
        checkpoints.save_last(last_epoch_idx, run.network)
        checkpoints.warn_unsaved(n_epochs_trained)
        weights = plan.final_weights()
        nvtx.range_push("Save model and var_names")
        checkpoints.save_final(weights, run.var_names, plan.describe_final_weights(last_epoch_idx))
        # From here on the network holds the final weights, so results in this session match the saved checkpoint
        run.network.load_state_dict(weights)
        nvtx.range_pop()  # "Save model and var_names"
        checkpoints.save_best(plan.best_weights(), plan.best_epoch)
