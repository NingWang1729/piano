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

Training plans: what differs between the modes' training, one class per recipe, chosen by the Composer's implementation
(the plan of its row of MODEL_IMPLEMENTATIONS in piano.core.model_factory). PIANO mode's plan is a TrainingPlan: hooks
that the shared training loop (piano.core.trainer.Trainer) calls in a fixed order (TrainingPlan documents them), one
instance per training call, which holds what lives across epochs (best weights, early stopping) and reads the call's
TrainingRun. scVI mode's plans still train with their own loop: they provide train(composer, early_stopping_metric,
output, stream), writing what the call's output settings (output, a Config's output group) ask for through
piano.core.training_output, with the epoch lines on stream.

The mode's defaults and the checks of setting values alone are piano.core.config's; the checks of the settings against
the number of training cells (scVI mode's split included) are piano.core.adata_checks'. A Composer pickle holds no
plan. scVI mode's plans hold no state: their methods are static or class methods and read the Composer's settings and
data, and call each other through cls, so a subclass's override runs (ExactScviTrainingPlan overrides the hooks
training_context and loaders). They call the Composer's helpers through the Composer instance
(composer._train_scvi(), composer._scvi_optimizer()): callers and tests replace or patch these Composer attributes, so
the round trip must stay. Inference never calls a plan.
"""

import copy
import math
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch.cuda import nvtx
from torch.utils.data import DataLoader

from piano.core.config import LOSS_KEYS, canonical_early_stopping_metric
from piano.core.random_state import exact_random_state
from piano.core.scvi_mode import (
    SCVI_ADAM_EPS, ScviEarlyStopping, scvi_kl_weight, scvi_split,
)
from piano.core.torch_settings import scvi_tools_backend_settings
from piano.core.trainer import Trainer
from piano.core.training_data import sampler_device
from piano.core.training_output import (
    CheckpointFiles, format_piano_losses, format_scvi_losses, note, write_epoch_line,
)
from piano.utils.data import TensorBatchSampler


@dataclass(frozen=True)
class TrainingSetup:
    """What a plan's setup builds for the Trainer: the training loader and the optimizer."""
    train_loader: DataLoader
    optimizer: torch.optim.Optimizer


@dataclass(frozen=True)
class EpochSummary:
    """
    An epoch's end as a plan reports it: the epoch's losses as each form of the epoch line shows them (the Composer's
    and the model classes', training_output.write_epoch_line) and the plan's metrics of the epoch.
    """
    composer_text: str
    model_class_text: str
    metrics: dict


def warmup_weight(epoch, batch_idx, n_batches, min_weight, max_weight, n_annealing_epochs):
    """
    PIANO mode's KL or adversary weight at minibatch batch_idx of n_batches in an epoch: linear in the training
    progress (epochs and fractions of an epoch) from min_weight to max_weight over n_annealing_epochs epochs, then
    max_weight (also from the start without annealing epochs).
    """
    # Without annealing epochs, use max_weight from the start
    if n_annealing_epochs == 0:
        return max_weight
    training_progress = epoch + (batch_idx / n_batches)

    # Use a linear beta-annealing schedule, holding max_weight once annealing is done (training may run longer)
    annealed_fraction = min(training_progress / n_annealing_epochs, 1.0)
    return min_weight + annealed_fraction * (max_weight - min_weight)


class TrainingPlan(ABC):
    """
    The hooks of one training call, called by the Trainer in this order:

        check_early_stopping_metric (class method; front ends call it before preparing anything)
        training_context: entered for the whole call
        setup: loaders and optimizer (and the plan's note of the training settings)
        for each epoch:
            start_epoch, new_epoch_sums
            for each minibatch: step_weights, then the training step, then the sums' add(losses, n_cells)
            epoch_metrics: the epoch's means
            [the epoch's checkpoint, here if checkpoint_before_epoch_end]
            end_epoch: validation, history; returns the EpochSummary, whose texts the epoch line shows
            [the epoch line; the epoch's checkpoint, here otherwise]
            track_best, record_epoch_for_early_stopping, should_stop_early
        final_weights, describe_final_weights, best_weights

    After the call the Trainer reads best_epoch, history, train_indices and validation_indices. The class attributes
    step_metric (the loss the training step minimizes) and compile_dynamic (torch.compile's dynamic) shape the
    training step. A plan writes its notes through training_output.note with the run's output settings.
    """
    step_metric = 'total'
    compile_dynamic = None
    # Whether the epoch's checkpoint is saved before end_epoch (so its note comes before the epoch line)
    checkpoint_before_epoch_end = False

    def __init__(self, run, early_stopping_metric):
        self.run = run
        # The call's results, filled in by the plan while it trains
        self.best_epoch = None
        self.history = None
        self.train_indices = None
        self.validation_indices = None

    @classmethod
    @abstractmethod
    def check_early_stopping_metric(cls, early_stopping_metric):
        """Raise if this mode cannot monitor early_stopping_metric."""

    def training_context(self):
        """The context the whole training call runs in: none by default."""
        return nullcontext()

    @abstractmethod
    def setup(self):
        """Build the training loader and the optimizer (TrainingSetup) and put the network in training mode."""

    def start_epoch(self, epoch_idx):
        """Prepare an epoch before its first minibatch: nothing by default."""

    @abstractmethod
    def new_epoch_sums(self):
        """A new accumulator of the epoch's losses, with add(losses, n_cells) for each minibatch."""

    @abstractmethod
    def step_weights(self, epoch_idx, batch_idx):
        """The KL and adversary weights of a minibatch's training step, as the network's training_step takes them."""

    @abstractmethod
    def epoch_metrics(self, epoch_idx, sums):
        """The epoch's means from its sums."""

    @abstractmethod
    def end_epoch(self, epoch_idx, metrics):
        """Finish the epoch (validation, history); return its EpochSummary."""

    def track_best(self, epoch_idx, summary):
        """Keep the epoch's weights if it is the best so far: none kept by default."""

    def record_epoch_for_early_stopping(self, summary):
        """Record the epoch for early stopping (and note why training stops): nothing by default."""

    def should_stop_early(self):
        """Whether training stops before max_epochs, after the epochs so far: never by default."""
        return False

    @abstractmethod
    def final_weights(self):
        """The weights the trained network ends with (a state dict)."""

    @abstractmethod
    def describe_final_weights(self, last_epoch_idx):
        """The final weights in words, for the note on the saved model_checkpoint.pt."""

    def best_weights(self):
        """The best epoch's weights for model_best.pt, or None when there is no best epoch: none by default."""
        return None


class PianoEpochSums:
    """
    PIANO mode's epoch sums: each loss summed over the minibatches as tensors on the training device, so that no
    minibatch waits for the GPU.
    """

    def __init__(self, device):
        self.losses = {k: torch.zeros((), dtype=torch.float32, device=device) for k in LOSS_KEYS}

    def add(self, losses, n_cells):
        """Add a minibatch's losses (its sums over its cells, so n_cells is not needed)."""
        nvtx.range_push("Save mini-batch losses")
        for k in losses:
            self.losses[k] += losses[k]
        nvtx.range_pop()  # "Save mini-batch losses"


class PianoTrainingPlan(TrainingPlan):
    """
    PIANO's training: all cells (or stratified samples) each epoch, AdamW, KL and adversary weights warmed up every
    minibatch (warmup_weight), the best epoch by the early stopping metric as the final model, and PIANO's early
    stopping on that metric.
    """

    def __init__(self, run, early_stopping_metric):
        super().__init__(run, early_stopping_metric)
        self.early_stopping_metric = canonical_early_stopping_metric(early_stopping_metric)
        device = run.device
        # Each minibatch's weights, filled in place on the training device (no new tensor per minibatch)
        self._kld_weight = torch.zeros((), dtype=torch.float32, device=device)
        self._adv_weight = torch.zeros((), dtype=torch.float32, device=device)
        # The best epoch so far (0-based) by the early stopping metric, and its weights
        self._best_epoch_idx = 0
        self._best_loss = torch.tensor(torch.inf, dtype=torch.float32, device=device)
        self._best_weights = None
        # Early stopping: the last loss that improved by min_delta, and the epochs since then
        self._previous_loss = torch.tensor(torch.inf, dtype=torch.float32, device=device)
        self._n_epochs_no_improvement = torch.zeros((), dtype=torch.float32, device=device)
        self._stops = False
        # Batches and cells of each epoch, as the sampler draws them (set by setup)
        self.n_batches = None
        self.n_cells = None

    @classmethod
    def train(cls, composer, early_stopping_metric, output, stream):
        """
        Train the Composer's model with the shared Trainer (Composer.train), with the call's output settings (output),
        writing the epoch lines to stream; the Composer keeps the result.
        """
        # Before preparing anything, so a metric PIANO mode cannot monitor raises before any note or file
        cls.check_early_stopping_metric(early_stopping_metric)
        composer._prepare_for_training()
        result = Trainer(composer._training_run(output, stream), cls, early_stopping_metric).fit()
        composer._keep_training_result(result)
        return composer.model

    @classmethod
    def check_early_stopping_metric(cls, early_stopping_metric):
        """Raise unless early_stopping_metric is one of the training losses (in any case)."""
        canonical_early_stopping_metric(early_stopping_metric)

    def setup(self):
        """
        The training loader over all cells (or stratified samples) and AdamW, after reseeding from the settings; also
        counts the batches and cells of an epoch, which the weights and the per-cell losses need.
        """
        nvtx.range_push("Initialize training")
        train_loader = self._loader()
        # Batches and cells per epoch as the sampler draws them; with stratified sampling, an epoch has fewer than all
        # cells
        sampler = train_loader.sampler
        self.n_batches = len(sampler)
        data, training = self.run.config.data, self.run.config.training
        self.n_cells = self.n_batches * training.batch_size if data.drop_last else sampler.total_samples

        note(self.run.config.output,
             f'Training started using device={self.run.device} and memory_mode={data.memory_mode} with up to '
             f'{training.max_epochs} epochs and random seed {training.random_seed} for run version: '
             f'{self.run.config.output.run_name}')
        optimizer = self.optimizer()
        self.run.network.train()  # Set to training mode, as opposed to .eval()
        nvtx.range_pop()  # "Initialize training"
        return TrainingSetup(train_loader, optimizer)

    def _loader(self):
        """
        The training loader after reseeding (the run's reseed, which gives its worker seeding and generator):
        minibatches of the sampler, stratified with samples_per_class.
        """
        worker_init_fn, generator = self.run.reseed()
        data, training = self.run.config.data, self.run.config.training
        sampler = TensorBatchSampler(
            self.run.dataset, batch_size=training.batch_size, device=sampler_device(data.memory_mode),
            shuffle=data.shuffle, drop_last=data.drop_last, samples_per_class=data.samples_per_class,
        )
        # num_workers is 0 in GPU memory modes: the settings (piano.core.config) refuse anything else
        return DataLoader(
            self.run.dataset, batch_size=None, num_workers=data.num_workers, sampler=sampler,
            worker_init_fn=worker_init_fn, generator=generator, persistent_workers=data.num_workers > 0,
            pin_memory=(data.memory_mode not in ('GPU', 'SparseGPU')),  # speeds up host to device copy
        )

    def optimizer(self):
        """PIANO's optimizer for the network: AdamW with the settings' learning rate and weight decay."""
        training = self.run.config.training
        return torch.optim.AdamW(self.run.network.parameters(), lr=training.lr, weight_decay=training.weight_decay)

    def new_epoch_sums(self):
        return PianoEpochSums(self.run.device)

    def step_weights(self, epoch_idx, batch_idx):
        """The minibatch's warmed-up KL and adversary weights, filled into the two weight tensors."""
        training = self.run.config.training
        self._kld_weight.fill_(warmup_weight(epoch_idx, batch_idx, self.n_batches, training.min_kld_weight,
                                             training.max_kld_weight, training.n_annealing_epochs))
        self._adv_weight.fill_(warmup_weight(epoch_idx, batch_idx, self.n_batches, training.min_adv_weight,
                                             training.max_adv_weight, training.n_adv_annealing_epochs))
        return self._kld_weight, self._adv_weight

    def epoch_metrics(self, epoch_idx, sums):
        """The epoch's losses per cell: each sum divided by the cells of the epoch, on the training device."""
        # Every key the sums were built from, not only the keys the last minibatch returned
        for k in LOSS_KEYS:
            sums.losses[k] /= self.n_cells
        return sums.losses

    def end_epoch(self, epoch_idx, metrics):
        """The epoch's losses and the last minibatch's weights, the same text in both forms of the epoch line."""
        # Formatting the losses waits for the GPU
        losses_text = format_piano_losses(metrics, self._kld_weight, self._adv_weight)
        return EpochSummary(composer_text=losses_text, model_class_text=losses_text, metrics=metrics)

    def track_best(self, epoch_idx, summary):
        """Keep the epoch's weights if its early stopping metric is the lowest so far."""
        loss = summary.metrics[self.early_stopping_metric]
        if loss < self._best_loss:
            self._best_epoch_idx = epoch_idx
            self.best_epoch = epoch_idx + 1
            self._best_loss.fill_(loss)
            self._best_weights = copy.deepcopy(self.run.network.state_dict())

    def record_epoch_for_early_stopping(self, summary):
        """
        With early_stopping, count the epochs since the metric last improved by min_delta (noting each improvement),
        and note when patience epochs have passed without one.
        """
        training, output = self.run.config.training, self.run.config.output
        if not training.early_stopping:
            return
        nvtx.range_push("Checking for early stopping")
        loss = summary.metrics[self.early_stopping_metric]
        delta = self._previous_loss - loss
        if delta >= training.min_delta:
            note(output, f'Epoch improvement of {delta:.3f} >= min_delta of {training.min_delta:.3f}')
            self._previous_loss.fill_(loss)
            self._n_epochs_no_improvement.zero_()
        else:
            self._n_epochs_no_improvement.fill_(self._n_epochs_no_improvement + 1)
            if self._n_epochs_no_improvement >= training.patience:
                note(output, f'No improvement in the last {training.patience} epochs. Early stopping')
                self._stops = True
        nvtx.range_pop()  # "Checking for early stopping"

    def should_stop_early(self):
        return self._stops

    def final_weights(self):
        """The best epoch's weights; raises if no epoch had a finite loss, so there is no best epoch."""
        # max_epochs < 1 is rejected at creation, so no best weights means no epoch had a finite loss; saving None would
        # only fail when it is loaded
        if self._best_weights is None:
            raise RuntimeError(
                "Training has no best model to save: the loss was not finite (NaN or infinite) in any epoch. "
                "Check that counts and covariates are finite, or lower lr if training diverged"
            )
        return self._best_weights

    def describe_final_weights(self, last_epoch_idx):
        return f'Best model at epoch {self._best_epoch_idx}'

    def best_weights(self):
        return self._best_weights


class ScviTrainingPlan:
    """
    scVI's training, as scvi-tools' SCVI.train: scVI's split into training and validation cells, the KL weight of each
    epoch, Adam with scVI's epsilon, the validation ELBO, scVI's early stopping, the last epoch's weights and the history
    of each epoch's metrics. The hooks training_context and loaders are where exact scVI mode (ExactScviTrainingPlan)
    differs. _train_epochs and _build_optimizer back the Composer's thin methods _train_scvi and _scvi_optimizer; they
    and the other private helpers are not part of the contract.
    """

    @classmethod
    def train(cls, composer, early_stopping_metric, output, stream):
        """
        Train in scVI mode (Composer.train), inside the plan's training_context, with the call's output settings
        (output), writing the epoch lines to stream.
        """
        if early_stopping_metric != 'ref':
            raise ValueError(
                "early_stopping_metric cannot be chosen in scVI mode, whose early stopping monitors the validation ELBO, "
                "as scVI's: leave it at its default"
            )
        # Before training_context, which can start from the random state of building the model
        composer._prepare_for_training()
        # Through the Composer instance, which callers may patch (see the module docstring)
        with cls.training_context(composer):
            return composer._train_scvi(output, stream)

    @classmethod
    def training_context(cls, composer):
        """The context training runs in: none here (ExactScviTrainingPlan's sets scvi-tools' random and backend state)."""
        return nullcontext()

    @staticmethod
    def _write_epoch_line(output, stream, epoch_idx, max_epochs, metrics, fields, epoch_start):
        """
        Write scVI mode's epoch line: the Composer's form shows the 0-based epoch and fields (format_scvi_losses, and
        the validation ELBO when scored), the model classes' form adds the training loss first.
        """
        write_epoch_line(output, stream, epoch_idx, max_epochs, epoch_start,
                         composer_text=f"{epoch_idx} {fields}",
                         model_class_text=f"Loss: {metrics['train_loss']:.3f}, {fields}")

    @classmethod
    def _train_epochs(cls, composer, output, stream):
        """
        Train as scvi-tools' SCVI.train: on the training cells of scVI's split, with scVI's optimizer and the KL weight of
        each epoch (scvi_kl_weight), and with early_stopping, score the validation set after each epoch and stop as
        scVI's early stopping does (scvi_mode.ScviEarlyStopping). Keeps the last epoch's weights, as scVI does. With
        checkpoint_epochs, also score the validation set every epoch and save the lowest validation ELBO's weights to
        model_best.pt. Each epoch's metrics, computed as scvi-tools' (scvi_mode.ScviEpochMetrics), go to composer.history.
        What the call writes follows its output settings (output), with the epoch lines on stream.
        """
        composer.best_epoch = None  # Known only when the validation ELBO is scored
        composer.history = {}
        nvtx.range_push("Train model (scVI mode)")
        optimizer, train_loader, validation_loader = cls._initialize_training(composer)
        checkpoints = cls._start_output(composer, output)
        # dynamic=False: one compiled graph per minibatch shape (full and the last partial batch), both kept after epoch 0
        compiled_train_step = composer._compile_train_step(output, training_metric='loss', dynamic=False)
        kld_weight = torch.zeros((), dtype=torch.float32, device=composer.device)
        early_stopping = ScviEarlyStopping(composer.min_delta, composer.patience)
        # With checkpoint_epochs, the epoch of the lowest validation ELBO is kept for model_best.pt (no min_delta)
        lowest_validation_elbo, best_model_weights = math.inf, None
        for epoch_idx in range(composer.max_epochs):
            epoch_start = time.perf_counter()
            kld_weight.fill_(scvi_kl_weight(epoch_idx, composer.n_annealing_epochs, composer.min_kld_weight, composer.max_kld_weight))
            # Through the Composer instance, which callers may patch (see the module docstring)
            metrics = composer._train_scvi_epoch(compiled_train_step, optimizer, train_loader, kld_weight, epoch_idx,
                                                 output)
            fields = format_scvi_losses(metrics, kld_weight)
            checkpoints.save_epoch(epoch_idx, composer.model)
            if not composer.early_stopping and composer.checkpoint_epochs is None:
                composer._record_history(metrics)
                cls._write_epoch_line(output, stream, epoch_idx, composer.max_epochs, metrics, fields, epoch_start)
                continue

            # Without early stopping the validation set is scored only to find the best epoch, so it must not use up the
            # random numbers training draws (the posterior samples), or turning checkpoint_epochs on would change training.
            # With early stopping it draws them, as scVI's validation does
            metrics |= composer._scvi_validation_metrics(validation_loader, kld_weight, keep_random_state=not composer.early_stopping)
            composer._record_history(metrics)
            validation_elbo = metrics['elbo_validation']
            fields += f", Validation ELBO: {validation_elbo:.3f}"
            cls._write_epoch_line(output, stream, epoch_idx, composer.max_epochs, metrics, fields, epoch_start)
            if composer.checkpoint_epochs is not None and validation_elbo < lowest_validation_elbo:
                lowest_validation_elbo, composer.best_epoch = validation_elbo, epoch_idx + 1
                best_model_weights = copy.deepcopy(composer.model.state_dict())
            if composer.early_stopping:
                early_stopping.record(validation_elbo)
            if composer.early_stopping and early_stopping.should_stop():
                reason = (f'No improvement of the validation ELBO in the last {composer.patience} epochs'
                          if early_stopping.last_elbo_is_finite else 'The validation ELBO is not finite')
                note(output, f'{reason}. Early stopping')
                break
        checkpoints.save_last(epoch_idx, composer.model)
        checkpoints.warn_unsaved(n_epochs_trained=epoch_idx + 1)
        composer._save_trained_model(copy.deepcopy(composer.model.state_dict()), checkpoints,
                                     f'Model of the last epoch ({epoch_idx})')
        checkpoints.save_best(best_model_weights, composer.best_epoch)
        nvtx.range_pop()  # "Train model (scVI mode)"

        return composer.model

    @classmethod
    def _initialize_training(cls, composer):
        """Split the cells as scVI does (train_indices, validation_indices), then build their loaders and the optimizer."""
        # scVI's split; the validation loader reads its cells in order, as scVI's does
        composer.train_indices, composer.validation_indices = scvi_split(
            len(composer.train_adataset), composer.train_size, composer.batch_size, composer.drop_last,
            composer.random_seed)
        train_loader, validation_loader = cls.loaders(composer, composer.train_indices, composer.validation_indices)
        composer.model.train()
        optimizer = composer._scvi_optimizer()  # Through the Composer instance, which callers may patch
        return optimizer, train_loader, validation_loader

    @staticmethod
    def _start_output(composer, output):
        """
        Start the call's output once the split, loaders and optimizer are built: the checkpoint folder (the Composer's
        checkpoint_path), the note of the training settings and the initial weights if asked; return the call's
        CheckpointFiles.
        """
        checkpoints = CheckpointFiles(output)
        checkpoints.make_folder()
        composer.checkpoint_path = checkpoints.folder
        n_train, n_validation = len(composer.train_indices), len(composer.validation_indices)
        note(output, f'Training in scVI mode on {n_train} cells ({n_validation} for validation) using '
                     f'device={composer.device} and memory_mode={composer.memory_mode} with up to '
                     f'{composer.max_epochs} epochs and random seed {composer.random_seed} for run version: '
                     f'{composer.run_name}')
        checkpoints.save_initial(composer.model)
        return checkpoints

    @classmethod
    def loaders(cls, composer, train_indices, validation_indices):
        """
        The training and validation loaders of these cells, after reseeding from the Composer's random_seed: both use
        set_determinism's worker seeding and loader generator.
        """
        seed_worker, dataloader_generator = composer.set_determinism()
        train_loader = composer._get_subset_loader(train_indices, composer.shuffle, composer.drop_last, seed_worker, dataloader_generator)
        validation_loader = composer._get_subset_loader(validation_indices, False, False, seed_worker, dataloader_generator)
        return train_loader, validation_loader

    @staticmethod
    def _build_optimizer(composer):
        """scVI's optimizer: Adam (weight decay as an L2 penalty in the gradient, not AdamW's decoupled decay), with scVI's epsilon."""
        return torch.optim.Adam(composer.model.parameters(), lr=composer.lr, eps=SCVI_ADAM_EPS, weight_decay=composer.weight_decay)


class ExactScviTrainingPlan(ScviTrainingPlan):
    """
    Exact scVI mode's training, bit-identical to scvi-tools': ScviTrainingPlan's, but training goes on from the random
    state of building the model and runs with scvi-tools' backend settings (training_context), and its loaders draw their
    random numbers as scvi-tools' do (loaders).
    """

    @classmethod
    @contextmanager
    def training_context(cls, composer):
        """
        Train from the random state of building the model (prepare_model), with this device's CUDA generator seeded with
        random_seed, as scvi-tools' training (exact_random_state), and with scvi-tools' backend settings.
        """
        random_state = exact_random_state(composer.exact_training_rng_state, composer.random_seed, composer.device)
        with random_state, scvi_tools_backend_settings():
            yield

    @classmethod
    def loaders(cls, composer, train_indices, validation_indices):
        """
        The training and validation loaders of these cells, as scvi-tools' (Composer._get_exact_subset_loader). Not
        reseeded: training goes on from the random state of training_context.
        """
        train_loader = composer._get_exact_subset_loader(train_indices, shuffle=True, drop_last=composer.drop_last)
        validation_loader = composer._get_exact_subset_loader(validation_indices, shuffle=False, drop_last=False)
        return train_loader, validation_loader
