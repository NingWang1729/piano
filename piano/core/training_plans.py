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

Training plans: what differs between the modes' training, as hooks the shared training loop
(piano.core.trainer.Trainer) calls in a fixed order (TrainingPlan documents them). One plan class per recipe, chosen by
the implementation (the plan of its row of MODEL_IMPLEMENTATIONS in piano.core.model_factory); the Trainer makes one
instance per training call, which holds what lives across epochs (best weights, early stopping, history) and reads the
call's TrainingRun. A plan writes its notes with piano.core.training_output.note and the call's output settings; the
Trainer writes the rest.

The mode's defaults and the checks of setting values alone are piano.core.config's; the checks of the settings against
the number of training cells (scVI mode's split included) are piano.core.adata_checks'. A saved model holds no
plan: a plan lives for one training call. Inference never calls a plan.

Exact scVI mode differs from fast scVI mode only in two hooks of its plan (ExactScviTrainingPlan: training_context and
loaders), so the loop and every other hook are shared.
"""

import copy
import math
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch.cuda import nvtx
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from piano.core.config import LOSS_KEYS, check_early_stopping_metric
from piano.core.devices import loader_num_workers
from piano.core.random_state import exact_random_state
from piano.core.scvi_mode import SCVI_ADAM_EPS, ScviEarlyStopping, ScviEpochMetrics, scvi_kl_weight, scvi_split
from piano.core.torch_settings import scvi_tools_backend_settings
from piano.core.training_data import sampler_device
from piano.core.training_output import epoch_number, format_piano_losses, format_scvi_losses, note
from piano.utils.data import SubsetAnnDataset, TensorBatchSampler, batch_on_device, loader_dataset


@dataclass(frozen=True)
class TrainingSetup:
    """What a plan's setup builds for the Trainer: the training loader and the optimizer."""
    train_loader: DataLoader
    optimizer: torch.optim.Optimizer


@dataclass(frozen=True)
class EpochSummary:
    """
    Hold an epoch's end as a plan reports it.

    losses_text is the epoch's losses as the epoch line shows them (training_output.write_epoch_line), and metrics are
    the plan's metrics of the epoch.
    """
    losses_text: str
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

    After the call the Trainer reads best_epoch, history, train_indices, validation_indices and n_obs. The class
    attributes step_metric (the loss the training step minimizes) and compile_dynamic (torch.compile's dynamic) shape
    the training step. A plan writes its notes through training_output.note with the run's output settings.
    """
    step_metric = 'total'
    compile_dynamic = None
    # Whether the epoch's checkpoint is saved before end_epoch (so its note comes before the epoch line)
    checkpoint_before_epoch_end = False

    def __init__(self, run, early_stopping_metric):
        self.run = run
        # The loaders' DataLoader workers: the num_workers setting, with 'auto' resolved for the network's device. The
        # settings refuse a number above 0 in a GPU memory mode, and 'auto' gives 0 there
        data = run.config.data
        self.num_workers = loader_num_workers(data.num_workers, data.memory_mode, run.device)
        # Workers are kept across epochs, which saves starting them each epoch, except with deterministic=True. Without
        # a generator of its own (deterministic=False), the loader draws a seed from torch's global generator, which
        # the sampler also shuffles with, once per pass, and kept workers draw it only once: the batch order from the
        # second epoch on then depends on whether there are workers. With deterministic=True the loader draws from its
        # own seeded generator, so the batch order does not depend on the workers; starting them anew each epoch, as a
        # loader without workers does, also makes every pass draw the same with and without workers
        self.persistent_workers = self.num_workers > 0 and not run.config.training.deterministic
        # The call's results, filled in by the plan while it trains
        self.best_epoch = None
        self.history = None
        self.train_indices = None
        self.validation_indices = None
        self.n_obs = None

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
        check_early_stopping_metric(early_stopping_metric)
        self.early_stopping_metric = early_stopping_metric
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
             f'Training started using device={self.run.device} and memory_mode={data.memory_mode} '
             f'(num_workers={self.num_workers}) with up to '
             f'{training.max_epochs} epochs and random seed {training.random_seed}')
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
        # The sampler draws from the dataset (its class labels); the loader reads the dataset, or its StoredBatches view
        # when 'CPU' and 'SparseCPU' feed a GPU (loader_dataset)
        return DataLoader(
            loader_dataset(self.run.dataset, data.memory_mode, self.run.device), batch_size=None,
            num_workers=self.num_workers, sampler=sampler, worker_init_fn=worker_init_fn, generator=generator,
            persistent_workers=self.persistent_workers,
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
        """Return the epoch's losses and the last minibatch's weights, as the epoch line shows them."""
        # Formatting the losses waits for the GPU
        losses_text = format_piano_losses(metrics, self._kld_weight, self._adv_weight)
        return EpochSummary(losses_text=losses_text, metrics=metrics)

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
        # Numbered as the output's epoch lines: in the model classes' output the same number as best_epoch
        return f'Best model at epoch {epoch_number(self._best_epoch_idx)}'

    def best_weights(self):
        return self._best_weights


class ScviTrainingPlan(TrainingPlan):
    """
    scVI's training, as scvi-tools' SCVI.train: scVI's split into training and validation cells, the KL weight of each
    epoch, Adam with scVI's epsilon, the validation ELBO (scored with early stopping, or every epoch with
    checkpoint_epochs, to find the epoch of the lowest one), scVI's early stopping, the last epoch's weights and the
    history of each epoch's metrics. The hooks training_context and loaders are where exact scVI mode
    (ExactScviTrainingPlan) differs.
    """
    step_metric = 'loss'
    # One compiled graph per minibatch shape (full and the last partial batch), both kept after epoch 0
    compile_dynamic = False
    # scVI mode notes the epoch's checkpoint before its epoch line
    checkpoint_before_epoch_end = True

    def __init__(self, run, early_stopping_metric):
        super().__init__(run, early_stopping_metric)
        training = run.config.training
        # The epoch's KL weight, filled in place on the training device
        self._kld_weight = torch.zeros((), dtype=torch.float32, device=run.device)
        self._early_stopping = ScviEarlyStopping(training.min_delta, training.patience)
        # With checkpoint_epochs, the epoch of the lowest validation ELBO is kept for model_best.pt (no min_delta)
        self._lowest_validation_elbo, self._best_weights = math.inf, None
        self._validation_loader = None
        self.history = {}

    def setup(self):
        """
        Split the cells as scVI does (train_indices, validation_indices), build their loaders and the optimizer, and
        note the training settings.
        """
        data, training, output = self.run.config.data, self.run.config.training, self.run.config.output
        # scVI's split; the validation loader reads its cells in order, as scVI's does
        self.n_obs = len(self.run.dataset)
        self.train_indices, self.validation_indices = scvi_split(
            self.n_obs, training.train_size, training.batch_size, data.drop_last, training.random_seed)
        train_loader, self._validation_loader = self.loaders(self.train_indices, self.validation_indices)
        self.run.network.train()
        optimizer = self.optimizer()
        note(output, f'Training in scVI mode on {len(self.train_indices)} cells ({len(self.validation_indices)} for '
                     f'validation) using device={self.run.device} and memory_mode={data.memory_mode} '
                     f'(num_workers={self.num_workers}) with up to '
                     f'{training.max_epochs} epochs and random seed {training.random_seed}')
        return TrainingSetup(train_loader, optimizer)

    def loaders(self, train_indices, validation_indices):
        """
        The training and validation loaders of these cells, after reseeding (the run's reseed): both use its worker
        seeding and loader generator.
        """
        worker_init_fn, generator = self.run.reseed()
        shuffle, drop_last = self.run.config.data.shuffle, self.run.config.data.drop_last
        train_loader = self._subset_loader(train_indices, shuffle, drop_last, worker_init_fn, generator)
        validation_loader = self._subset_loader(validation_indices, False, False, worker_init_fn, generator)
        return train_loader, validation_loader

    def _subset_loader(self, indices, shuffle, drop_last, worker_init_fn, generator):
        """A loader over the given cells of the training dataset, in minibatches of batch_size."""
        data = self.run.config.data
        subset = SubsetAnnDataset(self.run.dataset, indices, device=sampler_device(data.memory_mode))
        sampler = TensorBatchSampler(subset, batch_size=self.run.config.training.batch_size,
                                     device=sampler_device(data.memory_mode), shuffle=shuffle, drop_last=drop_last)
        return DataLoader(
            loader_dataset(subset, data.memory_mode, self.run.device), batch_size=None, num_workers=self.num_workers,
            sampler=sampler, worker_init_fn=worker_init_fn, generator=generator,
            persistent_workers=self.persistent_workers,
            pin_memory=(data.memory_mode not in ('GPU', 'SparseGPU')),  # speeds up host to device copy
        )

    def optimizer(self):
        """
        scVI's optimizer: Adam (weight decay as an L2 penalty in the gradient, not AdamW's decoupled decay), with scVI's
        epsilon.
        """
        training = self.run.config.training
        return torch.optim.Adam(self.run.network.parameters(), lr=training.lr, eps=SCVI_ADAM_EPS,
                                weight_decay=training.weight_decay)

    def start_epoch(self, epoch_idx):
        """Set the epoch's KL weight (scvi_kl_weight), constant within the epoch."""
        training = self.run.config.training
        self._kld_weight.fill_(scvi_kl_weight(epoch_idx, training.n_annealing_epochs, training.min_kld_weight,
                                              training.max_kld_weight))

    def new_epoch_sums(self):
        return ScviEpochMetrics(self.run.device)

    def step_weights(self, epoch_idx, batch_idx):
        """The epoch's KL weight; scVI mode has no adversary."""
        return self._kld_weight, None

    def epoch_metrics(self, epoch_idx, sums):
        """
        The epoch's training metrics, as scvi-tools names them (scvi_mode.ScviEpochMetrics). Raises RuntimeError if they
        are not finite, since training would then go on with broken weights.
        """
        means = sums.compute('train', n_cells=len(self.train_indices))
        if not all(math.isfinite(v) for v in means.values()):
            # Numbered as the output's epoch lines
            raise RuntimeError(
                f"Training diverged in epoch {epoch_number(epoch_idx)}: the loss is not finite "
                f"({means}). Check that counts are finite, or lower lr"
            )
        return means

    def end_epoch(self, epoch_idx, metrics):
        """
        Score the validation set when it is needed and record the epoch's metrics in the history.

        The epoch line shows the training loss first, then the other losses.
        """
        fields = format_scvi_losses(metrics, self._kld_weight)
        if self._scores_validation():
            # Without early stopping the validation set is scored only to find the best epoch, so it must not use up
            # the random numbers training draws (the posterior samples), or turning checkpoint_epochs on would change
            # training. With early stopping it draws them, as scVI's validation does
            if self.run.config.training.early_stopping:
                metrics = metrics | self._validation_metrics()
            else:
                metrics = metrics | self._validation_metrics_keeping_random_state()
            fields += f", Validation ELBO: {metrics['elbo_validation']:.3f}"
        self._record_history(metrics)
        return EpochSummary(losses_text=f"Loss: {metrics['train_loss']:.3f}, {fields}", metrics=metrics)

    def _scores_validation(self):
        """
        Whether each epoch scores the validation set: for early stopping, or to find the best epoch
        (checkpoint_epochs).
        """
        return self.run.config.training.early_stopping or self.run.config.output.checkpoint_epochs is not None

    def _validation_metrics(self):
        """
        The validation metrics, as scvi-tools names them (scvi_mode.ScviEpochMetrics), in eval mode: among them the
        validation ELBO that scVI's early stopping monitors, the mean reconstruction loss plus the mean (unweighted) KL
        divergence. The KL weight is that of the last training step, as in scvi-tools: it only enters validation_loss.
        """
        network, device = self.run.network, self.run.device
        network.eval()
        metrics = ScviEpochMetrics(device)
        with torch.no_grad():
            for batch in self._validation_loader:
                batch = batch_on_device(batch, device)
                metrics.add(network.training_step(batch, self._kld_weight, adv_weight=None), batch.shape[0])
        network.train()
        return metrics.compute('validation', n_cells=len(self.validation_indices))

    def _validation_metrics_keeping_random_state(self):
        """
        _validation_metrics, drawing its random numbers (posterior samples, the loader's seed) from a copy of the random
        state, so training afterwards draws the same numbers as without this call.
        """
        # The CPU's and this CUDA device's global generators, and the loader's own generator (deterministic=True)
        device = self.run.device
        cuda_devices = [device] if device.type == 'cuda' else []
        generator = self._validation_loader.generator
        generator_state = generator.get_state() if generator is not None else None
        with torch.random.fork_rng(devices=cuda_devices):
            metrics = self._validation_metrics()
        if generator_state is not None:
            generator.set_state(generator_state)
        return metrics

    def _record_history(self, metrics):
        """Append an epoch's metrics (name: value) to the history, which holds a list of per-epoch values per name."""
        for name, value in metrics.items():
            self.history.setdefault(name, []).append(value)

    def track_best(self, epoch_idx, summary):
        """With checkpoint_epochs, keep the epoch's weights if its validation ELBO is the lowest so far."""
        if self.run.config.output.checkpoint_epochs is None:
            return
        validation_elbo = summary.metrics['elbo_validation']
        if validation_elbo < self._lowest_validation_elbo:
            self._lowest_validation_elbo, self.best_epoch = validation_elbo, epoch_idx + 1
            self._best_weights = copy.deepcopy(self.run.network.state_dict())

    def record_epoch_for_early_stopping(self, summary):
        """With early_stopping, record the epoch's validation ELBO (ScviEarlyStopping), and note when training stops."""
        training = self.run.config.training
        if not training.early_stopping:
            return
        self._early_stopping.record(summary.metrics['elbo_validation'])
        if self._early_stopping.should_stop_early():
            reason = (f'No improvement of the validation ELBO in the last {training.patience} epochs'
                      if self._early_stopping.last_elbo_is_finite else 'The validation ELBO is not finite')
            note(self.run.config.output, f'{reason}. Early stopping')

    def should_stop_early(self):
        return self.run.config.training.early_stopping and self._early_stopping.should_stop_early()

    def final_weights(self):
        """The last epoch's weights, as scVI keeps them."""
        return copy.deepcopy(self.run.network.state_dict())

    def describe_final_weights(self, last_epoch_idx):
        return f'Model of the last epoch ({epoch_number(last_epoch_idx)})'

    def best_weights(self):
        """
        The weights of the lowest validation ELBO, or None without checkpoint_epochs (no epoch is tracked) or when no
        epoch's validation ELBO was finite.
        """
        return self._best_weights


class ExactScviTrainingPlan(ScviTrainingPlan):
    """
    Exact scVI mode's training, bit-identical to scvi-tools': ScviTrainingPlan's, but training goes on from the random
    state of building the model and runs with scvi-tools' backend settings (training_context), and its loaders draw their
    random numbers as scvi-tools' do (loaders).
    """

    @contextmanager
    def training_context(self):
        """
        Train from the random state of building the model (the run's build_rng_state), with this device's CUDA
        generator seeded with random_seed, as scvi-tools' training (exact_random_state), and with scvi-tools' backend
        settings.
        """
        random_state = exact_random_state(self.run.build_rng_state, self.run.config.training.random_seed,
                                          self.run.device)
        with random_state, scvi_tools_backend_settings():
            yield

    def loaders(self, train_indices, validation_indices):
        """
        The training and validation loaders of these cells, as scvi-tools' (_exact_subset_loader). Not reseeded:
        training goes on from the random state of training_context.
        """
        drop_last = self.run.config.data.drop_last
        train_loader = self._exact_subset_loader(train_indices, shuffle=True, drop_last=drop_last)
        validation_loader = self._exact_subset_loader(validation_indices, shuffle=False, drop_last=False)
        return train_loader, validation_loader

    def _exact_subset_loader(self, indices, shuffle, drop_last):
        """
        A loader over the given cells of the training dataset in minibatches of batch_size, drawing its random numbers
        as scvi-tools' loaders do: each iteration draws the loader's base seed from torch's CPU generator, then, when
        shuffling, torch's RandomSampler draws its own seed from it and permutes the cells with a generator of that seed.
        So the loader has no generator of its own, and no persistent workers (which would draw the base seed only once).
        """
        data = self.run.config.data
        subset = SubsetAnnDataset(self.run.dataset, indices, device=sampler_device(data.memory_mode))
        order = RandomSampler(subset) if shuffle else SequentialSampler(subset)
        return DataLoader(
            loader_dataset(subset, data.memory_mode, self.run.device), batch_size=None, num_workers=self.num_workers,
            sampler=BatchSampler(order, batch_size=self.run.config.training.batch_size, drop_last=drop_last),
            persistent_workers=False,
            pin_memory=(data.memory_mode not in ('GPU', 'SparseGPU')),  # speeds up host to device copy
        )
